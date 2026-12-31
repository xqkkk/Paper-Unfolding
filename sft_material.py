"""Role-based selection of SFT evidence from the recovered paper."""

import re
from typing import Any

from evidence import render_paper_with_block_markers

SECTION_ROLE_PATTERNS = {
    "intro": r"introduction|motivation|overview",
    "related": r"related work|prior work|background",
    "method": r"method|approach|model|algorithm|framework|architecture|proposed|formulation|technique",
    "experiment": r"experiment|result|evaluation|empirical|ablation|benchmark",
    "limitation": r"limitation|future work",
    "discussion": r"discussion",
    "conclusion": r"conclusion|concluding|summary",
}

_HREF_RE = re.compile(r"\\href\s*\{[^}]*\}\s*\{([^}]*)\}")  # keep visible text
_URLCMD_RE = re.compile(r"\\url\s*\{[^}]*\}")
_BARE_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_DOI_RE = re.compile(r"\bdoi:\s*\S+", re.I)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


_LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "ft", "ﬆ": "st"}


def clean_source_text(text: str) -> str:
    """Definite-token scrub of raw paper text: remove literal URLs / hrefs / DOIs /
    emails, and normalize unambiguous encoding tokens (PDF ligatures, TeX quotes).
    Semantic cleaning (repo statements, cross-refs, LaTeX, typos) is the LLM's job
    during answer construction."""
    if not text:
        return text
    for lig, plain in _LIGATURES.items():
        text = text.replace(lig, plain)
    text = text.replace("``", '"').replace("''", '"')
    text = _HREF_RE.sub(r"\1", text)
    text = _URLCMD_RE.sub("", text)
    text = _BARE_URL_RE.sub("", text)
    text = _DOI_RE.sub("", text)
    text = _EMAIL_RE.sub("", text)
    # light tidy only — remove the empty brackets a link leaves behind and fix the
    # spacing/punctuation around the gap. Any small residual fragment (e.g. a stray
    # "available at .") is left for the LLM's copy-edit to smooth; being more
    # aggressive here risks deleting real sentence content.
    text = re.sub(r"\(\s*\)|\[\s*\]|<\s*>", "", text)
    text = re.sub(r"\s+([.,;:)])", r"\1", text)  # space before punctuation from removals
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def section_role(title: str) -> str | None:
    for role, pat in SECTION_ROLE_PATTERNS.items():
        if re.search(pat, title or "", re.I):
            return role
    return None


def blocks_for_role(blocks: list[dict[str, str]], role: str) -> list[dict[str, str]]:
    out = []
    for b in blocks:
        r = section_role(b.get("section", ""))
        if (
            r == role
            or (role == "discussion" and r in {"discussion", "limitation", "conclusion"})
            or (role == "limitation" and r in {"limitation", "discussion", "conclusion"})
        ):
            out.append(b)
    return out


def _block_position(block: dict[str, str]) -> int:
    match = re.fullmatch(r"b(\d+)", block.get("block_id", ""))
    return int(match.group(1)) if match else 10**9


def _spread_blocks(blocks: list[dict[str, str]], max_chars: int) -> list[dict[str, str]]:
    """Keep broad paper coverage under a character budget instead of taking only
    the first blocks. This is important for late experiments/conclusions."""
    if not blocks or max_chars <= 0:
        return []
    blocks = sorted(blocks, key=_block_position)
    if sum(len(b["text"]) for b in blocks) <= max_chars:
        return blocks
    lengths = sorted(max(1, len(b["text"])) for b in blocks)
    typical = lengths[len(lengths) // 2]
    count = min(len(blocks), max(1, max_chars // max(500, typical)))
    while count >= 1:
        if count == 1:
            indices = [0]
        else:
            indices = sorted({round(i * (len(blocks) - 1) / (count - 1)) for i in range(count)})
        selected = [blocks[i] for i in indices]
        if sum(len(b["text"]) for b in selected) <= max_chars:
            return selected
        count -= 1
    return []


def _select_role_blocks(
    blocks: list[dict[str, str]], roles: tuple[str, ...], max_chars: int
) -> list[dict[str, str]]:
    """Allocate evidence across requested roles, then spend spare budget in paper
    order. This avoids an early-section-only anchor while preserving source order."""
    groups = [(role, blocks_for_role(blocks, role)) for role in roles]
    groups = [(role, items) for role, items in groups if items]
    if not groups:
        return []
    per_role = max(2200, max_chars // len(groups))
    chosen_by_id: dict[str, dict[str, str]] = {}
    for _role, items in groups:
        for block in _spread_blocks(items, per_role):
            chosen_by_id[block["block_id"]] = block
    used = sum(len(b["text"]) for b in chosen_by_id.values())
    candidate_by_id = {
        b["block_id"]: b
        for _role, items in groups
        for b in items
        if b["block_id"] not in chosen_by_id
    }
    candidates = sorted(candidate_by_id.values(), key=_block_position)
    for block in candidates:
        if used + len(block["text"]) > max_chars:
            continue
        chosen_by_id[block["block_id"]] = block
        used += len(block["text"])
    return sorted(chosen_by_id.values(), key=_block_position)


def _anchor_text(abstract: str, selected: list[dict[str, str]]) -> str:
    parts = [abstract.strip()] if abstract.strip() else []
    parts.extend(block["text"].strip() for block in selected if block["text"].strip())
    return "\n\n".join(parts).strip()


def build_anchor(
    kind: str, paper: dict[str, Any], blocks: list[dict[str, str]]
) -> tuple[str, str, list[str]] | None:
    """Return (anchor_text, label, exact block ids) or None.

    Long-form/C-family anchors deliberately gather evidence across the paper. The
    role budgets keep late sections in scope even for very long sources.
    """
    abstract = (paper.get("abstract") or "").strip()
    if kind == "abstract":
        return (abstract, "abstract", []) if len(abstract) >= 200 else None
    if kind == "abstract_intro":
        selected = _select_role_blocks(blocks, ("intro",), 18000)
        text = _anchor_text(abstract, selected)
        return (
            (text, "abstract+introduction", [b["block_id"] for b in selected]) if abstract else None
        )

    broad_specs: dict[str, tuple[tuple[str, ...], int, str, bool, int]] = {
        "paper_summary": (
            ("intro", "method", "experiment", "discussion", "conclusion"),
            36000,
            "whole-paper evidence",
            True,
            1800,
        ),
        "limitations_full": (
            ("method", "experiment", "limitation", "discussion", "conclusion"),
            36000,
            "whole-paper assumptions+evidence+limitations",
            True,
            1600,
        ),
        "results_full": (
            ("method", "experiment", "discussion", "conclusion"),
            36000,
            "whole-paper method+results+discussion",
            False,
            1600,
        ),
        "repro_full": (
            ("method", "experiment", "discussion"),
            40000,
            "whole-paper method+experiment details",
            False,
            1800,
        ),
        "proposal_full": (
            ("intro", "method", "experiment", "limitation", "conclusion"),
            40000,
            "whole-paper proposal evidence",
            True,
            1800,
        ),
        "decision_full": (
            ("intro", "method", "experiment", "limitation", "conclusion"),
            40000,
            "whole-paper decision evidence",
            True,
            1800,
        ),
        "reading_full": (
            ("intro", "related", "discussion", "conclusion"),
            36000,
            "whole-paper field framing",
            True,
            1400,
        ),
        "adoption_full": (
            ("intro", "method", "experiment", "limitation", "conclusion"),
            36000,
            "whole-paper capability+evidence+impact",
            True,
            1600,
        ),
        "outline_full": (
            ("intro", "method", "experiment", "related", "discussion", "conclusion"),
            43000,
            "whole-paper argument structure",
            True,
            2200,
        ),
        "method_experiment": (("method", "experiment"), 30000, "method+experiment", False, 500),
    }
    if kind in broad_specs:
        roles, budget, label, include_abstract, minimum = broad_specs[kind]
        selected = _select_role_blocks(blocks, roles, budget)
        text = _anchor_text(abstract if include_abstract else "", selected)
        return (text, label, [b["block_id"] for b in selected]) if len(text) >= minimum else None

    role = "discussion" if kind == "discussion" else kind
    selected = _select_role_blocks(blocks, (role,), 22000)
    if not selected:
        return None
    text = _anchor_text("", selected)
    minimum = 500 if role == "discussion" else 300
    return (text, kind, [b["block_id"] for b in selected]) if len(text) >= minimum else None


def build_material(
    material_spec: str,
    paper_text: str,
    blocks: list[dict[str, str]],
    preferred_block_ids: list[str] | None = None,
) -> tuple[str, list[str], str]:
    if material_spec == "none":
        return "", [], "none"
    if material_spec == "full_paper":
        return paper_text, [], "full_paper"
    if preferred_block_ids:
        lookup = {block["block_id"]: block for block in blocks}
        missing = [block_id for block_id in preferred_block_ids if block_id not in lookup]
        if missing:
            raise ValueError(f"anchor block ids missing from paper blocks: {missing}")
        chosen = sorted((lookup[block_id] for block_id in preferred_block_ids), key=_block_position)
        rendered = render_paper_with_block_markers(chosen)
        if len(rendered) > 50000:
            raise ValueError(f"anchored training excerpt exceeds 50000 chars: {len(rendered)}")
        return rendered, [b["block_id"] for b in chosen], "excerpt"
    role = material_spec.split(":", 1)[1]
    if role == "any":
        chosen = _spread_blocks(blocks, 18000)
    elif role == "method_experiment":
        chosen = _select_role_blocks(blocks, ("method", "experiment"), 22000)
    elif role == "wide":
        chosen = _spread_blocks(blocks, 26000)
    else:
        chosen = _select_role_blocks(blocks, (role,), 18000)
    if not chosen:
        raise ValueError(f"no evidence blocks for required material role: {role}")
    ids = [b["block_id"] for b in chosen]
    return render_paper_with_block_markers(chosen), ids, "excerpt"
