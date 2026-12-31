"""Section boundaries and verbatim evidence shared by SciPAW and SFT."""

import re
from typing import Any

EVIDENCE_BLOCK_MIN_CHARS = 500
EVIDENCE_BLOCK_MAX_CHARS = 2200
SECTION_PATTERN = re.compile(
    r"\\(?P<kind>section|subsection|subsubsection)\*?\s*(?:\[[^\]]*\])?\s*\{(?P<title>[^{}]{1,200})\}",
    flags=re.IGNORECASE,
)


def section_outline(latex: str) -> list[dict[str, Any]]:
    matches = list(SECTION_PATTERN.finditer(latex or ""))
    outline = []
    for index, match in enumerate(matches):
        title = re.sub(r"\s+", " ", match.group("title")).strip()
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(latex)
        outline.append(
            {
                "kind": match.group("kind").lower(),
                "title": title[:120],
                "start": start,
                "end": end,
                "chars": max(0, end - start),
            }
        )
    return outline


def _split_long_paragraph(paragraph: str) -> list[str]:
    """Hard-split paragraphs that exceed the block size cap.

    Dense LaTeX sometimes has no blank lines for 10k+ characters; without this,
    a single paragraph becomes an oversized block that no excerpt selection can
    legally include. Split at newline / sentence boundaries near the cap.
    """
    if len(paragraph) <= EVIDENCE_BLOCK_MAX_CHARS:
        return [paragraph]
    pieces: list[str] = []
    rest = paragraph
    while len(rest) > EVIDENCE_BLOCK_MAX_CHARS:
        window = rest[:EVIDENCE_BLOCK_MAX_CHARS]
        cut = max(window.rfind("\n"), window.rfind(". "))
        cut = cut + 1 if cut >= EVIDENCE_BLOCK_MIN_CHARS else EVIDENCE_BLOCK_MAX_CHARS
        pieces.append(rest[:cut])
        rest = rest[cut:]
    if rest.strip():
        pieces.append(rest)
    return pieces


def build_evidence_blocks(paper_text: str, outline: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Split the paper body into numbered evidence blocks at paragraph boundaries.

    Excerpt tasks reference these blocks by id instead of copying text, so excerpts
    are verbatim by construction and every excerpt carries span ids.
    """
    # Span each top-level section to the START OF THE NEXT SECTION, not to the
    # outline entry's own end (which stops at the first subsection and would
    # silently drop all subsection content).
    sections = [item for item in outline if item["kind"] == "section"]
    spans: list[tuple[str, int, int]] = []
    if sections:
        if sections[0]["start"] > 0:
            spans.append(("front matter", 0, sections[0]["start"]))
        for index, item in enumerate(sections):
            end = sections[index + 1]["start"] if index + 1 < len(sections) else len(paper_text)
            spans.append((item["title"], item["start"], end))
    else:
        spans.append(("body", 0, len(paper_text)))
    blocks: list[dict[str, str]] = []
    for title, start, end in spans:
        section_text = paper_text[start:end]
        paragraphs = [
            piece
            for p in re.split(r"\n\s*\n", section_text)
            if p.strip()
            for piece in _split_long_paragraph(p)
        ]
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if (
                current
                and len(candidate) > EVIDENCE_BLOCK_MAX_CHARS
                and len(current) >= EVIDENCE_BLOCK_MIN_CHARS
            ):
                blocks.append({"section": title, "text": current})
                current = paragraph
            else:
                current = candidate
        if current:
            if (
                blocks
                and blocks[-1]["section"] == title
                and len(current) < EVIDENCE_BLOCK_MIN_CHARS
            ):
                blocks[-1]["text"] += "\n\n" + current
            else:
                blocks.append({"section": title, "text": current})
    for index, block in enumerate(blocks, start=1):
        block["block_id"] = f"b{index}"
    return blocks


def render_paper_with_block_markers(blocks: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"[[BLOCK {block['block_id']} | {block['section']}]]\n{block['text']}" for block in blocks
    )
