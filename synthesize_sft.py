"""Construct source-grounded SFT examples in the three reported families."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from common import (
    RESULTS_ROOT,
    JsonlAppender,
    LLMClient,
    read_jsonl,
    require_prompt_budget,
    run_logged,
)
from prompts import (
    SFT_SEMANTIC_JUDGE_PROMPT,
    sft_deliberation_prompt,
    sft_qa_answer_prompt,
    sft_recompose_answer_prompt,
    sft_reverse_request_prompt,
    sft_rewrite_answer_prompt,
)
from evidence import build_evidence_blocks, section_outline
from sft_material import build_anchor, build_material, clean_source_text
from sft_checks import FIGREF_RE, LATEX_RE, URL_RE, has_synthesis_leak
from task_catalog import TASKS, TaskSpec

# ==================== Configuration ====================

INPUT_JSONL = RESULTS_ROOT / "papers.sft_balanced.jsonl"
ACCEPTED_JSONL = RESULTS_ROOT / "sft.accepted.jsonl"
REJECTED_JSONL = RESULTS_ROOT / "sft.rejected.jsonl"
GENERATOR_MODEL = os.environ.get("SFT_GENERATOR_MODEL", "Qwen3.6-27B")
GENERATOR_TOKENIZER = os.environ.get("SFT_GENERATOR_TOKENIZER", GENERATOR_MODEL)
JUDGE_MODEL = os.environ.get("SFT_JUDGE_MODEL", "semantic-judge")
TASKS_PER_PAPER = 3
SEED = int(os.environ.get("SFT_SEED", "20260713"))
MAX_CONCURRENCY = 64
MAX_IN_FLIGHT = MAX_CONCURRENCY * 3
MIN_QUALITY_SCORE = 9
MAX_MATERIAL_CHARS = 360_000
MAX_CONTEXT_TOKENS = 131_072
MAX_OUTPUT_TOKENS = 32_768


AUDIENCES = (
    "researchers in the same field",
    "a cross-disciplinary scientific audience",
    "graduate students",
    "technical decision makers",
    "non-specialist readers",
)
PERSONAS = (
    "a paper author",
    "a research collaborator",
    "a lab lead",
    "a reviewer",
    "a research engineer",
)
THINK_ENTRIES = (
    "start from the user's underlying purpose and why the artifact is needed",
    "start from the scientific content and how its central points fit together",
    "start from the visible constraints and plan how to satisfy each one",
    "start from the audience and decide what they need to understand or decide",
)
FORMAT_COMPLEXITIES = (0, 1, 2, 3, 4, 5)
# Production sampling prior for format-contract levels 0..5.  The accepted
# distribution is an outcome of generation and filtering, not a sampling prior.
FORMAT_WEIGHTS = (29, 27, 22, 11, 8, 3)
EXTENDED_LENGTH_PROBABILITY = 0.12

ACTIONABLE_EXPERIMENT_SECTION_RE = re.compile(
    r"\b(?:experiment(?:s|al)?|evaluation|empirical|simulation|benchmark(?:s|ing)?|"
    r"case stud(?:y|ies)|implementation|measurement(?:s)?|user stud(?:y|ies)|dataset(?:s)?|"
    r"numerical\s+(?:experiment(?:s)?|result(?:s)?|evaluation|stud(?:y|ies)|simulation(?:s)?))\b",
    re.IGNORECASE,
)
GENERIC_RESULTS_SECTION_RE = re.compile(
    r"^(?:main\s+)?results?(?:\s+and\s+(?:analysis|discussion))?$",
    re.IGNORECASE,
)
NONEXPERIMENT_VARIANTS: dict[str, tuple[str, ...]] = {
    "field_extraction": ("extract methods or components and what each does",),
    "entity_relation_extraction": (
        "entities of types Method, Model, and Technique",
        "a mixed type set drawn from Method, Dataset, Task, Metric, Model, and Baseline",
    ),
    "full_paper_structured_extraction": (
        "extract method_components, component_roles, inputs, and outputs",
        "extract assumptions, tested_scope, stated_limitations, and future_directions",
    ),
}
SHORT_VARIANT_LENGTH_RULES: tuple[tuple[str, tuple[int, int]], ...] = (
    (r"two-sentence", (35, 100)),
    (r"one[- ]sentence|single sentence|roughly 20-word", (15, 40)),
    (r"40-60 word|50-word", (40, 65)),
    (r"80-word", (70, 95)),
    (r"under 280 characters|single-tweet", (20, 50)),
    (r"three-line|headline line plus two", (45, 130)),
    (r"headline sentence plus three|headline plus the three", (50, 160)),
    (r"slide-title outline", (30, 100)),
)
COMPACT_STRUCTURE_RE = re.compile(
    r"checklist|compact .*list|numbered .*list|faq|glossary|card|outline|"
    r"step-by-step recipe|three open questions",
    re.IGNORECASE,
)
COMPLEX_FORMAT_TASKS = {
    "motivation_recast", "method_walkthrough", "results_recap", "limitations_note",
    "layperson_explainer", "repro_checklist", "results_reading_closedbook",
    "limitations_note_longform", "results_recap_longform", "repro_checklist_longform",
    "followup_research_plan", "decision_memo", "reading_map", "adoption_brief",
    "paper_outline_reconstruction",
}

SECTION_SCHEMAS = {
    "motivation_recast": (
        "Problem Context", "Research Gap", "Approach", "Contributions",
    ),
    "method_walkthrough": (
        "Overview", "Definitions and Inputs", "Core Procedure", "Design Rationale",
    ),
    "results_recap": (
        "Evaluation Setup", "Main Comparisons", "Detailed Evidence", "Takeaway",
    ),
    "limitations_note": (
        "Scope and Assumptions", "Current Limitations", "Open Questions", "Future Work",
    ),
    "layperson_explainer": (
        "The Problem", "The Core Idea", "How It Works", "Why It Matters",
    ),
    "repro_checklist": (
        "Prerequisites", "Setup", "Implementation", "Validation",
    ),
    "followup_research_plan": (
        "Motivation", "Research Aims", "Technical Approach", "Evaluation Plan", "Risks",
    ),
    "decision_memo": (
        "Decision Context", "Technical Evidence", "Tradeoffs", "Risks", "Recommendation",
    ),
    "reading_map": (
        "Scope", "Major Themes", "Research Directions", "Evidence Landscape", "Open Problems",
    ),
    "adoption_brief": (
        "Capability", "Evidence", "Adoption Conditions", "Risks", "Recommendation",
    ),
    "paper_outline_reconstruction": (
        "Abstract Plan", "Introduction", "Method", "Evaluation", "Discussion", "Conclusion",
    ),
}


_thread_state = threading.local()
_tokenizer_lock = threading.Lock()
_generator_tokenizer: Any | None = None


def generation_tokenizer() -> Any:
    global _generator_tokenizer
    if _generator_tokenizer is None:
        with _tokenizer_lock:
            if _generator_tokenizer is None:
                from transformers import AutoTokenizer

                _generator_tokenizer = AutoTokenizer.from_pretrained(
                    GENERATOR_TOKENIZER, trust_remote_code=False
                )
    return _generator_tokenizer


def complete_generator(prompt: str, *, expect_json: bool = False) -> Any:
    require_prompt_budget(
        generation_tokenizer(),
        prompt,
        context_tokens=MAX_CONTEXT_TOKENS,
        output_tokens=MAX_OUTPUT_TOKENS,
        stage="sft_generation",
    )
    llm = generator_client()
    return llm.complete_json(prompt) if expect_json else llm.complete(prompt)


def generator_client() -> LLMClient:
    value = getattr(_thread_state, "generator", None)
    if value is None:
        value = LLMClient(
            GENERATOR_MODEL,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            enable_thinking=True,
            max_tokens=MAX_OUTPUT_TOKENS,
            endpoint="SFT_GENERATOR",
        )
        _thread_state.generator = value
    return value


def judge_client() -> LLMClient:
    value = getattr(_thread_state, "judge", None)
    if value is None:
        value = LLMClient(
            JUDGE_MODEL,
            temperature=0.0,
            top_p=1.0,
            max_tokens=2_000,
            reasoning_effort="medium",
            endpoint="SFT_JUDGE",
        )
        _thread_state.judge = value
    return value


def weighted_sample_without_replacement(
    rng: random.Random, names: list[str], weights: list[float], count: int
) -> list[str]:
    if count < 1 or count > len(names):
        raise ValueError(f"Invalid sample count {count} for {len(names)} candidates")
    ranked: list[tuple[float, str]] = []
    for name, weight in zip(names, weights, strict=True):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Task weight must be finite and positive: {name}={weight}")
        # Exponential-race keys give an exact weighted sample without replacement.
        key = -math.log(max(rng.random(), 1e-300)) / weight
        ranked.append((key, name))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [name for _, name in ranked[:count]]


def has_experimental_evidence(paper: dict[str, Any]) -> bool:
    titles = [str(section.get("title") or "").strip() for section in paper["sections"]]
    if any(ACTIONABLE_EXPERIMENT_SECTION_RE.search(title) for title in titles):
        return True
    has_generic_results = any(GENERIC_RESULTS_SECTION_RE.fullmatch(title) for title in titles)
    body = str(paper["content"])
    return has_generic_results and ("\\begin{tabular" in body or "\\begin{table" in body)


def applicable_variants(spec: TaskSpec, task_type: str, experiment_ok: bool) -> tuple[str, ...]:
    if experiment_ok or task_type not in NONEXPERIMENT_VARIANTS:
        return spec.variants
    allowed = set(NONEXPERIMENT_VARIANTS[task_type])
    selected = tuple(variant for variant in spec.variants if variant in allowed)
    if not selected:
        raise ValueError(f"No non-experiment variant remains for {task_type}")
    return selected


def canonical_hash(fields: dict[str, Any]) -> str:
    data = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def stable_seed(value: str) -> int:
    return int(hashlib.sha256(value.encode()).hexdigest()[:16], 16)


# Each historical batch had its own manifest. For a new run derive a stable
# default from the local configuration, or supply the archived fingerprint.
RUN_FINGERPRINT = os.environ.get("SFT_RUN_FINGERPRINT") or canonical_hash({
    "seed": SEED, "generator": GENERATOR_MODEL, "tasks_per_paper": TASKS_PER_PAPER,
    "tasks": [(name, spec.weight) for name, spec in TASKS.items()],
})


def prepare_paper(paper: dict[str, Any]) -> dict[str, Any]:
    body = clean_source_text(paper["content"].strip())
    abstract = clean_source_text((paper.get("abstract") or "").strip())
    outline = section_outline(body)
    blocks = build_evidence_blocks(body, outline)
    if not blocks:
        raise ValueError(f"No evidence blocks for {paper['id']}")
    return {
        **paper, "content": body, "abstract": abstract, "_blocks": blocks,
        "sections": outline or paper.get("sections", []),
        "_paper_uid": canonical_hash({
            "id": paper["id"], "title": paper.get("title"), "abstract": abstract, "content": body,
        })[:24],
    }


def select_task_types(
    paper: dict[str, Any], *, run_fingerprint: str = RUN_FINGERPRINT,
    prior_attempts: Iterable[str] = (),
) -> list[str]:
    """Draw the remaining tasks for a paper. Prior attempts include rejected jobs."""
    if "_blocks" not in paper:
        paper = prepare_paper(paper)
    prior = set(prior_attempts)
    if prior.difference(TASKS) or len(prior) > TASKS_PER_PAPER:
        raise ValueError(f"Invalid prior task types for {paper['id']}")
    needed = TASKS_PER_PAPER - len(prior)
    if not needed:
        return []
    rng = random.Random(stable_seed(f"{run_fingerprint}:{paper['_paper_uid']}:plan"))
    experiment = has_experimental_evidence(paper)
    names = []
    for name, spec in TASKS.items():
        if spec.needs_experiment and not experiment:
            continue
        if spec.family == "B":
            try:
                build_material(spec.material_spec, paper["content"], paper["_blocks"])
            except ValueError:
                continue
        elif build_anchor(spec.anchor, paper, paper["_blocks"]) is None:
            continue
        names.append(name)
    rng.shuffle(names)
    names = [name for name in names if name not in prior]
    if len(names) < needed:
        raise ValueError(f"Too few suitable tasks for {paper['id']}: {len(names)} of {needed}")
    return weighted_sample_without_replacement(
        rng, names, [TASKS[name].weight for name in names], needed
    )


def material_for(paper: dict[str, Any], spec: TaskSpec, mode: str) -> tuple[str, str]:
    if "_blocks" not in paper:
        paper = prepare_paper(paper)
    blocks = paper["_blocks"]
    if spec.family == "B":
        material, _, actual_mode = build_material(spec.material_spec, paper["content"], blocks)
        evidence = material
    else:
        anchor = build_anchor(spec.anchor, paper, blocks)
        if anchor is None:
            raise ValueError(f"Missing evidence for {spec.anchor}")
        evidence, _, ids = anchor
        material, _, actual_mode = build_material(spec.material_spec, paper["content"], blocks, ids)
    if not evidence.strip() or mode != actual_mode:
        raise ValueError("Missing evidence or incompatible context mode")
    if max(len(material), len(evidence)) > MAX_MATERIAL_CHARS:
        raise ValueError("Selected source exceeds the construction context")
    return material, evidence


def assemble_request(query: str, material: str, rng: random.Random) -> str:
    if not material:
        return query
    return rng.choice([
        query + "\n\n---\nPaper material:\n" + material,
        "Here is material from a paper:\n\n" + material + "\n\n---\n" + query,
        query + "\n\nPaper excerpt(s) attached below:\n\n" + material,
    ])


def fixed_variant_length(variant: str) -> tuple[int, int] | None:
    for pattern, band in SHORT_VARIANT_LENGTH_RULES:
        if re.search(pattern, variant, re.IGNORECASE):
            return band
    return None


def sample_format_complexity(task_type: str, variant: str, rng: random.Random) -> int:
    if fixed_variant_length(variant):
        return 0
    lower = variant.casefold()
    inherent_markers = (
        "question / approach / finding", "problem / idea / evidence",
        "headline line plus two", "exactly", "json", "three open questions",
    )
    if any(marker in lower for marker in inherent_markers):
        return 0
    if task_type not in COMPLEX_FORMAT_TASKS:
        return 0 if rng.random() < 0.65 else 1
    return rng.choices(FORMAT_COMPLEXITIES, weights=FORMAT_WEIGHTS, k=1)[0]


def plan_answer_length(
    spec: TaskSpec,
    variant: str,
    source_text: str,
    rng: random.Random,
    *,
    force_long: bool = False,
) -> dict[str, Any]:
    fixed = fixed_variant_length(variant)
    if fixed:
        low, high = fixed
        tier = "short-fixed"
    else:
        compact = bool(COMPACT_STRUCTURE_RE.search(variant))
        extended_probability = 0.20 if force_long else EXTENDED_LENGTH_PROBABILITY
        use_extended = bool(
            spec.extended_length_band
            and (force_long or not compact)
            and rng.random() < extended_probability
        )
        if use_extended:
            low, high = spec.extended_length_band or spec.length_bands[1]
            tier = "extended"
        else:
            use_long = force_long or (not compact and rng.random() < 0.60)
            low, high = spec.length_bands[1 if use_long else 0]
            tier = "long" if use_long else "standard"

    source_words = max(1, word_count(source_text))
    if not fixed:
        if spec.family == "C":
            capacity = int(source_words * 1.35) + 100
        elif spec.relation == "transform":
            capacity = int(source_words * 1.15)
        elif spec.relation == "generate":
            capacity = int(source_words * 1.35) + 50
        else:
            capacity = int(source_words * 0.95)
        high = min(high, max(40, capacity))
        if low > int(source_words * 0.75):
            ratio = 0.65 if spec.family == "C" else 0.55
            low = max(25, int(source_words * ratio))
        if high < low:
            low = max(25, int(high * 0.68))
        low = max(25, 25 * round(low / 25))
        high = max(low + 25, 25 * round(high / 25))
    return {
        "min_words": int(low),
        "max_words": int(high),
        "tier": tier,
        "source_words": source_words,
    }


def sampled_format_plan(complexity: int, task_type: str, rng: random.Random) -> list[str]:
    if task_type == "one_sentence_tldr":
        return ["Write exactly one sentence."]
    if complexity == 0:
        return []
    headings = SECTION_SCHEMAS.get(task_type)
    candidates = [
        (
            "Use these exact Markdown H2 headings in this order: "
            + "; ".join(headings)
            if headings
            else "Use descriptive Markdown H2 headings in a logical order."
        ),
        f"Use exactly {rng.randint(3, 7)} numbered main items.",
        f"Use exactly {rng.randint(3, 8)} bullet items in the requested list.",
        f"Use exactly {rng.randint(3, 7)} substantive paragraphs.",
        (
            f"Include one Markdown table with exactly {rng.randint(3, 6)} rows "
            f"including its header and {rng.randint(2, 5)} columns."
        ),
        "End with the exact line: End of response.",
    ]
    rng.shuffle(candidates)
    return candidates[:complexity]


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def markdown_headings(text: str) -> list[str]:
    result = []
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            result.append(match.group(1).strip())
    return result


def markdown_tables(text: str) -> list[tuple[int, int]]:
    lines = text.splitlines()
    tables: list[tuple[int, int]] = []
    for index in range(len(lines) - 1):
        if "|" not in lines[index] or not re.match(r"^\s*\|?\s*:?-+", lines[index + 1]):
            continue
        columns = len(lines[index].strip(" |").split("|"))
        rows = 1
        for line in lines[index + 2 :]:
            if "|" not in line:
                break
            rows += 1
        tables.append((rows, columns))
    return tables


def section_bullet_counts(text: str) -> list[tuple[str, int]]:
    counts: list[tuple[str, int]] = []
    current_heading = ""
    current_count = 0
    for line in text.splitlines() + ["# END"]:
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if heading:
            if current_heading and current_count >= 2:
                counts.append((current_heading, current_count))
            current_heading = heading.group(1).strip()
            current_count = 0
        elif re.match(r"^\s*[-*+]\s+\S", line):
            current_count += 1
    return counts


def paragraph_count(text: str) -> int:
    return sum(
        bool(block.strip())
        for block in re.split(r"\n\s*\n", text.strip())
        if not re.match(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\|)", block)
    )


def realized_contract(answer: str, proposed_plan: list[str]) -> list[dict[str, Any]]:
    """Record only requirements that the completed answer demonstrably satisfies."""

    if not proposed_plan:
        return []
    contract: list[dict[str, Any]] = []
    count = word_count(answer)
    if count >= 80:
        margin = max(20, round(count * 0.08))
        contract.append({"kind": "word_range", "minimum": max(1, count - margin), "maximum": count + margin})
    headings = markdown_headings(answer)
    if len(headings) >= 2:
        contract.append({"kind": "headings_in_order", "values": headings})
    per_section = section_bullet_counts(answer)
    if per_section:
        contract.append({"kind": "section_bullet_counts", "values": per_section})
    tables = markdown_tables(answer)
    if tables:
        contract.append({"kind": "table_dimensions", "rows": tables[0][0], "columns": tables[0][1]})
    bullets = sum(bool(re.match(r"^\s*[-*+]\s+\S", line)) for line in answer.splitlines())
    if bullets >= 2:
        contract.append({"kind": "bullet_count", "value": bullets})
    numbered = sum(bool(re.match(r"^\s*\d+[.)]\s+\S", line)) for line in answer.splitlines())
    if numbered >= 2:
        contract.append({"kind": "numbered_item_count", "value": numbered})
    paragraphs = paragraph_count(answer)
    if paragraphs >= 2:
        contract.append({"kind": "paragraph_count", "value": paragraphs})
    if answer.rstrip().endswith("End of response."):
        contract.append({"kind": "fixed_ending", "value": "End of response."})
    maximum = min(5, max(1, len(proposed_plan)))
    preferred_kinds: list[str] = []
    for instruction in proposed_plan:
        lowered = instruction.casefold()
        if "heading" in lowered:
            preferred_kinds.append("headings_in_order")
        if "number" in lowered:
            preferred_kinds.append("numbered_item_count")
        if "bullet" in lowered:
            preferred_kinds.extend(("section_bullet_counts", "bullet_count"))
        if "table" in lowered:
            preferred_kinds.append("table_dimensions")
        if "paragraph" in lowered:
            preferred_kinds.append("paragraph_count")
        if "ending" in lowered or "end with" in lowered:
            preferred_kinds.append("fixed_ending")
    selected: list[dict[str, Any]] = []
    for kind in preferred_kinds + [item["kind"] for item in contract]:
        item = next((candidate for candidate in contract if candidate["kind"] == kind), None)
        if item is not None and item not in selected:
            selected.append(item)
        if len(selected) == maximum:
            break
    return selected


def contract_text(contract: list[dict[str, Any]]) -> str:
    if not contract:
        return "No rigid format requirement."
    lines: list[str] = []
    for item in contract:
        kind = item["kind"]
        if kind == "word_range":
            lines.append(f"Use {item['minimum']}-{item['maximum']} words.")
        elif kind == "headings_in_order":
            lines.append("Use these headings in order: " + "; ".join(item["values"]) + ".")
        elif kind == "bullet_count":
            lines.append(f"Include exactly {item['value']} bullet items.")
        elif kind == "section_bullet_counts":
            details = "; ".join(f"{heading}: {count} bullets" for heading, count in item["values"])
            lines.append("Use these exact per-section bullet counts: " + details + ".")
        elif kind == "numbered_item_count":
            lines.append(f"Include exactly {item['value']} numbered items.")
        elif kind == "paragraph_count":
            lines.append(f"Use exactly {item['value']} substantive paragraphs.")
        elif kind == "table_dimensions":
            lines.append(
                f"Include a Markdown table with exactly {item['rows']} rows including the header "
                f"and {item['columns']} columns."
            )
        elif kind == "fixed_ending":
            lines.append(f"End with the exact text: {item['value']}")
        else:
            raise ValueError(f"Unknown contract kind {kind!r}")
    return "\n".join(lines)


def validate_contract(answer: str, contract: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for item in contract:
        kind = item["kind"]
        if kind == "word_range" and not item["minimum"] <= word_count(answer) <= item["maximum"]:
            errors.append("word_range")
        elif kind == "headings_in_order" and markdown_headings(answer) != item["values"]:
            errors.append("headings_in_order")
        elif kind == "bullet_count":
            count = sum(bool(re.match(r"^\s*[-*+]\s+\S", x)) for x in answer.splitlines())
            if count != item["value"]:
                errors.append("bullet_count")
        elif kind == "section_bullet_counts":
            if section_bullet_counts(answer) != [tuple(value) for value in item["values"]]:
                errors.append("section_bullet_counts")
        elif kind == "numbered_item_count":
            count = sum(bool(re.match(r"^\s*\d+[.)]\s+\S", x)) for x in answer.splitlines())
            if count != item["value"]:
                errors.append("numbered_item_count")
        elif kind == "paragraph_count" and paragraph_count(answer) != item["value"]:
            errors.append("paragraph_count")
        elif kind == "table_dimensions":
            if (item["rows"], item["columns"]) not in markdown_tables(answer):
                errors.append("table_dimensions")
        elif kind == "fixed_ending" and not answer.rstrip().endswith(item["value"]):
            errors.append("fixed_ending")
    return errors


def repair_text(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def repetition_ratio(text: str, n: int = 4) -> float:
    """Fraction of duplicate n-grams (0 = all unique, →1 = degenerative looping).

    A now-uncapped think can drift into repetition; this quantifies it (REER's
    "degenerative looping" filter). Recorded as a diagnostic, not a hard gate."""
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if len(grams) < n:
        return 0.0
    return round(1 - len(set(grams)) / len(grams), 3)


def untraced_numbers(answer: str, evidence: str) -> list[str]:
    """Check numeric claims against the request, anchor and attached material."""
    answer = re.sub(r"(?m)^(\s*#{0,4}\s*)\d+(?:\.\d+)*\.?\s+(?=[A-Z(])", r"\1", answer)
    numbers = re.compile(r"\d+\.\d+|\d{2,}")
    return sorted(set(numbers.findall(answer)) - set(numbers.findall(evidence)))


def mechanical_errors(
    user: str,
    deliberation: str,
    answer: str,
    contract: list[dict[str, Any]],
    evidence: str = "",
    json_answer: bool = False,
    *,
    open_ended: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not all(x.strip() for x in (user, deliberation, answer)):
        errors.append("empty_turn")
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", user + deliberation + answer):
        errors.append("control_character")
    if any(re.search(r"<\|(?:im_start|im_end|endoftext)\|>", x) for x in (user, deliberation, answer)):
        errors.append("control_token")
    # Inline code can name the opening tag. A closing delimiter anywhere
    # would still split the target early in a reasoning-aware reader.
    if any(re.search(r"</think>|<think>", part.replace("`<think>`", ""))
           for part in (deliberation, answer)):
        errors.append("embedded_reasoning_tag")
    if LATEX_RE.search(answer) or LATEX_RE.search(deliberation):
        errors.append("unsafe_latex")
    if URL_RE.search(answer):
        errors.append("answer_url")
    if FIGREF_RE.search(answer):
        errors.append("dangling_reference")
    if has_synthesis_leak(deliberation, user):
        errors.append("construction_leakage")
    if evidence and not open_ended and untraced_numbers(answer, evidence + "\n" + user):
        errors.append("untraced_number")
    if json_answer:
        try:
            payload = json.loads(answer)
        except json.JSONDecodeError:
            errors.append("invalid_json_answer")
        else:
            if not isinstance(payload, (dict, list)):
                errors.append("invalid_json_answer_schema")
    errors.extend(validate_contract(answer, contract))
    return sorted(set(errors))


def grounding_tier(
    spec: TaskSpec, context_mode: str, query_style: str | None
) -> str:
    if spec.family == "B":
        return "strict"
    if context_mode == "none" and spec.family == "C":
        return "open"
    return "anchored"


def sample_query_style(
    spec: TaskSpec, context_mode: str, rng: random.Random
) -> str | None:
    if context_mode != "none":
        return None
    if spec.family == "C":
        return rng.choice(("fact_rich", "brief"))
    return "fact_rich"


def semantic_judgment(
    *,
    task_type: str,
    spec: TaskSpec,
    context_mode: str,
    query_style: str | None,
    format_level: int,
    diagnostics: dict[str, Any],
    material: str,
    grounding_reference: str,
    user: str,
    deliberation: str,
    answer: str,
) -> dict[str, Any]:
    grounding = grounding_tier(spec, context_mode, query_style)
    prompt = SFT_SEMANTIC_JUDGE_PROMPT
    values = {
        "task_type": task_type,
        "family": spec.family,
        "context_mode": context_mode,
        "json_answer": str(spec.json_answer).lower(),
        "grounding": grounding,
        "query_style": query_style or "attached_material",
        "format_contract_level": str(format_level),
        "diagnostics": json.dumps(diagnostics, ensure_ascii=False, indent=2),
        "query": user,
        "think": deliberation,
        "answer": answer,
        "material": material or "(none)",
        "grounding_reference": grounding_reference,
    }
    for name, replacement in values.items():
        prompt = prompt.replace("{" + name + "}", replacement)
    value = judge_client().complete_json(prompt)
    expected = {"auto_major_scan", "verdict", "quality", "problems", "summary"}
    if set(value) != expected:
        raise ValueError(f"Semantic judge returned keys {set(value)}, expected {expected}")
    if value["verdict"] not in {"keep", "drop"}:
        raise ValueError("Semantic judge verdict must be keep or drop")
    if not isinstance(value["quality"], int) or not 1 <= value["quality"] <= 10:
        raise ValueError("Semantic judge quality must be an integer in [1, 10]")
    if not isinstance(value["problems"], list):
        raise TypeError("Semantic judge problems must be a list")
    scan = value["auto_major_scan"]
    if not isinstance(scan, dict) or not scan:
        raise TypeError("Semantic judge auto_major_scan must be a non-empty object")
    for name, result in scan.items():
        if not isinstance(result, dict) or set(result) != {"found", "quote"}:
            raise ValueError(f"Invalid automatic-major result for {name}")
        if not isinstance(result["found"], bool) or not isinstance(result["quote"], str):
            raise TypeError(f"Invalid automatic-major value for {name}")
        if result["found"] and result["quote"] not in f"{deliberation}\n{answer}":
            raise ValueError(f"Judge quote for {name} is not verbatim")
    has_major = any(item["found"] for item in scan.values())
    value["major_error"] = has_major
    value["score"] = value["quality"]
    return value


def construct_one(paper: dict[str, Any], task_type: str) -> tuple[bool, dict[str, Any]]:
    spec = TASKS[task_type]
    uid = f"{paper['id']}:{task_type}"
    if "_blocks" not in paper:
        paper = prepare_paper(paper)
    job_id = canonical_hash({
        "run": RUN_FINGERPRINT, "paper_uid": paper["_paper_uid"], "task_type": task_type,
    })
    rng = random.Random(stable_seed(f"{job_id}:sample"))
    mode, = spec.context_modes
    material, evidence = material_for(paper, spec, mode)
    persona = rng.choice(PERSONAS)
    audience = rng.choice(AUDIENCES)
    experiment_ok = has_experimental_evidence(paper)
    variant_template = rng.choice(applicable_variants(spec, task_type, experiment_ok))
    variant = variant_template.format(audience=audience)
    used_audience = "{audience}" in variant_template or "{audience}" in spec.guidance
    guidance = spec.guidance.format(audience=audience, persona=persona)
    complexity = (
        0 if spec.family == "B"
        else sample_format_complexity(task_type, variant, rng)
    )
    format_plan = sampled_format_plan(complexity, task_type, rng)
    length_plan = plan_answer_length(
        spec,
        variant,
        evidence,
        rng,
        force_long=complexity >= 3,
    )

    question_intent = ""
    if spec.family == "B":
        value = complete_generator(
            sft_qa_answer_prompt(
                spec.guidance,
                variant,
                paper["title"],
                evidence,
                persona,
                spec.json_answer,
                task_type,
            ),
            expect_json=True,
        )
        if set(value) != {"query", "answer"}:
            raise ValueError("QA/extraction construction must return query and answer")
        question_intent = value["query"]
        raw_answer = value["answer"]
        answer = (
            json.dumps(raw_answer, ensure_ascii=False, indent=2)
            if isinstance(raw_answer, (dict, list))
            else raw_answer
        )
    elif spec.family == "A":
        answer = complete_generator(
            sft_rewrite_answer_prompt(
                variant,
                guidance,
                evidence,
                length_plan,
                format_plan,
                allow_audience_adaptation=(used_audience or task_type == "layperson_explainer"),
            )
        )
    else:
        answer = complete_generator(
            sft_recompose_answer_prompt(
                variant,
                guidance,
                paper["title"],
                evidence,
                length_plan,
                format_plan,
                spec.strict_source,
            )
        )
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer construction returned no answer")
    answer = repair_text(answer)
    contract = realized_contract(answer, format_plan) if spec.family != "B" else []
    if spec.family == "B":
        request_body = repair_text(question_intent)
        query_style: str | None = None
    else:
        query_style = sample_query_style(spec, mode, rng)
        description = {
            "none": "no attached source material",
            "excerpt": "selected excerpts from the paper",
            "full_paper": "the paper's complete cleaned body, without its abstract",
        }[mode]
        request_payload = complete_generator(
            sft_reverse_request_prompt(
                task_type,
                answer,
                paper["title"],
                spec.anchor or "selected evidence",
                mode,
                description,
                audience if used_audience else "",
                variant,
                contract_text(contract).splitlines() if contract else [],
                query_style or "fact_rich",
                "authorial or third-person voice consistent with the completed answer",
            ),
            expect_json=True,
        )
        if set(request_payload) != {"query"} or not isinstance(request_payload["query"], str):
            raise ValueError("Reverse request construction must return exactly one query string")
        request_body = repair_text(request_payload["query"])
    if not request_body:
        raise ValueError("Request construction returned no request")
    user_message = assemble_request(request_body, material, rng)
    think_payload = complete_generator(
        sft_deliberation_prompt(
            user_message,
            answer,
            mode != "none",
            evidence[:4_000],
            rng.choice(THINK_ENTRIES),
        ),
        expect_json=True,
    )
    if set(think_payload) != {"think"} or not isinstance(think_payload["think"], str):
        raise ValueError("Deliberation construction must return exactly one think string")
    deliberation = repair_text(think_payload["think"])

    # Check the generated turns separately. A paper about an LLM can quote
    # literal token strings or markup in the attached source.
    supply = material + "\n" + evidence
    errors = mechanical_errors(
        request_body,
        deliberation,
        answer,
        contract,
        evidence=supply,
        json_answer=spec.json_answer,
        open_ended=grounding_tier(spec, mode, query_style) == "open",
    )
    if errors:
        return False, {"uid": uid, "paper_id": paper["id"], "task_type": task_type, "stage": "mechanical", "problems": errors}
    diagnostics = {
        "mechanical_errors": errors,
        "think_repetition": repetition_ratio(deliberation),
        "untraced_numbers": untraced_numbers(answer, supply + "\n" + request_body),
        "answer_words": word_count(answer),
        "planned_word_band": [length_plan["min_words"], length_plan["max_words"]],
        "planned_length_tier": length_plan["tier"],
        "realized_contract": contract,
    }
    judgment = semantic_judgment(
        task_type=task_type,
        spec=spec,
        context_mode=mode,
        query_style=query_style,
        format_level=complexity,
        diagnostics=diagnostics,
        material=material,
        grounding_reference=evidence if mode == "none" else "(not needed; material is attached)",
        user=user_message,
        deliberation=deliberation,
        answer=answer,
    )
    if (
        judgment["verdict"] != "keep"
        or judgment["score"] < MIN_QUALITY_SCORE
        or judgment["problems"]
        or judgment["major_error"]
    ):
        return False, {"uid": uid, "paper_id": paper["id"], "task_type": task_type, "stage": "semantic", "judgment": judgment}

    return True, {
        "uid": uid,
        "paper_id": paper["id"],
        "paper_title": paper["title"],
        "categories": paper["categories"].split(),
        "task_type": task_type,
        "family": {"A": "rewriting", "B": "paper_grounded_qa_and_extraction", "C": "reorganization"}[spec.family],
        "context_mode": mode,
        "variant": variant,
        "constraint_spec": contract,
        "format_contract_level": complexity,
        "messages": [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": f"<think>\n{deliberation}\n</think>\n\n{answer}"},
        ],
        "quality": judgment,
    }


def jobs() -> Iterable[tuple[dict[str, Any], str]]:
    done: set[str] = set()
    for path in (ACCEPTED_JSONL, REJECTED_JSONL):
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if row.get("run_fingerprint") != RUN_FINGERPRINT:
                raise ValueError(f"Different SFT run in {path}. Use a fresh output directory.")
            if row["uid"] in done:
                raise ValueError(f"Duplicate SFT attempt: {row['uid']}")
            done.add(row["uid"])
    prior: dict[str, set[str]] = {}
    path = os.environ.get("SFT_PRIOR_ATTEMPTS")
    if path:
        for row in read_jsonl(Path(path)):
            types = prior.setdefault(row["paper_id"], set())
            if row["task_type"] in types:
                raise ValueError(f"Repeated prior attempt for {row['paper_id']}")
            types.add(row["task_type"])
    for paper in read_jsonl(INPUT_JSONL):
        if not isinstance(paper.get("id"), str) or not paper["id"]:
            raise ValueError("SFT source row lacks paper id")
        paper = prepare_paper(paper)
        for task_type in select_task_types(paper, prior_attempts=prior.get(paper["id"], ())):
            if f"{paper['id']}:{task_type}" not in done:
                yield paper, task_type


def run() -> None:
    if not INPUT_JSONL.is_file():
        raise FileNotFoundError(INPUT_JSONL)
    accepted = JsonlAppender(ACCEPTED_JSONL)
    rejected = JsonlAppender(REJECTED_JSONL)
    iterator = iter(jobs())
    in_flight: dict[Future[tuple[bool, dict[str, Any]]], tuple[str, str]] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_IN_FLIGHT:
                try:
                    paper, task_type = next(iterator)
                except StopIteration:
                    break
                future = executor.submit(construct_one, paper, task_type)
                in_flight[future] = (paper["id"], task_type)
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                paper_id, task_type = in_flight.pop(future)
                try:
                    keep, row = future.result()
                except Exception as exc:  # noqa: BLE001 - one failed job is a recorded rejection
                    row = {
                        "uid": f"{paper_id}:{task_type}",
                        "paper_id": paper_id,
                        "task_type": task_type,
                        "stage": "generation",
                        "error": str(exc),
                    }
                    keep = False
                row["run_fingerprint"] = RUN_FINGERPRINT
                (accepted if keep else rejected).append(row)


if __name__ == "__main__":
    run_logged(Path("logs/synthesize_sft.log"), "synthesize_sft", run)
