"""Build the held-out Scientific Paper-Anchored Writing Benchmark (SciPAW-Bench)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from common import (
    RESULTS_ROOT,
    JsonlAppender,
    LLMClient,
    completed_keys,
    normalize_for_matching,
    paw_task_view,
    read_jsonl,
    run_logged,
    write_jsonl,
)
import evidence
from preprocess import canonical_paper_id
from prompts import (
    PAW_GENERATION_PROMPT,
    PAW_PAPER_SCORING_PROMPT,
    PAW_TASK_AUDIT_PROMPT,
    render,
)

# ==================== Configuration ====================

INPUT_JSONL = RESULTS_ROOT / "papers.paw.jsonl"
SFT_SOURCE_JSONL = RESULTS_ROOT / "papers.sft_balanced.jsonl"
SEED_POOL_JSONL = RESULTS_ROOT / "paw.seed_pool_2000.jsonl"
PAPER_SCORES_JSONL = RESULTS_ROOT / "paw.paper_scores.jsonl"
SELECTED_PAPERS_JSONL = RESULTS_ROOT / "paw.selected_papers.jsonl"
CANDIDATE_JSONL = RESULTS_ROOT / "paw_bench.candidates.jsonl"
AUDITED_JSONL = RESULTS_ROOT / "paw_bench.audited.jsonl"
AUDIT_JSONL = RESULTS_ROOT / "paw_bench.audit.jsonl"
BENCHMARK_JSONL = RESULTS_ROOT / "paw_bench.jsonl"
MODEL = os.environ.get("PAW_MODEL", "gpt-5.5")
SEED = 42
ASSIGNMENT_SEED = 20260630
TARGET_SEED_PAPERS = 2_000
TASKS_PER_PAPER = 4
DIRECT_TASKS_PER_PAPER = 2
CONTEXT_TASKS_PER_PAPER = 2
MAX_CONCURRENCY = 48
MAX_IN_FLIGHT = MAX_CONCURRENCY * 3
FULL_PAPER_MAX_CHARS = 150_000
EXCERPT_MIN_TOTAL_CHARS = 500
EXCERPT_MAX_TOTAL_CHARS = 40_000
MAX_EXCERPT_BLOCKS = 8
RUBRIC_MIN_CRITERIA = 4
RUBRIC_MAX_CRITERIA = 6
CHECKLIST_MIN_ITEMS = 3
CHECKLIST_MAX_ITEMS = 6
MAX_AUDIT_ROUNDS = 3
TARGET_LENGTH_MIN_WORDS = 20
TARGET_LENGTH_MAX_WORDS = 2_100


DIRECT_TASK_TYPES = {
    "academic_abstract_without_source",
    "research_proposal_framework",
    "technical_report_without_source",
    "experiment_discussion_without_source",
    "literature_review_outline_without_source",
    "policy_or_industry_analysis_without_source",
}
CONTEXT_TASK_TYPES = {
    "abstract_from_paper",
    "tldr_contribution_bullets",
    "introduction_rewrite",
    "method_explanation",
    "experiment_summary",
    "limitation_future_work",
    "review_critique",
    "technical_report_from_paper",
    "plain_language_summary",
}

# These definitions are supplied verbatim with each assigned type. They make
# task semantics explicit instead of asking the generator to infer them from a
# short identifier.
TASK_TYPE_SPECS = {
    "academic_abstract_without_source": (
        "The query supplies a research topic, technical direction, and expected "
        "contribution, then asks for a self-contained 200-400 word academic "
        "abstract. It evaluates abstract structure without inviting fabricated data."
    ),
    "research_proposal_framework": (
        "The query names a project and required sections; the answer is a structured "
        "proposal covering aims, approach, work plan, evaluation, and risks."
    ),
    "technical_report_without_source": (
        "The query describes an engineering or scientific scenario and asks for a "
        "deliverable technical document for a specified professional audience."
    ),
    "experiment_discussion_without_source": (
        "The query embeds a complete hypothetical experimental setup and concrete "
        "results, including all numbers. The answer interprets those results, "
        "mechanisms, tradeoffs, and validity threats without inventing new evidence."
    ),
    "literature_review_outline_without_source": (
        "The query gives a research area and scope; the answer is a survey or "
        "related-work outline using descriptive citation placeholders, never invented "
        "references."
    ),
    "policy_or_industry_analysis_without_source": (
        "The query requests an analysis of a research or technology topic for policy "
        "or industry readers, testing audience adaptation and practical argument."
    ),
    "abstract_from_paper": (
        "Given paper material, write an abstract covering the actual problem, method, "
        "results, and significance for a specified audience and format."
    ),
    "tldr_contribution_bullets": (
        "Given paper material, produce an extreme compression such as a one-sentence "
        "TLDR and three to six traceable contribution bullets."
    ),
    "introduction_rewrite": (
        "Given paper material, rewrite the introduction or motivation for a different "
        "audience or improved clarity while preserving actual claims and contributions."
    ),
    "method_explanation": (
        "Given method-focused material, explain definitions, operations, and design "
        "choices in order to a specified reader."
    ),
    "experiment_summary": (
        "Given experimental material with concrete numbers, summarize setup, compared "
        "methods, outcomes, and evidence-bounded interpretation."
    ),
    "limitation_future_work": (
        "Given paper material, write limitations and future work covering stated or "
        "directly implied assumptions, weaknesses, and development directions."
    ),
    "review_critique": (
        "Given paper material, write a peer-review critique with contribution summary, "
        "locatable strengths and weaknesses, author questions, and recommendation logic."
    ),
    "technical_report_from_paper": (
        "Given method and experimental material, write an implementation-oriented "
        "report, reproduction plan, or checklist using only stated setup and evidence."
    ),
    "plain_language_summary": (
        "Given paper material, explain the work accurately to non-specialists, defining "
        "or avoiding jargon and making no claim beyond the material."
    ),
}


REPORTED_TASK_COUNTS = {
    "academic_abstract_without_source": 244,
    "research_proposal_framework": 245,
    "technical_report_without_source": 246,
    "experiment_discussion_without_source": 244,
    "literature_review_outline_without_source": 245,
    "policy_or_industry_analysis_without_source": 246,
    "abstract_from_paper": 163,
    "tldr_contribution_bullets": 164,
    "introduction_rewrite": 163,
    "method_explanation": 162,
    "experiment_summary": 163,
    "limitation_future_work": 164,
    "review_critique": 164,
    "technical_report_from_paper": 164,
    "plain_language_summary": 163,
}


_thread_state = threading.local()


def llm_client() -> LLMClient:
    value = getattr(_thread_state, "paw_client", None)
    if value is None:
        value = LLMClient(
            MODEL,
            temperature=0.0,
            top_p=1.0,
            max_tokens=16_384,
            reasoning_effort="medium",
            endpoint="PAW",
        )
        _thread_state.paw_client = value
    return value


def subject_group(categories: str) -> str:
    primary = categories.split()[0] if categories.split() else ""
    prefix = primary.split(".", 1)[0]
    mapping = {
        "cs": "computer_science",
        "math": "mathematics",
        "stat": "statistics",
        "eess": "electrical_engineering_and_systems_science",
        "econ": "economics",
        "q-bio": "quantitative_biology",
        "q-fin": "quantitative_finance",
    }
    return mapping.get(prefix, "physics")


def stable_order(identifier: str) -> str:
    return hashlib.sha256(f"{SEED}:{identifier}".encode()).hexdigest()


def publication_month(row: dict[str, Any]) -> str:
    value = str(row.get("published") or "")[:7]
    allowed = {"2026-02", "2026-03", "2026-04", "2026-05", "2026-06"}
    if value not in allowed:
        raise ValueError(f"SciPAW-Bench source paper {row.get('id')} is outside February-June 2026")
    return value


def select_balanced_seed_pool() -> None:
    if not INPUT_JSONL.is_file():
        raise FileNotFoundError(INPUT_JSONL)
    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for row in read_jsonl(INPUT_JSONL):
        paper_id = str(row.get("id") or "")
        if not paper_id or paper_id in seen:
            raise ValueError(f"Missing or duplicate SciPAW-Bench source id: {paper_id!r}")
        seen.add(paper_id)
        categories = str(row.get("categories") or "")
        primary = categories.split()[0] if categories.split() else "unknown"
        cells[(publication_month(row), subject_group(categories), primary)].append(row)
    for rows in cells.values():
        rows.sort(key=lambda row: stable_order(row["id"]))

    selected: list[dict[str, Any]] = []
    active = sorted(cells)
    while active and len(selected) < TARGET_SEED_PAPERS:
        next_active: list[tuple[str, str, str]] = []
        for cell in active:
            if cells[cell] and len(selected) < TARGET_SEED_PAPERS:
                selected.append(cells[cell].pop(0))
            if cells[cell]:
                next_active.append(cell)
        active = next_active
    if len(selected) != TARGET_SEED_PAPERS:
        raise ValueError(
            f"Could select only {len(selected)} held-out papers; expected {TARGET_SEED_PAPERS}"
        )
    # Preserve the input order within the selected pool, before the seeded shuffle.
    chosen = {row["id"] for row in selected}
    write_jsonl(SEED_POOL_JSONL, (r for r in read_jsonl(INPUT_JSONL) if r["id"] in chosen))


def verify_training_source_disjointness() -> None:
    if not SFT_SOURCE_JSONL.is_file():
        raise FileNotFoundError(SFT_SOURCE_JSONL)
    training_ids: set[str] = set()
    training_titles: set[str] = set()
    for row in read_jsonl(SFT_SOURCE_JSONL):
        paper_id = canonical_paper_id(str(row.get("id") or ""))
        title = normalize_for_matching(str(row.get("title") or ""))
        if not paper_id or not title:
            raise ValueError("SFT source row lacks paper ID or title")
        training_ids.add(paper_id)
        training_titles.add(title)
    overlaps = []
    for row in read_jsonl(SEED_POOL_JSONL):
        paper_id = canonical_paper_id(str(row.get("id") or ""))
        title = normalize_for_matching(str(row.get("title") or ""))
        if paper_id in training_ids or title in training_titles:
            overlaps.append(str(row.get("id") or ""))
    if overlaps:
        raise ValueError(
            "SciPAW-Bench source papers overlap the SFT source by normalized ID/title: "
            f"{overlaps[:10]}"
        )


def validate_paper_score(value: dict[str, Any]) -> None:
    if set(value) != {"quality", "suitability", "decision", "reason"}:
        raise ValueError("Unexpected paper-score schema")
    for name in ("quality", "suitability"):
        if not isinstance(value[name], int) or not 1 <= value[name] <= 10:
            raise ValueError(f"{name} must be an integer in [1, 10]")
    if value["decision"] not in {"keep", "borderline", "reject"}:
        raise ValueError("Invalid paper-score decision")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("Paper-score reason is empty")


def bounded_parallel(
    rows: Iterable[dict[str, Any]],
    worker: Callable[[dict[str, Any]], dict[str, Any]],
    consume: Callable[[dict[str, Any]], None],
) -> None:
    iterator = iter(rows)
    in_flight: dict[Future[dict[str, Any]], str] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_IN_FLIGHT:
                try:
                    row = next(iterator)
                except StopIteration:
                    break
                uid = str(row.get("uid") or row.get("id") or "")
                in_flight[executor.submit(worker, row)] = uid
            if not in_flight:
                return
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                uid = in_flight.pop(future)
                try:
                    consume(future.result())
                except Exception as exc:
                    raise RuntimeError(f"Parallel SciPAW-Bench stage failed for {uid}: {exc}") from exc


def score_seed_pool() -> None:
    if not SEED_POOL_JSONL.is_file():
        raise FileNotFoundError(SEED_POOL_JSONL)
    done = completed_keys(PAPER_SCORES_JSONL, "id")
    output = JsonlAppender(PAPER_SCORES_JSONL)

    def worker(paper: dict[str, Any]) -> dict[str, Any]:
        prompt = render(
            PAW_PAPER_SCORING_PROMPT,
            title=paper["title"],
            abstract=paper["abstract"],
            content=paper["content"],
        )
        value = llm_client().complete_json(prompt)
        validate_paper_score(value)
        return {
            "id": paper["id"],
            "subject_group": subject_group(str(paper.get("categories") or "")),
            "quality": value["quality"],
            "suitability": value["suitability"],
            "decision": value["decision"],
            "reason": value["reason"].strip(),
            "paper": paper,
        }

    bounded_parallel(
        (row for row in read_jsonl(SEED_POOL_JSONL) if row["id"] not in done),
        worker,
        output.append,
    )


def select_final_papers() -> None:
    seed_order = {row["id"]: i for i, row in enumerate(read_jsonl(SEED_POOL_JSONL))}
    seed_ids = set(seed_order)
    score_rows = list(read_jsonl(PAPER_SCORES_JSONL))
    scored_ids = {row["id"] for row in score_rows}
    if len(scored_ids) != len(score_rows) or scored_ids != seed_ids:
        raise ValueError("SciPAW-Bench paper-score IDs do not exactly match the 2,000-paper seed pool")
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in score_rows:
        if row["decision"] == "keep" and row["quality"] >= 7:
            by_group[row["subject_group"]].append(row)
    selected: list[dict[str, Any]] = []
    for _, rows in sorted(by_group.items()):
        rows.sort(
            key=lambda row: (
                row["quality"], hashlib.md5(row["id"].encode(), usedforsecurity=False).hexdigest()
            ),
            reverse=True,
        )
        selected.extend(rows[: max(1, round(len(rows) * 0.5))])
    if not selected:
        raise ValueError("No eligible benchmark sources")
    selected.sort(key=lambda row: seed_order[row["id"]])
    write_jsonl(SELECTED_PAPERS_JSONL, selected)


def allowed_context_types(paper: dict[str, Any]) -> set[str]:
    body = paper["content"].strip()
    outline = evidence.section_outline(body) or paper.get("sections", [])
    has_experiment = any(
        re.search(r"experiment|result|evaluation|empirical", section["title"], re.I)
        for section in outline
    )
    allowed = set(CONTEXT_TASK_TYPES)
    if not has_experiment or not (r"\begin{tabular" in body or r"\begin{table" in body):
        allowed.discard("experiment_summary")
    if not has_experiment:
        allowed.discard("technical_report_from_paper")
    return allowed


def assign_tasks(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Balance eligible types online, starting in the original source pool order."""
    ordered = list(papers)
    if len({row["id"] for row in ordered}) != len(ordered):
        raise ValueError("Duplicate paper ID in assignment pool")
    random.Random(ASSIGNMENT_SEED).shuffle(ordered)
    counts = defaultdict(int)
    assignments = []
    for scored in ordered:
        paper_id = scored["id"]

        def priority(name: str) -> tuple[int, str]:
            tie = hashlib.md5(f"{paper_id}:{name}".encode(), usedforsecurity=False).hexdigest()
            return counts[name], tie

        direct = sorted(DIRECT_TASK_TYPES, key=priority)[:DIRECT_TASKS_PER_PAPER]
        context = sorted(allowed_context_types(scored["paper"]), key=priority)[:CONTEXT_TASKS_PER_PAPER]
        chosen = direct + context
        for name in chosen:
            counts[name] += 1
        assignments.append(
            {
                "uid": f"paw:{ASSIGNMENT_SEED}:{scored['id']}",
                "paper_score": {
                    "quality": scored["quality"],
                    "suitability": scored["suitability"],
                    "reason": scored["reason"],
                },
                "paper": scored["paper"],
                "task_types": chosen,
            }
        )
    return assignments


def build_evidence_blocks(paper: dict[str, Any]) -> list[dict[str, str]]:
    body = paper["content"].strip()
    blocks = evidence.build_evidence_blocks(body, evidence.section_outline(body))
    if not blocks:
        raise ValueError(f"Paper {paper['id']} produced no evidence blocks")
    return blocks


def assignment_text(task_types: list[str]) -> str:
    lines = []
    for index, task_type in enumerate(task_types, 1):
        major = (
            "direct_query_no_reference"
            if task_type in DIRECT_TASK_TYPES
            else "paper_context_query"
        )
        lines.append(
            f'{index}. major_category="{major}", task_type="{task_type}"\n'
            f"   Definition: {TASK_TYPE_SPECS[task_type]}"
        )
    return "\n".join(lines)


def build_generation_prompt(
    assignment: dict[str, Any], blocks: list[dict[str, str]]
) -> tuple[str, bool]:
    paper = assignment["paper"]
    allow_full_paper = len(paper["content"].strip()) <= FULL_PAPER_MAX_CHARS
    if allow_full_paper:
        context_requirement = (
            "Among the two paper_context_query tasks, use one full_paper task and one "
            "excerpt task."
        )
    else:
        context_requirement = (
            'This paper exceeds the full-paper limit; both paper_context_query tasks '
            'must use context_mode="excerpt".'
        )
    prompt = render(
        PAW_GENERATION_PROMPT,
        max_excerpt_blocks=MAX_EXCERPT_BLOCKS,
        tasks_per_paper=TASKS_PER_PAPER,
        task_assignments=assignment_text(assignment["task_types"]),
        context_mode_requirement=context_requirement,
        paper_score=assignment["paper_score"],
        rubric_min_criteria=RUBRIC_MIN_CRITERIA,
        rubric_max_criteria=RUBRIC_MAX_CRITERIA,
        checklist_min_items=CHECKLIST_MIN_ITEMS,
        checklist_max_items=CHECKLIST_MAX_ITEMS,
        title=paper["title"],
        abstract=paper["abstract"],
        paper_text=evidence.render_paper_with_block_markers(blocks),
    )
    return prompt, allow_full_paper


def validate_weights(items: list[dict[str, Any]], label: str) -> None:
    weights = [item.get("weight") for item in items]
    if not all(isinstance(weight, (int, float)) and weight > 0 for weight in weights):
        raise ValueError(f"{label} contains invalid weights")
    if abs(sum(float(weight) for weight in weights) - 1.0) > 0.02:
        raise ValueError(f"{label} weights must sum to 1")


def validate_target_length(task: dict[str, Any]) -> None:
    """Check the reported 20-2,100 word span of the requested answer lengths.

    The reported span and median describe the midpoint of each requested range,
    so a range is measured by its midpoint rather than by either endpoint. A
    target stated without a word count is checked by the semantic audit only.
    """

    target = task["target_length"]
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target_length must be a non-empty string")
    numbers = [int(number.replace(",", "")) for number in re.findall(r"\b\d[\d,]*\b", target)]
    if not numbers:
        return
    midpoint = (min(numbers) + max(numbers)) / 2
    if not TARGET_LENGTH_MIN_WORDS <= midpoint <= TARGET_LENGTH_MAX_WORDS:
        raise ValueError(
            f"Requested length midpoint {midpoint:.0f} is outside "
            f"{TARGET_LENGTH_MIN_WORDS}-{TARGET_LENGTH_MAX_WORDS} words: {target!r}"
        )


def validate_rubric(task: dict[str, Any]) -> None:
    rubric = task["rubric"]
    if not isinstance(rubric, list) or not RUBRIC_MIN_CRITERIA <= len(rubric) <= RUBRIC_MAX_CRITERIA:
        raise ValueError("Rubric must contain four to six criteria")
    validate_weights(rubric, "rubric")
    names: list[str] = []
    for item in rubric:
        if set(item) != {"name", "description", "weight"}:
            raise ValueError("Unexpected rubric item schema")
        if not isinstance(item["name"], str) or not item["name"].strip():
            raise ValueError("Rubric name is empty")
        if not isinstance(item["description"], str) or len(item["description"].strip()) < 60:
            raise ValueError("Rubric description is too short to define score levels")
        names.append(item["name"].strip().casefold())
    if len(set(names)) != len(names):
        raise ValueError("Rubric names must be unique")


def validate_checklist(task: dict[str, Any]) -> None:
    checklist = task["checklist"]
    if not isinstance(checklist, list) or not CHECKLIST_MIN_ITEMS <= len(checklist) <= CHECKLIST_MAX_ITEMS:
        raise ValueError("Checklist must contain three to six items")
    validate_weights(checklist, "checklist")
    # Whether an item is objectively decidable rather than a quality judgement is
    # a semantic property. It is stated in the generation prompt and verified by
    # the task audit; a keyword filter here would reject legitimate mechanical
    # items whose wording happens to contain a quality word.
    items: list[str] = []
    for item in checklist:
        if set(item) != {"item", "weight"}:
            raise ValueError("Unexpected checklist item schema")
        text = item["item"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Checklist text is empty")
        items.append(normalize_for_matching(text))
    if len(set(items)) != len(items):
        raise ValueError("Checklist items must be unique")


def validate_task(
    task: dict[str, Any],
    *,
    expected_task_types: set[str],
    blocks_by_id: dict[str, dict[str, str]],
    allow_full_paper: bool,
) -> None:
    required = {
        "task_id_slug",
        "major_category",
        "task_type",
        "language",
        "context_mode",
        "excerpt_block_ids",
        "query",
        "expected_output_format",
        "target_length",
        "rubric",
        "checklist",
    }
    if set(task) != required:
        raise ValueError(f"Unexpected SciPAW-Bench task schema: {sorted(set(task) - required)}")
    slug = task["task_id_slug"]
    if not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,80}", slug):
        raise ValueError(f"Invalid task_id_slug={slug!r}")
    task_type = task["task_type"]
    if task_type not in expected_task_types:
        raise ValueError(f"Unassigned task type: {task_type!r}")
    major = task["major_category"]
    expected_major = (
        "direct_query_no_reference"
        if task_type in DIRECT_TASK_TYPES
        else "paper_context_query"
    )
    if major != expected_major:
        raise ValueError(f"Wrong category for {task_type}: {major}")
    if task["language"] != "en":
        raise ValueError("SciPAW-Bench tasks must use English")
    for field in ("query", "expected_output_format"):
        if not isinstance(task[field], str) or len(task[field].strip()) < 20:
            raise ValueError(f"{field} is empty or too short")
    mode = task["context_mode"]
    block_ids = task["excerpt_block_ids"]
    if not isinstance(block_ids, list) or not all(isinstance(item, str) for item in block_ids):
        raise ValueError("excerpt_block_ids must be a string list")
    if major == "direct_query_no_reference":
        if mode != "none" or block_ids:
            raise ValueError("Prompt-only tasks must use context_mode=none and no blocks")
        unavailable = re.compile(r"\b(provided|attached|uploaded|above)\s+(paper|excerpt|document|file)\b", re.I)
        if unavailable.search(task["query"]):
            raise ValueError("Prompt-only query refers to unavailable material")
    elif mode == "full_paper":
        if not allow_full_paper or block_ids:
            raise ValueError("Invalid full-paper context assignment")
    elif mode == "excerpt":
        if not 1 <= len(block_ids) <= MAX_EXCERPT_BLOCKS or len(set(block_ids)) != len(block_ids):
            raise ValueError("Excerpt task has an invalid block list")
        unknown = sorted(set(block_ids) - set(blocks_by_id))
        if unknown:
            raise ValueError(f"Excerpt task selects unknown blocks: {unknown}")
        total_chars = sum(len(blocks_by_id[item]["text"]) for item in block_ids)
        if not EXCERPT_MIN_TOTAL_CHARS <= total_chars <= EXCERPT_MAX_TOTAL_CHARS:
            raise ValueError(f"Excerpt length {total_chars} is outside the allowed range")
    else:
        raise ValueError(f"Invalid context mode: {mode}")
    visible_text = json.dumps(
        {
            "query": task["query"],
            "format": task["expected_output_format"],
            "rubric": task["rubric"],
            "checklist": task["checklist"],
        },
        ensure_ascii=False,
    )
    leaked = [block_id for block_id in blocks_by_id if re.search(rf"\b{re.escape(block_id)}\b", visible_text)]
    if leaked:
        raise ValueError(f"Internal evidence IDs leaked into user-facing fields: {leaked[:5]}")
    validate_target_length(task)
    validate_rubric(task)
    validate_checklist(task)


def normalize_generated_tasks(
    value: dict[str, Any], assignment: dict[str, Any], blocks: list[dict[str, str]], allow_full: bool
) -> list[dict[str, Any]]:
    if set(value) != {"source_paper_summary", "tasks"}:
        raise ValueError("Unexpected SciPAW-Bench generation outer schema")
    summary = value["source_paper_summary"]
    if not isinstance(summary, dict) or set(summary) != {
        "field", "topic", "why_this_paper_is_useful"
    }:
        raise ValueError("Invalid source_paper_summary schema")
    tasks = value["tasks"]
    if not isinstance(tasks, list) or len(tasks) != TASKS_PER_PAPER:
        raise ValueError(f"SciPAW-Bench generation must return exactly {TASKS_PER_PAPER} tasks")
    blocks_by_id = {block["block_id"]: block for block in blocks}
    expected = set(assignment["task_types"])
    slugs: set[str] = set()
    produced: set[str] = set()
    context_modes: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for task_index, task in enumerate(tasks):
        if not isinstance(task, dict):
            raise TypeError("Generated SciPAW-Bench task is not an object")
        validate_task(
            task,
            expected_task_types=expected,
            blocks_by_id=blocks_by_id,
            allow_full_paper=allow_full,
        )
        if task["task_id_slug"] in slugs or task["task_type"] in produced:
            raise ValueError("Generated task slugs and assigned types must be unique per paper")
        slugs.add(task["task_id_slug"])
        produced.add(task["task_type"])
        if task["major_category"] == "paper_context_query":
            context_modes.add(task["context_mode"])
        if task["context_mode"] == "excerpt":
            selected = [blocks_by_id[block_id] for block_id in task["excerpt_block_ids"]]
            material = "\n\n".join(block["text"] for block in selected)
            section_titles = list(dict.fromkeys(block["section"] for block in selected))
        elif task["context_mode"] == "full_paper":
            material = assignment["paper"]["content"]
            section_titles = [
                str(section["title"])
                for section in assignment["paper"]["sections"]
                if str(section.get("title") or "").strip()
            ]
        else:
            material = ""
            section_titles = []
        task_uid = f"{assignment['paper']['id']}-{task_index}"
        normalized.append(
            {
                "task_uid": task_uid,
                "paper_id": assignment["paper"]["id"],
                "paper_title": assignment["paper"]["title"],
                "categories": str(assignment["paper"].get("categories") or "").split(),
                "task_index_for_paper": task_index,
                **task,
                "input_context": material,
                "input_section_titles": section_titles,
                "paper_metadata": benchmark_paper_metadata(assignment["paper"]),
            }
        )
    if produced != expected:
        raise ValueError(f"Task assignment mismatch: expected={expected}, got={produced}")
    if allow_full and context_modes != {"full_paper", "excerpt"}:
        raise ValueError("Paper-context tasks must include one full-paper and one excerpt task")
    if not allow_full and context_modes != {"excerpt"}:
        raise ValueError("Overlength papers must use excerpts for both context tasks")
    return normalized


def completed_paper_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    counts: dict[str, int] = defaultdict(int)
    for row in read_jsonl(path):
        paper_id = str(row.get("paper_id") or "")
        if not paper_id:
            raise ValueError(f"Resumable SciPAW-Bench output lacks paper_id: {path}")
        counts[paper_id] += 1
    partial = {paper_id: count for paper_id, count in counts.items() if count != TASKS_PER_PAPER}
    if partial:
        raise ValueError(f"SciPAW-Bench output contains partial paper batches: {list(partial.items())[:10]}")
    return set(counts)


def generate_tasks() -> None:
    papers = list(read_jsonl(SELECTED_PAPERS_JSONL))
    assignments = assign_tasks(papers)
    done = completed_paper_ids(CANDIDATE_JSONL)
    output = JsonlAppender(CANDIDATE_JSONL)

    def worker(assignment: dict[str, Any]) -> dict[str, Any]:
        blocks = build_evidence_blocks(assignment["paper"])
        prompt, allow_full = build_generation_prompt(assignment, blocks)
        value = llm_client().complete_json(prompt)
        rows = normalize_generated_tasks(value, assignment, blocks, allow_full)
        return {"id": assignment["paper"]["id"], "rows": rows}

    def consume(batch: dict[str, Any]) -> None:
        rows = batch.get("rows")
        if not isinstance(rows, list) or len(rows) != TASKS_PER_PAPER:
            raise ValueError("Generated SciPAW-Bench paper batch is incomplete")
        for row in rows:
            output.append(row)

    bounded_parallel(
        (assignment for assignment in assignments if assignment["paper"]["id"] not in done),
        worker,
        consume,
    )


def task_payload(row: dict[str, Any]) -> dict[str, Any]:
    fields = {
        "task_id_slug",
        "major_category",
        "task_type",
        "language",
        "context_mode",
        "excerpt_block_ids",
        "query",
        "expected_output_format",
        "target_length",
        "rubric",
        "checklist",
    }
    return {field: row[field] for field in fields}


def benchmark_paper_metadata(paper: dict[str, Any]) -> dict[str, Any]:
    """Build the paper-metadata object stored with each SciPAW-Bench task."""

    paper_id = canonical_paper_id(str(paper.get("id") or ""))
    title = str(paper.get("title") or "").strip()
    published = str(paper.get("published") or "").strip()
    updated = str(paper.get("updated") or published).strip()
    version = str(paper.get("version") or "").strip()
    categories = str(paper.get("categories") or "").split()
    if not paper_id or not title or not published or not updated or not categories:
        raise ValueError(
            f"SciPAW-Bench source paper {paper.get('id')!r} lacks benchmark metadata"
        )
    if not re.fullmatch(r"v\d+", version):
        raise ValueError(f"SciPAW-Bench source paper {paper_id!r} lacks its arXiv version (for example v1)")
    return {
        "arxiv_id": paper_id,
        "arxiv_version": version,
        "title": title,
        "published": published,
        "updated": updated,
        "subject_group": subject_group(" ".join(categories)),
        "primary_category": categories[0],
        "categories": categories,
        "source_url": f"https://arxiv.org/abs/{paper_id}{version}",
    }


def benchmark_record(row: dict[str, Any]) -> dict[str, Any]:
    """Cross the internal-generation boundary into the final SciPAW-Bench schema.

    Excerpt tasks carry their selected evidence inline. A full-paper task
    references its cleaned held-out paper instead of duplicating it, so the
    benchmark stays one task file plus the held-out source pool that
    ``preprocess.py`` already wrote; the evaluator rejoins them by paper ID.
    """

    task_fields = (
        "task_type",
        "language",
        "context_mode",
        "excerpt_block_ids",
        "query",
    )
    trailing_fields = (
        "expected_output_format",
        "target_length",
        "rubric",
        "checklist",
        "task_index_for_paper",
    )
    missing = sorted((set(task_fields) | set(trailing_fields)) - set(row))
    if missing:
        raise ValueError(f"Audited SciPAW-Bench task lacks benchmark fields: {missing}")
    mode = row["context_mode"]
    block_ids = list(row["excerpt_block_ids"])
    section_titles = list(row["input_section_titles"])
    material = str(row["input_context"])
    if mode == "none":
        if material or block_ids or section_titles:
            raise ValueError("Prompt-only SciPAW-Bench task contains source material")
    elif mode == "excerpt":
        if not material.strip() or not block_ids or not section_titles:
            raise ValueError("Excerpt SciPAW-Bench task lacks complete visible material metadata")
    elif mode == "full_paper":
        if not material.strip() or block_ids:
            raise ValueError("Full-paper SciPAW-Bench task lacks complete cleaned paper text")
        material = ""
        section_titles = []
    else:
        raise ValueError(f"Unsupported SciPAW-Bench context mode {mode!r}")
    task = {field: row[field] for field in task_fields}
    task["input_context"] = {
        "excerpt": material,
        "block_ids": block_ids,
        "section_titles": section_titles,
    }
    task.update({field: row[field] for field in trailing_fields})
    return {
        "benchmark": "SciPAW-Bench",
        "version": "1.0",
        "task_uid": row["task_uid"],
        "paper": row["paper_metadata"],
        "task": task,
    }


def audit_task(row: dict[str, Any]) -> dict[str, Any]:
    current = dict(row)
    history: list[dict[str, Any]] = []
    for round_index in range(1, MAX_AUDIT_ROUNDS + 1):
        prompt = render(
            PAW_TASK_AUDIT_PROMPT,
            task_json=task_payload(current),
            material=current["input_context"] or "(no material is shown for this task)",
        )
        value = llm_client().complete_json(prompt)
        if set(value) != {"verdict", "problems", "revised_task"}:
            raise ValueError("SciPAW-Bench audit returned an unexpected schema")
        if value["verdict"] not in {"pass", "revise", "reject"}:
            raise ValueError("SciPAW-Bench audit returned an invalid verdict")
        if not isinstance(value["problems"], list):
            raise ValueError("SciPAW-Bench audit problems must be a list")
        history.append(
            {
                "round": round_index,
                "verdict": value["verdict"],
                "problems": value["problems"],
            }
        )
        if value["verdict"] == "pass":
            if value["problems"] or value["revised_task"] is not None:
                raise ValueError("A passing SciPAW-Bench audit cannot contain problems or revision")
            return {"task_uid": current["task_uid"], "task": current, "history": history}
        if value["verdict"] == "reject":
            break
        revised = value["revised_task"]
        if not isinstance(revised, dict):
            raise ValueError("A revised SciPAW-Bench task must be a complete task object")
        immutable = {
            "task_id_slug": current["task_id_slug"],
            "major_category": current["major_category"],
            "task_type": current["task_type"],
            "language": current["language"],
            "context_mode": current["context_mode"],
            "excerpt_block_ids": current["excerpt_block_ids"],
        }
        for key, expected in immutable.items():
            if revised.get(key) != expected:
                raise ValueError(f"SciPAW-Bench audit attempted to change immutable field {key}")
        expected_types = {current["task_type"]}
        block_ids = current["excerpt_block_ids"]
        material = current["input_context"]
        blocks: dict[str, dict[str, str]] = {}
        if block_ids:
            width = max(1, len(material) // len(block_ids))
            for index, block_id in enumerate(block_ids):
                start = index * width
                end = len(material) if index + 1 == len(block_ids) else (index + 1) * width
                blocks[block_id] = {
                    "block_id": block_id,
                    "section": "attached material",
                    "text": material[start:end],
                }
        validate_task(
            revised,
            expected_task_types=expected_types,
            blocks_by_id=blocks,
            allow_full_paper=current["context_mode"] == "full_paper",
        )
        current.update(revised)
    return {"task_uid": current["task_uid"], "task": current, "history": history}


def audit_tasks() -> None:
    if not CANDIDATE_JSONL.is_file():
        raise FileNotFoundError(CANDIDATE_JSONL)
    done = completed_keys(AUDITED_JSONL, "task_uid")
    output = JsonlAppender(AUDITED_JSONL)
    bounded_parallel(
        (row for row in read_jsonl(CANDIDATE_JSONL) if row["task_uid"] not in done),
        audit_task,
        output.append,
    )


def export_audited_tasks() -> None:
    candidate_ids = [row["task_uid"] for row in read_jsonl(CANDIDATE_JSONL)]
    audited = list(read_jsonl(AUDITED_JSONL))
    audited_ids = {row["task_uid"] for row in audited}
    if (
        len(audited_ids) != len(audited)
        or len(candidate_ids) != len(audited)
        or set(candidate_ids) != audited_ids
    ):
        raise ValueError("SciPAW-Bench audited IDs do not exactly match generated candidates")
    # Generation writes complete batches in completion order. Parallel audits
    # may finish out of order, so rejoin them to that original sequence.
    by_id = {row["task_uid"]: row for row in audited}
    audited = [by_id[uid] for uid in candidate_ids]
    # A failed task removes its entire paper after assignment. Never redraw
    # types for the papers that survived the audit.
    excluded = {
        row["task"]["paper_id"] for row in audited if row["history"][-1]["verdict"] != "pass"
    }
    write_jsonl(BENCHMARK_JSONL, (
        benchmark_record(row["task"]) for row in audited if row["task"]["paper_id"] not in excluded
    ))
    write_jsonl(
        AUDIT_JSONL,
        ({"task_uid": row["task_uid"], "history": row["history"]} for row in audited),
    )


def validate_final_benchmark() -> None:
    rows = list(read_jsonl(BENCHMARK_JSONL))
    if not rows:
        raise ValueError("Empty benchmark")
    task_ids = {row["task_uid"] for row in rows}
    if len(task_ids) != len(rows):
        raise ValueError("SciPAW-Bench contains duplicate task IDs")
    task_counts: dict[str, int] = defaultdict(int)
    paper_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        task = paw_task_view(row)
        task_counts[task["task_type"]] += 1
        paper_counts[row["paper"]["arxiv_id"]] += 1
        validate_rubric(task)
        validate_checklist(task)
        validate_target_length(task)
    if set(task_counts) != DIRECT_TASK_TYPES | CONTEXT_TASK_TYPES:
        raise ValueError("SciPAW-Bench does not cover all task types")
    print("Generated task counts:", dict(sorted(task_counts.items())))
    print("Matches study distribution:", dict(task_counts) == REPORTED_TASK_COUNTS)
    if set(paper_counts.values()) != {TASKS_PER_PAPER}:
        raise ValueError("Every selected paper must have exactly four SciPAW-Bench tasks")


def run() -> None:
    select_balanced_seed_pool()
    verify_training_source_disjointness()
    score_seed_pool()
    select_final_papers()
    generate_tasks()
    audit_tasks()
    export_audited_tasks()
    validate_final_benchmark()


if __name__ == "__main__":
    run_logged(Path("logs/build_paw_bench.log"), "build_paw_bench", run)
