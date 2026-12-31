"""Build the reported 10K project + 10K DeepWriting + 15K OpenThoughts mixture."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common import DATA_ROOT, RESULTS_ROOT, read_jsonl, run_logged, write_jsonl
from preprocess import BenchmarkDecontaminator

# ==================== Configuration ====================

PROJECT_SFT_JSONL = RESULTS_ROOT / "sft.accepted.jsonl"
DEEPWRITING_JSONL = DATA_ROOT / "deepwriting_20k.jsonl"
OPENTHOUGHTS_15K_JSONL = DATA_ROOT / "openthoughts_official_15k.jsonl"
QASPER_PAPERS_JSONL = DATA_ROOT / "decontamination/qasper_source_papers.jsonl"
QASA_PAPERS_JSONL = DATA_ROOT / "decontamination/qasa_source_papers.jsonl"
BENCHMARK_QUESTIONS_JSONL = DATA_ROOT / "decontamination/other_questions.jsonl"
OUTPUT_JSONL = RESULTS_ROOT / "our_mixed_writing_sft.jsonl"
# Our-Mixed SFT replaces half of DeepWriting with project examples. Set
# PROJECT_COUNT = 0 and DEEPWRITING_COUNT = 20_000 to build the official
# DeepWriting mixture used by the comparison rows.
PROJECT_COUNT = 10_000
DEEPWRITING_COUNT = 10_000
OPENTHOUGHTS_COUNT = 15_000
SEED = 42


def stable_key(identifier: str) -> str:
    return hashlib.sha256(f"{SEED}:{identifier}".encode()).hexdigest()


def messages(row: dict[str, Any]) -> list[dict[str, str]]:
    value = row.get("messages")
    if not isinstance(value, list) or not value:
        raise ValueError(f"SFT row {row.get('uid')} lacks messages")
    for message in value:
        if set(message) != {"role", "content"}:
            raise ValueError(f"SFT row {row.get('uid')} has an invalid message")
        if message["role"] not in {"user", "assistant"} or not isinstance(message["content"], str):
            raise ValueError(f"SFT row {row.get('uid')} has an invalid message")
    return value


def role_text(row: dict[str, Any], role: str) -> str:
    return "\n".join(message["content"] for message in messages(row) if message["role"] == role)


def answer_length_band(row: dict[str, Any]) -> str:
    words = len(re.findall(r"\b\w+\b", role_text(row, "assistant"), flags=re.UNICODE))
    if words < 300:
        return "short"
    if words < 1_000:
        return "medium"
    return "long"


def round_robin_select(
    rows: list[dict[str, Any]],
    count: int,
    group_key: Callable[[dict[str, Any]], tuple[str, ...]],
    sort_key: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row)
    for values in groups.values():
        values.sort(key=sort_key)
    selected: list[dict[str, Any]] = []
    active = sorted(groups)
    while active and len(selected) < count:
        next_active: list[tuple[str, ...]] = []
        for group in active:
            if groups[group] and len(selected) < count:
                selected.append(groups[group].pop(0))
            if groups[group]:
                next_active.append(group)
        active = next_active
    if len(selected) != count:
        raise ValueError(f"Could select only {len(selected)} rows; expected {count}")
    return selected


def is_clean(
    row: dict[str, Any], decontaminator: BenchmarkDecontaminator
) -> bool:
    uid = str(row.get("uid") or row.get("id") or "")
    if not uid:
        raise ValueError("SFT component row lacks a stable uid")
    complete_example = "\n\n".join(message["content"] for message in messages(row))
    reason = decontaminator.match(
        str(row.get("paper_id") or ""),
        str(row.get("paper_title") or row.get("title") or ""),
        complete_example,
    )
    return reason is None


def normalized_row(row: dict[str, Any], source: str) -> dict[str, Any]:
    original_uid = str(row.get("uid") or row.get("id"))
    return {
        "uid": f"{source}:{original_uid}",
        "source": source,
        "messages": messages(row),
    }


def run() -> None:
    required = [
        DEEPWRITING_JSONL,
        OPENTHOUGHTS_15K_JSONL,
        QASPER_PAPERS_JSONL,
        QASA_PAPERS_JSONL,
        BENCHMARK_QUESTIONS_JSONL,
    ]
    if PROJECT_COUNT:
        required.append(PROJECT_SFT_JSONL)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    decontaminator = BenchmarkDecontaminator(
        QASPER_PAPERS_JSONL,
        QASA_PAPERS_JSONL,
        BENCHMARK_QUESTIONS_JSONL,
    )

    project: list[dict[str, Any]] = []
    if PROJECT_COUNT:
        project_candidates = [
            row for row in read_jsonl(PROJECT_SFT_JSONL) if is_clean(row, decontaminator)
        ]
        # Round-robin over task type, material regime, and length band prioritizes
        # the writing-oriented task types, which supply 21 of the 29 types, while
        # keeping the paper-grounded question types represented and preserving the
        # reported variation in material, length, and output format.
        project = round_robin_select(
            project_candidates,
            PROJECT_COUNT,
            lambda row: (
                str(row.get("task_type") or ""),
                str(row.get("context_mode") or ""),
                answer_length_band(row),
            ),
            lambda row: (stable_key(str(row["uid"])),),
        )

    deepwriting_candidates = [
        row for row in read_jsonl(DEEPWRITING_JSONL) if is_clean(row, decontaminator)
    ]
    deepwriting = round_robin_select(
        deepwriting_candidates,
        DEEPWRITING_COUNT,
        lambda row: (
            str(row.get("category") or row.get("domain") or row.get("task_type") or "unknown"),
        ),
        lambda row: (-len(role_text(row, "assistant")), stable_key(str(row.get("uid") or row.get("id")))),
    )

    openthoughts = list(read_jsonl(OPENTHOUGHTS_15K_JSONL))
    if len(openthoughts) != OPENTHOUGHTS_COUNT:
        raise ValueError(f"Expected the exact 15K OpenThoughts component, found {len(openthoughts)}")
    contaminated = [
        str(row.get("uid") or row.get("id"))
        for row in openthoughts
        if not is_clean(row, decontaminator)
    ]
    if contaminated:
        raise ValueError(
            f"OpenThoughts component contains downstream benchmark text; first IDs: {contaminated[:5]}"
        )

    output = [
        *(normalized_row(row, "project_writing") for row in project),
        *(normalized_row(row, "deepwriting") for row in deepwriting),
        *(normalized_row(row, "openthoughts") for row in openthoughts),
    ]
    output.sort(key=lambda row: stable_key(row["uid"]))
    if len({row["uid"] for row in output}) != len(output):
        raise ValueError("Writing mixture contains duplicate sample IDs")
    write_jsonl(OUTPUT_JSONL, output)


if __name__ == "__main__":
    run_logged(Path("logs/build_writing_mixture.log"), "build_writing_mixture", run)
