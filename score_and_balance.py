"""Score intrinsic paper quality and build the balanced SFT source pool."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from common import RESULTS_ROOT, JsonlAppender, LLMClient, completed_keys, read_jsonl, run_logged
from prompts import PAPER_QUALITY_PROMPT

# ==================== Configuration ====================

INPUT_JSONL = RESULTS_ROOT / "papers.sft.jsonl"
SCORED_JSONL = RESULTS_ROOT / "papers.scored.jsonl"
BALANCED_JSONL = RESULTS_ROOT / "papers.sft_balanced.jsonl"
WORK_DATABASE = RESULTS_ROOT / "paper_balance.sqlite3"
QUALITY_MODEL = os.environ.get("QUALITY_MODEL", "quality-judge")
MAX_CONCURRENCY = 64
MAX_IN_FLIGHT = MAX_CONCURRENCY * 3
MIN_SCORE = 8
EXPECTED_QUALIFYING_PAPERS = 356_490
SUBJECT_CAPS = {
    "computer_science": 64_974,
    "physics": 64_444,
    "mathematics": 64_422,
}
EXPECTED_SUBJECT_COUNTS = {
    "computer_science": 64_974,
    "physics": 64_444,
    "mathematics": 64_422,
    "statistics": 11_052,
    "electrical_engineering_and_systems_science": 5_791,
    "economics": 2_634,
    "quantitative_biology": 2_291,
    "quantitative_finance": 2_085,
}


_thread_state = threading.local()


def quality_client() -> LLMClient:
    value = getattr(_thread_state, "quality_client", None)
    if value is None:
        value = LLMClient(
            QUALITY_MODEL,
            temperature=0.0,
            top_p=1.0,
            max_tokens=1_000,
            endpoint="QUALITY",
        )
        _thread_state.quality_client = value
    return value


def subject_group(categories: str) -> str:
    primary = categories.split()[0] if categories.split() else ""
    prefix = primary.split(".", 1)[0]
    if prefix == "cs":
        return "computer_science"
    if prefix == "math":
        return "mathematics"
    if prefix == "stat":
        return "statistics"
    if prefix == "eess":
        return "electrical_engineering_and_systems_science"
    if prefix == "econ":
        return "economics"
    if prefix == "q-bio":
        return "quantitative_biology"
    if prefix == "q-fin":
        return "quantitative_finance"
    return "physics"


def validate_score(value: dict[str, Any]) -> tuple[int, str]:
    if set(value) != {"score", "reason"}:
        raise ValueError("Quality response must contain only score and reason")
    score = value["score"]
    reason = value["reason"]
    if not isinstance(score, int) or not 1 <= score <= 10:
        raise ValueError("Quality score must be an integer in [1, 10]")
    if not isinstance(reason, str) or len(reason.split()) < 8:
        raise ValueError("Quality reason is missing or too short")
    return score, reason.strip()


def score_papers() -> None:
    if not INPUT_JSONL.is_file():
        raise FileNotFoundError(INPUT_JSONL)
    done = completed_keys(SCORED_JSONL, "id")
    appender = JsonlAppender(SCORED_JSONL)

    def score_one(row: dict[str, Any]) -> dict[str, Any]:
        prompt = PAPER_QUALITY_PROMPT
        prompt = prompt.replace("{title}", row["title"])
        prompt = prompt.replace("{abstract}", row["abstract"])
        prompt = prompt.replace("{body}", row["content"])
        response = quality_client().complete_json(prompt)
        score, reason = validate_score(response)
        return {
            "id": row["id"],
            "score": score,
            "reason": reason,
            "subject_group": subject_group(row["categories"]),
        }

    pending = iter(row for row in read_jsonl(INPUT_JSONL) if row["id"] not in done)
    in_flight: dict[Future[dict[str, Any]], str] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_IN_FLIGHT:
                try:
                    row = next(pending)
                except StopIteration:
                    break
                in_flight[executor.submit(score_one, row)] = row["id"]
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                paper_id = in_flight.pop(future)
                try:
                    appender.append(future.result())
                except Exception as exc:
                    raise RuntimeError(f"Quality scoring failed for paper {paper_id}: {exc}") from exc
    source_ids: set[str] = set()
    for row in read_jsonl(INPUT_JSONL):
        paper_id = str(row.get("id") or "")
        if not paper_id or paper_id in source_ids:
            raise ValueError(f"SFT source contains a missing or duplicate paper ID: {paper_id!r}")
        source_ids.add(paper_id)
    scored_ids = completed_keys(SCORED_JSONL, "id")
    if source_ids != scored_ids:
        raise ValueError("Quality-score IDs do not exactly match the strict SFT source")


def balance_scored_papers() -> None:
    if not SCORED_JSONL.is_file():
        raise FileNotFoundError(SCORED_JSONL)
    if WORK_DATABASE.exists():
        raise FileExistsError(
            f"Refusing to reuse {WORK_DATABASE}; remove it after confirming the prior run is obsolete"
        )
    WORK_DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(WORK_DATABASE)
    connection.execute("CREATE TABLE scores (id TEXT PRIMARY KEY, subject TEXT, score INTEGER)")
    qualifying_count = 0
    for row in read_jsonl(SCORED_JSONL):
        if row["score"] < MIN_SCORE:
            continue
        qualifying_count += 1
        connection.execute(
            "INSERT INTO scores VALUES (?, ?, ?)",
            (row["id"], row["subject_group"], row["score"]),
        )
    connection.commit()
    if qualifying_count != EXPECTED_QUALIFYING_PAPERS:
        raise ValueError(
            "The number of papers scoring at least 8 differs from the reported artifact: "
            f"{qualifying_count} != {EXPECTED_QUALIFYING_PAPERS}"
        )

    selected_ids: set[str] = set()
    groups = [row[0] for row in connection.execute("SELECT DISTINCT subject FROM scores")]
    actual_counts: dict[str, int] = {}
    for group in sorted(groups):
        cap = SUBJECT_CAPS.get(group)
        query = "SELECT id FROM scores WHERE subject=? ORDER BY score DESC, id"
        parameters: tuple[Any, ...] = (group,)
        if cap is not None:
            query += " LIMIT ?"
            parameters = (group, cap)
        identifiers = [row[0] for row in connection.execute(query, parameters)]
        actual_counts[group] = len(identifiers)
        selected_ids.update(identifiers)
    if actual_counts != EXPECTED_SUBJECT_COUNTS:
        raise ValueError(
            f"Balanced SFT source counts differ from the reported artifact: {actual_counts}"
        )

    temporary = BALANCED_JSONL.with_suffix(BALANCED_JSONL.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8") as handle:
        written: set[str] = set()
        for paper in read_jsonl(INPUT_JSONL):
            if paper["id"] in selected_ids:
                handle.write(json.dumps(paper, ensure_ascii=False, separators=(",", ":")) + "\n")
                written.add(paper["id"])
        handle.flush()
        os.fsync(handle.fileno())
    if written != selected_ids:
        temporary.unlink(missing_ok=True)
        missing = sorted(selected_ids - written)
        raise ValueError(f"Scored paper IDs are missing from the clean source: {missing[:10]}")
    temporary.replace(BALANCED_JSONL)
    connection.close()
    WORK_DATABASE.unlink()


if __name__ == "__main__":
    run_logged(
        Path("logs/score_and_balance.log"),
        "score_and_balance",
        lambda: (score_papers(), balance_scored_papers()),
    )
