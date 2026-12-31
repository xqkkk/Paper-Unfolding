"""Generate model responses and score the benchmark families in the paper.

The four writing benchmarks are graded by ``EVAL_JUDGE_MODEL`` (GPT-5.5 with
medium reasoning effort in the paper). Setting ``EVAL_RESPONSES_FROM`` to an
earlier run directory rescores that run's saved responses with another judge
instead of generating new ones. Qasper and QASA use reference metrics, and
LongBench v2 and general reasoning run through an external official harness.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import random
import re
import shlex
import string
import subprocess
import threading
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from common import (
    PROJECT_ROOT,
    LLMClient,
    paw_material_text,
    paw_task_view,
    read_jsonl,
    run_logged,
    write_jsonl,
)
from compile_paw_checks import compile_checker, run_checker
from preprocess import canonical_paper_id
from prompts import (
    HELLOBENCH_JUDGE_PROMPT,
    HELLOBENCH_JUDGE_SYSTEM,
    LONGBENCH_WRITE_JUDGE_PROMPT,
    PAW_JUDGE_PROMPT,
    WRITINGBENCH_JUDGE_PROMPT,
    WRITINGBENCH_JUDGE_SYSTEM,
    render,
)

# ==================== Configuration ====================

CONFIG_PATH = Path(os.environ.get("EVAL_CONFIG", "configs/evaluation.yaml"))
MODEL_PATH = os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-7B-Instruct")
RUN_ID = os.environ.get("EVAL_RUN_ID") or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL", "gpt-5.5")
JUDGE_REASONING_EFFORT = os.environ.get("EVAL_JUDGE_REASONING_EFFORT", "medium")
JUDGE_MAX_TOKENS = int(os.environ.get("EVAL_JUDGE_MAX_TOKENS", "32768"))
RESPONSES_FROM = os.environ.get("EVAL_RESPONSES_FROM", "")
SELECTED_BENCHMARKS = {
    name.strip() for name in os.environ.get("EVAL_BENCHMARKS", "").split(",") if name.strip()
}
MAX_JUDGE_CONCURRENCY = 48
MAX_JUDGE_IN_FLIGHT = MAX_JUDGE_CONCURRENCY * 3
JUDGE_ATTEMPTS = 5
HELLOBENCH_MAX_RESPONSE_WORDS = 16_000
HELLOBENCH_SCORE_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
LONGBENCH_WRITE_DIMENSIONS = (
    "Relevance",
    "Accuracy",
    "Coherence",
    "Clarity",
    "Breadth and Depth",
    "Reading Experience",
)


_thread_state = threading.local()


def judge_client() -> LLMClient:
    value = getattr(_thread_state, "judge", None)
    if value is None:
        effort = JUDGE_REASONING_EFFORT.strip().lower()
        value = LLMClient(
            JUDGE_MODEL,
            temperature=0.0,
            top_p=1.0,
            max_tokens=JUDGE_MAX_TOKENS,
            reasoning_effort=None if effort in {"", "none"} else effort,
            endpoint="JUDGE",
        )
        _thread_state.judge = value
    return value


def judge(prompt: str, parse: Callable[[str], Any], system_prompt: str | None = None) -> Any:
    """Ask the judge until its reply parses; a reply that never parses fails the run."""

    last_error: Exception | None = None
    for _ in range(JUDGE_ATTEMPTS):
        try:
            return parse(judge_client().complete(prompt, system_prompt))
        except (KeyError, SyntaxError, TypeError, ValueError) as exc:
            last_error = exc
    raise ValueError(f"Judge reply did not parse after {JUDGE_ATTEMPTS} attempts: {last_error}")


def reply_payload(text: str) -> Any:
    """Parse a judge reply that may wrap its JSON (or Python literal) in a code fence."""

    value = text.strip()
    fence = re.search(r"```(?:json|python)?\s*(.*?)```", value, flags=re.DOTALL)
    if fence:
        value = fence.group(1).strip()
    try:
        return json.loads(value, strict=False)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        pass
    start = min((i for i in (value.find("{"), value.find("[")) if i >= 0), default=-1)
    end = max(value.rfind("}"), value.rfind("]"))
    if start < 0 or end <= start:
        raise ValueError("Judge reply contains no JSON value")
    return json.loads(value[start : end + 1], strict=False)


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)
    value = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("benchmarks"), list):
        raise TypeError("Evaluation config must contain a benchmarks list")
    return value


def project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sample_identifier(row: dict[str, Any]) -> str:
    return str(row.get("task_uid") or row.get("sample_id") or row.get("id") or "")


# ==================== SciPAW-Bench inputs ====================


def load_paw_source_pool(path: Path) -> dict[str, str]:
    """Load the cleaned held-out papers used to materialize full-paper tasks."""

    if not path.is_file():
        raise FileNotFoundError(path)
    result: dict[str, str] = {}
    for row in read_jsonl(path):
        paper_id = canonical_paper_id(str(row.get("id") or row.get("arxiv_id") or ""))
        content = row.get("content")
        if not paper_id or not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"SciPAW-Bench source-pool row must contain a stable paper ID and cleaned content: {path}"
            )
        if paper_id in result:
            raise ValueError(f"Duplicate SciPAW-Bench source paper {paper_id!r} in {path}")
        result[paper_id] = content
    if not result:
        raise ValueError(f"SciPAW-Bench source pool is empty: {path}")
    return result


def published_paw_index(path: Path) -> list[dict[str, str]]:
    """Restore the original positions, then verify both nested samples."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 2940 or len({r["task_uid"] for r in rows}) != len(rows):
        raise ValueError("Expected an index of 2,940 distinct tasks")
    rows.sort(key=lambda row: int(row["index"]))
    first = set(random.Random(42).sample(range(len(rows)), 300))
    remaining = [i for i in range(len(rows)) if i not in first]
    extended = first | set(random.Random(43).sample(remaining, 200))
    for i, row in enumerate(rows):
        if int(row["index"]) != i or row["in_data"] not in {"0", "1"}:
            raise ValueError(f"Invalid benchmark index at position {i}")
        if row["eval_300"] != str(int(i in first)) or row["eval_500"] != str(int(i in extended)):
            raise ValueError(f"Incorrect split membership at position {i}")
    return rows


def sample_paw_rows(
    rows: list[dict[str, Any]], size: int, seed: int, *, task_index: Path | None = None
) -> list[dict[str, Any]]:
    """Sample a new pool, or select the paper's tasks by ID across file reorderings."""
    if not 0 < size <= len(rows):
        raise ValueError(f"SciPAW-Bench sample size {size} is outside 1..{len(rows)}")
    if task_index is not None:
        if size not in (300, 500) or seed != 42:
            raise ValueError("Published splits use seed 42 and size 300 or 500")
        index = published_paw_index(task_index)
        by_id = {row["task_uid"]: row for row in rows}
        if len(rows) != len(index) or set(by_id) != {r["task_uid"] for r in index}:
            raise ValueError("Indexed evaluation requires the full original task set")
        selected = []
        for item in index:
            row = by_id[item["task_uid"]]
            task = row.get("task", row)
            if any(task[key] != item[key] for key in ("task_type", "context_mode")):
                raise ValueError(f"Task metadata mismatch for {item['task_uid']}")
            if item[f"eval_{size}"] == "1":
                selected.append(row)
        return selected
    return [rows[index] for index in sorted(random.Random(seed).sample(range(len(rows)), size))]


def normalize_paw_rows(
    rows: list[dict[str, Any]], source_pool_path: Path | None = None
) -> list[dict[str, Any]]:
    """Validate SciPAW-Bench rows and materialize their exact model-visible text."""

    source_pool: dict[str, str] | None = None
    normalized: list[dict[str, Any]] = []
    for row in rows:
        task = dict(paw_task_view(row))
        context = task["input_context"]
        if (
            task["context_mode"] == "full_paper"
            and isinstance(context, dict)
            and not str(context.get("excerpt") or "").strip()
        ):
            if source_pool_path is None:
                raise ValueError(
                    "A full-paper SciPAW-Bench task omits its body. Configure source_papers_jsonl "
                    "with the cleaned held-out paper pool; no fallback source is permitted."
                )
            if source_pool is None:
                source_pool = load_paw_source_pool(source_pool_path)
            paper_id = canonical_paper_id(str(row["paper"].get("arxiv_id") or ""))
            if paper_id not in source_pool:
                raise ValueError(
                    f"Full-paper SciPAW-Bench task {row['task_uid']} has no source body for {paper_id}"
                )
            task["input_context"] = {
                "excerpt": source_pool[paper_id],
                "block_ids": [],
                "section_titles": list(context.get("section_titles") or []),
            }
        material = paw_material_text(task)
        query = task["query"].strip()
        normalized.append(
            {
                "task_uid": row["task_uid"],
                "sample_id": row["task_uid"],
                "prompt": query if not material else f"{query}\n\nSource material:\n{material.strip()}",
                "paper": row["paper"],
                "task_type": task["task_type"],
                "language": task["language"],
                "context_mode": task["context_mode"],
                "query": query,
                "input_context": material,
                "expected_output_format": task["expected_output_format"],
                "target_length": task["target_length"],
                "rubric": task["rubric"],
                "checklist": task["checklist"],
                "task_index_for_paper": task["task_index_for_paper"],
            }
        )
    identifiers = [sample_identifier(row) for row in normalized]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("SciPAW-Bench contains missing or duplicate task IDs")
    return normalized


def load_paw_checkers(
    path: Path, rows: list[dict[str, Any]], expected_sha256: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if expected_sha256:
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha256:
                raise ValueError("SciPAW-Bench checks changed since data preparation")
    task_ids = {sample_identifier(row) for row in rows}
    result: dict[str, list[dict[str, Any]]] = {}
    for value in read_jsonl(path):
        task_uid = str(value.get("task_uid") or "")
        if not task_uid or task_uid in result:
            raise ValueError("SciPAW-Bench checker sidecar contains missing or duplicate task IDs")
        if not isinstance(value.get("items"), list):
            raise ValueError("SciPAW-Bench checker sidecar row lacks items")
        result[task_uid] = value["items"]
    missing = task_ids - set(result)
    if missing:
        raise ValueError(f"SciPAW-Bench checker sidecar lacks {len(missing)} evaluated tasks")
    return {task_uid: result[task_uid] for task_uid in task_ids}


def load_benchmark_rows(benchmark: dict[str, Any]) -> list[dict[str, Any]]:
    input_path = project_path(benchmark["input_jsonl"])
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    rows = list(read_jsonl(input_path))
    if not rows:
        raise ValueError(f"Benchmark {benchmark['name']} is empty")
    if benchmark["metric"] == "paw_bench":
        if "sample_size" in benchmark:
            index_path = benchmark.get("task_index")
            rows = sample_paw_rows(
                rows, int(benchmark["sample_size"]), int(benchmark["sample_seed"]),
                task_index=project_path(index_path) if index_path else None,
            )
        source_pool = benchmark.get("source_papers_jsonl")
        rows = normalize_paw_rows(rows, project_path(source_pool) if source_pool else None)
    identifiers = [sample_identifier(row) for row in rows]
    if any(not value for value in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Benchmark {benchmark['name']} has missing or duplicate sample IDs")
    if not all(isinstance(row.get("prompt"), str) and row["prompt"].strip() for row in rows):
        raise ValueError(f"Benchmark {benchmark['name']} has a row without a prompt")
    return rows


# ==================== Generation ====================


def visible_answer(raw_response: str, *, prefilled_think: bool = False) -> str:
    """Remove a model's visible reasoning block before task scoring."""

    stripped = raw_response.strip()
    if "<think>" not in stripped:
        if prefilled_think:
            end = stripped.find("</think>")
            return "" if end < 0 else stripped[end + len("</think>") :].strip()
        return stripped
    start = stripped.find("<think>")
    end = stripped.find("</think>", start + len("<think>"))
    if end < 0:
        return ""
    return stripped[end + len("</think>") :].strip()


class ModelGenerator:
    def __init__(self) -> None:
        from transformers import AutoTokenizer

        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=False)
        if not self.tokenizer.chat_template:
            raise ValueError(f"Model tokenizer has no chat template: {MODEL_PATH}")
        probe = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "template probe"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        assistant_suffix = probe.rsplit("<|im_start|>assistant", 1)[-1]
        self.prefills_think = "<think>" in assistant_suffix
        self.engine = LLM(model=MODEL_PATH, trust_remote_code=False)

    def generate(
        self, rows: list[dict[str, Any]], output_path: Path, generation: dict[str, Any]
    ) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in rows
        ]
        generated = self.engine.generate(
            prompts,
            SamplingParams(
                temperature=float(generation["temperature"]),
                top_p=float(generation["top_p"]),
                seed=int(generation["seed"]),
                max_tokens=int(generation["max_new_tokens"]),
            ),
            use_tqdm=True,
        )
        if len(generated) != len(rows):
            raise RuntimeError("vLLM returned an incomplete response set")
        outputs = [
            {
                "sample_id": sample_identifier(row),
                "raw_response": result.outputs[0].text,
                "response": visible_answer(
                    result.outputs[0].text, prefilled_think=self.prefills_think
                ),
            }
            for row, result in zip(rows, generated, strict=True)
        ]
        write_jsonl(output_path, outputs)
        return outputs


def load_saved_responses(
    run_dir: Path, name: str, rows: list[dict[str, Any]], output_path: Path
) -> list[dict[str, Any]]:
    """Reuse an earlier run's responses so that only the judge changes."""

    saved = list(read_jsonl(run_dir / name / "responses.jsonl"))
    saved_ids = [str(row.get("sample_id") or "") for row in saved]
    if len(set(saved_ids)) != len(saved_ids) or set(saved_ids) != {
        sample_identifier(row) for row in rows
    }:
        raise ValueError(f"Saved responses for {name} do not match the benchmark sample IDs")
    write_jsonl(output_path, saved)
    return saved


# ==================== Writing judges ====================


def parse_writingbench(text: str) -> int:
    value = reply_payload(text)
    score = value["score"]
    if not isinstance(value.get("reason"), str) or score not in range(1, 11) or isinstance(score, bool):
        raise ValueError("WritingBench judge must return an integer score 1-10 and a reason")
    return int(score)


def score_writingbench(row: dict[str, Any], response: str) -> dict[str, Any]:
    """Judge each of the five prompt-specific criteria on the official 1-10 scale."""

    scores = [
        judge(
            WRITINGBENCH_JUDGE_PROMPT.format(query=row["prompt"], response=response, criteria=criterion),
            parse_writingbench,
            WRITINGBENCH_JUDGE_SYSTEM,
        )
        for criterion in row["criteria"]
    ]
    return {"score": sum(scores) / len(scores), "criterion_scores": scores}


def hellobench_parser(count: int) -> Callable[[str], list[float]]:
    def parse(text: str) -> list[float]:
        items = reply_payload(text)
        if not isinstance(items, list) or len(items) != count:
            raise ValueError(f"HelloBench judge must grade exactly {count} checklist items")
        scores: dict[int, float] = {}
        for item in items:
            index, score = int(item["checklist_id"]), float(item["evaluation_score"])
            if index in scores or index not in range(count) or score not in HELLOBENCH_SCORE_LEVELS:
                raise ValueError("HelloBench judge returned an invalid checklist grade")
            scores[index] = score
        return [scores[index] for index in range(count)]

    return parse


def score_hellobench(row: dict[str, Any], response: str) -> dict[str, Any]:
    """Grade every checklist item on the official five-level scale, weighted to 0-100."""

    words = response.split()
    if len(words) > HELLOBENCH_MAX_RESPONSE_WORDS:
        response = " ".join(words[:HELLOBENCH_MAX_RESPONSE_WORDS])
    checklists = [
        {"checklist_id": index, "checklist_content": item}
        for index, item in enumerate(row["checklists"])
    ]
    grades = judge(
        HELLOBENCH_JUDGE_PROMPT.format(
            instruction=row["prompt"],
            response=response,
            checklists=json.dumps(checklists, ensure_ascii=False),
            num_checklist=len(checklists),
        ),
        hellobench_parser(len(checklists)),
        HELLOBENCH_JUDGE_SYSTEM,
    )
    score = sum(grade * weight for grade, weight in zip(grades, row["weights"], strict=True))
    return {"score": score, "checklist_scores": grades}


def parse_longbench_write(text: str) -> dict[str, float]:
    value = reply_payload(text)
    scores = {dimension: float(value[dimension]) for dimension in LONGBENCH_WRITE_DIMENSIONS}
    if not all(1.0 <= score <= 5.0 for score in scores.values()):
        raise ValueError("LongBench-Write dimension scores must lie in [1, 5]")
    return scores


def score_longbench_write(row: dict[str, Any], response: str) -> dict[str, Any]:
    """Judge the six official quality dimensions and map the 1-5 scale to 0-100."""

    prompt = LONGBENCH_WRITE_JUDGE_PROMPT.replace("$INST$", row["prompt"]).replace(
        "$RESPONSE$", response
    )
    scores = judge(prompt, parse_longbench_write)
    quality = sum((score - 1.0) * 25.0 for score in scores.values()) / len(scores)
    return {"quality_score": quality, "dimension_scores": scores}


def paw_parser(
    rubric: list[dict[str, Any]], semantic_indices: list[int]
) -> Callable[[str], tuple[dict[str, int], dict[int, bool]]]:
    expected_names = {item["name"] for item in rubric}

    def parse(text: str) -> tuple[dict[str, int], dict[int, bool]]:
        verdict = reply_payload(text)
        if not isinstance(verdict, dict) or set(verdict) != {"rubric", "checklist"}:
            raise ValueError("SciPAW-Bench judge returned an unexpected outer schema")
        scores: dict[str, int] = {}
        for entry in verdict["rubric"]:
            name, score = entry["name"], entry["score"]
            if name in scores or name not in expected_names:
                raise ValueError(f"SciPAW-Bench judge returned an unknown or duplicate rubric name: {name!r}")
            if isinstance(score, bool) or score not in range(1, 11):
                raise ValueError("SciPAW-Bench judge returned a rubric score outside [1, 10]")
            scores[name] = score
        passes: dict[int, bool] = {}
        for entry in verdict["checklist"]:
            index, passed = entry["index"], entry["pass"]
            if index not in semantic_indices or index in passes or not isinstance(passed, bool):
                raise ValueError("SciPAW-Bench judge returned an unknown, duplicate, or non-boolean verdict")
            passes[index] = passed
        if set(scores) != expected_names or set(passes) != set(semantic_indices):
            raise ValueError("SciPAW-Bench judge did not grade every rubric criterion and checklist item")
        return scores, passes

    return parse


def score_paw_task(
    row: dict[str, Any], response: str, checker_items: list[dict[str, Any]]
) -> dict[str, Any]:
    """Weighted rubric (0-100) and weighted checklist pass rate (0-1) for one task."""

    rubric, checklist = row["rubric"], row["checklist"]
    if not 4 <= len(rubric) <= 6 or not 3 <= len(checklist) <= 6:
        raise ValueError("SciPAW-Bench rubric/checklist cardinality differs from the benchmark contract")
    for label, items in (("rubric", rubric), ("checklist", checklist)):
        total = sum(float(item["weight"]) for item in items)
        if abs(total - 1.0) > 0.02:
            raise ValueError(f"SciPAW-Bench {label} weights sum to {total}, expected 1")
    by_index = {item.get("index"): item for item in checker_items}
    if len(checker_items) != len(checklist) or set(by_index) != set(range(len(checklist))):
        raise ValueError("SciPAW-Bench checker indices are incomplete or duplicated")

    material = str(row.get("input_context") or "")
    outcomes: dict[int, bool] = {}
    semantic_indices: list[int] = []
    for index in range(len(checklist)):
        item = by_index[index]
        if item.get("mode") == "code" and isinstance(item.get("code"), str) and item["code"].strip():
            try:
                outcomes[index] = run_checker(compile_checker(item["code"]), response, material)
                continue
            except Exception:  # noqa: BLE001 - a checker that cannot run is graded by the judge
                pass
        elif not (item.get("mode") == "llm" and item.get("code") is None):
            raise ValueError(f"SciPAW-Bench checker {index} has an invalid mode/code contract")
        semantic_indices.append(index)

    rubric_block = "\n".join(
        f"- {item['name']} (weight {item['weight']}): {item['description']}" for item in rubric
    )
    checklist_block = (
        "\n".join(f"[{index}] {checklist[index]['item']}" for index in semantic_indices)
        if semantic_indices
        else "(none; all checklist items are code-graded)"
    )
    material_block = (
        f"PROVIDED SOURCE MATERIAL:\n{material}"
        if material
        else "NO SOURCE MATERIAL WAS PROVIDED FOR THIS TASK."
    )
    scores, passes = judge(
        render(
            PAW_JUDGE_PROMPT,
            material_block=material_block,
            query=row["query"],
            answer=response,
            rubric_block=rubric_block,
            checklist_block=checklist_block,
        ),
        paw_parser(rubric, semantic_indices),
    )
    outcomes.update(passes)
    return {
        "rubric_score": 10.0 * sum(float(item["weight"]) * scores[item["name"]] for item in rubric),
        "checklist_score": sum(
            float(item["weight"]) * outcomes[index] for index, item in enumerate(checklist)
        ),
        "rubric_scores": scores,
        "checklist_passes": [outcomes[index] for index in range(len(checklist))],
        "judge_graded_items": semantic_indices,
    }


def bounded_parallel(
    pairs: Iterable[tuple[dict[str, Any], str]],
    worker: Callable[[dict[str, Any], str], dict[str, Any]],
) -> list[dict[str, Any]]:
    iterator = iter(pairs)
    results: list[dict[str, Any]] = []
    in_flight: dict[Future[dict[str, Any]], str] = {}
    with ThreadPoolExecutor(max_workers=MAX_JUDGE_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_JUDGE_IN_FLIGHT:
                try:
                    row, response = next(iterator)
                except StopIteration:
                    break
                sample_id = sample_identifier(row)
                future = executor.submit(
                    lambda r=row, s=response, i=sample_id: {"sample_id": i, **worker(r, s)}
                )
                in_flight[future] = sample_id
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                sample_id = in_flight.pop(future)
                try:
                    results.append(future.result())
                except Exception as exc:
                    raise RuntimeError(f"Judge failed for sample {sample_id}: {exc}") from exc
    return sorted(results, key=lambda row: row["sample_id"])


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def evaluate_judged(
    metric: str,
    rows: list[dict[str, Any]],
    responses: list[dict[str, Any]],
    paw_checkers: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    response_map = {row["sample_id"]: row["response"] for row in responses}
    pairs = [(row, response_map[sample_identifier(row)]) for row in rows]
    if metric == "writingbench":
        details = bounded_parallel(pairs, score_writingbench)
        academic = {sample_identifier(row) for row in rows if row["academic_engineering"]}
        return details, {
            "score": 10.0 * mean([row["score"] for row in details]),
            "academic_engineering_score": 10.0
            * mean([row["score"] for row in details if row["sample_id"] in academic]),
            "samples": len(details),
            "academic_engineering_samples": len(academic),
        }
    if metric == "hellobench":
        details = bounded_parallel(pairs, score_hellobench)
        return details, {"score": mean([row["score"] for row in details]), "samples": len(details)}
    if metric == "longbench_write":
        details = bounded_parallel(pairs, score_longbench_write)
        return details, {
            "quality_score": mean([row["quality_score"] for row in details]),
            "samples": len(details),
        }
    if metric == "paw_bench":
        if paw_checkers is None:
            raise ValueError("SciPAW-Bench scoring requires the checker sidecar")
        details = bounded_parallel(
            pairs, lambda row, response: score_paw_task(row, response, paw_checkers[row["task_uid"]])
        )
        return details, {
            "rubric_score": mean([row["rubric_score"] for row in details]),
            "checklist_score": mean([row["checklist_score"] for row in details]),
            "tasks": len(details),
        }
    raise ValueError(f"Unknown judged metric {metric!r}")


# ==================== Reference metrics ====================


def normalize_answer(text: str) -> list[str]:
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return [token for token in text.split() if token not in {"a", "an", "the"}]


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction)
    gold = normalize_answer(reference)
    if not predicted or not gold:
        return float(predicted == gold)
    overlap = sum((Counter(predicted) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_reference_metric(
    metric: str, rows: list[dict[str, Any]], responses: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    from rouge_score import rouge_scorer

    response_map = {row["sample_id"]: row["response"] for row in responses}
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    details: list[dict[str, Any]] = []
    for row in rows:
        sample_id = sample_identifier(row)
        references = row["references"]
        if not isinstance(references, list) or not all(isinstance(value, str) for value in references):
            raise ValueError(f"Reference row {sample_id} lacks text references")
        prediction = response_map[sample_id]
        if metric == "qasper_f1":
            score = max(token_f1(prediction, reference) for reference in references)
        elif metric == "qasa_rouge_l":
            score = max(rouge.score(reference, prediction)["rougeL"].fmeasure for reference in references)
        else:
            raise ValueError(f"Unknown reference metric {metric!r}")
        details.append({"sample_id": sample_id, "score": score, "response": prediction})
    return details, {"score": 100.0 * mean([row["score"] for row in details]), "samples": len(details)}


def run_official_lm_eval(
    tasks: list[str], settings: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    command = os.environ.get("LM_EVAL_COMMAND", "")
    if not command:
        raise RuntimeError("LM_EVAL_COMMAND is required for official reasoning evaluation")
    environment = os.environ.copy()
    environment.update(
        {
            "LM_EVAL_MODEL_PATH": MODEL_PATH,
            "LM_EVAL_TASKS": ",".join(tasks),
            "LM_EVAL_SETTINGS_JSON": json.dumps(settings, separators=(",", ":")),
            "LM_EVAL_OUTPUT_DIR": str(output_dir),
        }
    )
    completed = subprocess.run(shlex.split(command), env=environment, check=False)
    if completed.returncode:
        raise RuntimeError(f"Official lm-eval command failed with status {completed.returncode}")
    summary_path = output_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Official evaluation adapter did not write the required {summary_path}"
        )
    value = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Official evaluation summary is empty or invalid: {summary_path}")
    return value


def writing_table_average(summaries: dict[str, Any]) -> float:
    """Equal mean of WritingBench, SciPAW-Bench rubric, HelloBench (two subsets first), LongBench-Write."""

    writing = float(summaries["writingbench"]["score"])
    paw = float(summaries["paw_bench"]["rubric_score"])
    hello = (
        float(summaries["hellobench_open_qa"]["score"])
        + float(summaries["hellobench_heuristic"]["score"])
    ) / 2.0
    longbench = float(summaries["longbench_write"]["quality_score"])
    return (writing + paw + hello + longbench) / 4.0


JUDGED_METRICS = {"writingbench", "hellobench", "longbench_write", "paw_bench"}
WRITING_TABLE = {"writingbench", "paw_bench", "hellobench_open_qa", "hellobench_heuristic", "longbench_write"}


def run() -> None:
    config = load_config()
    root = project_path(config.get("output_root", "results/evaluation")) / Path(MODEL_PATH).name / RUN_ID
    root.mkdir(parents=True, exist_ok=False)
    benchmarks = [
        benchmark
        for benchmark in config["benchmarks"]
        if not SELECTED_BENCHMARKS or benchmark["name"] in SELECTED_BENCHMARKS
    ]
    unknown = SELECTED_BENCHMARKS - {benchmark["name"] for benchmark in benchmarks}
    if unknown:
        raise ValueError(f"EVAL_BENCHMARKS names benchmarks absent from the config: {sorted(unknown)}")
    summaries: dict[str, Any] = {}
    generator: ModelGenerator | None = None
    for benchmark in benchmarks:
        name, metric = benchmark["name"], benchmark["metric"]
        if metric == "official_lm_eval" and RESPONSES_FROM:
            continue
        benchmark_dir = root / name
        benchmark_dir.mkdir()
        if metric == "official_lm_eval":
            settings = benchmark.get("settings", {})
            if not isinstance(settings, dict):
                raise TypeError(f"Official benchmark {name} settings must be a mapping")
            summaries[name] = run_official_lm_eval(benchmark["tasks"], settings, benchmark_dir)
            continue
        rows = load_benchmark_rows(benchmark)
        checkers = None
        if metric == "paw_bench":
            checkers = load_paw_checkers(
                project_path(benchmark["checkers_jsonl"]), rows, benchmark.get("checkers_sha256")
            )
        if RESPONSES_FROM:
            responses = load_saved_responses(
                Path(RESPONSES_FROM), name, rows, benchmark_dir / "responses.jsonl"
            )
        else:
            if generator is None:
                generator = ModelGenerator()
            generation = {**config["generation"], **benchmark.get("generation", {})}
            responses = generator.generate(rows, benchmark_dir / "responses.jsonl", generation)
        if metric in JUDGED_METRICS:
            details, summary = evaluate_judged(metric, rows, responses, checkers)
        else:
            details, summary = score_reference_metric(metric, rows, responses)
        write_jsonl(benchmark_dir / "scores.jsonl", details)
        (benchmark_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summaries[name] = summary
    if WRITING_TABLE <= set(summaries):
        summaries["writing_average"] = writing_table_average(summaries)
    (root / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (root / "run_config.json").write_text(
        json.dumps(
            {
                "model": MODEL_PATH,
                "judge": JUDGE_MODEL,
                "judge_reasoning_effort": JUDGE_REASONING_EFFORT,
                "responses_from": RESPONSES_FROM or None,
                "prefills_think": generator.prefills_think if generator is not None else None,
                "config": config,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    run_logged(
        Path("logs/evaluation") / Path(MODEL_PATH).name / RUN_ID / "controller.log",
        "evaluate",
        run,
    )
