"""Compile SciPAW-Bench checklist items into deterministic checkers when possible."""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from common import (
    RESULTS_ROOT,
    JsonlAppender,
    LLMClient,
    completed_keys,
    paw_task_view,
    read_jsonl,
    run_logged,
)
from prompts import PAW_CHECK_COMPILER_PROMPT, render

# ==================== Configuration ====================

BENCHMARK_JSONL = RESULTS_ROOT / "paw_bench.jsonl"
OUTPUT_JSONL = RESULTS_ROOT / "paw_bench.checks.jsonl"
MODEL = os.environ.get("PAW_MODEL", "gpt-5.5")
MAX_CONCURRENCY = 24
MAX_IN_FLIGHT = MAX_CONCURRENCY * 3
MAX_CHECK_TEXT_CHARS = 300_000


SAFE_BUILTINS = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "str": str,
    "chr": chr,  # Some checklist rules express line breaks and quotation marks by code point.
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "tuple": tuple,
    "set": set,
    "dict": dict,
    "any": any,
    "all": all,
    "sorted": sorted,
    "reversed": reversed,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "iter": iter,
    "next": next,
    "True": True,
    "False": False,
    "None": None,
}
FORBIDDEN_CODE = re.compile(
    r"__|\bimport\b|\bopen\b|\beval\b|\bexec\b|\bcompile\b|\bglobals\b|"
    r"\blocals\b|\bgetattr\b|\bsetattr\b|\binput\b|\bos\b|\bsys\b|\bsubprocess\b",
    re.IGNORECASE,
)


_thread_state = threading.local()


def llm_client() -> LLMClient:
    value = getattr(_thread_state, "checker_client", None)
    if value is None:
        value = LLMClient(
            MODEL,
            temperature=0.0,
            top_p=1.0,
            max_tokens=32_768,
            reasoning_effort="medium",
            endpoint="PAW",
        )
        _thread_state.checker_client = value
    return value


def compile_checker(code: str) -> Callable[[str, str], bool]:
    """Compile a small checker in a restricted namespace."""

    if FORBIDDEN_CODE.search(code):
        raise ValueError("Checker uses a forbidden construct")
    namespace: dict[str, Any] = {"re": re, "__builtins__": SAFE_BUILTINS}
    exec(compile(code, "<paw-checker>", "exec"), namespace)  # noqa: S102
    checker = namespace.get("check")
    if not callable(checker):
        raise ValueError("Checker defines no callable check(answer, material)")
    return checker


def run_checker(checker: Callable[[str, str], bool], answer: str, material: str) -> bool:
    value = checker(answer[:MAX_CHECK_TEXT_CHARS], material[:MAX_CHECK_TEXT_CHARS])
    if not isinstance(value, bool):
        raise TypeError("Checker must return bool")
    return value


def validate_checker(code: str) -> None:
    checker = compile_checker(code)
    probes = (
        ("", ""),
        ("## Results\n\n- first\n- second\n\n42.6%", "source 42.6%"),
        ("word " * 500, "material " * 200),
    )
    for answer, material in probes:
        run_checker(checker, answer, material)


def normalize_compilation(value: dict[str, Any], expected_items: int) -> list[dict[str, Any]]:
    if set(value) != {"items"} or not isinstance(value["items"], list):
        raise ValueError("Checker compiler returned an invalid outer schema")
    by_index: dict[int, dict[str, Any]] = {}
    for item in value["items"]:
        if not isinstance(item, dict) or set(item) != {"index", "mode", "code", "reason"}:
            raise ValueError("Checker compiler returned an invalid item schema")
        index = item["index"]
        if not isinstance(index, int) or index in by_index:
            raise ValueError("Checker indices must be unique integers")
        by_index[index] = item
    if set(by_index) != set(range(expected_items)):
        raise ValueError("Checker compiler did not return every checklist index exactly once")

    normalized: list[dict[str, Any]] = []
    for index in range(expected_items):
        item = by_index[index]
        mode = item["mode"]
        code = item["code"]
        reason = item["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Checker classification reason is empty")
        if mode == "code":
            if not isinstance(code, str) or not code.strip():
                raise ValueError("Code-mode checklist item contains no checker")
            try:
                validate_checker(code)
            except Exception as exc:
                raise ValueError(
                    f"Generated checker for checklist item {index} failed validation: {exc}"
                ) from exc
            normalized.append(
                {"index": index, "mode": "code", "code": code, "reason": reason.strip()}
            )
        elif mode == "llm":
            if code is not None:
                raise ValueError("LLM-mode checklist item must set code to null")
            normalized.append(
                {"index": index, "mode": "llm", "code": None, "reason": reason.strip()}
            )
        else:
            raise ValueError(f"Unknown checker mode: {mode!r}")
    return normalized


def build_prompt(row: dict[str, Any]) -> str:
    task = paw_task_view(row)
    block = "\n".join(
        f"[{index}] {item['item']}" for index, item in enumerate(task["checklist"])
    )
    return render(PAW_CHECK_COMPILER_PROMPT, query=task["query"], checklist_block=block)


def bounded_parallel(
    rows: Iterable[dict[str, Any]], worker: Callable[[dict[str, Any]], dict[str, Any]]
) -> Iterable[dict[str, Any]]:
    iterator = iter(rows)
    in_flight: dict[Future[dict[str, Any]], str] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_IN_FLIGHT:
                try:
                    row = next(iterator)
                except StopIteration:
                    break
                in_flight[executor.submit(worker, row)] = row["task_uid"]
            if not in_flight:
                return
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                task_uid = in_flight.pop(future)
                try:
                    yield future.result()
                except Exception as exc:
                    raise RuntimeError(f"Checklist compilation failed for {task_uid}: {exc}") from exc


def validate_output() -> None:
    task_ids = {row["task_uid"] for row in read_jsonl(BENCHMARK_JSONL)}
    rows = list(read_jsonl(OUTPUT_JSONL))
    output_ids = {row["task_uid"] for row in rows}
    if len(output_ids) != len(rows) or output_ids != task_ids:
        raise ValueError("Compiled checker IDs do not exactly match SciPAW-Bench task IDs")
    for row in rows:
        if not isinstance(row.get("items"), list):
            raise ValueError("Compiled checker row lacks items")
        for item in row["items"]:
            if item["mode"] == "code":
                validate_checker(item["code"])


def run() -> None:
    if not BENCHMARK_JSONL.is_file():
        raise FileNotFoundError(BENCHMARK_JSONL)
    done = completed_keys(OUTPUT_JSONL, "task_uid")
    output = JsonlAppender(OUTPUT_JSONL)

    def worker(row: dict[str, Any]) -> dict[str, Any]:
        task = paw_task_view(row)
        value = llm_client().complete_json(build_prompt(row))
        items = normalize_compilation(value, len(task["checklist"]))
        return {"task_uid": row["task_uid"], "items": items}

    pending = (row for row in read_jsonl(BENCHMARK_JSONL) if row["task_uid"] not in done)
    for row in bounded_parallel(pending, worker):
        output.append(row)
    validate_output()


if __name__ == "__main__":
    run_logged(Path("logs/compile_paw_checks.log"), "compile_paw_checks", run)
