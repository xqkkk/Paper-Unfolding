"""Small shared primitives used by every pipeline stage."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any



PROJECT_ROOT = Path(__file__).resolve().parent
# Inputs (arXiv sources, decontamination lists, third-party SFT data) live under
# DATA_ROOT; every stage writes its artifacts under RESULTS_ROOT.
DATA_ROOT = Path(os.environ.get("DATA_ROOT", str(PROJECT_ROOT / "data")))
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", str(PROJECT_ROOT / "results")))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path}:{line_number}")
            yield row


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return count


class JsonlAppender:
    """Durable per-row appends for resumable synthesis."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def append(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())


def completed_keys(path: Path, field: str = "uid") -> set[str]:
    if not path.exists():
        return set()
    result: set[str] = set()
    for row in read_jsonl(path):
        value = row.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing {field!r} in resumable output {path}")
        if value in result:
            raise ValueError(f"Duplicate {field}={value!r} in {path}")
        result.add(value)
    return result


def normalize_for_matching(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def token_ngrams(text: str, size: int) -> set[tuple[str, ...]]:
    tokens = normalize_for_matching(text).split()
    if len(tokens) < size:
        return set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def paw_task_view(row: dict[str, Any]) -> dict[str, Any]:
    """Return the task object from the SciPAW-Bench row schema.

    The benchmark file stores paper metadata and task content in
    separate nested objects.  Internal synthesis rows are deliberately not
    accepted here: crossing that boundary must be an explicit export step.
    """

    required = {"benchmark", "version", "task_uid", "paper", "task"}
    if set(row) != required:
        raise ValueError(
            "SciPAW-Bench row must use the benchmark's nested schema; "
            f"expected={sorted(required)} actual={sorted(row)}"
        )
    if row["benchmark"] != "SciPAW-Bench" or row["version"] != "1.0":
        raise ValueError("Unsupported SciPAW-Bench name or version")
    if not isinstance(row["paper"], dict) or not isinstance(row["task"], dict):
        raise TypeError("SciPAW-Bench paper and task fields must be objects")
    if not isinstance(row["task_uid"], str) or not row["task_uid"]:
        raise ValueError("SciPAW-Bench row lacks task_uid")
    paper_fields = {
        "arxiv_id",
        "arxiv_version",
        "title",
        "published",
        "updated",
        "subject_group",
        "primary_category",
        "categories",
        "source_url",
    }
    task_fields = {
        "task_type",
        "language",
        "context_mode",
        "excerpt_block_ids",
        "query",
        "input_context",
        "expected_output_format",
        "target_length",
        "rubric",
        "checklist",
        "task_index_for_paper",
    }
    if set(row["paper"]) != paper_fields:
        raise ValueError("SciPAW-Bench paper metadata differs from the benchmark schema")
    if set(row["task"]) != task_fields:
        raise ValueError("SciPAW-Bench task object differs from the benchmark schema")
    return row["task"]


def paw_material_text(task: dict[str, Any]) -> str:
    """Extract the exact model-visible material from a SciPAW-Bench task."""

    mode = task.get("context_mode")
    context = task.get("input_context")
    if not isinstance(context, dict) or set(context) != {
        "excerpt",
        "block_ids",
        "section_titles",
    }:
        raise ValueError("SciPAW-Bench input_context has an invalid schema")
    material = context["excerpt"]
    block_ids = context["block_ids"]
    section_titles = context["section_titles"]
    if not isinstance(material, str):
        raise TypeError("SciPAW-Bench material must be text")
    if not isinstance(block_ids, list) or not all(isinstance(x, str) for x in block_ids):
        raise TypeError("SciPAW-Bench block_ids must be a string list")
    if not isinstance(section_titles, list) or not all(
        isinstance(x, str) for x in section_titles
    ):
        raise TypeError("SciPAW-Bench section_titles must be a string list")
    if mode == "none":
        if material or block_ids or section_titles:
            raise ValueError("Prompt-only SciPAW-Bench task unexpectedly contains source material")
        return ""
    if mode == "excerpt":
        if not material.strip() or not block_ids or not section_titles:
            raise ValueError("Excerpt SciPAW-Bench task lacks its model-visible source material")
        return material
    if mode == "full_paper":
        if not material.strip() or block_ids:
            raise ValueError("Full-paper SciPAW-Bench task lacks its complete model-visible paper")
        return material
    raise ValueError(f"Unsupported SciPAW-Bench context_mode={mode!r}")


def strip_reasoning_block(text: str) -> str:
    """Remove a leading chat-template reasoning block from a model response.

    The SFT generator runs with thinking enabled, so a server that returns the
    reasoning inside ``content`` prefixes the requested output with one
    ``<think>`` block. Only a complete leading block is removed; a block that is
    never closed means the response was cut off and is reported as a failure.
    """

    value = text.strip()
    if not value.startswith("<think>"):
        return value
    end = value.find("</think>")
    if end < 0:
        raise ValueError("Model response opens a reasoning block that is never closed")
    return value[end + len("</think>") :].strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Accept JSON or a fenced JSON object; never invent missing values."""

    candidate = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    value = json.loads(candidate)
    if not isinstance(value, dict):
        raise TypeError("Model response must be one JSON object")
    return value


def endpoint_credentials(endpoint: str | None) -> tuple[str, str]:
    """Resolve the base URL and API key for one model role.

    ``<ENDPOINT>_BASE_URL`` and ``<ENDPOINT>_API_KEY`` let a role use its own
    server (for example a local vLLM generator next to a hosted judge). A role
    without its own settings falls back to ``OPENAI_BASE_URL`` and
    ``OPENAI_API_KEY``.
    """

    base_url = os.environ.get(f"{endpoint}_BASE_URL") if endpoint else None
    api_key = os.environ.get(f"{endpoint}_API_KEY") if endpoint else None
    base_url = base_url or os.environ.get("OPENAI_BASE_URL")
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        names = f"{endpoint}_BASE_URL/{endpoint}_API_KEY or " if endpoint else ""
        raise RuntimeError(f"{names}OPENAI_BASE_URL and OPENAI_API_KEY are required")
    return base_url, api_key


class LLMClient:
    """OpenAI-compatible client with transport and bounded parse retries.

    Setting ``reasoning_effort`` selects the request shape of hosted reasoning
    models: the output budget is sent as ``max_completion_tokens`` and sampling
    parameters are omitted because those models reject them. Without it, the
    client sends ordinary sampling parameters for an open-weight server.
    """

    def __init__(
        self,
        model: str,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
        endpoint: str | None = None,
    ) -> None:
        from openai import OpenAI

        base_url, api_key = endpoint_credentials(endpoint)
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=600.0)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking

    def request_kwargs(self, prompt: str, system_prompt: str | None = None) -> dict[str, Any]:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
            kwargs["max_completion_tokens"] = self.max_tokens
            return kwargs
        extra_body: dict[str, Any] = {}
        if self.top_k is not None:
            extra_body["top_k"] = self.top_k
        if self.min_p is not None:
            extra_body["min_p"] = self.min_p
        if self.repetition_penalty != 1.0:
            extra_body["repetition_penalty"] = self.repetition_penalty
        if self.enable_thinking is not None:
            extra_body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        kwargs.update(
            {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "presence_penalty": self.presence_penalty,
                "max_tokens": self.max_tokens,
            }
        )
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        kwargs = self.request_kwargs(prompt, system_prompt)

        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Model returned empty content")
                answer = strip_reasoning_block(content)
                if not answer:
                    raise RuntimeError("Model returned a reasoning block and no output")
                return answer
            except Exception as exc:  # noqa: BLE001 - API clients expose heterogeneous errors
                last_error = exc
                if attempt == 4:
                    break
                time.sleep(min(30.0, 2.0**attempt + random.random()))
        raise RuntimeError(f"LLM request failed after retries: {last_error}")

    def complete_json(self, prompt: str, system_prompt: str | None = None) -> dict[str, Any]:
        last_error: Exception | None = None
        for _ in range(2):
            try:
                return parse_json_object(self.complete(prompt, system_prompt))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                last_error = exc
        raise ValueError(f"Model did not return valid JSON after two attempts: {last_error}")


def require_fields(row: dict[str, Any], fields: Iterable[str], context: str) -> None:
    missing = [field for field in fields if field not in row]
    if missing:
        raise ValueError(f"{context} is missing required fields: {missing}")


def require_prompt_budget(
    tokenizer: Any,
    prompt: str,
    *,
    context_tokens: int,
    output_tokens: int,
    stage: str,
) -> None:
    input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    chat_template_reserve = 256
    if input_tokens + output_tokens + chat_template_reserve > context_tokens:
        raise ValueError(
            f"{stage} exceeds the model context: input={input_tokens}, "
            f"output_budget={output_tokens}, context={context_tokens}"
        )


def run_logged(log_path: Path, name: str, function: Any) -> None:
    """Run one stage with a complete traceback in a dedicated log file."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.info("stage=%s cwd=%s", name, Path.cwd())
    try:
        function()
    except Exception:
        logger.exception("stage=%s failed", name)
        raise
    logger.info("stage=%s completed", name)
