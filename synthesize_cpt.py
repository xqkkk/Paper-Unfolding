"""Unfold cleaned papers into a request and a plain-text CPT target."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from common import (
    RESULTS_ROOT,
    JsonlAppender,
    LLMClient,
    completed_keys,
    read_jsonl,
    require_prompt_budget,
    run_logged,
)
from prompts import (
    cpt_abstract_plan_prompt,
    cpt_article_request_prompt,
    cpt_global_plan_prompt,
    cpt_section_plan_prompt,
    cpt_section_summary_prompt,
)

# ==================== Configuration ====================

INPUT_JSONL = RESULTS_ROOT / "papers.cpt.filtered.jsonl"
OUTPUT_JSONL = RESULTS_ROOT / "cpt_trajectories.jsonl"
REJECTED_JSONL = RESULTS_ROOT / "cpt_rejected.jsonl"
GENERATOR_MODEL = os.environ.get("CPT_GENERATOR_MODEL", "Qwen3.5-27B")
GENERATOR_TOKENIZER = os.environ.get("CPT_GENERATOR_TOKENIZER", GENERATOR_MODEL)
MIN_SECTION_CHARS = 30
MAX_CONTEXT_TOKENS = 131_072
MAX_OUTPUT_TOKENS = 8_192
CPT_MAX_WORKERS = int(os.environ.get("CPT_MAX_WORKERS", "8"))
if CPT_MAX_WORKERS < 1:
    raise ValueError("CPT_MAX_WORKERS must be positive")


_tokenizer: Any | None = None
_tokenizer_lock = threading.Lock()


def generation_tokenizer() -> Any:
    global _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            from transformers import AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(GENERATOR_TOKENIZER, trust_remote_code=False)
    return _tokenizer


def client() -> LLMClient:
    return LLMClient(
        GENERATOR_MODEL,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        enable_thinking=False,
        max_tokens=MAX_OUTPUT_TOKENS,
        endpoint="CPT_GENERATOR",
    )


def complete_checked(llm: LLMClient, prompt: str, stage: str) -> str:
    require_prompt_budget(
        generation_tokenizer(),
        prompt,
        context_tokens=MAX_CONTEXT_TOKENS,
        output_tokens=MAX_OUTPUT_TOKENS,
        stage=stage,
    )
    value = llm.complete(prompt).strip()
    if not value:
        raise ValueError(f"{stage} returned empty text")
    return value


def summary_block(sections: list[dict[str, Any]], summaries: list[str]) -> str:
    return "\n\n".join(
        f"[{index + 1}. {section['title']}]\n{summary}"
        for index, (section, summary) in enumerate(zip(sections, summaries, strict=True))
    )


def synthesize_paper(
    paper: dict[str, Any],
    pool: ThreadPoolExecutor | None = None,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Use one pool for both parallel stages and retain the source section order."""
    if pool is None:
        with ThreadPoolExecutor(max_workers=CPT_MAX_WORKERS) as workers:
            return synthesize_paper(paper, workers, llm)

    sections = [
        section for section in paper["sections"] if len(section["text"].strip()) >= MIN_SECTION_CHARS
    ]
    if len(sections) < 3:
        raise ValueError("fewer than three retained substantive sections")
    if llm is None:
        llm = client()
    title = paper["title"]
    abstract = paper.get("abstract")

    def summarize(section: dict[str, Any]) -> str:
        prompt = cpt_section_summary_prompt(title, section["title"], section["source_text"])
        return complete_checked(llm, prompt, "section_summary")

    # map yields values in input order, independently of completion order.
    summaries = list(pool.map(summarize, sections))
    summaries_text = summary_block(sections, summaries)
    request = complete_checked(
        llm, cpt_article_request_prompt(title, summaries_text), "writing_request"
    )

    def deliberate(index: int) -> str:
        section = sections[index]
        previous = "\n\n".join(
            f"- {sections[j]['title']}: {summaries[j]}" for j in range(index)
        )
        later = "\n\n".join(
            f"- {sections[j]['title']}: {summaries[j]}"
            for j in range(index + 1, len(sections))
        )
        prompt = cpt_section_plan_prompt(
            title, section["title"], previous, later, section["source_text"]
        )
        return complete_checked(llm, prompt, f"section_deliberation_{index}")

    # Submit all independent calls before waiting for any one of them.
    plan = pool.submit(
        complete_checked, llm, cpt_global_plan_prompt(title, request, summaries_text), "global_plan"
    )
    deliberations = [pool.submit(deliberate, index) for index in range(len(sections))]
    review = None
    if abstract and abstract.strip():
        review = pool.submit(
            complete_checked, llm, cpt_abstract_plan_prompt(title, summaries_text, abstract),
            "abstract_deliberation",
        )

    outlines = [
        f"\\section{{{section['title']}}}\n\n{summary}"
        for section, summary in zip(sections, summaries, strict=True)
    ]
    assistant_parts = [plan.result(), *outlines]
    pairs = [(future.result(), section["source_text"])
             for section, future in zip(sections, deliberations, strict=True)]
    if review is not None:
        pairs.append((review.result(), abstract))

    # Record half-open character offsets, including the preceding separator.
    # Removing those spans gives the paired ablation without a second model run.
    source_spans = []
    end = len("\n\n".join(assistant_parts))
    for deliberation, source in pairs:
        assistant_parts.extend([deliberation, source])
        start = end + 2 + len(deliberation)
        end = start + 2 + len(source)
        source_spans.append([start, end])

    # Roles separate fields on disk. The CPT encoder adds no chat tokens.
    return {
        "uid": paper["id"],
        "paper_id": paper["id"],
        "generator": GENERATOR_MODEL,
        "source_spans": source_spans,
        "messages": [
            {"role": "user", "content": request},
            {"role": "assistant", "content": "\n\n".join(assistant_parts)},
        ],
    }


def run() -> None:
    if not INPUT_JSONL.is_file():
        raise FileNotFoundError(INPUT_JSONL)
    done = completed_keys(OUTPUT_JSONL) | completed_keys(REJECTED_JSONL)
    accepted = JsonlAppender(OUTPUT_JSONL)
    rejected = JsonlAppender(REJECTED_JSONL)
    llm = client()
    with ThreadPoolExecutor(max_workers=CPT_MAX_WORKERS) as pool:
        for paper in read_jsonl(INPUT_JSONL):
            uid = str(paper.get("id") or "")
            if not uid:
                raise ValueError("Clean paper lacks id")
            if uid in done:
                continue
            try:
                row = synthesize_paper(paper, pool, llm)
                record = "\n\n".join(message["content"] for message in row["messages"])
                if len(generation_tokenizer().encode(record, add_special_tokens=False)) > MAX_CONTEXT_TOKENS:
                    raise ValueError("unfolded trajectory exceeds the 128K generation limit")
                accepted.append(row)
            except Exception as exc:  # noqa: BLE001 - one failed paper is a recorded data rejection
                rejected.append({"uid": uid, "paper_id": uid, "error": str(exc)})
    print(json.dumps({"accepted": str(OUTPUT_JSONL), "rejected": str(REJECTED_JSONL)}, indent=2))


if __name__ == "__main__":
    run_logged(Path("logs/synthesize_cpt.log"), "synthesize_cpt", run)
