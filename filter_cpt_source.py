"""Score CPT paper bodies for educational quality and retain scores of four or five."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from common import RESULTS_ROOT, JsonlAppender, LLMClient, completed_keys, read_jsonl, run_logged

# ==================== Configuration ====================

INPUT_JSONL = RESULTS_ROOT / "papers.cpt.jsonl"
OUTPUT_JSONL = RESULTS_ROOT / "papers.cpt.filtered.jsonl"
REJECTED_JSONL = RESULTS_ROOT / "papers.cpt.model_rejected.jsonl"
MODEL = os.environ.get("CPT_FILTER_MODEL", "Qwen3.5-4B")
MIN_SCORE = 4
MAX_CONCURRENCY = 64
MAX_IN_FLIGHT = MAX_CONCURRENCY * 3


PROMPT = """You are an expert data-quality evaluator. I will provide the BODY TEXT of a research paper in raw LaTeX source format. Your task is to score it on how suitable it is as training data for a large language model that learns to write high-quality academic papers.

CRITICAL — About the input format:
The input contains ONLY the body text extracted from a LaTeX paper. It typically starts from \\section{Introduction} and may end after the last section. The following elements are ABSENT by design and must NOT be penalized:
- No \\title, \\author, \\documentclass, \\begin{document}, or any preamble
- No \\begin{abstract} (abstract has been stripped)
- No \\bibliography or \\begin{thebibliography} (reference list has been stripped)
- Figures are not rendered; commands like \\includegraphics, \\epsfig, \\epsfbox are normal raw LaTeX
- \\ref{}, \\cite{}, \\label{} are standard LaTeX cross-references, NOT errors
- Package-specific commands (e.g. \\xymatrix, \\tikz, \\feynmandiagram) are normal

Rate the paper from 1 to 5 based on the following dimensions:

A. Structural Completeness (of the body text)
- Does the body text have a clear multi-section structure with logical flow (e.g. Introduction → Methods/Theory → Results/Analysis → Discussion/Conclusion)?
- Is the logical progression between sections coherent and well-organized?
- A paper with only 1 short section, or a fragment, scores low.

B. Writing Quality & Clarity
- Is the prose well-written, with clear explanations of key concepts?
- Does it explain the "why" behind decisions, not just state facts?
- Papers that are dense walls of equations with almost no explanatory text score low.
- Papers with clear, pedagogical exposition score high.

C. Textual Self-Containedness
- Can the main arguments and reasoning be followed from the text alone?
- Does the text explain its own concepts, or does it critically depend on unstated context from other papers (e.g. "as shown in Paper I" without restating key results)?
- Note: \\ref{} to figures/tables and \\cite{} are normal academic writing and should NOT be penalized.

D. Signal-to-Noise Ratio
- Is the content meaningful and information-rich?
- Papers with broken/corrupted text, repeated content, placeholder text, or content from a DIFFERENT paper mixed in score low.
- Minor LaTeX formatting variations are normal and should NOT be treated as noise.

E. Instructive & Educational Value
- Would an LLM learn useful writing patterns, reasoning strategies, or domain knowledge from this paper?
- Papers that demonstrate clear problem formulation → approach → analysis → conclusion are highly instructive.
- Trivial notes, errata, 1-page comments, or highly niche proofs with no motivation score low.

Score definitions:
5 = Exceptional: textbook-quality body text. Complete multi-section structure, crystal-clear writing, logically self-contained, teaches concepts and reasoning beautifully.
4 = Good: well-structured and well-written body text with minor issues. Suitable for training.
3 = Acceptable: readable but has noticeable issues — incomplete logical flow, formula-heavy with limited explanation, or the text is hard to follow without significant external context.
2 = Below average: significant problems — very incomplete text, mostly equations with no context, poor writing, or corrupted/mixed content.
1 = Poor: unsuitable for training — fragment, stub, pure formula listing with no prose, broken/incoherent structure, or only contains non-body content (e.g. only references).

Output ONLY a valid JSON object, no extra text:
{"score": <integer 1-5>, "reason": "<1-2 sentence justification>"}"""


_thread_state = threading.local()


def client() -> LLMClient:
    value = getattr(_thread_state, "client", None)
    if value is None:
        value = LLMClient(
            MODEL, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
            presence_penalty=1.5, enable_thinking=True, max_tokens=16_384,
            endpoint="CPT_FILTER",
        )
        _thread_state.client = value
    return value


def evaluate_paper(paper: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    value = client().complete_json(paper["content"].strip(), system_prompt=PROMPT)
    score = value.get("score")
    if type(score) is not int or not 1 <= score <= 5:
        raise ValueError("CPT quality score must be an integer from 1 to 5")
    if not isinstance(value.get("reason"), str) or not value["reason"].strip():
        raise ValueError("CPT source filter returned an empty reason")
    if score >= MIN_SCORE:
        return True, {**paper, "quality_score": score}
    return False, {"id": paper["id"], "score": score, "reason": value["reason"].strip()}


def pending_papers() -> Iterable[dict[str, Any]]:
    done = completed_keys(OUTPUT_JSONL, "id") | completed_keys(REJECTED_JSONL, "id")
    for paper in read_jsonl(INPUT_JSONL):
        if paper["id"] not in done:
            yield paper


def run() -> None:
    if not INPUT_JSONL.is_file():
        raise FileNotFoundError(INPUT_JSONL)
    accepted = JsonlAppender(OUTPUT_JSONL)
    rejected = JsonlAppender(REJECTED_JSONL)
    iterator = iter(pending_papers())
    in_flight: dict[Future[tuple[bool, dict[str, Any]]], str] = {}
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENCY) as executor:
        while True:
            while len(in_flight) < MAX_IN_FLIGHT:
                try:
                    paper = next(iterator)
                except StopIteration:
                    break
                in_flight[executor.submit(evaluate_paper, paper)] = paper["id"]
            if not in_flight:
                break
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                paper_id = in_flight.pop(future)
                try:
                    keep, row = future.result()
                except Exception as exc:
                    raise RuntimeError(f"CPT source scoring failed for paper {paper_id}: {exc}") from exc
                (accepted if keep else rejected).append(row)


if __name__ == "__main__":
    run_logged(Path("logs/filter_cpt_source.log"), "filter_cpt_source", run)
