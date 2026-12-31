from __future__ import annotations

import json
import random
import sys
import threading
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_paw_bench as paw
import compile_paw_checks
import evaluate
import preprocess
import synthesize_cpt
import synthesize_sft
from common import paw_material_text, paw_task_view, strip_reasoning_block, write_jsonl
from prepare_training_data import (
    MAX_SEQUENCE_LENGTH,
    encode_document,
    encode_trajectory,
    pack_documents,
)
from prompts import sft_reverse_request_prompt
from task_catalog import TASKS


def test_recover_and_clean_preserves_scientific_text() -> None:
    row = {
        "source_files": {
            "main.tex": r"""
                \documentclass{article}
                \title{A \textbf{Useful} Paper}
                \begin{document}
                \begin{abstract}A sufficiently informative abstract about the method.\end{abstract}
                \input{body}
                \end{document}
            """,
            "body.tex": r"""
                \section{Introduction}\label{sec:intro}
                We solve the problem \citep{smith2024}. Equation $x+y=z$ is retained.
                \begin{figure}\includegraphics{plot.pdf}\caption{A plot}\end{figure}
                \section{Results}
                \begin{table}[t]\begin{tabular}{cc}Method & Score \\ Ours & 91\end{tabular}\end{table}
                The gain is significant [12].
                \section{Acknowledgments}Thanks.
            """,
        }
    }
    title, abstract, body = preprocess.recover_source(row)
    cleaned = preprocess.clean_latex_body(body)
    assert "A Useful Paper" in preprocess.clean_inline_text(title)
    assert "informative abstract" in abstract
    assert "$x+y=z$" in cleaned
    assert "Method & Score" in cleaned
    assert "includegraphics" not in cleaned
    assert "citep" not in cleaned
    assert "[12]" not in cleaned
    assert "Thanks" not in cleaned
    assert len(preprocess.split_sections(cleaned)) == 2


def test_decontamination_uses_paper_identity_and_question_overlap(tmp_path: Path) -> None:
    qasper = tmp_path / "qasper.jsonl"
    qasa = tmp_path / "qasa.jsonl"
    questions = tmp_path / "questions.jsonl"
    write_jsonl(qasper, [{"paper_id": "paper-1", "title": "First Paper"}])
    write_jsonl(qasa, [{"paper_id": "paper-2", "title": "Second Paper"}])
    long_question = "Which experimental setting provides the strongest evidence for the central claim in this study"
    write_jsonl(
        questions,
        [
            {"question": "What is the final answer?"},
            {"question": long_question},
        ],
    )
    matcher = preprocess.BenchmarkDecontaminator(qasper, qasa, questions)
    assert matcher.match("paper-1", "Different", "clean") == "qasper_qasa_source_paper_id"
    assert (
        matcher.match("https://arxiv.org/abs/paper-1v3", "Different", "clean")
        == "qasper_qasa_source_paper_id"
    )
    assert matcher.match("other", "Second Paper", "clean") == "qasper_qasa_source_paper_title"
    assert matcher.match("other", "Different", f"Context. {long_question} More.") == "benchmark_question_exact"
    assert matcher.match("other", "Different", "What is the final answer in the paper?") == "benchmark_question_exact"
    assert matcher.match("other", "Different", "Unrelated scientific prose.") is None


def test_source_title_can_be_detected_inside_third_party_training_text(tmp_path: Path) -> None:
    qasper = tmp_path / "qasper.jsonl"
    qasa = tmp_path / "qasa.jsonl"
    questions = tmp_path / "questions.jsonl"
    write_jsonl(
        qasper,
        [{"paper_id": "2101.00001", "title": "Learning Structured Representations for Scientific Documents"}],
    )
    write_jsonl(qasa, [])
    write_jsonl(questions, [{"question": "Which method produced the strongest reported result?"}])
    matcher = preprocess.BenchmarkDecontaminator(qasper, qasa, questions)
    reason = matcher.match(
        "external-example",
        "",
        "The material is adapted from Learning Structured Representations for Scientific Documents.",
    )
    assert reason == "qasper_qasa_source_paper_title_in_text"


def test_empty_introduction_and_training_window_are_detected() -> None:
    body = (
        "\\section{Introduction}\n"
        "\\section{Method}\n" + "method evidence " * 500 + "\n"
        "\\section{Results}\n" + "reported result " * 500 + "\n"
        "\\section{Conclusion}\n" + "conclusion text " * 100
    )
    sections = preprocess.split_sections(body)
    reasons = preprocess.hard_filter(
        "A Study",
        "A sufficiently detailed abstract describing the problem, method, evidence, and conclusion. "
        * 3,
        body,
        sections,
        preprocess.POLICIES["sft"],
    )
    assert "empty_introduction" in reasons
    assert preprocess.paper_month({"published": "2026-01-15"}, "") == (2026, 1)
    assert preprocess.paper_month({}, "arXiv:2106.12345") == (2021, 6)


def test_task_catalog_and_realized_contract() -> None:
    assert len(TASKS) == 29
    assert Counter(spec.family for spec in TASKS.values()) == {"A": 16, "B": 8, "C": 5}
    answer = """## Summary
One compact paragraph.

## Actions
1. Verify the data.
2. Report the result.

End of response."""
    contract = synthesize_sft.realized_contract(
        answer,
        ["Use headings", "Use numbered items", "Use a fixed ending"],
    )
    assert not synthesize_sft.validate_contract(answer, contract)
    text = synthesize_sft.contract_text(contract)
    assert "Summary" in text
    assert "exactly 2 numbered items" in text
    assert "End of response." in text

    table_answer = """## Results
| Method | Score |
|---|---|
| A | 91 |
| B | 93 |
"""
    table_contract = synthesize_sft.realized_contract(
        table_answer,
        ["Use headings", "Include a table"],
    )
    assert any(item["kind"] == "table_dimensions" for item in table_contract)
    assert not synthesize_sft.validate_contract(table_answer, table_contract)


def test_prompt_only_sft_request_must_expose_needed_paper_facts() -> None:
    prompt = sft_reverse_request_prompt(
        "decision_memo",
        "The named method improves the reported metric from 71% to 76%.",
        "A Study",
        "decision_full",
        "none",
        "no attached source material",
        "technical decision makers",
        "a decision memo",
        [],
        "fact_rich",
        "third person",
    )
    assert "Make the request self-contained" in prompt
    assert "State every paper-derived fact needed by the answer" in prompt
    assert "writer may use world knowledge" not in prompt


def test_prompt_only_open_writing_can_use_a_brief_topic_request() -> None:
    prompt = sft_reverse_request_prompt(
        "decision_memo",
        "A complete source-grounded memo.",
        "A Study",
        "decision_full",
        "none",
        "no attached source material",
        "technical decision makers",
        "a decision memo",
        [],
        "brief",
        "third person",
    )
    assert "one to three natural sentences" in prompt
    assert "writer may draw on general knowledge" in prompt
    assert "State every paper-derived fact needed by the answer" not in prompt
    assert "Never leave an unresolved phrase" in prompt
    assert synthesize_sft.grounding_tier(TASKS["decision_memo"], "none", "brief") == "open"
    assert synthesize_sft.grounding_tier(TASKS["decision_memo"], "full_paper", None) == "anchored"
    assert synthesize_sft.grounding_tier(TASKS["abstract_condense"], "full_paper", None) == "anchored"
    assert synthesize_sft.grounding_tier(TASKS["evidence_qa"], "excerpt", None) == "strict"
    rng = random.Random(7)
    styles = [
        synthesize_sft.sample_query_style(TASKS["decision_memo"], "none", rng)
        for _ in range(100)
    ]
    assert set(styles) == {"fact_rich", "brief"}
    assert synthesize_sft.sample_query_style(
        TASKS["decision_memo"], "full_paper", random.Random(7)
    ) is None
    assert synthesize_sft.sample_query_style(
        TASKS["abstract_condense_closedbook"], "none", random.Random(7)
    ) == "fact_rich"


def test_sft_task_sampling_excludes_unsuitable_experiment_tasks() -> None:
    paper = {
        "id": "paper-without-results",
        "content": "conceptual discussion without measured values",
        "sections": [
            {"title": "Introduction", "text": "motivation"},
            {"title": "Theory", "text": "proof"},
            {"title": "Conclusion", "text": "conclusion"},
        ],
    }
    assert not synthesize_sft.has_experimental_evidence(paper)
    assert all(
        not TASKS[name].needs_experiment
        for name in synthesize_sft.select_task_types(paper)
    )
    generic_results = {
        **paper,
        "content": "theoretical result " * 200,
        "sections": [
            {"title": "Introduction", "text": "motivation"},
            {"title": "Theory", "text": "proof"},
            {"title": "Results", "text": "theorem result"},
        ],
    }
    assert not synthesize_sft.has_experimental_evidence(generic_results)
    generic_results["content"] += r"\begin{table}\begin{tabular}{cc}A&B\end{tabular}\end{table}"
    assert synthesize_sft.has_experimental_evidence(generic_results)


def test_sft_weighting_and_contract_priors_match_production() -> None:
    assert synthesize_sft.FORMAT_WEIGHTS == (29, 27, 22, 11, 8, 3)
    names = ["abstract_condense", "decision_memo", "evidence_qa"]
    first = synthesize_sft.weighted_sample_without_replacement(
        random.Random(42), names, [TASKS[name].weight for name in names], 2
    )
    second = synthesize_sft.weighted_sample_without_replacement(
        random.Random(42), names, [TASKS[name].weight for name in names], 2
    )
    assert first == second and len(set(first)) == 2
    allowed = synthesize_sft.applicable_variants(
        TASKS["entity_relation_extraction"], "entity_relation_extraction", False
    )
    assert set(allowed) == {
        "entities of types Method, Model, and Technique",
        "a mixed type set drawn from Method, Dataset, Task, Metric, Model, and Baseline",
    }


def test_packing_resets_segments_and_positions() -> None:
    documents = [
        {"uid": "a", "input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"uid": "b", "input_ids": [4, 5], "labels": [-100, 5]},
    ]
    row = next(iter(pack_documents(documents, pad_token_id=0)))
    assert row["source_uids"] == ["a", "b"]
    assert row["segment_ids"][:5] == [1, 1, 1, 2, 2]
    assert row["position_ids"][:5] == [0, 1, 2, 0, 1]
    assert row["attention_mask"][:5] == [1, 1, 1, 1, 1]
    assert row["labels"][:5] == [-100, 2, 3, -100, 5]
    assert len(row["input_ids"]) == MAX_SEQUENCE_LENGTH


def test_scipaw_assignment_balances_eligible_types() -> None:
    papers = [
        {
            "id": f"p{index}",
            "quality": 9,
            "suitability": 9,
            "reason": "strong",
            "paper": {
                "id": f"p{index}",
                "title": f"Paper {index}",
                "categories": "cs.CL",
                "content": r"\section{Experimental Results}\begin{table}A\end{table}",
                "sections": [
                    {
                        "title": "Experimental Results",
                        "source_text": "The measured improvement is 12.5%.",
                    }
                ],
            },
        }
        for index in range(735)
    ]
    assignments = paw.assign_tasks(papers)
    assert len(assignments) == 735
    counts = Counter(
        task_type
        for assignment in assignments
        for task_type in assignment["task_types"]
    )
    assert set(counts) == set(paw.REPORTED_TASK_COUNTS)
    for family in (paw.DIRECT_TASK_TYPES, paw.CONTEXT_TASK_TYPES):
        totals = [counts[name] for name in family]
        assert max(totals) - min(totals) <= 1
    assert paw.assign_tasks(papers) == assignments
    assert "experiment_summary" not in paw.allowed_context_types({
        "content": r"\section{Results}We obtained 12.5%."
    })
    assert {len(assignment["task_types"]) for assignment in assignments} == {4}
    assert all(len(set(assignment["task_types"])) == 4 for assignment in assignments)


def test_scipaw_prompt_only_tasks_use_private_paper_evidence() -> None:
    paper = {
        "id": "2602.00001",
        "title": "A Held-Out Study",
        "abstract": "This study evaluates a concrete scientific method.",
        "content": "full paper",
        "sections": [
            {
                "index": index,
                "title": title,
                "text": text,
                "source_text": f"\\section{{{title}}}\n{text}",
            }
            for index, (title, text) in enumerate(
                [
                    ("Introduction", "motivation " * 50),
                    ("Method", "method details " * 50),
                    ("Results", "result evidence " * 50),
                    ("Conclusion", "conclusion " * 50),
                ]
            )
        ],
    }
    assignment = {
        "uid": "x",
        "paper_score": {"quality": 9, "suitability": 9, "reason": "strong"},
        "task_types": [
            "academic_abstract_without_source",
            "research_proposal_framework",
            "method_explanation",
            "experiment_summary",
        ],
        "paper": paper,
    }
    paper["content"] = "\n".join(section["source_text"] for section in paper["sections"])
    blocks = paw.build_evidence_blocks(paper)
    prompt, allow_full = paw.build_generation_prompt(assignment, blocks)
    assert allow_full
    assert "A Held-Out Study" in prompt
    assert "result evidence" in prompt
    assert 'major_category="direct_query_no_reference"' in prompt
    assert '"context_mode": "none|full_paper|excerpt"' in prompt
    assert "The evaluated model receives only a user query" in prompt


def canonical_paw_row(mode: str, material: str = "") -> dict:
    block_ids = ["b1"] if mode == "excerpt" else []
    section_titles = ["Method"] if mode == "excerpt" else []
    return {
        "benchmark": "SciPAW-Bench",
        "version": "1.0",
        "task_uid": f"task-{mode}",
        "paper": {
            "arxiv_id": "2602.00001",
            "arxiv_version": "v1",
            "title": "A Held-Out Paper",
            "published": "2026-02-01T00:00:00Z",
            "updated": "2026-02-02T00:00:00Z",
            "subject_group": "computer_science",
            "primary_category": "cs.CL",
            "categories": ["cs.CL"],
            "source_url": "https://arxiv.org/abs/2602.00001v1",
        },
        "task": {
            "task_type": "method_explanation",
            "language": "en",
            "context_mode": mode,
            "excerpt_block_ids": block_ids,
            "query": "Explain the method and preserve every reported technical detail.",
            "input_context": {
                "excerpt": material,
                "block_ids": block_ids,
                "section_titles": section_titles,
            },
            "expected_output_format": "A structured technical explanation.",
            "target_length": "300-500 words",
            "rubric": [
                {"name": f"criterion-{index}", "description": "Detailed scoring rule.", "weight": 0.25}
                for index in range(4)
            ],
            "checklist": [
                {"item": f"Does the answer satisfy requirement {index}?", "weight": 1 / 3}
                for index in range(3)
            ],
            "task_index_for_paper": 0,
        },
    }


def test_scipaw_benchmark_schema_is_shared_by_builder_compiler_and_evaluator(tmp_path: Path) -> None:
    internal = {
        "task_uid": "task-excerpt",
        "paper_metadata": canonical_paw_row("none")["paper"],
        "task_type": "method_explanation",
        "language": "en",
        "context_mode": "excerpt",
        "excerpt_block_ids": ["b1"],
        "query": "Explain the method and preserve every reported technical detail.",
        "input_context": "Grounded method evidence.",
        "input_section_titles": ["Method"],
        "expected_output_format": "A structured technical explanation.",
        "target_length": "300-500 words",
        "rubric": [
            {"name": f"criterion-{index}", "description": "Detailed scoring rule.", "weight": 0.25}
            for index in range(4)
        ],
        "checklist": [
            {"item": f"Does the answer satisfy requirement {index}?", "weight": 1 / 3}
            for index in range(3)
        ],
        "task_index_for_paper": 0,
    }
    benchmark_row = paw.benchmark_record(internal)
    assert benchmark_row["benchmark"] == "SciPAW-Bench"
    task = paw_task_view(benchmark_row)
    assert paw_material_text(task) == "Grounded method evidence."
    assert "Grounded method evidence." not in compile_paw_checks.build_prompt(benchmark_row)
    normalized = evaluate.normalize_paw_rows([benchmark_row])
    assert normalized[0]["input_context"] == "Grounded method evidence."

    full = canonical_paw_row("full_paper")
    source_pool = tmp_path / "paw_sources.jsonl"
    write_jsonl(
        source_pool,
        [{"id": "2602.00001", "content": "Complete cleaned held-out paper body."}],
    )
    normalized_full = evaluate.normalize_paw_rows([full], source_pool)
    assert normalized_full[0]["input_context"] == "Complete cleaned held-out paper body."


def test_full_paper_task_references_the_held_out_source_pool(tmp_path: Path) -> None:
    internal = {
        "task_uid": "task-full",
        "paper_metadata": canonical_paw_row("none")["paper"],
        "task_type": "method_explanation",
        "language": "en",
        "context_mode": "full_paper",
        "excerpt_block_ids": [],
        "query": "Explain the method and preserve every reported technical detail.",
        "input_context": "Complete cleaned held-out paper body.",
        "input_section_titles": ["Introduction", "Method"],
        "expected_output_format": "A structured technical explanation.",
        "target_length": "300-500 words",
        "rubric": [
            {"name": f"criterion-{index}", "description": "Detailed scoring rule.", "weight": 0.25}
            for index in range(4)
        ],
        "checklist": [
            {"item": f"Does the answer satisfy requirement {index}?", "weight": 1 / 3}
            for index in range(3)
        ],
        "task_index_for_paper": 0,
    }
    benchmark_row = paw.benchmark_record(internal)
    assert benchmark_row["task"]["input_context"] == {
        "excerpt": "",
        "block_ids": [],
        "section_titles": [],
    }
    source_pool = tmp_path / "paw_sources.jsonl"
    write_jsonl(
        source_pool,
        [{"id": "2602.00001", "content": "Complete cleaned held-out paper body."}],
    )
    normalized = evaluate.normalize_paw_rows([benchmark_row], source_pool)
    assert normalized[0]["input_context"] == "Complete cleaned held-out paper body."


def test_requested_length_is_measured_by_the_reported_range_midpoint() -> None:
    paw.validate_target_length({"target_length": "1800-2400 words", "query": "Write it."})
    paw.validate_target_length({"target_length": "20-40 words", "query": "Write it."})
    paw.validate_target_length(
        {"target_length": "TL;DR plus five bullets", "query": "Write it."}
    )
    for target in ("2200-2400 words", "5-10 words"):
        try:
            paw.validate_target_length({"target_length": target, "query": "Write it."})
        except ValueError:
            continue
        raise AssertionError(f"{target} should fall outside the reported 20-2,100 span")


def test_mechanical_checklist_item_may_contain_a_quality_word() -> None:
    paw.validate_checklist(
        {
            "checklist": [
                {"item": 'Does the answer include the exact phrase "human well-being"?', "weight": 0.4},
                {"item": "Does it include a clearly marked Decision rule heading?", "weight": 0.3},
                {"item": "Does the table have exactly four columns?", "weight": 0.3},
            ]
        }
    )


def test_generator_reasoning_block_is_separated_from_the_requested_output() -> None:
    assert strip_reasoning_block("<think>plan</think>\n{\"query\": \"x\"}") == '{"query": "x"}'
    assert strip_reasoning_block("plain output") == "plain output"
    try:
        strip_reasoning_block("<think>unfinished plan")
    except ValueError:
        pass
    else:
        raise AssertionError("An unclosed reasoning block must fail")


def test_scipaw_full_paper_material_never_uses_an_implicit_fallback() -> None:
    full = canonical_paw_row("full_paper")
    try:
        evaluate.normalize_paw_rows([full])
    except ValueError as exc:
        assert "source_papers_jsonl" in str(exc)
    else:
        raise AssertionError("Missing full-paper material must fail fast")


def test_cpt_generation_is_flattened_to_one_user_and_one_assistant(monkeypatch) -> None:
    monkeypatch.setattr(synthesize_cpt, "CPT_MAX_WORKERS", 1)
    stages: list[str] = []

    def fake_complete(_llm, _prompt: str, stage: str) -> str:
        stages.append(stage)
        return f"generated::{stage}"

    monkeypatch.setattr(synthesize_cpt, "client", lambda: object())
    monkeypatch.setattr(synthesize_cpt, "complete_checked", fake_complete)
    paper = {
        "id": "2106.10503",
        "title": "A Paper",
        "abstract": "ORIGINAL ABSTRACT",
        "sections": [
            {
                "title": f"Section {index}",
                "text": f"ORIGINAL SECTION {index} " * 4,
                "source_text": f"\\section{{Section {index}}}\n" + f"ORIGINAL SECTION {index} " * 4,
            }
            for index in range(1, 4)
        ],
    }
    row = synthesize_cpt.synthesize_paper(paper)
    assert stages[:4] == ["section_summary"] * 3 + ["writing_request"]
    # Independent calls can complete in any order. The assembled target has
    # a fixed reading order, which is checked below.
    assert sorted(stages[4:]) == [
        "abstract_deliberation",
        "global_plan",
        "section_deliberation_0",
        "section_deliberation_1",
        "section_deliberation_2",
    ]
    assert [message["role"] for message in row["messages"]] == ["user", "assistant"]
    assert row["messages"][0]["content"] == "generated::writing_request"
    assistant = row["messages"][1]["content"]
    expected_order = [
        "generated::global_plan",
        r"\section{Section 1}",
        r"\section{Section 2}",
        r"\section{Section 3}",
        "generated::section_deliberation_0",
        "ORIGINAL SECTION 1",
        "generated::section_deliberation_1",
        "ORIGINAL SECTION 2",
        "generated::section_deliberation_2",
        "ORIGINAL SECTION 3",
        "generated::abstract_deliberation",
        "ORIGINAL ABSTRACT",
    ]
    positions = [assistant.index(value) for value in expected_order]
    assert positions == sorted(positions)


def test_compiled_scipaw_checker_runs_in_restricted_namespace() -> None:
    checker = compile_paw_checks.compile_checker(
        "def check(answer, material):\n"
        "    headings = re.findall(r'^##\\s+(.+)$', answer, flags=re.MULTILINE)\n"
        "    return headings == ['Summary', 'Limitations']\n"
    )
    assert compile_paw_checks.run_checker(
        checker, "## Summary\nText\n## Limitations\nText", ""
    )
    assert not compile_paw_checks.run_checker(checker, "## Summary\nText", "")
    iterating = compile_paw_checks.compile_checker(
        "def check(answer, material):\n"
        "    first = next(iter(answer.splitlines()), '')\n"
        "    return first.startswith('# ')\n"
    )
    assert compile_paw_checks.run_checker(iterating, "# Title\nBody", "")


def test_reference_metrics_and_visible_answer() -> None:
    assert evaluate.token_f1("The proposed method", "proposed method") == 1.0
    assert evaluate.visible_answer("<think>plan</think>\nFinal answer") == "Final answer"
    assert evaluate.visible_answer("<think>unfinished") == ""
    assert (
        evaluate.visible_answer("private plan</think>\nFinal answer", prefilled_think=True)
        == "Final answer"
    )
    assert evaluate.visible_answer("private plan", prefilled_think=True) == ""


def test_writing_average_matches_the_paper_definition() -> None:
    summaries = {
        "writingbench": {"score": 40.0, "academic_engineering_score": 45.0},
        "paw_bench": {"rubric_score": 60.0, "checklist_score": 0.7},
        "hellobench_open_qa": {"score": 30.0},
        "hellobench_heuristic": {"score": 50.0},
        "longbench_write": {"quality_score": 80.0},
    }
    assert evaluate.writing_table_average(summaries) == 55.0


def test_scipaw_evaluation_subset_is_the_reported_seeded_sample() -> None:
    rows = [{"task_uid": f"task-{index}"} for index in range(2940)]
    subset = evaluate.sample_paw_rows(rows, 300, 42)
    expected = sorted(random.Random(42).sample(range(2940), 300))
    assert [row["task_uid"] for row in subset] == [f"task-{index}" for index in expected]


class ScriptedJudge:
    """Stand-in judge that returns queued replies and records every prompt."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[tuple[str, str | None]] = []

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        self.prompts.append((prompt, system_prompt))
        return self.replies.pop(0)


def test_writing_judges_follow_the_official_scales(monkeypatch) -> None:
    scripted = ScriptedJudge(
        ["not json", '{"score": 6, "reason": "ok"}']
        + [f'```json\n{{"score": {value}, "reason": "ok"}}\n```' for value in (8, 7, 9, 10)]
    )
    monkeypatch.setattr(evaluate, "judge_client", lambda: scripted)
    row = {"prompt": "Write an abstract.", "criteria": [{"name": f"c{index}"} for index in range(5)]}
    result = evaluate.score_writingbench(row, "An abstract.")
    assert result["criterion_scores"] == [6, 8, 7, 9, 10]
    assert result["score"] == 8.0
    assert all(system == evaluate.WRITINGBENCH_JUDGE_SYSTEM for _, system in scripted.prompts)

    scripted = ScriptedJudge(
        ["[{'checklist_id': 0, 'reason': 'r', 'evaluation_score': '0.75'}, "
         "{'checklist_id': 1, 'reason': 'r', 'evaluation_score': '1'}]"]
    )
    monkeypatch.setattr(evaluate, "judge_client", lambda: scripted)
    hello = {"prompt": "Answer.", "checklists": ["a?", "b?"], "weights": [40.0, 60.0]}
    assert evaluate.score_hellobench(hello, "Answer text.")["score"] == 90.0

    reply = {name: 5 for name in evaluate.LONGBENCH_WRITE_DIMENSIONS}
    reply["Analysis"] = "Strong\nwork."
    reply["Clarity"] = 3
    scripted = ScriptedJudge([json.dumps(reply)])
    monkeypatch.setattr(evaluate, "judge_client", lambda: scripted)
    quality = evaluate.score_longbench_write({"prompt": "Write 500 words."}, "Text.")
    assert quality["quality_score"] == (5 * 100.0 + 50.0) / 6
    prompt, _ = scripted.prompts[0]
    assert "$INST$" not in prompt and "Write 500 words." in prompt


def test_scipaw_scoring_combines_code_checks_and_judge_verdicts(monkeypatch) -> None:
    row = evaluate.normalize_paw_rows([canonical_paw_row("excerpt", "Method evidence.")])[0]
    checker_items = [
        {"index": 0, "mode": "code", "code": "def check(answer, material):\n    return answer.startswith('#')\n"},
        {"index": 1, "mode": "code", "code": "def check(answer, material):\n    return answer.split()[99] == 'x'\n"},
        {"index": 2, "mode": "llm", "code": None},
    ]
    verdict = {
        "rubric": [{"name": f"criterion-{index}", "score": 8} for index in range(4)],
        "checklist": [{"index": 1, "pass": True}, {"index": 2, "pass": False}],
    }
    scripted = ScriptedJudge([json.dumps(verdict)])
    monkeypatch.setattr(evaluate, "judge_client", lambda: scripted)
    result = evaluate.score_paw_task(row, "# Method\nShort answer.", checker_items)
    assert result["rubric_score"] == 80.0
    assert result["judge_graded_items"] == [1, 2]
    assert abs(result["checklist_score"] - 2 / 3) < 1e-9


def test_lm_eval_adapter_prompt_and_reasoning_summary(monkeypatch) -> None:
    import lm_eval_adapter as adapter

    doc = {
        "context": "Long document.",
        "question": " Which option? ",
        "choice_A": "one",
        "choice_B": "two",
        "choice_C": "three",
        "choice_D": "four",
    }
    prompt = adapter.longbench_v2_prompt(doc)
    assert prompt.startswith("Please read the following text and answer the question below.")
    assert "What is the correct answer to this question: Which option?\nChoices:\n(A) one" in prompt
    assert prompt.endswith("(D) four\n\nAnswer:")

    calls: list[tuple[str, int]] = []

    def fake_evaluate(model, task, label, **options):
        calls.append((task, options["gen_kwargs"]["seed"]))
        score = {"aime25": 0.2 + 0.1 * options["gen_kwargs"]["seed"]}.get(task, 0.5)
        metric = adapter.REASONING_TASKS[next(n for n, v in adapter.REASONING_TASKS.items() if v[0] == task)][2]
        return {task: {metric: score}}

    monkeypatch.setattr(adapter, "load_model", lambda max_model_len: object())
    monkeypatch.setattr(adapter, "evaluate_task", fake_evaluate)
    monkeypatch.setattr(adapter, "run_livecodebench", lambda temperature, top_p: 30.0)
    monkeypatch.setattr(
        adapter,
        "SETTINGS",
        {"generation_temperature": 0.7, "generation_top_p": 1.0, "aime_2025_samples": 5},
    )
    scores = adapter.run_reasoning(list(adapter.REASONING_ORDER))
    assert [seed for task, seed in calls if task == "aime25"] == [0, 1, 2, 3, 4]
    assert abs(scores["aime_2025"] - 40.0) < 1e-9
    assert scores["livecodebench_v6"] == 30.0
    assert abs(scores["average"] - (50.0 * 3 + 40.0 + 30.0) / 5) < 1e-9


def test_reported_training_recipes_match_the_paper() -> None:
    def config(name: str) -> dict:
        return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))

    cpt = config("cpt.yaml")
    assert cpt["seed"] == 42
    assert cpt["context_length"] == 65_536
    assert cpt["global_batch_tokens"] == 4_194_304
    assert cpt["num_train_epochs"] == 1
    assert cpt["data_mixture"] == {
        "synthetic_trajectory_tokens": 30_000_000_000,
        "fineweb_edu_tokens": 20_000_000_000,
    }
    assert cpt["optimizer"] == {
        "name": "adamw",
        "learning_rate": 2.0e-5,
        "minimum_learning_rate": 2.0e-6,
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "gradient_clipping": 1.0,
    }

    writing = config("writing_sft.yaml")
    assert writing["global_batch_tokens"] == 524_288
    assert writing["num_train_epochs"] == 3
    assert writing["data_mixture"] == {
        "project_writing_examples": 10_000,
        "deepwriting_examples": 10_000,
        "openthoughts_examples": 15_000,
    }
    assert writing["optimizer"]["learning_rate"] == 2.0e-5
    assert writing["optimizer"]["scheduler"] == "constant"

    official = config("deepwriting_sft.yaml")
    assert official["data_mixture"] == {
        "deepwriting_examples": 20_000,
        "openthoughts_examples": 15_000,
    }
    assert official["optimizer"]["scheduler"] == "constant"

    reasoning = config("reasoning_sft.yaml")
    assert reasoning["num_train_epochs"] == 3
    assert reasoning["optimizer"]["learning_rate"] == 1.0e-5
    reading = config("paper_reading_sft.yaml")
    assert reading["num_train_epochs"] == 2
    assert reading["optimizer"]["learning_rate"] == 1.0e-5


def test_cpt_controls_share_the_hyperparameters_and_differ_only_in_data() -> None:
    def config(name: str) -> dict:
        return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))

    trajectory = config("cpt.yaml")
    plain = config("cpt_plain_paper.yaml")
    fineweb = config("cpt_fineweb_edu.yaml")
    assert plain["data_mixture"] == {
        "plain_paper_tokens": 30_000_000_000,
        "fineweb_edu_tokens": 20_000_000_000,
    }
    assert fineweb["data_mixture"] == {"fineweb_edu_tokens": 50_000_000_000}
    for control in (plain, fineweb):
        assert control["assistant_only_loss"] is False
        assert sum(control["data_mixture"].values()) == 50_000_000_000
        for field in (
            "stage",
            "model_name_or_path",
            "seed",
            "context_length",
            "global_batch_tokens",
            "num_train_epochs",
            "precision",
            "optimizer",
        ):
            assert control[field] == trajectory[field], field
    assert trajectory["assistant_only_loss"] is True
    assert sum(trajectory["data_mixture"].values()) == 50_000_000_000


def test_plain_document_control_takes_loss_on_every_token() -> None:
    class CharacterTokenizer:
        @staticmethod
        def encode(text: str, add_special_tokens: bool = False) -> list[int]:
            return [1 + ord(character) % 255 for character in text]

    document = encode_document(
        CharacterTokenizer(), {"id": "2106.10503", "text": "Cleaned plain paper body."}
    )
    assert document["labels"] == document["input_ids"]
    assert -100 not in document["labels"]


def test_local_preprocess_to_packed_cpt_smoke(tmp_path: Path, monkeypatch) -> None:
    body = "\n".join(
        [
            r"\section{Introduction}",
            "This study motivates a concrete scientific problem and defines its scope. " * 80,
            r"\section{Method}",
            "The method introduces a reproducible procedure with explicit assumptions and steps. " * 80,
            r"\section{Results}",
            "The evaluation reports a consistent result and explains the evidence carefully. " * 80,
            r"\section{Conclusion}",
            "The conclusion summarizes the contribution, limitations, and future directions. " * 80,
        ]
    )
    source = tmp_path / "source.jsonl"
    qasper = tmp_path / "qasper.jsonl"
    qasa = tmp_path / "qasa.jsonl"
    questions = tmp_path / "questions.jsonl"
    accepted = tmp_path / "papers.sft.jsonl"
    rejected = tmp_path / "papers.sft.rejected.jsonl"
    write_jsonl(
        source,
        [
            {
                "id": "2106.10503",
                "title": "A Complete Scientific Study",
                "abstract": "This paper studies a concrete problem, presents a reproducible method, evaluates it carefully, and reports qualified conclusions. " * 2,
                "content": body,
                "categories": "cs.CL",
                "published": "2021-06-20",
            }
        ],
    )
    write_jsonl(qasper, [{"paper_id": "9999.00001", "title": "Unrelated Paper"}])
    write_jsonl(qasa, [])
    write_jsonl(questions, [{"question": "Which unrelated benchmark answer is correct?"}])
    monkeypatch.setattr(preprocess, "INPUT_JSONL", source)
    monkeypatch.setattr(preprocess, "QASPER_PAPERS_JSONL", qasper)
    monkeypatch.setattr(preprocess, "QASA_PAPERS_JSONL", qasa)
    monkeypatch.setattr(preprocess, "OTHER_BENCHMARK_QUESTIONS_JSONL", questions)
    monkeypatch.setattr(preprocess, "SOURCE_POLICY", "sft")
    monkeypatch.setattr(preprocess, "OUTPUT_JSONL", accepted)
    monkeypatch.setattr(preprocess, "REJECTED_JSONL", rejected)
    preprocess.process()
    papers = list(preprocess.read_jsonl(accepted))
    assert len(papers) == 1 and len(papers[0]["sections"]) == 4

    def fake_complete(_llm, _prompt: str, stage: str) -> str:
        return f"prospective text for {stage}"

    monkeypatch.setattr(synthesize_cpt, "client", lambda: object())
    monkeypatch.setattr(synthesize_cpt, "complete_checked", fake_complete)
    trajectory = synthesize_cpt.synthesize_paper(papers[0])

    class CharacterTokenizer:
        @staticmethod
        def encode(text: str, add_special_tokens: bool = False) -> list[int]:
            assert not add_special_tokens
            return [1 + ord(character) % 255 for character in text]

    document = encode_trajectory(CharacterTokenizer(), trajectory)
    request, target = [message["content"] for message in trajectory["messages"]]
    prefix = CharacterTokenizer.encode(request + "\n\n")
    assert document["input_ids"] == prefix + CharacterTokenizer.encode(target)
    assert document["labels"] == [-100] * len(prefix) + CharacterTokenizer.encode(target)
    assert document["labels"].count(-100) > 0
    assert any(label != -100 for label in document["labels"])
    packed = next(iter(pack_documents([document], pad_token_id=0)))
    assert packed["source_uids"] == ["2106.10503"]
    assert packed["position_ids"][0] == 0
    assert set(packed["segment_ids"][: len(document["input_ids"])]) == {1}


def test_cpt_quality_threshold(monkeypatch) -> None:
    import filter_cpt_source as quality

    paper = {"id": "p1", "content": "Paper body"}

    class Scorer:
        def complete_json(self, text, system_prompt):
            assert text == paper["content"]
            assert system_prompt == quality.PROMPT
            return {"score": score, "reason": "Test rating"}

    monkeypatch.setattr(quality, "client", Scorer)
    for score in range(1, 6):
        keep, row = quality.evaluate_paper(paper)
        assert keep == (score >= 4)
        assert row["id"] == paper["id"]


def test_cpt_no_abstract_reuses_outlines(monkeypatch) -> None:
    stages = []

    def complete(_client, _prompt, stage):
        stages.append(stage)
        return stage

    monkeypatch.setattr(synthesize_cpt, "client", lambda: object())
    monkeypatch.setattr(synthesize_cpt, "complete_checked", complete)
    sections = [
        {"title": name, "text": "Section text " * 4, "source_text": name + " body"}
        for name in ["Introduction", "Method", "Results"]
    ]
    paper = {"id": "p1", "title": "Test", "sections": sections, "abstract": ""}
    target = synthesize_cpt.synthesize_paper(paper)["messages"][1]["content"]
    assert len(stages) == 2 * len(sections) + 2
    assert target.count("section_summary") == 3
    assert target.endswith("Results body")
    assert "abstract_deliberation" not in stages


def test_different_cpt_and_sft_serializations(tmp_path, monkeypatch) -> None:
    import prepare_training_data as packing

    class Tokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            assert not add_special_tokens
            return list(map(ord, text))

    path = tmp_path / "pair.jsonl"
    write_jsonl(path, [{"uid": "1", "messages": [
        {"role": "user", "content": "request"},
        {"role": "assistant", "content": "target"},
    ]}])
    source = {"path": path, "content": "messages", "token_budget": None}
    rejected = packing.JsonlAppender(tmp_path / "rejected.jsonl")
    monkeypatch.setattr(packing, "DATA_KIND", "cpt")
    cpt, = packing.source_documents(Tokenizer(), source, rejected)
    assert cpt["input_ids"] == Tokenizer.encode("request\n\ntarget")
    assert cpt["labels"] == [-100] * 9 + Tokenizer.encode("target")
    monkeypatch.setattr(packing, "DATA_KIND", "sft")
    sft, = packing.source_documents(Tokenizer(), source, rejected)
    assert "".join(map(chr, sft["input_ids"])).startswith("<|im_start|>user")
    assert "".join(chr(x) for x in sft["labels"] if x >= 0) == "target<|im_end|>\n"


def test_parallel_unfolding_preserves_dependencies_and_source_order(monkeypatch) -> None:
    # Both barriers require real overlap. The first summary and first section
    # deliberation wait for later calls to force out-of-order completion.
    summaries = threading.Barrier(3, timeout=5)
    final_batch = threading.Barrier(5, timeout=5)
    last_summary = threading.Event()
    last_deliberation = threading.Event()
    requested = threading.Event()

    def complete(_client, prompt, stage):
        if stage == "section_summary":
            assert not requested.is_set()
            index = next(i for i in range(3) if f"body-{i}" in prompt)
            summaries.wait()
            if index == 0:
                assert last_summary.wait(timeout=5)
            if index == 2:
                last_summary.set()
            return f"outline-{index}"
        if stage == "writing_request":
            assert not requested.is_set()
            assert prompt.index("outline-0") < prompt.index("outline-1") < prompt.index("outline-2")
            requested.set()
            return "one request"
        assert requested.is_set()
        final_batch.wait()
        if stage == "section_deliberation_0":
            assert last_deliberation.wait(timeout=5)
        if stage == "section_deliberation_2":
            last_deliberation.set()
        return stage

    monkeypatch.setattr(synthesize_cpt, "CPT_MAX_WORKERS", 5)
    monkeypatch.setattr(synthesize_cpt, "client", lambda: object())
    monkeypatch.setattr(synthesize_cpt, "complete_checked", complete)
    paper = {
        "id": "sample",
        "title": "Example",
        "abstract": "abstract body",
        "sections": [
            {"title": f"Title {i}", "text": "long enough " * 4, "source_text": f"body-{i}"}
            for i in range(3)
        ],
    }
    request, target = synthesize_cpt.synthesize_paper(paper)["messages"]
    assert request["content"] == "one request"
    assert target["content"].split("\n\n") == [
        "global_plan",
        r"\section{Title 0}", "outline-0",
        r"\section{Title 1}", "outline-1",
        r"\section{Title 2}", "outline-2",
        "section_deliberation_0", "body-0",
        "section_deliberation_1", "body-1",
        "section_deliberation_2", "body-2",
        "abstract_deliberation", "abstract body",
    ]


def test_cpt_samples_documents_before_budget_and_replays_seed(tmp_path, monkeypatch) -> None:
    import prepare_training_data as packing

    class Tokenizer:
        @staticmethod
        def encode(text, add_special_tokens=False):
            return list(map(ord, text))

    monkeypatch.setattr(packing, "DATA_KIND", "cpt")
    monkeypatch.setattr(packing, "SEED", 42)
    monkeypatch.setattr(packing, "MAX_SEQUENCE_LENGTH", 5)
    monkeypatch.setattr(packing, "REJECTED_JSONL", tmp_path / "rejected.jsonl")
    sources = []
    expected = []
    rng = random.Random(42)
    for name, budget in (("paper", 11), ("web", 7), ("all", None)):
        path = tmp_path / f"{name}.jsonl"
        rows = [json.dumps({"id": str(i), "text": "naïve" + str(i)}, ensure_ascii=False)
                for i in range(12)]
        # Variable-width UTF-8, CRLF, blank lines, and no final newline.
        path.write_bytes("\r\n  \r\n".join(rows).encode())
        sources.append({"path": path, "content": "text", "token_budget": budget})
        indices = list(range(len(rows)))
        if budget is not None:
            rng.shuffle(indices)
            indices = indices[: (budget + 4) // 5]
        expected.extend(f"{name}:{idx}" for idx in indices)
    monkeypatch.setattr(packing, "INPUT_SOURCES", tuple(sources))
    assert expected[:3] != ["paper:0", "paper:1", "paper:2"]
    for _ in range(2):
        records = list(packing.tokenized_documents(Tokenizer()))
        assert [row["uid"] for row in records] == expected
        assert all(len(row["input_ids"]) == 5 for row in records)
