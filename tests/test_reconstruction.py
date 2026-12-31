"""Regression tests for source routing, planning and stable evaluation order."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_paw_bench as paw
import preprocess
import synthesize_sft as sft
from common import read_jsonl, write_jsonl


def source():
    return {
        "id": "p1",
        "title": "Sample",
        "abstract": "A long summary. " * 20,
        "content": "".join(
            "\\section{" + title + "}\n" + (title + " evidence ") * 80 + "\n"
            for title in ("Introduction", "Methods", "Results", "Conclusion")
        ),
    }


def test_planning_uses_cleaned_content_catalog_order_and_run():
    paper = source()
    assert sft.prepare_paper(paper)["_paper_uid"] == "3ace5e5bf17cdb9302d8dca4"
    tasks = sft.select_task_types(paper, run_fingerprint="run-a")
    assert tasks == ["method_walkthrough", "paper_outline_reconstruction", "reading_map"]
    assert tasks != sft.select_task_types(paper, run_fingerprint="run-b")
    assert tasks != sft.select_task_types({**paper, "title": "Other"}, run_fingerprint="run-a")
    assert sft.select_task_types(paper, run_fingerprint="run-a", prior_attempts=tasks) == []
    assert sft.select_task_types(
        paper, run_fingerprint="run-a", prior_attempts=["motivation_recast"]
    ) == ["followup_research_plan", "adoption_brief"]
    with pytest.raises(ValueError, match="prior task"):
        sft.select_task_types(paper, prior_attempts=["unknown"])


def test_anchored_excerpt_uses_the_selected_blocks():
    material, evidence = sft.material_for(source(), sft.TASKS["method_walkthrough"], "excerpt")
    assert material.startswith("[[BLOCK b2 | Methods]]")
    assert evidence in material
    assert "Introduction evidence" not in material
    with pytest.raises(ValueError, match="Missing evidence"):
        sft.material_for(source(), sft.TASKS["related_work_paragraph"], "excerpt")


def test_checks_distinguish_synthesis_artifacts_from_discussion():
    assert not sft.mechanical_errors("Write a fact sheet.", "Plan the fact sheet.", "Notes", [])
    assert "construction_leakage" in sft.mechanical_errors(
        "Write.", "Use the target answer.", "Text", []
    )
    assert "control_character" in sft.mechanical_errors("Write.", "Plan", "x\x01y", [])
    assert not sft.mechanical_errors("Write.", "Plan", "The `<think>` tag", [])
    assert "embedded_reasoning_tag" in sft.mechanical_errors("Write.", "Plan</think>", "Text", [])
    assert "unsafe_latex" in sft.mechanical_errors("Write.", "Plan", r"See \cite{x}", [])
    assert "untraced_number" in sft.mechanical_errors("Write.", "Plan", "2021", [], "2020")
    assert not sft.mechanical_errors("In 2021", "Plan", "2021", [], "2020")
    assert not sft.mechanical_errors("Write.", "Plan", "2021", [], "2020", open_ended=True)


def test_benchmark_preserves_source_markup_and_subsections():
    body = source()["content"] + r"\subsection{Evidence}\label{sec:x}See \cite{x}."
    row = {**source(), "latex_source": body, "content": "alternate view"}
    assert preprocess.recover_paw_source(row)[2] == body
    assert r"\cite{x}" not in preprocess.clean_latex_body(body)
    blocks = paw.build_evidence_blocks({"content": body})
    assert blocks[-1]["section"] == "Conclusion"
    assert blocks[-1]["text"].endswith(r"See \cite{x}.")


def test_audit_excludes_entire_paper_without_reordering(tmp_path, monkeypatch):
    for name in ("CANDIDATE_JSONL", "AUDITED_JSONL", "AUDIT_JSONL", "BENCHMARK_JSONL"):
        monkeypatch.setattr(paw, name, tmp_path / name)
    monkeypatch.setattr(paw, "benchmark_record", lambda task: task)
    candidates = [
        {"task_uid": f"{pid}-{i}", "paper_id": pid} for pid in ("z", "x", "a") for i in range(4)
    ]
    write_jsonl(paw.CANDIDATE_JSONL, candidates)
    audited = [
        {
            "task_uid": task["task_uid"],
            "task": task,
            "history": [{"verdict": "reject" if task["task_uid"] == "x-2" else "pass"}],
        }
        for task in reversed(candidates)
    ]
    write_jsonl(paw.AUDITED_JSONL, audited)
    paw.export_audited_tasks()
    assert list(read_jsonl(paw.BENCHMARK_JSONL)) == candidates[:4] + candidates[8:]
    assert len(list(read_jsonl(paw.AUDIT_JSONL))) == 12


def test_continuation_and_resume_keep_distinct_task_budgets(tmp_path, monkeypatch):
    for name in ("INPUT_JSONL", "ACCEPTED_JSONL", "REJECTED_JSONL"):
        monkeypatch.setattr(sft, name, tmp_path / name)
    write_jsonl(sft.INPUT_JSONL, [source()])
    previous = tmp_path / "previous.jsonl"
    write_jsonl(previous, [{"paper_id": "p1", "task_type": "motivation_recast"}])
    monkeypatch.setenv("SFT_PRIOR_ATTEMPTS", str(previous))
    tasks = [name for _, name in sft.jobs()]
    assert len(tasks) == 2 and "motivation_recast" not in tasks
    write_jsonl(
        sft.REJECTED_JSONL, [{"uid": f"p1:{tasks[0]}", "run_fingerprint": sft.RUN_FINGERPRINT}]
    )
    assert [name for _, name in sft.jobs()] == tasks[1:]
    write_jsonl(sft.ACCEPTED_JSONL, [{"uid": "p1:other", "run_fingerprint": "legacy"}])
    with pytest.raises(ValueError, match="Different SFT run"):
        list(sft.jobs())


def test_selection_uses_source_order_before_assignment(tmp_path, monkeypatch):
    for name in ("SEED_POOL_JSONL", "PAPER_SCORES_JSONL", "SELECTED_PAPERS_JSONL"):
        monkeypatch.setattr(paw, name, tmp_path / name)
    rows = [
        {"id": pid, "quality": score, "decision": "keep", "subject_group": "math"}
        for pid, score in (("z", 9), ("a", 10), ("b", 8), ("c", 7))
    ]
    write_jsonl(paw.SEED_POOL_JSONL, rows)
    write_jsonl(paw.PAPER_SCORES_JSONL, reversed(rows))
    paw.select_final_papers()
    assert [r["id"] for r in read_jsonl(paw.SELECTED_PAPERS_JSONL)] == ["z", "a"]
