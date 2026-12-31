"""End-to-end checks for the public entry points using only synthetic task content."""

import csv
import json
import random
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import evaluate
import prepare_scipaw
import prepare_training_data as packing
import synthesize_cpt
from common import write_jsonl


@pytest.mark.parametrize("abstract", ["An abstract.\n\nMore details.", None])
def test_context_ablation_removes_exact_source_spans(monkeypatch, abstract):
    monkeypatch.setattr(synthesize_cpt, "complete_checked", lambda llm, prompt, stage: stage)
    paper = {
        "id": "example",
        "title": "An example",
        "abstract": abstract,
        "sections": [
            {"title": f"Section {i}", "text": "a substantive section " * 4,
             "source_text": f"α\n\noriginal source {i}\n\nβ"}
            for i in range(3)
        ],
    }
    row = synthesize_cpt.synthesize_paper(paper, llm=object())
    context = packing.context_only(row)
    assert context["messages"][0] == row["messages"][0]
    target = context["messages"][1]["content"]
    assert "original source" in row["messages"][1]["content"]
    assert "original source" not in target and "An abstract" not in target
    assert target.count("section_summary") == 3
    assert target.count("section_deliberation") == 3
    assert target.startswith("global_plan\n\n")
    assert target.endswith("abstract_deliberation" if abstract else "section_deliberation_2")
    row["source_spans"][-1][1] -= 1
    with pytest.raises(ValueError, match="source spans"):
        packing.context_only(row)


def test_context_budget_matches_trajectory_recipe():
    base, context = [
        yaml.safe_load((ROOT / "configs" / filename).read_text())
        for filename in ("cpt.yaml", "cpt_context_only.yaml")
    ]
    assert context["data_mixture"] == {
        "synthetic_context_tokens": 30_000_000_000,
        "fineweb_edu_tokens": 20_000_000_000,
    }
    assert context["tokenized_dataset"] != base["tokenized_dataset"]
    for field in ("optimizer", "seed", "assistant_only_loss", "context_length", "global_batch_tokens"):
        assert context[field] == base[field]


def test_scipaw_public_selection(tmp_path):
    path = tmp_path / "task_index.csv"
    first = set(random.Random(42).sample(range(2940), 300))
    extra = set(random.Random(43).sample(sorted(set(range(2940)) - first), 200))
    other = set(range(2940)) - first - extra
    public = set(sorted(first)[:128] + sorted(extra)[:94] + sorted(other)[:1114])
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "task_uid", "in_data", "eval_300", "eval_500", "task_type", "context_mode"])
        for i in reversed(range(2940)):
            writer.writerow([i, f"task-{i}", int(i in public), int(i in first),
                             int(i in first or i in extra), "example", "none"])
    rows = evaluate.published_paw_index(path)
    for split, selection in [("paper_300", first), ("paper_500", first | extra), ("full", public)]:
        assert prepare_scipaw.public_ids(tmp_path, split) == [
            f"task-{i}" for i in sorted(selection & public)
        ]
    for size, indices in [(300, first), (500, first | extra)]:
        ordered = sorted(rows, key=lambda row: row["task_uid"])
        assert evaluate.sample_paw_rows(ordered, size, 42, task_index=path) == [
            rows[i] for i in sorted(indices)
        ]
    rows[0]["context_mode"] = "excerpt"
    with pytest.raises(ValueError, match="metadata mismatch"):
        evaluate.sample_paw_rows(rows, 300, 42, task_index=path)


def test_preparation_keeps_split_and_avoids_executing_checkers(tmp_path, monkeypatch):
    uid = "sample"
    root = tmp_path / "dataset"
    paths = [root / file for file in prepare_scipaw.files_for("paper_300")]
    task_file, checker_file, papers, _ = paths
    checks = [{"index": 0, "mode": "code", "code": "raise RuntimeError()"}]
    write_jsonl(checker_file, [{"task_uid": uid, "items": checks}])
    write_jsonl(papers, [{"arxiv_id": "item", "authors": ["Author"],
                          "license": "CC0", "source_url": "https://example.org"}])
    rows = [{"task_uid": uid, "paper": {"arxiv_id": "item"},
             "checklist": [{"weight": 1.0}], "rubric": [{"weight": 1.0}]}]
    monkeypatch.setattr(prepare_scipaw, "public_ids", lambda *_: [uid])
    monkeypatch.setattr(prepare_scipaw, "load_benchmark_rows", lambda _: rows)
    config_path = prepare_scipaw.prepare(root, "paper_300", tmp_path / "config")
    config = yaml.safe_load(config_path.read_text())
    [entry] = config["benchmarks"]
    assert entry["name"] == "scipaw_paper_300"
    assert entry["input_jsonl"] == str(task_file.resolve())
    assert "sample_size" not in entry and "sample_seed" not in entry
    assert evaluate.load_paw_checkers(checker_file, rows, entry["checkers_sha256"]) == {uid: checks}
    checker_file.write_text(json.dumps({"task_uid": uid, "items": []}))
    with pytest.raises(ValueError, match="changed since"):
        evaluate.load_paw_checkers(checker_file, rows, entry["checkers_sha256"])
