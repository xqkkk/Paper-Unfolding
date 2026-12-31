"""Validate a public SciPAW-Bench split and write its evaluation recipe."""

import argparse
import ast
import hashlib
from pathlib import Path

import yaml

from common import DATA_ROOT, PROJECT_ROOT, read_jsonl
from evaluate import load_benchmark_rows, load_paw_checkers, published_paw_index

REPO = "xqkkk/SciPAW-Bench"
SPLIT_SIZES = {"paper_300": 128, "paper_500": 222, "full": 1336}


def files_for(split):
    return [f"data/{split}.jsonl", f"checks/{split}.jsonl", "papers/papers.jsonl", "task_index.csv"]


def public_ids(root, split):
    records = published_paw_index(root / "task_index.csv")
    selected = [
        r["task_uid"] for r in records if r["in_data"] == "1"
        and (split == "full" or r[split.replace("paper_", "eval_")] == "1")
    ]
    if len(selected) != SPLIT_SIZES[split]:
        raise ValueError(f"Unexpected number of tasks for {split}")
    return selected


def prepare(root, split, output):
    """Check IDs, source attribution, prompts and checklists without running checker code."""
    tasks, checks, papers, _ = (root.resolve() / name for name in files_for(split))
    with checks.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    benchmark = {
        "name": f"scipaw_{split}",
        "metric": "paw_bench",
        "input_jsonl": str(tasks),
        "checkers_jsonl": str(checks),
        "checkers_sha256": digest,
        "source_metadata": str(papers),
    }
    rows = load_benchmark_rows(benchmark)
    ids = public_ids(root, split)
    if [row["task_uid"] for row in rows] != ids:
        raise ValueError(f"Tasks or order differ from the published {split} index")
    sources = {p["arxiv_id"]: p for p in read_jsonl(papers)}
    checkers = load_paw_checkers(checks, rows)
    if [row["task_uid"] for row in read_jsonl(checks)] != ids:
        raise ValueError(f"Checker IDs or order differ from {split}")
    rules = 0
    for row in rows:
        uid = row["task_uid"]
        source = sources[row["paper"]["arxiv_id"]]
        if not all(source.get(field) for field in ("authors", "license", "source_url")):
            raise ValueError(f"Incomplete source attribution for {uid}")
        for items in (row["rubric"], row["checklist"]):
            if abs(sum(item["weight"] for item in items) - 1) > 0.02:
                raise ValueError(f"Invalid weights for {uid}")
        for i, (item, _) in enumerate(zip(checkers[uid], row["checklist"], strict=True)):
            if item["index"] != i:
                raise ValueError(f"Invalid checker index for {uid}")
            if item["mode"] == "code":
                ast.parse(item["code"])
                rules += 1
            elif item["mode"] != "llm" or item["code"] is not None:
                raise ValueError(f"Invalid checker for {uid}")
    base = yaml.safe_load((PROJECT_ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))
    base["benchmarks"] = [benchmark]
    path = output / f"{split}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    print(f"SciPAW-Bench {split} · {len(rows):,} tasks · {rules:,} programmatic checks")
    print(f"Evaluation configuration saved to {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLIT_SIZES, default="paper_300")
    parser.add_argument("--local-dir", type=Path, help="Use an existing dataset checkout offline")
    parser.add_argument("--revision", help="Hugging Face dataset revision for download")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "scipaw")
    args = parser.parse_args()
    root = args.local_dir
    if root is not None and args.revision:
        parser.error("Use --revision only with Hub downloads")
    if root is None:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            repo_id=REPO, repo_type="dataset", revision=args.revision,
            allow_patterns=files_for(args.split),
        ))
    prepare(root, args.split, args.output)


if __name__ == "__main__":
    main()
