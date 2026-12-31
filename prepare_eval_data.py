"""Download the public evaluation sets and write model-ready rows.

Each output row carries a stable ``sample_id``, the exact user ``prompt`` given
to the evaluated model, and the fields its scorer needs. Every set is checked
against its expected size. SciPAW-Bench is read directly by ``evaluate.py``.
"""

from __future__ import annotations

import ast
import io
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from common import DATA_ROOT, read_jsonl, run_logged, write_jsonl
from prompts import QASA_PROMPT, QASPER_PROMPT

# ==================== Configuration ====================

OUTPUT_DIR = DATA_ROOT / "evaluation"
DOWNLOAD_DIR = OUTPUT_DIR / "sources"

SOURCES = {
    "writingbench": "https://raw.githubusercontent.com/X-PLUG/WritingBench/main/"
    "benchmark_query/benchmark_all.jsonl",
    "hellobench_open_qa": "https://raw.githubusercontent.com/Quehry/HelloBench/main/"
    "data/main_data/open_ended_qa.jsonl",
    "hellobench_heuristic": "https://raw.githubusercontent.com/Quehry/HelloBench/main/"
    "data/main_data/heuristic_text_generation.jsonl",
    "hellobench_weights": "https://raw.githubusercontent.com/Quehry/HelloBench/main/"
    "weighted_scores.txt",
    "longbench_write": "https://raw.githubusercontent.com/THUDM/LongWriter/main/"
    "evaluation/longbench_write.jsonl",
    "longbench": "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
    "qasa": "https://raw.githubusercontent.com/lgresearch/QASA/main/"
    "data/testset_answerable_1554_v1.1.json",
}

# WritingBench's Academic & Engineering domain restricted to its academic-writing
# and technical-document subdomains.
WRITINGBENCH_ACADEMIC_DOMAIN = "Academic & Engineering"
WRITINGBENCH_ACADEMIC_SUBDOMAINS = frozenset(
    {
        "Paper Outline",
        "Abstract",
        "Literature Review",
        "Introduction",
        "Experiments",
        "Conclusion",
        "Limitations",
        "Contributions",
        "Research Proposal",
        "Engineering Report",
        "Technical Documentation",
        "Test Report",
    }
)

EXPECTED_ROWS = {
    "writingbench": 1_000,
    "writingbench_academic_engineering": 126,
    "hellobench_open_qa": 200,
    "hellobench_heuristic": 123,
    "longbench_write": 120,
    "qasper": 224,
    "qasa": 1_554,
}


def fetch(name: str) -> Path:
    """Download one source file once."""

    url = SOURCES[name]
    path = DOWNLOAD_DIR / f"{name}{Path(url).suffix}"
    if not path.is_file():
        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with urllib.request.urlopen(url, timeout=600) as response, temporary.open("wb") as handle:
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        temporary.replace(path)
    return path


def require_count(name: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(rows) != EXPECTED_ROWS[name]:
        raise ValueError(f"{name}: expected {EXPECTED_ROWS[name]} rows, found {len(rows)}")
    identifiers = [row["sample_id"] for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{name}: duplicate sample IDs")
    return rows


def build_writingbench() -> list[dict[str, Any]]:
    rows = []
    for source in read_jsonl(fetch("writingbench")):
        criteria = source["checklist"]
        if not isinstance(criteria, list) or len(criteria) != 5:
            raise ValueError(f"WritingBench query {source['index']} does not have five criteria")
        rows.append(
            {
                "sample_id": f"writingbench-{source['index']}",
                "prompt": source["query"],
                "criteria": criteria,
                "domain1": source["domain1"],
                "domain2": source["domain2"],
                "academic_engineering": source["domain1"] == WRITINGBENCH_ACADEMIC_DOMAIN
                and source["domain2"] in WRITINGBENCH_ACADEMIC_SUBDOMAINS,
            }
        )
    require_count(
        "writingbench_academic_engineering", [row for row in rows if row["academic_engineering"]]
    )
    return require_count("writingbench", rows)


def hellobench_weights() -> dict[str, list[float]]:
    """Read the official per-category checklist weights (REGRESSION_DICT)."""

    tree = ast.parse(fetch("hellobench_weights").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "REGRESSION_DICT":
            return {str(key): [float(value) for value in values] for key, values in ast.literal_eval(node.value).items()}
    raise ValueError("HelloBench weighted_scores.txt defines no REGRESSION_DICT")


def build_hellobench(name: str) -> list[dict[str, Any]]:
    weights_by_category = hellobench_weights()
    rows = []
    for source in read_jsonl(fetch(name)):
        checklists = source["checklists"]
        weights = weights_by_category[source["category"]]
        if len(weights) != len(checklists) or abs(sum(weights) - 100.0) > 1e-6:
            raise ValueError(f"HelloBench {source['id']} has no matching official checklist weights")
        rows.append(
            {
                "sample_id": source["id"],
                "prompt": source["instruction"],
                "category": source["category"],
                "checklists": checklists,
                "weights": weights,
            }
        )
    return require_count(name, rows)


def build_longbench_write() -> list[dict[str, Any]]:
    rows = [
        {
            "sample_id": f"longbench_write-{index}",
            "prompt": source["prompt"],
            "type": source["type"],
            "target_length": int(source["length"]),
        }
        for index, source in enumerate(read_jsonl(fetch("longbench_write")))
    ]
    return require_count("longbench_write", rows)


def build_qasper() -> list[dict[str, Any]]:
    """LongBench-E's Qasper split with LongBench's official prompt."""

    with zipfile.ZipFile(fetch("longbench")) as archive:
        lines = io.TextIOWrapper(archive.open("data/qasper_e.jsonl"), encoding="utf-8")
        sources = [json.loads(line) for line in lines if line.strip()]
    rows = [
        {
            "sample_id": f"qasper_e-{source['_id']}",
            "prompt": QASPER_PROMPT.format(context=source["context"], input=source["input"]),
            "references": source["answers"],
        }
        for source in sources
    ]
    return require_count("qasper", rows)


def build_qasa() -> list[dict[str, Any]]:
    """QASA's answerable test set, answered from its annotated evidence passages."""

    payload = json.loads(fetch("qasa").read_text(encoding="utf-8"))
    rows = []
    for key in sorted(payload, key=int):
        source = payload[key]
        passages = [
            str(item["context"]).strip()
            for item in source["evidential_info"]
            if str(item.get("context") or "").strip()
        ]
        evidence = "\n\n".join(f"[{index}] {text}" for index, text in enumerate(passages, 1))
        rows.append(
            {
                "sample_id": f"qasa-{key}",
                "prompt": QASA_PROMPT.format(
                    title=source["title"].strip(),
                    trigger_sentence=source["question_trigger_sentence"].strip(),
                    evidence=evidence or "(no passage text is annotated for this question)",
                    question=source["question"].strip(),
                ),
                "references": [source["composition"].strip()],
            }
        )
    return require_count("qasa", rows)


def run() -> None:
    outputs = {
        "writingbench": build_writingbench(),
        "hellobench_open_qa": build_hellobench("hellobench_open_qa"),
        "hellobench_heuristic": build_hellobench("hellobench_heuristic"),
        "longbench_write": build_longbench_write(),
        "qasper": build_qasper(),
        "qasa": build_qasa(),
    }
    for name, rows in outputs.items():
        write_jsonl(OUTPUT_DIR / f"{name}.jsonl", rows)


if __name__ == "__main__":
    run_logged(Path("logs/prepare_eval_data.log"), "prepare_eval_data", run)
