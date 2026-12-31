"""Run LongBench v2 and the five general-reasoning benchmarks in their official harnesses.

``evaluate.py`` calls this script through ``LM_EVAL_COMMAND``. It reads
``LM_EVAL_MODEL_PATH``, ``LM_EVAL_TASKS``, ``LM_EVAL_SETTINGS_JSON``, and
``LM_EVAL_OUTPUT_DIR``, and writes ``summary.json`` with one 0-100 score per task.

MMLU-Pro, GPQA-Diamond, MATH500, AIME 2025, and LongBench v2 run in
lm-evaluation-harness with its vLLM backend. LiveCodeBench v6 runs in the
official LiveCodeBench runner, cloned at ``LIVECODEBENCH_DIR``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# ==================== Configuration ====================

MODEL_PATH = os.environ.get("LM_EVAL_MODEL_PATH", "")
TASKS = [task.strip() for task in os.environ.get("LM_EVAL_TASKS", "").split(",") if task.strip()]
SETTINGS: dict[str, Any] = json.loads(os.environ.get("LM_EVAL_SETTINGS_JSON") or "{}")
OUTPUT_DIR = Path(os.environ.get("LM_EVAL_OUTPUT_DIR", ""))
TENSOR_PARALLEL_SIZE = int(os.environ.get("VLLM_TENSOR_PARALLEL_SIZE", "1"))
MAX_MODEL_LEN = 65_536
MAX_NEW_TOKENS = 32_768
THINK_END_TOKEN = "</think>"
LIVECODEBENCH_DIR = Path(os.environ.get("LIVECODEBENCH_DIR", "LiveCodeBench"))
LIVECODEBENCH_STYLE = "Qwen/Qwen2.5-7B-Instruct"
LIVECODEBENCH_STYLE_DIR = "Qwen2.5-Ins-7B"
LONGBENCH_V2_DATA = "hf://datasets/zai-org/LongBench-v2/data.json"

# Paper task name -> (lm-eval task, few-shot override, reported metric)
REASONING_TASKS = {
    "mmlu_pro": ("mmlu_pro", None, "exact_match,custom-extract"),
    "gpqa_diamond": ("gpqa_diamond_cot_zeroshot", None, "exact_match,flexible-extract"),
    "math500": ("minerva_math500", 0, "math_verify,none"),
    "aime_2025": ("aime25", None, "exact_match,none"),
}
REASONING_ORDER = ("mmlu_pro", "gpqa_diamond", "math500", "aime_2025", "livecodebench_v6")
LONGBENCH_V2_TASKS = {"longbench_v2_32k", "longbench_v2_64k"}


def longbench_v2_prompt(doc: dict[str, Any]) -> str:
    """lm-evaluation-harness's LongBench v2 prompt, filled from the official dataset fields."""

    return (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{doc['context']}\n</text>\n\n"
        f"What is the correct answer to this question: {doc['question'].strip()}\n"
        f"Choices:\n(A) {doc['choice_A']}\n(B) {doc['choice_B']}\n"
        f"(C) {doc['choice_C']}\n(D) {doc['choice_D']}\n\nAnswer:"
    )


def longbench_v2_task(name: str, max_tokens: int) -> dict[str, Any]:
    """The LongBench v2 questions whose prompt fits within ``max_tokens`` model tokens."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    def fits(doc: dict[str, Any]) -> bool:
        prompt = longbench_v2_prompt(doc)
        # No tokenizer yields more than one token per character, so longer text is cheap to skip.
        if len(prompt) > max_tokens * 16:
            return False
        return len(tokenizer.encode(prompt, add_special_tokens=False)) <= max_tokens

    return {
        "task": name,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": LONGBENCH_V2_DATA},
        "test_split": "train",
        "output_type": "multiple_choice",
        "process_docs": lambda dataset: dataset.filter(fits),
        "doc_to_text": longbench_v2_prompt,
        "doc_to_choice": ["A", "B", "C", "D"],
        "doc_to_target": lambda doc: "ABCD".index(doc["answer"]),
        "metric_list": [{"metric": "acc", "aggregation": "mean", "higher_is_better": True}],
    }


def load_model(max_model_len: int) -> Any:
    from lm_eval.models.vllm_causallms import VLLM

    return VLLM(
        pretrained=MODEL_PATH,
        tensor_parallel_size=TENSOR_PARALLEL_SIZE,
        max_model_len=max_model_len,
        think_end_token=THINK_END_TOKEN,
        seed=42,
    )


def evaluate_task(
    model: Any, task: str | dict[str, Any], label: str, **options: Any
) -> dict[str, dict[str, Any]]:
    from lm_eval import simple_evaluate

    output = simple_evaluate(
        model=model,
        tasks=[task],
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        log_samples=True,
        **options,
    )
    (OUTPUT_DIR / f"{label}.json").write_text(
        json.dumps({"results": output["results"], "samples": output["samples"]}, default=str, indent=1),
        encoding="utf-8",
    )
    return output["results"]


def run_livecodebench(temperature: float, top_p: float) -> float:
    """pass@1 on the 175 problems added in LiveCodeBench release v6."""

    command = [
        sys.executable, "-m", "lcb_runner.runner.main",
        "--model", LIVECODEBENCH_STYLE,
        "--local_model_path", MODEL_PATH,
        "--scenario", "codegeneration",
        "--release_version", "v6",
        "--evaluate",
        "--n", "1",
        "--temperature", str(temperature),
        "--top_p", str(top_p),
        "--max_tokens", str(MAX_NEW_TOKENS),
        "--stop", "<|im_end|>",
        "--tensor_parallel_size", str(TENSOR_PARALLEL_SIZE),
    ]
    subprocess.run(command, cwd=LIVECODEBENCH_DIR, check=True)
    eval_file = (
        LIVECODEBENCH_DIR / "output" / LIVECODEBENCH_STYLE_DIR
        / f"Scenario.codegeneration_1_{temperature}_eval.json"
    )
    shutil.copy(eval_file, OUTPUT_DIR / "livecodebench_v6_eval.json")
    return 100.0 * float(json.loads(eval_file.read_text(encoding="utf-8"))[0]["pass@1"])


def run_reasoning(tasks: list[str]) -> dict[str, float]:
    temperature = float(SETTINGS["generation_temperature"])
    top_p = float(SETTINGS["generation_top_p"])
    scores: dict[str, float] = {}
    # LiveCodeBench starts its own vLLM engine, so it runs before this process loads one.
    if "livecodebench_v6" in tasks:
        scores["livecodebench_v6"] = run_livecodebench(temperature, top_p)
    lm_eval_tasks = [task for task in tasks if task in REASONING_TASKS]
    if lm_eval_tasks:
        model = load_model(MAX_MODEL_LEN)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p, "max_gen_toks": MAX_NEW_TOKENS}
        for name in lm_eval_tasks:
            task, num_fewshot, metric = REASONING_TASKS[name]
            samples = int(SETTINGS["aime_2025_samples"]) if name == "aime_2025" else 1
            runs = [
                evaluate_task(
                    model, task, f"{name}_sample{index}" if samples > 1 else name,
                    num_fewshot=num_fewshot, gen_kwargs={**sampling, "seed": index},
                )[task][metric]
                for index in range(samples)
            ]
            scores[name] = 100.0 * sum(runs) / len(runs)
    if set(REASONING_ORDER) <= set(scores):
        scores["average"] = sum(scores[name] for name in REASONING_ORDER) / len(REASONING_ORDER)
    return scores


def run_longbench_v2(name: str) -> dict[str, float]:
    max_tokens = int(SETTINGS["maximum_source_tokens"])
    # Room for the chat template around the prompt and for the scored answer letter.
    model = load_model(max_tokens + 256)
    results = evaluate_task(model, longbench_v2_task(name, max_tokens), name)
    return {name: 100.0 * results[name]["acc,none"]}


def run() -> None:
    if not MODEL_PATH or not TASKS or not str(OUTPUT_DIR):
        raise RuntimeError("LM_EVAL_MODEL_PATH, LM_EVAL_TASKS, and LM_EVAL_OUTPUT_DIR are required")
    unknown = set(TASKS) - set(REASONING_ORDER) - LONGBENCH_V2_TASKS
    if unknown:
        raise ValueError(f"Unsupported tasks: {sorted(unknown)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    longbench = [task for task in TASKS if task in LONGBENCH_V2_TASKS]
    if longbench and len(TASKS) > 1:
        raise ValueError("Run each LongBench v2 bracket as its own benchmark entry")
    summary = run_longbench_v2(longbench[0]) if longbench else run_reasoning(TASKS)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
