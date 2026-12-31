"""Validate a reported training recipe and launch an external distributed engine.

The large-scale trainer is intentionally an external dependency. It must accept
the normalized YAML path through ``TRAIN_CONFIG_PATH`` and honor packed
document isolation, position resets, and assistant-only labels.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml

# ==================== Configuration ====================

CONFIG_PATH = Path(os.environ.get("TRAIN_CONFIG", "configs/cpt.yaml"))
BACKEND_COMMAND = os.environ.get("TRAIN_BACKEND_COMMAND", "")


REQUIRED_FIELDS = {
    "experiment",
    "stage",
    "model_name_or_path",
    "tokenized_dataset",
    "output_dir",
    "log_file",
    "seed",
    "context_length",
    "packed_sequence_isolation",
    "reset_position_ids_per_document",
    "assistant_only_loss",
    "global_batch_tokens",
    "num_train_epochs",
    "optimizer",
    "precision",
}


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)
    value = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Training config must be one YAML mapping")
    missing = sorted(REQUIRED_FIELDS - set(value))
    if missing:
        raise ValueError(f"Training config is missing fields: {missing}")
    return value


def validate_config(config: dict[str, Any]) -> None:
    if config["stage"] not in {"cpt", "sft"}:
        raise ValueError("stage must be cpt or sft")
    if config["context_length"] != 65_536:
        raise ValueError("All reported project runs use 65,536-token packed sequences")
    if config["global_batch_tokens"] % config["context_length"]:
        raise ValueError("global_batch_tokens must contain an integer number of packed sequences")
    if config["packed_sequence_isolation"] is not True:
        raise ValueError("Packed documents must use block-diagonal attention isolation")
    if config["reset_position_ids_per_document"] is not True:
        raise ValueError("Position IDs must reset for every packed document")
    if not isinstance(config["assistant_only_loss"], bool):
        raise ValueError(
            "assistant_only_loss must be true for the instruction-shaped runs and "
            "false for the plain-document control runs"
        )
    if config["precision"] != "bf16":
        raise ValueError("Reported runs use BF16")
    optimizer = config["optimizer"]
    required_optimizer = {
        "name",
        "learning_rate",
        "scheduler",
        "warmup_ratio",
        "weight_decay",
        "gradient_clipping",
    }
    if not isinstance(optimizer, dict) or not required_optimizer.issubset(optimizer):
        raise ValueError("Optimizer config is incomplete")
    if optimizer["scheduler"] == "cosine" and "minimum_learning_rate" not in optimizer:
        raise ValueError("Cosine schedules require minimum_learning_rate")
    if not 0.0 <= float(optimizer["warmup_ratio"]) < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    dataset = Path(config["tokenized_dataset"])
    if not dataset.is_dir():
        raise FileNotFoundError(f"Tokenized dataset does not exist: {dataset}")
    metadata_path = dataset / "preparation_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Tokenized dataset lacks {metadata_path.name}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("packed_length") != config["context_length"]:
        raise ValueError("Dataset packed length and training context differ")
    if metadata.get("data_kind") != config["stage"]:
        raise ValueError("Dataset kind and training stage differ")
    required_dataset_contract = {
        "segment_ids": True,
        "position_ids_reset_per_document": True,
        "assistant_only_loss": config["assistant_only_loss"],
    }
    mismatched = {
        key: metadata.get(key)
        for key, expected in required_dataset_contract.items()
        if metadata.get(key) != expected
    }
    if mismatched:
        raise ValueError(f"Tokenized dataset violates the packed training contract: {mismatched}")


def run() -> None:
    config = load_config()
    validate_config(config)
    if not BACKEND_COMMAND.strip():
        raise RuntimeError(
            "TRAIN_BACKEND_COMMAND is required; no distributed training engine is silently selected"
        )
    log_path = Path(config["log_file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    Path(config["output_dir"]).parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["TRAIN_CONFIG_PATH"] = str(CONFIG_PATH.resolve())
    command = shlex.split(BACKEND_COMMAND)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"config": config, "command": command}, ensure_ascii=False) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"Training backend exited with status {return_code}; see {log_path}")


if __name__ == "__main__":
    run()
