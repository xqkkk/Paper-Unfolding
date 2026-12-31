"""Tokenize, mask, shuffle, and pack CPT or SFT examples for training."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import struct
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from common import DATA_ROOT, RESULTS_ROOT, JsonlAppender, read_jsonl, run_logged

# ==================== Configuration ====================

# Every source contributes documents until its token budget is filled. A
# "messages" source holds user/assistant records and receives assistant-only
# loss; a "text" source holds plain documents and receives loss on every token.
# "context_only" removes original section and abstract spans from a trajectory.
# A null budget consumes the whole file.
#
# The reported CPT runs are: this trajectory mixture (30B trajectories + 20B
# FineWeb-Edu), the Plain-Paper control (30B cleaned paper bodies + 20B
# FineWeb-Edu), and the FineWeb-Edu control (50B FineWeb-Edu).
INPUT_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "path": RESULTS_ROOT / "cpt_trajectories.jsonl",
        "content": "messages",
        "token_budget": 30_000_000_000,
    },
    {
        "path": DATA_ROOT / "fineweb_edu.jsonl",
        "content": "text",
        "token_budget": 20_000_000_000,
    },
)
OUTPUT_DATASET = RESULTS_ROOT / "tokenized_cpt_64k"
REJECTED_JSONL = RESULTS_ROOT / "tokenization_rejected.jsonl"
TOKENIZER_PATH = "Qwen/Qwen2.5-7B"
DATA_KIND = "cpt"  # "cpt" or "sft"
MAX_SEQUENCE_LENGTH = 65_536
SEED = 42
SHUFFLE_BUCKETS = 256
LOCAL_WORK_DIR = Path(os.environ.get("SHUFFLE_WORK_DIR", str(RESULTS_ROOT / "shuffle_work")))


def encoded(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def encode_trajectory(tokenizer: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Mask the request and blank line, then train on the plain-text target."""
    messages = row["messages"]
    if [m["role"] for m in messages] != ["user", "assistant"]:
        raise ValueError("Expected one request and one target for CPT")
    request, target = (m["content"] for m in messages)
    if not all(isinstance(part, str) and part.strip() for part in (request, target)):
        raise ValueError("Empty or invalid CPT field")
    prefix = encoded(tokenizer, request.strip()) + encoded(tokenizer, "\n\n")
    body = encoded(tokenizer, target.strip())
    if not body:
        raise ValueError("No target tokens for CPT")
    return {
        "uid": str(row["uid"]),
        "input_ids": prefix + body,
        "labels": [-100] * len(prefix) + body,
    }


def context_only(row: dict[str, Any]) -> dict[str, Any]:
    """Drop verbatim sections and the abstract before budgeting or tokenization."""
    request, answer = row["messages"]
    target = answer["content"]
    spans = row["source_spans"]
    if not spans or spans[-1][1] != len(target):
        raise ValueError("Expected a complete set of source spans")
    parts = []
    end = 0
    for start, stop in spans:
        if not end < start < stop <= len(target) or target[start:start + 2] != "\n\n":
            raise ValueError("Invalid source span")
        parts.append(target[end:start])
        end = stop
    return {
        "uid": row["uid"],
        "messages": [request, {**answer, "content": "".join(parts)}],
    }


def encode_messages(tokenizer: Any, row: dict[str, Any]) -> dict[str, Any]:
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{row.get('uid')} has no messages")
    input_ids: list[int] = []
    labels: list[int] = []
    for message in messages:
        if set(message) != {"role", "content"}:
            raise ValueError(f"{row.get('uid')} contains an invalid message")
        role = message["role"]
        content = message["content"]
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content:
            raise ValueError(f"{row.get('uid')} contains an unsupported message")
        prefix = encoded(tokenizer, f"<|im_start|>{role}\n")
        body = encoded(tokenizer, content)
        suffix = encoded(tokenizer, "<|im_end|>\n")
        input_ids.extend(prefix + body + suffix)
        if role == "assistant":
            labels.extend([-100] * len(prefix) + body + suffix)
        else:
            labels.extend([-100] * (len(prefix) + len(body) + len(suffix)))
    if not any(label != -100 for label in labels):
        raise ValueError(f"{row.get('uid')} has no assistant loss tokens")
    return {"uid": str(row["uid"]), "input_ids": input_ids, "labels": labels}


def encode_document(tokenizer: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Encode a plain continued-pre-training document with loss on every token."""

    uid = row.get("uid") or row.get("id")
    text = row.get("text") or row.get("content")
    if not isinstance(uid, str) or not uid:
        raise ValueError("Plain document lacks a stable id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{uid} has no document text")
    input_ids = encoded(tokenizer, text)
    if not input_ids:
        raise ValueError(f"{uid} encodes to no tokens")
    return {"uid": uid, "input_ids": input_ids, "labels": list(input_ids)}


def shuffled_rows(path: Path, rng: random.Random) -> Iterator[dict[str, Any]]:
    """Shuffle records without loading the corpus into memory."""
    offsets = array("Q")
    with path.open("rb") as handle:
        offset = 0
        for line in handle:
            if not line.isspace():
                offsets.append(offset)
            offset += len(line)
        rng.shuffle(offsets)
        for offset in offsets:
            handle.seek(offset)
            try:
                row = json.loads(handle.readline())
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Invalid JSON at {path} byte {offset}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected an object at {path} byte {offset}")
            yield row


def source_documents(
    tokenizer: Any,
    source: dict[str, Any],
    rejected: JsonlAppender,
    rng: random.Random | None = None,
) -> Iterator[dict[str, Any]]:
    path = Path(source["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    content = source["content"]
    if content == "context_only" and DATA_KIND != "cpt":
        raise ValueError("The context-only ablation requires CPT")
    if content not in {"messages", "text", "context_only"}:
        raise ValueError(f"Unknown source content kind {content!r} for {path}")
    budget = source["token_budget"]
    if budget is not None and budget <= 0:
        raise ValueError(f"Token budget for {path} must be a positive count or null")
    label = path.stem
    used = 0
    # Sample without replacement by document before applying the source
    # budget. Unbudgeted sources can stream directly in their original order.
    rows = read_jsonl(path) if budget is None else shuffled_rows(
        path, rng if rng is not None else random.Random(SEED)
    )
    for row in rows:
        try:
            if content == "text":
                document = encode_document(tokenizer, row)
            elif DATA_KIND == "cpt":
                document = encode_trajectory(tokenizer, context_only(row) if content == "context_only" else row)
            else:
                document = encode_messages(tokenizer, row)
            document["uid"] = f"{label}:{document['uid']}"
            if len(document["input_ids"]) > MAX_SEQUENCE_LENGTH:
                if DATA_KIND == "cpt":
                    document["input_ids"] = document["input_ids"][:MAX_SEQUENCE_LENGTH]
                    document["labels"] = document["labels"][:MAX_SEQUENCE_LENGTH]
                    if not any(label_id != -100 for label_id in document["labels"]):
                        raise ValueError("right truncation removed all loss tokens")
                else:
                    rejected.append(
                        {
                            "uid": document["uid"],
                            "reason": "sft_example_exceeds_65536_tokens",
                            "sequence_length": len(document["input_ids"]),
                        }
                    )
                    continue
            used += len(document["input_ids"])
            yield document
            if budget is not None and used >= budget:
                return
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({"uid": f"{label}:{row.get('uid') or row.get('id') or ''}", "reason": str(exc)})
    if budget is not None and used < budget:
        raise ValueError(
            f"{path} supplied {used} tokens, below its declared budget of {budget}"
        )


def tokenized_documents(tokenizer: Any) -> Iterator[dict[str, Any]]:
    rejected = JsonlAppender(REJECTED_JSONL)
    if not INPUT_SOURCES:
        raise ValueError("INPUT_SOURCES is empty")
    rng = random.Random(SEED)
    for source in INPUT_SOURCES:
        yield from source_documents(tokenizer, source, rejected, rng)


def shuffle_digest(uid: str) -> bytes:
    return hashlib.sha256(f"{SEED}:{uid}".encode()).digest()


def build_shuffle_buckets(
    tokenizer: Any,
) -> tuple[list[Path], dict[str, int]]:
    if LOCAL_WORK_DIR.exists():
        raise FileExistsError(
            f"Refusing to reuse shuffle workspace {LOCAL_WORK_DIR}; remove it after checking the prior run"
        )
    LOCAL_WORK_DIR.mkdir(parents=True)
    paths = [LOCAL_WORK_DIR / f"bucket-{index:03d}.bin" for index in range(SHUFFLE_BUCKETS)]
    handles = [path.open("wb") for path in paths]
    metadata = {"documents": 0, "unpacked_tokens": 0, "loss_tokens": 0}
    try:
        for document in tokenized_documents(tokenizer):
            digest = shuffle_digest(document["uid"])
            payload = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode()
            handle = handles[digest[0]]
            handle.write(digest)
            handle.write(struct.pack(">Q", len(payload)))
            handle.write(payload)
            metadata["documents"] += 1
            metadata["unpacked_tokens"] += len(document["input_ids"])
            metadata["loss_tokens"] += sum(label != -100 for label in document["labels"])
    finally:
        for handle in handles:
            handle.close()
    return paths, metadata


def shuffled_documents(paths: list[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        records: list[tuple[bytes, int, int]] = []
        with path.open("rb") as handle:
            while True:
                digest = handle.read(32)
                if not digest:
                    break
                if len(digest) != 32:
                    raise ValueError(f"Truncated shuffle digest in {path}")
                size_bytes = handle.read(8)
                if len(size_bytes) != 8:
                    raise ValueError(f"Truncated shuffle length in {path}")
                size = struct.unpack(">Q", size_bytes)[0]
                offset = handle.tell()
                records.append((digest, offset, size))
                handle.seek(size, 1)
        records.sort(key=lambda item: item[0])
        with path.open("rb") as handle:
            for _, offset, size in records:
                handle.seek(offset)
                payload = handle.read(size)
                if len(payload) != size:
                    raise ValueError(f"Truncated shuffle payload in {path}")
                value = json.loads(payload)
                if not isinstance(value, dict):
                    raise TypeError(f"Invalid shuffle payload in {path}")
                yield value


def pack_documents(
    documents: Iterable[dict[str, Any]], pad_token_id: int
) -> Iterable[dict[str, Any]]:
    current: list[dict[str, Any]] = []
    current_length = 0

    def emit(parts: list[dict[str, Any]]) -> dict[str, Any]:
        ids: list[int] = []
        labels: list[int] = []
        segments: list[int] = []
        positions: list[int] = []
        source_uids: list[str] = []
        for segment_id, part in enumerate(parts, 1):
            length = len(part["input_ids"])
            ids.extend(part["input_ids"])
            labels.extend(part["labels"])
            segments.extend([segment_id] * length)
            positions.extend(range(length))
            source_uids.append(part["uid"])
        padding = MAX_SEQUENCE_LENGTH - len(ids)
        ids.extend([pad_token_id] * padding)
        labels.extend([-100] * padding)
        segments.extend([0] * padding)
        positions.extend([0] * padding)
        attention = [1] * (MAX_SEQUENCE_LENGTH - padding) + [0] * padding
        return {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": attention,
            "segment_ids": segments,
            "position_ids": positions,
            "source_uids": source_uids,
        }

    for document in documents:
        length = len(document["input_ids"])
        if current and current_length + length > MAX_SEQUENCE_LENGTH:
            yield emit(current)
            current = []
            current_length = 0
        current.append(document)
        current_length += length
    if current:
        yield emit(current)


def run() -> None:
    from datasets import Dataset, Features, Sequence, Value
    from transformers import AutoTokenizer

    if DATA_KIND not in {"cpt", "sft"}:
        raise ValueError(f"Unknown DATA_KIND={DATA_KIND!r}")
    for source in INPUT_SOURCES:
        if set(source) != {"path", "content", "token_budget"}:
            raise ValueError(f"Unexpected source specification: {source}")
        if not Path(source["path"]).is_file():
            raise FileNotFoundError(source["path"])
    if OUTPUT_DATASET.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset {OUTPUT_DATASET}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=False)
    for token in (("<|im_start|>", "<|im_end|>") if DATA_KIND == "sft" else ()):
        token_ids = encoded(tokenizer, token)
        if len(token_ids) != 1:
            raise ValueError(f"Tokenizer does not encode {token} as one control token: {token_ids}")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer has no pad_token_id")

    bucket_paths, preparation = build_shuffle_buckets(tokenizer)
    if preparation["documents"] == 0:
        raise ValueError("No valid training documents remain after tokenization")
    features = Features(
        {
            "input_ids": Sequence(Value("int32"), length=MAX_SEQUENCE_LENGTH),
            "labels": Sequence(Value("int32"), length=MAX_SEQUENCE_LENGTH),
            "attention_mask": Sequence(Value("int8"), length=MAX_SEQUENCE_LENGTH),
            "segment_ids": Sequence(Value("int32"), length=MAX_SEQUENCE_LENGTH),
            "position_ids": Sequence(Value("int32"), length=MAX_SEQUENCE_LENGTH),
            "source_uids": Sequence(Value("string")),
        }
    )
    dataset = Dataset.from_generator(
        lambda: pack_documents(shuffled_documents(bucket_paths), tokenizer.pad_token_id),
        features=features,
    )
    OUTPUT_DATASET.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(OUTPUT_DATASET))
    metadata = {
        "data_kind": DATA_KIND,
        "documents": preparation["documents"],
        "packed_rows": len(dataset),
        "unpacked_tokens": preparation["unpacked_tokens"],
        "loss_tokens": preparation["loss_tokens"],
        "packed_length": MAX_SEQUENCE_LENGTH,
        "segment_ids": True,
        "position_ids_reset_per_document": True,
        # This flag governs request masking on paired records. Plain text
        # still receives full loss in a mixed corpus.
        "assistant_only_loss": any(source["content"] in {"messages", "context_only"} for source in INPUT_SOURCES),
        "sources": [
            {
                "path": str(source["path"]),
                "content": source["content"],
                "token_budget": source["token_budget"],
            }
            for source in INPUT_SOURCES
        ],
        "seed": SEED,
        "tokenizer": TOKENIZER_PATH,
    }
    (OUTPUT_DATASET / "preparation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.rmtree(LOCAL_WORK_DIR)


if __name__ == "__main__":
    run_logged(Path("logs/prepare_training_data.log"), "prepare_training_data", run)
