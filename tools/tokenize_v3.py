"""Örneklemden 8000 byte-level BPE öğren; korpusu uint16 memmap'e çevir."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alaz import BPETokenizer


def documents(path: Path):
    buffer = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            buffer.append(line)
            if not line.strip():
                yield "".join(buffer)
                buffer.clear()
        if buffer:
            yield "".join(buffer)


def tokenize(directory: Path, vocab_size: int = 8000, sample_mb: float = 16) -> dict:
    rng = random.Random(1337)
    sample, sample_bytes = [], 0
    total_bytes = (directory / "train.txt").stat().st_size
    probability = min(1.0, sample_mb * 1_000_000 / total_bytes)
    for document in documents(directory / "train.txt"):
        if rng.random() < probability:
            sample.append(document)
            sample_bytes += len(document.encode("utf-8"))
    start = time.monotonic()
    tokenizer = BPETokenizer.from_texts(sample, vocab_size)
    if tokenizer.vocab_size != vocab_size:
        raise ValueError(f"Örneklem {vocab_size} BPE için yetersiz; sözlük {tokenizer.vocab_size}.")
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False), encoding="utf-8")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    summary["tokenizer"] = {"type": "bpe", "vocab_size": tokenizer.vocab_size,
                            "sample_bytes": sample_bytes, "normalization": "none", "byte_fallback": True}
    for split in ("train", "val"):
        count, batch = 0, []
        with (directory / f"{split}.bin").open("wb") as output:
            def write_batch():
                nonlocal count
                for encoding in tokenizer._tokenizer.encode_batch(batch, add_special_tokens=False):
                    array = np.asarray(encoding.ids, dtype="<u2")
                    array.tofile(output)
                    count += len(array)
                batch.clear()
            for document in documents(directory / f"{split}.txt"):
                batch.append(document)
                if len(batch) >= 128:
                    write_batch()
            if batch:
                write_batch()
        summary["splits"][split]["tokens"] = count
    summary["tokens"] = sum(item["tokens"] for item in summary["splits"].values())
    summary["tokenization_seconds"] = time.monotonic() - start
    (directory / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BPE: {tokenizer.vocab_size} | örneklem {sample_bytes:,} byte | token {summary['tokens']:,} | süre {summary['tokenization_seconds']:.1f} sn", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_v3"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--sample-mb", type=float, default=16)
    args = parser.parse_args()
    tokenize(args.data_dir, args.vocab_size, args.sample_mb)
