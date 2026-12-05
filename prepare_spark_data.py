"""Stream a small, reproducible text mix into GPT-2 uint16 token files.

Run this once before training. No GPU is used. Interrupted preparations may
leave .part files; completed train.bin/val.bin and manifest.json are reusable.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


SOURCES = (
    ("fineweb", "HuggingFaceFW/fineweb-edu", "sample-10BT"),
    ("cosmopedia", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
)


def is_validation(text: str) -> bool:
    # A document stays in one split even if the source stream order changes.
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 1000 < 5


def write_source(rows, tokenizer, train_file, val_file, train_limit, val_limit):
    counts = {"train": 0, "val": 0}
    documents = 0
    for row in rows:
        text = row.get("text")
        if not isinstance(text, str) or len(text.strip()) < 100:
            continue
        split = "val" if is_validation(text) else "train"
        limit = val_limit if split == "val" else train_limit
        remaining = limit - counts[split]
        if remaining <= 0:
            if counts["train"] >= train_limit and counts["val"] >= val_limit:
                break
            continue
        ids = tokenizer.encode_ordinary(text)
        ids.append(tokenizer.eot_token)
        # Keep whole documents; quota overshoot is at most one document.
        target = val_file if split == "val" else train_file
        np.asarray(ids, dtype="<u2").tofile(target)
        counts[split] += len(ids)
        documents += 1
        if documents % 10000 == 0:
            print(f"  docs={documents:,} train={counts['train']:,} val={counts['val']:,}", flush=True)
        if counts["train"] >= train_limit and counts["val"] >= val_limit:
            break
    if counts["train"] < train_limit or counts["val"] < val_limit:
        raise RuntimeError(f"Source exhausted before requested token quotas: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="spark_data")
    parser.add_argument("--fineweb-tokens", type=int, default=2_400_000_000)
    parser.add_argument("--cosmopedia-tokens", type=int, default=600_000_000)
    parser.add_argument("--val-tokens-per-source", type=int, default=2_000_000)
    args = parser.parse_args()
    if min(args.fineweb_tokens, args.cosmopedia_tokens, args.val_tokens_per_source) < 1:
        parser.error("All token quotas must be positive")

    import tiktoken
    from datasets import load_dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("train.bin", "val.bin", "manifest.json")):
        parser.error(f"{out} already has prepared data; choose an empty --out directory")
    tokenizer = tiktoken.get_encoding("gpt2")
    limits = {"fineweb": args.fineweb_tokens, "cosmopedia": args.cosmopedia_tokens}
    counts = {}
    train_part, val_part = out / "train.bin.part", out / "val.bin.part"
    with train_part.open("wb") as train_file, val_part.open("wb") as val_file:
        for label, repo, config in SOURCES:
            print(f"Streaming {label} ({repo}/{config})", flush=True)
            rows = load_dataset(repo, config, split="train", streaming=True)
            counts[label] = write_source(
                rows, tokenizer, train_file, val_file,
                limits[label], args.val_tokens_per_source,
            )
    os.replace(train_part, out / "train.bin")
    os.replace(val_part, out / "val.bin")
    manifest = {"tokenizer": "gpt2", "dtype": "uint16-le", "sources": counts,
                "train_tokens": sum(item["train"] for item in counts.values()),
                "val_tokens": sum(item["val"] for item in counts.values())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Ready: {out} ({manifest['train_tokens']:,} train tokens)")


if __name__ == "__main__":
    main()
