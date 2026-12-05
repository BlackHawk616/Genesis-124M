"""
Phase 2 — Continued Pretraining on Cosmopedia-100k + TinyStories
================================================================

Loads the WikiText-pretrained Genesis checkpoint and continues
standard next-token prediction on diverse, high-quality text:
  • Cosmopedia-100k  (~50M tokens)  — textbooks, blog posts, WikiHow
  • TinyStories      (~465M tokens) — coherent short stories (Microsoft)

Also monitors WikiText validation loss to detect catastrophic forgetting.

Usage (Colab):  Run via colab_cosmopedia.ipynb
Usage (CLI):    python finetune_cosmopedia.py --wiki_val wikitext_val.txt \\
                    --resume checkpoints/best_model.pt
"""

import os
import sys
import csv
import math
import time
import argparse
import gc
import itertools
import glob
import json
import subprocess
import signal
from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import tiktoken

# Ensure project modules are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import GPTModel, GPT_124M, count_parameters
from train import (
    save_checkpoint,
    load_checkpoint,
    get_cosine_lr,
    calc_val_loss,
    generate_sample,
    get_device,
)
from data import create_dataloader
from tokenizer import text_to_token_ids, token_ids_to_text
from clean_data import clean_wikitext


def read_mac_temperature() -> Optional[float]:
    """Return CPU temperature from osx-cpu-temp when installed."""
    try:
        result = subprocess.run(
            ["osx-cpu-temp", "-c"], capture_output=True, text=True,
            timeout=2, check=False,
        )
        value = result.stdout.strip().replace("°C", "").replace("C", "")
        return float(value)
    except (FileNotFoundError, ValueError, subprocess.SubprocessError):
        return None


def flush_mps_cache() -> None:
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def cool_down(seconds: int) -> None:
    if seconds <= 0:
        return
    flush_mps_cache()
    print(f"  [thermal pause] cooling for {seconds}s", flush=True)
    time.sleep(seconds)


# ─── Memory-Efficient Dataset ────────────────────────────────────────
#
# The original GPTDataset in data.py pre-allocates one tensor per window.
# For ~515M tokens that would need ~16GB RAM and OOM on Colab.
# This version stores a single contiguous tensor and slices on-the-fly.
# data.py is NOT modified — this class lives only here.

class EfficientGPTDataset(Dataset):
    """
    Sliding-window dataset for next-token prediction.
    Stores a single contiguous token tensor and slices on-the-fly.
    Memory: O(N) instead of O(N × context_length).
    """

    def __init__(self, token_ids: torch.Tensor, max_length: int, stride: int):
        self.token_ids = token_ids
        self.max_length = max_length
        self.stride = stride
        self.n_samples = max(0, (len(token_ids) - max_length) // stride)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.max_length
        return self.token_ids[start:end], self.token_ids[start + 1 : end + 1]


def efficient_dataloader(
    token_ids: torch.Tensor,
    batch_size: int,
    max_length: int,
    stride: int,
    shuffle: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create a DataLoader from a contiguous token tensor."""
    dataset = EfficientGPTDataset(token_ids, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
    )


class DiskTokenDataset(Dataset):
    """Sliding-window dataset backed by token shards on disk.

    Each shard is memory-mapped, so only the current batch is copied into
    RAM. The dataset can expose a slice of a virtual concatenation of shards.
    """

    def __init__(self, shards, max_length: int, stride: int, start: int = 0, end: int = None):
        self.shards = [
            (np.memmap(path, dtype=np.int32, mode="r", shape=(length,)), length)
            for path, length in shards
        ]
        self.max_length = max_length
        self.stride = stride
        self.start = start
        self.end = end if end is not None else sum(length for _, length in self.shards)
        self.n_samples = max(0, (self.end - self.start - max_length) // stride)
        self._offsets = []
        offset = 0
        for _, length in self.shards:
            self._offsets.append(offset)
            offset += length

    def __len__(self):
        return self.n_samples

    def _read(self, start: int, end: int) -> np.ndarray:
        parts = []
        for (shard, length), offset in zip(self.shards, self._offsets):
            shard_end = offset + length
            if start < shard_end and end > offset:
                left = max(start, offset) - offset
                right = min(end, shard_end) - offset
                parts.append(np.asarray(shard[left:right]))
        if len(parts) == 1:
            return parts[0].copy()
        return np.concatenate(parts)

    def __getitem__(self, idx):
        start = self.start + idx * self.stride
        input_ids = torch.from_numpy(self._read(start, start + self.max_length)).long()
        target_ids = torch.from_numpy(self._read(start + 1, start + self.max_length + 1)).long()
        return input_ids, target_ids


def disk_dataloader(shards, batch_size, max_length, stride, start=0, end=None,
                    shuffle=True, drop_last=True):
    dataset = DiskTokenDataset(shards, max_length, stride, start=start, end=end)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=0)


# ─── Data Download & Preparation ─────────────────────────────────────

def download_cosmopedia(save_path: str) -> None:
    """Download Cosmopedia-100k from HuggingFace and save as text file."""
    if os.path.exists(save_path):
        size_mb = os.path.getsize(save_path) / 1e6
        print(f"Cosmopedia already cached ({size_mb:.1f} MB): {save_path}")
        return

    from datasets import load_dataset

    print("Downloading Cosmopedia-100k from HuggingFace...")
    ds = load_dataset("HuggingFaceTB/cosmopedia-100k", split="train")

    with open(save_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            text = row["text"].strip()
            text = clean_wikitext(text)  # Clean the data
            if text:
                f.write(text + "\n<|endoftext|>\n")
            if (i + 1) % 10_000 == 0:
                print(f"  {i + 1:,}/100,000 documents written", end="\r")

    size_mb = os.path.getsize(save_path) / 1e6
    print(f"\nCosmopedia saved ({size_mb:.1f} MB): {save_path}")


def download_tinystories(save_path: str) -> None:
    """Download TinyStories from HuggingFace and save as text file."""
    if os.path.exists(save_path):
        size_mb = os.path.getsize(save_path) / 1e6
        print(f"TinyStories already cached ({size_mb:.1f} MB): {save_path}")
        return

    from datasets import load_dataset

    print("Downloading TinyStories from HuggingFace (may take 5-10 min)...")

    # Try main repo first, fall back to HF-formatted version
    try:
        ds = load_dataset("roneneldan/TinyStories", split="train")
        text_col = "text" if "text" in ds.column_names else ds.column_names[0]
    except Exception:
        print("  Falling back to skeskinen/TinyStories-hf...")
        ds = load_dataset("skeskinen/TinyStories-hf", split="train")
        text_col = "text"

    total = len(ds)
    with open(save_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            text = row[text_col].strip()
            text = clean_wikitext(text)  # Clean the data
            if text:
                f.write(text + "\n<|endoftext|>\n")
            if (i + 1) % 100_000 == 0:
                print(f"  {i + 1:,}/{total:,} stories written", end="\r")

    size_mb = os.path.getsize(save_path) / 1e6
    print(f"\nTinyStories saved ({size_mb:.1f} MB): {save_path}")


def tokenize_file(path: str, tokenizer: tiktoken.Encoding, output_dir: str,
                  prefix: str, desc: str = "", chunk_chars: int = 8_000_000):
    """
    Tokenize a text file into resumable int32 shards on Drive.
    No complete text, token list, or combined tensor is kept in RAM.
    """
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, f"{prefix}_tokens.json")
    source_size = os.path.getsize(path)
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if (manifest.get("source_size") == source_size and
                all(os.path.exists(shard["path"]) for shard in manifest["shards"])):
            print(f"{desc} tokens already cached ({manifest['token_count'] / 1e6:.1f}M)")
            return [(shard["path"], shard["length"]) for shard in manifest["shards"]]

    for old_path in glob.glob(os.path.join(output_dir, f"{prefix}_tokens_*.bin")):
        os.remove(old_path)

    print(f"Tokenizing {desc} in disk-backed chunks...", flush=True)
    shards = []
    token_count = 0
    with open(path, encoding="utf-8") as text_file:
        shard_index = 0
        while True:
            text = text_file.read(chunk_chars)
            if not text:
                break
            ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
            shard_path = os.path.join(output_dir, f"{prefix}_tokens_{shard_index:05d}.bin")
            np.asarray(ids, dtype=np.int32).tofile(shard_path)
            shards.append({"path": shard_path, "length": len(ids)})
            token_count += len(ids)
            shard_index += 1
            del text, ids
            gc.collect()
            if shard_index % 10 == 0:
                print(f"  {token_count / 1e6:.1f}M tokens", end="\r", flush=True)

    manifest = {"source_size": source_size, "token_count": token_count, "shards": shards}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)
    print(f"\n{desc}: {token_count / 1e6:.1f}M tokens cached in {len(shards)} shards")
    return [(shard["path"], shard["length"]) for shard in shards]


def prepare_data(
    save_dir: str,
    wiki_val_path: str,
    tokenizer: tiktoken.Encoding,
    batch_size: int = 4,
    context: int = 1024,
    stride: int = 512,
    val_ratio: float = 0.05,
):
    """
    Download, tokenize, and build DataLoaders for Phase 2 training.

    Returns:
        train_loader:     Cosmopedia + TinyStories training data
        val_loader:       Cosmopedia + TinyStories validation data
        wiki_val_loader:  WikiText-103 validation data (forgetting check)
    """
    os.makedirs(save_dir, exist_ok=True)

    cosmo_path = os.path.join(save_dir, "cosmopedia_100k.txt")
    tiny_path = os.path.join(save_dir, "tinystories_train.txt")

    # 1. Download datasets (cached on Drive after first run)
    download_cosmopedia(cosmo_path)
    download_tinystories(tiny_path)

    # 2. Tokenize each dataset separately into Drive-backed shards.
    print()
    cosmo_shards = tokenize_file(cosmo_path, tokenizer, save_dir, "cosmopedia", "Cosmopedia-100k")
    tiny_shards = tokenize_file(tiny_path, tokenizer, save_dir, "tinystories", "TinyStories")
    separator_path = os.path.join(save_dir, "dataset_separator.bin")
    if not os.path.exists(separator_path):
        np.asarray(
            tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}),
            dtype=np.int32,
        ).tofile(separator_path)
    separator_shards = [(separator_path, len(tokenizer.encode(
        "<|endoftext|>", allowed_special={"<|endoftext|>"}
    )))]
    all_shards = cosmo_shards + separator_shards + tiny_shards
    total = sum(length for _, length in all_shards)
    print(f"\nCombined: {total / 1e6:.1f}M tokens")

    # 3. Train / Val split (token-level), without copying token data.
    split_idx = int(total * (1 - val_ratio))
    print(
        f"Train: {split_idx / 1e6:.1f}M tokens  |  "
        f"Val: {(total - split_idx) / 1e6:.1f}M tokens"
    )

    # 4. Build loaders that read only the requested windows from mmap shards.
    train_loader = disk_dataloader(all_shards, batch_size, context, stride,
                                   start=0, end=split_idx, shuffle=True, drop_last=True)
    val_loader = disk_dataloader(all_shards, batch_size, context, stride,
                                 start=split_idx, end=total, shuffle=False, drop_last=False)

    print(
        f"Train batches: {len(train_loader):,}  |  "
        f"Val batches: {len(val_loader):,}"
    )

    # 5. WikiText validation loader (forgetting check), also disk-backed.
    wiki_val_loader = None
    if wiki_val_path and os.path.exists(wiki_val_path):
        wiki_shards = tokenize_file(wiki_val_path, tokenizer, save_dir, "wikitext_val", "WikiText validation")
        wiki_total = sum(length for _, length in wiki_shards)
        wiki_val_loader = disk_dataloader(
            wiki_shards, batch_size, context, context, end=wiki_total,
            shuffle=False, drop_last=False
        )
        print(f"WikiText val batches: {len(wiki_val_loader):,} (forgetting check ✓)")
    else:
        print("⚠  No WikiText val path — forgetting check disabled")

    return train_loader, val_loader, wiki_val_loader


# ─── Phase 2 Training Loop ───────────────────────────────────────────
#
# Identical to train_model_pro in train.py, with one addition:
# every eval step also computes WikiText validation loss to monitor
# catastrophic forgetting. Warns if WikiText val_loss rises >0.3.

def train_phase2(
    model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    wiki_val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    lr_max: float = 1e-4,
    lr_min: float = 1e-6,
    warmup_ratio: float = 0.05,
    accum_steps: int = 8,
    eval_freq: int = 500,
    eval_batches: int = 40,
    save_every: int = 500,
    checkpoint_dir: str = "checkpoints_cosmopedia",
    log_path: str = "phase2_log.csv",
    sample_prompts: list = None,
    tokenizer: tiktoken.Encoding = None,
    resume_path: str = None,
    max_temp: float = 50.0,
    thermal_check_every: int = 25,
    cooldown_seconds: int = 10,
    cooldown_every: int = 250,
    save_path: str = "manual.pt",
) -> tuple:
    """
    Phase 2 training with WikiText forgetting monitor.

    Automatic checkpointing is disabled when save_every is zero. On macOS,
    send SIGUSR1 to the process to save the current state to save_path.
    """
    if sample_prompts is None:
        sample_prompts = ["Once upon a time, there was a"]

    os.makedirs(checkpoint_dir, exist_ok=True)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(total_steps * warmup_ratio)

    # State — overridden on resume
    start_epoch = 0
    global_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    skip_steps = 0
    wiki_baseline = None  # set on first eval
    manual_save_requested = False

    def request_manual_save(signum, frame):
        nonlocal manual_save_requested
        manual_save_requested = True

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, request_manual_save)

    if resume_path and os.path.exists(resume_path):
        state = load_checkpoint(resume_path, model, optimizer, scaler, device)
        start_epoch = state["epoch"]
        global_step = state["global_step"]
        tokens_seen = state["tokens_seen"]
        best_val_loss = state["best_val_loss"]
        train_losses = state["train_losses"]
        val_losses = state["val_losses"]
        skip_steps = global_step % steps_per_epoch
        print(
            f"Resumed: epoch={start_epoch} step={global_step:,} "
            f"tokens={tokens_seen:,} best_val={best_val_loss:.4f}"
        )
    else:
        print("Starting Phase 2 training (Cosmopedia + TinyStories)")

    # CSV log (append mode for resume safety)
    log_exists = os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    log_writer = csv.writer(log_file)
    if not log_exists:
        log_writer.writerow(
            [
                "step",
                "epoch",
                "train_loss",
                "val_loss",
                "wiki_val_loss",
                "lr",
                "tokens_seen",
                "tok_per_sec",
            ]
        )

    print(f"\n{'='*60}")
    print(f"Phase 2 — Cosmopedia-100k + TinyStories")
    print(f"{'='*60}")
    print(f"Total steps : {total_steps:,}  |  Steps/epoch : {steps_per_epoch:,}")
    print(f"Warmup steps: {warmup_steps:,}  |  AMP : {use_amp}  |  Accum : {accum_steps}")
    print(f"Effective batch: {train_loader.batch_size * accum_steps}")
    print(
        f"Checkpoints → {checkpoint_dir}  "
        f"(best_model.pt + latest.pt every {save_every} steps)"
    )
    print(f"{'='*60}\n")

    optimizer.zero_grad()

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        t_epoch = time.time()
        loader_iter = iter(train_loader)

        # Skip already-trained batches on resume
        if skip_steps > 0:
            print(
                f"  Skipping {skip_steps:,} batches to resume...",
                end=" ",
                flush=True,
            )
            loader_iter = itertools.islice(loader_iter, skip_steps, None)
            print("done.")
            skip_steps = 0

        for step_in_epoch, (x, y) in enumerate(loader_iter):
            if (device.type == "mps" and thermal_check_every > 0 and
                    global_step % thermal_check_every == 0):
                temperature = read_mac_temperature()
                if temperature is not None:
                    print(f"  [thermal] CPU {temperature:.1f}C")
                    while temperature >= max_temp:
                        cool_down(cooldown_seconds)
                        temperature = read_mac_temperature()
                        if temperature is None:
                            break

            x, y = x.to(device), y.to(device)

            # Cosine LR update
            lr = get_cosine_lr(
                global_step, total_steps, lr_max, lr_min, warmup_steps
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward + backward with optional AMP
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = F.cross_entropy(
                        model(x).flatten(0, 1), y.flatten()
                    )
                scaler.scale(loss / accum_steps).backward()
            else:
                loss = F.cross_entropy(
                    model(x).flatten(0, 1), y.flatten()
                )
                (loss / accum_steps).backward()

            epoch_loss += loss.item()
            tokens_seen += x.numel()

            # Gradient step every accum_steps
            if (global_step + 1) % accum_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

            global_step += 1

            if manual_save_requested:
                save_checkpoint(
                    save_path, model, optimizer, scaler, epoch, global_step,
                    tokens_seen, best_val_loss, train_losses, val_losses,
                )
                manual_save_requested = False
                print(f"  [manual] checkpoint saved → {save_path}")

            if (device.type == "mps" and cooldown_every > 0 and
                    global_step % cooldown_every == 0):
                cool_down(cooldown_seconds)

            # ── Eval + Log + Sample ──────────────────────────────
            if global_step % eval_freq == 0:
                val_loss = calc_val_loss(
                    model, val_loader, device, eval_batches, use_amp
                )
                train_loss = epoch_loss / (step_in_epoch + 1)
                tok_sec = tokens_seen / (time.time() - t_epoch + 1e-8)

                # WikiText forgetting check
                wiki_val = -1.0
                if wiki_val_loader is not None:
                    wiki_val = calc_val_loss(
                        model, wiki_val_loader, device, eval_batches, use_amp
                    )
                    if wiki_baseline is None:
                        wiki_baseline = wiki_val
                        print(
                            f"  📊 WikiText baseline val_loss: {wiki_baseline:.4f}"
                        )
                    forget_delta = wiki_val - wiki_baseline
                    if forget_delta > 0.3:
                        print(
                            f"  ⚠️  WARNING: WikiText val_loss +{forget_delta:.3f} "
                            f"— possible catastrophic forgetting!"
                        )

                train_losses.append(train_loss)
                val_losses.append(val_loss)

                wiki_str = f"  wiki={wiki_val:.3f}" if wiki_val > 0 else ""
                print(
                    f"Ep {epoch + 1}/{num_epochs} | Step {global_step:6d} | "
                    f"train={train_loss:.3f}  val={val_loss:.3f}{wiki_str} | "
                    f"lr={lr:.2e} | {tok_sec / 1e3:.1f}K tok/s"
                )

                log_writer.writerow(
                    [
                        global_step,
                        epoch + 1,
                        f"{train_loss:.4f}",
                        f"{val_loss:.4f}",
                        f"{wiki_val:.4f}" if wiki_val > 0 else "",
                        f"{lr:.6f}",
                        tokens_seen,
                        f"{tok_sec:.0f}",
                    ]
                )
                log_file.flush()

                # Save best model only when periodic checkpointing is enabled.
                if save_every > 0 and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        os.path.join(checkpoint_dir, "best_model.pt"),
                        model,
                        optimizer,
                        scaler,
                        epoch,
                        global_step,
                        tokens_seen,
                        best_val_loss,
                        train_losses,
                        val_losses,
                    )
                    print(f"  → Best model saved (val={val_loss:.4f})")

                # Sample generation
                if tokenizer is not None:
                    for prompt in sample_prompts:
                        sample = generate_sample(
                            model, tokenizer, device, prompt
                        )
                        print(f"  Sample: {sample[:150].strip()}")

            # ── Periodic checkpoint (latest) ─────────────────────
            if save_every > 0 and global_step % save_every == 0:
                latest = os.path.join(checkpoint_dir, "latest.pt")
                save_checkpoint(
                    latest,
                    model,
                    optimizer,
                    scaler,
                    epoch,
                    global_step,
                    tokens_seen,
                    best_val_loss,
                    train_losses,
                    val_losses,
                )
                print(f"  [ckpt] Step {global_step:,} → {latest}")

        ep_min = (time.time() - t_epoch) / 60
        avg = epoch_loss / (step_in_epoch + 1)
        print(
            f"\nEpoch {epoch + 1}/{num_epochs} done — "
            f"{ep_min:.1f} min | avg_loss={avg:.3f}\n"
        )

    log_file.close()

    # Final checkpoint
    final = os.path.join(checkpoint_dir, "final.pt")
    save_checkpoint(
        final,
        model,
        optimizer,
        scaler,
        num_epochs,
        global_step,
        tokens_seen,
        best_val_loss,
        train_losses,
        val_losses,
    )
    print(f"Phase 2 complete. Best val_loss={best_val_loss:.4f} | Final: {final}")

    # Final WikiText forgetting report
    if wiki_val_loader is not None and wiki_baseline is not None:
        final_wiki = calc_val_loss(
            model, wiki_val_loader, device, eval_batches, use_amp
        )
        delta = final_wiki - wiki_baseline
        status = "✅ PRESERVED" if delta < 0.2 else "⚠️  DEGRADED"
        print(
            f"\nWikiText knowledge: {status}\n"
            f"  baseline={wiki_baseline:.3f} → final={final_wiki:.3f}  "
            f"(Δ={delta:+.3f})"
        )

    return train_losses, val_losses


# ─── CLI Entry Point ─────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase 2: Cosmopedia + TinyStories continued pretraining"
    )
    parser.add_argument(
        "--save_dir",
        default="./Dataset",
        help="Directory to cache downloaded data",
    )
    parser.add_argument(
        "--wiki_val",
        default=None,
        help="Path to WikiText validation text file (forgetting check)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint to resume from (WikiText best_model.pt or Phase 2 ckpt)",
    )
    parser.add_argument(
        "--ckpt_dir",
        default="./Model",
        help="Directory to save Phase 2 checkpoints",
    )
    parser.add_argument("--log", default="phase2_log.csv")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--lr_max", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=32)
    parser.add_argument("--phase1", default="./Model/best_model.pt",
                        help="Phase 1 .pt used for weights-only initialization")
    parser.add_argument("--max_temp", type=float, default=50.0)
    parser.add_argument("--thermal_check_every", type=int, default=25)
    parser.add_argument("--cooldown_seconds", type=int, default=10)
    parser.add_argument("--cooldown_every", type=int, default=250)
    parser.add_argument("--require_temp_sensor", action="store_true")
    parser.add_argument(
        "--save_every", type=int, default=0,
        help="Automatic checkpoint interval; 0 disables periodic saves",
    )
    parser.add_argument(
        "--save_path", default="./Model/manual.pt",
        help="Path used by the manual SIGUSR1 checkpoint",
    )
    args = parser.parse_args()

    device = get_device()
    tokenizer = tiktoken.get_encoding("gpt2")
    print(f"Device: {device}")
    if device.type == "mps" and read_mac_temperature() is None:
        message = "Install osx-cpu-temp or disable --require_temp_sensor."
        if args.require_temp_sensor:
            raise RuntimeError(f"No macOS temperature sensor detected. {message}")
        print(f"Warning: no temperature sensor detected. {message}")

    # Prepare data
    train_loader, val_loader, wiki_val_loader = prepare_data(
        save_dir=args.save_dir,
        wiki_val_path=args.wiki_val,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        context=args.context,
        stride=args.stride,
    )

    # Build model
    torch.manual_seed(42)
    model = GPTModel(GPT_124M).to(device)
    print(f"Parameters: {count_parameters(model):,}")

    if args.phase1:
        checkpoint = torch.load(args.phase1, map_location="cpu")
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        print(f"Loaded Phase 1 weights: {args.phase1}")

    # Optimizer (lighter weight decay for continued pretraining)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr_max, weight_decay=0.05
    )

    # Train
    train_phase2(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        wiki_val_loader=wiki_val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=args.epochs,
        lr_max=args.lr_max,
        lr_min=1e-6,
        accum_steps=args.accum,
        eval_freq=500,
        save_every=args.save_every,
        checkpoint_dir=args.ckpt_dir,
        log_path=args.log,
        sample_prompts=[
            "Once upon a time, there was a",
            "The history of",
            "In mathematics, a prime number is",
        ],
        tokenizer=tokenizer,
        resume_path=args.resume,
        max_temp=args.max_temp,
        thermal_check_every=args.thermal_check_every,
        cooldown_seconds=args.cooldown_seconds,
        cooldown_every=args.cooldown_every,
        save_path=args.save_path,
    )
