"""Conservative, resumable Genesis pretraining on one GB10 GPU."""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPTModel, GPT_124M, count_parameters


class ThermalSensorError(RuntimeError):
    pass


def gpu_temperature() -> float:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        value = float(result.stdout.strip())
        if not 0 < value < 150:
            raise ValueError("implausible temperature")
        return value
    except (FileNotFoundError, subprocess.SubprocessError, ValueError) as exc:
        raise ThermalSensorError("Cannot read GPU temperature from nvidia-smi") from exc


def temperature_or_none(allow_missing: bool):
    try:
        return gpu_temperature()
    except ThermalSensorError:
        if not allow_missing:
            raise
        return None


def wait_interruptibly(seconds, stop_requested):
    deadline = time.monotonic() + seconds
    while not stop_requested() and time.monotonic() < deadline:
        time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))


def thermal_guard(args, stop_requested):
    temp = temperature_or_none(args.allow_missing_temperature)
    if temp is None or temp < args.max_temp:
        return temp
    print(f"GPU {temp:.1f} C >= {args.max_temp:.1f} C; pausing until {args.resume_temp:.1f} C", flush=True)
    while temp is not None and temp >= args.resume_temp and not stop_requested():
        wait_interruptibly(args.thermal_poll_seconds, stop_requested)
        if not stop_requested():
            temp = temperature_or_none(args.allow_missing_temperature)
    return temp


class TokenBlocks:
    def __init__(self, path: Path, context: int):
        if path.stat().st_size % 2:
            raise ValueError(f"{path} is not a uint16 token file")
        self.tokens = np.memmap(path, dtype="<u2", mode="r")
        self.context = context
        self.blocks = (len(self.tokens) - 1) // context
        if self.blocks < 1:
            raise ValueError(f"{path} needs at least {context + 1} tokens")

    def batch(self, block_ids, device):
        x = np.stack([self.tokens[i * self.context:i * self.context + self.context] for i in block_ids])
        y = np.stack([self.tokens[i * self.context + 1:i * self.context + self.context + 1] for i in block_ids])
        return (torch.from_numpy(x.astype(np.int64)).to(device, non_blocking=True),
                torch.from_numpy(y.astype(np.int64)).to(device, non_blocking=True))


@lru_cache(maxsize=4)
def permutation(blocks: int, seed: int, epoch: int):
    import random
    rng = random.Random(seed + epoch)
    offset = rng.randrange(blocks)
    stride = rng.randrange(1, blocks + 1)
    while math.gcd(stride, blocks) != 1:
        stride = stride % blocks + 1
    return offset, stride


def block_index(cursor: int, blocks: int, seed: int) -> int:
    """Permute each pass over the corpus without an in-memory shuffle table."""
    epoch, position = divmod(cursor, blocks)
    offset, stride = permutation(blocks, seed, epoch)
    return (offset + position * stride) % blocks


def learning_rate(step, max_steps, warmup_steps):
    if step < warmup_steps:
        return 3e-4 * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * progress))


def autocast_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


@torch.no_grad()
def evaluate(model, data, device, batches, batch_size):
    model.eval()
    losses = []
    count = min(batches, data.blocks)
    for i in range(count):
        ids = [(i * data.blocks // count + j) % data.blocks for j in range(batch_size)]
        x, y = data.batch(ids, device)
        with autocast_context(device):
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, cfg, run_config, step, train_loss, val_loss):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save({
        "cfg": cfg,
        "run_config": run_config,
        "global_step": step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }, temp)
    os.replace(temp, path)
    print(f"Checkpoint: {path} (step {step:,})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="spark_data")
    parser.add_argument("--out", default="spark_run")
    parser.add_argument("--resume", action="store_true", help="Resume --out/latest.pt")
    parser.add_argument("--max-steps", type=int, default=366_210)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--session-minutes", type=float, default=60,
                        help="Checkpoint and exit after this many minutes; 0 disables")
    parser.add_argument("--active-seconds", type=float, default=300)
    parser.add_argument("--rest-seconds", type=float, default=120)
    parser.add_argument("--max-temp", type=float, default=75)
    parser.add_argument("--resume-temp", type=float, default=65)
    parser.add_argument("--temp-check-every", type=int, default=5)
    parser.add_argument("--thermal-poll-seconds", type=float, default=15)
    parser.add_argument("--allow-missing-temperature", action="store_true",
                        help="Explicitly bypass the temperature sensor requirement")
    args = parser.parse_args()
    if any(v < 1 for v in (args.max_steps, args.context, args.micro_batch, args.grad_accum,
                           args.cpu_threads, args.save_every, args.eval_every, args.eval_batches,
                           args.log_every, args.temp_check_every)):
        parser.error("Step, batch, context, thread and frequency values must be positive")
    if args.session_minutes < 0 or args.active_seconds <= 0 or args.rest_seconds < 0 or args.thermal_poll_seconds <= 0:
        parser.error("Invalid session, active, rest or thermal poll duration")
    if not 0 < args.resume_temp < args.max_temp < 150:
        parser.error("Require 0 < resume-temp < max-temp < 150")
    if not torch.cuda.is_available():
        parser.error("Spark training requires a CUDA-enabled PyTorch build and a visible GPU")
    if not torch.cuda.is_bf16_supported():
        parser.error("Spark training requires BF16 support")
    temperature_or_none(args.allow_missing_temperature)  # Fail before loading the model.
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir, out = Path(args.data), Path(args.out)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest.get("tokenizer") != "gpt2" or manifest.get("dtype") != "uint16-le":
        raise ValueError("Expected GPT-2 uint16-le prepared data")
    train = TokenBlocks(data_dir / "train.bin", args.context)
    val = TokenBlocks(data_dir / "val.bin", args.context)
    if len(train.tokens) != manifest["train_tokens"] or len(val.tokens) != manifest["val_tokens"]:
        raise ValueError("Prepared files do not match manifest token counts")
    cfg = {**GPT_124M, "context_length": args.context, "drop_rate": 0.0}
    run_config = {"context": args.context, "micro_batch": args.micro_batch,
                  "grad_accum": args.grad_accum, "max_steps": args.max_steps,
                  "seed": args.seed, "train_tokens": len(train.tokens),
                  "val_tokens": len(val.tokens)}
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "latest.pt"
    if checkpoint_path.exists() and not args.resume:
        parser.error(f"{checkpoint_path} exists; use --resume or a new --out directory")
    device = torch.device("cuda")
    model = GPTModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1,
                                  fused=True)
    step = 0
    last_train_loss = last_val_loss = None
    if args.resume:
        if not checkpoint_path.exists():
            parser.error(f"Missing checkpoint: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["cfg"] != cfg or state["run_config"] != run_config:
            raise ValueError("Resume requires the same model, data and optimizer-step settings")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        step = state["global_step"]
        last_train_loss, last_val_loss = state["train_loss"], state["val_loss"]
        torch.set_rng_state(state["torch_rng_state"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng_state"].cpu())
        del state
    print(f"Genesis: {count_parameters(model):,} parameters; step {step:,}/{args.max_steps:,}; "
          f"{args.micro_batch * args.grad_accum * args.context:,} tokens/update", flush=True)

    stopping = False
    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True
        print(f"Signal {signum}: checkpoint after this update", flush=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, request_stop)

    log_path = out / "metrics.csv"
    new_log = not log_path.exists()
    started = active_started = time.monotonic()
    last_saved_step = -1
    def should_stop():
        return stopping or bool(args.session_minutes and
                                time.monotonic() - started >= args.session_minutes * 60)
    model.train()
    with log_path.open("a", newline="") as file:
        writer = csv.writer(file)
        if new_log:
            writer.writerow(["step", "train_loss", "val_loss", "learning_rate", "gpu_temp_c"])
        try:
            while step < args.max_steps and not should_stop():
                if step % args.temp_check_every == 0:
                    thermal_guard(args, should_stop)
                if should_stop():
                    break
                if time.monotonic() - active_started >= args.active_seconds:
                    print(f"Scheduled rest: {args.rest_seconds:.0f}s", flush=True)
                    wait_interruptibly(args.rest_seconds, should_stop)
                    active_started = time.monotonic()
                    if should_stop():
                        break
                lr = learning_rate(step, args.max_steps, min(1000, args.max_steps // 20))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                for micro in range(args.grad_accum):
                    cursor = (step * args.grad_accum + micro) * args.micro_batch
                    ids = [block_index(cursor + j, train.blocks, args.seed)
                           for j in range(args.micro_batch)]
                    x, y = train.batch(ids, device)
                    with autocast_context(device):
                        logits = model(x)
                        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
                    (loss / args.grad_accum).backward()
                    loss_sum = loss_sum + loss.detach()
                last_train_loss = (loss_sum / args.grad_accum).item()
                if not math.isfinite(last_train_loss):
                    raise RuntimeError("Non-finite training loss; previous checkpoint remains intact")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                step += 1
                if step % args.eval_every == 0 or step == args.max_steps:
                    thermal_guard(args, should_stop)
                    if should_stop():
                        break
                    last_val_loss = evaluate(model, val, device, args.eval_batches, args.micro_batch)
                if step % args.log_every == 0 or step == args.max_steps:
                    temp = temperature_or_none(args.allow_missing_temperature)
                    writer.writerow([step, last_train_loss, last_val_loss, lr, temp])
                    file.flush()
                    print(f"step={step:,} loss={last_train_loss:.3f} val={last_val_loss} "
                          f"GPU={temp} C", flush=True)
                if step % args.save_every == 0:
                    save_checkpoint(checkpoint_path, model, optimizer, cfg, run_config,
                                    step, last_train_loss, last_val_loss)
                    last_saved_step = step
                if args.session_minutes and time.monotonic() - started >= args.session_minutes * 60:
                    print("Session limit reached; checkpointing", flush=True)
                    break
        except ThermalSensorError:
            print("Temperature sensor lost; checkpointing and stopping", flush=True)
            save_checkpoint(checkpoint_path, model, optimizer, cfg, run_config,
                            step, last_train_loss, last_val_loss)
            raise
    if step != last_saved_step:
        save_checkpoint(checkpoint_path, model, optimizer, cfg, run_config,
                        step, last_train_loss, last_val_loss)
    print("Training complete" if step == args.max_steps else "Run paused; restart with --resume")


if __name__ == "__main__":
    main()
