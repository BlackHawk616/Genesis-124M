# --- Production Training Pipeline ---

import os
import csv
import math
import time
import itertools
import torch
import torch.nn.functional as F
import tiktoken

from model import GPTModel, generate_text_simple
from tokenizer import text_to_token_ids, token_ids_to_text


# --- Device ---

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- LR Schedule ---

def get_cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return lr_max * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


# --- Checkpoint ---

def save_checkpoint(
    path: str,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    epoch: int,
    global_step: int,
    tokens_seen: int,
    best_val_loss: float,
    train_losses: list,
    val_losses: list,
) -> None:
    torch.save({
        "epoch":                epoch,
        "global_step":          global_step,
        "tokens_seen":          tokens_seen,
        "best_val_loss":        best_val_loss,
        "train_losses":         train_losses,
        "val_losses":           val_losses,
        "model_state_dict":     (model.module if hasattr(model, 'module') else model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict":    scaler.state_dict() if scaler is not None else None,
    }, path)


def load_checkpoint(
    path: str,
    model: GPTModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    device: torch.device,
) -> dict:
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return {
        "epoch":         ckpt["epoch"],
        "global_step":   ckpt["global_step"],
        "tokens_seen":   ckpt["tokens_seen"],
        "best_val_loss": ckpt.get("best_val_loss", float("inf")),
        "train_losses":  ckpt.get("train_losses", []),
        "val_losses":    ckpt.get("val_losses", []),
    }


# --- Validation loss ---

def calc_val_loss(
    model: GPTModel,
    val_loader,
    device: torch.device,
    num_batches: int = 40,
    use_amp: bool = False,
) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= num_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            total += loss.item()
    model.train()
    return total / min(num_batches, len(val_loader))


# --- Sample generation (temperature + top-k) ---

def generate_sample(
    model: GPTModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    prompt: str,
    max_new: int = 60,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    model.eval()
    ctx = model.pos_emb.weight.shape[0]
    ids = text_to_token_ids(prompt, tokenizer).to(device)
    for _ in range(max_new):
        with torch.no_grad():
            logits = model(ids[:, -ctx:])[:, -1, :] / temperature
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        ids = torch.cat([ids, next_id], dim=1)
    model.train()
    return token_ids_to_text(ids, tokenizer)


# --- Production training loop ---

def train_model_pro(
    model: GPTModel,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    lr_max: float = 3e-4,
    lr_min: float = 1e-5,
    warmup_ratio: float = 0.05,
    accum_steps: int = 4,
    eval_freq: int = 500,
    eval_batches: int = 40,
    save_every: int = 500,
    checkpoint_dir: str = "checkpoints",
    log_path: str = "train_log.csv",
    sample_prompt: str = "The history of",
    tokenizer: tiktoken.Encoding = None,
    resume_path: str = None,
) -> tuple[list, list]:

    os.makedirs(checkpoint_dir, exist_ok=True)

    use_amp = (device.type == "cuda")
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None

    if use_amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    steps_per_epoch = len(train_loader)
    total_steps     = num_epochs * steps_per_epoch
    warmup_steps    = int(total_steps * warmup_ratio)

    # State — overridden on resume
    start_epoch   = 0
    global_step   = 0
    tokens_seen   = 0
    best_val_loss = float("inf")
    train_losses  = []
    val_losses    = []
    skip_steps    = 0

    if resume_path and os.path.exists(resume_path):
        state = load_checkpoint(resume_path, model, optimizer, scaler, device)
        start_epoch   = state["epoch"]
        global_step   = state["global_step"]
        tokens_seen   = state["tokens_seen"]
        best_val_loss = state["best_val_loss"]
        train_losses  = state["train_losses"]
        val_losses    = state["val_losses"]
        skip_steps    = global_step % steps_per_epoch
        print(f"Resumed: epoch={start_epoch} step={global_step:,} "
              f"tokens={tokens_seen:,} best_val={best_val_loss:.4f}")
    else:
        print("Starting fresh training run.")

    # CSV log (append so resume doesn't overwrite history)
    log_exists  = os.path.exists(log_path)
    log_file    = open(log_path, "a", newline="")
    log_writer  = csv.writer(log_file)
    if not log_exists:
        log_writer.writerow(["step", "epoch", "train_loss", "val_loss", "lr", "tokens_seen", "tok_per_sec"])

    print(f"\nTotal steps : {total_steps:,}  |  Steps/epoch : {steps_per_epoch:,}")
    print(f"Warmup steps: {warmup_steps:,}  |  AMP : {use_amp}  |  Accum : {accum_steps}")
    print(f"Effective batch: {train_loader.batch_size * accum_steps}\n")

    optimizer.zero_grad()

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0
        t_epoch    = time.time()
        loader_iter = iter(train_loader)

        # Skip already-trained batches when resuming mid-epoch
        if skip_steps > 0:
            print(f"  Skipping {skip_steps:,} batches to resume point...", end=" ", flush=True)
            loader_iter = itertools.islice(loader_iter, skip_steps, None)
            print("done.")
            skip_steps = 0

        for step_in_epoch, (x, y) in enumerate(loader_iter):
            x, y = x.to(device), y.to(device)

            # Cosine LR update every step
            lr = get_cosine_lr(global_step, total_steps, lr_max, lr_min, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Forward + backward with optional AMP
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                scaler.scale(loss / accum_steps).backward()
            else:
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                (loss / accum_steps).backward()

            epoch_loss  += loss.item()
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

            # Eval + log + sample
            if global_step % eval_freq == 0:
                val_loss   = calc_val_loss(model, val_loader, device, eval_batches, use_amp)
                train_loss = epoch_loss / (step_in_epoch + 1)
                tok_sec    = tokens_seen / (time.time() - t_epoch + 1e-8)

                train_losses.append(train_loss)
                val_losses.append(val_loss)

                print(f"Ep {epoch+1}/{num_epochs} | Step {global_step:6d} | "
                      f"train={train_loss:.3f}  val={val_loss:.3f} | "
                      f"lr={lr:.2e} | {tok_sec/1e3:.1f}K tok/s")

                log_writer.writerow([global_step, epoch + 1,
                                     f"{train_loss:.4f}", f"{val_loss:.4f}",
                                     f"{lr:.6f}", tokens_seen, f"{tok_sec:.0f}"])
                log_file.flush()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        os.path.join(checkpoint_dir, "best_model.pt"),
                        model, optimizer, scaler, epoch, global_step,
                        tokens_seen, best_val_loss, train_losses, val_losses,
                    )
                    print(f"  -> Best model saved  (val={val_loss:.4f})")

                if tokenizer is not None:
                    sample = generate_sample(model, tokenizer, device, sample_prompt)
                    print(f"  Sample: {sample[:150].strip()}")

            # Periodic checkpoint for Colab resume
            if global_step % save_every == 0:
                latest = os.path.join(checkpoint_dir, "latest.pt")
                save_checkpoint(latest, model, optimizer, scaler, epoch, global_step,
                                tokens_seen, best_val_loss, train_losses, val_losses)
                print(f"  [ckpt] Step {global_step:,} → {latest}")

        ep_min = (time.time() - t_epoch) / 60
        avg    = epoch_loss / (step_in_epoch + 1)
        print(f"\nEpoch {epoch+1}/{num_epochs} done — {ep_min:.1f} min | avg_loss={avg:.3f}\n")

    log_file.close()

    # Final checkpoint
    final = os.path.join(checkpoint_dir, "final.pt")
    save_checkpoint(final, model, optimizer, scaler, num_epochs, global_step,
                    tokens_seen, best_val_loss, train_losses, val_losses)
    print(f"Training complete. Best val_loss={best_val_loss:.4f} | Final: {final}")
    return train_losses, val_losses


# --- Legacy helpers (kept for local/notebook use) ---

def calc_loss_batch(input_batch, target_batch, model, device):
    logits = model(input_batch.to(device))
    return F.cross_entropy(logits.flatten(0, 1), target_batch.to(device).flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total, n = 0.0, 0
    for i, (x, y) in enumerate(data_loader):
        if num_batches and i >= num_batches:
            break
        total += calc_loss_batch(x, y, model, device).item()
        n += 1
    return total / max(n, 1)


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        tl = calc_loss_loader(train_loader, model, device, eval_iter)
        vl = calc_loss_loader(val_loader,   model, device, eval_iter)
    model.train()
    return tl, vl
