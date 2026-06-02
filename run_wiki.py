"""
Train GPT from scratch on WikiText-2 (train.txt / test.txt).
Thermal-safe for M4 MacBook Air:
  - GPT_SMALL (smaller model = less sustained heat)
  - batch_size=8
  - 10s cooling pause + MPS cache flush between epochs
  - 3 epochs (fast finish, good results)
"""

import os
import sys
import time
import torch
import tiktoken

from data import create_dataloader, load_text
from model import GPTModel, GPT_SMALL, generate_text_simple, count_parameters
from tokenizer import text_to_token_ids, token_ids_to_text
from train import (
    calc_loss_loader,
    evaluate_model,
    save_checkpoint,
    get_device,
)

# --- Config ---

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(SCRIPT_DIR, "train.txt")
TEST_PATH  = os.path.join(SCRIPT_DIR, "test.txt")
CKPT_PATH  = os.path.join(SCRIPT_DIR, "wiki_model.pt")

BATCH_SIZE     = 8
CONTEXT_LEN    = 256
STRIDE         = 128
NUM_EPOCHS     = 3
LR             = 3e-4
WEIGHT_DECAY   = 0.1
EVAL_ITER      = 20       # batches to avg for loss eval (fast)
COOLING_PAUSE  = 10       # seconds to rest between epochs


def print_section(title: str):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def train_epoch(model, train_loader, optimizer, device, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    t0 = time.time()

    for step, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

        if (step + 1) % 100 == 0:
            elapsed = time.time() - t0
            avg = total_loss / (step + 1)
            batches_left = len(train_loader) - step - 1
            eta = (elapsed / (step + 1)) * batches_left
            print(
                f"  Ep {epoch}/{total_epochs} | step {step+1}/{len(train_loader)} "
                f"| loss {avg:.3f} | ETA {eta/60:.1f}m",
                end="\r",
            )
            sys.stdout.flush()

    print()  # newline after \r
    return total_loss / len(train_loader)


def cool_down(seconds: int):
    print(f"\n  [Thermal pause] Cooling {seconds}s to protect your M4...", end="")
    sys.stdout.flush()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    time.sleep(seconds)
    print(" done.")


def generate_samples(model, tokenizer, device, prompts, max_new=60):
    model.eval()
    ctx = model.pos_emb.weight.shape[0]
    print()
    for prompt in prompts:
        ids = text_to_token_ids(prompt, tokenizer).to(device)
        with torch.no_grad():
            out = generate_text_simple(model, ids, max_new_tokens=max_new, context_size=ctx)
        text = token_ids_to_text(out, tokenizer)
        print(f"  Prompt : {prompt!r}")
        print(f"  Output : {text.strip()[:300]}")
        print()
    model.train()


def main():
    print_section("WikiText-2 GPT Training — M4 MacBook Air")

    device = get_device()
    print(f"  Device    : {device}")

    tokenizer = tiktoken.get_encoding("gpt2")

    # --- Load data ---
    print("\n  Loading WikiText-2...")
    train_text = load_text(TRAIN_PATH)
    test_text  = load_text(TEST_PATH)
    print(f"  Train chars : {len(train_text):,}  |  Test chars : {len(test_text):,}")

    train_loader = create_dataloader(
        train_text, tokenizer,
        batch_size=BATCH_SIZE, max_length=CONTEXT_LEN, stride=STRIDE,
        shuffle=True, drop_last=True,
    )
    val_loader = create_dataloader(
        test_text, tokenizer,
        batch_size=BATCH_SIZE, max_length=CONTEXT_LEN, stride=STRIDE,
        shuffle=False, drop_last=False,
    )
    print(f"  Train batches: {len(train_loader):,}  |  Val batches: {len(val_loader):,}")

    # --- Model ---
    cfg = GPT_SMALL.copy()
    cfg["context_length"] = CONTEXT_LEN

    torch.manual_seed(42)
    model = GPTModel(cfg).to(device)
    print(f"  Parameters  : {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )

    # --- Training ---
    print_section(f"Training  ({NUM_EPOCHS} epochs, batch={BATCH_SIZE})")
    total_t0 = time.time()
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        t_ep = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, NUM_EPOCHS)
        ep_min = (time.time() - t_ep) / 60

        val_loss = calc_loss_loader(val_loader, model, device, num_batches=EVAL_ITER)
        history.append((train_loss, val_loss))

        print(f"\n  Epoch {epoch}/{NUM_EPOCHS} done in {ep_min:.1f}m  "
              f"| train_loss={train_loss:.3f}  val_loss={val_loss:.3f}")

        if epoch < NUM_EPOCHS:
            cool_down(COOLING_PAUSE)

    total_min = (time.time() - total_t0) / 60
    print(f"\n  Total training time: {total_min:.1f} minutes")

    # --- Save ---
    print_section("Saving Checkpoint")
    save_checkpoint(model, optimizer, NUM_EPOCHS, CKPT_PATH)
    print(f"  Saved to: {CKPT_PATH}")

    # Final MPS flush
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    time.sleep(5)

    # --- Predictions ---
    print_section("Predictions from trained model")
    prompts = [
        "The history of the Roman Empire",
        "In mathematics, a prime number is",
        "The discovery of electricity was",
        "Scientists have found that the human brain",
        "The French Revolution began in",
    ]
    generate_samples(model, tokenizer, device, prompts, max_new=60)

    print_section("Training Loss Summary")
    print("  Epoch | Train Loss | Val Loss")
    print("  ------|------------|----------")
    for i, (tr, va) in enumerate(history, 1):
        print(f"    {i}   |   {tr:.4f}   |  {va:.4f}")
    print()


if __name__ == "__main__":
    main()
