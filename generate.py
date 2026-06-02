"""
Load saved model and generate text.
Supports temperature, top-k, and top-p sampling to reduce hallucination.

Usage:
    python3 generate.py --prompt "The history of Rome" --tokens 100
    python3 generate.py --prompt "In mathematics" --tokens 80 --temp 0.8 --topk 40
"""

import argparse
import torch
import tiktoken

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import GPTModel, generate_text_simple
from tokenizer import text_to_token_ids, token_ids_to_text


DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki_model.pt")


def load_model(ckpt_path: str, device: torch.device) -> GPTModel:
    ckpt = torch.load(ckpt_path, map_location=device)
    model = GPTModel(ckpt["cfg"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def generate(
    model: GPTModel,
    tokenizer: tiktoken.Encoding,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
) -> str:
    """
    Temperature  < 1.0  → more focused / conservative
    Temperature  > 1.0  → more creative / random
    top_k=1             → greedy (most likely token always, prone to loops)
    top_k=40-50         → good balance, cuts hallucination
    top_p=0.9           → nucleus sampling, keeps natural diversity
    """
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    ids = text_to_token_ids(prompt, tokenizer).to(device)

    for _ in range(max_new_tokens):
        idx_cond = ids[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # Temperature
        if temperature != 1.0:
            logits = logits / temperature

        # Top-k
        if top_k is not None and top_k > 0:
            top_k = min(top_k, logits.size(-1))
            kth_val = torch.topk(logits, top_k).values[:, -1, None]
            logits = logits.masked_fill(logits < kth_val, float("-inf"))

        # Top-p (nucleus)
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum_probs - torch.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[remove] = float("-inf")
            logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)

    return token_ids_to_text(ids, tokenizer)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",   default=DEFAULT_CKPT)
    parser.add_argument("--prompt", default="The history of the Roman Empire")
    parser.add_argument("--tokens", type=int,   default=100)
    parser.add_argument("--temp",   type=float, default=0.8)
    parser.add_argument("--topk",   type=int,   default=40)
    parser.add_argument("--topp",   type=float, default=0.95)
    args = parser.parse_args()

    device = get_device()
    print(f"Device  : {device}")
    print(f"Loading : {args.ckpt}")

    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_model(args.ckpt, device)

    cfg = torch.load(args.ckpt, map_location="cpu")["cfg"]
    print(f"Model   : emb={cfg['emb_dim']} heads={cfg['n_heads']} layers={cfg['n_layers']}")
    print(f"Prompt  : {args.prompt!r}\n")

    output = generate(
        model, tokenizer, args.prompt, device,
        max_new_tokens=args.tokens,
        temperature=args.temp,
        top_k=args.topk,
        top_p=args.topp,
    )
    print(output)
