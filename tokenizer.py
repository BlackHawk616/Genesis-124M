# --- Tokenizer ---
# Uses tiktoken (GPT-2 BPE) for encoding/decoding.
# The course builds a simple regex tokenizer first, then switches to tiktoken.
# We expose both but default to tiktoken for actual training.

import re
import tiktoken
import torch


# --- Simple Regex Tokenizer (from course) ---

class SimpleTokenizerV2:
    """Regex-based tokenizer with <|unk|> and <|endoftext|> support."""

    def __init__(self, vocab: dict):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list[int]:
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [
            item if item in self.str_to_int else "<|unk|>"
            for item in preprocessed
        ]
        return [self.str_to_int[token] for token in preprocessed]

    def decode(self, ids: list[int]) -> str:
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text


def build_vocab_from_text(text: str) -> dict:
    """Build a simple vocab dict from raw text."""
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    all_tokens = sorted(set(preprocessed))
    all_tokens.extend(["<|endoftext|>", "<|unk|>"])
    return {token: integer for integer, token in enumerate(all_tokens)}


# --- GPT-2 BPE Tokenizer (tiktoken) ---

def get_tokenizer(encoding: str = "gpt2") -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding)


def encode(text: str, tokenizer: tiktoken.Encoding) -> list[int]:
    return tokenizer.encode(text, allowed_special={"<|endoftext|>"})


def decode(ids: list[int], tokenizer: tiktoken.Encoding) -> str:
    return tokenizer.decode(ids)


def text_to_token_ids(text: str, tokenizer: tiktoken.Encoding) -> torch.Tensor:
    encoded = encode(text, tokenizer)
    return torch.tensor(encoded).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: tiktoken.Encoding) -> str:
    flat = token_ids.squeeze(0)
    return decode(flat.tolist(), tokenizer)
