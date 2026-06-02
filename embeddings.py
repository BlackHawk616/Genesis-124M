# --- Token and Positional Embeddings ---

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Learnable token embedding lookup table."""

    def __init__(self, vocab_size: int, emb_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)


class PositionalEmbedding(nn.Module):
    """Learnable absolute positional embeddings (GPT-style)."""

    def __init__(self, context_length: int, emb_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(context_length, emb_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_len = token_ids.shape[1]
        positions = torch.arange(seq_len, device=token_ids.device)
        return self.embedding(positions)


class InputEmbedding(nn.Module):
    """Combined token + positional embedding with dropout."""

    def __init__(self, vocab_size: int, context_length: int, emb_dim: int, drop_rate: float = 0.0):
        super().__init__()
        self.tok_emb = TokenEmbedding(vocab_size, emb_dim)
        self.pos_emb = PositionalEmbedding(context_length, emb_dim)
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        tok = self.tok_emb(token_ids)
        pos = self.pos_emb(token_ids)
        return self.dropout(tok + pos)
