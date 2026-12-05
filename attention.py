# --- Attention Mechanisms ---

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Causal (masked) single-head self-attention ---

class CausalAttention(nn.Module):
    """Single-head causal self-attention with dropout."""

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout: float, qkv_bias: bool = False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        return attn_weights @ values


# --- Efficient multi-head causal self-attention ---

class MultiHeadAttention(nn.Module):
    """
    Multi-head causal self-attention.
    Splits d_out into num_heads and processes all heads in parallel
    via a single batched projection (more efficient than a head loop).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)       # (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into heads: (b, num_tokens, d_out) -> (b, num_heads, num_tokens, head_dim)
        keys    = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values  = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        if x.device.type == "cuda":
            # PyTorch selects Flash/memory-efficient attention when supported.
            context_vec = F.scaled_dot_product_attention(
                queries, keys, values,
                is_causal=True,
                dropout_p=self.dropout.p if self.training else 0.0,
            ).transpose(1, 2)
        else:
            # Preserve the original CPU/MPS path and existing checkpoint keys.
            scores = queries @ keys.transpose(2, 3)
            scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
            weights = self.dropout(torch.softmax(scores / self.head_dim ** 0.5, dim=-1))
            context_vec = (weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)
