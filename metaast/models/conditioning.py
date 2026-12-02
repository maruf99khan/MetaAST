"""Context encoders and conditioning mechanisms (proposal 5.4, 5.5).

FieldTokens   one 128-d token per Class C field + learned field identity; learned missing token
GatedXAttn    M2: [CLS]/dist query the field tokens; z_q += tanh(alpha) * MHA(LN(z_q), M W_K, M W_V)
FiLM          same layers, zero-init gamma/beta from the mean field token, applied to all tokens
LateFusion    pooled AST embedding concatenated with a context MLP
"""
from __future__ import annotations

import math

import torch
from torch import nn

CTX_DIM = 128


class FieldTokens(nn.Module):
    def __init__(self, kinds: list[str], n_levels: list[int], d: int = CTX_DIM, field_drop: float = 0.2):
        super().__init__()
        self.kinds = list(kinds)
        self.field_drop = field_drop
        enc = []
        for kind, nl in zip(kinds, n_levels):
            if kind == "cat":
                enc.append(nn.Embedding(nl, d))
            elif kind == "cyclic":
                enc.append(nn.Linear(2, d))
            else:
                enc.append(nn.Linear(1, d))
        self.enc = nn.ModuleList(enc)
        self.field_id = nn.Parameter(torch.randn(len(kinds), d) * 0.02)
        self.missing = nn.Parameter(torch.randn(len(kinds), d) * 0.02)
        self.norm = nn.LayerNorm(d)

    @property
    def n_fields(self) -> int:
        return len(self.kinds)

    def forward(self, val: torch.Tensor, miss: torch.Tensor, force_missing: float = 0.0) -> torch.Tensor:
        """val, miss: (B, F) -> tokens (B, F, d). force_missing sets that share of fields missing
        (robustness evaluation with 0 / 50 / 100 % missing)."""
        toks = []
        for j, (kind, enc) in enumerate(zip(self.kinds, self.enc)):
            v = val[:, j]
            if kind == "cat":
                t = enc(v.long())
            elif kind == "cyclic":
                a = 2 * math.pi * v
                t = enc(torch.stack([torch.sin(a), torch.cos(a)], -1))
            else:
                t = enc(v.unsqueeze(-1))
            toks.append(t)
        m = torch.stack(toks, 1)  # (B, F, d)
        drop = miss.bool()
        if self.training and self.field_drop > 0:
            drop = drop | (torch.rand_like(val) < self.field_drop)
        if force_missing > 0:
            drop = drop | (torch.rand_like(val) < force_missing)
        m = torch.where(drop.unsqueeze(-1), self.missing.unsqueeze(0).expand_as(m), m)
        return self.norm(m + self.field_id.unsqueeze(0))


class GatedXAttn(nn.Module):
    def __init__(self, dim: int, d_ctx: int = CTX_DIM, heads: int = 8, gate: bool = True, all_tokens: bool = False):
        super().__init__()
        heads = heads if dim % heads == 0 else 1
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, kdim=d_ctx, vdim=d_ctx, batch_first=True)
        self.use_gate = gate
        self.alpha = nn.Parameter(torch.zeros(1))  # tanh(0) = 0: starts exactly as pretrained AST
        self.all_tokens = all_tokens
        self.last_attn: torch.Tensor | None = None

    def gate(self) -> torch.Tensor:
        return torch.tanh(self.alpha) if self.use_gate else torch.ones_like(self.alpha)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        n_q = h.shape[1] if self.all_tokens else 2
        q = h[:, :n_q]
        out, w = self.attn(self.ln(q), m, m, need_weights=True)
        self.last_attn = w.detach()  # (B, n_q, F): per-field attention weights for the paper figure
        q = q + self.gate() * out
        return torch.cat([q, h[:, n_q:]], 1)


class FiLM(nn.Module):
    def __init__(self, dim: int, d_ctx: int = CTX_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_ctx, d_ctx), nn.GELU(), nn.Linear(d_ctx, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)  # identity at initialisation

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(m.mean(1)).unsqueeze(1).chunk(2, -1)
        return h * (1 + gamma) + beta


class LateFusion(nn.Module):
    def __init__(self, d_ctx: int = CTX_DIM, out: int = CTX_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_ctx, out), nn.GELU(), nn.Linear(out, out))

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m.mean(1))
