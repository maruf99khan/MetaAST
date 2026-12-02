"""AST detector with optional M1 auxiliary heads and one context-conditioning mechanism."""
from __future__ import annotations

import torch
import torch.nn.functional as Fn
from torch import nn

from ..data import ENGTYPE_CLASSES, N_ALT_BANDS
from .backbone import ASTBackbone
from .conditioning import CTX_DIM, FieldTokens, FiLM, GatedXAttn, LateFusion


class AuxHeads(nn.Module):
    """M1: engine type (3), engine count two-vs-other (1), log MTOW (1), altitude band (4)."""

    def __init__(self, dim: int):
        super().__init__()
        self.engtype = nn.Linear(dim, len(ENGTYPE_CLASSES))
        self.engnum = nn.Linear(dim, 1)
        self.mtow = nn.Linear(dim, 1)
        self.altband = nn.Linear(dim, N_ALT_BANDS)

    def forward(self, z):
        return {
            "engtype": self.engtype(z),
            "engnum": self.engnum(z).squeeze(-1),
            "mtow": self.mtow(z).squeeze(-1),
            "altband": self.altband(z),
        }

    @staticmethod
    def loss(out: dict, batch: dict) -> torch.Tensor:
        """Sum of per-target losses over aircraft segments with a valid target (ignore = -1 / NaN)."""
        total = out["engtype"].new_zeros(())
        for k in ("engtype", "altband"):
            t = batch["aux_" + k]
            if (t >= 0).any():
                total = total + Fn.cross_entropy(out[k][t >= 0], t[t >= 0])
        t = batch["aux_engnum"]
        if (t >= 0).any():
            total = total + Fn.binary_cross_entropy_with_logits(out["engnum"][t >= 0], t[t >= 0].float())
        t = batch["aux_mtow"]
        ok = ~torch.isnan(t)
        if ok.any():
            total = total + Fn.mse_loss(out["mtow"][ok], t[ok])
        return total


class MetaAST(nn.Module):
    def __init__(
        self,
        ast,
        aux: bool = False,
        cond: str = "none",  # none | xattn | film | late
        ctx_kinds: list[str] | None = None,
        ctx_levels: list[int] | None = None,
        layers: list[int] | None = None,
        gate: bool = True,
        all_tokens: bool = False,
        field_drop: float = 0.2,
    ):
        super().__init__()
        self.backbone = ASTBackbone(ast)
        d = self.backbone.dim
        self.cond = cond
        self.layers = list(layers if layers is not None else range(8, 12))
        self.layers = [l for l in self.layers if l < self.backbone.n_layers]
        self.ctx = None
        self.cond_mods = nn.ModuleDict()
        head_in = d
        if cond != "none":
            if not ctx_kinds:
                raise ValueError(f"cond={cond} needs at least one context field")
            self.ctx = FieldTokens(ctx_kinds, ctx_levels, CTX_DIM, field_drop)
            if cond == "xattn":
                for l in self.layers:
                    self.cond_mods[str(l)] = GatedXAttn(d, CTX_DIM, gate=gate, all_tokens=all_tokens)
            elif cond == "film":
                for l in self.layers:
                    self.cond_mods[str(l)] = FiLM(d, CTX_DIM)
            elif cond == "late":
                self.late = LateFusion(CTX_DIM, CTX_DIM)
                head_in = d + CTX_DIM
            else:
                raise ValueError(cond)
        self.head = nn.Linear(head_in, 1)
        self.aux = AuxHeads(d) if aux else None

    def new_parameters(self):
        """Everything except the pretrained backbone (gets the higher learning rate)."""
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def gate_values(self) -> dict[str, float]:
        return {l: float(m.gate()) for l, m in self.cond_mods.items() if isinstance(m, GatedXAttn)}

    def forward(self, x, ctx_val=None, ctx_miss=None, force_missing: float = 0.0):
        m = self.ctx(ctx_val, ctx_miss, force_missing) if self.ctx is not None else None
        hooks = None
        if self.cond in ("xattn", "film"):
            hooks = {int(l): (lambda h, mod=mod: mod(h, m)) for l, mod in self.cond_mods.items()}
        z = self.backbone(x, hooks)
        zh = torch.cat([z, self.late(m)], -1) if self.cond == "late" else z
        out = {"logit": self.head(zh).squeeze(-1)}
        if self.aux is not None:
            out["aux"] = self.aux(z)
        return out
