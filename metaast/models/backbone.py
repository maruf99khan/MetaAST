"""AST backbone with access to each encoder layer, so conditioning modules can be inserted.

The MIT checkpoint was trained on 1024 frames (12 x 101 patches). For 512 frames we keep the
first 50 time columns of the position embeddings (12 x 50 = 600 patches + [CLS] + distillation),
as the AST reference code does for shorter inputs.
"""
from __future__ import annotations

import copy

import torch
from torch import nn

DEFAULT_CKPT = "MIT/ast-finetuned-audioset-10-10-0.4593"


def _grid(cfg, max_length: int) -> tuple[int, int]:
    f = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
    t = (max_length - cfg.patch_size) // cfg.time_stride + 1
    return f, t


def build_ast(pretrained: str | None = DEFAULT_CKPT, max_length: int = 512, tiny: bool = False):
    from transformers import ASTConfig, ASTModel

    if tiny or not pretrained:
        cfg = ASTConfig(max_length=max_length)
        if tiny:  # random weights, CPU smoke test only
            cfg.hidden_size, cfg.num_hidden_layers = 64, 2
            cfg.num_attention_heads, cfg.intermediate_size = 2, 128
        return ASTModel(cfg)

    src = ASTModel.from_pretrained(pretrained)
    cfg = copy.deepcopy(src.config)
    cfg.max_length = max_length
    dst = ASTModel(cfg)
    sd = src.state_dict()
    key = "embeddings.position_embeddings"
    pe = sd[key]
    f_src, t_src = _grid(src.config, src.config.max_length)
    f_dst, t_dst = _grid(cfg, max_length)
    assert f_src == f_dst and t_dst <= t_src, "cannot slice position embeddings"
    d = pe.shape[-1]
    patches = pe[:, 2:].reshape(1, f_src, t_src, d)[:, :, :t_dst].reshape(1, f_dst * t_dst, d)
    sd[key] = torch.cat([pe[:, :2], patches], dim=1)
    missing, unexpected = dst.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("pooler" in k for k in missing), missing
    return dst


class ASTBackbone(nn.Module):
    """Runs AST layer by layer; `hooks[l]` (if present) modifies the hidden states after layer l."""

    def __init__(self, ast):
        super().__init__()
        self.ast = ast
        self.dim = ast.config.hidden_size
        self.n_layers = ast.config.num_hidden_layers

    @property
    def layers(self):
        """Encoder layers. transformers 5.x: ast.layers; 4.x: ast.encoder.layer."""
        return self.ast.layers if hasattr(self.ast, "layers") else self.ast.encoder.layer

    def forward(self, x: torch.Tensor, hooks: dict | None = None) -> torch.Tensor:
        """x: (B, T, F) log-mel -> pooled (B, D) = mean of [CLS] and distillation tokens."""
        h = self.ast.embeddings(x)
        for l, layer in enumerate(self.layers):
            out = layer(h)
            h = out[0] if isinstance(out, (tuple, list)) else out
            if hooks and l in hooks:
                h = hooks[l](h)
        h = self.ast.layernorm(h)
        return (h[:, 0] + h[:, 1]) / 2
