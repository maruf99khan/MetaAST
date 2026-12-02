"""Variant registry. Each entry: kwargs for MetaAST (aux heads, conditioning type).

Other model families register here with their own builder (e.g. the CNN-MFCC baseline as
"cnn_mfcc", PaSST/EfficientAT wrappers in week 2).
"""
from .backbone import DEFAULT_CKPT, ASTBackbone, build_ast
from .metaast import AuxHeads, MetaAST

VARIANTS: dict[str, dict] = {
    "ast": {"aux": False, "cond": "none"},     # audio-only AST
    "m1": {"aux": True, "cond": "none"},       # + auxiliary supervision (RQ3)
    "m2": {"aux": False, "cond": "xattn"},     # + gated field-token cross-attention (RQ4)
    "film": {"aux": False, "cond": "film"},    # RQ4 comparison
    "late": {"aux": False, "cond": "late"},    # RQ4 comparison
    "m1m2": {"aux": True, "cond": "xattn"},    # best-of-both check
}

__all__ = ["VARIANTS", "MetaAST", "AuxHeads", "ASTBackbone", "build_ast", "DEFAULT_CKPT"]
