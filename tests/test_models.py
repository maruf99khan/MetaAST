import torch

from metaast.models import VARIANTS, MetaAST, build_ast


def _model(variant, **kw):
    v = VARIANTS[variant]
    ctx = v["cond"] != "none"
    return MetaAST(build_ast(tiny=True), aux=v["aux"], cond=v["cond"],
                   ctx_kinds=["cat", "cyclic", "num"] if ctx else None,
                   ctx_levels=[3, 1, 1] if ctx else None, layers=[0, 1], **kw)


def _inputs(b=2):
    x = torch.randn(b, 512, 128)
    val = torch.tensor([[1.0, 0.25, 0.3]] * b)
    miss = torch.zeros(b, 3, dtype=torch.bool)
    return x, val, miss


def test_all_variants_forward():
    for name in VARIANTS:
        out = _model(name)(*_inputs())
        assert out["logit"].shape == (2,)
        assert ("aux" in out) == VARIANTS[name]["aux"]


def test_zero_init_conditioning_equals_plain_ast():
    """M2 (tanh(0) gate) and FiLM (zero-init) must start exactly as the audio-only model."""
    torch.manual_seed(0)
    base = _model("ast").eval()
    x, val, miss = _inputs()
    ref = base.backbone(x)
    for name in ("m2", "film"):
        m = _model(name).eval()
        m.backbone.load_state_dict(base.backbone.state_dict())
        z = m.backbone(x, {int(l): (lambda h, mod=mod: mod(h, m.ctx(val, miss)))
                           for l, mod in m.cond_mods.items()})
        torch.testing.assert_close(z, ref)


def test_position_embedding_slicing(tmp_path):
    """A 1024-frame checkpoint loads into a 512-frame model with 12 x 50 patches + 2 tokens."""
    from transformers import ASTConfig, ASTModel

    cfg = ASTConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                    max_length=1024)
    src = ASTModel(cfg)
    src.save_pretrained(tmp_path)
    dst = build_ast(str(tmp_path), max_length=512)
    pe_src = src.embeddings.position_embeddings
    pe_dst = dst.embeddings.position_embeddings
    assert pe_dst.shape[1] == 2 + 12 * 50
    torch.testing.assert_close(pe_dst[:, :2], pe_src[:, :2])
    grid = pe_src[:, 2:].reshape(1, 12, 101, -1)[:, :, :50].reshape(1, 600, -1)
    torch.testing.assert_close(pe_dst[:, 2:], grid)
    assert dst(torch.randn(1, 512, 128)).last_hidden_state.shape[1] == 602
