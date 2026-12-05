"""Tests for the opt-in modern architecture (RMSNorm, SwiGLU, RoPE, SDPA, tied embeddings).

CPU only, tiny dimensions, no data or checkpoint files. The legacy path must stay
byte-identical, so several tests pin the legacy state_dict layout and parameter count.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from config.post_training_config import BaseModelConfig
from src.models.attention import SDPAAttention
from src.models.mlp import SwiGLUMLP, swiglu_hidden_dim
from src.models.norm import make_norm
from src.models.rope import RotaryEmbedding
from src.models.transformer import ARCH_DEFAULTS, Transformer, arch_kwargs
from src.post_training.inference import load_model_from_ckpt
from src.post_training.utils import build_model_from_config, save_stage_ckpt

MODERN = dict(norm="rmsnorm", mlp="swiglu", pos="rope", attn="sdpa")

V, D, H, CTX, NB = 50, 32, 4, 16, 2


def make(tie: bool = False, **flags) -> Transformer:
    torch.manual_seed(0)
    return Transformer(n_head=H, n_embed=D, context_length=CTX, vocab_size=V, N_BLOCKS=NB,
                       tie_embeddings=tie, **flags)


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --- legacy path unchanged -----------------------------------------------------

def test_legacy_defaults_are_legacy():
    assert ARCH_DEFAULTS == dict(norm="layernorm", mlp="relu", pos="learned", attn="heads", tie_embeddings=False)
    cfg = BaseModelConfig()
    for k, v in ARCH_DEFAULTS.items():
        assert getattr(cfg, k) == v


def test_legacy_state_dict_keys_unchanged():
    keys = set(make().state_dict().keys())
    expected = {"token_embed.weight", "position_embed.weight", "pos_idxs", "layer_norm.weight", "layer_norm.bias",
                "lm_head.weight", "lm_head.bias"}
    for i in range(NB):
        p = f"attn_blocks.{i}."
        expected |= {p + "ln1.weight", p + "ln1.bias", p + "ln2.weight", p + "ln2.bias",
                     p + "attn.proj.weight", p + "attn.proj.bias",
                     p + "mlp.hidden.weight", p + "mlp.hidden.bias", p + "mlp.proj.weight", p + "mlp.proj.bias"}
        for h in range(H):
            q = p + f"attn.heads.{h}."
            expected |= {q + "key.weight", q + "query.weight", q + "value.weight", q + "tril"}
    assert keys == expected
    # Explicit legacy flags give the very same layout as omitting them.
    assert set(make(**ARCH_DEFAULTS_NO_TIE).state_dict().keys()) == keys


ARCH_DEFAULTS_NO_TIE = {k: v for k, v in ARCH_DEFAULTS.items() if k != "tie_embeddings"}


def test_baseline_param_count_legacy():
    m = Transformer(n_head=8, n_embed=320, context_length=512, vocab_size=8192, N_BLOCKS=6)
    assert n_params(m) == 12_807_552


def test_baseline_dims_modern_param_counts(capsys):
    counts = {}
    for nb in (6, 8):
        m = Transformer(n_head=8, n_embed=320, context_length=512, vocab_size=8192, N_BLOCKS=nb,
                        tie_embeddings=True, **MODERN)
        counts[nb] = n_params(m)
    with capsys.disabled():
        print(f"\nmodern tied params: 6 blocks={counts[6]:,} 8 blocks={counts[8]:,}")
    # Per block: qkv 3*d*d + proj d*d + swiglu 3*d*896 + 2 RMSNorm weights; plus tied embedding + final norm.
    d, hid = 320, 896
    per_block = 4 * d * d + 3 * d * hid + 2 * d
    assert counts[6] == 8192 * d + 6 * per_block + d
    assert counts[8] == 8192 * d + 8 * per_block + d


# --- modern forward / modules --------------------------------------------------

def test_modern_state_dict_has_no_legacy_params():
    keys = set(make(**MODERN).state_dict().keys())
    assert "position_embed.weight" not in keys
    assert "lm_head.bias" not in keys
    assert not any(".heads." in k for k in keys)
    assert "attn_blocks.0.attn.qkv.weight" in keys
    assert "attn_blocks.0.attn.qkv.bias" not in keys
    assert "layer_norm.bias" not in keys and "attn_blocks.0.ln1.bias" not in keys


def test_modern_forward_shapes_and_loss():
    m = make(tie=True, **MODERN)
    idx = torch.randint(0, V, (3, 10))
    logits, loss = m(idx, targets=idx)
    assert logits.shape == (3, 10, V)
    assert loss is not None and torch.isfinite(loss)
    hidden = m.forward_hidden(idx)
    assert hidden.shape == (3, 10, D)
    # forward_embedding feeds each block's MLP hidden output to the next block (legacy
    # semantics), so it is only well defined for a single block.
    one = Transformer(n_head=H, n_embed=D, context_length=CTX, vocab_size=V, N_BLOCKS=1, **MODERN)
    x, res = one.forward_embedding(idx)
    assert res.shape == (3, 10, D) and x.shape[-1] == swiglu_hidden_dim(D)


def test_modern_causality():
    m = make(tie=True, **MODERN).eval()
    a = torch.randint(0, V, (2, 12))
    b = a.clone()
    b[:, 7] = (b[:, 7] + 1) % V
    with torch.no_grad():
        la, _ = m(a)
        lb, _ = m(b)
    torch.testing.assert_close(la[:, :7], lb[:, :7], atol=1e-6, rtol=0)
    assert not torch.allclose(la[:, 7:], lb[:, 7:])


def test_modern_generate_and_grad_checkpointing():
    m = make(tie=True, **MODERN)
    out = m.generate(torch.randint(0, V, (1, 3)), max_new_tokens=CTX + 4)  # exceeds ctx: window is cropped
    assert out.shape == (1, 3 + CTX + 4)
    idx = torch.randint(0, V, (2, 8))
    m.train()
    m.zero_grad()
    m(idx, idx)[1].backward()
    g_plain = m.token_embed.weight.grad.clone()
    m.gradient_checkpointing = True
    m.zero_grad()
    m(idx, idx)[1].backward()
    torch.testing.assert_close(m.token_embed.weight.grad, g_plain, atol=1e-6, rtol=1e-5)


def test_sdpa_matches_manual_reference():
    torch.manual_seed(1)
    attn = SDPAAttention(H, D, CTX, rope=True).eval()
    x = torch.randn(2, 9, D)
    B, T, C = x.shape
    hd = D // H
    q, k, v = attn.qkv(x).split(D, dim=-1)
    q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))
    q, k = attn.rope(q), attn.rope(k)
    scores = q @ k.transpose(-2, -1) / math.sqrt(hd)
    scores = scores.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
    ref = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, C)
    ref = attn.proj(ref)
    torch.testing.assert_close(attn(x), ref, atol=1e-5, rtol=1e-5)


def test_sdpa_without_rope_matches_manual_reference():
    torch.manual_seed(2)
    attn = SDPAAttention(H, D, CTX, rope=False).eval()
    assert attn.rope is None
    x = torch.randn(1, 7, D)
    B, T, C = x.shape
    hd = D // H
    q, k, v = attn.qkv(x).split(D, dim=-1)
    q, k, v = (t.view(B, T, H, hd).transpose(1, 2) for t in (q, k, v))
    scores = (q @ k.transpose(-2, -1) / math.sqrt(hd)).masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
    ref = attn.proj((F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, T, C))
    torch.testing.assert_close(attn(x), ref, atol=1e-5, rtol=1e-5)


# --- RoPE ----------------------------------------------------------------------

def test_rope_preserves_norm():
    rope = RotaryEmbedding(head_dim=8, max_len=CTX)
    x = torch.randn(2, H, CTX, 8)
    y = rope(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)
    # Position 0 is the identity rotation.
    torch.testing.assert_close(y[:, :, 0], x[:, :, 0])


def test_rope_scores_depend_only_on_relative_offset():
    hd, T = 8, 12
    rope = RotaryEmbedding(head_dim=hd, max_len=T)
    q = torch.randn(1, 1, 1, hd).expand(1, 1, T, hd).contiguous()
    k = torch.randn(1, 1, 1, hd).expand(1, 1, T, hd).contiguous()
    s = (rope(q) @ rope(k).transpose(-2, -1))[0, 0]
    for off in range(-3, 4):
        diag = torch.diagonal(s, offset=off)
        torch.testing.assert_close(diag, diag[0].expand_as(diag), atol=1e-5, rtol=1e-5)
    # ...and the offset matters: different offsets give different scores.
    assert not torch.allclose(s[5, 5], s[5, 2])


def test_rope_requires_even_head_dim():
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=7, max_len=4)
    with pytest.raises(ValueError):
        Transformer(n_head=4, n_embed=28, context_length=8, vocab_size=10, N_BLOCKS=1, **MODERN)  # head_dim 7


def test_rope_requires_sdpa_attention():
    with pytest.raises(ValueError):
        Transformer(n_head=H, n_embed=D, context_length=CTX, vocab_size=V, N_BLOCKS=1, pos="rope", attn="heads")


def test_unknown_flag_values_rejected():
    for bad in (dict(norm="batchnorm"), dict(mlp="gelu"), dict(pos="alibi"), dict(attn="flash")):
        with pytest.raises(ValueError):
            Transformer(n_head=H, n_embed=D, context_length=CTX, vocab_size=V, N_BLOCKS=1, **bad)


# --- RMSNorm / SwiGLU ----------------------------------------------------------

def test_rmsnorm_numerics():
    norm = make_norm("rmsnorm", D)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(D))
    x = torch.randn(3, 5, D) * 4 + 1
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + (norm.eps or torch.finfo(x.dtype).eps)) * norm.weight
    torch.testing.assert_close(norm(x), ref, atol=1e-5, rtol=1e-5)
    assert [n for n, _ in norm.named_parameters()] == ["weight"]
    assert isinstance(make_norm("layernorm", D), torch.nn.LayerNorm)


def test_swiglu_hidden_size_rule():
    assert swiglu_hidden_dim(320) == 896          # 8/3*320 = 853.3 -> next multiple of 64
    assert swiglu_hidden_dim(384) == 1024         # exactly 1024
    assert swiglu_hidden_dim(64) == 192           # 170.67 -> 192
    for d in (32, 100, 320, 512, 1024, 4096):
        h = swiglu_hidden_dim(d)
        assert h % 64 == 0 and h >= 8 * d / 3 and h - 64 < 8 * d / 3


def test_swiglu_forward_matches_formula():
    torch.manual_seed(3)
    mlp = SwiGLUMLP(D)
    x = torch.randn(2, 5, D)
    ref = mlp.down(F.silu(mlp.gate(x)) * mlp.up(x))
    torch.testing.assert_close(mlp(x), ref)
    assert mlp.gate.out_features == swiglu_hidden_dim(D)
    assert mlp.gate.bias is None
    torch.testing.assert_close(mlp.project_embedding(mlp.forward_embedding(x)), ref)


# --- weight tying --------------------------------------------------------------

def test_weight_tying_shares_tensor_and_reduces_params():
    tied, untied = make(tie=True, **MODERN), make(tie=False, **MODERN)
    assert tied.lm_head.weight is tied.token_embed.weight
    assert tied.lm_head.weight.data_ptr() == tied.token_embed.weight.data_ptr()
    assert untied.lm_head.weight.data_ptr() != untied.token_embed.weight.data_ptr()
    assert n_params(untied) - n_params(tied) == V * D
    assert tied.lm_head.bias is None


def test_weight_tying_gradient_flows_to_shared_weight():
    m = make(tie=True, **MODERN)
    idx = torch.randint(0, V, (2, 6))
    m(idx, idx)[1].backward()
    g = m.token_embed.weight.grad
    assert g is not None and g.abs().sum() > 0
    assert m.lm_head.weight.grad is g
    # Output-side contribution reaches rows of tokens that never appear in the input.
    unused = [i for i in range(V) if i not in set(idx.flatten().tolist())]
    assert g[unused].abs().sum() > 0


def test_tied_init_is_small():
    m = make(tie=True, **MODERN)
    assert m.token_embed.weight.std() < 0.05


def test_tying_works_with_legacy_lm_head_bias():
    m = make(tie=True)  # legacy blocks + tied head (bias kept: legacy head layout)
    assert m.lm_head.weight is m.token_embed.weight


# --- cfg / checkpoint round trip -----------------------------------------------

def test_arch_kwargs_defaults_when_keys_missing():
    cfg = {"n_head": 4, "n_embed": 32}
    assert arch_kwargs(cfg) == ARCH_DEFAULTS
    assert arch_kwargs(BaseModelConfig()) == ARCH_DEFAULTS
    assert arch_kwargs({"norm": "rmsnorm"})["norm"] == "rmsnorm"
    assert arch_kwargs(BaseModelConfig(**MODERN, tie_embeddings=True))["tie_embeddings"] is True


def _tiny_cfg(**kw) -> BaseModelConfig:
    return BaseModelConfig(vocab_size=V, context_length=CTX, n_embed=D, n_head=H, n_blocks=NB,
                           device="cpu", amp_dtype=None, **kw)


def test_modern_cfg_roundtrip_through_checkpoint(tmp_path):
    cfg = _tiny_cfg(**MODERN, tie_embeddings=True)
    model = build_model_from_config(cfg)
    path = str(tmp_path / "modern.pt")
    save_stage_ckpt(path, model, None, stage="pretrain", cfg=cfg, step=1)
    loaded = load_model_from_ckpt(path, "cpu")
    assert loaded.lm_head.weight is loaded.token_embed.weight
    assert "position_embed.weight" not in loaded.state_dict()
    idx = torch.randint(0, V, (2, 8))
    model.eval()
    torch.testing.assert_close(model(idx)[0], loaded(idx)[0])


def test_checkpoint_without_arch_keys_loads_as_legacy(tmp_path):
    legacy = make().eval()
    cfg = {"vocab_size": V, "context_length": CTX, "n_embed": D, "n_head": H, "n_blocks": NB}  # no arch keys
    path = str(tmp_path / "legacy.pt")
    save_stage_ckpt(path, legacy, None, stage="pretrain", cfg=cfg, step=1)
    loaded = load_model_from_ckpt(path, "cpu")
    assert loaded.state_dict().keys() == legacy.state_dict().keys()
    idx = torch.randint(0, V, (2, 8))
    torch.testing.assert_close(legacy(idx)[0], loaded(idx)[0], atol=0, rtol=0)
    rebuilt = build_model_from_config(cfg)
    assert rebuilt.state_dict().keys() == legacy.state_dict().keys()
