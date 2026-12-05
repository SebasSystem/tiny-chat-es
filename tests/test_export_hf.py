"""Tests for scripts/export_hf.py and safetensors loading in scripts/chat_cli.py (CPU only)."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from scripts.chat_cli import load_chat_model, resolve_tokenizer_path
from scripts.export_hf import export_hf, find_personal_data
from scripts.prepare_chat_pretrain_data import train_chat_tokenizer
from src.models.transformer import Transformer
from src.post_training.utils import save_stage_ckpt

CORPUS = ["Hola, ¿cómo estás? Muy bien, gracias. Para cultivar tomates, riega a diario."] * 40
ARCH = {"n_head": 2, "n_embed": 32, "context_length": 64, "n_blocks": 2, "norm": "rmsnorm", "mlp": "swiglu",
        "pos": "rope", "attn": "sdpa", "tie_embeddings": True}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A tiny random tied model saved as a .pt checkpoint (cfg includes machine paths) + its tokenizer."""
    root = tmp_path_factory.mktemp("tiny")
    tk = train_chat_tokenizer(iter(CORPUS), vocab_size=300)
    tok_path = root / "chat_bpe.json"
    tk.save(str(tok_path))
    cfg = {**ARCH, "vocab_size": tk.get_vocab_size(), "ckpt_dir": str(root / "ckpts"), "device": "cpu",
           "log_dir": "/home/someone/logs"}
    torch.manual_seed(0)
    model = Transformer(n_head=2, n_embed=32, context_length=64, vocab_size=cfg["vocab_size"], N_BLOCKS=2,
                        norm="rmsnorm", mlp="swiglu", pos="rope", attn="sdpa", tie_embeddings=True)
    ckpt = root / "tiny.pt"
    save_stage_ckpt(str(ckpt), model, None, stage="sft", cfg=cfg, step=0)
    out_dir = root / "export"
    info = export_hf(str(ckpt), str(out_dir), str(tok_path))
    return {"ckpt": ckpt, "tok": tok_path, "out": out_dir, "info": info, "cfg": cfg}


def _logits(model, vocab):
    x = (torch.arange(24) * 7 % vocab).unsqueeze(0)
    with torch.no_grad():
        return model(x)[0]


def test_export_writes_expected_files(tiny):
    names = sorted(p.name for p in tiny["out"].iterdir())
    assert names == ["README.md", "chat_bpe.json", "config.json", "model.safetensors"]


def test_safetensors_drops_tied_head_and_is_fp32(tiny):
    with safe_open(str(tiny["out"] / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
        assert f.metadata() == {"format": "pt", "tie_embeddings": "true"}
        assert all(f.get_tensor(k).dtype == torch.float32 for k in keys if f.get_tensor(k).is_floating_point())
    assert "token_embed.weight" in keys and "lm_head.weight" not in keys
    assert not any(k.startswith("module.") for k in keys)


def test_config_has_only_architecture_keys(tiny):
    cfg = json.loads((tiny["out"] / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "tiny-chat"
    for k in ("vocab_size", "context_length", "n_embed", "n_head", "n_blocks", "norm", "mlp", "pos", "attn",
              "tie_embeddings"):
        assert cfg[k] == tiny["cfg"][k]
    assert cfg["special_tokens"]["<|end|>"] == 4 and cfg["special_tokens"]["<|endoftext|>"] == 0
    assert not {"ckpt_dir", "log_dir", "device"} & set(cfg)
    strings = [v for v in cfg.values() if isinstance(v, str)]
    assert not any("/" in s or "\\" in s or ":" in s for s in strings)
    model, _ = load_chat_model(str(tiny["ckpt"]), "cpu")
    assert cfg["num_parameters"] == sum(p.numel() for p in model.parameters())


def test_roundtrip_logits_identical_from_dir_and_file(tiny):
    orig, _ = load_chat_model(str(tiny["ckpt"]), "cpu")
    ref = _logits(orig, tiny["cfg"]["vocab_size"])
    for path in (tiny["out"], tiny["out"] / "model.safetensors"):
        loaded, cfg = load_chat_model(str(path), "cpu")
        assert not loaded.training and cfg["context_length"] == 64
        assert loaded.lm_head.weight is loaded.token_embed.weight  # re-tied
        assert torch.equal(_logits(loaded, tiny["cfg"]["vocab_size"]), ref)
    assert tiny["info"]["max_abs_diff"] == 0.0


def test_pt_loading_unchanged(tiny):
    model, cfg = load_chat_model(str(tiny["ckpt"]), "cpu")
    assert cfg["ckpt_dir"] == tiny["cfg"]["ckpt_dir"]  # .pt keeps returning the checkpoint's own cfg
    assert model.lm_head.weight is model.token_embed.weight


def test_resolve_tokenizer_path(tiny):
    assert resolve_tokenizer_path(str(tiny["out"]), None) == str(tiny["out"] / "chat_bpe.json")
    assert resolve_tokenizer_path(str(tiny["out"] / "model.safetensors"), None) == str(tiny["out"] / "chat_bpe.json")
    assert resolve_tokenizer_path(str(tiny["ckpt"]), None) is None
    assert resolve_tokenizer_path(str(tiny["out"]), "x.json") == "x.json"


def test_personal_data_scan(tmp_path):
    clean = tmp_path / "clean.md"
    clean.write_text("Clone https://github.com/SomeUser/repo", encoding="utf-8")
    dirty = tmp_path / "dirty.json"
    dirty.write_text('{"p": "C:\\\\Users\\\\bob\\\\venvs\\\\llm"}', encoding="utf-8")
    assert find_personal_data([clean], ["C:\\Users", "venvs"]) == []
    hits = find_personal_data([clean, dirty], ["C:\\Users"])  # also matches the JSON-escaped form
    assert {h[0] for h in hits} == {str(dirty)}
    hits = find_personal_data([clean, dirty], ["venvs"])
    assert {h[0] for h in hits} == {str(dirty)}
