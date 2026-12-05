"""The chat model configs resolve to the intended modern architecture, data and checkpoint paths."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from config import paths
from config.loader import load_config
from config.post_training_config import BaseModelConfig, PretrainConfig, SFTConfig
from src.post_training.utils import build_model_from_config

ROOT = paths.project_root() / "configs" / "chat"
PRETRAIN_JSON = str(ROOT / "pretrain.json")
SFT_JSON = str(ROOT / "sft.json")
ARCH_FIELDS = [f.name for f in dataclasses.fields(BaseModelConfig)
               if f.name in ("vocab_size", "context_length", "n_embed", "n_head", "n_blocks",
                             "norm", "mlp", "pos", "attn", "tie_embeddings")]


@pytest.fixture(autouse=True)
def _data_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))


def test_pretrain_config(tmp_path):
    cfg = load_config(PretrainConfig, PRETRAIN_JSON)
    assert (cfg.vocab_size, cfg.context_length, cfg.n_embed, cfg.n_head, cfg.n_blocks) == (16384, 512, 512, 8, 12)
    assert (cfg.norm, cfg.mlp, cfg.pos, cfg.attn, cfg.tie_embeddings) == ("rmsnorm", "swiglu", "rope", "sdpa", True)
    assert Path(cfg.train_path) == tmp_path / "datasets" / "chat_pretrain_train.h5"
    assert Path(cfg.dev_path) == tmp_path / "datasets" / "chat_pretrain_dev.h5"
    assert Path(cfg.out_ckpt) == tmp_path / "ckpts" / "chat_base.pt"


def test_sft_config_matches_pretrain_architecture(tmp_path):
    pre, sft = load_config(PretrainConfig, PRETRAIN_JSON), load_config(SFTConfig, SFT_JSON)
    assert {k: getattr(sft, k) for k in ARCH_FIELDS} == {k: getattr(pre, k) for k in ARCH_FIELDS}
    assert Path(sft.pretrained_ckpt) == Path(pre.out_ckpt)
    assert Path(sft.data_path) == tmp_path / "datasets" / "chat_sft_train.h5"
    assert Path(sft.dev_path) == tmp_path / "datasets" / "chat_sft_dev.h5"
    assert Path(sft.out_ckpt) == tmp_path / "ckpts" / "chat_sft.pt"
    assert sft.batch_size == 16 and sft.grad_accum == 2 and sft.max_steps > 0
    assert 1e-4 <= sft.lr <= 3e-4 and sft.save_every > sft.max_steps


def test_legacy_sft_dev_path_default_unchanged():
    assert Path(SFTConfig().dev_path).name == "sft_dev_packed.h5"


def test_param_count():
    n = sum(p.numel() for p in build_model_from_config(load_config(PretrainConfig, PRETRAIN_JSON)).parameters())
    assert 45_000_000 < n < 48_000_000, n
