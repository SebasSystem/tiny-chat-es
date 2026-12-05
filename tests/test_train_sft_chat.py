"""CPU smoke run of scripts/train_sft.py with a tiny modern model and tiny packed chat data."""

from __future__ import annotations

import json
import math
import sys

import h5py
import numpy as np
import torch

from src.models.transformer import Transformer
from src.post_training.utils import save_stage_ckpt

ARCH = {"vocab_size": 64, "context_length": 32, "n_embed": 32, "n_head": 2, "n_blocks": 1,
        "norm": "rmsnorm", "mlp": "swiglu", "pos": "rope", "attn": "sdpa", "tie_embeddings": True}


def _write_h5(path, rows, seed):
    rng = np.random.default_rng(seed)
    tokens = rng.integers(5, ARCH["vocab_size"], size=(rows, ARCH["context_length"]), dtype=np.int32)
    mask = (rng.random((rows, ARCH["context_length"])) < 0.5).astype(np.int8)
    with h5py.File(path, "w") as f:
        f.create_dataset("tokens", data=tokens)
        f.create_dataset("loss_mask", data=mask)


def test_train_sft_smoke_cpu(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    base = Transformer(n_head=2, n_embed=32, context_length=32, vocab_size=64, N_BLOCKS=1,
                       norm="rmsnorm", mlp="swiglu", pos="rope", attn="sdpa", tie_embeddings=True)
    init = tmp_path / "base.pt"
    save_stage_ckpt(str(init), base, None, stage="pretrain", cfg=ARCH, step=0)
    _write_h5(tmp_path / "train.h5", rows=20, seed=0)
    _write_h5(tmp_path / "dev.h5", rows=8, seed=1)

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "base.json").write_text(json.dumps({**ARCH, "device": "cpu", "amp_dtype": None,
                                                   "log_dir": str(tmp_path / "logs")}))
    (cfg_dir / "sft.json").write_text(json.dumps({
        "pretrained_ckpt": str(init), "data_path": str(tmp_path / "train.h5"),
        "dev_path": str(tmp_path / "dev.h5"), "out_ckpt": str(tmp_path / "sft.pt"),
        "batch_size": 4, "grad_accum": 2, "max_steps": 4, "eval_steps": 2, "warmup_steps": 1,
        "lr": 1e-3, "min_lr": 1e-4, "save_every": 1000,
    }))

    from scripts import train_sft
    monkeypatch.setattr(sys, "argv", ["train_sft.py", "--config", str(cfg_dir / "sft.json")])
    train_sft.main()

    out = capsys.readouterr().out
    assert "grad_accum=2" in out and "[eval] step 2" in out
    ck = torch.load(tmp_path / "sft.pt", map_location="cpu", weights_only=False)
    assert ck["stage"] == "sft" and ck["step"] == 4
    assert math.isfinite(ck["metrics"]["dev_loss"])
    assert ck["cfg"]["dev_path"] == str(tmp_path / "dev.h5") and ck["cfg"]["norm"] == "rmsnorm"
    # weights actually changed from the init checkpoint
    assert not torch.equal(base.state_dict()["token_embed.weight"], ck["model_state_dict"]["token_embed.weight"])
