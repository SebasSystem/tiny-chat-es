"""Tests for config.paths and the ${DATA_ROOT} expansion in config.loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import paths
from config.loader import load_config
from config.post_training_config import SFTConfig


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(paths.ENV_VAR, raising=False)


def test_default_root_is_repo_data():
    assert paths.data_root() == paths.project_root() / "data"
    assert (paths.project_root() / "config" / "paths.py").exists()


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.data_root() == tmp_path
    assert paths.ckpt_dir() == tmp_path / "ckpts"
    assert paths.log_dir() == tmp_path / "logs"


def test_empty_env_falls_back(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, "  ")
    assert paths.data_root() == paths.project_root() / "data"


def test_token_expansion(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.resolve_path("${DATA_ROOT}/ckpts/sft.pt") == tmp_path / "ckpts" / "sft.pt"
    assert paths.expand("${DATA_ROOT}/x") == str(tmp_path / "x")
    assert paths.expand("cuda") == "cuda"


def test_relative_is_anchored_at_data_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.resolve_path("logs/a.jsonl") == tmp_path / "logs" / "a.jsonl"


def test_absolute_passthrough(tmp_path):
    p = tmp_path / "elsewhere" / "m.pt"
    assert paths.resolve_path(p) == p
    assert paths.resolve_path(str(p)) == p


def test_no_legacy_root_defaults():
    legacy = "eph" + "emeral"
    assert legacy not in str(paths.data_root())
    assert legacy not in SFTConfig().out_ckpt


def test_loader_expands_token_and_keeps_absolute(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / "root"))
    abs_path = str(tmp_path / "abs" / "sft.pt")
    cfg_file = tmp_path / "sft.json"
    cfg_file.write_text(json.dumps({"data_path": "${DATA_ROOT}/datasets/sft.h5",
                                    "out_ckpt": abs_path, "device": "cpu"}), encoding="utf-8")
    cfg = load_config(SFTConfig, str(cfg_file), base_path=str(tmp_path / "missing_base.json"))
    assert Path(cfg.data_path) == tmp_path / "root" / "datasets" / "sft.h5"
    assert cfg.out_ckpt == abs_path
    assert cfg.device == "cpu"


def test_legacy_flat_dataset_still_resolves(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_DATA_ROOT", str(tmp_path))
    (tmp_path / "sft.h5").write_bytes(b"x")
    assert Path(paths.expand("${DATA_ROOT}/datasets/sft.h5")) == tmp_path / "sft.h5"
    assert paths.resolve_path("datasets/sft.h5") == tmp_path / "sft.h5"
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets" / "sft.h5").write_bytes(b"y")
    assert Path(paths.expand("${DATA_ROOT}/datasets/sft.h5")) == tmp_path / "datasets" / "sft.h5"


def test_tokenizers_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.tokenizers_dir() == tmp_path / "tokenizers"
