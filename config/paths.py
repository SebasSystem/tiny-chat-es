"""
Portable filesystem locations for data, checkpoints, logs and caches (stdlib only).

Everything heavy lives under one *data root*:

    ``$LLM_DATA_ROOT`` if set, else ``<repo>/data`` (already gitignored).

Layout under the data root: ``ckpts/``, ``datasets/``, ``logs/``, ``hf_cache/`` and
``ui_jobs/`` (see the ``*_dir()`` helpers below).

Config files may reference the root portably with ``${DATA_ROOT}`` (e.g.
``"${DATA_ROOT}/ckpts/sft.pt"``); :func:`resolve_path` expands it. Relative paths are
interpreted relative to the data root (not the current directory); absolute paths pass
through unchanged, so old configs with explicit absolute paths keep working.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "LLM_DATA_ROOT"
TOKEN = "${DATA_ROOT}"


def project_root() -> Path:
    """Repository root (the parent of the ``config`` package)."""
    return Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """``$LLM_DATA_ROOT`` if set and non-empty, else ``<repo>/data``."""
    env = os.environ.get(ENV_VAR, "").strip()
    return Path(env).expanduser() if env else project_root() / "data"


def ckpt_dir() -> Path:
    return data_root() / "ckpts"


def data_dir() -> Path:
    """Prepared datasets (HDF5 / JSONL)."""
    return data_root() / "datasets"


def log_dir() -> Path:
    return data_root() / "logs"


def tokenizers_dir() -> Path:
    """Trained tokenizer files (e.g. ``chat_bpe.json``)."""
    return data_root() / "tokenizers"


def hf_cache_dir() -> Path:
    return data_root() / "hf_cache"


def job_dir() -> Path:
    return data_root() / "ui_jobs"


def has_token(value: object) -> bool:
    return isinstance(value, str) and TOKEN in value


def _legacy_fallback(path: Path) -> Path:
    """Map ``<root>/datasets/<name>`` to the old flat ``<root>/<name>`` if only that exists."""
    if path.parent == data_dir() and not path.exists() and (data_root() / path.name).exists():
        return data_root() / path.name
    return path


def resolve_path(p: str | os.PathLike) -> Path:
    """
    Expand ``${DATA_ROOT}`` and ``~``; anchor relative paths at :func:`data_root`.

    Absolute paths are returned as-is (after expansion). Datasets that only exist in the
    old flat layout (``<root>/<name>``) are still found.
    """
    s = os.fspath(p).replace(TOKEN, str(data_root()))
    path = Path(s).expanduser()
    return _legacy_fallback(path if path.is_absolute() else data_root() / path)


def expand(value: str) -> str:
    """Expand only the ``${DATA_ROOT}`` token in a string (legacy flat datasets still resolve)."""
    if not has_token(value):
        return value
    return str(_legacy_fallback(Path(os.path.normpath(value.replace(TOKEN, str(data_root()))))))
