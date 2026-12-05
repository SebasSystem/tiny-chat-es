"""
Export the chat checkpoint as a publish-ready Hugging Face folder.

Writes to ``--out_dir`` (default ``data/hf_export``):

* ``model.safetensors`` - fp32 weights only. With ``tie_embeddings`` the duplicate ``lm_head.weight``
  is dropped (it is the same tensor as ``token_embed.weight``; safetensors refuses shared tensors)
  and re-tied on load by :func:`scripts.chat_cli.load_chat_model`.
* ``config.json`` - architecture keys only (no paths or machine settings) + special-token ids.
* ``chat_bpe.json`` - the tokenizer.
* ``README.md`` - the model card.

After writing, the export is reloaded into a fresh model and its logits on a fixed input must equal the
original checkpoint's, and the written files are scanned for personal data (home paths, user name).

    PYTHONPATH=. python scripts/export_hf.py
    PYTHONPATH=. python scripts/chat_cli.py --ckpt data/hf_export
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
from pathlib import Path

import torch

from scripts.chat_cli import (
    EXPORT_CONFIG,
    EXPORT_TOKENIZER,
    EXPORT_WEIGHTS,
    load_chat_model,
)
from src.models.transformer import arch_kwargs
from src.post_training.chat_format import ChatTokenizer

MODEL_TYPE = "tiny-chat"
CONFIG_KEYS = ("vocab_size", "context_length", "n_embed", "n_head", "n_blocks", "norm", "mlp", "pos", "attn",
               "tie_embeddings")

MODEL_CARD = """---
language: es
license: cc-by-nc-sa-3.0
datasets:
- HuggingFaceFW/fineweb-2
- somosnlp/wikihow_es
- OpenAssistant/oasst2
tags:
- from-scratch
- chat
- spanish
- tiny
pipeline_tag: text-generation
library_name: pytorch
---

# Tiny Chat ES ({params_m:.0f}M)

A {params_m:.0f}M-parameter Spanish chat model trained **from scratch** on a single laptop GPU: general Spanish
pretraining followed by supervised fine-tuning (SFT) on multi-turn conversations. It is an educational
project that shows the whole pipeline end to end; it is not a useful assistant.

Code: [github.com/SebasSystem/tiny-chat-es](https://github.com/SebasSystem/tiny-chat-es), built on
[FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) (MIT).

## Architecture

Decoder-only transformer, {params:,} parameters (unique; input embedding and output head are tied).

| | |
|---|---|
| Layers / heads / width | {n_blocks} / {n_head} / {n_embed} |
| Context length | {context_length} tokens |
| Vocabulary | {vocab_size} (byte-level BPE, `chat_bpe.json`) |
| Normalization / MLP | {norm} / {mlp} |
| Positions / attention | {pos} / {attn} (PyTorch SDPA) |
| Tied embeddings | {tie_embeddings} |

Files: `model.safetensors` (fp32 weights; `lm_head.weight` is omitted because it is the same tensor as
`token_embed.weight`), `config.json` (architecture + special-token ids), `chat_bpe.json` (tokenizer).
This is a custom PyTorch model, not a `transformers` architecture: load it with the code repository.

## Training

| Stage | Data | Steps | Dev loss |
|---|---|---|---|
| Pretraining | FineWeb-2 `spa_Latn` slice + WikiHow ES (~229M tokens seen) | 14,000 | ~2.95 |
| SFT | oasst2 Spanish threads + templated WikiHow Q&A (loss on assistant tokens only) | 2,000 | 2.09 |

Hardware: one NVIDIA RTX 5060 Laptop GPU (8 GB), bf16. Pretraining took ~100 minutes and SFT ~15 minutes.

## Data and licenses

| Source | Used for | License |
|---|---|---|
| [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`spa_Latn`, streamed slice) | pretraining | ODC-By |
| [somosnlp/wikihow_es](https://huggingface.co/datasets/somosnlp/wikihow_es) | pretraining + SFT how-to Q&A | CC BY-NC-SA 3.0 |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Spanish threads) | SFT conversations | Apache-2.0 |

Because the training data includes WikiHow (CC BY-NC-SA 3.0), these weights are released under
**CC BY-NC-SA 3.0: non-commercial use only**, with attribution and share-alike.

## Chat format

```
<|system|>{{system}}<|end|><|user|>{{question}}<|end|><|assistant|>{{answer}}<|end|>
```

Special tokens: {special_tokens}. Generation stops at `<|end|>`.

## Intended use and limitations

Intended for learning and experimentation: studying how a small chat model is pretrained, fine-tuned and
served. At this scale the model writes fluent Spanish and follows the chat format (takes turns, stops at
the end of its turn, answers how-to questions with step lists), but its content is often wrong or
hallucinated. Do not use it as a source of facts or advice, and do not use it commercially.

## How to use

```powershell
git clone https://github.com/SebasSystem/tiny-chat-es
cd tiny-chat-es
# set up the Python environment as described in the repository README, then:
. .\\scripts\\env.ps1
hf download <your-username>/tiny-chat-es --local-dir data/hf_export
llm scripts\\chat_cli.py --ckpt data\\hf_export      # terminal chat
llm web\\server.py --ckpt data\\hf_export            # web chat at http://127.0.0.1:8000
```

## Credits

Training code adapted from [FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch)
(MIT). Data from FineWeb-2 (Hugging Face), WikiHow ES (somosnlp) and OpenAssistant oasst2.
"""


def default_personal_patterns() -> list[str]:
    """Home-directory paths, virtualenv locations and the current OS user name."""
    pats = ["C:\\Users", "/home/", "/Users/", "venvs", str(Path.home())]
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no user name available (e.g. some containers)
        user = ""
    if len(user) >= 4:  # very short names would match ordinary words
        pats.append(user)
    return [p for p in dict.fromkeys(pats) if p]


def _scan_text(path: Path) -> str:
    if path.suffix == ".safetensors":  # only the JSON header can carry text
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            return f.read(n).decode("utf-8", errors="replace")
    return path.read_text(encoding="utf-8", errors="replace")


def find_personal_data(paths, patterns) -> list[tuple[str, str]]:
    """``(file, pattern)`` for every pattern (case-sensitive, also JSON-escaped) found in ``paths``."""
    hits = []
    for path in map(Path, paths):
        text = _scan_text(path)
        for pat in patterns:
            if pat in text or pat.replace("\\", "\\\\") in text:
                hits.append((str(path), pat))
    return hits


def _model_config(cfg: dict, tok: ChatTokenizer, params: int) -> dict:
    arch = {**cfg, **arch_kwargs(cfg)}
    out = {"model_type": MODEL_TYPE}
    out.update({k: arch[k] for k in CONFIG_KEYS})
    out["tie_embeddings"] = bool(out["tie_embeddings"])
    out["special_tokens"] = {tok.tk.id_to_token(i): i for i in sorted(tok.special_ids)}
    out["num_parameters"] = params
    return out


def _fixed_logits(model, vocab_size: int) -> torch.Tensor:
    x = (torch.arange(32) * 131 % vocab_size).unsqueeze(0)
    with torch.no_grad():
        return model(x)[0].float()


def export_hf(ckpt: str, out_dir: str, tokenizer: str | None = None, config: str | None = None,
              patterns: list[str] | None = None) -> dict:
    """Write the export, verify the round trip and scan for personal data. Returns a summary dict."""
    from safetensors.torch import save_file

    model, cfg = load_chat_model(ckpt, "cpu", config)
    tok = ChatTokenizer.from_file(tokenizer)
    tied = bool(arch_kwargs(cfg)["tie_embeddings"])
    params = int(sum(p.numel() for p in model.parameters()))  # parameters() de-duplicates tied tensors

    state = {}
    for k, v in model.state_dict().items():
        k = k.removeprefix("module.")
        if tied and k == "lm_head.weight":
            continue
        v = v.detach().cpu()
        state[k] = (v.float() if v.is_floating_point() else v).contiguous().clone()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / EXPORT_WEIGHTS), metadata={"format": "pt", "tie_embeddings": str(tied).lower()})
    model_cfg = _model_config(cfg, tok, params)
    (out / EXPORT_CONFIG).write_text(json.dumps(model_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(tok_path := (tokenizer or _default_tokenizer()), out / EXPORT_TOKENIZER)
    specials = ", ".join(f"`{name}`={i}" for name, i in model_cfg["special_tokens"].items())
    card = MODEL_CARD.format(params=params, params_m=params / 1e6, special_tokens=specials,
                             **{k: model_cfg[k] for k in CONFIG_KEYS})
    (out / "README.md").write_text(card, encoding="utf-8")

    reloaded, _ = load_chat_model(str(out), "cpu")
    ref, got = _fixed_logits(model, cfg["vocab_size"]), _fixed_logits(reloaded, cfg["vocab_size"])
    diff = float((ref - got).abs().max())
    if not torch.equal(ref, got):
        raise RuntimeError(f"round-trip logits differ (max abs diff {diff})")

    files = sorted(out.iterdir())
    hits = find_personal_data(files, default_personal_patterns() if patterns is None else patterns)
    if hits:
        raise RuntimeError(f"personal data found in the export: {hits}")
    return {"out_dir": str(out), "params": params, "max_abs_diff": diff, "tokenizer": os.path.basename(tok_path),
            "files": {p.name: p.stat().st_size for p in files}}


def _default_tokenizer() -> str:
    from config.paths import tokenizers_dir

    return str(Path(tokenizers_dir()) / "chat_bpe.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=os.path.join("data", "ckpts", "chat_sft.pt"))
    p.add_argument("--out_dir", default=os.path.join("data", "hf_export"))
    p.add_argument("--tokenizer", default=None, help="default: <data>/tokenizers/chat_bpe.json")
    p.add_argument("--config", default=None, help="model config JSON if the ckpt has none (configs/chat/base.json)")
    args = p.parse_args()

    info = export_hf(args.ckpt, args.out_dir, args.tokenizer or _default_tokenizer(), args.config)
    print(f"exported {args.ckpt} -> {info['out_dir']} ({info['params']:,} params)")
    for name, size in info["files"].items():
        print(f"  {name:20s} {size / 1e6:10.2f} MB")
    print(f"round-trip logits: identical (max abs diff {info['max_abs_diff']})")
    print("personal-data scan: clean")


if __name__ == "__main__":
    main()
