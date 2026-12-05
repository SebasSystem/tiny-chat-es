"""
Interactive multi-turn chat with the Spanish chat model (custom tokenizer + ``<|end|>`` turns).

The conversation history is kept and the oldest turns are dropped when the prompt would not fit
in the context window. Generation stops at ``<|end|>``. The importable pieces
(:func:`load_chat_model`, :func:`generate_reply`, :class:`ChatSession`) are reused by the web server.

Interactive:
    PYTHONPATH=. python scripts/chat_cli.py --ckpt data/ckpts/chat_sft.pt
One-shot:
    PYTHONPATH=. python scripts/chat_cli.py --ckpt data/ckpts/chat_sft.pt --prompt "¿Cómo puedo limpiar el horno?"
Exported weights (scripts/export_hf.py):
    PYTHONPATH=. python scripts/chat_cli.py --ckpt data/hf_export
Commands inside the REPL: /reset (clear the history), /exit.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from src.models.transformer import Transformer, arch_kwargs
from src.post_training.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    ChatTokenizer,
    build_generation_prompt,
    truncate_history,
)

ARCH_KEYS = ("n_head", "n_embed", "context_length", "vocab_size", "n_blocks")


EXPORT_WEIGHTS = "model.safetensors"
EXPORT_CONFIG = "config.json"
EXPORT_TOKENIZER = "chat_bpe.json"


def _export_dir(ckpt_path: str) -> str | None:
    """The export directory for a Hugging Face export dir or ``.safetensors`` file, else ``None``."""
    if os.path.isdir(ckpt_path):
        return ckpt_path
    if ckpt_path.endswith(".safetensors"):
        return os.path.dirname(ckpt_path) or "."
    return None


def resolve_tokenizer_path(ckpt_path: str, tokenizer: str | None) -> str | None:
    """An explicit ``tokenizer`` wins; else the ``chat_bpe.json`` shipped next to an export; else ``None``."""
    if tokenizer:
        return tokenizer
    d = _export_dir(ckpt_path)
    if d is not None and os.path.isfile(os.path.join(d, EXPORT_TOKENIZER)):
        return os.path.join(d, EXPORT_TOKENIZER)
    return None


def _build_model(cfg) -> Transformer:
    return Transformer(n_head=cfg["n_head"], n_embed=cfg["n_embed"], context_length=cfg["context_length"],
                       vocab_size=cfg["vocab_size"], N_BLOCKS=cfg["n_blocks"], **arch_kwargs(cfg))


def _load_safetensors(ckpt_path: str, config_path: str | None):
    from safetensors.torch import load_file

    d = _export_dir(ckpt_path)
    weights = os.path.join(ckpt_path, EXPORT_WEIGHTS) if os.path.isdir(ckpt_path) else ckpt_path
    cfg_file = config_path or os.path.join(d, EXPORT_CONFIG)
    if not os.path.isfile(cfg_file):
        cfg_file = os.path.join("configs", "chat", "base.json")
    with open(cfg_file, encoding="utf-8") as f:
        cfg = json.load(f)
    model = _build_model(cfg)
    state = {k.removeprefix("module."): v for k, v in load_file(weights).items()}
    tied = bool(arch_kwargs(cfg)["tie_embeddings"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = {"lm_head.weight"} if tied else set()
    if unexpected or set(missing) - allowed:
        raise RuntimeError(f"{weights}: missing keys {sorted(set(missing) - allowed)}, unexpected {sorted(unexpected)}")
    if tied:
        model.lm_head.weight = model.token_embed.weight  # the export stores the shared matrix once
    return model, cfg


def load_chat_model(ckpt_path: str, device: str = "cpu", config_path: str | None = None):
    """
    Load a checkpoint saved by pretraining/SFT (``.pt``), or a Hugging Face export written by
    ``scripts/export_hf.py`` (a directory with ``config.json`` + ``model.safetensors``, or the
    ``.safetensors`` file itself). For ``.pt`` the architecture comes from the checkpoint's ``cfg``
    when it has the model keys, else from ``config_path`` (default ``configs/chat/base.json``); for an
    export it comes from ``config_path`` or the export's ``config.json``.
    Returns ``(model in eval mode, cfg dict)``.
    """
    if _export_dir(ckpt_path) is not None:
        model, cfg = _load_safetensors(ckpt_path, config_path)
        return model.to(device).eval(), cfg
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") if isinstance(ck, dict) else None
    if not isinstance(cfg, dict) or not all(k in cfg for k in ARCH_KEYS):
        with open(config_path or os.path.join("configs", "chat", "base.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    model = _build_model(cfg)
    state = ck["model_state_dict"] if "model_state_dict" in ck else ck
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.to(device).eval(), cfg


def sample_next_token(logits: torch.Tensor, context_ids, temperature: float = 0.7, top_k: int | None = None,
                      top_p: float | None = None, repetition_penalty: float = 1.0,
                      generator: torch.Generator | None = None) -> int:
    """Pick the next id from 1-D ``logits``; ``temperature <= 0`` is greedy (after the penalty)."""
    logits = logits.detach().float().cpu().clone()
    if repetition_penalty != 1.0 and len(context_ids):
        idx = torch.tensor(sorted(set(int(i) for i in context_ids)), dtype=torch.long)
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, order = torch.sort(logits, descending=True)
        cum = torch.softmax(sorted_logits, dim=-1).cumsum(-1)
        remove = cum - torch.softmax(sorted_logits, dim=-1) >= top_p  # keep the token that crosses top_p
        logits[order[remove]] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate_reply(model, tok: ChatTokenizer, messages, *, max_new_tokens: int = 256, temperature: float = 0.7,
                   top_p: float | None = 0.9, top_k: int | None = 50, repetition_penalty: float = 1.1,
                   seed: int | None = None, context_length: int | None = None, device: str | None = None) -> str:
    """
    Generate the assistant reply to ``messages`` (list of ``{"role", "content"}``, last one usually
    the user). Old turns are dropped so prompt + ``max_new_tokens`` fits ``context_length``. Stops at
    ``<|end|>`` (or any other special token). Returns the decoded reply text.
    """
    ctx = context_length or getattr(model, "context_length", None) or 512
    max_new_tokens = max(1, min(max_new_tokens, ctx // 2))
    msgs = truncate_history(tok, messages, ctx - max_new_tokens)
    prompt = build_generation_prompt(tok, msgs)[-(ctx - max_new_tokens):]
    if device is None:
        p = next(model.parameters(), None)
        device = p.device if p is not None else "cpu"
    gen = torch.Generator().manual_seed(seed) if seed is not None else None

    ids = list(prompt)
    out: list[int] = []
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        nxt = sample_next_token(logits[0, -1], out, temperature, top_k, top_p, repetition_penalty, gen)
        if nxt in tok.special_ids:
            break
        out.append(nxt)
        ids.append(nxt)
    return tok.decode(out).strip()


class ChatSession:
    """Multi-turn conversation state with history truncation (shared by the CLI and the web server)."""

    def __init__(self, model, tok: ChatTokenizer, *, context_length: int, max_new_tokens: int = 256,
                 system: str | None = DEFAULT_SYSTEM_PROMPT, **sampling):
        self.model, self.tok = model, tok
        self.context_length, self.max_new_tokens = context_length, max_new_tokens
        self.system, self.sampling = system, sampling
        self.reset()

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system}] if self.system else []

    def prompt_messages(self):
        """The (possibly truncated) history that would be sent to the model now."""
        budget = self.context_length - min(self.max_new_tokens, self.context_length // 2)
        return truncate_history(self.tok, self.messages, budget)

    def ask(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        reply = generate_reply(self.model, self.tok, self.messages, max_new_tokens=self.max_new_tokens,
                               context_length=self.context_length, **self.sampling)
        self.messages.append({"role": "assistant", "content": reply})
        return reply


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=os.path.join("data", "ckpts", "chat_sft.pt"),
                   help=".pt checkpoint, or a Hugging Face export dir / .safetensors (scripts/export_hf.py)")
    p.add_argument("--config", default=None, help="model config JSON if the ckpt has none (configs/chat/base.json)")
    p.add_argument("--tokenizer", default=None, help="default: chat_bpe.json of an export dir, else <data>/tokenizers/chat_bpe.json")
    p.add_argument("--prompt", default=None, help="one-shot question; omit for the interactive REPL")
    p.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT, help="system prompt ('' for none)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = ChatTokenizer.from_file(resolve_tokenizer_path(args.ckpt, args.tokenizer))
    model, cfg = load_chat_model(args.ckpt, args.device, args.config)
    n = sum(x.numel() for x in model.parameters())
    print(f"loaded {args.ckpt} ({n / 1e6:.1f}M params) on {args.device} | T={args.temperature} "
          f"top_p={args.top_p} top_k={args.top_k} rep={args.repetition_penalty}")
    sess = ChatSession(model, tok, context_length=cfg["context_length"], max_new_tokens=args.max_new_tokens,
                       system=args.system or None, temperature=args.temperature, top_p=args.top_p,
                       top_k=args.top_k, repetition_penalty=args.repetition_penalty, seed=args.seed)

    if args.prompt is not None:
        print(sess.ask(args.prompt))
        return
    print("Chat (Spanish). Commands: /reset, /exit (or Ctrl-D).")
    while True:
        try:
            text = input("\ntú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/exit", "/quit", "exit", "salir"):
            break
        if text == "/reset":
            sess.reset()
            print("(history cleared)")
            continue
        print("bot>", sess.ask(text))


if __name__ == "__main__":
    main()
