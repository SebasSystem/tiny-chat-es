"""
Chat format for the Spanish chat model and its custom byte-level BPE tokenizer
(``data/tokenizers/chat_bpe.json``, built by ``scripts/prepare_chat_pretrain_data.py``).

Format (no extra whitespace or newlines around the markers; content is stripped)::

    <|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>{assistant}<|end|>...<|endoftext|>

* Special token ids are fixed: ``<|endoftext|>``=0, ``<|system|>``=1, ``<|user|>``=2,
  ``<|assistant|>``=3, ``<|end|>``=4.
* Training examples end with ``<|endoftext|>`` (the document separator used in pretraining).
* Only assistant content and the ``<|end|>`` that closes it are trained (``loss_mask`` = 1);
  role markers, system/user content and the EOT separator have mask 0.
* Generation prompts end with ``<|assistant|>``; the model stops by emitting ``<|end|>``.
* Message content is encoded segment by segment, and ``<|`` inside content is neutralized by
  :func:`clean_content`, so user text can never inject special tokens.

This module imports no torch (only numpy + ``tokenizers``), so data-prep processes that also
import ``datasets`` stay safe on Windows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EOT_TOKEN = "<|endoftext|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
ROLE_TOKENS = {"system": SYSTEM_TOKEN, "user": USER_TOKEN, "assistant": ASSISTANT_TOKEN}

DEFAULT_SYSTEM_PROMPT = (
    "Eres un asistente conversacional que responde en español de forma clara, breve y amable. "
    "Cuando te preguntan cómo hacer algo, das los pasos en una lista numerada."
)


def clean_content(text) -> str:
    """Strip the content and neutralize ``<|`` so it cannot form a special token."""
    return str(text or "").strip().replace("<|", "< |")


def _check_messages(messages) -> None:
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ROLE_TOKENS:
            raise ValueError(f"message {i}: invalid role {role!r}")
        if role == "system" and i != 0:
            raise ValueError("the system message must be the first one")


def render_chat(messages, add_generation_prompt: bool = False) -> str:
    """Render messages as the chat string (without the trailing EOT); see the module docstring."""
    _check_messages(messages)
    parts = [ROLE_TOKENS[m["role"]] + clean_content(m["content"]) + END_TOKEN for m in messages]
    if add_generation_prompt:
        parts.append(ASSISTANT_TOKEN)
    return "".join(parts)


class ChatTokenizer:
    """Thin wrapper around a ``tokenizers.Tokenizer`` with the chat special-token ids."""

    def __init__(self, tokenizer):
        self.tk = tokenizer
        ids = [tokenizer.token_to_id(t) for t in (EOT_TOKEN, SYSTEM_TOKEN, USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN)]
        if ids != [0, 1, 2, 3, 4]:
            raise ValueError(f"tokenizer special-token ids {ids} != [0, 1, 2, 3, 4]")
        self.eot_id, self.system_id, self.user_id, self.assistant_id, self.end_id = ids
        self.role_ids = {"system": self.system_id, "user": self.user_id, "assistant": self.assistant_id}
        self.special_ids = frozenset(ids)

    @classmethod
    def from_file(cls, path: str | None = None) -> "ChatTokenizer":
        from tokenizers import Tokenizer

        if path is None:
            from config.paths import tokenizers_dir
            path = str(Path(tokenizers_dir()) / "chat_bpe.json")
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()

    def encode_text(self, text: str) -> list[int]:
        """Encode plain content (already cleaned) without adding any special token."""
        return self.tk.encode(text, add_special_tokens=False).ids if text else []

    def encode_texts(self, texts: list[str]) -> list[list[int]]:
        out = self.tk.encode_batch([t for t in texts], add_special_tokens=False)
        return [e.ids if t else [] for e, t in zip(out, texts)]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=skip_special_tokens)


def encode_conversation(tok: ChatTokenizer, messages, add_eot: bool = True) -> tuple[list[int], list[int]]:
    """Encode a full conversation into ``(ids, loss_mask)`` (assistant content + its ``<|end|>`` trained)."""
    _check_messages(messages)
    contents = tok.encode_texts([clean_content(m["content"]) for m in messages])
    ids: list[int] = []
    mask: list[int] = []
    for m, content in zip(messages, contents):
        train = 1 if m["role"] == "assistant" else 0
        ids.append(tok.role_ids[m["role"]])
        mask.append(0)
        ids.extend(content)
        mask.extend([train] * len(content))
        ids.append(tok.end_id)
        mask.append(train)
    if add_eot:
        ids.append(tok.eot_id)
        mask.append(0)
    return ids, mask


def build_generation_prompt(tok: ChatTokenizer, messages) -> list[int]:
    """Token ids of ``messages`` followed by ``<|assistant|>`` (ready for sampling the reply)."""
    ids, _ = encode_conversation(tok, messages, add_eot=False)
    return ids + [tok.assistant_id]


def fit_conversation(tok: ChatTokenizer, messages, max_tokens: int):
    """
    Return the longest prefix of ``messages`` that ends with an assistant turn and encodes (with
    EOT) to at most ``max_tokens``; ``None`` if not even the first exchange fits. Assistant turns
    are never cut in the middle.
    """
    ends = [i + 1 for i, m in enumerate(messages) if m["role"] == "assistant"]
    for end in reversed(ends):
        if len(encode_conversation(tok, messages[:end])[0]) <= max_tokens:
            return list(messages[:end])
    return None


def truncate_history(tok: ChatTokenizer, messages, max_prompt_tokens: int):
    """
    Drop the oldest turns (after the optional system message) until the generation prompt fits in
    ``max_prompt_tokens``. The system message and the last message are always kept, so the result
    is never empty (it may still exceed the budget if those two alone are too long).
    """
    messages = list(messages)
    head = messages[:1] if messages and messages[0]["role"] == "system" else []
    body = messages[len(head):]
    while len(body) > 1 and len(build_generation_prompt(tok, head + body)) > max_prompt_tokens:
        # drop a whole user/assistant exchange when possible so the history stays well-formed
        drop = 2 if len(body) > 2 and body[0]["role"] == "user" and body[1]["role"] == "assistant" else 1
        body = body[drop:]
    return head + body


def pack_conversations(examples, context_length: int, pad_id: int = 0,
                       window: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """
    Pack ``(ids, loss_mask)`` examples into rows of ``context_length`` with first-fit over the last
    ``window`` open rows (examples are visited in order; ``window=1`` is plain greedy). An example
    is never split across rows; unused positions are padded with ``pad_id`` (mask 0). Examples
    longer than ``context_length`` raise.

    Returns ``(tokens int32, masks int8)`` of shape ``(n_rows, context_length)``.
    """
    rows_t: list[list[int]] = []
    rows_m: list[list[int]] = []
    for ids, mask in examples:
        if len(ids) != len(mask):
            raise ValueError("ids and loss_mask lengths differ")
        if len(ids) > context_length:
            raise ValueError(f"example of {len(ids)} tokens exceeds context_length={context_length}")
        for r in range(max(0, len(rows_t) - window), len(rows_t)):
            if len(rows_t[r]) + len(ids) <= context_length:
                break
        else:
            rows_t.append([])
            rows_m.append([])
            r = len(rows_t) - 1
        rows_t[r].extend(ids)
        rows_m[r].extend(mask)
    tokens = np.full((len(rows_t), context_length), pad_id, dtype=np.int32)
    masks = np.zeros((len(rows_t), context_length), dtype=np.int8)
    for r, (t, m) in enumerate(zip(rows_t, rows_m)):
        tokens[r, : len(t)] = t
        masks[r, : len(m)] = m
    return tokens, masks
