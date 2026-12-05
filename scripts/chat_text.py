"""
Pure text helpers for the Spanish chat model data (no torch / ``datasets`` imports, so they are
safe to use from any process without the Windows import-order crash).

* Special tokens of the chat tokenizer (fixed low ids, in this order).
* Web-text normalization, filters and a dedupe key (FineWeb-2).
* WikiHow ES grouping (one HF row per article *section*) and formatting as natural Spanish text,
  plus the seeded held-out split by title used by pretraining, SFT and evaluation.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata

EOT_TOKEN = "<|endoftext|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_TOKEN = "<|end|>"
# Order defines the ids: EOT is 0, then the chat-role markers and the end-of-turn marker.
SPECIAL_TOKENS = [EOT_TOKEN, SYSTEM_TOKEN, USER_TOKEN, ASSISTANT_TOKEN, END_TOKEN]

MIN_CHARS = 200
MAX_CHARS = 30_000

# ---------------------------------------------------------------- web text
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
_HSPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u3000]+")
_BLANKS_RE = re.compile(r"\n{3,}")


def normalize_text(text) -> str:
    """
    NFC-normalize, drop control/zero-width chars, collapse horizontal whitespace runs to one space,
    strip every line and keep at most one blank line between paragraphs. Non-strings -> "".
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = _CTRL_RE.sub("", text)
    lines = [_HSPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANKS_RE.sub("\n\n", "\n".join(lines)).strip()


def web_doc_reject_reason(text: str, url: str = "", min_chars: int = MIN_CHARS,
                          max_chars: int = MAX_CHARS) -> str | None:
    """
    Why a (normalized) web document is dropped, or ``None`` to keep it. WikiHow pages are dropped so
    held-out WikiHow articles cannot leak into training through the web crawl; documents containing
    ``<|`` are dropped so no raw text can collide with the special tokens.
    """
    if len(text) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    if "<|" in text:
        return "special_marker"
    if "wikihow." in (url or "").lower():
        return "wikihow_url"
    return None


def doc_key(text: str) -> bytes:
    """8-byte dedupe key, insensitive to case and whitespace runs."""
    return hashlib.md5(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).digest()[:8]


# ---------------------------------------------------------------- wikihow
# The HF titles capitalize the word after the verb ("¿Cómo elegir Un buen nombre?"). Only function
# words are lowercased back: a capitalized noun may be a proper name ("Windows"), so it is kept.
_LOWER_AFTER_VERB = set(
    "un una unos unas el la los las lo tu tus su sus mi mis nuestro nuestra nuestros nuestras "
    "este esta estos estas ese esa esos esas aquel aquella con en de del al a que para por sin sobre "
    "tú te se le les me nos algo alguien algún alguna algunos algunas cada todo toda todos todas "
    "otro otra otros otras mucho mucha muchos muchas más menos tan buen buena buenos buenas mejor "
    "mejores cualquier y o e entre hasta desde cuando como si".split()
)
_STEP_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[¿¡\"«(]?[A-ZÁÉÍÓÚÑÜ0-9])")
_PARA_SPLIT_RE = re.compile(r"\s{2,}|\n+")


def _collapse(text) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def clean_question_title(title) -> str:
    """``"¿Cómo elegir Un buen nombre?"`` -> ``"Cómo elegir un buen nombre"``; empty -> ``""``."""
    t = _collapse(title).strip("¿?¡! ")
    if not t:
        return ""
    words = t.split(" ")
    if words[0].lower() != "cómo":
        words = ["Cómo"] + words
    words[0] = "Cómo"
    if len(words) >= 3 and words[2].lower() in _LOWER_AFTER_VERB and words[2][:1].isupper() \
            and words[2][1:] == words[2][1:].lower():
        words[2] = words[2].lower()
    return " ".join(words)


def title_key(title: str) -> str:
    """Case/space-insensitive identity of an article title (used for grouping and the held-out split)."""
    return _collapse(title).lower()


def split_steps(summary) -> list[str]:
    """Split a WikiHow section summary (step headlines joined by spaces) into step sentences."""
    text = _collapse(summary).lstrip(" .;:,-")
    if not text:
        return []
    return [s.strip() for s in _STEP_SPLIT_RE.split(text) if s.strip(" .")]


def _paragraphs(document) -> list[str]:
    if not isinstance(document, str):
        return []
    return [p for p in (_collapse(x) for x in _PARA_SPLIT_RE.split(document)) if p]


def group_wikihow(rows) -> list[dict]:
    """
    Group section rows (``title, section_name, summary, document, url``) into articles in
    first-appearance order: ``{"title", "url", "sections": [{"name", "steps", "details"}]}``.
    Duplicate sections (same name and summary, e.g. present in two HF splits) are kept once; rows
    without a title and sections without steps or details are dropped.
    """
    by_key: dict[str, dict] = {}
    seen_sections: dict[str, set] = {}
    for row in rows:
        title = clean_question_title(row.get("title"))
        if not title:
            continue
        key = title_key(title)
        art = by_key.get(key)
        if art is None:
            art = by_key[key] = {"title": title, "url": row.get("url") or "", "sections": []}
            seen_sections[key] = set()
        name, summary = _collapse(row.get("section_name")), _collapse(row.get("summary"))
        if (name, summary) in seen_sections[key]:
            continue
        seen_sections[key].add((name, summary))
        steps, details = split_steps(summary), _paragraphs(row.get("document"))
        if steps or details:
            art["sections"].append({"name": name, "steps": steps, "details": details})
    return [a for a in by_key.values() if a["sections"]]


def format_wikihow_article(article: dict, include_details: bool = True) -> str:
    """Title line, then per section: its name, numbered steps and (optionally) detail paragraphs."""
    blocks = [article["title"]]
    for sec in article["sections"]:
        lines = [sec["name"]] if sec["name"] else []
        lines += [f"{i}. {s}" for i, s in enumerate(sec["steps"], 1)]
        if include_details:
            lines += sec["details"]
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def split_heldout(articles: list[dict], frac: float = 0.05, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """
    Deterministic held-out split by title: unique title keys are sorted, shuffled with ``seed`` and
    the first ``round(n * frac)`` (at least 1) are held out. Independent of the input order.
    Returns ``(train, heldout)`` in input order.
    """
    keys = sorted({title_key(a["title"]) for a in articles})
    random.Random(seed).shuffle(keys)
    n_ho = max(1, round(len(keys) * frac)) if keys and frac > 0 else 0
    held = set(keys[:n_ho])
    train = [a for a in articles if title_key(a["title"]) not in held]
    heldout = [a for a in articles if title_key(a["title"]) in held]
    return train, heldout
