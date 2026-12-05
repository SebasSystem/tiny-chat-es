"""
Build the pretraining corpus and tokenizer for the small Spanish chat model.

Sources:
    * FineWeb-2 Spanish (``HuggingFaceFW/fineweb-2``, config ``spa_Latn``, ODC-By), STREAMED: only a
      slice is read (never the full subset). Filters: length, ``<|`` markers, WikiHow URLs, exact
      dedupe (case/whitespace-insensitive hash). The first documents form the dev slice.
    * WikiHow ES (``somosnlp/wikihow_es``, CC BY-NC-SA 3.0, non-commercial): rows are article
      sections; they are grouped per article and formatted as "Cómo ..." + numbered steps (+ detail
      paragraphs). A seeded 5% of articles (by title) is held out from training entirely; the rest
      is repeated ``--wikihow_repeat`` times and spread through the FineWeb stream.

Outputs under the data root ($LLM_DATA_ROOT, else ./data):
    tokenizers/chat_bpe.json                   byte-level BPE; special tokens at ids 0..4
                                               (<|endoftext|> <|system|> <|user|> <|assistant|> <|end|>)
    datasets/chat_pretrain_train.h5            ``tokens`` int32, EOT after each document
    datasets/chat_pretrain_dev.h5              FineWeb dev slice + held-out WikiHow articles
    datasets/chat_pretrain_stats.json          counts, tokens, WikiHow token share, filters
    datasets/chat_wikihow_heldout.json         held-out WikiHow titles and articles (for SFT / eval)
    datasets/chat_pretrain_fineweb_{train,dev}.jsonl  raw filtered FineWeb slice (reused by --reuse_raw)

Example:
    PYTHONPATH=. python scripts/prepare_chat_pretrain_data.py --fineweb_tokens 220000000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import h5py
import numpy as np
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from config.paths import data_dir, hf_cache_dir, tokenizers_dir
from scripts.chat_text import (
    EOT_TOKEN,
    MAX_CHARS,
    MIN_CHARS,
    SPECIAL_TOKENS,
    doc_key,
    format_wikihow_article,
    group_wikihow,
    normalize_text,
    split_heldout,
    web_doc_reject_reason,
)

FINEWEB_ID, FINEWEB_CONFIG = "HuggingFaceFW/fineweb-2", "spa_Latn"
WIKIHOW_ID = "somosnlp/wikihow_es"
WRITE_CHUNK = 8_000_000  # flush tokens to HDF5 every ~8M tokens
H5_CHUNK = 1 << 20       # HDF5 storage chunk (1M tokens = 4 MB)
ENC_BATCH = 512          # documents per batch-encode


# ---------------------------------------------------------------- tokenizer
def train_chat_tokenizer(texts, vocab_size: int = 16384) -> Tokenizer:
    """Byte-level BPE (NFC-normalized) with the chat special tokens at ids 0..len(SPECIAL_TOKENS)-1."""
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    for i, s in enumerate(SPECIAL_TOKENS):
        if tok.token_to_id(s) != i:
            raise RuntimeError(f"special token {s!r} got id {tok.token_to_id(s)}, expected {i}")
    return tok


# ---------------------------------------------------------------- HDF5 writing
class H5TokenWriter:
    """Append token ids to ``path['tokens']`` (int32) with bounded memory."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path, self.total, self._buf = path, 0, []
        self._f = h5py.File(path, "w")
        self._dset = self._f.create_dataset("tokens", (0,), maxshape=(None,), dtype="i4", chunks=(H5_CHUNK,))

    def extend(self, ids) -> None:
        self._buf.extend(ids)
        if len(self._buf) >= WRITE_CHUNK:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        arr = np.asarray(self._buf, dtype=np.int32)
        self._dset.resize(self.total + arr.size, axis=0)
        self._dset[self.total: self.total + arr.size] = arr
        self.total += arr.size
        self._buf = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.flush()
        self._f.close()


# ---------------------------------------------------------------- corpus assembly
def interleave(fw_iter, wh_docs: list, n_fw_est: int):
    """
    Yield ``("fineweb", text)`` for every FineWeb doc, spreading ``wh_docs`` evenly through the
    stream assuming about ``n_fw_est`` FineWeb docs; WikiHow docs not placed when the stream ends
    are yielded at the end, so every doc of both inputs is emitted exactly once.
    """
    n_wh, j, i = len(wh_docs), 0, 0
    rate = n_wh / max(1, n_fw_est)
    for text in fw_iter:
        yield "fineweb", text
        i += 1
        while j < n_wh and j < int(i * rate):
            yield "wikihow", wh_docs[j]
            j += 1
    while j < n_wh:
        yield "wikihow", wh_docs[j]
        j += 1


def _write_batches(items, tok: Tokenizer, writer: H5TokenWriter, counts: dict, on_fineweb=None,
                   enc_batch: int = ENC_BATCH, progress_every: int = 0):
    """Encode ``(source, text)`` items in batches and write ids + EOT; ``on_fineweb`` can veto docs."""
    eot = tok.token_to_id(EOT_TOKEN)
    t0, last = time.time(), 0

    def process(batch):
        nonlocal last
        for (src, _), enc in zip(batch, tok.encode_batch([t for _, t in batch])):
            n = len(enc.ids) + 1
            if src == "fineweb" and on_fineweb is not None and not on_fineweb(n):
                continue
            writer.extend(enc.ids)
            writer.extend((eot,))
            counts[f"{src}_docs"] += 1
            counts[f"{src}_tokens"] += n
        total = counts["fineweb_tokens"] + counts["wikihow_tokens"]
        if progress_every and total - last >= progress_every:
            last = total
            print(f"    {total / 1e6:,.1f}M tokens ({time.time() - t0:,.0f}s)", flush=True)

    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= enc_batch:
            process(batch)
            batch = []
    if batch:
        process(batch)


def _new_counts() -> dict:
    return {"fineweb_docs": 0, "fineweb_tokens": 0, "wikihow_docs": 0, "wikihow_tokens": 0}


def build_corpus(fw_train, fw_dev, wh_train: list[str], wh_dev: list[str], tok: Tokenizer, out_dir: str,
                 fineweb_tokens: int, wikihow_repeat: int = 1, n_fw_est: int = 1, seed: int = 0,
                 enc_batch: int = ENC_BATCH, progress_every: int = 0) -> dict:
    """
    Write ``chat_pretrain_train.h5`` and ``chat_pretrain_dev.h5`` into ``out_dir``.

    Train: FineWeb docs (in stream order) until their tokens (EOT included) reach ``fineweb_tokens``
    -- the doc that crosses the target is the last one -- with ``wikihow_repeat`` shuffled copies of
    ``wh_train`` spread through them. Dev: ``fw_dev`` then ``wh_dev``. Returns the stats dict.
    """
    wh = list(wh_train) * wikihow_repeat
    random.Random(seed).shuffle(wh)
    state = {"done": False}

    def fw_budgeted():
        for text in fw_train:
            if state["done"]:
                return
            yield text

    train = _new_counts()

    def accept_fineweb(n: int) -> bool:
        if state["done"]:
            return False
        if train["fineweb_tokens"] + n >= fineweb_tokens:
            state["done"] = True
        return True

    train_path = os.path.join(out_dir, "chat_pretrain_train.h5")
    with H5TokenWriter(train_path) as w:
        _write_batches(interleave(fw_budgeted(), wh, n_fw_est), tok, w, train, accept_fineweb,
                       enc_batch, progress_every)
    train_total = w.total
    print(f"  wrote {train_total:,} tokens -> {train_path}")

    dev = _new_counts()
    dev_path = os.path.join(out_dir, "chat_pretrain_dev.h5")
    with H5TokenWriter(dev_path) as w:
        items = [("fineweb", t) for t in fw_dev] + [("wikihow", t) for t in wh_dev]
        _write_batches(items, tok, w, dev, None, enc_batch)
    dev_total = w.total
    print(f"  wrote {dev_total:,} tokens -> {dev_path}")

    n_train_docs = train["fineweb_docs"] + train["wikihow_docs"]
    return {
        "train": {
            **train,
            "docs": n_train_docs,
            "tokens": train_total,
            "fineweb_target_tokens": fineweb_tokens,
            "fineweb_target_reached": train["fineweb_tokens"] >= fineweb_tokens,
            "wikihow_repeat": wikihow_repeat,
            "wikihow_unique_docs": len(wh_train),
            "wikihow_token_share": train["wikihow_tokens"] / max(1, train_total),
            "mean_tokens_per_doc": train_total / max(1, n_train_docs),
        },
        "dev": {**dev, "docs": dev["fineweb_docs"] + dev["wikihow_docs"], "tokens": dev_total},
    }


# ---------------------------------------------------------------- sources (network)
def _set_hf_home() -> None:
    os.environ.setdefault("HF_HOME", str(hf_cache_dir()))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def stream_fineweb(train_path: str, dev_path: str, train_chars: int, dev_chars: int,
                   min_chars: int = MIN_CHARS, max_chars: int = MAX_CHARS) -> dict:
    """
    Stream FineWeb-2 ``spa_Latn`` (train split), normalize and filter, and write JSONL ``{"text"}``
    lines: the first accepted docs up to ``dev_chars`` go to ``dev_path``, the next ones up to
    ``train_chars`` to ``train_path``. Nothing but these two files is stored. Returns filter stats.
    """
    _set_hf_home()
    from datasets import load_dataset  # lazy: keeps the pure functions importable without datasets

    ds = load_dataset(FINEWEB_ID, name=FINEWEB_CONFIG, split="train", streaming=True)
    ds = ds.select_columns(["text", "url"])
    stats = {"seen": 0, "kept_dev": 0, "kept_train": 0, "dropped_duplicate": 0,
             "too_short": 0, "too_long": 0, "special_marker": 0, "wikihow_url": 0,
             "chars_dev": 0, "chars_train": 0}
    seen: set[bytes] = set()
    t0 = time.time()
    with open(dev_path, "w", encoding="utf-8") as fdev, open(train_path, "w", encoding="utf-8") as ftr:
        for row in ds:
            stats["seen"] += 1
            if stats["seen"] % 50_000 == 0:
                print(f"    fineweb seen {stats['seen']:,} | train {stats['chars_train'] / 1e6:,.0f}M chars "
                      f"({time.time() - t0:,.0f}s)", flush=True)
            text = normalize_text(row["text"])
            reason = web_doc_reject_reason(text, row.get("url") or "", min_chars, max_chars)
            if reason:
                stats[reason] += 1
                continue
            key = doc_key(text)
            if key in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(key)
            line = json.dumps({"text": text}, ensure_ascii=False) + "\n"
            if stats["chars_dev"] < dev_chars:
                fdev.write(line)
                stats["kept_dev"] += 1
                stats["chars_dev"] += len(text)
            else:
                ftr.write(line)
                stats["kept_train"] += 1
                stats["chars_train"] += len(text)
                if stats["chars_train"] >= train_chars:
                    break
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


def iter_jsonl_texts(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def load_wikihow_rows() -> list[dict]:
    """All rows of every split of ``somosnlp/wikihow_es`` (the HF splits share articles)."""
    _set_hf_home()
    from datasets import load_dataset

    dd = load_dataset(WIKIHOW_ID, cache_dir=str(hf_cache_dir()))
    return [row for name in sorted(dd.keys(), key=lambda s: s != "train") for row in dd[name]]


def _sample_texts(paths_texts, max_chars: int):
    """Yield texts from an iterable until ``max_chars`` characters were produced."""
    total = 0
    for text in paths_texts:
        if total >= max_chars:
            return
        total += len(text)
        yield text


def _guard_output(path: str) -> None:
    if Path(path).name.startswith("recetas_"):
        raise SystemExit(f"refusing to overwrite protected file {path}")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fineweb_tokens", type=int, default=220_000_000, help="FineWeb train token target")
    p.add_argument("--fineweb_dev_tokens", type=int, default=1_500_000, help="approximate FineWeb dev tokens")
    p.add_argument("--wikihow_repeat", type=int, default=1,
                   help="copies of each WikiHow train article (1 keeps WikiHow ~23%% of train tokens; 3 gave ~47%%)")
    p.add_argument("--wikihow_heldout_frac", type=float, default=0.05)
    p.add_argument("--no_wikihow_details", action="store_true", help="steps only, drop detail paragraphs")
    p.add_argument("--vocab_size", type=int, default=16384)
    p.add_argument("--tok_sample_chars", type=int, default=250_000_000,
                   help="FineWeb characters used to train the tokenizer (plus WikiHow, 1/4 of this)")
    p.add_argument("--chars_per_token_budget", type=float, default=5.0,
                   help="FineWeb characters streamed per target token (over-fetch margin)")
    p.add_argument("--min_chars", type=int, default=MIN_CHARS)
    p.add_argument("--max_chars", type=int, default=MAX_CHARS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reuse_raw", action="store_true", help="reuse the raw FineWeb JSONL from a previous run")
    p.add_argument("--out_dir", default=str(data_dir()))
    p.add_argument("--tokenizer_out", default=str(tokenizers_dir() / "chat_bpe.json"))
    args = p.parse_args()

    t_start = time.time()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    for name in ("chat_pretrain_train.h5", "chat_pretrain_dev.h5", "chat_pretrain_stats.json"):
        _guard_output(os.path.join(out_dir, name))
    _guard_output(args.tokenizer_out)
    raw_train = os.path.join(out_dir, "chat_pretrain_fineweb_train.jsonl")
    raw_dev = os.path.join(out_dir, "chat_pretrain_fineweb_dev.jsonl")
    raw_meta = os.path.join(out_dir, "chat_pretrain_fineweb_meta.json")
    timings = {}

    # 1) WikiHow (small, cached): group, held-out split by title, format.
    t = time.time()
    print(f"loading {WIKIHOW_ID}")
    rows = load_wikihow_rows()
    articles = group_wikihow(rows)
    wh_train_arts, wh_ho_arts = split_heldout(articles, args.wikihow_heldout_frac, args.seed)
    details = not args.no_wikihow_details
    wh_train = [format_wikihow_article(a, details) for a in wh_train_arts]
    wh_dev = [format_wikihow_article(a, details) for a in wh_ho_arts]
    heldout_path = os.path.join(out_dir, "chat_wikihow_heldout.json")
    with open(heldout_path, "w", encoding="utf-8") as f:
        json.dump({"source": WIKIHOW_ID, "seed": args.seed, "frac": args.wikihow_heldout_frac,
                   "n_articles": len(articles), "n_train": len(wh_train_arts), "n_heldout": len(wh_ho_arts),
                   "titles": [a["title"] for a in wh_ho_arts], "articles": wh_ho_arts},
                  f, ensure_ascii=False, indent=1)
    print(f"  rows {len(rows):,} -> articles {len(articles):,} (train {len(wh_train_arts):,}, "
          f"held out {len(wh_ho_arts):,} -> {heldout_path})")
    timings["wikihow_s"] = round(time.time() - t, 1)

    # 2) FineWeb-2 slice (streamed) -> raw JSONL.
    t = time.time()
    if args.reuse_raw and os.path.exists(raw_meta):
        with open(raw_meta, encoding="utf-8") as f:
            fw_stats = json.load(f)
        print(f"reusing raw FineWeb slice ({fw_stats['kept_train']:,} train docs)")
    else:
        print(f"streaming {FINEWEB_ID} ({FINEWEB_CONFIG})")
        fw_stats = stream_fineweb(
            raw_train, raw_dev,
            train_chars=int(args.fineweb_tokens * args.chars_per_token_budget),
            dev_chars=int(args.fineweb_dev_tokens * 4.3),
            min_chars=args.min_chars, max_chars=args.max_chars,
        )
        with open(raw_meta, "w", encoding="utf-8") as f:
            json.dump(fw_stats, f, indent=2)
        print(f"  {fw_stats}")
    timings["fineweb_stream_s"] = round(time.time() - t, 1)

    # 3) Tokenizer on a FineWeb train sample + WikiHow train articles (never dev / held-out).
    t = time.time()
    print(f"training tokenizer (vocab {args.vocab_size})")

    def tok_texts():
        yield from _sample_texts(iter_jsonl_texts(raw_train), args.tok_sample_chars)
        yield from _sample_texts(iter(wh_train), args.tok_sample_chars // 4)

    tok = train_chat_tokenizer(tok_texts(), args.vocab_size)
    os.makedirs(os.path.dirname(args.tokenizer_out), exist_ok=True)
    tok.save(args.tokenizer_out)
    probe = "¿Cómo se prepara una tortilla de patatas? Añade el huevo, señor Muñoz. Ünica pingüino."
    if tok.decode(tok.encode(probe).ids) != probe:
        raise SystemExit("tokenizer round-trip failed on accented text")
    sample = list(_sample_texts(iter_jsonl_texts(raw_train), 20_000_000))
    cpt = sum(map(len, sample)) / max(1, sum(len(e.ids) for e in tok.encode_batch(sample)))
    print(f"  vocab {tok.get_vocab_size()} -> {args.tokenizer_out}; ~{cpt:.2f} chars/token on FineWeb")
    timings["tokenizer_s"] = round(time.time() - t, 1)

    # 4) Tokenize to HDF5 (estimate FineWeb doc count so WikiHow is spread over the whole stream).
    t = time.time()
    need_chars, acc, n_fw_est = args.fineweb_tokens * cpt, 0, 0
    for text in iter_jsonl_texts(raw_train):
        acc += len(text)
        n_fw_est += 1
        if acc >= need_chars:
            break
    print(f"tokenizing (~{n_fw_est:,} FineWeb docs expected)")
    stats = build_corpus(
        fw_train=iter_jsonl_texts(raw_train), fw_dev=iter_jsonl_texts(raw_dev), wh_train=wh_train, wh_dev=wh_dev,
        tok=tok, out_dir=out_dir, fineweb_tokens=args.fineweb_tokens, wikihow_repeat=args.wikihow_repeat,
        n_fw_est=n_fw_est, seed=args.seed, progress_every=20_000_000,
    )
    timings["tokenize_s"] = round(time.time() - t, 1)
    if not stats["train"]["fineweb_target_reached"]:
        print("WARNING: FineWeb slice too small for the token target; raise --chars_per_token_budget")

    timings["total_s"] = round(time.time() - t_start, 1)
    stats.update({
        "sources": {
            "fineweb": {"id": FINEWEB_ID, "config": FINEWEB_CONFIG, "split": "train", "license": "odc-by",
                        "streamed": True, "filters": {**fw_stats, "min_chars": args.min_chars,
                                                       "max_chars": args.max_chars}},
            "wikihow": {"id": WIKIHOW_ID, "license": "cc-by-nc-sa-3.0 (non-commercial)", "rows": len(rows),
                        "articles": len(articles), "train_articles": len(wh_train_arts),
                        "heldout_articles": len(wh_ho_arts), "heldout_frac": args.wikihow_heldout_frac,
                        "details": details, "heldout_file": heldout_path},
        },
        "tokenizer": {"path": args.tokenizer_out, "vocab_size": tok.get_vocab_size(),
                      "special_tokens": {s: tok.token_to_id(s) for s in SPECIAL_TOKENS},
                      "fineweb_chars_per_token": round(cpt, 3), "sample_chars": args.tok_sample_chars},
        "seed": args.seed,
        "timings": timings,
    })
    with open(os.path.join(out_dir, "chat_pretrain_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: stats[k] for k in ("train", "dev", "timings")}, indent=2))


if __name__ == "__main__":
    main()
