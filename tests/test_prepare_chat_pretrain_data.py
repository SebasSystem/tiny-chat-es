"""Tests for scripts/chat_text.py and scripts/prepare_chat_pretrain_data.py (no network: fake rows)."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from scripts.chat_text import (
    EOT_TOKEN,
    SPECIAL_TOKENS,
    clean_question_title,
    doc_key,
    format_wikihow_article,
    group_wikihow,
    normalize_text,
    split_heldout,
    split_steps,
    web_doc_reject_reason,
)
from scripts.prepare_chat_pretrain_data import (
    build_corpus,
    interleave,
    train_chat_tokenizer,
)

WIKI_ROWS = [
    {"title": "¿Cómo cultivar Delphinium?", "section_name": "Tomar esquejes",
     "summary": "Escoge brotes nuevos. Haz el corte cerca de la corona.",
     "document": "Estos brotes serán jóvenes.  La corona es el punto de unión.", "url": "https://es.wikihow.com/a"},
    {"title": "¿Cómo elegir Un buen nombre de dominio?", "section_name": "Pensar en el futuro",
     "summary": "Comprométete con el nombre. Evita un nombre de moda.",
     "document": "Piensa a largo plazo.", "url": "https://es.wikihow.com/b"},
    {"title": "¿Cómo cultivar Delphinium?", "section_name": "Plantar semillas",
     "summary": ". Siembra en primavera Riega a diario.",
     "document": "", "url": "https://es.wikihow.com/a"},
    # exact duplicate section (appears in both HF splits) -> kept once
    {"title": "¿Cómo cultivar Delphinium?", "section_name": "Tomar esquejes",
     "summary": "Escoge brotes nuevos. Haz el corte cerca de la corona.",
     "document": "Estos brotes serán jóvenes.  La corona es el punto de unión.", "url": "https://es.wikihow.com/a"},
    {"title": "", "section_name": "x", "summary": "Algo.", "document": "", "url": "u"},  # no title -> dropped
]


# ---------------------------------------------------------------- special tokens
def test_special_tokens_order():
    assert SPECIAL_TOKENS == ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
    assert EOT_TOKEN == SPECIAL_TOKENS[0]


# ---------------------------------------------------------------- web text
def test_normalize_text_keeps_paragraphs_and_accents():
    raw = "Hola  \t mundo\r\n\r\n\r\n\nSegundo   párrafo  \n  línea"
    assert normalize_text(raw) == "Hola mundo\n\nSegundo párrafo\nlínea"
    # NFD accents are composed (NFC)
    assert normalize_text("cafe\u0301") == "café"
    assert normalize_text(None) == ""


def test_web_doc_filters():
    ok = "palabra " * 50
    assert web_doc_reject_reason(ok, "http://x.com", min_chars=100, max_chars=1000) is None
    assert web_doc_reject_reason("corto", "", min_chars=100, max_chars=1000) == "too_short"
    assert web_doc_reject_reason("a" * 2000, "", min_chars=100, max_chars=1000) == "too_long"
    assert web_doc_reject_reason(ok + "<|user|>", "", min_chars=100, max_chars=1000) == "special_marker"
    assert web_doc_reject_reason(ok, "https://es.wikihow.com/x", min_chars=100, max_chars=1000) == "wikihow_url"


def test_doc_key_dedupes_case_and_whitespace():
    assert doc_key("Hola  Mundo") == doc_key("hola mundo")
    assert doc_key("hola mundo") != doc_key("hola mundos")


# ---------------------------------------------------------------- wikihow
def test_clean_question_title():
    assert clean_question_title("¿Cómo cultivar Delphinium?") == "Cómo cultivar Delphinium"  # nouns kept (could be proper names)
    assert clean_question_title("¿Cómo elegir Un buen nombre de dominio?") == "Cómo elegir un buen nombre de dominio"
    assert clean_question_title("¿Cómo instalar Windows?") == "Cómo instalar Windows"
    assert clean_question_title("  hacer  pan ") == "Cómo hacer pan"
    assert clean_question_title("") == ""


def test_split_steps():
    assert split_steps("Escoge brotes nuevos. Haz el corte cerca de la corona.") == [
        "Escoge brotes nuevos.", "Haz el corte cerca de la corona."]
    assert split_steps(". Siembra en primavera Riega a diario.") == ["Siembra en primavera Riega a diario."]
    assert split_steps("¿Tienes tiempo? ¡Empieza ya! Sigue así") == ["¿Tienes tiempo?", "¡Empieza ya!", "Sigue así"]
    assert split_steps("Mide 2.5 cm de largo. Corta.") == ["Mide 2.5 cm de largo.", "Corta."]
    assert split_steps("") == []


def test_group_wikihow_merges_sections_and_dedupes():
    arts = group_wikihow(WIKI_ROWS)
    assert [a["title"] for a in arts] == ["Cómo cultivar Delphinium", "Cómo elegir un buen nombre de dominio"]
    a = arts[0]
    assert [s["name"] for s in a["sections"]] == ["Tomar esquejes", "Plantar semillas"]
    assert a["sections"][0]["steps"] == ["Escoge brotes nuevos.", "Haz el corte cerca de la corona."]
    assert a["url"] == "https://es.wikihow.com/a"


def test_format_wikihow_article():
    art = group_wikihow(WIKI_ROWS)[0]
    text = format_wikihow_article(art)
    assert text == (
        "Cómo cultivar Delphinium\n\n"
        "Tomar esquejes\n"
        "1. Escoge brotes nuevos.\n"
        "2. Haz el corte cerca de la corona.\n"
        "Estos brotes serán jóvenes.\nLa corona es el punto de unión.\n\n"
        "Plantar semillas\n"
        "1. Siembra en primavera Riega a diario."
    )
    no_detail = format_wikihow_article(art, include_details=False)
    assert "jóvenes" not in no_detail and "2. Haz el corte" in no_detail


def test_split_heldout_deterministic_and_disjoint():
    arts = [{"title": f"Cómo hacer cosa {i}", "sections": []} for i in range(200)]
    tr1, ho1 = split_heldout(arts, frac=0.05, seed=0)
    _tr2, ho2 = split_heldout(list(reversed(arts)), frac=0.05, seed=0)  # input order must not matter
    assert len(ho1) == 10 and len(tr1) == 190
    assert {a["title"] for a in ho1} == {a["title"] for a in ho2}
    assert {a["title"] for a in tr1}.isdisjoint({a["title"] for a in ho1})
    assert {a["title"] for a in split_heldout(arts, 0.05, seed=1)[1]} != {a["title"] for a in ho1}


# ---------------------------------------------------------------- tokenizer + corpus
CORPUS = [
    "Cómo preparar café con leche: calienta el agua, añade el café y la leche.",
    "El niño pequeño jugó en el jardín toda la mañana; después comió pan.",
    "¿Qué hora es? ¡Ya es tarde! Mañana será otro día, señor Muñoz.",
] * 30


@pytest.fixture(scope="module")
def tok():
    return train_chat_tokenizer(iter(CORPUS), vocab_size=400)


def test_tokenizer_special_ids_and_roundtrip(tok):
    for i, s in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(s) == i
    assert tok.get_vocab_size() <= 400
    text = "Añade el café, señor Muñoz. ¿Mañana? Ünico"
    assert tok.decode(tok.encode(text).ids) == text
    ids = tok.encode("<|user|>hola<|end|>").ids
    assert ids[0] == tok.token_to_id("<|user|>") and ids[-1] == tok.token_to_id("<|end|>")


def test_interleave_mixes_and_keeps_everything():
    fw = [f"f{i}" for i in range(10)]
    wh = [f"w{i}" for i in range(5)]
    out = list(interleave(iter(fw), wh, n_fw_est=10))
    assert [t for s, t in out if s == "fineweb"] == fw
    assert sorted(t for s, t in out if s == "wikihow") == sorted(wh)
    first_w = next(i for i, (s, _) in enumerate(out) if s == "wikihow")
    assert first_w < 5  # wikihow is spread through the stream, not appended at the end


def test_build_corpus_end_to_end(tmp_path, tok):
    fw_train = [f"Documento web número {i}. " + CORPUS[i % 3] for i in range(60)]
    fw_dev = ["Documento de desarrollo. " + CORPUS[1]] * 3
    wh_train = ["Cómo hacer pan\n\nAmasar\n1. Mezcla la harina."] * 4
    wh_dev = ["Cómo hacer café\n\nPreparar\n1. Hierve el agua."]
    stats = build_corpus(
        fw_train=iter(fw_train), fw_dev=fw_dev, wh_train=wh_train, wh_dev=wh_dev, tok=tok,
        out_dir=str(tmp_path), fineweb_tokens=400, wikihow_repeat=2, n_fw_est=30, seed=0,
    )
    eot = tok.token_to_id(EOT_TOKEN)
    with h5py.File(tmp_path / "chat_pretrain_train.h5", "r") as f:
        train = f["tokens"][:]
        assert f["tokens"].dtype == np.int32
    with h5py.File(tmp_path / "chat_pretrain_dev.h5", "r") as f:
        dev = f["tokens"][:]
    assert stats["train"]["tokens"] == train.size and stats["dev"]["tokens"] == dev.size
    assert stats["train"]["fineweb_tokens"] >= 400
    assert stats["train"]["wikihow_docs"] == 8
    assert stats["train"]["fineweb_docs"] < 60  # stopped at the token target
    assert int((train == eot).sum()) == stats["train"]["fineweb_docs"] + stats["train"]["wikihow_docs"]
    assert int((dev == eot).sum()) == 4 and train[-1] == eot and dev[-1] == eot
    assert 0 < stats["train"]["wikihow_token_share"] < 1
    json.dumps(stats)  # serializable

    from data_loader.data_loader import get_batch_iterator  # imports torch: keep it local

    xb, yb = next(get_batch_iterator(str(tmp_path / "chat_pretrain_train.h5"), 2, 16))
    assert tuple(xb.shape) == (2, 16) and tuple(yb.shape) == (2, 16)
