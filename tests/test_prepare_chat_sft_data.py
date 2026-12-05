"""Tests for scripts/prepare_chat_sft_data.py (no network: fake oasst2 rows and WikiHow articles)."""

from __future__ import annotations

import random

import h5py
import pytest

from scripts.chat_text import title_key
from scripts.prepare_chat_pretrain_data import train_chat_tokenizer
from scripts.prepare_chat_sft_data import (
    HANDWRITTEN,
    build_sft_splits,
    first_person,
    oasst_conversations,
    wikihow_conversation,
    wikihow_question,
    write_sft_h5,
)
from src.post_training.chat_format import ChatTokenizer, encode_conversation


def _msg(mid, parent, role, text, rank=None, tree="t1", lang="es", deleted=False, review=True,
         quality=None):
    labels = {"name": [], "value": [], "count": []}
    if quality is not None:
        labels = {"name": ["quality"], "value": [quality], "count": [3]}
    return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "rank": rank,
            "message_tree_id": tree, "lang": lang, "deleted": deleted, "review_result": review,
            "labels": labels, "created_date": mid}


OASST_ROWS = [
    _msg("r", None, "prompter", "¿Cómo hago pan?"),
    _msg("a0", "r", "assistant", "Mezcla harina y agua.", rank=0, quality=0.9),
    _msg("a1", "r", "assistant", "Compra pan.", rank=1, quality=0.6),
    _msg("a2", "r", "assistant", "Spam spam.", rank=2, quality=0.1),        # low quality -> unusable
    _msg("p1", "a0", "prompter", "¿Y la levadura?"),
    _msg("a3", "p1", "assistant", "Añade 10 g de levadura.", rank=0),
    _msg("a4", "p1", "assistant", "Borrado.", rank=1, deleted=True),
    _msg("p2", "a1", "prompter", "¿Dónde?"),                               # no answer -> trailing user dropped
    # second tree: English -> ignored
    _msg("e", None, "prompter", "How?", tree="t2", lang="en"),
    _msg("ea", "e", "assistant", "Like this.", rank=0, tree="t2", lang="en"),
    # third tree: answer mentions a product name -> dropped
    _msg("b", None, "prompter", "¿Quién eres?", tree="t3"),
    _msg("ba", "b", "assistant", "Soy Open Assistant.", rank=0, tree="t3"),
    # fourth tree: rejected by review
    _msg("c", None, "prompter", "Hola", tree="t4"),
    _msg("ca", "c", "assistant", "Hola!", rank=0, tree="t4", review=False),
]


def test_oasst_best_path_and_extra_branch():
    convs, stats = oasst_conversations(OASST_ROWS, max_paths_per_tree=2)
    assert [c["tree_id"] for c in convs] == ["t1", "t1"]
    best, extra = convs[0]["messages"], convs[1]["messages"]
    assert [(m["role"], m["content"]) for m in best] == [
        ("user", "¿Cómo hago pan?"), ("assistant", "Mezcla harina y agua."),
        ("user", "¿Y la levadura?"), ("assistant", "Añade 10 g de levadura."),
    ]
    # second-ranked first answer; its trailing unanswered user turn is dropped
    assert [(m["role"], m["content"]) for m in extra] == [
        ("user", "¿Cómo hago pan?"), ("assistant", "Compra pan."),
    ]
    assert stats["brand_dropped"] == 1


def test_oasst_single_path():
    convs, _ = oasst_conversations(OASST_ROWS, max_paths_per_tree=1)
    assert len(convs) == 1 and convs[0]["messages"][1]["content"] == "Mezcla harina y agua."


def test_first_person():
    assert first_person("deshacerte de tus malos hábitos") == "deshacerme de mis malos hábitos"
    assert first_person("hacer que tu perro deje de ladrar") == "hacer que mi perro deje de ladrar"
    assert first_person("saber si te gusta alguien") == "saber si me gusta alguien"
    assert first_person("cultivar tomates") == "cultivar tomates"


def test_wikihow_question_variants():
    rng = random.Random(0)
    qs = {wikihow_question("Cómo cuidar tu jardín", rng) for _ in range(200)}
    assert len(qs) >= 6
    assert all("cuidar mi jardín" in q.lower() for q in qs), qs


ARTICLE = {
    "title": "Cómo cultivar tomates",
    "sections": [
        {"name": "Plantar", "steps": [f"Paso número {i} para plantar." for i in range(1, 15)],
         "details": ["Elige semillas de buena calidad. Siembra a poca profundidad. Riega con cuidado."]},
        {"name": "Cosechar", "steps": ["Espera a que estén rojos.", "Corta con tijeras."], "details": []},
    ],
}


@pytest.fixture(scope="module")
def tok():
    corpus = [s for sec in ARTICLE["sections"] for s in sec["steps"] + sec["details"]]
    corpus += [m["text"] for m in OASST_ROWS]
    corpus += [m["content"] for conv in HANDWRITTEN for m in conv]
    return ChatTokenizer(train_chat_tokenizer(iter(corpus * 5), vocab_size=600))


def test_wikihow_conversation_fits_and_is_numbered(tok):
    rng = random.Random(1)
    for _ in range(30):
        conv = wikihow_conversation(ARTICLE, rng, tok, context_length=160, system=None)
        assert conv is not None
        ids, _ = encode_conversation(tok, conv)
        assert len(ids) <= 160
        assert conv[0]["role"] == "user" and conv[1]["role"] == "assistant"
        assert "1. " in conv[1]["content"] and conv[-1]["role"] == "assistant"
        assert "Elige semillas" not in conv[1]["content"]  # no detail paragraphs in the first answer


def test_wikihow_followup_uses_details(tok):
    rng = random.Random(2)
    convs = [wikihow_conversation(ARTICLE, rng, tok, 512, system=None, followup_prob=1.0)
             for _ in range(5)]
    assert all(len(c) == 4 and "Elige semillas" in c[3]["content"] for c in convs)


def test_handwritten_set_is_spanish_and_brand_free():
    assert 30 <= len(HANDWRITTEN) <= 60
    for conv in HANDWRITTEN:
        assert conv[-1]["role"] == "assistant"
        for m in conv:
            low = m["content"].lower()
            assert "openai" not in low and "chatgpt" not in low and "assistant" not in low
    identity = [c for c in HANDWRITTEN if "quién eres" in c[0]["content"].lower()]
    assert identity and "desde cero" in identity[0][1]["content"]


def test_build_splits_excludes_heldout_titles_from_train(tok):
    other = {"title": "Cómo limpiar la casa",
             "sections": [{"name": "", "steps": ["Barre el suelo.", "Friega."], "details": []}]}
    convs, _ = oasst_conversations(OASST_ROWS, max_paths_per_tree=2)
    train, dev, stats = build_sft_splits(
        oasst=convs, wikihow_train=[ARTICLE], wikihow_heldout=[other], heldout_titles={title_key(other["title"])},
        tok=tok, context_length=512, seed=0, wikihow_max=10, wikihow_dev=3, handwritten_repeat=2,
        oasst_dev_frac=0.5, no_system_frac=0.0,
    )
    train_text = " ".join(m["content"] for ex in train for m in ex["messages"])
    assert "limpiar la casa" not in train_text
    dev_wh = [ex for ex in dev if ex["source"] == "wikihow"]
    assert dev_wh and all("limpiar la casa" in ex["messages"][1]["content"] or
                          "limpiar la casa" in ex["messages"][2]["content"] for ex in dev_wh)
    # an oasst tree never spans train and dev
    tr_trees = {ex.get("tree_id") for ex in train if ex["source"] == "oasst2"}
    dv_trees = {ex.get("tree_id") for ex in dev if ex["source"] == "oasst2"}
    assert not (tr_trees & dv_trees)
    assert stats["train"]["handwritten"] == 2 * len(HANDWRITTEN)
    assert all(ex["messages"][0]["role"] == "system" for ex in train + dev)


def test_write_sft_h5(tok, tmp_path):
    convs = [{"source": "x", "messages": HANDWRITTEN[i]} for i in range(5)]
    path = tmp_path / "sft.h5"
    info = write_sft_h5(str(path), convs, tok, context_length=128)
    with h5py.File(path, "r") as f:
        assert f["tokens"].shape == f["loss_mask"].shape == (info["rows"], 128)
        assert f["loss_mask"][:].sum() == info["trained_tokens"] > 0
    assert info["examples"] == 5
