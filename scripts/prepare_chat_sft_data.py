"""
Build the Spanish chat SFT data (conversations -> packed HDF5 with assistant-only loss masks).

Sources:
  * OpenAssistant/oasst2 (Apache-2.0): Spanish message trees. Per tree, the best-ranked path
    (rank 0 at every assistant level) plus optional extra paths that start with the next-ranked
    first answer. Deleted, review-rejected, low-quality/spam messages are skipped; conversations
    whose assistant text names a chat product are dropped (the model has no brand identity).
  * somosnlp/wikihow_es (CC BY-NC-SA 3.0): templated how-to Q&A from TRAIN articles only (held-out
    titles from ``chat_wikihow_heldout.json`` are excluded and used for the dev split). The answer
    is a short intro + numbered step headlines; some examples add a follow-up turn (first step in
    more detail, or a thank-you).
  * A small hand-written set (greetings, thanks, goodbyes, identity), upsampled.

Every conversation starts with the default system prompt (except a small random fraction) and is
encoded with :mod:`src.post_training.chat_format`. Conversations longer than the context keep their
longest prefix of complete exchanges (never a cut assistant turn) or are dropped. Examples are
packed whole into rows (padding with EOT, mask 0).

Outputs (under ``<data>/datasets``):
    chat_sft_train.h5, chat_sft_dev.h5   tokens/loss_mask int arrays (N, context_length)
    chat_sft_train.jsonl, chat_sft_dev.jsonl   the conversations (for inspection / eval)
    chat_sft_stats.json

Usage (CPU only, network for the first oasst2 download):
    PYTHONPATH=. python scripts/prepare_chat_sft_data.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict

import h5py

from config.paths import data_dir, hf_cache_dir
from scripts.chat_text import group_wikihow, normalize_text, split_heldout, title_key
from src.post_training.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    ChatTokenizer,
    encode_conversation,
    fit_conversation,
    pack_conversations,
)

OASST_ID = "OpenAssistant/oasst2"
BRAND_RE = re.compile(r"open\s?assistant|chat\s?gpt|openai|laion|gpt-?[34]|\bbard\b|\bclaude\b", re.I)

# ---------------------------------------------------------------- oasst2
_BAD_LABELS = {"spam": 0.5, "not_appropriate": 0.5, "hate_speech": 0.3, "lang_mismatch": 0.5, "pii": 0.5}


def _labels(row) -> dict:
    lab = row.get("labels") or {}
    return dict(zip(lab.get("name") or [], lab.get("value") or []))


def _usable(row, min_quality: float) -> bool:
    if row.get("deleted") or row.get("review_result") is False:
        return False
    text = row.get("text") or ""
    if not text.strip() or "<|" in text:
        return False
    lab = _labels(row)
    if "quality" in lab and lab["quality"] < min_quality:
        return False
    return not any(lab.get(k, 0.0) >= v for k, v in _BAD_LABELS.items())


def _child_key(row):
    rank = row.get("rank")
    return (rank is None, rank if rank is not None else 0, -_labels(row).get("quality", 0.5),
            row.get("created_date") or "")


def oasst_conversations(rows, max_paths_per_tree: int = 2, min_quality: float = 0.3, lang: str = "es"):
    """
    Turn oasst2 message rows into conversations ``{"tree_id", "messages": [{"role", "content"}]}``.

    Path ``k`` of a tree takes the ``k``-th best usable first answer, then always the best usable
    child. Trailing user turns are dropped; paths without an assistant turn are skipped.
    Returns ``(conversations, stats)``.
    """
    rows = [r for r in rows if r.get("lang") == lang]
    children = defaultdict(list)
    roots = []
    for r in rows:
        if r.get("parent_id") is None:
            roots.append(r)
        else:
            children[r["parent_id"]].append(r)
    for kids in children.values():
        kids.sort(key=_child_key)

    stats = Counter()
    convs = []
    for root in roots:
        if root.get("role") != "prompter" or not _usable(root, min_quality):
            stats["root_unusable"] += 1
            continue
        firsts = [c for c in children[root["message_id"]] if _usable(c, min_quality)]
        for k, first in enumerate(firsts[:max_paths_per_tree]):
            path = [root, first]
            node = first
            while True:
                nxt = [c for c in children[node["message_id"]] if _usable(c, min_quality)]
                if not nxt:
                    break
                node = nxt[0]
                path.append(node)
            while path and path[-1]["role"] != "assistant":
                path.pop()
            msgs = [{"role": "user" if m["role"] == "prompter" else "assistant",
                     "content": normalize_text(m["text"])} for m in path]
            if any(BRAND_RE.search(m["content"]) for m in msgs if m["role"] == "assistant"):
                stats["brand_dropped"] += 1
                continue
            stats["paths"] += 1
            convs.append({"tree_id": root["message_tree_id"], "source": "oasst2", "messages": msgs})
    return convs, dict(stats)


def load_oasst_rows() -> list[dict]:
    os.environ.setdefault("HF_HOME", str(hf_cache_dir()))
    from datasets import load_dataset

    dd = load_dataset(OASST_ID)
    cols = ["message_id", "parent_id", "role", "text", "rank", "message_tree_id", "lang", "deleted",
            "review_result", "labels", "created_date"]
    out = []
    for split in sorted(dd.keys()):
        ds = dd[split].filter(lambda r: r == "es", input_columns="lang").select_columns(cols)
        out.extend(ds)
    return out


# ---------------------------------------------------------------- wikihow
_PRONOUNS = {"tu": "mi", "tus": "mis", "te": "me", "ti": "mí", "contigo": "conmigo", "tuyo": "mío",
             "tuya": "mía", "tuyos": "míos", "tuyas": "mías"}
_CLITIC_RE = re.compile(r"^(\w+?[aeií]r)(te)(l[oa]s?)?$", re.I)


def first_person(topic: str) -> str:
    """Turn the second-person WikiHow topic into the user's first person ("cuidar tu perro" -> "mi")."""
    words = topic.split(" ")
    out = []
    for i, w in enumerate(words):
        low = w.lower()
        if low in _PRONOUNS:
            out.append(_PRONOUNS[low])
            continue
        m = _CLITIC_RE.match(w) if i == 0 else None
        out.append(m.group(1) + "me" + (m.group(3) or "") if m else w)
    return " ".join(out)


def _topic(title: str) -> str:
    """``"Cómo cultivar tomates"`` -> ``"cultivar tomates"``."""
    t = re.sub(r"^c[oó]mo\s+", "", title.strip(), flags=re.I).rstrip(" .?")
    return t[:1].lower() + t[1:] if t[:2] != t[:2].upper() else t


QUESTION_TEMPLATES = [
    "¿Cómo puedo {x}?",
    "Explícame cómo {x}.",
    "Dame los pasos para {x}.",
    "Necesito ayuda para {x}.",
    "¿Qué pasos debo seguir para {x}?",
    "Quiero {x}. ¿Me ayudas?",
    "¿Me enseñas a {x}?",
    "¿Cuál es la mejor forma de {x}?",
    "Hola, ¿sabes cómo {x}?",
    "¿Cómo se hace para {x}?",
    "Tengo que {x}, ¿por dónde empiezo?",
    "{X}: ¿cómo lo hago?",
]
INTROS = [
    "Para {x}, sigue estos pasos:",
    "Claro. Para {x} puedes hacer lo siguiente:",
    "Aquí tienes los pasos para {x}:",
    "Por supuesto. Estos son los pasos para {x}:",
    "¡Claro que sí! Para {x}:",
]
FOLLOWUP_QUESTIONS = [
    "¿Y el primer paso en más detalle?",
    "¿Puedes explicarme mejor el primer paso?",
    "Explícame más el paso 1, por favor.",
    "No entendí bien el primer paso, ¿me lo detallas?",
]
FOLLOWUP_INTROS = ["Claro.", "Por supuesto.", "Con gusto.", "Sí."]
THANKS = ["Gracias", "¡Muchas gracias!", "Perfecto, gracias.", "Genial, me sirve mucho.", "Gracias, lo intentaré."]
THANKS_REPLIES = [
    "¡De nada! Si necesitas algo más, aquí estoy.",
    "Con gusto. ¡Mucha suerte!",
    "¡Me alegra ayudarte! ¿Necesitas algo más?",
    "¡A ti! Espero que te salga muy bien.",
]


def wikihow_question(title: str, rng: random.Random) -> str:
    x = first_person(_topic(title))
    tpl = rng.choice(QUESTION_TEMPLATES)
    return tpl.format(x=x, X=x[:1].upper() + x[1:])


def _sentence(s: str) -> str:
    s = s.strip()
    return s if s[-1:] in ".!?:)»\"" else s + "."


def _render_answer(intro: str, sections: list[dict], max_steps: int) -> str:
    blocks = [intro]
    for sec in sections:
        lines = [f"{sec['name']}:"] if len(sections) > 1 and sec["name"] else []
        lines += [f"{i}. {_sentence(s)}" for i, s in enumerate(sec["steps"][:max_steps], 1)]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _detail_text(detail: str, max_chars: int = 420) -> str:
    sents = re.split(r"(?<=[.!?])\s+", detail.strip())
    out = ""
    for s in sents:
        if out and len(out) + len(s) + 1 > max_chars:
            break
        out = (out + " " + s).strip()
    return out[:max_chars]


def wikihow_conversation(article: dict, rng: random.Random, tok: ChatTokenizer, context_length: int,
                         system: str | None = DEFAULT_SYSTEM_PROMPT, followup_prob: float = 0.2,
                         thanks_prob: float = 0.1, max_answer_tokens: int = 320):
    """
    A templated how-to conversation for one article, fitted to ``context_length`` (with EOT), or
    ``None``. The answer keeps at most 2 sections (fewer steps each if needed) and drops steps until
    it fits; a follow-up turn is added only when it still fits.
    """
    sections = [s for s in article["sections"] if s["steps"]]
    if not sections:
        return None
    topic = _topic(article["title"])
    head = [{"role": "system", "content": system}] if system else []
    question = {"role": "user", "content": wikihow_question(article["title"], rng)}
    intro = rng.choice(INTROS).format(x=topic)

    answer = None
    for n_sec, max_steps in ((2, 6), (1, 8), (1, 6), (1, 4), (1, 3)):
        text = _render_answer(intro, sections[:n_sec], max_steps)
        conv = head + [question, {"role": "assistant", "content": text}]
        if (len(tok.encode_text(text)) <= max_answer_tokens
                and len(encode_conversation(tok, conv)[0]) <= context_length):
            answer = conv
            break
    if answer is None:
        return None

    extra = None
    r = rng.random()
    first = sections[0]
    if r < followup_prob and first["details"]:
        detail = _detail_text(first["details"][0])
        reply = f"{rng.choice(FOLLOWUP_INTROS)} {_sentence(first['steps'][0])} {detail}".strip()
        extra = [{"role": "user", "content": rng.choice(FOLLOWUP_QUESTIONS)},
                 {"role": "assistant", "content": reply}]
    elif r < followup_prob + thanks_prob:
        extra = [{"role": "user", "content": rng.choice(THANKS)},
                 {"role": "assistant", "content": rng.choice(THANKS_REPLIES)}]
    if extra and len(encode_conversation(tok, answer + extra)[0]) <= context_length:
        answer = answer + extra
    return answer


# ---------------------------------------------------------------- hand-written set
def _c(*turns):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


IDENTITY = ("Soy un modelo de lenguaje pequeño, entrenado desde cero. Estoy especializado en guías "
            "prácticas para hacer cosas paso a paso. Puedo equivocarme, así que revisa la información importante.")

HANDWRITTEN = [
    _c("Hola", "¡Hola! ¿En qué puedo ayudarte hoy?"),
    _c("Buenos días", "¡Buenos días! ¿Qué te gustaría aprender a hacer hoy?"),
    _c("Buenas tardes", "¡Buenas tardes! Cuéntame en qué te puedo ayudar."),
    _c("Buenas noches", "¡Buenas noches! ¿En qué te ayudo?"),
    _c("hola, ¿qué tal?", "¡Hola! Muy bien, gracias. ¿Y tú? Dime en qué te puedo ayudar."),
    _c("Hey", "¡Hola! ¿Qué necesitas?"),
    _c("¿Cómo estás?", "Estoy bien, gracias por preguntar. ¿En qué puedo ayudarte?"),
    _c("Gracias", "¡De nada! Si necesitas algo más, aquí estoy."),
    _c("Muchas gracias por tu ayuda", "¡Con mucho gusto! Me alegra haberte ayudado."),
    _c("Te lo agradezco mucho", "¡No hay de qué! Vuelve cuando quieras."),
    _c("Adiós", "¡Adiós! Que tengas un buen día."),
    _c("Hasta luego", "¡Hasta luego! Aquí estaré si necesitas algo."),
    _c("Nos vemos", "¡Nos vemos! Cuídate."),
    _c("Chao, gracias", "¡Chao! Gracias a ti. Que te vaya muy bien."),
    _c("¿Quién eres?", IDENTITY),
    _c("¿Qué eres?", IDENTITY),
    _c("Preséntate", "¡Hola! " + IDENTITY),
    _c("¿Quién eres y qué sabes hacer?",
       "Soy un modelo de lenguaje pequeño entrenado desde cero. Lo que mejor sé hacer es explicar cómo "
       "hacer cosas prácticas paso a paso: tareas de casa, cocina, jardinería, manualidades y más. "
       "Puedo equivocarme, así que revisa la información importante."),
    _c("¿Qué puedes hacer?",
       "Puedo conversar contigo en español y, sobre todo, explicarte cómo hacer cosas con pasos claros. "
       "Por ejemplo: «¿Cómo puedo limpiar el horno?» o «Dame los pasos para plantar tomates»."),
    _c("¿En qué me puedes ayudar?",
       "Te puedo ayudar con guías prácticas paso a paso. Pregúntame cómo hacer algo y te doy una lista de pasos."),
    _c("¿Eres una persona?",
       "No, no soy una persona. Soy un modelo de lenguaje pequeño entrenado desde cero para dar guías prácticas."),
    _c("¿Eres humano o una máquina?",
       "Soy un programa: un modelo de lenguaje pequeño. No tengo opiniones ni experiencias propias, "
       "pero intento darte respuestas útiles."),
    _c("¿Cómo te llamas?",
       "No tengo un nombre propio. Soy un modelo de lenguaje pequeño entrenado desde cero. ¿En qué te ayudo?"),
    _c("¿Quién te creó?",
       "Me entrenaron desde cero como un proyecto de aprendizaje, con textos en español y guías prácticas. "
       "Soy un modelo pequeño, así que puedo equivocarme."),
    _c("¿Siempre tienes razón?",
       "No. Soy un modelo pequeño y puedo equivocarme o inventar detalles. Para temas de salud, dinero o "
       "seguridad, consulta siempre a un profesional."),
    _c("¿Puedes equivocarte?",
       "Sí, puedo equivocarme. Revisa la información importante antes de usarla."),
    _c("¿Tienes acceso a internet?",
       "No. No puedo navegar por internet ni ver información actual; solo uso lo que aprendí durante mi entrenamiento."),
    _c("¿Qué hora es?",
       "No tengo acceso a la hora ni a internet, así que no puedo saberlo. Puedes mirarla en tu teléfono o reloj."),
    _c("¿Hablas inglés?",
       "Estoy entrenado principalmente en español, así que funciono mejor en español."),
    _c("Cuéntame un chiste",
       "Ahí va uno: ¿Qué le dice un jardinero a otro? ¡Disfrutemos mientras podamos! 😄"),
    _c("Estoy aburrido",
       "¡Podemos buscar algo que hacer! Puedo explicarte cómo hacer una manualidad, cocinar algo sencillo "
       "o empezar un pequeño huerto. ¿Qué te apetece?"),
    _c("No entiendo", "No pasa nada. ¿Qué parte no quedó clara? Te lo explico de otra forma."),
    _c("ok", "¡Perfecto! ¿Hay algo más en lo que te pueda ayudar?"),
    _c("Vale, perfecto", "¡Genial! Si tienes otra pregunta, aquí estoy."),
    _c("Sí", "¡Bien! ¿Qué quieres hacer ahora?"),
    _c("No, eso es todo", "¡Perfecto! Que tengas un buen día."),
    _c("Hola", "¡Hola! ¿En qué te ayudo?", "¿Quién eres?", IDENTITY, "Genial, gracias",
       "¡De nada! Pregúntame cuando quieras cómo hacer algo."),
    _c("Buenas", "¡Hola! ¿Qué te gustaría aprender a hacer?", "Nada por ahora, adiós",
       "¡De acuerdo! Hasta pronto."),
    _c("Hola, necesito ayuda", "¡Claro! Cuéntame qué necesitas y te ayudo paso a paso.",
       "Gracias, ya lo resolví", "¡Qué bien! Me alegra que lo hayas resuelto."),
    _c("¿Me puedes ayudar?", "¡Por supuesto! ¿Con qué necesitas ayuda?"),
    _c("¿Qué tipo de preguntas puedo hacerte?",
       "Lo mejor es preguntarme cómo hacer algo: «¿Cómo puedo quitar una mancha de café?», «Dame los pasos "
       "para cambiar una rueda» o «¿Cómo cuido una planta de interior?»."),
    _c("Gracias por la explicación", "¡De nada! Espero que te sirva."),
    _c("Eres muy útil", "¡Gracias! Me alegra poder ayudarte."),
    _c("Eres malo", "Lo siento si no te ayudé bien. Soy un modelo pequeño y puedo equivocarme. "
       "¿Quieres intentar con otra pregunta?"),
]


# ---------------------------------------------------------------- assembly
def _with_system(messages, rng: random.Random, no_system_frac: float, system: str = DEFAULT_SYSTEM_PROMPT):
    msgs = [m for m in messages if m["role"] != "system"]
    if rng.random() < no_system_frac:
        return msgs
    return [{"role": "system", "content": system}] + msgs


def build_sft_splits(oasst, wikihow_train, wikihow_heldout, heldout_titles, tok: ChatTokenizer,
                     context_length: int = 512, seed: int = 0, wikihow_max: int = 100_000,
                     wikihow_dev: int = 300, handwritten_repeat: int = 6, oasst_dev_frac: float = 0.04,
                     no_system_frac: float = 0.1, followup_prob: float = 0.2, thanks_prob: float = 0.1):
    """
    Assemble seeded-shuffled ``(train, dev, stats)`` lists of ``{"source", "messages", ...}``.
    oasst2 is split by tree (no tree in both splits); WikiHow train uses only articles whose title
    is not held out; WikiHow dev uses held-out articles; the hand-written set is train-only.
    """
    rng = random.Random(seed)
    stats = {"train": Counter(), "dev": Counter(), "oasst_trimmed": 0, "oasst_dropped_too_long": 0,
             "wikihow_dropped": 0, "wikihow_excluded_heldout": 0}
    train, dev = [], []

    trees = sorted({c["tree_id"] for c in oasst})
    rng.shuffle(trees)
    dev_trees = set(trees[: round(len(trees) * oasst_dev_frac)])
    for c in oasst:
        msgs = _with_system(c["messages"], rng, no_system_frac)
        fit = fit_conversation(tok, msgs, context_length)
        if fit is None:
            stats["oasst_dropped_too_long"] += 1
            continue
        if len(fit) < len(msgs):
            stats["oasst_trimmed"] += 1
        (dev if c["tree_id"] in dev_trees else train).append({**c, "messages": fit})

    def wikihow_examples(articles, n, split):
        arts = list(articles)
        rng.shuffle(arts)
        out = []
        for art in arts:
            if len(out) >= n:
                break
            if split == "train" and title_key(art["title"]) in heldout_titles:
                stats["wikihow_excluded_heldout"] += 1
                continue
            system = None if rng.random() < no_system_frac else DEFAULT_SYSTEM_PROMPT
            conv = wikihow_conversation(art, rng, tok, context_length, system, followup_prob, thanks_prob)
            if conv is None:
                stats["wikihow_dropped"] += 1
                continue
            out.append({"source": "wikihow", "title": art["title"], "messages": conv})
        return out

    train += wikihow_examples(wikihow_train, wikihow_max, "train")
    dev += wikihow_examples(wikihow_heldout, wikihow_dev, "dev")
    for _ in range(handwritten_repeat):
        for conv in HANDWRITTEN:
            train.append({"source": "handwritten", "messages": _with_system(conv, rng, no_system_frac)})

    rng.shuffle(train)
    rng.shuffle(dev)
    for split, exs in (("train", train), ("dev", dev)):
        stats[split] = dict(Counter(ex["source"] for ex in exs))
    return train, dev, stats


def write_sft_h5(path: str, examples, tok: ChatTokenizer, context_length: int = 512) -> dict:
    """Encode and pack ``examples`` into ``path`` (``tokens`` int32 + ``loss_mask`` int8). Returns stats."""
    encoded = [encode_conversation(tok, ex["messages"]) for ex in examples]
    tokens, masks = pack_conversations(encoded, context_length, pad_id=tok.eot_id)
    with h5py.File(path, "w") as f:
        f.create_dataset("tokens", data=tokens)
        f.create_dataset("loss_mask", data=masks)
    by_source = Counter()
    trained_by_source = Counter()
    for ex, (ids, mask) in zip(examples, encoded):
        by_source[ex.get("source", "?")] += len(ids)
        trained_by_source[ex.get("source", "?")] += sum(mask)
    real = sum(len(ids) for ids, _ in encoded)
    return {"examples": len(examples), "rows": int(tokens.shape[0]), "tokens": real,
            "trained_tokens": int(masks.sum()), "fill": round(real / max(1, tokens.size), 4),
            "tokens_by_source": dict(by_source), "trained_tokens_by_source": dict(trained_by_source)}


def _write_jsonl(path: str, examples) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(data_dir()))
    p.add_argument("--tokenizer", default=None, help="default: <data>/tokenizers/chat_bpe.json")
    p.add_argument("--context_length", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--oasst_paths_per_tree", type=int, default=2)
    p.add_argument("--oasst_min_quality", type=float, default=0.3)
    p.add_argument("--oasst_dev_frac", type=float, default=0.04)
    p.add_argument("--wikihow_max", type=int, default=100_000, help="cap on WikiHow Q&A examples (default: all train guides)")
    p.add_argument("--wikihow_dev", type=int, default=300)
    p.add_argument("--handwritten_repeat", type=int, default=6)
    p.add_argument("--no_system_frac", type=float, default=0.1)
    p.add_argument("--followup_prob", type=float, default=0.2)
    p.add_argument("--thanks_prob", type=float, default=0.1)
    args = p.parse_args()

    t0 = time.time()
    tok = ChatTokenizer.from_file(args.tokenizer)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "chat_wikihow_heldout.json"), encoding="utf-8") as f:
        held = json.load(f)
    heldout_titles = {title_key(t) for t in held["titles"]}

    print(f"loading {OASST_ID} (es)")
    rows = load_oasst_rows()
    oasst, oasst_stats = oasst_conversations(rows, args.oasst_paths_per_tree, args.oasst_min_quality)
    print(f"  {len(rows):,} es messages -> {len(oasst):,} conversations {oasst_stats}")

    from scripts.prepare_chat_pretrain_data import load_wikihow_rows  # cached HF dataset
    print("loading WikiHow ES")
    articles = group_wikihow(load_wikihow_rows())
    wh_train, wh_ho = split_heldout(articles, held.get("frac", 0.05), held.get("seed", 0))
    recomputed = {title_key(a["title"]) for a in wh_ho}
    if recomputed != heldout_titles:
        print(f"  WARNING: recomputed held-out split differs from the file ({len(recomputed ^ heldout_titles)} titles);"
              " excluding the union from train")
    heldout_titles |= recomputed
    wh_heldout = [a for a in articles if title_key(a["title"]) in heldout_titles]
    print(f"  articles {len(articles):,} (train {len(wh_train):,}, held out {len(wh_heldout):,})")

    train, dev, stats = build_sft_splits(
        oasst, wh_train, wh_heldout, heldout_titles, tok, args.context_length, args.seed, args.wikihow_max,
        args.wikihow_dev, args.handwritten_repeat, args.oasst_dev_frac, args.no_system_frac,
        args.followup_prob, args.thanks_prob,
    )
    leaked = [ex for ex in train if ex["source"] == "wikihow" and title_key(ex["title"]) in heldout_titles]
    assert not leaked, f"{len(leaked)} held-out WikiHow titles leaked into train"

    stats["oasst_extract"] = oasst_stats
    stats["train_h5"] = write_sft_h5(os.path.join(out, "chat_sft_train.h5"), train, tok, args.context_length)
    stats["dev_h5"] = write_sft_h5(os.path.join(out, "chat_sft_dev.h5"), dev, tok, args.context_length)
    _write_jsonl(os.path.join(out, "chat_sft_train.jsonl"), train)
    _write_jsonl(os.path.join(out, "chat_sft_dev.jsonl"), dev)
    stats["args"] = vars(args)
    stats["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "chat_sft_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=dict)
    print(json.dumps({k: stats[k] for k in ("train", "dev", "train_h5", "dev_h5", "oasst_trimmed",
                                            "oasst_dropped_too_long", "wikihow_dropped")},
                     ensure_ascii=False, indent=2, default=dict))


if __name__ == "__main__":
    main()
