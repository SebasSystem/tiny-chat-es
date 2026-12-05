"""Tests for scripts/chat_cli.py: generation (stops at <|end|>), sampling, history truncation (CPU only)."""

from __future__ import annotations

import pytest
import torch

from scripts.prepare_chat_pretrain_data import train_chat_tokenizer
from scripts.chat_cli import ChatSession, generate_reply, load_chat_model, sample_next_token
from src.models.transformer import Transformer
from src.post_training.chat_format import ChatTokenizer
from src.post_training.utils import save_stage_ckpt

CORPUS = ["Hola, ¿cómo estás? Muy bien, gracias. Para cultivar tomates, riega a diario."] * 40


@pytest.fixture(scope="module")
def tok():
    return ChatTokenizer(train_chat_tokenizer(iter(CORPUS), vocab_size=300))


class ScriptedModel(torch.nn.Module):
    """Emits a fixed token sequence (one per forward call), then repeats the last one."""

    def __init__(self, vocab: int, script: list[int]):
        super().__init__()
        self.vocab, self.script, self.calls, self.seen = vocab, script, 0, []
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, idx):
        self.seen.append(idx.shape[1])
        tok_id = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        logits = torch.full((idx.shape[0], idx.shape[1], self.vocab), -1e4)
        logits[:, -1, tok_id] = 1e4
        return logits, None


def test_generate_stops_at_end(tok):
    hola = tok.encode_text("Hola")
    model = ScriptedModel(tok.vocab_size, hola + [tok.end_id] + hola)
    out = generate_reply(model, tok, [{"role": "user", "content": "x"}], max_new_tokens=50,
                         temperature=0.0, context_length=64)
    assert out == "Hola"
    assert model.calls == len(hola) + 1


def test_generate_respects_max_new_tokens(tok):
    model = ScriptedModel(tok.vocab_size, tok.encode_text("a"))
    out = generate_reply(model, tok, [{"role": "user", "content": "x"}], max_new_tokens=5,
                         temperature=0.0, context_length=64)
    assert model.calls == 5 and len(out) > 0


def test_sample_next_token_filters():
    logits = torch.tensor([0.0, 5.0, 4.0, -1.0])
    assert sample_next_token(logits, [], temperature=0.0) == 1
    # repetition penalty demotes the previously generated top token
    assert sample_next_token(logits, [1], temperature=0.0, repetition_penalty=10.0) == 2
    g = torch.Generator().manual_seed(0)
    picks = {sample_next_token(logits, [], temperature=1.0, top_k=2, generator=g) for _ in range(50)}
    assert picks <= {1, 2}
    picks = {sample_next_token(logits, [], temperature=1.0, top_p=0.5, generator=g) for _ in range(50)}
    assert picks == {1}


def test_tiny_random_model_generates_on_cpu(tok, tmp_path):
    cfg = {"n_head": 2, "n_embed": 32, "context_length": 64, "vocab_size": tok.vocab_size, "n_blocks": 1,
           "norm": "rmsnorm", "mlp": "swiglu", "pos": "rope", "attn": "sdpa", "tie_embeddings": True}
    torch.manual_seed(0)
    model = Transformer(n_head=2, n_embed=32, context_length=64, vocab_size=tok.vocab_size, N_BLOCKS=1,
                        norm="rmsnorm", mlp="swiglu", pos="rope", attn="sdpa", tie_embeddings=True)
    ckpt = tmp_path / "tiny.pt"
    save_stage_ckpt(str(ckpt), model, None, stage="sft", cfg=cfg, step=0)
    loaded, loaded_cfg = load_chat_model(str(ckpt), "cpu")
    assert loaded_cfg["context_length"] == 64 and not loaded.training
    msgs = [{"role": "user", "content": "Hola " * 40}]  # longer than the context: history is truncated
    a = generate_reply(loaded, tok, msgs, max_new_tokens=8, temperature=0.8, top_p=0.9, top_k=20,
                       repetition_penalty=1.1, seed=3, context_length=64)
    b = generate_reply(loaded, tok, msgs, max_new_tokens=8, temperature=0.8, top_p=0.9, top_k=20,
                       repetition_penalty=1.1, seed=3, context_length=64)
    assert isinstance(a, str) and a == b  # seeded -> reproducible


def test_session_history_truncates_oldest_turns(tok):
    hola = tok.encode_text("Hola")
    model = ScriptedModel(tok.vocab_size, hola + [tok.end_id])
    sess = ChatSession(model, tok, context_length=40, max_new_tokens=8, system="Sé breve.",
                       temperature=0.0)
    for i in range(6):
        model.calls = 0
        assert sess.ask(f"pregunta número {i} sobre tomates") == "Hola"
    assert len(sess.messages) == 1 + 12
    # every prompt fed to the model fits the context window
    assert max(model.seen) <= 40
    prompt = sess.prompt_messages()
    assert prompt[0]["role"] == "system" and len(prompt) < len(sess.messages)
    sess.reset()
    assert sess.messages == [{"role": "system", "content": "Sé breve."}]
