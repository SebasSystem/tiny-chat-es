"""
Tiny local web server for the Spanish chat model (standard library HTTP only).

Serves the single-page chat UI from ``web/`` and a small JSON API. The server is stateless: the
browser keeps conversations in localStorage and sends the full history on every request. The model
is loaded once at startup and generation is serialized with a lock.

Real model (from the repo root):
    PYTHONPATH=. python web/server.py --ckpt data/ckpts/chat_sft.pt
UI development without a checkpoint/GPU (canned echo replies, no torch import):
    python web/server.py --stub
Then open http://127.0.0.1:8000

API:
    GET  /api/health -> {"status", "model_loaded", "model_name", "params"}
    POST /api/chat   {"messages": [{"role": "user"|"assistant", "content": str}, ...],
                      "temperature"?, "top_p"?, "max_new_tokens"?,
                      "top_k"? (0 = disabled), "repetition_penalty"?, "seed"?} -> {"reply": str}
    Omitted (or null) sampling fields use the server defaults from the command line.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent

MAX_BODY_BYTES = 256 * 1024
MAX_MESSAGES = 64
MAX_MESSAGE_CHARS = 4000
MAX_NEW_TOKENS_LIMIT = 512
MAX_TOP_K = 500
MAX_SEED = 2 ** 53 - 1  # largest integer a browser can send exactly
ALLOWED_ROLES = ("user", "assistant")
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class BadRequest(ValueError):
    """Client input error (mapped to HTTP 400)."""


# --- backends --------------------------------------------------------------------------------------

class StubBackend:
    """No model: canned Spanish echo so the UI can be developed without a checkpoint or GPU."""

    model_name = "Tiny Chat (stub)"
    params = 0

    def generate(self, messages, *, temperature=None, top_p=None, max_new_tokens=None, top_k=None,
                 repetition_penalty=None, seed=None) -> str:
        last = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        reply = ("(modo stub) Recibí tu mensaje:\n\n" f"«{last}»\n\n"
                 "1. Este es un paso de ejemplo.\n2. Este es otro paso de ejemplo.")
        received = [(name, value) for name, value in (
            ("temperatura", temperature), ("top_p", top_p),
            ("top_k", "desactivado" if top_k == 0 else top_k), ("repetición", repetition_penalty),
            ("máx. tokens", max_new_tokens), ("semilla", seed)) if value is not None]
        if received:  # echo the settings so the UI/demo can show they reached the server
            reply += "\n\nAjustes recibidos: " + ", ".join(
                f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in received)
        return reply


class ModelBackend:
    """Loads the chat checkpoint once (reusing scripts/chat_cli.py) and generates replies."""

    def __init__(self, ckpt: str, device: str, config: str | None = None, tokenizer: str | None = None,
                 system: str | None = None, temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50,
                 repetition_penalty: float = 1.1, max_new_tokens: int = 256):
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from scripts.chat_cli import (
            generate_reply,
            load_chat_model,
            resolve_tokenizer_path,
        )
        from src.post_training.chat_format import DEFAULT_SYSTEM_PROMPT, ChatTokenizer

        self._generate_reply = generate_reply
        self.tok = ChatTokenizer.from_file(resolve_tokenizer_path(ckpt, tokenizer))
        self.model, cfg = load_chat_model(ckpt, device, config)
        self.context_length = cfg["context_length"]
        self.device = device
        self.params = int(sum(p.numel() for p in self.model.parameters()))
        self.model_name = f"{Path(ckpt).stem} · {self.params / 1e6:.0f}M"
        self.system = DEFAULT_SYSTEM_PROMPT if system is None else (system or None)
        self.defaults = {"temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens}
        self.top_k, self.repetition_penalty = top_k, repetition_penalty

    def generate(self, messages, *, temperature=None, top_p=None, max_new_tokens=None, top_k=None,
                 repetition_penalty=None, seed=None) -> str:
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + list(messages)
        if top_k is None:
            top_k = self.top_k
        top_k = top_k or None  # 0 disables top-k filtering
        return self._generate_reply(
            self.model, self.tok, msgs,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else self.defaults["max_new_tokens"],
            temperature=temperature if temperature is not None else self.defaults["temperature"],
            top_p=top_p if top_p is not None else self.defaults["top_p"],
            top_k=top_k,
            repetition_penalty=repetition_penalty if repetition_penalty is not None else self.repetition_penalty,
            seed=seed, context_length=self.context_length, device=self.device)


# --- app logic (pure, testable without sockets) ----------------------------------------------------

def _number(body: dict, key: str, lo: float, hi: float, *, lo_open: bool = False):
    if key not in body or body[key] is None:
        return None
    v = body[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest(f"'{key}' must be a number")
    if v > hi or v < lo or (lo_open and v == lo):
        raise BadRequest(f"'{key}' out of range")
    return float(v)


def _integer(body: dict, key: str, lo: int, hi: int):
    if key not in body or body[key] is None:
        return None
    v = body[key]
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise BadRequest(f"'{key}' must be an integer in {lo}..{hi}")
    return v


def parse_chat_request(raw: bytes) -> tuple[list[dict], dict]:
    """Validate a /api/chat body. Returns ``(messages, sampling kwargs)`` or raises :class:`BadRequest`."""
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BadRequest("body must be valid UTF-8 JSON") from None
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty list")
    if len(messages) > MAX_MESSAGES:
        raise BadRequest(f"too many messages (max {MAX_MESSAGES})")
    clean = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ALLOWED_ROLES:
            raise BadRequest("each message needs role 'user' or 'assistant'")
        content = m.get("content")
        if not isinstance(content, str):
            raise BadRequest("message content must be a string")
        if len(content) > MAX_MESSAGE_CHARS:
            raise BadRequest(f"message too long (max {MAX_MESSAGE_CHARS} characters)")
        clean.append({"role": m["role"], "content": content})
    if clean[-1]["role"] != "user" or not clean[-1]["content"].strip():
        raise BadRequest("the last message must be a non-empty user message")

    sampling = {"temperature": _number(body, "temperature", 0.0, 2.0),
                "top_p": _number(body, "top_p", 0.0, 1.0, lo_open=True)}
    mnt = body.get("max_new_tokens")
    if mnt is not None and (isinstance(mnt, bool) or not isinstance(mnt, int)
                            or not 1 <= mnt <= MAX_NEW_TOKENS_LIMIT):
        raise BadRequest(f"'max_new_tokens' must be an integer in 1..{MAX_NEW_TOKENS_LIMIT}")
    sampling["max_new_tokens"] = mnt
    sampling["top_k"] = _integer(body, "top_k", 0, MAX_TOP_K)
    sampling["repetition_penalty"] = _number(body, "repetition_penalty", 1.0, 2.0)
    sampling["seed"] = _integer(body, "seed", 0, MAX_SEED)
    return clean, sampling


class ChatApp:
    """Request handling independent of the HTTP transport."""

    def __init__(self, backend, web_dir: Path = WEB_DIR):
        self.backend = backend
        self.web_dir = Path(web_dir).resolve()
        self.lock = threading.Lock()

    def health(self) -> dict:
        return {"status": "ok", "model_loaded": self.backend is not None,
                "model_name": getattr(self.backend, "model_name", None),
                "params": int(getattr(self.backend, "params", 0))}

    def chat(self, raw: bytes) -> tuple[int, dict]:
        try:
            messages, sampling = parse_chat_request(raw)
        except BadRequest as e:
            return 400, {"error": str(e)}
        try:
            with self.lock:
                reply = self.backend.generate(messages, **sampling)
        except Exception as e:  # noqa: BLE001 - surface generation failures to the UI
            return 500, {"error": f"generation failed: {type(e).__name__}"}
        return 200, {"reply": reply}

    def resolve_static(self, url_path: str) -> Path | None:
        """Map a URL path to a file inside ``web_dir`` (allow-listed types only), else ``None``."""
        path = unquote(urlsplit(url_path).path)
        if path in ("", "/"):
            path = "/index.html"
        rel = path.lstrip("/")
        if not rel or "\\" in rel or ":" in rel or "\x00" in rel or any(p in ("..", ".") for p in rel.split("/")):
            return None
        if Path(rel).suffix.lower() not in STATIC_TYPES:
            return None
        target = (self.web_dir / rel).resolve()
        if not target.is_relative_to(self.web_dir) or not target.is_file():
            return None
        return target


# --- HTTP transport --------------------------------------------------------------------------------

def make_handler(app: ChatApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "TinyChat/1.0"

        def log_message(self, fmt, *args):  # quieter than the default stderr access log
            if os.environ.get("TINYCHAT_ACCESS_LOG"):
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, payload: dict, extra: dict | None = None):
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", extra)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/health":
                return self._json(200, app.health())
            if path.startswith("/api/"):
                return self._json(404, {"error": "not found"})
            target = app.resolve_static(self.path)
            if target is None:
                return self._json(404, {"error": "not found"})
            self._send(200, target.read_bytes(),
                       STATIC_TYPES.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0]
                       or "application/octet-stream")

        def do_POST(self):
            path = urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"error": "bad Content-Length"})
            if length > MAX_BODY_BYTES:
                if length <= 8 * MAX_BODY_BYTES:  # drain so the client sees the response, not a reset
                    self.rfile.read(length)
                self.close_connection = True
                return self._json(413, {"error": "request body too large"}, {"Connection": "close"})
            raw = self.rfile.read(length) if length > 0 else b""
            if path != "/api/chat":
                return self._json(404, {"error": "not found"})
            status, payload = app.chat(raw)
            self._json(status, payload)

        def _not_allowed(self):
            self.close_connection = True
            self._json(405, {"error": "method not allowed"}, {"Allow": "GET, POST", "Connection": "close"})

        do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_TRACE = do_CONNECT = _not_allowed

    return Handler


def make_server(app: ChatApp, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    httpd.daemon_threads = True
    return httpd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--ckpt", default=os.path.join("data", "ckpts", "chat_sft.pt"),
                   help=".pt checkpoint, or a Hugging Face export dir / .safetensors (scripts/export_hf.py)")
    p.add_argument("--config", default=None, help="model config JSON if the ckpt has none")
    p.add_argument("--tokenizer", default=None, help="default: chat_bpe.json of an export dir, else <data>/tokenizers/chat_bpe.json")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--system", default=None, help="system prompt ('' for none; default: built-in)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--repetition_penalty", type=float, default=1.1)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--stub", action="store_true", help="no model: canned echo replies (UI development)")
    args = p.parse_args()

    if args.stub:
        backend = StubBackend()
    else:
        import torch

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"loading {args.ckpt} on {device} ...", flush=True)
        backend = ModelBackend(args.ckpt, device, args.config, args.tokenizer, args.system, args.temperature,
                               args.top_p, args.top_k, args.repetition_penalty, args.max_new_tokens)
    httpd = make_server(ChatApp(backend), "127.0.0.1", args.port)
    print(f"{backend.model_name} ready -> http://127.0.0.1:{args.port}  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
