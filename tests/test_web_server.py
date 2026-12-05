"""Tests for web/server.py in stub mode (no torch model, no GPU): API, validation and static files."""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_server_module():
    spec = importlib.util.spec_from_file_location("web_server", ROOT / "web" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


server = _load_server_module()


@pytest.fixture()
def app():
    return server.ChatApp(server.StubBackend())


@pytest.fixture(scope="module")
def live():
    """A real stub-mode HTTP server on an ephemeral port."""
    httpd = server.make_server(server.ChatApp(server.StubBackend()), port=0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def _request(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, resp.getheader("Content-Type") or "", data


# --- ChatApp (pure logic) ---------------------------------------------------------------------------

def test_health_stub(app):
    h = app.health()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert "stub" in h["model_name"].lower()
    assert isinstance(h["params"], int)


def test_chat_stub_echoes_last_user_message(app):
    body = json.dumps({"messages": [{"role": "user", "content": "¿Cómo limpio el horno?"}]}).encode()
    status, payload = app.chat(body)
    assert status == 200
    assert "¿Cómo limpio el horno?" in payload["reply"]


def test_chat_multi_turn_ok(app):
    msgs = [{"role": "user", "content": "Hola"}, {"role": "assistant", "content": "¡Hola!"},
            {"role": "user", "content": "¿Cómo empiezo a meditar?"}]
    status, payload = app.chat(json.dumps({"messages": msgs, "temperature": 0.5, "top_p": 0.8,
                                           "max_new_tokens": 64}).encode())
    assert status == 200 and "meditar" in payload["reply"]


@pytest.mark.parametrize("body", [
    b"not json",
    b"[]",
    json.dumps({}).encode(),
    json.dumps({"messages": []}).encode(),
    json.dumps({"messages": "hola"}).encode(),
    json.dumps({"messages": [{"role": "system", "content": "x"}]}).encode(),
    json.dumps({"messages": [{"role": "bot", "content": "x"}]}).encode(),
    json.dumps({"messages": [{"role": "user", "content": 5}]}).encode(),
    json.dumps({"messages": [{"role": "user"}]}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "   "}]}).encode(),
    json.dumps({"messages": [{"role": "assistant", "content": "x"}]}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x" * (server.MAX_MESSAGE_CHARS + 1)}]}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}] * (server.MAX_MESSAGES + 1)}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}], "temperature": "hot"}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}], "temperature": 9}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}], "top_p": 0}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}], "max_new_tokens": 100000}).encode(),
    json.dumps({"messages": [{"role": "user", "content": "x"}], "max_new_tokens": True}).encode(),
])
def test_chat_rejects_bad_input(app, body):
    status, payload = app.chat(body)
    assert status == 400
    assert "error" in payload


def test_resolve_static_blocks_traversal(app):
    assert app.resolve_static("/") == server.WEB_DIR / "index.html"
    assert app.resolve_static("/styles.css") == server.WEB_DIR / "styles.css"
    assert app.resolve_static("/vendor/three/three.module.js") == server.WEB_DIR / "vendor" / "three" / "three.module.js"
    assert app.resolve_static("/vendor/../../README.md") is None
    for bad in ("/../README.md", "/..%2fREADME.md", "/%2e%2e/README.md", "/server.py", "/assets/../../x",
                "/C:/Windows/win.ini", "/missing.js"):
        assert app.resolve_static(bad) is None, bad


# --- HTTP layer -------------------------------------------------------------------------------------

def test_http_index_and_static(live):
    status, ctype, data = _request(live, "GET", "/")
    assert status == 200 and "text/html" in ctype and b"Tiny Chat" in data
    status, ctype, _ = _request(live, "GET", "/app.js")
    assert status == 200 and "javascript" in ctype
    status, ctype, _ = _request(live, "GET", "/styles.css")
    assert status == 200 and "text/css" in ctype
    status, ctype, data = _request(live, "GET", "/orb3d.js")
    assert status == 200 and "javascript" in ctype and b'from "three"' in data
    for old in ("/orb.js", "/neural-orb.js"):  # previous orb versions removed
        status, _, _ = _request(live, "GET", old)
        assert status == 404, old


def test_http_vendored_three_served_as_javascript(live):
    status, ctype, data = _request(live, "GET", "/vendor/three/three.module.js")
    assert status == 200 and ctype.startswith("text/javascript")
    assert b"./three.core.js" in data  # relative ES-module import must resolve next to it
    status, ctype, data = _request(live, "GET", "/vendor/three/three.core.js")
    assert status == 200 and ctype.startswith("text/javascript") and b"REVISION = '187'" in data
    # Non-allow-listed files in the vendor tree (LICENSE, README.md) and traversal stay blocked.
    for path in ("/vendor/three/LICENSE", "/vendor/README.md", "/vendor/three/../../server.py",
                 "/vendor/%2e%2e/%2e%2e/README.md", "/vendor/three/..%2f..%2f..%2fREADME.md"):
        status, _, data = _request(live, "GET", path)
        assert status == 404, path
        assert b"chat_cli" not in data


def test_vendored_three_has_license_and_readme():
    vendor = server.WEB_DIR / "vendor"
    assert "MIT License" in (vendor / "three" / "LICENSE").read_text(encoding="utf-8")
    readme = (vendor / "README.md").read_text(encoding="utf-8")
    assert "0.187.0" in readme and "MIT" in readme


def test_index_is_spanish_and_loads_orb_and_theme():
    html = (server.WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert '<html lang="es"' in html
    assert '<script type="module" src="/orb3d.js"></script>' in html and 'id="themeBtn"' in html
    assert '"three": "/vendor/three/three.module.js"' in html  # import map -> local copy, no CDN
    assert html.index('type="importmap"') < html.index('type="module"')
    assert "jsdelivr" not in html and "unpkg" not in html and 'src="http' not in html
    for old in ("orb.js", "neural-orb.js"):
        assert f'src="/{old}"' not in html and not (server.WEB_DIR / old).exists()
    assert "Nuevo chat" in html and "Pregúntame lo que quieras..." in html
    assert "New chat" not in html and "Ask me anything" not in html


def test_orb_light_theme_has_no_portal_and_uses_normal_blending():
    # Light theme: the orb sits directly on the light panel (no navy portal disc); additive glow vanishes
    # on white, so it switches to normal alpha blending. Dark theme keeps additive glow.
    js = (server.WEB_DIR / "orb3d.js").read_text(encoding="utf-8")
    assert "uPortal" not in js and "portal" not in js.lower()
    assert "uLight" in js and "NormalBlending" in js and "AdditiveBlending" in js
    assert "m.blending = light ? NormalBlending : AdditiveBlending" in js


def test_http_traversal_and_missing(live):
    for path in ("/../README.md", "/..%2f..%2fREADME.md", "/%2e%2e/%2e%2e/README.md", "/server.py", "/nope.txt"):
        status, _, data = _request(live, "GET", path)
        assert status == 404, path
        assert b"chat_cli" not in data


def test_http_health(live):
    status, ctype, data = _request(live, "GET", "/api/health")
    assert status == 200 and "application/json" in ctype
    assert json.loads(data)["model_loaded"] is True


def test_http_chat_ok_and_bad_json(live):
    body = json.dumps({"messages": [{"role": "user", "content": "Hola"}]}).encode()
    status, _, data = _request(live, "POST", "/api/chat", body, {"Content-Type": "application/json"})
    assert status == 200 and "Hola" in json.loads(data)["reply"]
    status, _, data = _request(live, "POST", "/api/chat", b"{bad", {"Content-Type": "application/json"})
    assert status == 400 and "error" in json.loads(data)


def test_http_chat_body_too_large(live):
    body = b"x" * (server.MAX_BODY_BYTES + 1)
    status, _, _ = _request(live, "POST", "/api/chat", body, {"Content-Type": "application/json"})
    assert status == 413


def test_http_unknown_post_and_methods(live):
    status, _, _ = _request(live, "POST", "/api/other", b"{}")
    assert status == 404
    for method in ("PUT", "DELETE", "PATCH"):
        status, _, _ = _request(live, method, "/api/chat", b"{}")
        assert status == 405, method


# --- model settings (top_k, repetition_penalty, seed) ----------------------------------------------

def _chat_body(**extra):
    return json.dumps({"messages": [{"role": "user", "content": "Hola"}], **extra}).encode()


def test_parse_new_sampling_fields_defaults_when_omitted():
    _, sampling = server.parse_chat_request(_chat_body())
    assert sampling["top_k"] is None and sampling["repetition_penalty"] is None and sampling["seed"] is None


def test_parse_new_sampling_fields_valid():
    _, s = server.parse_chat_request(_chat_body(top_k=40, repetition_penalty=1.25, seed=123, temperature=0.3))
    assert s["top_k"] == 40 and isinstance(s["top_k"], int)
    assert s["repetition_penalty"] == pytest.approx(1.25) and s["seed"] == 123 and s["temperature"] == 0.3
    _, s = server.parse_chat_request(_chat_body(top_k=0, repetition_penalty=1, seed=None))
    assert s["top_k"] == 0 and s["repetition_penalty"] == 1.0 and s["seed"] is None


@pytest.mark.parametrize("extra", [
    {"top_k": -1}, {"top_k": 501}, {"top_k": 2.5}, {"top_k": "50"}, {"top_k": True},
    {"repetition_penalty": 0.9}, {"repetition_penalty": 2.5}, {"repetition_penalty": "x"},
    {"repetition_penalty": False},
    {"seed": -1}, {"seed": 1.5}, {"seed": "7"}, {"seed": True}, {"seed": 2 ** 64},
])
def test_chat_rejects_bad_new_sampling_fields(app, extra):
    status, payload = app.chat(_chat_body(**extra))
    assert status == 400 and "error" in payload


def test_stub_echoes_received_settings(app):
    status, payload = app.chat(_chat_body(temperature=0.4, top_p=0.8, top_k=0, repetition_penalty=1.2,
                                          max_new_tokens=64, seed=7))
    assert status == 200
    reply = payload["reply"]
    assert "Hola" in reply
    for frag in ("temperatura=0.4", "top_p=0.8", "top_k=desactivado", "repetición=1.2", "máx. tokens=64",
                 "semilla=7"):
        assert frag in reply, frag
    _, plain = app.chat(_chat_body())
    assert "Ajustes" not in plain["reply"]  # nothing sent -> no settings line


def test_model_backend_maps_settings_to_generate_reply():
    """ModelBackend.generate: omitted -> server defaults, top_k 0 -> None (disabled), seed passed through."""
    calls = []
    backend = server.ModelBackend.__new__(server.ModelBackend)
    backend._generate_reply = lambda *a, **kw: calls.append(kw) or "ok"
    backend.model, backend.tok, backend.system = object(), object(), None
    backend.context_length, backend.device = 512, "cpu"
    backend.defaults = {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 256}
    backend.top_k, backend.repetition_penalty = 50, 1.1
    msgs = [{"role": "user", "content": "Hola"}]
    backend.generate(msgs)
    assert calls[-1]["top_k"] == 50 and calls[-1]["repetition_penalty"] == 1.1 and calls[-1]["seed"] is None
    backend.generate(msgs, top_k=0, repetition_penalty=1.3, seed=5, temperature=0.2)
    kw = calls[-1]
    assert kw["top_k"] is None and kw["repetition_penalty"] == 1.3 and kw["seed"] == 5 and kw["temperature"] == 0.2
    backend.generate(msgs, top_k=20)
    assert calls[-1]["top_k"] == 20


def test_index_has_settings_panel():
    html = (server.WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="settingsBtn"' in html and 'aria-expanded="false"' in html and 'id="settingsPanel"' in html
    assert "Ajustes del modelo" in html and "Restablecer valores" in html
    for key in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens", "seed"):
        assert f'data-setting="{key}"' in html, key


def test_orb_light_theme_glows_blue():
    js = (server.WEB_DIR / "orb3d.js").read_text(encoding="utf-8")
    assert "uGlowFall" in js and "vSpark" in js  # wide blue halo + sparkling particles on light
