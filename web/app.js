/* Tiny Chat front-end (vanilla JS, no build step). Pure helpers are exported for `node --test`. */
"use strict";

(function (root) {
  const STORAGE_KEY = "tinychat.conversations.v1";
  const THEME_KEY = "tinychat.theme"; // also read by the pre-paint snippet in index.html
  const GROUP_ORDER = ["Hoy", "Ayer", "Últimos 7 días", "Anteriores"];
  const DAY_MS = 24 * 60 * 60 * 1000;
  const MAX_HISTORY_MESSAGES = 40; // the server also truncates by tokens; keep requests small

  // ---------------------------------------------------------------- pure helpers

  function makeTitle(text, max = 42) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (!clean) return "Nuevo chat";
    if (clean.length <= max) return clean;
    return clean.slice(0, max - 1).trimEnd() + "…";
  }

  function startOfDay(ts) {
    const d = new Date(ts);
    d.setHours(0, 0, 0, 0);
    return d.getTime();
  }

  function groupLabel(ts, now = Date.now()) {
    const today = startOfDay(now);
    if (ts >= today) return GROUP_ORDER[0];
    if (ts >= today - DAY_MS) return GROUP_ORDER[1];
    if (ts >= today - 7 * DAY_MS) return GROUP_ORDER[2];
    return GROUP_ORDER[3];
  }

  /** "dark" | "light": an explicit saved choice wins, otherwise follow the system preference. */
  function initialTheme(saved, prefersDark) {
    if (saved === "dark" || saved === "light") return saved;
    return prefersDark ? "dark" : "light";
  }

  /** Filter by title (case-insensitive), sort newest first, and bucket into labelled groups. */
  function groupConversations(convs, now = Date.now(), query = "") {
    const q = String(query || "").trim().toLowerCase();
    const sorted = (convs || [])
      .filter((c) => !q || String(c.title || "").toLowerCase().includes(q))
      .slice()
      .sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    const buckets = new Map(GROUP_ORDER.map((l) => [l, []]));
    for (const c of sorted) buckets.get(groupLabel(c.updatedAt || 0, now)).push(c);
    return GROUP_ORDER.filter((l) => buckets.get(l).length).map((label) => ({ label, items: buckets.get(label) }));
  }

  /** Messages to send to the server: only user/assistant turns, the most recent ones. */
  function toApiMessages(messages, limit = MAX_HISTORY_MESSAGES) {
    const turns = (messages || [])
      .filter((m) => (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
      .map((m) => ({ role: m.role, content: m.content }));
    let out = turns.slice(-limit);
    while (out.length && out[0].role !== "user") out = out.slice(1);
    return out;
  }

  function loadConversations(storage) {
    try {
      const data = JSON.parse(storage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(data)
        ? data.filter((c) => c && typeof c.id === "string" && Array.isArray(c.messages))
        : [];
    } catch (_) {
      return [];
    }
  }

  function saveConversations(storage, convs) {
    try {
      storage.setItem(STORAGE_KEY, JSON.stringify(convs));
      return true;
    } catch (_) {
      return false; // quota exceeded or storage disabled: keep working in memory
    }
  }

  function newId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  }

  // ----- model settings (sliders in the "Ajustes del modelo" panel; defaults = server defaults)

  const SETTINGS_KEY = "tinychat.settings.v1";
  const SETTINGS_SPEC = {
    temperature: { min: 0.1, max: 1.5, step: 0.05, def: 0.7 },
    top_p: { min: 0.1, max: 1.0, step: 0.05, def: 0.9 },
    top_k: { min: 0, max: 200, step: 5, def: 50 }, // 0 = disabled
    repetition_penalty: { min: 1.0, max: 1.5, step: 0.05, def: 1.1 },
    max_new_tokens: { min: 32, max: 256, step: 16, def: 256 },
  };
  const MAX_SEED = Number.MAX_SAFE_INTEGER; // the server accepts 0..2**53-1

  function defaultSettings() {
    const out = {};
    for (const [k, spec] of Object.entries(SETTINGS_SPEC)) out[k] = spec.def;
    out.seed = null;
    return out;
  }

  /** Clamp to the slider range and snap to its step; non-numbers fall back to the default. */
  function clampSetting(key, value) {
    const spec = SETTINGS_SPEC[key];
    const v = typeof value === "string" && !value.trim() ? NaN : Number(value);
    if (!Number.isFinite(v)) return spec.def;
    const clamped = Math.min(spec.max, Math.max(spec.min, v));
    const snapped = spec.min + Math.round((clamped - spec.min) / spec.step) * spec.step;
    return Number(Math.min(spec.max, snapped).toFixed(2));
  }

  /** "" / null -> null (random); otherwise a non-negative integer, or null when invalid. */
  function normalizeSeed(value) {
    if (value === null || value === undefined) return null;
    const text = String(value).trim();
    if (!/^\d+$/.test(text)) return null;
    const n = Number(text);
    return n <= MAX_SEED ? n : null;
  }

  function normalizeSettings(raw) {
    const src = raw && typeof raw === "object" ? raw : {};
    const out = {};
    for (const k of Object.keys(SETTINGS_SPEC)) out[k] = k in src ? clampSetting(k, src[k]) : SETTINGS_SPEC[k].def;
    out.seed = normalizeSeed(src.seed);
    return out;
  }

  function loadSettings(storage) {
    try {
      const raw = storage.getItem(SETTINGS_KEY);
      return normalizeSettings(raw ? JSON.parse(raw) : null);
    } catch (_) {
      return defaultSettings();
    }
  }

  function saveSettings(storage, settings) {
    try {
      storage.setItem(SETTINGS_KEY, JSON.stringify(normalizeSettings(settings)));
      return true;
    } catch (_) {
      return false;
    }
  }

  /** Sampling fields for the /api/chat body (the seed only when one is set). */
  function settingsToRequest(settings) {
    const s = normalizeSettings(settings);
    const body = {};
    for (const k of Object.keys(SETTINGS_SPEC)) body[k] = s[k];
    if (s.seed !== null) body.seed = s.seed;
    return body;
  }

  const helpers = { makeTitle, groupLabel, groupConversations, toApiMessages, loadConversations,
    saveConversations, newId, initialTheme, defaultSettings, clampSetting, normalizeSeed, normalizeSettings,
    loadSettings, saveSettings, settingsToRequest, STORAGE_KEY, THEME_KEY, SETTINGS_KEY, SETTINGS_SPEC,
    GROUP_ORDER };

  if (typeof module !== "undefined" && module.exports) module.exports = helpers;
  if (typeof document === "undefined") return;

  // ---------------------------------------------------------------- DOM app

  const $ = (id) => document.getElementById(id);
  const els = {
    app: $("app"), collapseBtn: $("collapseBtn"), expandBtn: $("expandBtn"), newChatBtn: $("newChatBtn"),
    searchInput: $("searchInput"), history: $("history"), modelName: $("modelName"),
    emptyState: $("emptyState"), emptySlot: $("emptySlot"), suggestions: $("suggestions"),
    thread: $("thread"), messages: $("messages"), dockSlot: $("dockSlot"),
    composer: $("composer"), input: $("input"), sendBtn: $("sendBtn"), themeBtn: $("themeBtn"),
  };
  const storage = root.localStorage;

  const state = {
    convs: storage ? loadConversations(storage) : [],
    activeId: null,
    pending: false,
    lastError: null,
    settings: storage ? loadSettings(storage) : defaultSettings(),
  };

  const SVG_NS = "http://www.w3.org/2000/svg";
  function closeIcon() {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("width", "14");
    svg.setAttribute("height", "14");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", "M6 6l12 12M18 6 6 18");
    svg.appendChild(path);
    return svg;
  }

  function persist() {
    if (storage) saveConversations(storage, state.convs);
  }

  function activeConv() {
    return state.convs.find((c) => c.id === state.activeId) || null;
  }

  // ----- sidebar

  function renderHistory() {
    const groups = groupConversations(state.convs, Date.now(), els.searchInput.value);
    els.history.replaceChildren();
    if (!groups.length) {
      const p = document.createElement("div");
      p.className = "history-empty";
      p.textContent = state.convs.length ? "No hay chats que coincidan" : "Aún no hay conversaciones";
      els.history.appendChild(p);
      return;
    }
    for (const g of groups) {
      const label = document.createElement("div");
      label.className = "group-label";
      label.textContent = g.label;
      els.history.appendChild(label);
      for (const c of g.items) {
        const item = document.createElement("div");
        item.className = "conv" + (c.id === state.activeId ? " active" : "");
        item.tabIndex = 0;
        item.setAttribute("role", "button");
        item.dataset.id = c.id;
        item.title = c.title;

        const title = document.createElement("span");
        title.className = "conv-title";
        title.textContent = c.title;

        const del = document.createElement("button");
        del.type = "button";
        del.className = "conv-del";
        del.title = "Eliminar chat";
        del.setAttribute("aria-label", "Eliminar chat");
        del.appendChild(closeIcon());
        del.addEventListener("click", (e) => {
          e.stopPropagation();
          deleteConversation(c.id);
        });

        item.append(title, del);
        item.addEventListener("click", () => openConversation(c.id));
        item.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openConversation(c.id);
          }
        });
        els.history.appendChild(item);
      }
    }
  }

  function deleteConversation(id) {
    state.convs = state.convs.filter((c) => c.id !== id);
    persist();
    if (state.activeId === id) {
      state.activeId = null;
      state.lastError = null;
      renderMain();
    }
    renderHistory();
  }

  function openConversation(id) {
    if (state.pending) return;
    state.activeId = id;
    state.lastError = null;
    renderMain();
    renderHistory();
    els.input.focus();
  }

  function newChat() {
    if (state.pending) return;
    state.activeId = null;
    state.lastError = null;
    els.input.value = "";
    autoGrow();
    renderMain();
    renderHistory();
    els.input.focus();
  }

  // ----- main panel

  function messageNode(role, text) {
    const row = document.createElement("div");
    row.className = "msg " + role;
    if (role !== "user") {
      const avatar = document.createElement("div");
      avatar.className = "avatar";
      avatar.setAttribute("aria-hidden", "true");
      row.appendChild(avatar);
    }
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (text !== null) bubble.textContent = text; // never innerHTML: model/user text is untrusted
    row.appendChild(bubble);
    return row;
  }

  function typingNode() {
    const row = messageNode("assistant", null);
    const dots = document.createElement("div");
    dots.className = "typing";
    dots.setAttribute("aria-label", "El asistente está escribiendo");
    for (let i = 0; i < 3; i++) dots.appendChild(document.createElement("span"));
    row.querySelector(".bubble").appendChild(dots);
    return row;
  }

  function scrollToBottom() {
    els.thread.scrollTop = els.thread.scrollHeight;
  }

  function renderMain() {
    const conv = activeConv();
    const inConversation = Boolean(conv && conv.messages.length) || state.pending;
    els.emptyState.hidden = inConversation;
    els.thread.hidden = !inConversation;
    els.dockSlot.hidden = !inConversation;
    const slot = inConversation ? els.dockSlot : els.emptySlot;
    if (els.composer.parentElement !== slot) {
      slot.appendChild(els.composer);
      autoGrow(); // min-height differs between the centered and the docked composer
    }

    els.messages.replaceChildren();
    if (conv) for (const m of conv.messages) els.messages.appendChild(messageNode(m.role, m.content));
    if (state.pending) els.messages.appendChild(typingNode());
    if (state.lastError) els.messages.appendChild(messageNode("error", state.lastError));
    updateSendState();
    requestAnimationFrame(scrollToBottom);
  }

  function updateSendState() {
    els.sendBtn.disabled = state.pending || !els.input.value.trim();
  }

  function autoGrow() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px";
  }

  // ----- sending

  async function send(text) {
    const content = String(text || "").trim();
    if (!content || state.pending) return;

    let conv = activeConv();
    if (!conv) {
      conv = { id: newId(), title: makeTitle(content), updatedAt: Date.now(), messages: [] };
      state.convs.unshift(conv);
      state.activeId = conv.id;
    }
    conv.messages.push({ role: "user", content });
    conv.updatedAt = Date.now();
    state.pending = true;
    state.lastError = null;
    els.input.value = "";
    autoGrow();
    persist();
    renderMain();
    renderHistory();

    const convId = conv.id;
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: toApiMessages(conv.messages), ...settingsToRequest(state.settings) }),
      });
      let data = null;
      try { data = await resp.json(); } catch (_) { data = null; }
      if (!resp.ok || !data || typeof data.reply !== "string") {
        throw new Error((data && data.error) || `error del servidor (${resp.status})`);
      }
      const target = state.convs.find((c) => c.id === convId);
      if (target) {
        target.messages.push({ role: "assistant", content: data.reply || "…" });
        target.updatedAt = Date.now();
      }
    } catch (err) {
      const msg = err && err.message ? err.message : String(err);
      state.lastError = `No se pudo obtener una respuesta: ${msg}. ¿Está en marcha el servidor local?`;
    } finally {
      state.pending = false;
      persist();
      if (state.activeId === convId) renderMain();
      else updateSendState();
      renderHistory();
      els.input.focus();
    }
  }

  // ----- theme (the initial value is applied before first paint by index.html)

  function readSavedTheme() {
    try { return storage ? storage.getItem(THEME_KEY) : null; } catch (_) { return null; }
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const label = theme === "dark" ? "Activar modo claro" : "Activar modo oscuro";
    els.themeBtn.title = label;
    els.themeBtn.setAttribute("aria-label", label);
  }

  const darkQuery = root.matchMedia ? root.matchMedia("(prefers-color-scheme: dark)") : null;
  applyTheme(initialTheme(readSavedTheme(), Boolean(darkQuery && darkQuery.matches)));
  els.themeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    try { if (storage) storage.setItem(THEME_KEY, next); } catch (_) { /* storage disabled */ }
  });
  if (darkQuery && darkQuery.addEventListener) {
    darkQuery.addEventListener("change", (e) => {
      if (!readSavedTheme()) applyTheme(e.matches ? "dark" : "light"); // follow the system until the user chooses
    });
  }

  // ----- model settings popover

  const settingsBtn = $("settingsBtn");
  const settingsPanel = $("settingsPanel");
  const settingInputs = Array.from(settingsPanel.querySelectorAll("[data-setting]"));

  function formatSetting(key, value) {
    if (key === "top_k") return value === 0 ? "Desactivado" : String(value);
    if (key === "max_new_tokens") return `${value} tokens`;
    return value.toFixed(2);
  }

  function renderSettings() {
    for (const input of settingInputs) {
      const key = input.dataset.setting;
      if (key === "seed") {
        input.value = state.settings.seed === null ? "" : String(state.settings.seed);
        input.removeAttribute("aria-invalid");
        continue;
      }
      input.value = String(state.settings[key]);
      const out = settingsPanel.querySelector(`[data-output="${key}"]`);
      if (out) out.textContent = formatSetting(key, state.settings[key]);
    }
  }

  function storeSettings() {
    if (storage) saveSettings(storage, state.settings);
  }

  for (const input of settingInputs) {
    const key = input.dataset.setting;
    input.addEventListener("input", () => {
      if (key === "seed") {
        const seed = normalizeSeed(input.value);
        const invalid = input.value.trim() !== "" && seed === null;
        if (invalid) input.setAttribute("aria-invalid", "true");
        else input.removeAttribute("aria-invalid");
        state.settings.seed = seed; // an invalid seed means "random" until fixed
      } else {
        state.settings[key] = clampSetting(key, input.value);
        const out = settingsPanel.querySelector(`[data-output="${key}"]`);
        if (out) out.textContent = formatSetting(key, state.settings[key]);
      }
      storeSettings();
    });
  }

  function settingsOpen() {
    return !settingsPanel.hidden;
  }

  function openSettings() {
    renderSettings();
    settingsPanel.hidden = false;
    settingsBtn.setAttribute("aria-expanded", "true");
    settingInputs[0].focus();
  }

  function closeSettings(returnFocus = true) {
    if (!settingsOpen()) return;
    settingsPanel.hidden = true;
    settingsBtn.setAttribute("aria-expanded", "false");
    if (returnFocus) settingsBtn.focus();
  }

  settingsBtn.addEventListener("click", () => (settingsOpen() ? closeSettings() : openSettings()));
  $("settingsClose").addEventListener("click", () => closeSettings());
  $("settingsReset").addEventListener("click", () => {
    state.settings = defaultSettings();
    storeSettings();
    renderSettings();
  });
  document.addEventListener("pointerdown", (e) => {
    if (settingsOpen() && !settingsPanel.contains(e.target) && !settingsBtn.contains(e.target)) closeSettings(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && settingsOpen()) {
      e.preventDefault();
      closeSettings();
    }
  });
  settingsPanel.addEventListener("focusout", (e) => {
    // Tabbing out of the panel closes it (keyboard equivalent of an outside click).
    if (e.relatedTarget && !settingsPanel.contains(e.relatedTarget) && e.relatedTarget !== settingsBtn) {
      closeSettings(false);
    }
  });
  renderSettings();

  // ----- wiring

  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    send(els.input.value);
  });
  els.input.addEventListener("input", () => {
    autoGrow();
    updateSendState();
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send(els.input.value);
    }
  });
  els.suggestions.addEventListener("click", (e) => {
    const card = e.target.closest(".suggestion");
    if (!card) return;
    els.input.value = card.dataset.prompt || "";
    autoGrow();
    send(els.input.value);
  });
  els.newChatBtn.addEventListener("click", newChat);
  els.searchInput.addEventListener("input", renderHistory);
  els.collapseBtn.addEventListener("click", () => els.app.classList.add("collapsed"));
  els.expandBtn.addEventListener("click", () => els.app.classList.remove("collapsed"));

  fetch("/api/health")
    .then((r) => (r.ok ? r.json() : null))
    .then((h) => {
      if (h && h.params > 0) els.modelName.textContent = `Tiny Chat · ${Math.round(h.params / 1e6)}M`;
      else if (h && h.model_name) els.modelName.textContent = h.model_name;
    })
    .catch(() => {});

  renderMain();
  renderHistory();
  els.input.focus();
})(typeof window !== "undefined" ? window : globalThis);
