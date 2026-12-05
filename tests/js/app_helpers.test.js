// Pure helper tests for web/app.js. Run: node --test tests/js/*.test.js
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const h = require(path.join(__dirname, "..", "..", "web", "app.js"));

const DAY = 24 * 60 * 60 * 1000;
const NOW = new Date(2026, 11, 4, 15, 0, 0).getTime();

test("makeTitle collapses whitespace and truncates with an ellipsis", () => {
  assert.equal(h.makeTitle("  ¿Cómo   limpio\n el horno?  "), "¿Cómo limpio el horno?");
  const t = h.makeTitle("a".repeat(100), 20);
  assert.equal(t.length, 20);
  assert.ok(t.endsWith("…"));
  assert.equal(h.makeTitle("   "), "Nuevo chat");
});

test("groupLabel buckets by calendar day", () => {
  const midnight = new Date(2026, 11, 4, 0, 0, 0).getTime();
  assert.equal(h.groupLabel(NOW - 60 * 1000, NOW), "Hoy");
  assert.equal(h.groupLabel(midnight, NOW), "Hoy");
  assert.equal(h.groupLabel(midnight - 1, NOW), "Ayer");
  assert.equal(h.groupLabel(midnight - DAY - 1, NOW), "Últimos 7 días");
  assert.equal(h.groupLabel(midnight - 8 * DAY, NOW), "Anteriores");
});

test("groupConversations sorts newest first, keeps group order and filters by title", () => {
  const convs = [
    { id: "a", title: "Old thing", updatedAt: NOW - 30 * DAY },
    { id: "b", title: "Meditar", updatedAt: NOW - 1000 },
    { id: "c", title: "Horno", updatedAt: NOW - 10 },
    { id: "d", title: "Llanta", updatedAt: NOW - 3 * DAY },
  ];
  const groups = h.groupConversations(convs, NOW);
  assert.deepEqual(groups.map((g) => g.label), ["Hoy", "Últimos 7 días", "Anteriores"]);
  assert.deepEqual(groups[0].items.map((c) => c.id), ["c", "b"]);
  const filtered = h.groupConversations(convs, NOW, "  HOR ");
  assert.deepEqual(filtered.map((g) => g.items.map((c) => c.id)), [["c"]]);
  assert.deepEqual(h.groupConversations(convs, NOW, "zzz"), []);
});

test("toApiMessages keeps user/assistant turns, limits history and starts with a user turn", () => {
  const msgs = [
    { role: "user", content: "1" }, { role: "assistant", content: "2" },
    { role: "error", content: "x" }, { role: "user", content: "3" },
    { role: "assistant", content: "4" }, { role: "user", content: "5" },
  ];
  assert.deepEqual(h.toApiMessages(msgs).map((m) => m.content), ["1", "2", "3", "4", "5"]);
  assert.deepEqual(h.toApiMessages(msgs, 4).map((m) => m.content), ["3", "4", "5"]);
});

test("load/saveConversations round-trip and tolerate corrupt storage", () => {
  const mem = new Map();
  const storage = { getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, v) };
  const convs = [{ id: "x", title: "t", updatedAt: 1, messages: [{ role: "user", content: "hola" }] }];
  assert.equal(h.saveConversations(storage, convs), true);
  assert.deepEqual(h.loadConversations(storage), convs);
  mem.set(h.STORAGE_KEY, "{not json");
  assert.deepEqual(h.loadConversations(storage), []);
  mem.set(h.STORAGE_KEY, JSON.stringify([{ id: 1 }, null, convs[0]]));
  assert.deepEqual(h.loadConversations(storage), convs);
  const full = { getItem: () => null, setItem: () => { throw new Error("quota"); } };
  assert.equal(h.saveConversations(full, convs), false);
});

test("initialTheme prefers a stored choice, else the system preference", () => {
  assert.equal(h.initialTheme("dark", false), "dark");
  assert.equal(h.initialTheme("light", true), "light");
  assert.equal(h.initialTheme(null, true), "dark");
  assert.equal(h.initialTheme("bogus", false), "light");
  assert.equal(h.THEME_KEY, "tinychat.theme");
});

test("defaultSettings match the server defaults", () => {
  assert.deepEqual(h.defaultSettings(), {
    temperature: 0.7, top_p: 0.9, top_k: 50, repetition_penalty: 1.1, max_new_tokens: 256, seed: null,
  });
  assert.equal(h.SETTINGS_KEY, "tinychat.settings.v1");
});

test("clampSetting clamps, snaps to the slider step and falls back to the default", () => {
  assert.equal(h.clampSetting("temperature", 9), 1.5);
  assert.equal(h.clampSetting("temperature", 0), 0.1);
  assert.equal(h.clampSetting("temperature", "0.73"), 0.75);
  assert.equal(h.clampSetting("temperature", "abc"), 0.7);
  assert.equal(h.clampSetting("top_p", 0.333), 0.35);
  assert.equal(h.clampSetting("top_k", 0), 0);
  assert.equal(h.clampSetting("top_k", 52), 50);
  assert.equal(h.clampSetting("top_k", 999), 200);
  assert.equal(h.clampSetting("repetition_penalty", 0.5), 1);
  assert.equal(h.clampSetting("max_new_tokens", 100), 96);
  assert.equal(h.clampSetting("max_new_tokens", 1000), 256);
  assert.equal(h.clampSetting("max_new_tokens", 10), 32);
});

test("normalizeSeed accepts empty (random) or a non-negative integer", () => {
  assert.equal(h.normalizeSeed(""), null);
  assert.equal(h.normalizeSeed(null), null);
  assert.equal(h.normalizeSeed(" 42 "), 42);
  assert.equal(h.normalizeSeed(7), 7);
  assert.equal(h.normalizeSeed(-3), null);
  assert.equal(h.normalizeSeed("1.5"), null);
  assert.equal(h.normalizeSeed("abc"), null);
});

test("load/saveSettings persist, repair bad values and tolerate corrupt storage", () => {
  const mem = new Map();
  const storage = { getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, v) };
  assert.deepEqual(h.loadSettings(storage), h.defaultSettings());
  const s = { ...h.defaultSettings(), temperature: 1.2, top_k: 0, seed: 9 };
  assert.equal(h.saveSettings(storage, s), true);
  assert.deepEqual(h.loadSettings(storage), s);
  mem.set(h.SETTINGS_KEY, JSON.stringify({ temperature: 99, top_p: "x", bogus: 1 }));
  assert.deepEqual(h.loadSettings(storage), { ...h.defaultSettings(), temperature: 1.5 });
  mem.set(h.SETTINGS_KEY, "{nope");
  assert.deepEqual(h.loadSettings(storage), h.defaultSettings());
  const full = { getItem: () => { throw new Error("denied"); }, setItem: () => { throw new Error("quota"); } };
  assert.deepEqual(h.loadSettings(full), h.defaultSettings());
  assert.equal(h.saveSettings(full, s), false);
});

test("settingsToRequest sends every sampling field and the seed only when set", () => {
  const body = h.settingsToRequest(h.defaultSettings());
  assert.deepEqual(body, { temperature: 0.7, top_p: 0.9, top_k: 50, repetition_penalty: 1.1, max_new_tokens: 256 });
  assert.equal(h.settingsToRequest({ ...h.defaultSettings(), seed: 3 }).seed, 3);
});
