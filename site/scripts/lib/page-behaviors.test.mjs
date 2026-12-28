import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import { page, safeJsonForScript } from "./layout.mjs";
import { build404 } from "./views/meta.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, "..", "..", "src");
const BEHAVIORS_SOURCE = fs.readFileSync(path.join(SRC, "page-behaviors.js"), "utf8");
const KEYBOARD_SOURCE = fs.readFileSync(path.join(SRC, "keyboard.js"), "utf8");
const MATH_SOURCE = fs.readFileSync(path.join(SRC, "math-render.js"), "utf8");

class MockElement {
  constructor(tagName = "div", attributes = {}) {
    this.tagName = tagName.toUpperCase();
    this.attributes = new Map(Object.entries(attributes));
    this.children = [];
    this.hidden = false;
    this.style = { cssText: "" };
    this.textContent = "";
    this.className = "";
    this.href = "";
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  append(...children) { this.children.push(...children); }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = [...children]; }
}

function executableInlineScripts(html) {
  return [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)]
    .filter(([, attrs]) => !/\bsrc\s*=/i.test(attrs))
    .filter(([, attrs]) => !/\btype\s*=\s*["']application\/(?:ld\+)?json["']/i.test(attrs));
}

function assertNoInlineBehavior(html) {
  assert.equal(executableInlineScripts(html).length, 0);
  assert.doesNotMatch(html, /\son[a-z][a-z0-9_-]*\s*=/i);
  assert.doesNotMatch(html, /(?:href|src)\s*=\s*["']\s*javascript\s*:/i);
}

const NOTES = [
  { slug: "clip", num: 1, title: "CLIP", topicLabel: "Vision", era: "founder", tldr: "clip", year: 2021 },
];

test("layout externalizes theme, navigation, and KaTeX behavior in deterministic order", () => {
  const html = page({ title: "math", body: "<main>$x$</main>", active: "", hasMath: true });

  assertNoInlineBehavior(html);
  assert.match(html, /<head>[\s\S]*<script src="[^"]*\/theme-toggle\.js"><\/script>[\s\S]*<\/head>/);
  assert.equal((html.match(/theme-toggle\.js/g) ?? []).length, 1);
  assert.equal((html.match(/more-nav\.js/g) ?? []).length, 1);
  assert.ok(html.indexOf("/keyboard.js") < html.indexOf("/more-nav.js"));
  const katex = html.indexOf("/vendor/katex/katex.min.js");
  const autoRender = html.indexOf("/vendor/katex/contrib/auto-render.min.js");
  const mathRender = html.indexOf("/math-render.js");
  assert.ok(katex >= 0 && katex < autoRender && autoRender < mathRender);
  assert.equal(safeJsonForScript({ value: "</script>" }), '{"value":"\\u003c/script>"}');
});

test("404 builder emits clean markup and external page-behaviors script", () => {
  const html = build404(NOTES);
  assertNoInlineBehavior(html);
  assert.match(html, /data-eai-page-behavior="not-found"/);
  assert.match(html, /<script src="[^"]*\/page-behaviors\.js" defer><\/script>/);
});

test("404 suggestions fetch /data/papers.json and emit repository-local links", async () => {
  const requests = [];
  const root = new MockElement("main", { "data-eai-page-behavior": "not-found" });
  const baseMarker = new MockElement("div", { "data-base": "/embodied-ai-reading-station" });
  const suggest = new MockElement("aside");
  suggest.hidden = true;
  const suggestList = new MockElement("ol");
  const ids = new Map([["eai-404-suggest", suggest], ["eai-404-list", suggestList]]);

  const document = {
    readyState: "complete",
    activeElement: null,
    body: new MockElement("body"),
    querySelector(selector) {
      if (selector === '[data-eai-page-behavior="not-found"]') return root;
      if (selector === ".search-container[data-base]") return baseMarker;
      return null;
    },
    getElementById(id) { return ids.get(id) ?? null; },
    createElement(tagName) { return new MockElement(tagName); },
    addEventListener() {},
  };

  const context = vm.createContext({
    document,
    location: { pathname: "/embodied-ai-reading-station/missing-paper/" },
    fetch: async (url) => {
      requests.push(url);
      return {
        ok: true,
        status: 200,
        json: async () => [{ slug: "missing-paper", title: "Missing Paper", topicLabel: "Vision", year: 2024 }],
      };
    },
  });
  vm.runInContext(BEHAVIORS_SOURCE, context, { filename: "page-behaviors.js" });
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  assert.deepEqual(requests, ["/embodied-ai-reading-station/data/papers.json"]);
  assert.equal(suggest.hidden, false);
  assert.equal(suggestList.children.length, 1);
  const item = suggestList.children[0];
  assert.equal(item.className, "not-found-suggestion-item");
  assert.equal(item.children[0].href, "/embodied-ai-reading-station/papers/missing-paper/");
});

test("keyboard button uses the same external help-dialog behavior as the ? shortcut", () => {
  const triggerListeners = new Map();
  const trigger = { addEventListener(type, handler) { triggerListeners.set(type, handler); } };
  let dialog = null;
  const documentListeners = new Map();
  const document = {
    activeElement: null,
    body: { appendChild() {} },
    querySelector(selector) {
      if (selector.includes("styles.css")) return { getAttribute: () => "/styles.css" };
      if (selector === ".kb-trigger") return trigger;
      return null;
    },
    createElement(tagName) {
      assert.equal(tagName, "dialog");
      const closeButton = { addEventListener() {} };
      dialog = {
        open: false,
        className: "",
        innerHTML: "",
        querySelector() { return closeButton; },
        addEventListener() {},
        showModal() { this.open = true; },
        close() { this.open = false; },
      };
      return dialog;
    },
    addEventListener(type, handler) { documentListeners.set(type, handler); },
  };
  vm.runInNewContext(KEYBOARD_SOURCE, { document, location: { pathname: "/" }, window: {}, setTimeout, clearTimeout });
  assert.equal(typeof triggerListeners.get("click"), "function");
  triggerListeners.get("click")();
  assert.equal(dialog.open, true);
  assert.equal(typeof documentListeners.get("keydown"), "function");
});

test("math renderer invokes KaTeX auto-render with both supported delimiters", () => {
  const calls = [];
  vm.runInNewContext(MATH_SOURCE, {
    document: { body: {} },
    window: { renderMathInElement(...args) { calls.push(args); } },
  });
  assert.equal(calls.length, 1);
  assert.deepEqual(JSON.parse(JSON.stringify(calls[0][1].delimiters)), [
    { left: "$$", right: "$$", display: true },
    { left: "$", right: "$", display: false },
  ]);
});
