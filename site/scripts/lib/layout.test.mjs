import assert from "node:assert/strict";
import test from "node:test";

import { footerHtml, masthead, page } from "./layout.mjs";

const SITE_URL = "https://estelledc.github.io/embodied-ai-reading-station";

test("page emits route-specific canonical, social metadata and WebPage JSON-LD", () => {
  const html = page({
    title: "Topics — Embodied AI",
    body: "<main>Topics</main>",
    active: "topics",
    canonicalPath: "/topics/vla/",
    ogDescription: "VLA topic map",
    ogImageAlt: "VLA topic map illustration",
  });

  const canonical = `${SITE_URL}/topics/vla/`;
  assert.match(html, new RegExp(`<link rel="canonical" href="${canonical}">`));
  assert.match(html, new RegExp(`<meta property="og:url" content="${canonical}">`));
  assert.match(html, /<meta property="og:type" content="website">/);
  assert.match(html, /<meta name="twitter:image:alt" content="VLA topic map illustration">/);
  assert.match(html, new RegExp(`"@id":"${canonical}"`));
  assert.match(html, /"@type":"WebPage"/);
  assert.doesNotMatch(html, /#jason/);
});

test("custom social images do not claim the default hero dimensions", () => {
  const html = page({
    title: "Paper note",
    body: "<main>Note</main>",
    active: "index",
    ogImage: `${SITE_URL}/cards/paper.webp`,
    ogType: "article",
    ogUrl: `${SITE_URL}/papers/example/`,
  });

  assert.match(html, /<meta property="og:type" content="article">/);
  assert.doesNotMatch(html, /<meta property="og:image:width"/);
  assert.doesNotMatch(html, /<meta property="og:image:height"/);
});

test("404 metadata is noindex and may suppress JSON-LD", () => {
  const html = page({
    title: "Not found",
    body: "<main>Missing</main>",
    active: "",
    canonicalPath: "/404.html",
    robots: "noindex, nofollow",
    jsonLd: false,
  });

  assert.match(html, /<meta name="robots" content="noindex, nofollow">/);
  assert.doesNotMatch(html, /application\/ld\+json/);
});

test("site chrome exposes clean learning navigation without portfolio/resume clutter", () => {
  const html = masthead("guide");
  const footer = footerHtml("guide");

  assert.doesNotMatch(html, /Jason \/ Works/);
  assert.doesNotMatch(html, /Résumé/);
  assert.doesNotMatch(footer, /VOL MMXXVI/);
  assert.doesNotMatch(footer, /Résumé/);
  assert.match(html, /<div class="more-nav" data-more-nav>/);
  assert.match(html, /<button type="button" class="more-nav-trigger"[^>]*aria-expanded="false"/);
  assert.match(html, /aria-controls="more-nav-panel"/);
  assert.match(html, /href="https:\/\/github\.com\/estelledc\/embodied-ai-reading-station">GitHub<\/a>/);
  assert.match(html, /href="\/guide\/" aria-current="page"/);
});
