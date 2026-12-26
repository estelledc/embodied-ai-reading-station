import assert from "node:assert/strict";
import test from "node:test";

import { buildHomeJsonLd, buildIndex, buildPapersIndex, renderRecentCommits } from "./papers.mjs";

test("recent commits render stable commit dates instead of wall-clock-relative ages", () => {
  const input = [
    "abc1234|2026-07-10|fix: deterministic build",
    "def5678|2026-07-09|docs: keep A | B & <safe>",
  ].join("\n");

  const html = renderRecentCommits(input);

  assert.match(html, /<time class="lc-ago" datetime="2026-07-10">2026-07-10<\/time>/);
  assert.match(html, /keep A \| B &amp; &lt;safe&gt;/);
  assert.doesNotMatch(html, /seconds ago|minutes ago|hours ago/);
});

test("recent commits skip malformed rows", () => {
  assert.equal(renderRecentCommits("abc|not-a-date|subject\nmissing fields"), "");
});

test("home JSON-LD identifies the site and exposes dynamic project counts", () => {
  const data = buildHomeJsonLd({ paperCount: 202, topicCount: 11, guideChapterCount: 22 });
  const [person, website, resource] = data["@graph"];

  assert.equal(person["@type"], "Person");
  assert.equal(website["@type"], "WebSite");
  assert.equal(resource["@type"], "LearningResource");
  assert.deepEqual(resource.additionalProperty.map(item => item.value), [22, 202, 11]);
});

test("home directly explains the technical problem and three clear learning routes without portfolio jargon", () => {
  const html = buildIndex([]);

  assert.doesNotMatch(html, /editorial learning system/i);
  assert.doesNotMatch(html, /owner-led/i);
  assert.doesNotMatch(html, /Project proof/i);
  assert.match(html, /从传感器输入到<em>机器人闭环动作<\/em>/);
  assert.match(html, /<ol class="eai-journey__steps">/);
  assert.match(html, /打通技术主线/);
  assert.match(html, /横向对比算法演进/);
  assert.match(html, /专题综述与动手实验/);
  assert.match(html, /href="\/papers\/"/);
  assert.doesNotMatch(html, /<article class="paper-card"/);
  assert.match(html, /id="eai-state-export"/);
  assert.match(html, /<link rel="canonical" href="https:\/\/estelledc\.github\.io\/embodied-ai-reading-station\/">/);
});

test("paper library remains a separate, progressively enhanced browse page", () => {
  const html = buildPapersIndex([]);
  const cardHtml = buildPapersIndex([{
    slug: "llava",
    topic: "vlm-foundation",
    difficulty: "★★",
    era: "founder",
    status: "deep-read",
    num: 1,
    title: "LLaVA",
    readingTime: 12,
    wordCount: 3200,
    tldr: "视觉指令微调。",
  }]);

  assert.match(html, /id="paper-library"/);
  assert.match(html, /id="eai-quick-filter"/);
  assert.match(html, /按主题、难度、era 与内容状态筛选/);
  assert.match(cardHtml, /class="thumb"[^>]*>[\s\S]*<img[^>]+loading="lazy"[^>]+decoding="async"/);
  assert.doesNotMatch(cardHtml, /class="thumb" style="background-image/);
  assert.match(html, /<link rel="canonical" href="https:\/\/estelledc\.github\.io\/embodied-ai-reading-station\/papers\/">/);
});
