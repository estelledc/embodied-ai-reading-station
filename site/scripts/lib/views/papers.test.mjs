import assert from "node:assert/strict";
import test from "node:test";

import { buildHomeJsonLd, buildIndex, buildPapersIndex } from "./papers.mjs";

test("home JSON-LD identifies the site and exposes dynamic project counts", () => {
  const data = buildHomeJsonLd({ paperCount: 200, topicCount: 11, guideChapterCount: 22 });
  const [person, website, resource] = data["@graph"];

  assert.equal(person["@type"], "Person");
  assert.equal(website["@type"], "WebSite");
  assert.equal(resource["@type"], "LearningResource");
  assert.deepEqual(resource.additionalProperty.map(item => item.value), [22, 200, 11]);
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

test("paper library remains a separate, progressively enhanced browse page without dead status filter", () => {
  const html = buildPapersIndex([]);
  const cardHtml = buildPapersIndex([{
    slug: "llava",
    topic: "vlm-foundation",
    difficulty: "★★",
    era: "founder",
    num: 1,
    title: "LLaVA",
    readingTime: 12,
    wordCount: 3200,
    tldr: "视觉指令微调。",
  }]);

  assert.match(html, /id="paper-library"/);
  assert.match(html, /id="eai-quick-filter"/);
  assert.match(html, /按主题、难度与演进阶段筛选/);
  assert.doesNotMatch(html, /data-filter-type="status"/);
  assert.match(cardHtml, /class="thumb"[^>]*>[\s\S]*<img[^>]+loading="lazy"[^>]+decoding="async"/);
  assert.doesNotMatch(cardHtml, /class="thumb" style="background-image/);
  assert.match(html, /<link rel="canonical" href="https:\/\/estelledc\.github\.io\/embodied-ai-reading-station\/papers\/">/);
});
