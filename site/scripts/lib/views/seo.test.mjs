import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildPaperJsonLd } from "./papers.mjs";
import { buildFeed, contentDatesForNote, writeDataFiles } from "./seo.mjs";

test("security.txt keeps Canonical as an unindented RFC field", () => {
  const source = fs.readFileSync(new URL("./seo.mjs", import.meta.url), "utf8");
  assert.match(source, /Preferred-Languages: zh-CN, en\nCanonical:/);
  assert.doesNotMatch(source, /\n[ \t]+Canonical:/);
});

test("content dates prefer explicit note lifecycle metadata", () => {
  assert.deepEqual(contentDatesForNote({
    generated_at: "2026-06-25T09:30:00Z",
    content_modified: "2026-07-02",
  }), {
    generatedAt: "2026-06-25",
    contentModified: "2026-07-02",
  });
});

test("content dates load existing generated_at frontmatter without deploy fallback", () => {
  assert.deepEqual(contentDatesForNote({ slug: "clip" }), {
    generatedAt: "2026-06-25",
    contentModified: "2026-06-25",
  });
  assert.deepEqual(contentDatesForNote({ slug: "does-not-exist" }), {
    generatedAt: null,
    contentModified: null,
  });
});

test("paper JSON-LD separates note lifecycle from source paper publication year", () => {
  const jsonLd = buildPaperJsonLd({
    slug: "example",
    title: "Example Paper",
    tldr: "A readable note.",
    topic: "vlm-foundation",
    topicLabel: "VLM Foundations",
    era: "classic",
    venue: "TestConf",
    year: 2021,
    generated_at: "2026-06-25",
    content_modified: "2026-07-02",
  }, "https://example.test/example.webp");

  const article = jsonLd["@graph"][0];
  const person = jsonLd["@graph"][1];
  assert.equal(article.datePublished, "2026-06-25");
  assert.equal(article.dateModified, "2026-07-02");
  assert.equal(article.about.datePublished, "2021-01-01");
  assert.equal(article.author["@id"], "https://estelledc.github.io/#person");
  assert.equal(person.name, "Jason Xun");
});

test("paper JSON-LD omits unknown content dates instead of using build time", () => {
  const article = buildPaperJsonLd({
    slug: "does-not-exist",
    title: "Unknown Lifecycle",
    topic: "vlm-foundation",
    topicLabel: "VLM Foundations",
  }, "https://example.test/example.webp")["@graph"][0];

  assert.equal(Object.hasOwn(article, "datePublished"), false);
  assert.equal(Object.hasOwn(article, "dateModified"), false);
});

test("Atom entry updated time comes from content metadata", () => {
  const feed = buildFeed([], [{
    slug: "example",
    num: 1,
    title: "Example",
    topicLabel: "VLM Foundations",
    generated_at: "2026-06-25",
    content_modified: "2026-07-02",
  }]);

  assert.match(feed, /<updated>2026-07-02T00:00:00\.000Z<\/updated>/);
  assert.match(feed, /<author><name>Jason Xun<\/name><\/author>/);
  assert.doesNotMatch(feed, /<author><name>Jason<\/name><\/author>/);
});

test("writeDataFiles emits single clean papers.json, topics.json, and papers.csv without v2/provenance bloat", t => {
  const dist = fs.mkdtempSync(path.join(os.tmpdir(), "embodied-ai-data-"));
  t.after(() => fs.rmSync(dist, { recursive: true, force: true }));

  writeDataFiles([{
    slug: "example",
    num: 7,
    title: "Example Paper",
    topic: "vlm-foundation",
    topicLabel: "VLM Foundation",
    era: "classic",
    year: 2024,
    venue: "RSS",
    difficulty: "★★★",
    tldr: "One-line summary",
    wordCount: 3000,
    readingTime: 9,
    sourcePath: "https://arxiv.org/abs/2401.00001",
    generated_at: "2026-06-25",
    content_modified: "2026-07-02",
  }], { dist });

  const papers = JSON.parse(fs.readFileSync(path.join(dist, "data", "papers.json"), "utf8"));
  const topics = JSON.parse(fs.readFileSync(path.join(dist, "data", "topics.json"), "utf8"));
  const csvLines = fs.readFileSync(path.join(dist, "data", "papers.csv"), "utf8").split("\n").filter(Boolean);

  assert.ok(Array.isArray(papers));
  assert.equal(papers.length, 1);
  assert.equal(papers[0].slug, "example");
  assert.equal(papers[0].generated_at, "2026-06-25");
  assert.equal(papers[0].content_modified, "2026-07-02");
  assert.ok(Array.isArray(topics) && topics.length > 0);
  assert.equal(csvLines.length, 2);
  assert.equal(fs.existsSync(path.join(dist, "data", "v2")), false);
  assert.equal(fs.existsSync(path.join(dist, "data", "tags.json")), false);
});
