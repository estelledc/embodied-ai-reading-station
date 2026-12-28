import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { buildLearnPage } from "./views/learn.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.resolve(HERE, "..", "..");
const ROOT = path.resolve(SITE, "..");
const PATH_MD = fs.readFileSync(path.join(SITE, "content", "path.md"), "utf8");
const OPTIONAL_HEADING = "## 可选任务扩展 · Day 31–35";

function paperRows(markdown) {
  return [...markdown.matchAll(/^\|\s*(\d+)\s*\|[^\n]*?\]\(\/papers\/([^/]+)\/\)[^\n]*$/gm)]
    .map(match => ({ day: Number(match[1]), slug: match[2] }));
}

function allCoreDayNumbers(markdown) {
  return [...markdown.matchAll(/^\|\s*(\d{1,2})\s*\|/gm)].map(match => Number(match[1]));
}

test("30-day core path has 30 distinct day rows (25 paper days + 5 review days)", () => {
  const marker = PATH_MD.indexOf(OPTIONAL_HEADING);
  assert.notEqual(marker, -1, "path.md must label Day 31–35 as an optional extension");
  const core = PATH_MD.slice(0, marker);
  const days = allCoreDayNumbers(core);
  const papers = paperRows(core);

  assert.deepEqual(days, Array.from({ length: 30 }, (_, i) => i + 1));
  assert.equal(papers.length, 25);
  assert.equal(new Set(papers.map(r => r.slug)).size, 25);
});

test("optional extension is Day 31–35 with ten unique existing papers", () => {
  const marker = PATH_MD.indexOf(OPTIONAL_HEADING);
  assert.notEqual(marker, -1);
  const extensionRows = paperRows(PATH_MD.slice(marker));
  assert.deepEqual([...new Set(extensionRows.map(row => row.day))], [31, 32, 33, 34, 35]);
  assert.equal(extensionRows.length, 10);
  assert.equal(new Set(extensionRows.map(row => row.slug)).size, 10);
  for (let day = 31; day <= 35; day += 1) {
    assert.equal(extensionRows.filter(row => row.day === day).length, 2, `Day ${day} must have two papers`);
  }

  for (const row of paperRows(PATH_MD)) {
    assert.equal(fs.existsSync(path.join(ROOT, "notes", `${row.slug}.md`)), true, `missing note: ${row.slug}`);
  }
});

test("/learn/path/ renders inline progress bar and exactly 30 checkboxes for core days only", () => {
  const { data, content } = matter(PATH_MD);
  const html = buildLearnPage({ slug: "path", title: data.title, intro: data.intro, body: content }, []);

  assert.match(html, /id="syl-progress"/);
  assert.equal((html.match(/data-syl-day="\d+"/g) || []).length, 30);
  assert.doesNotMatch(html, /data-syl-day="31"/);
  assert.doesNotMatch(html, /href="\/syllabus\/"/);
});
