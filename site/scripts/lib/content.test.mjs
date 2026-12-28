// content.mjs 纯函数单元测试：排序与笔记加载。
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { NOTES_DIR } from "./config.mjs";
import { PAPERS, comparePaperDisplayOrder, eraComparator, loadNotes } from "./content.mjs";

test("eraComparator orders founder → classic → frontier with tiebreak", () => {
  const sample = [
    { slug: "c", era: "frontier", year: 2025, num: 3 },
    { slug: "a", era: "founder", year: 2021, num: 10 },
    { slug: "b2", era: "classic", year: 2024, num: 2 },
    { slug: "b1", era: "classic", year: 2023, num: 5 },
  ];
  assert.deepEqual(
    [...sample].sort(eraComparator({ tiebreak: "year" })).map(x => x.slug),
    ["a", "b1", "b2", "c"],
  );
  assert.deepEqual(
    [...sample].sort(eraComparator({ tiebreak: "num" })).map(x => x.slug),
    ["a", "b2", "b1", "c"],
  );
});

test("PAPERS uses slug as the deterministic tie-break and has unique display numbers", () => {
  const reversedTie = [{ num: 7, slug: "zeta" }, { num: 7, slug: "alpha" }];
  assert.deepEqual(reversedTie.sort(comparePaperDisplayOrder).map((paper) => paper.slug), ["alpha", "zeta"]);
  const sorted = [...PAPERS].sort(comparePaperDisplayOrder);
  assert.deepEqual(PAPERS.map((paper) => paper.slug), sorted.map((paper) => paper.slug));
  assert.equal(new Set(PAPERS.map(p => p.num)).size, PAPERS.length);
});

test("loadNotes exposes canonical path, hash, source, and lifecycle fields dynamically", () => {
  const expectedCount = fs.readdirSync(NOTES_DIR).filter((file) => file.endsWith(".md")).length;
  const notes = loadNotes();
  assert.equal(notes.length, expectedCount);
  assert.ok(notes.length > 0);
  assert.ok(notes.every((note) => note.notePath === `notes/${note.slug}.md`));
  assert.ok(notes.every((note) => /^[a-f0-9]{64}$/.test(note.noteSha256)));
  assert.ok(notes.every((note) => typeof note.sourcePath === "string" && note.sourcePath.length > 0));
  assert.ok(notes.every((note) => note.generated_at === null || /^\d{4}-\d{2}-\d{2}$/.test(note.generated_at)));
  assert.ok(notes.every((note) => note.content_modified === null || /^\d{4}-\d{2}-\d{2}$/.test(note.content_modified)));
});
