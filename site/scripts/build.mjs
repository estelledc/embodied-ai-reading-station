#!/usr/bin/env node
// Build the Embodied AI learning station: markdown guide & notes → static HTML.

import fs from "node:fs";
import path from "node:path";
import matter from "gray-matter";
import { SITE, ROOT, DIST, url } from "./lib/config.mjs";
import { ensure, copyDir, read, write, copyStatic, copyAssets } from "./lib/assets.mjs";
import { generateProvenanceFile } from "./lib/provenance.mjs";
import { stripFirstH1, rewriteStationLinks, normalizeLatexDelimiters } from "./lib/markdown.mjs";
import { TOPIC_ORDER, PAPERS, PAPER_SLUGS, inferTags, discoverGuide, loadNotes, eraComparator } from "./lib/content.mjs";
import { buildIndex, buildNotePage, buildPapersIndex } from "./lib/views/papers.mjs";
import { buildGuideIndex, buildGuidePage } from "./lib/views/guide.mjs";
import {
  buildTopics, buildTopicLanding, buildGlossary, buildTagsIndex, buildTagPage,
  READING_LISTS, buildReadingLists, buildEraPage, buildSyllabus, buildCheatsheet,
  buildDiscover, buildQuality, buildStats, buildVenueStats, buildHeatmap,
  buildCompare, buildGraph, buildTimeline,
} from "./lib/views/aggregates.mjs";
import { buildLearnIndex, buildLearnPage, buildIssueIndex, buildIssuePage, issuePaperSlugs } from "./lib/views/learn.mjs";
import {
  buildNext, buildRandom, buildSiteMap, buildContributors,
  buildChangelog, build404, buildAbout,
} from "./lib/views/meta.mjs";
import { buildFeed, writeDataFiles, writeSeoFiles } from "./lib/views/seo.mjs";

function build() {
  const startTime = Date.now();
  let stageStart = startTime;
  function stage(name) {
    const now = Date.now();
    const ms = now - stageStart;
    if (name) console.log(`  ${name}: ${ms}ms`);
    stageStart = now;
  }
  console.log("→ build start");

  // 自动同步 papers/provenance.json（消除手工两阶段更新与内容修改死锁）
  generateProvenanceFile({ root: ROOT });
  stage("sync provenance");

  if (fs.existsSync(DIST)) fs.rmSync(DIST, { recursive: true });
  ensure(DIST);
  stage("wipe dist");

  copyStatic();

  const notes = loadNotes();
  console.log(`  loaded ${notes.length} notes`);
  stage("load notes");

  for (const n of notes) {
    n.tags = inferTags(n);
  }
  const tagSet = new Set();
  for (const n of notes) (n.tags || []).forEach(t => tagSet.add(t));
  console.log(`  inferred ${tagSet.size} tags across ${notes.length} notes`);
  stage("infer tags");

  const guideData = discoverGuide();
  if (guideData.chapters.length > 0) {
    write(path.join(DIST, "guide", "index.html"), buildGuideIndex(guideData));
    for (const ch of guideData.chapters) {
      write(path.join(DIST, "guide", ch.slug, "index.html"), buildGuidePage(ch, guideData.chapters));
    }
    console.log(`  built ${guideData.chapters.length} guide chapter pages`);
    stage("guide pages");
  }

  const paperGuideMap = new Map();
  for (const ch of guideData.chapters) {
    const m = ch.raw.match(/<!--\s*papers:\s*(.+?)\s*-->/);
    if (!m) continue;
    const slugs = m[1].split(",").map(s => s.trim()).filter(Boolean);
    for (const slug of slugs) {
      if (!paperGuideMap.has(slug)) paperGuideMap.set(slug, []);
      paperGuideMap.get(slug).push({ num: ch.num, slug: ch.slug, title: ch.title });
    }
  }
  if (guideData.chapters.length > 0) {
    console.log(`  mapped ${paperGuideMap.size} papers to guide chapters`);
  }

  write(path.join(DIST, "index.html"), buildIndex(notes));
  write(path.join(DIST, "papers", "index.html"), buildPapersIndex(notes));

  write(path.join(DIST, "topics", "index.html"), buildTopics(notes));
  for (const t of TOPIC_ORDER) {
    write(path.join(DIST, "topics", t.id, "index.html"), buildTopicLanding(t, notes));
  }

  write(path.join(DIST, "timeline", "index.html"), buildTimeline(notes));
  write(path.join(DIST, "compare", "index.html"), buildCompare(notes));

  const glossaryHtml = buildGlossary(notes);
  if (glossaryHtml) write(path.join(DIST, "glossary", "index.html"), glossaryHtml);

  write(path.join(DIST, "graph", "index.html"), buildGraph(notes));
  write(path.join(DIST, "heatmap", "index.html"), buildHeatmap(notes));
  write(path.join(DIST, "venues", "index.html"), buildVenueStats(notes));
  write(path.join(DIST, "stats", "index.html"), buildStats(notes));
  write(path.join(DIST, "quality", "index.html"), buildQuality(notes));

  const cl = buildChangelog();
  if (cl) write(path.join(DIST, "changelog", "index.html"), cl);

  write(path.join(DIST, "contributors", "index.html"), buildContributors(notes));
  write(path.join(DIST, "random", "index.html"), buildRandom(notes));
  write(path.join(DIST, "next", "index.html"), buildNext(notes));
  write(path.join(DIST, "discover", "index.html"), buildDiscover(notes));
  write(path.join(DIST, "cheatsheet", "index.html"), buildCheatsheet(notes));
  write(path.join(DIST, "syllabus", "index.html"), buildSyllabus(notes));

  for (const era of ["founder", "classic", "frontier"]) {
    const html = buildEraPage(era, notes);
    if (html) write(path.join(DIST, "eras", era, "index.html"), html);
  }

  write(path.join(DIST, "lists", "index.html"), buildReadingLists(notes));
  writeDataFiles(notes);

  write(path.join(DIST, "tags", "index.html"), buildTagsIndex(notes));
  const allTags = new Set();
  for (const n of notes) (n.tags || []).forEach(t => allTags.add(t));
  for (const tag of allTags) {
    const nsForTag = notes.filter(n => (n.tags || []).includes(tag));
    write(path.join(DIST, "tags", tag, "index.html"), buildTagPage(tag, nsForTag));
  }

  write(path.join(DIST, "about", "index.html"), buildAbout(notes));

  function keywordsOf(note) {
    const t = note.title || "";
    const head = t.split(":")[0].trim();
    const kws = new Set();
    if (head) kws.add(head);
    if (note.slug && note.slug.length >= 3) {
      kws.add(note.slug.toUpperCase());
    }
    return [...kws].filter(k => k.length >= 3);
  }
  const kwIndex = notes.map(n => ({
    n,
    res: keywordsOf(n).map(kw => new RegExp(
      `(?:^|[\\s>(\\[\\*"'，。、])${kw.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?=[\\s)\\].,!?:;，。、'\"]|$)`
    )),
  }));
  const backlinkMap = new Map();
  for (const src of notes) {
    const body = src.body || "";
    const seen = new Set();
    for (const { n: target, res } of kwIndex) {
      if (target.slug === src.slug) continue;
      for (const re of res) {
        if (re.test(body)) { seen.add(target.slug); break; }
      }
    }
    for (const ref of seen) {
      if (!backlinkMap.has(ref)) backlinkMap.set(ref, []);
      backlinkMap.get(ref).push({ slug: src.slug, num: src.num, title: src.title, topicLabel: src.topicLabel, era: src.era || "classic" });
    }
  }

  const sortedByTopic = new Map();
  for (const t of TOPIC_ORDER) {
    const inT = notes.filter(n => n.topic === t.id).sort(eraComparator({ tiebreak: "year" }));
    sortedByTopic.set(t.id, inT);
  }

  console.log(`  built aggregate & data views`);

  const CONTENT_DIR = path.join(SITE, "content");
  const learnPages = [];
  const issuePages = [];
  if (fs.existsSync(CONTENT_DIR)) {
    for (const file of fs.readdirSync(CONTENT_DIR)) {
      if (!file.endsWith(".md")) continue;
      const slug = file.replace(/\.md$/, "");
      const raw = read(path.join(CONTENT_DIR, file));
      const { data, content } = matter(raw);
      const normalizedBody = normalizeLatexDelimiters(
        rewriteStationLinks(stripFirstH1(content), PAPER_SLUGS),
      );
      const entry = {
        slug,
        title: data.title || slug,
        order: data.order ?? 99,
        intro: data.intro || "",
        body: normalizedBody,
        issueNumber: data.issue_number || null,
        issueDate: data.issue_date || "",
      };
      if (entry.issueNumber) issuePages.push(entry);
      else learnPages.push(entry);
    }
    learnPages.sort((a, b) => a.order - b.order);
    issuePages.sort((a, b) => a.order - b.order);
  }

  const paperIssues = new Map();
  for (const issue of issuePages) {
    for (const slug of issuePaperSlugs(issue.body || "", notes)) {
      if (!paperIssues.has(slug)) paperIssues.set(slug, []);
      paperIssues.get(slug).push({
        number: issue.issueNumber,
        slug: issue.slug.replace("issue-", ""),
        title: issue.title.replace(/^Issue Nº \d+ — /, ""),
      });
    }
  }

  for (const n of notes) {
    const bl = [...(backlinkMap.get(n.slug) || [])].sort((a, b) => a.num - b.num);
    const tList = sortedByTopic.get(n.topic) || [];
    const idx = tList.findIndex(x => x.slug === n.slug);
    const prev = idx > 0 ? tList[idx - 1] : null;
    const next = idx >= 0 && idx < tList.length - 1 ? tList[idx + 1] : null;
    const issuesMentioning = paperIssues.get(n.slug) || [];
    const guideChaptersMentioning = paperGuideMap.get(n.slug) || [];
    write(path.join(DIST, "papers", n.slug, "index.html"), buildNotePage(n, bl, prev, next, issuesMentioning, guideChaptersMentioning));
  }
  console.log(`  built ${notes.length} paper pages`);
  stage("paper pages");

  write(path.join(DIST, "stats", "index.html"), buildStats(notes, backlinkMap));

  if (fs.existsSync(CONTENT_DIR)) {
    write(path.join(DIST, "learn", "index.html"), buildLearnIndex(learnPages));
    for (const p of learnPages) {
      write(path.join(DIST, "learn", p.slug, "index.html"), buildLearnPage(p, learnPages));
    }
    const glossaryRedirect = `<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<title>Redirecting to /glossary/</title>
<link rel="canonical" href="${url("/glossary/")}">
<meta http-equiv="refresh" content="0; url=${url("/glossary/")}">
</head><body>Redirecting to <a href="${url("/glossary/")}">/glossary/</a>…</body></html>
`;
    write(path.join(DIST, "learn", "glossary", "index.html"), glossaryRedirect);
    if (issuePages.length > 0) {
      write(path.join(DIST, "issues", "index.html"), buildIssueIndex(issuePages));
      for (const p of issuePages) {
        write(path.join(DIST, "issues", p.slug.replace("issue-", ""), "index.html"), buildIssuePage(p, notes));
      }
      const sortedIssues = [...issuePages].sort((a, b) => b.order - a.order);
      const latestIssue = sortedIssues[0];
      write(path.join(DIST, "index.html"), buildIndex(notes, latestIssue));
    }
  }

  write(path.join(DIST, "site-map", "index.html"), buildSiteMap(notes, issuePages, learnPages));
  write(path.join(DIST, "feed.xml"), buildFeed(issuePages, notes));
  write(path.join(DIST, "404.html"), build404(notes));
  writeSeoFiles(notes, guideData, issuePages, learnPages);

  copyAssets(PAPERS);
  stage("copy assets");

  const DECK_SRC = path.resolve(ROOT, "deck");
  if (fs.existsSync(DECK_SRC)) {
    const deckDst = path.join(DIST, "deck");
    copyDir(DECK_SRC, deckDst);
  }

  const elapsed = Math.round((Date.now() - startTime) / 1000 * 10) / 10;
  console.log(`✓ Built ${notes.length} note pages in ${elapsed}s → ${DIST}`);
  console.log(`  Open: http://localhost:8080/   (run \`npm run serve\`)`);
}

build();
