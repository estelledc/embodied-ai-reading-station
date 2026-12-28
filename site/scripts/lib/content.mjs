// 内容发现与加载：topics.json、notes/*.md frontmatter 扫描、guide 章节发现。

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import matter from "gray-matter";
import { NOTES_DIR, GUIDE_DIR, normalizeContentDate } from "./config.mjs";
import {
  extractTLDR, countWords, readingTime,
  rewriteImagePaths, rewriteGuideLinks, rewriteNoteLinks,
  normalizeLatexDelimiters, stripFirstH1,
} from "./markdown.mjs";

const TOPICS_JSON = path.join(NOTES_DIR, "topics.json");
export const TOPIC_ORDER = JSON.parse(fs.readFileSync(TOPICS_JSON, "utf8")).topics;
export const TOPIC_BY_ID = new Map(TOPIC_ORDER.map(t => [t.id, t]));

const NOTE_CACHE = new Map();

export function comparePaperDisplayOrder(a, b) {
  return a.num - b.num || a.slug.localeCompare(b.slug, "en");
}

export function discoverPapers() {
  const files = fs.readdirSync(NOTES_DIR).filter(f => f.endsWith(".md")).sort();
  const papers = [];
  for (const f of files) {
    const slug = f.replace(/\.md$/, "");
    const raw = fs.readFileSync(path.join(NOTES_DIR, f), "utf8");
    const parsed = matter(raw);
    NOTE_CACHE.set(slug, { raw, data: parsed.data, content: parsed.content });
    const { data } = parsed;
    if (!data.num || !data.topic) continue;
    const t = TOPIC_BY_ID.get(data.topic);
    if (!t) {
      console.warn(`unknown topic '${data.topic}' for ${slug}, skip`);
      continue;
    }
    papers.push({
      slug,
      num: Number(data.num),
      title: data.title || slug,
      topic: data.topic,
      topicLabel: t.label,
      topicRoman: t.roman,
      era: data.era || "classic",
    });
  }
  papers.sort(comparePaperDisplayOrder);
  return papers;
}

export const PAPERS = discoverPapers();
export const PAPER_SLUGS = new Set(PAPERS.map(p => p.slug));
export const PAPER_COUNT = PAPERS.length;
export const TOPIC_COUNT = TOPIC_ORDER.length;
export const GUIDE_CHAPTER_COUNT = fs.existsSync(GUIDE_DIR)
  ? fs.readdirSync(GUIDE_DIR).filter(f => f.startsWith("ch") && f.endsWith(".md")).length
  : 0;

const ERA_RANK = { founder: 0, classic: 1, frontier: 2 };

export function eraComparator({ tiebreak = "num" } = {}) {
  const tie = tiebreak === "year"
    ? (a, b) => (Number(a.year) || 9999) - (Number(b.year) || 9999) || a.num - b.num
    : (a, b) => a.num - b.num;
  return (a, b) => {
    const ea = ERA_RANK[a.era] ?? 1;
    const eb = ERA_RANK[b.era] ?? 1;
    if (ea !== eb) return ea - eb;
    return tie(a, b);
  };
}

export function discoverGuide() {
  if (!fs.existsSync(GUIDE_DIR)) return { chapters: [], readmeRaw: "" };
  const readmePath = path.join(GUIDE_DIR, "README.md");
  const readmeRaw = fs.existsSync(readmePath) ? fs.readFileSync(readmePath, "utf8") : "";
  const files = fs.readdirSync(GUIDE_DIR).filter(f => f.startsWith("ch") && f.endsWith(".md"));
  files.sort((a, b) => {
    const na = parseInt(a.replace(/^ch0?/, ""), 10);
    const nb = parseInt(b.replace(/^ch0?/, ""), 10);
    return na - nb;
  });
  const chapters = files.map(f => {
    const slug = f.replace(/\.md$/, "");
    const raw = fs.readFileSync(path.join(GUIDE_DIR, f), "utf8");
    const h1Match = raw.match(/^#\s+(.+)$/m);
    const title = h1Match ? h1Match[1] : slug;
    const numMatch = slug.match(/^ch(\d+)/);
    const num = numMatch ? parseInt(numMatch[1], 10) : 0;
    return { slug, filename: f, title, num, raw };
  });
  return { chapters, readmeRaw };
}

export function loadNotes() {
  const notes = [];
  for (const p of PAPERS) {
    const cached = NOTE_CACHE.get(p.slug);
    if (!cached) {
      notes.push({ ...p, status: "missing", body: "# 笔记尚未生成\n\n请稍后回来看。" });
      continue;
    }
    const { data, content } = cached;
    const rewritten = normalizeLatexDelimiters(
      rewriteNoteLinks(rewriteGuideLinks(rewriteImagePaths(content, p.slug)), PAPER_SLUGS),
    );
    const stripped = stripFirstH1(rewritten);
    const wc = countWords(stripped);
    notes.push({
      ...p,
      title: data.title || p.title,
      difficulty: data.difficulty || "",
      status: data.status || "deep-read",
      sourcePath: data["来源"] || data.source || "",
      notePath: `notes/${p.slug}.md`,
      noteSha256: crypto.createHash("sha256").update(cached.raw).digest("hex"),
      generated_at: normalizeContentDate(data.datePublished ?? data.published_at ?? data.generated_at),
      content_modified: normalizeContentDate(data.content_modified ?? data.updated_at ?? data.dateModified),
      dek: data.dek || "",
      era: data.era || "classic",
      year: data.year || null,
      venue: data.venue || "",
      tldr: extractTLDR(content),
      wordCount: wc,
      readingTime: readingTime(wc),
      body: stripped,
    });
  }
  return notes;
}
