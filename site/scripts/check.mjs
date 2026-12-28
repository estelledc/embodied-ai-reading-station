#!/usr/bin/env node
// Build healthcheck — 验证构建产物完整性、全量站内链接/图片可达性、KaTeX 公式闭合、来源合法性与基础 HTML/CSS 安全性。
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { formatServiceWorkerBuildId, loadSiteCommit } from "./lib/assets.mjs";
import { BUILD_DATE, SITE_URL } from "./lib/config.mjs";
import { validateLatexDelimiters } from "./lib/markdown.mjs";
import { validateSourceReference } from "./lib/source-reference.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.resolve(__dirname, "..");
const ROOT = path.resolve(SITE, "..");
const DIST = path.join(SITE, "dist");
const NOTES = path.join(ROOT, "notes");
const GUIDE = path.join(ROOT, "guide");
const CONTENT = path.join(SITE, "content");

const REQUIRED_CORE_SHELL_URLS = Object.freeze([
  "./",
  "./styles.css",
  "./jx/tokens.css",
  "./jx/components.css",
  "./pagefind/pagefind-ui.css",
  "./pagefind/pagefind-ui.js",
  "./search.js",
  "./outline.js",
  "./reading-progress.js",
  "./quick-filter.js",
  "./keyboard.js",
  "./more-nav.js",
  "./theme-toggle.js",
  "./page-behaviors.js",
  "./math-render.js",
  "./link-preview.js",
  "./sw-register.js",
  "./favicon.svg",
  "./site.webmanifest",
]);

const REMOVED_ROUTES = [
  "deck",
  "quality",
  "syllabus",
  "cheatsheet",
  "compare",
  "lists",
  "eras",
  "random",
  "next",
  "discover",
  "contributors",
  "venues",
  "stats",
  "heatmap",
  "tags",
  "graph",
  "changelog",
  "site-map",
  "governance",
  "data/v2",
  "csp-report-only.json",
  "learn/glossary",
  "learn/related-papers",
];

let pass = 0, fail = 0;
function check(name, fn) {
  try {
    const r = fn();
    if (r === true || r === undefined) {
      console.log(`  ✓ ${name}`);
      pass++;
    } else {
      console.log(`  ✗ ${name}: ${r}`);
      fail++;
    }
  } catch (e) {
    console.log(`  ✗ ${name}: ${e.message}`);
    fail++;
  }
}

function decodeHtmlAttr(value) {
  return String(value ?? "")
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, "\"")
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">");
}

function readWorkerStringConstant(source, name) {
  const matches = [...source.matchAll(new RegExp(`^const\\s+${name}\\s*=\\s*"([^"]*)"\\s*;$`, "gm"))];
  if (matches.length > 1) throw new Error(`${name} must have one exact declaration`);
  return matches.length === 1 ? matches[0][1] : null;
}

function parseWorkerShellUrls(source) {
  const match = source.match(/\bconst\s+SHELL_URLS\s*=\s*\[([\s\S]*?)\]\s*;/);
  if (!match) throw new Error("SHELL_URLS array missing");
  const withoutComments = match[1]
    .replace(/^\s*\/\/.*$/gm, "")
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/,\s*$/, "");
  const urls = JSON.parse(`[${withoutComments}]`);
  if (!Array.isArray(urls) || urls.length === 0 || urls.some(v => typeof v !== "string")) {
    throw new Error("SHELL_URLS must be a non-empty string array");
  }
  if (new Set(urls).size !== urls.length) {
    throw new Error("SHELL_URLS must not contain duplicate entries");
  }
  return urls;
}

function shellUrlToDistPath(value) {
  if (value === "./") return "index.html";
  if (!value.startsWith("./") || value.includes("?") || value.includes("#")) {
    throw new Error(`invalid shell URL: ${value}`);
  }
  const relative = value.slice(2);
  if (!relative || path.posix.normalize(relative) !== relative || relative.startsWith("../")) {
    throw new Error(`unsafe shell URL: ${value}`);
  }
  return relative.endsWith("/") ? `${relative}index.html` : relative;
}

console.log("\n=== Static pages & removed routes ===");
const requiredPages = [
  "index.html",
  "guide/index.html",
  "papers/index.html",
  "topics/index.html",
  "timeline/index.html",
  "glossary/index.html",
  "issues/index.html",
  "learn/index.html",
  "learn/path/index.html",
  "learn/math-primer/index.html",
  "about/index.html",
  "404.html",
  "sitemap.xml",
  "robots.txt",
  "feed.xml",
  "llms.txt",
  "favicon.svg",
  "site.webmanifest",
  "data/papers.json",
  "data/topics.json",
  "data/papers.csv",
];
for (const p of requiredPages) {
  check(p, () => fs.existsSync(path.join(DIST, p)) || `missing: ${p}`);
}
check("已清理的冗余路由不再生成", () => {
  const leftovers = REMOVED_ROUTES.filter(r => fs.existsSync(path.join(DIST, r)));
  return leftovers.length === 0 || `still exists: ${leftovers.join(", ")}`;
});

const builtIndexHtml = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
const builtBaseMatch = builtIndexHtml.match(/href="([^"]*)\/styles\.css"/);
const builtBase = builtBaseMatch ? builtBaseMatch[1] : "";

console.log("\n=== Topics ===");
const topicsJson = JSON.parse(fs.readFileSync(path.join(NOTES, "topics.json"), "utf8")).topics;
for (const t of topicsJson) {
  check(`/topics/${t.id}/`, () => fs.existsSync(path.join(DIST, "topics", t.id, "index.html")) || `missing topic page: ${t.id}`);
}

console.log("\n=== Notes frontmatter & source references ===");
const noteFiles = fs.readdirSync(NOTES).filter(f => f.endsWith(".md")).sort();
const slugs = new Set();
const nums = new Set();
let titleMissing = 0, topicMissing = 0, numMissing = 0, dupes = 0, dupNums = 0;
const badSources = [];
for (const f of noteFiles) {
  const raw = fs.readFileSync(path.join(NOTES, f), "utf8");
  const { data } = matter(raw);
  const slug = f.replace(/\.md$/, "");
  if (!data.title) titleMissing++;
  if (!data.topic) topicMissing++;
  if (!data.num) numMissing++;
  if (slugs.has(slug)) dupes++;
  slugs.add(slug);
  if (data.num !== undefined) {
    const n = Number(data.num);
    if (nums.has(n)) dupNums++;
    nums.add(n);
  }
  const sourceVal = String(data["来源"] ?? data.source ?? "").trim();
  const srcCheck = validateSourceReference({ root: ROOT, noteSlug: slug, source: sourceVal });
  if (!srcCheck.ok) badSources.push(`${slug}: ${srcCheck.reason}`);
}
check(`${noteFiles.length} 篇笔记无重复 slug 且编号 num 唯一`, () => (
  (dupes === 0 && dupNums === 0) || `dupes=${dupes}, dupNums=${dupNums}`
));
check("title / topic / num 字段全部合法", () => (
  (titleMissing === 0 && topicMissing === 0 && numMissing === 0)
  || `titleMissing=${titleMissing}, topicMissing=${topicMissing}, numMissing=${numMissing}`
));
check("全部笔记来源引用（本地快照或 HTTPS 链接）合法", () => (
  badSources.length === 0 || badSources.slice(0, 5).join("; ")
));

let paperMissing = 0;
for (const f of noteFiles) {
  const slug = f.replace(/\.md$/, "");
  if (!fs.existsSync(path.join(DIST, "papers", slug, "index.html"))) paperMissing++;
}
check(`${noteFiles.length} 篇笔记均已生成静态 HTML 页`, () => paperMissing === 0 || `${paperMissing} 篇缺 HTML 页`);

console.log("\n=== KaTeX formula delimiter health ===");
{
  const latexErrors = [];
  const scanDirForLatex = (dir, label) => {
    if (!fs.existsSync(dir)) return;
    for (const f of fs.readdirSync(dir).filter(x => x.endsWith(".md")).sort()) {
      const raw = fs.readFileSync(path.join(dir, f), "utf8");
      const { content } = matter(raw);
      const res = validateLatexDelimiters(content);
      if (!res.ok) latexErrors.push(`${label}/${f}: ${res.errors[0]}`);
    }
  };
  scanDirForLatex(NOTES, "notes");
  scanDirForLatex(GUIDE, "guide");
  scanDirForLatex(CONTENT, "site/content");
  if (latexErrors.length > 0) {
    for (const msg of latexErrors.slice(0, 15)) console.log(`    ✗ ${msg}`);
  }
  check("notes / guide / site/content 全部 Markdown 公式分隔符闭合", () => (
    latexErrors.length === 0 || `${latexErrors.length} 个文件公式未闭合`
  ));
}

console.log("\n=== Data exports ===");
const papersJson = JSON.parse(fs.readFileSync(path.join(DIST, "data", "papers.json"), "utf8"));
const topicsApiJson = JSON.parse(fs.readFileSync(path.join(DIST, "data", "topics.json"), "utf8"));
check("papers.json 数量等于 notes 数量且字段齐全", () => {
  if (!Array.isArray(papersJson) || papersJson.length !== noteFiles.length) {
    return `${papersJson?.length} vs ${noteFiles.length}`;
  }
  const bad = papersJson.find(p => !p.slug || !p.title || !p.url);
  return !bad || `bad entry: ${JSON.stringify(bad).slice(0, 60)}`;
});
check("papers.csv 行数与 papers.json 一致", () => {
  const lines = fs.readFileSync(path.join(DIST, "data", "papers.csv"), "utf8").split("\n").filter(Boolean);
  return lines.length === papersJson.length + 1 || `CSV rows ${lines.length - 1} vs ${papersJson.length}`;
});
{
  const topicLabelMap = new Map(topicsApiJson.map(t => [t.id, t.label]));
  const drifted = papersJson.filter(p => topicLabelMap.get(p.topic) && p.topicLabel !== topicLabelMap.get(p.topic)).length;
  check("papers.json topicLabel 与 topics.json label 一致", () => drifted === 0 || `${drifted} 篇 drift`);
}

console.log("\n=== Service Worker & SEO Meta ===");
{
  const sw = fs.readFileSync(path.join(DIST, "sw.js"), "utf8");
  const workerBuildId = readWorkerStringConstant(sw, "BUILD_ID");
  const expectedBuildId = process.env.SOURCE_DATE_EPOCH !== undefined
    ? formatServiceWorkerBuildId(BUILD_DATE, loadSiteCommit())
    : null;

  check("sw.js 注入精确 BUILD_ID 且无残留 sentinel", () => {
    if (!workerBuildId || !/^\d{14}-[0-9a-f]{12}$/.test(workerBuildId)) {
      return `invalid BUILD_ID: ${workerBuildId}`;
    }
    if (expectedBuildId && workerBuildId !== expectedBuildId) {
      return `BUILD_ID drift: ${workerBuildId} != ${expectedBuildId}`;
    }
    const unresolved = [...new Set(sw.match(/__EAI_[A-Z0-9_]+__/g) ?? [])];
    return unresolved.length === 0 || `unresolved: ${unresolved.join(", ")}`;
  });

  check("SHELL_URLS 核心预缓存文件全部存在", () => {
    const urls = parseWorkerShellUrls(sw);
    const urlSet = new Set(urls);
    const missingCore = REQUIRED_CORE_SHELL_URLS.filter(v => !urlSet.has(v));
    if (missingCore.length > 0) return `missing core entries: ${missingCore.join(", ")}`;
    const missingFiles = [];
    for (const v of urls) {
      const relative = shellUrlToDistPath(v);
      const target = path.resolve(DIST, relative);
      if (!target.startsWith(`${DIST}${path.sep}`) || !fs.statSync(target, { throwIfNoEntry: false })?.isFile()) {
        missingFiles.push(`${v} -> ${relative}`);
      }
    }
    return missingFiles.length === 0 || `missing: ${missingFiles.join(", ")}`;
  });

  const canonicalSamples = [
    ["index.html", "/"],
    ["papers/index.html", "/papers/"],
    ["topics/index.html", "/topics/"],
    ["topics/vlm-foundation/index.html", "/topics/vlm-foundation/"],
    ["guide/index.html", "/guide/"],
    ["guide/ch01-why-embodied-ai/index.html", "/guide/ch01-why-embodied-ai/"],
    ["learn/index.html", "/learn/"],
    ["learn/path/index.html", "/learn/path/"],
    ["issues/01/index.html", "/issues/01/"],
    ["papers/clip/index.html", "/papers/clip/"],
    ["glossary/index.html", "/glossary/"],
    ["timeline/index.html", "/timeline/"],
    ["about/index.html", "/about/"],
  ];
  const badCanonicals = [];
  for (const [file, route] of canonicalSamples) {
    const html = fs.readFileSync(path.join(DIST, file), "utf8");
    const canonical = html.match(/<link rel="canonical" href="([^"]+)">/)?.[1];
    const expected = `${SITE_URL}${route}`;
    if (canonical !== expected) badCanonicals.push(`${file}: ${canonical || "missing"} != ${expected}`);
  }
  check(`${canonicalSamples.length} 个代表页面 canonical 指向自身`, () => badCanonicals.length === 0 || badCanonicals.join("; "));

  const notFound = fs.readFileSync(path.join(DIST, "404.html"), "utf8");
  check("404 页为 noindex 且不输出 JSON-LD", () => (
    notFound.includes('<meta name="robots" content="noindex, nofollow">')
    && !notFound.includes("application/ld+json")
  ) || "404 indexing contract broken");
}

console.log("\n=== HTML/CSS Security & Full Internal Link/Image Health ===");
const htmlFiles = [];
function walkHtml(dir) {
  if (!fs.existsSync(dir)) return;
  for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, f.name);
    if (f.isDirectory()) walkHtml(full);
    else if (f.name.endsWith(".html")) htmlFiles.push(full);
  }
}
walkHtml(DIST);

{
  const securityErrors = [];
  const iframeOrigins = new Set();

  for (const file of htmlFiles) {
    const rel = path.relative(DIST, file);
    const html = fs.readFileSync(file, "utf8");
    // Strip script/style tag bodies only for safe tag inspection; inspect executable inline scripts explicitly
    for (const m of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
      const attrs = m[1] || "";
      if (!/\bsrc\s*=/i.test(attrs) && !/\btype\s*=\s*["']application\/(?:ld\+)?json["']/i.test(attrs)) {
        securityErrors.push(`${rel}: inline executable <script>`);
      }
    }
    if (/<style\b/i.test(html)) securityErrors.push(`${rel}: inline <style> tag`);
    const withoutCode = html.replace(/<(?:code|pre|script)\b[\s\S]*?<\/(?:code|pre|script)>/gi, "");
    if (/\son[a-z][a-z0-9_-]*\s*=/i.test(withoutCode)) securityErrors.push(`${rel}: inline event handler`);
    if (/\b(?:href|src)\s*=\s*["']\s*javascript:/i.test(withoutCode)) securityErrors.push(`${rel}: javascript: URL`);
    for (const m of withoutCode.matchAll(/<iframe\b[^>]*\bsrc="([^"]+)"/gi)) {
      try { iframeOrigins.add(new URL(decodeHtmlAttr(m[1])).origin); }
      catch { securityErrors.push(`${rel}: invalid iframe src`); }
    }
  }

  check("全部生成 HTML 无可执行 inline script、<style>、on* 事件或 javascript: URL", () => (
    securityErrors.length === 0 || securityErrors.slice(0, 5).join("; ")
  ));
  check("嵌入 iframe 仅限批准教学沙盒", () => (
    [...iframeOrigins].every(o => o === "https://playground.tensorflow.org")
    || `unexpected iframe origins: ${[...iframeOrigins].join(", ")}`
  ));

  const badCssUrls = [];
  function walkCss(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const target = path.join(dir, entry.name);
      if (entry.isDirectory()) walkCss(target);
      else if (entry.name.endsWith(".css")) {
        const css = fs.readFileSync(target, "utf8");
        for (const m of css.matchAll(/url\(\s*['"]?([^)'"\s]+)['"]?\s*\)/gi)) {
          const ref = m[1];
          if (/^(?:https?:|\/\/)/i.test(ref)) badCssUrls.push(`${path.relative(DIST, target)}: ${ref}`);
        }
      }
    }
  }
  walkCss(DIST);
  check("生成 CSS 的 url() 全部同源或 data:", () => badCssUrls.length === 0 || badCssUrls.slice(0, 3).join("; "));
}

// 全量站内链接与图片可达性扫描
{
  const attrRe = /\b(?:href|src)="([^"]+)"/g;
  const broken = [];
  let checkedCount = 0;

  function resolveInternalTarget(file, rawValue) {
    const decodedAttr = decodeHtmlAttr(rawValue).trim();
    if (!decodedAttr) return null;
    if (/^(?:https?:|mailto:|tel:|data:|blob:|javascript:|vbscript:|\/\/|#|\?)/i.test(decodedAttr)) {
      return null;
    }
    const clean = decodedAttr.split(/[?#]/, 1)[0];
    if (!clean) return null;

    let decodedPath;
    try { decodedPath = decodeURIComponent(clean); }
    catch { return { ok: false, reason: "URI 解码失败" }; }

    let candidate;
    if (decodedPath.startsWith("/")) {
      let stripped = decodedPath;
      if (builtBase && stripped === builtBase) stripped = "/";
      else if (builtBase && stripped.startsWith(`${builtBase}/`)) stripped = stripped.slice(builtBase.length);
      candidate = path.resolve(DIST, `.${stripped}`);
      if (decodedPath.endsWith("/")) candidate = path.join(candidate, "index.html");
    } else {
      candidate = path.resolve(path.dirname(file), decodedPath);
      if (decodedPath.endsWith("/")) candidate = path.join(candidate, "index.html");
    }

    if (candidate !== DIST && !candidate.startsWith(`${DIST}${path.sep}`)) {
      return { ok: false, reason: "越出 dist 根目录" };
    }
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return { ok: true };
    if (fs.existsSync(`${candidate}.html`) && fs.statSync(`${candidate}.html`).isFile()) return { ok: true };
    if (fs.existsSync(path.join(candidate, "index.html")) && fs.statSync(path.join(candidate, "index.html")).isFile()) {
      return { ok: true };
    }
    return { ok: false, reason: "目标文件不存在" };
  }

  for (const file of htmlFiles) {
    const html = fs.readFileSync(file, "utf8");
    attrRe.lastIndex = 0;
    let match;
    while ((match = attrRe.exec(html))) {
      const rawRef = match[1];
      const res = resolveInternalTarget(file, rawRef);
      if (res === null) continue;
      checkedCount++;
      if (!res.ok) broken.push({ file: path.relative(DIST, file), ref: rawRef, reason: res.reason });
    }
  }
  if (broken.length > 0) {
    console.log("  站内死链/缺失资源清单（前 20 条）:");
    for (const b of broken.slice(0, 20)) console.log(`    ✗ ${b.file} → ${b.ref} (${b.reason})`);
  }
  check(`${htmlFiles.length} 个 HTML 页共 ${checkedCount} 处站内链接与图片（含相对路径）全部可达`, () => (
    broken.length === 0 || `${broken.length} 处站内死链或缺失图片`
  ));
}

console.log("\n=== Asset sizes ===");
{
  const allFiles = [];
  function walkAll(dir) {
    if (!fs.existsSync(dir)) return;
    for (const f of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, f.name);
      if (f.isDirectory()) walkAll(full);
      else allFiles.push({ path: full, size: fs.statSync(full).size });
    }
  }
  walkAll(DIST);
  const totalBytes = allFiles.reduce((s, f) => s + f.size, 0);
  const distMB = (totalBytes / 1024 / 1024).toFixed(1);
  check(`dist 总大小 ${distMB}MB / ${allFiles.length} files (< 100MB)`, () => (
    totalBytes < 100 * 1024 * 1024 || `超过 100MB`
  ));

  const heavyHtml = allFiles.filter(f => f.path.endsWith(".html") && f.size > 350 * 1024);
  check("所有 HTML 单页 < 350KB", () => (
    heavyHtml.length === 0 || `${heavyHtml.length} 页超 350KB`
  ));

  const indexSize = Buffer.byteLength(builtIndexHtml);
  check(`首页 index.html ${(indexSize / 1024).toFixed(0)}KB < 250KB`, () => (
    indexSize < 250 * 1024 || `超预算: ${(indexSize / 1024).toFixed(0)}KB`
  ));

  const cssSize = fs.statSync(path.join(DIST, "styles.css")).size;
  check(`styles.css ${(cssSize / 1024).toFixed(0)}KB < 135KB`, () => cssSize < 135 * 1024 || `超预算`);

  const IMG_EXT = /\.(webp|png|jpe?g|gif|svg|avif)$/i;
  const heavyImages = allFiles.filter(f => IMG_EXT.test(f.path) && f.size > 600 * 1024);
  check("单张图片均 < 600KB", () => heavyImages.length === 0 || `${heavyImages.length} 张超 600KB`);
}

console.log("\n=== Guide, Learning path & Local state contract ===");
{
  const guideSlugs = fs.readdirSync(GUIDE)
    .filter(f => f.startsWith("ch") && f.endsWith(".md"))
    .map(f => f.replace(/\.md$/, ""));
  const guideMissing = guideSlugs.filter(s => !fs.existsSync(path.join(DIST, "guide", s, "index.html"))).length;
  check(`${guideSlugs.length} 章教程 HTML 全部生成`, () => guideMissing === 0 || `${guideMissing} 章缺 HTML`);

  const missingPrimers = topicsJson
    .flatMap(t => t.primer || [])
    .filter(s => !fs.existsSync(path.join(NOTES, `${s}.md`)));
  check("topics.json 所有 primer 入门论文均存在", () => (
    missingPrimers.length === 0 || `缺失: ${missingPrimers.join(", ")}`
  ));

  const pathHtml = fs.readFileSync(path.join(DIST, "learn", "path", "index.html"), "utf8");
  const renderedDays = pathHtml.match(/data-syl-day="\d+"/g) || [];
  check("/learn/path/ 渲染 30 个核心路径勾选框", () => renderedDays.length === 30 || `${renderedDays.length} 个`);

  const missingControls = [
    "eai-state-export",
    "eai-state-import",
    "eai-state-import-file",
    "eai-state-restore-import",
    "eai-state-reset-path",
    "eai-state-reset-guide",
    "eai-state-reset-all",
  ].filter(id => !builtIndexHtml.includes(`id="${id}"`));
  check("首页保留完整本地进度备份/导入/重置控件", () => (
    missingControls.length === 0 || `missing: ${missingControls.join(", ")}`
  ));
}

console.log(`\n=== Summary ===`);
console.log(`  ${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
