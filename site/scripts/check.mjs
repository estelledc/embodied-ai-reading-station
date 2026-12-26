#!/usr/bin/env node
// Build healthcheck — 验证构建产物完整性、全量站内链接/图片可达性、KaTeX 公式闭合与安全性（零注水字数/八股章节门禁）。
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import matter from "gray-matter";
import { TASK_SLUGS } from "./constants.mjs";
import { loadCanonicalContentCommit } from "./lib/data-api.mjs";
import {
  formatServiceWorkerBuildId,
  loadSiteCommit,
} from "./lib/assets.mjs";
import { BUILD_DATE, GENERATED_AT, SITE_URL } from "./lib/config.mjs";
import { validateLatexDelimiters } from "./lib/markdown.mjs";
import { DATA_API_CONTRACT } from "./lib/provenance-schema.mjs";
import {
  GOVERNANCE_CONTRACT,
  buildGovernanceReferences,
  validateGovernanceFieldBindings,
  validateLicenseDocument,
} from "./lib/governance.mjs";
import {
  CSP_PRODUCTION_STATUS,
  CSP_REPORT_ONLY_HEADER_NAME,
  assertHtmlSecurity,
  createCspReportOnlyManifest,
  decodeHtmlAttributeValue,
  scanCssResourcePolicy,
  scanHtmlResourcePolicy,
  scanHtmlSecurity,
} from "./lib/csp.mjs";
import {
  evaluateRouteImageBudget,
  measureRouteImageBudget,
  normalizeRouteHtmlForBase,
} from "./lib/route-budget.mjs";
import {
  formatProvenanceRepositoryErrors,
  validateProvenanceRepositoryFile,
} from "./lib/provenance-validator.mjs";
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
  "./data-api.js",
  "./reading-progress.js",
  "./quick-filter.js",
  "./keyboard.js",
  "./more-nav.js",
  "./theme-toggle.js",
  "./page-behaviors.js",
  "./math-render.js",
  "./deck/deck.css",
  "./deck/deck.js",
  "./link-preview.js",
  "./sw-register.js",
  "./svg-export.js",
  "./favicon.svg",
  "./site.webmanifest",
]);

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

function readWorkerStringConstant(source, name) {
  const matches = [...source.matchAll(new RegExp(`^const\\s+${name}\\s*=\\s*"([^"]*)"\\s*;$`, "gm"))];
  if (matches.length > 1) throw new Error(`${name} must have one exact declaration`);
  return matches.length === 1 ? matches[0][1] : null;
}

function readWorkerTemplateConstant(source, name) {
  const matches = [...source.matchAll(new RegExp(`^const\\s+${name}\\s*=\\s*\\x60([^\\x60]*)\\x60\\s*;$`, "gm"))];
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
  let urls;
  try {
    urls = JSON.parse(`[${withoutComments}]`);
  } catch {
    throw new Error("SHELL_URLS must contain only static JSON string entries");
  }
  if (!Array.isArray(urls) || urls.length === 0 || urls.some(value => typeof value !== "string")) {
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

console.log("\n=== Source & provenance integrity ===");
const provenance = validateProvenanceRepositoryFile({ root: ROOT });
if (!provenance.ok) {
  const rendered = formatProvenanceRepositoryErrors(provenance.errors);
  console.log(rendered.split("\n").map((line) => `  ✗ ${line}`).join("\n"));
}
check("papers/provenance.json exact schema v2", () => (
  provenance.phases.schema.ok || `${provenance.phases.schema.errors.length} schema error(s)`
));
check("当前 note/source/asset 文件与 manifest 哈希一致", () => (
  provenance.phases.current.ok || `${provenance.phases.current.errors.length} repository error(s)`
));
if (!provenance.ok) {
  console.log("\n=== Summary ===");
  console.log(`  ${pass} passed, ${fail} failed`);
  process.exit(1);
}

const licenseCheck = validateLicenseDocument({ root: ROOT });
const governanceBindings = validateGovernanceFieldBindings();
check("根目录 LICENSE 为有效 MIT 纯文本文件", () => licenseCheck.ok || licenseCheck.errors.join("; "));
check("许可类别字段绑定有效 provenance v2 字段", () => governanceBindings.ok || governanceBindings.errors.join("; "));

const { SYLLABUS_WEEKS } = await import("./lib/views/aggregates.mjs");

console.log("\n=== Static pages ===");
const requiredPages = [
  "index.html",
  "guide/index.html",
  "papers/index.html",
  "topics/index.html",
  "compare/index.html",
  "timeline/index.html",
  "graph/index.html",
  "tags/index.html",
  "heatmap/index.html",
  "venues/index.html",
  "stats/index.html",
  "glossary/index.html",
  "lists/index.html",
  "issues/index.html",
  "learn/index.html",
  "about/index.html",
  "404.html",
  "sitemap.xml",
  "robots.txt",
  "feed.xml",
  "llms.txt",
  "favicon.svg",
  "site.webmanifest",
  "data-api.js",
  "data/papers.json",
  "data/v2/papers.json",
  "data/v2/index.json",
  "data/v2/provenance.json",
  "data/tags.json",
  "data/topics.json",
  "data/index.json",
  "csp-report-only.json",
];
for (const p of requiredPages) {
  check(p, () => fs.existsSync(path.join(DIST, p)) || `missing: ${p}`);
}
check("不再生成冗余 dist/governance/ 路由", () => (
  !fs.existsSync(path.join(DIST, "governance")) || "dist/governance still exists"
));

const builtIndexHtml = fs.readFileSync(path.join(DIST, "index.html"), "utf8");
const builtBaseMatch = builtIndexHtml.match(/href="([^"]*)\/styles\.css"/);
const builtBase = builtBaseMatch ? builtBaseMatch[1] : "";

console.log("\n=== Topics & Eras ===");
const topicsJson = JSON.parse(fs.readFileSync(path.join(NOTES, "topics.json"), "utf8")).topics;
for (const t of topicsJson) {
  check(`/topics/${t.id}/`, () => fs.existsSync(path.join(DIST, "topics", t.id, "index.html")) || `missing topic page: ${t.id}`);
}
for (const e of ["founder", "classic", "frontier"]) {
  check(`/eras/${e}/`, () => fs.existsSync(path.join(DIST, "eras", e, "index.html")) || `missing era: ${e}`);
}

console.log("\n=== Notes frontmatter & source references ===");
const VALID_STATUS = new Set(["auto-summary", "auto-summary-light", "deep-read", "stub", "missing"]);
const noteFiles = fs.readdirSync(NOTES).filter(f => f.endsWith(".md")).sort();
const slugs = new Set();
let titleMissing = 0, topicMissing = 0, numMissing = 0, dupes = 0, invalidStatus = 0;
const badSources = [];
for (const f of noteFiles) {
  const raw = fs.readFileSync(path.join(NOTES, f), "utf8");
  const { data } = matter(raw);
  const slug = f.replace(/\.md$/, "");
  if (!data.title) titleMissing++;
  if (!data.topic) topicMissing++;
  if (!data.num) numMissing++;
  if (data.status && !VALID_STATUS.has(data.status)) invalidStatus++;
  if (slugs.has(slug)) dupes++;
  slugs.add(slug);
  const sourceVal = String(data["来源"] ?? data.source ?? "").trim();
  const srcCheck = validateSourceReference({ root: ROOT, noteSlug: slug, source: sourceVal });
  if (!srcCheck.ok) badSources.push(`${slug}: ${srcCheck.reason}`);
}
check(`${noteFiles.length} 篇笔记加载且无重复 slug`, () => dupes === 0 || `${dupes} 篇 slug 冲突`);
check("title / topic / num / status 字段全部合法", () => (
  (titleMissing === 0 && topicMissing === 0 && numMissing === 0 && invalidStatus === 0)
  || `titleMissing=${titleMissing}, topicMissing=${topicMissing}, numMissing=${numMissing}, invalidStatus=${invalidStatus}`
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
      if (!res.ok) {
        latexErrors.push(`${label}/${f}: ${res.errors[0]}`);
      }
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

console.log("\n=== Data API ===");
const papersJson = JSON.parse(fs.readFileSync(path.join(DIST, "data", "papers.json"), "utf8"));
const legacyIndex = JSON.parse(fs.readFileSync(path.join(DIST, "data", "index.json"), "utf8"));
const papersV2 = JSON.parse(fs.readFileSync(path.join(DIST, "data", "v2", "papers.json"), "utf8"));
const indexV2 = JSON.parse(fs.readFileSync(path.join(DIST, "data", "v2", "index.json"), "utf8"));
const publishedProvenanceBytes = fs.readFileSync(path.join(DIST, "data", "v2", "provenance.json"));
const canonicalProvenanceBytes = fs.readFileSync(path.join(ROOT, "papers", "provenance.json"));
const canonicalContentCommit = loadCanonicalContentCommit();
const exactKeys = (value, expected) => (
  value !== null
  && typeof value === "object"
  && !Array.isArray(value)
  && JSON.stringify(Object.keys(value)) === JSON.stringify(expected)
);

check("papers.json 数量等于 notes 数量且字段齐全", () => {
  if (papersJson.length !== noteFiles.length) return `${papersJson.length} vs ${noteFiles.length}`;
  const bad = papersJson.find(p => !p.slug || !p.title || !p.url);
  return !bad || `bad entry: ${JSON.stringify(bad).slice(0, 60)}`;
});
check("v2 papers/index 使用精确 2.0.0 envelope 且 content_commit 一致", () => {
  if (!exactKeys(papersV2, DATA_API_CONTRACT.envelope_fields)) return "papers envelope fields drift";
  if (!exactKeys(indexV2, DATA_API_CONTRACT.envelope_fields)) return "index envelope fields drift";
  if (papersV2.schema_version !== DATA_API_CONTRACT.schema_version) return "papers schema drift";
  if (indexV2.schema_version !== DATA_API_CONTRACT.schema_version) return "index schema drift";
  if (papersV2.content_commit !== canonicalContentCommit || indexV2.content_commit !== canonicalContentCommit) {
    return "content_commit mismatch";
  }
  return true;
});
check("公开 provenance v2 与 canonical manifest 逐字节一致", () => (
  publishedProvenanceBytes.equals(canonicalProvenanceBytes)
    || "data/v2/provenance.json bytes drift from papers/provenance.json"
));
check("legacy 数组与 v2 data 的 18 字段逐条一致", () => {
  if (!Array.isArray(papersV2.data) || papersV2.data.length !== noteFiles.length) return "v2 data count mismatch";
  const fields = JSON.stringify(DATA_API_CONTRACT.paper_record_fields);
  const driftedFields = papersV2.data.find(record => JSON.stringify(Object.keys(record)) !== fields);
  if (driftedFields) return `paper field drift: ${driftedFields.slug ?? "unknown"}`;
  return JSON.stringify(papersV2.data) === JSON.stringify(papersJson) || "legacy/v2 paper projection drift";
});
check("v2 index endpoint 与许可引用结构匹配", () => {
  if (!exactKeys(indexV2.data, DATA_API_CONTRACT.index_data_fields)) return "index data fields drift";
  if (!exactKeys(indexV2.data.deprecation, DATA_API_CONTRACT.deprecation_fields)) return "deprecation fields drift";
  if (!exactKeys(indexV2.data.license, DATA_API_CONTRACT.license_fields)) return "license fields drift";
  if (!exactKeys(indexV2.data.provenance, DATA_API_CONTRACT.provenance_reference_fields)) {
    return "provenance reference fields drift";
  }
  const expectedGovernance = buildGovernanceReferences({ route: value => builtBase + value });
  if (JSON.stringify(indexV2.data.license) !== JSON.stringify(expectedGovernance.license)) {
    return "license mapping drift";
  }
  if (JSON.stringify(indexV2.data.provenance) !== JSON.stringify(expectedGovernance.provenance)) {
    return "provenance mapping drift";
  }
  return true;
});
check("legacy data manifest 与 CSV 导出一致", () => {
  if (legacyIndex.content_commit !== canonicalContentCommit) return "legacy manifest content_commit drift";
  if (!legacyIndex.endpoints?.index_v2?.endsWith("/data/v2/index.json")) return "missing v2 index discovery";
  const csvPath = path.join(DIST, "data", "papers.csv");
  if (!fs.existsSync(csvPath)) return "missing papers.csv";
  const lines = fs.readFileSync(csvPath, "utf8").split("\n").filter(l => l.length > 0);
  return lines.length === papersJson.length + 1 || `CSV rows ${lines.length - 1} vs ${papersJson.length}`;
});

const topicsApiJson = JSON.parse(fs.readFileSync(path.join(DIST, "data", "topics.json"), "utf8"));
const topicLabelMap = new Map(topicsApiJson.map(t => [t.id, t.label]));
let drifted = 0;
for (const p of papersJson) {
  const expected = topicLabelMap.get(p.topic);
  if (expected && p.topicLabel !== expected) drifted++;
}
check("papers.json topicLabel 与 topics.json label 一致", () => drifted === 0 || `${drifted} 篇 drift`);

console.log("\n=== PWA / Service Worker / Meta ===");
{
  const sw = fs.readFileSync(path.join(DIST, "sw.js"), "utf8");
  const expectedBuildId = formatServiceWorkerBuildId(
    process.env.SOURCE_DATE_EPOCH === undefined
      ? new Date(String(papersV2.generated_at ?? ""))
      : BUILD_DATE,
    loadSiteCommit(),
  );
  const workerBuildId = readWorkerStringConstant(sw, "BUILD_ID");
  const workerSchemaVersion = readWorkerStringConstant(sw, "DATA_SCHEMA_VERSION");
  const workerContentCommit = readWorkerStringConstant(sw, "CONTENT_COMMIT");

  check("sw.js 注入精确 build/schema/content 常量且无残留 sentinel", () => {
    if (workerBuildId !== expectedBuildId) return `BUILD_ID drift: ${workerBuildId}`;
    if (workerSchemaVersion !== DATA_API_CONTRACT.schema_version) return "DATA_SCHEMA_VERSION drift";
    if (workerContentCommit !== canonicalContentCommit) return "CONTENT_COMMIT drift";
    const unresolved = [...new Set(sw.match(/__EAI_[A-Z0-9_]+__/g) ?? [])];
    return unresolved.length === 0 || `unresolved: ${unresolved.join(", ")}`;
  });
  check("SHELL_URLS 核心预缓存文件全部存在", () => {
    const urls = parseWorkerShellUrls(sw);
    const urlSet = new Set(urls);
    const missingCore = REQUIRED_CORE_SHELL_URLS.filter(value => !urlSet.has(value));
    if (missingCore.length > 0) return `missing core entries: ${missingCore.join(", ")}`;
    const missingFiles = [];
    for (const value of urls) {
      const relative = shellUrlToDistPath(value);
      const target = path.resolve(DIST, relative);
      if (!target.startsWith(`${DIST}${path.sep}`) || !fs.statSync(target, { throwIfNoEntry: false })?.isFile()) {
        missingFiles.push(`${value} -> ${relative}`);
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
  const notReady = [];
  const unexpectedResources = [];
  const iframeOrigins = new Set();

  for (const file of htmlFiles) {
    const relative = path.relative(DIST, file);
    const html = fs.readFileSync(file, "utf8");
    const inventory = scanHtmlSecurity(html, { source: relative });
    if (!inventory.ready) notReady.push(inventory);
    const resources = scanHtmlResourcePolicy(inventory);
    unexpectedResources.push(...resources.unexpectedResources);
    for (const origin of resources.iframeOrigins) iframeOrigins.add(origin);
  }

  check("全部生成 HTML 无 inline handler/script/<style>、javascript: URL 或危险元素", () => {
    if (notReady.length === 0) return true;
    try { assertHtmlSecurity(notReady[0]); } catch (error) { return error.message; }
    return `${notReady.length} HTML file(s) failed security scan`;
  });
  check("静态资源同源且 iframe 仅限批准教学沙盒", () => (
    unexpectedResources.length === 0
      && [...iframeOrigins].every(o => o === "https://playground.tensorflow.org")
  ) || `${unexpectedResources.slice(0, 3).join("; ") || `iframe origins: ${[...iframeOrigins].join(", ")}`}`);

  const cssUrls = [];
  function walkCss(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const target = path.join(dir, entry.name);
      if (entry.isDirectory()) walkCss(target);
      else if (entry.name.endsWith(".css")) {
        const css = fs.readFileSync(target, "utf8");
        const inventory = scanCssResourcePolicy(css, { source: path.relative(DIST, target) });
        cssUrls.push(...inventory.unexpectedResources);
      }
    }
  }
  walkCss(DIST);
  check("生成 CSS 的 url() 只使用同源或 data:", () => cssUrls.length === 0 || cssUrls.slice(0, 3).join("; "));

  const manifestPath = path.join(DIST, "csp-report-only.json");
  const expectedManifest = createCspReportOnlyManifest({ base: builtBase });
  const actualManifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  check("csp-report-only.json 与策略清单一致", () => (
    actualManifest.production_status === CSP_PRODUCTION_STATUS
    && actualManifest.header.name === CSP_REPORT_ONLY_HEADER_NAME
    && JSON.stringify(actualManifest) === JSON.stringify(expectedManifest)
  ) || "csp-report-only.json drift");
}

// 全量站内链接与图片检查（覆盖以 / 开头的根路径和所有相对路径如 foo.md / ../notes/foo.md）
{
  const attrRe = /\b(?:href|src)="([^"]+)"/g;
  const broken = [];
  let checkedCount = 0;

  function resolveInternalTarget(file, rawValue) {
    const decodedAttr = decodeHtmlAttributeValue(rawValue).trim();
    if (!decodedAttr) return null;
    if (/^(?:https?:|mailto:|tel:|data:|blob:|javascript:|vbscript:|\/\/|#|\?)/i.test(decodedAttr)) {
      return null;
    }
    const clean = decodedAttr.split(/[?#]/, 1)[0];
    if (!clean) return null;

    let decodedPath;
    try {
      decodedPath = decodeURIComponent(clean);
    } catch {
      return { ok: false, reason: "URI 解码失败" };
    }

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
      if (!res.ok) {
        broken.push({ file: path.relative(DIST, file), ref: rawRef, reason: res.reason });
      }
    }
  }
  if (broken.length > 0) {
    console.log("  站内死链/缺失资源清单（前 20 条）:");
    for (const b of broken.slice(0, 20)) {
      console.log(`    ✗ ${b.file} → ${b.ref} (${b.reason})`);
    }
  }
  check(`${htmlFiles.length} 个 HTML 页共 ${checkedCount} 处站内链接与图片（含相对路径）全部可达`, () => (
    broken.length === 0 || `${broken.length} 处站内死链或缺失图片`
  ));
}

console.log("\n=== Asset sizes & Route budgets ===");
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
  check(`dist 总大小 ${distMB}MB / ${allFiles.length} files (< 200MB)`, () => (
    totalBytes < 200 * 1024 * 1024 || `超过 200MB`
  ));

  const heavyHtml = allFiles.filter(f => f.path.endsWith(".html") && f.size > 350 * 1024);
  check("所有 HTML 单页 < 350KB", () => (
    heavyHtml.length === 0 || `${heavyHtml.length} 页超 350KB: ${heavyHtml.map(f => path.relative(DIST, f.path)).join(", ")}`
  ));

  const budgetedIndexHtml = normalizeRouteHtmlForBase(builtIndexHtml, { base: builtBase });
  const indexSize = Buffer.byteLength(budgetedIndexHtml);
  check(`首页 index.html ${(indexSize / 1024).toFixed(0)}KB < 250KB`, () => (
    indexSize < 250 * 1024 || `超预算: ${(indexSize / 1024).toFixed(0)}KB`
  ));

  const HOME_ROUTE_IMAGE_BUDGET = Object.freeze({
    maxRequests: 170,
    maxBytes: 9 * 1024 * 1024,
    maxCandidates: 285,
    maxCandidateBytes: 20 * 1024 * 1024,
  });
  const homeImageMetrics = measureRouteImageBudget(builtIndexHtml, {
    base: builtBase,
    readAssetSize(relativePath) {
      const target = path.resolve(DIST, relativePath);
      if (target !== DIST && !target.startsWith(`${DIST}${path.sep}`)) return null;
      const stat = fs.lstatSync(target);
      return stat.isFile() ? stat.size : null;
    },
  });
  const homeImageBudget = evaluateRouteImageBudget(homeImageMetrics, HOME_ROUTE_IMAGE_BUDGET);
  check("首页图片资源存在且在静态体积预算内", () => (
    homeImageBudget.ok || homeImageBudget.errors.map(e => e.message).join("; ")
  ));

  const cssSize = fs.statSync(path.join(DIST, "styles.css")).size;
  check(`styles.css ${(cssSize / 1024).toFixed(0)}KB < 135KB`, () => cssSize < 135 * 1024 || `超预算`);

  const IMG_EXT = /\.(webp|png|jpe?g|gif|svg|avif)$/i;
  const heavyImages = allFiles.filter(f => IMG_EXT.test(f.path) && f.size > 600 * 1024);
  check("单张图片均 < 600KB", () => (
    heavyImages.length === 0 || `${heavyImages.length} 张超 600KB`
  ));
}

console.log("\n=== Guide, Learning path & Local state contract ===");
{
  const guideSlugs = fs.readdirSync(GUIDE)
    .filter(f => f.startsWith("ch") && f.endsWith(".md"))
    .map(f => f.replace(/\.md$/, ""));
  let guideMissing = 0;
  for (const slug of guideSlugs) {
    if (!fs.existsSync(path.join(DIST, "guide", slug, "index.html"))) guideMissing++;
  }
  check(`${guideSlugs.length} 章教程 HTML 全部生成`, () => guideMissing === 0 || `${guideMissing} 章缺 HTML`);

  let taskMissing = 0;
  for (const slug of TASK_SLUGS) {
    if (!fs.existsSync(path.join(NOTES, `${slug}.md`))) taskMissing++;
  }
  check("13 篇核心代表论文笔记全部存在", () => taskMissing === 0 || `${taskMissing} 篇缺失`);

  const missingPrimers = topicsJson
    .flatMap(t => t.primer || [])
    .filter(s => !fs.existsSync(path.join(NOTES, `${s}.md`)));
  check("topics.json 所有 primer 入门论文均存在", () => (
    missingPrimers.length === 0 || `缺失: ${missingPrimers.join(", ")}`
  ));

  const syllabusHtml = fs.readFileSync(path.join(DIST, "syllabus", "index.html"), "utf8");
  const renderedDays = syllabusHtml.match(/data-syl-day="\d+"/g) || [];
  check("/syllabus/ 渲染 30 个核心课表勾选框", () => renderedDays.length === 30 || `${renderedDays.length} 个`);

  const missingControls = [
    "eai-state-export",
    "eai-state-import",
    "eai-state-import-file",
    "eai-state-restore-import",
    "eai-state-reset-path",
    "eai-state-reset-guide",
    "eai-state-reset-all",
  ].filter((id) => !builtIndexHtml.includes(`id="${id}"`));
  check("首页保留完整本地进度备份/导入/重置控件", () => (
    missingControls.length === 0 || `missing: ${missingControls.join(", ")}`
  ));
}

console.log(`\n=== Summary ===`);
console.log(`  ${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
