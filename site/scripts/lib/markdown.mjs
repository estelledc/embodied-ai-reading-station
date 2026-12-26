// marked 配置与自定义 renderer + markdown 链接重写与 LaTeX 校验工具函数。

import fs from "node:fs";
import path from "node:path";
import { marked } from "marked";
import { SCENE_SECTION_RE, METHOD_SECTION_RE } from "../figure-section-utils.mjs";
import { SITE, BASE, url } from "./config.mjs";

// --- markdown renderer ------------------------------------------------------
const renderer = new marked.Renderer();
let figureCounter = 0;

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&(?!(?:#\d+|#x[\da-f]+|[a-z][\da-z]+);)/gi, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const URL_BASE = "https://same-site.invalid/";
const URL_CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const HTML_ENTITY_RE = /&(?:#\d+|#x[\da-f]+|[a-z][\da-z]+);/i;

function allowedMarkdownUrl(raw, { allowMailto = true } = {}) {
  if (typeof raw !== "string") return null;
  const candidate = raw.trim();
  if (URL_CONTROL_CHAR_RE.test(candidate) || HTML_ENTITY_RE.test(candidate)) return null;
  if (candidate.startsWith("//") || candidate.startsWith("\\\\")) return null;

  let parsed;
  try { parsed = new URL(candidate, URL_BASE); }
  catch { return null; }

  const hasScheme = /^[a-z][a-z\d+.-]*:/i.test(candidate);
  if (!hasScheme) {
    return parsed.origin === new URL(URL_BASE).origin ? candidate : null;
  }
  if (parsed.protocol === "http:" || parsed.protocol === "https:") return candidate;
  if (allowMailto && parsed.protocol === "mailto:") return candidate;
  return null;
}

renderer.image = (token) => {
  const { href, title, text } = token;
  const safeHref = allowedMarkdownUrl(href, { allowMailto: false });
  const safeText = escapeHtml(text || "");
  if (safeHref === null) return safeText;
  figureCounter++;
  const roman = ["i","ii","iii","iv","v","vi","vii","viii","ix","x","xi","xii"][figureCounter - 1] ?? String(figureCounter);
  let dims = "";
  if (safeHref.includes("/images/inline/") || safeHref.includes("/images/cards/") || safeHref.includes("/images/topics/")) {
    dims = ` width="1672" height="941"`;
  }
  const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
  const caption = safeText || escapeHtml(title || "");
  return `<figure><img src="${escapeHtml(safeHref)}" alt="${safeText}"${titleAttr}${dims} loading="lazy" decoding="async"/><figcaption><span class="plate">Fig. ${roman.toUpperCase()}</span>${caption}</figcaption></figure>`;
};

export function slugify(s) {
  return s.toLowerCase()
    .replace(/[^一-龥\w\s-]/g, "")
    .replace(/\s+/g, "-")
    .slice(0, 50) || "section";
}
const headingIds = new Map();
renderer.heading = function (token) {
  const { tokens, depth, text } = token;
  const inner = (tokens && this && this.parser)
    ? this.parser.parseInline(tokens)
    : text;
  if (depth === 2 || depth === 3) {
    let base = slugify(text);
    let id = base;
    let n = 2;
    while (headingIds.has(id)) id = `${base}-${n++}`;
    headingIds.set(id, true);
    return `<h${depth} id="${id}">${inner}</h${depth}>\n`;
  }
  return `<h${depth}>${inner}</h${depth}>\n`;
};

renderer.paragraph = function (token) {
  const tokens = token.tokens || [];
  const meaningful = tokens.filter(t => !(t.type === "text" && /^\s*$/.test(t.text || "")));
  if (meaningful.length === 1 && meaningful[0].type === "image") {
    return (this && this.parser ? this.parser.parseInline(tokens) : "") + "\n";
  }
  const inner = this && this.parser ? this.parser.parseInline(tokens) : (token.text || "");
  return `<p>${inner}</p>\n`;
};

renderer.link = function (token) {
  const { href, title, tokens } = token;
  const inner = (tokens && this && this.parser) ? this.parser.parseInline(tokens) : (token.text || href);
  const safeHref = allowedMarkdownUrl(href);
  if (safeHref === null) return inner;
  let finalHref = safeHref;
  if (safeHref.startsWith("/") && !safeHref.startsWith("//")) {
    finalHref = BASE + safeHref;
  }
  const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
  return `<a href="${escapeHtml(finalHref)}"${titleAttr}>${inner}</a>`;
};

// 保护 $$...$$ 与 $...$ 数学公式不被 CommonMark 剥离反斜杠（\%、\_、\;、\!、\,）或吞入 <em>
function normalizeProtectedMath(raw) {
  return raw.replace(/\\\\%/g, "\\%").replace(/\\\\_/g, "\\_");
}

const blockMath = {
  name: "blockMath",
  level: "block",
  start(src) {
    const idx = src.indexOf("$$");
    return idx >= 0 ? idx : undefined;
  },
  tokenizer(src) {
    const m = src.match(/^[ \t]*\$\$([\s\S]+?)\$\$[ \t]*(?:\n+|$)/);
    if (!m) return undefined;
    return { type: "blockMath", raw: m[0], text: normalizeProtectedMath(m[1]) };
  },
  renderer(token) {
    return `<p>$$${escapeHtml(token.text)}$$</p>\n`;
  },
};

const inlineMath = {
  name: "inlineMath",
  level: "inline",
  start(src) {
    const idx = src.indexOf("$");
    return idx >= 0 ? idx : undefined;
  },
  tokenizer(src) {
    const m = src.match(/^\$(?!\$)(?!\s)((?:\\.|[^$\n`])+?)(?<!\s)\$/);
    if (!m) return undefined;
    return { type: "inlineMath", raw: m[0], text: normalizeProtectedMath(m[1]) };
  },
  renderer(token) {
    return `$${escapeHtml(token.text)}$`;
  },
};

marked.use({ renderer, gfm: true, breaks: false, extensions: [blockMath, inlineMath] });

export function resetPageState() {
  figureCounter = 0;
  headingIds.clear();
}

// 在不触碰 fenced code 与 inline code 的前提下转换普通文本段
function mapMarkdownOutsideCode(md, transformText) {
  const codeSegments = [];
  const masked = md
    .replace(/```[\s\S]*?```|~~~[\s\S]*?~~~/g, (block) => {
      const idx = codeSegments.push(block) - 1;
      return `\u0000CODE_${idx}\u0000`;
    })
    .replace(/`[^`\n]+`/g, (span) => {
      const idx = codeSegments.push(span) - 1;
      return `\u0000CODE_${idx}\u0000`;
    });
  const transformed = transformText(masked);
  return transformed.replace(/\u0000CODE_(\d+)\u0000/g, (_, idx) => codeSegments[Number(idx)]);
}

// 将 \[...\] 与 \(...\) 统一规范化为 $$...$$ 与 $...$，使 KaTeX auto-render 全部正常渲染（避开 \\[6pt] 换行间距）
export function normalizeLatexDelimiters(md) {
  return mapMarkdownOutsideCode(md, (text) => (
    text
      .replace(/(?<!\\)\\\[([\s\S]+?)(?<!\\)\\\]/g, (_, expr) => `$$${expr}$$`)
      .replace(/(?<!\\)\\\(([^\n]+?)(?<!\\)\\\)/g, (_, expr) => `$${expr}$`)
  ));
}

// 校验 Markdown 中的 KaTeX 公式分隔符闭合（排除代码块、\\[6pt] 换行间距与美元金额如 $50 / $20,000）
export function validateLatexDelimiters(md) {
  const errors = [];
  const stripped = md
    .replace(/```[\s\S]*?```|~~~[\s\S]*?~~~/g, "")
    .replace(/`[^`\n]+`/g, "");

  const openBracket = (stripped.match(/(?<!\\)\\\[/g) || []).length;
  const closeBracket = (stripped.match(/(?<!\\)\\\]/g) || []).length;
  if (openBracket !== closeBracket) {
    errors.push(`\\[/\\] 数量不匹配 (${openBracket} vs ${closeBracket})`);
  }
  const openParen = (stripped.match(/(?<!\\)\\\(/g) || []).length;
  const closeParen = (stripped.match(/(?<!\\)\\\)/g) || []).length;
  if (openParen !== closeParen) {
    errors.push(`\\(/\\) 数量不匹配 (${openParen} vs ${closeParen})`);
  }
  const displayCount = (stripped.match(/(?<!\\)\$\$/g) || []).length;
  if (displayCount % 2 !== 0) {
    errors.push(`$$ 块级公式未闭合 (共 ${displayCount} 个 $$)`);
    return { ok: false, errors };
  }

  const withoutDisplay = stripped.replace(/(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$/g, "");
  const lines = withoutDisplay.split("\n");
  const currencyRe = /(?<!\\)\$\d[\d,.]*(?:[–-]\d[\d,.]*)?[kKmMbB]?(?!\s*(?:\\[a-zA-Z]+|[\^_=]))/g;
  for (let i = 0; i < lines.length; i++) {
    const rawCount = (lines[i].match(/(?<!\\)\$/g) || []).length;
    if (rawCount % 2 === 0) continue;
    // 若原始 $ 为奇数个，剥离独立美元金额（如 $50、$20k、~$9000）后再检查是否闭合
    const cleaned = lines[i].replace(currencyRe, "USD_AMOUNT");
    const count = (cleaned.match(/(?<!\\)\$/g) || []).length;
    if (count % 2 !== 0) {
      errors.push(`L${i + 1}: 单行 $ 未闭合 (${lines[i].trim().slice(0, 60)})`);
    }
  }
  return { ok: errors.length === 0, errors };
}

// --- inline figures ---------------------------------------------------------
export function injectInlineFigures(slug, body, paperTitle = "") {
  const inlineDir = path.join(SITE, "src", "images", "inline");
  const sceneImg = path.join(inlineDir, `${slug}-scene.webp`);
  const methodImg = path.join(inlineDir, `${slug}-method.webp`);

  const head = paperTitle ? paperTitle.split(":")[0].trim() : slug;
  let result = body;
  if (fs.existsSync(sceneImg)) {
    const sceneMd = `\n\n![${head} — 问题场景示意](${url(`/images/inline/${slug}-scene.webp`)})\n`;
    const sceneRe = new RegExp(`(${SCENE_SECTION_RE.source}[^\\n]*\\n[\\s\\S]*?)(?=\\n## )`);
    result = result.replace(sceneRe, (m) => m + sceneMd);
  }
  if (fs.existsSync(methodImg)) {
    const methodMd = `\n\n![${head} — 方法结构示意](${url(`/images/inline/${slug}-method.webp`)})\n`;
    const methodRe = new RegExp(`(${METHOD_SECTION_RE.source}[^\\n]*\\n[\\s\\S]*?)(?=\\n## )`);
    result = result.replace(methodRe, (m) => m + methodMd);
  }
  return result;
}

// --- markdown text utils ----------------------------------------------------
function cleanPlainExcerpt(s) {
  return String(s || "")
    .replace(/!\[[^\]]*\]\([^)]+\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\$\$([^$]+)\$\$/g, "$1")
    .replace(/\$([^$]+)\$/g, "$1")
    .replace(/\\(?:text|mathrm|mathbf|mathcal|operatorname)\{([^}]*)\}/g, "$1")
    .replace(/\\lbrace/g, "{")
    .replace(/\\rbrace/g, "}")
    .replace(/\\in\b/g, "∈")
    .replace(/\\pi\b/g, "π")
    .replace(/\\mathbb\{([A-Z])\}/g, "$1")
    .replace(/\\times/g, "×")
    .replace(/\\cdot/g, "·")
    .replace(/\\approx/g, "≈")
    .replace(/\\le(?:q)?/g, "≤")
    .replace(/\\ge(?:q)?/g, "≥")
    .replace(/\\to|\\rightarrow/g, "→")
    .replace(/\s*_\s*\{([^}]*)\}/g, "$1")
    .replace(/\s*\^\s*\{([^}]*)\}/g, "$1")
    .replace(/\^([a-zA-Zπ])/g, "$1")
    .replace(/\\[,;! ]/g, " ")
    .replace(/\\[a-zA-Z]+\b/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function extractTLDR(md) {
  const headingPatterns = [
    /##\s*(?:\d+\.\s*)?(?:一句话讲什么|一句话|一句话讲清|一句话总结|核心贡献|问题与核心方案|TL;DR|TLDR|tl;dr)[^\n]*\n+([\s\S]*?)(?=\n##|$)/,
  ];
  for (const re of headingPatterns) {
    const m = md.match(re);
    if (m) {
      const text = m[1]
        .split("\n")
        .map(l => l.trim())
        .filter(l => l && !l.startsWith(">") && !l.startsWith("*所以") && !l.startsWith("---"))
        .map(l => cleanPlainExcerpt(l.replace(/^[-*]\s*/, "")))
        .filter(l => l && !/^[（(].+?[）)]$/.test(l))
        .join(" ");
      const cleaned = text.replace(/^[（(].+?[）)]\s*/, "").trim();
      if (cleaned) return cleaned.slice(0, 140);
    }
  }
  const lines = md.split("\n")
    .filter(l => l.trim() && !l.startsWith("#") && !l.startsWith(">") && !l.startsWith("```") && !l.startsWith("---") && !l.startsWith("*"))
    .map(l => cleanPlainExcerpt(l.replace(/^[-*]\s*/, "")))
    .filter(Boolean);
  return (lines[0] || "").trim().slice(0, 140);
}

export function countWords(md) {
  const stripped = md
    .replace(/```[\s\S]*?```/g, "")
    .replace(/`[^`]+`/g, "")
    .replace(/!\[[^\]]*\]\([^)]+\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[#>*_\-=|]/g, " ");
  const cn = (stripped.match(/[一-龥]/g) || []).length;
  const en = (stripped.match(/[a-zA-Z]+/g) || []).length;
  return cn + en;
}

export function readingTime(wc) {
  return Math.max(1, Math.round(wc / 350));
}

export function extractOutline(md) {
  const lines = md.split("\n");
  const out = [];
  const seen = new Map();
  for (const line of lines) {
    const m = line.match(/^##\s+(.+?)\s*$/);
    if (!m) continue;
    const text = m[1].replace(/`/g, "").trim();
    let base = slugify(text);
    let id = base;
    let n = 2;
    while (seen.has(id)) id = `${base}-${n++}`;
    seen.set(id, true);
    out.push({ id, text });
  }
  return out;
}

export function rewriteImagePaths(md, slug) {
  return md.replace(/!\[((?:[^\[\]]|\[[^\]]*\])*)\]\((?:\.\.\/)?papers\/[^/]+\/images\/([^)]+)\)/g,
    (_, alt, file) => `![${alt}](${url(`/assets/${slug}/${file}`)})`);
}

export function rewriteGuideLinks(md) {
  return mapMarkdownOutsideCode(md, (text) => (
    text
      .replace(/\]\((?:\.\.\/)?guide\/README\.md(#[^)]*)?\)/g, (_, anchor) => `](/guide/${anchor ?? ""})`)
      .replace(/\]\((?:\.\.\/)?guide\/([\w-]+)\.md(#[^)]*)?\)/g, (_, name, anchor) => `](/guide/${name}/${anchor ?? ""})`)
  ));
}

// 重写笔记内部相互引用的相对链接（如 [RT-1](rt-1.md)、[LLaVA](../notes/llava.md)、[Cosmos](../papers/cosmos-policy/)）
export function rewriteNoteLinks(md, validSlugs = null) {
  return mapMarkdownOutsideCode(md, (text) => (
    text
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\/|\.\.\/notes\/|notes\/)?([a-z0-9][a-z0-9-]*)\.md(#[^)]*)?\)/g, (full, label, slug, anchor) => {
        if (slug.startsWith("ch") && /^ch\d{2}-/.test(slug)) {
          return `[${label}](/guide/${slug}/${anchor ?? ""})`;
        }
        if (validSlugs && !validSlugs.has(slug)) return label;
        return `[${label}](/papers/${slug}/${anchor ?? ""})`;
      })
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?papers\/([a-z0-9][a-z0-9-]*)\/?(#[^)]*)?\)/g, (_, label, slug, anchor) => {
        if (validSlugs && !validSlugs.has(slug)) return label;
        return `[${label}](/papers/${slug}/${anchor ?? ""})`;
      })
  ));
}

// 统一重写 guide/ 与 site/content/ 中的站内相对路径，并剥离已清理治理文档或跨仓死链
export function rewriteStationLinks(md, validSlugs = null, { isGuide = false } = {}) {
  const preCleaned = mapMarkdownOutsideCode(md, (text) => {
    let out = text;
    if (isGuide) {
      out = out
        .replace(/(?<!!)\[([^\]]+)\]\((?:\.\/)?README\.md(#[^)]*)?\)/g, (_, label, anchor) => `[${label}](/guide/${anchor ?? ""})`)
        .replace(/(?<!!)\[([^\]]+)\]\((?:\.\/)?(ch\d+[^)#\s]*?)\.md(#[^)]*)?\)/g, (_, label, slug, anchor) => `[${label}](/guide/${slug}/${anchor ?? ""})`);
    }
    out = out
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?notes\/glossary\.json\)/g, "[$1](/glossary/)")
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?notes\/topics\.json\)/g, "[$1](/topics/)")
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?notes\/?\)/g, "[$1](/papers/)")
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?deck\/(?:index\.html)?\)/g, "[$1](/deck/)")
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)?tracks\/([\w-]+)\.md(#[^)]*)?\)/g, (_, label, slug, anchor) => `[${label}](/learn/${slug}/${anchor ?? ""})`)
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/)*(?:research-task|progress|ROADMAP|PLAN-[\w.-]+|AGENTS|AGENT-DEEPREAD|DEEPREAD-BATCH|AUDIT|BACKLOG|IMPROVEMENTS|NOTICE|PROVENANCE|SESSION-HANDOFF|TRANSFORMATION|delivery-checklist)\.md(?:#[^)]*)?\)/g, "$1")
      .replace(/(?<!!)\[([^\]]+)\]\((?:\.\.\/){2,}(?:problems|learnings)\/[^)]*\)/g, "$1");
    return out;
  });
  return rewriteNoteLinks(rewriteGuideLinks(preCleaned), validSlugs);
}

export function stripFirstH1(md) {
  return md.replace(/^\s*#\s+[^\n]+\n+/, "");
}
