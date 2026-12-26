// 页面骨架模板：page() / masthead() / footerHtml() / relatedViewsHtml() / pageHeroHtml() / VIEW_DESC。

import fs from "node:fs";
import path from "node:path";
import { SITE, url, BASE, SITE_URL, SITE_ORIGIN, BUILD_DATE } from "./config.mjs";
import { PAPER_COUNT, TOPIC_COUNT, GUIDE_CHAPTER_COUNT } from "./content.mjs";

const GITHUB_REPO_URL = "https://github.com/estelledc/embodied-ai-reading-station";

// --- page hero helper -------------------------------------------------------
export function pageHeroHtml(slug, alt) {
  const SITE_DIR = SITE;
  const heroPath = path.join(SITE_DIR, "src", "images", "pages", `${slug}.webp`);
  if (!fs.existsSync(heroPath)) return "";
  return `<figure class="page-hero">
    <picture>
      <source type="image/webp" srcset="${url(`/images/pages/${slug}-800.webp`)} 800w, ${url(`/images/pages/${slug}.webp`)} 1672w" sizes="(max-width: 900px) 100vw, 1200px">
      <img src="${url(`/images/pages/${slug}.webp`)}" alt="${alt}" loading="lazy" width="1672" height="941">
    </picture>
  </figure>`;
}

// JSON embedded in a non-executable <script> data block must not be able to
// terminate that element. Escaping `<` also covers `<!--` and `</script>`.
export function safeJsonForScript(value) {
  return JSON.stringify(value)
    .replace(/</g, "\\u003c")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

// --- layout templates -------------------------------------------------------
export function masthead(active) {
  // 主导航：5 项核心学习入口（Guide 首位）
  const primaryItems = [
    { href: url("/guide/"), label: "Guide", id: "guide" },
    { href: url("/papers/"), label: "Papers", id: "papers" },
    { href: url("/topics/"), label: "Topics", id: "topics" },
    { href: url("/learn/"), label: "Learn", id: "learn" },
    { href: url("/issues/"), label: "Issues", id: "issues" },
  ];
  // 辅助检索与索引视图（折叠在 More 面板）
  const viewItems = [
    { href: url("/syllabus/"), label: "Syllabus", id: "syllabus" },
    { href: url("/compare/"), label: "Compare", id: "compare" },
    { href: url("/timeline/"), label: "Timeline", id: "timeline" },
    { href: url("/glossary/"), label: "Glossary", id: "glossary" },
    { href: url("/lists/"), label: "Lists", id: "lists" },
    { href: url("/cheatsheet/"), label: "Cheatsheet", id: "cheatsheet" },
    { href: url("/graph/"), label: "Graph", id: "graph" },
    { href: url("/heatmap/"), label: "Heatmap", id: "heatmap" },
    { href: url("/eras/founder/"), label: "Eras", id: "eras" },
    { href: url("/tags/"), label: "Tags", id: "tags" },
    { href: url("/venues/"), label: "Venues", id: "venues" },
    { href: url("/stats/"), label: "Stats", id: "stats" },
    { href: url("/discover/"), label: "Discover", id: "discover" },
    { href: url("/deck/"), label: "Deck", id: "deck" },
    { href: url("/site-map/"), label: "Site map", id: "sitemap" },
    { href: url("/changelog/"), label: "Changelog", id: "changelog" },
    { href: url("/about/"), label: "本站说明", id: "about" },
  ];
  const moreActive = viewItems.some(v => v.id === active);

  return `<header class="masthead">
    <div class="masthead-identity">
      <a class="masthead-brand" href="${url("/")}"><span class="star" aria-hidden="true">★</span><span>Embodied AI</span><small>Zero to One</small></a>
    </div>
    <nav class="primary-nav" aria-label="站内主导航">${primaryItems.map(i => `<a href="${i.href}"${i.id === active ? ' aria-current="page"' : ""}>${i.label}</a>`).join("")}
      <div class="more-nav" data-more-nav>
        <button type="button" class="more-nav-trigger${moreActive ? " is-current" : ""}" aria-controls="more-nav-panel" aria-expanded="false" aria-label="More，更多导航">More <span aria-hidden="true">▾</span></button>
        <div class="more-nav-panel" id="more-nav-panel" hidden>
          ${viewItems.map(i => `<a href="${i.href}"${i.id === active ? ' aria-current="page"' : ""}>${i.label}</a>`).join("")}
        </div>
      </div>
    </nav>
    <nav class="portfolio-nav" aria-label="开源仓库链接">
      <a href="${GITHUB_REPO_URL}">GitHub</a>
    </nav>
    <button class="search-trigger" type="button" aria-label="搜索 (按 / 唤起)">
      <span class="search-icon">⌕</span><span class="search-hint">/</span>
    </button>
    <button class="kb-trigger" type="button" aria-label="键盘快捷键帮助 (按 ? 唤起)" aria-haspopup="dialog">
      <span class="search-hint" aria-hidden="true">?</span>
    </button>
  </header>
  <dialog class="search-dialog" aria-label="站内搜索">
    <form method="dialog" class="search-close-form"><button class="search-close" aria-label="关闭">×</button></form>
    <div class="search-container" data-base="${BASE}"></div>
    <div class="search-history" hidden></div>
    <div class="search-shortcuts">
      <div class="ss-eyebrow">常用入口</div>
      <div class="ss-grid">
        <a href="${url("/guide/")}">📘 22 章教程</a>
        <a href="${url("/learn/path/")}">🗓 30+5 学习路径</a>
        <a href="${url("/learn/math-primer/")}">📐 数学与公式速查</a>
        <a href="${url("/topics/")}">🏷 11 个技术主题</a>
        <a href="${url("/glossary/")}">📔 术语字典</a>
        <a href="${url("/compare/")}">⚖ 方法对比表</a>
        <a href="${url("/timeline/")}">📅 演进时间线</a>
        <a href="${url("/papers/")}">📄 全部论文笔记</a>
      </div>
    </div>
  </dialog>`;
}

// active page id → 3 个相关视图（不含自身）
const RELATED_VIEWS_MAP = {
  index: ["guide", "topics", "learn"],
  papers: ["topics", "compare", "timeline"],
  topics: ["guide", "compare", "graph"],
  guide: ["learn", "topics", "papers"],
  timeline: ["compare", "topics", "stats"],
  compare: ["topics", "timeline", "papers"],
  graph: ["heatmap", "tags", "topics"],
  heatmap: ["graph", "tags", "stats"],
  tags: ["heatmap", "glossary", "papers"],
  glossary: ["learn", "guide", "tags"],
  venues: ["stats", "compare", "timeline"],
  stats: ["timeline", "venues", "compare"],
  learn: ["guide", "glossary", "topics"],
  issues: ["topics", "compare", "timeline"],
  about: ["guide", "learn", "topics"],
  deck: ["guide", "papers", "topics"],
};
export const VIEW_DESC = {
  index: { label: "Home 首页", desc: "具身智能问题主线、教程入口与学习路径" },
  papers: { label: "Papers 论文库", desc: `${PAPER_COUNT} 篇论文笔记，支持按主题与阶段筛选` },
  topics: { label: "Topics 技术主题", desc: `${TOPIC_COUNT} 个技术主题与代表性入门论文` },
  guide: { label: "Guide 系统教程", desc: `${GUIDE_CHAPTER_COUNT} 章具身智能技术主线教程` },
  timeline: { label: "Timeline 时间线", desc: "2011 → 2026 关键算法演进脉络" },
  compare: { label: "Compare 方法对比", desc: "同主题奠基、经典与前沿方案并排对照" },
  graph: { label: "Graph 关系图", desc: "D3 力导向论文引用与关联图" },
  heatmap: { label: "Heatmap 共现矩阵", desc: "技术标签交叉分布" },
  tags: { label: "Tags 技术标签", desc: "按算法模块与物理形态检索" },
  glossary: { label: "Glossary 术语表", desc: "高频核心术语直白定义" },
  venues: { label: "Venues 会议分布", desc: "RSS / CoRL / NeurIPS / ICRA 等出处统计" },
  stats: { label: "Stats 馆藏统计", desc: "年份、主题与篇幅分布" },
  learn: { label: "Learn 入门工具箱", desc: "30+5 学习路径、数学基础与 FAQ" },
  issues: { label: "Issues 专题综述", desc: "跨论文横向专题梳理" },
  about: { label: "About 本站说明", desc: "收录范围、核验边界与开源数据接口" },
  deck: { label: "Deck 专题讲义", desc: "LLaVA 视觉指令微调讲义" },
};

export function relatedViewsHtml(active) {
  const ids = RELATED_VIEWS_MAP[active] || [];
  if (!ids.length) return "";
  return `<aside class="related-views">
    <div class="rv-eyebrow">相关导航 ↘</div>
    <div class="rv-grid">
      ${ids.map(id => {
        const v = VIEW_DESC[id];
        if (!v) return "";
        return `<a class="rv-card" href="${url("/" + (id === "index" ? "" : id + "/"))}">
          <span class="rv-label">${v.label}</span>
          <span class="rv-desc">${v.desc}</span>
        </a>`;
      }).join("")}
    </div>
  </aside>`;
}

export function footerHtml(active) {
  return `${relatedViewsHtml(active)}<footer class="jx-footer">
    <div class="footer-cols">
      <div class="footer-col">
        <h4>学习主线</h4>
        <a href="${url("/guide/")}">${GUIDE_CHAPTER_COUNT} 章系统教程</a>
        <a href="${url("/learn/path/")}">30+5 学习路径</a>
        <a href="${url("/learn/math-primer/")}">数学与公式速查</a>
        <a href="${url("/learn/faq/")}">常见问题 FAQ</a>
      </div>
      <div class="footer-col">
        <h4>检索与对比</h4>
        <a href="${url("/papers/")}">论文笔记库</a>
        <a href="${url("/topics/")}">${TOPIC_COUNT} 个技术主题</a>
        <a href="${url("/compare/")}">方法并排对比</a>
        <a href="${url("/timeline/")}">演进时间线</a>
        <a href="${url("/glossary/")}">术语字典</a>
      </div>
      <div class="footer-col">
        <h4>公开数据</h4>
        <a href="${url("/data/v2/index.json")}">Data API v2</a>
        <a href="${url("/data/papers.json")}">papers.json</a>
        <a href="${url("/feed.xml")}">Atom feed</a>
        <a href="${url("/sitemap.xml")}">sitemap.xml</a>
      </div>
      <div class="footer-col">
        <h4>关于与开源</h4>
        <a href="${url("/about/")}">本站说明与许可</a>
        <a href="${url("/contributors/")}">原论文作者致谢</a>
        <a href="${url("/changelog/")}">更新记录</a>
        <a href="${GITHUB_REPO_URL}">GitHub 仓库</a>
      </div>
    </div>
    <div class="footer-signature">
      <div class="jx-footer__colophon">
        <strong>Embodied AI: Zero to One</strong>
        <span>具身智能技术教程与论文精读笔记 · 代码 MIT / 原创笔记 CC BY 4.0</span>
      </div>
      <nav class="jx-footer__index" aria-label="页脚快捷链接">
        <a href="${url("/about/")}">about</a>
        <a href="${GITHUB_REPO_URL}">github</a>
        <a href="${url("/feed.xml")}" type="application/atom+xml">rss</a>
      </nav>
      <time class="jx-footer__stamp" datetime="${BUILD_DATE.toISOString()}" lang="en" title="构建时间 (UTC)">${BUILD_DATE.toISOString().slice(0,16).replace("T", " · ")}</time>
    </div>
  </footer>`;
}

export function page({
  title,
  body,
  active,
  extraHead = "",
  extraScripts = [],
  ogTitle = null,
  ogDescription = null,
  ogImage = null,
  ogImageAlt = null,
  ogImageWidth = null,
  ogImageHeight = null,
  ogUrl = null,
  ogType = "website",
  canonicalPath = null,
  jsonLd = null,
  robots = null,
  hasMath = null,
}) {
  // 自动检测：有 $ 或 $$ 的页面才加载 KaTeX
  if (hasMath === null) hasMath = /\$[^$\n]+\$|\$\$[\s\S]+?\$\$/.test(body);
  const _ogTitle = ogTitle || title;
  const _ogDesc = ogDescription || `具身智能技术学习站：${GUIDE_CHAPTER_COUNT} 章系统教程 + ${PAPER_COUNT} 篇论文笔记，从视觉-语言对齐到端到端动作生成与真机部署。`;
  const _ogImg = ogImage || `${SITE_URL}/images/hero.webp`;
  const defaultPath = active && active !== "index" ? `/${active}/` : "/";
  const canonicalRoute = (canonicalPath || defaultPath).replace(/^\/+/, "");
  const _ogUrl = ogUrl || new URL(canonicalRoute, `${SITE_URL}/`).href;
  const _ogImageAlt = ogImageAlt || _ogTitle;
  const _ogImageWidth = ogImageWidth || (!ogImage ? 1672 : null);
  const _ogImageHeight = ogImageHeight || (!ogImage ? 941 : null);
  const _jsonLd = jsonLd === false ? null : jsonLd || {
    "@context": "https://schema.org",
    "@type": "WebPage",
    "@id": _ogUrl,
    "url": _ogUrl,
    "name": _ogTitle,
    "description": _ogDesc,
    "inLanguage": "zh-CN",
    "isPartOf": { "@id": `${SITE_URL}/#website` },
    "author": { "@id": `${SITE_ORIGIN}/#person` },
  };
  const escAttr = s => String(s).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>${title}</title>
  <meta name="description" content="${escAttr(_ogDesc)}">
  ${robots ? `<meta name="robots" content="${escAttr(robots)}">` : ""}
  <meta property="og:type" content="${escAttr(ogType)}">
  <meta property="og:title" content="${escAttr(_ogTitle)}">
  <meta property="og:description" content="${escAttr(_ogDesc)}">
  <meta property="og:image" content="${escAttr(_ogImg)}">
  ${_ogImageWidth ? `<meta property="og:image:width" content="${escAttr(_ogImageWidth)}">` : ""}
  ${_ogImageHeight ? `<meta property="og:image:height" content="${escAttr(_ogImageHeight)}">` : ""}
  <meta property="og:image:type" content="image/webp">
  <meta property="og:image:alt" content="${escAttr(_ogImageAlt)}">
  <meta property="og:url" content="${escAttr(_ogUrl)}">
  <meta property="og:site_name" content="Embodied AI: Zero to One">
  <meta property="og:locale" content="zh_CN">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="${escAttr(_ogTitle)}">
  <meta name="twitter:description" content="${escAttr(_ogDesc)}">
  <meta name="twitter:image" content="${escAttr(_ogImg)}">
  <meta name="twitter:image:alt" content="${escAttr(_ogImageAlt)}">
  <script src="${url("/theme-toggle.js")}"></script>
  <link rel="stylesheet" href="${url("/vendor/fonts/fonts.css")}">
  <link rel="stylesheet" href="${url("/jx/tokens.css")}">
  <link rel="stylesheet" href="${url("/jx/base.css")}">
  <link rel="stylesheet" href="${url("/jx/components.css")}">
  <link rel="stylesheet" href="${url("/styles.css")}">
  <link rel="stylesheet" href="${url("/pagefind/pagefind-ui.css")}">
  ${hasMath ? `<link rel="stylesheet" href="${url("/vendor/katex/katex.min.css")}">` : ""}
  <link rel="alternate" type="application/atom+xml" title="Embodied AI: Zero to One — Atom feed" href="${url("/feed.xml")}">
  <link rel="canonical" href="${escAttr(_ogUrl)}">
  <link rel="alternate" hreflang="zh-CN" href="${escAttr(_ogUrl)}">
  <link rel="alternate" hreflang="x-default" href="${escAttr(_ogUrl)}">
  ${active === "index" ? `<link rel="preload" as="image" href="${url("/images/hero.webp")}" fetchpriority="high">` : ""}
  <link rel="icon" type="image/svg+xml" href="${url("/favicon.svg")}">
  <link rel="manifest" href="${url("/site.webmanifest")}">
  <link rel="search" type="application/opensearchdescription+xml" title="Embodied AI: Zero to One" href="${url("/opensearch.xml")}">
  <meta name="theme-color" content="#ed6f5c">
  ${_jsonLd ? `<script type="application/ld+json">${safeJsonForScript(_jsonLd)}</script>` : ""}
  ${extraHead}
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to content</a>
  ${masthead(active)}
  <div id="main-content" tabindex="-1">${body}</div>
  ${footerHtml(active)}
  <script src="${url("/pagefind/pagefind-ui.js")}" defer></script>
  <script src="${url("/search.js")}" defer></script>
  <script src="${url("/outline.js")}" defer></script>
  <script src="${url("/data-api.js")}" defer></script>
  <script src="${url("/reading-progress.js")}" defer></script>
  <script src="${url("/quick-filter.js")}" defer></script>
  <script src="${url("/keyboard.js")}" defer></script>
  <script src="${url("/more-nav.js")}" defer></script>
  <script src="${url("/link-preview.js")}" defer></script>
  <script src="${url("/sw-register.js")}" defer></script>
  <script src="${url("/svg-export.js")}" defer></script>
  ${extraScripts.map(src => `<script src="${escAttr(url(src))}" defer></script>`).join("\n  ")}
  ${hasMath ? `<script src="${url("/vendor/katex/katex.min.js")}" defer></script>` : ""}
  ${hasMath ? `<script src="${url("/vendor/katex/contrib/auto-render.min.js")}" defer></script>` : ""}
  ${hasMath ? `<script src="${url("/math-render.js")}" defer></script>` : ""}
</body>
</html>`;
}
