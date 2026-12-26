// 论文相关页面：学习站首页、论文筛选页与单篇笔记页（零 inline style 属性）。

import fs from "node:fs";
import path from "node:path";
import { marked } from "marked";
import { SITE, PAPERS_DIR, url, SITE_URL, SITE_ORIGIN } from "../config.mjs";
import { resetPageState, injectInlineFigures, extractOutline } from "../markdown.mjs";
import { TOPIC_ORDER, PAPERS, PAPER_COUNT, TOPIC_COUNT, GUIDE_CHAPTER_COUNT, eraComparator } from "../content.mjs";
import { page } from "../layout.mjs";
import { contentDatesForNote } from "./seo.mjs";

function makeDifficultyBadge(stars) {
  const n = (stars || "").length;
  if (n <= 2) return { class: "diff-easy", label: "入门" };
  if (n === 3) return { class: "diff-medium", label: "进阶" };
  return { class: "diff-hard", label: "深入" };
}

export function renderRecentCommits(logOutput) {
  return logOutput.split("\n").filter(Boolean).map(line => {
    const [hash, date, ...subjectParts] = line.split("|");
    const subject = subjectParts.join("|");
    if (!hash || !/^\d{4}-\d{2}-\d{2}$/.test(date) || !subject) return "";
    const cleanSubj = subject
      .replace(/^(feat|fix|docs|chore|ci|perf|refactor)[:(].*?:\s*/, "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
    const shortSubject = `${cleanSubj.slice(0, 60)}${cleanSubj.length > 60 ? "…" : ""}`;
    return `<li><time class="lc-ago" datetime="${date}">${date}</time> <span class="lc-subject">${shortSubject}</span></li>`;
  }).join("");
}

export function buildPaperJsonLd(note, ogImage) {
  const dates = contentDatesForNote(note);
  const personId = `${SITE_ORIGIN}/#person`;
  const article = {
    "@type": "Article",
    "headline": note.title,
    "description": note.tldr || "",
    "author": { "@id": personId },
    "publisher": { "@type": "Organization", "name": "Embodied AI: Zero to One" },
    ...(dates.generatedAt ? { "datePublished": dates.generatedAt } : {}),
    ...(dates.contentModified ? { "dateModified": dates.contentModified } : {}),
    "about": note.year ? {
      "@type": "ScholarlyArticle",
      "name": note.title,
      "datePublished": note.year + "-01-01",
    } : undefined,
    "inLanguage": "zh-CN",
    "mainEntityOfPage": {
      "@type": "WebPage",
      "@id": `${SITE_URL}/papers/${note.slug}/`,
    },
    "image": ogImage,
    "url": `${SITE_URL}/papers/${note.slug}/`,
    "wordCount": note.wordCount || 0,
    "keywords": [note.topicLabel, note.era, note.venue, "embodied AI"].filter(Boolean).join(", "),
  };

  return {
    "@context": "https://schema.org",
    "@graph": [
      article,
      {
        "@type": "Person",
        "@id": personId,
        "name": "Jason Xun",
        "url": `${SITE_ORIGIN}/`,
        "sameAs": ["https://github.com/estelledc"],
      },
      {
        "@type": "BreadcrumbList",
        "itemListElement": [
          { "@type": "ListItem", "position": 1, "name": "Home", "item": SITE_URL + "/" },
          { "@type": "ListItem", "position": 2, "name": note.topicLabel, "item": `${SITE_URL}/topics/${note.topic}/` },
          { "@type": "ListItem", "position": 3, "name": note.title, "item": `${SITE_URL}/papers/${note.slug}/` },
        ],
      },
    ],
  };
}

export function buildHomeJsonLd({ paperCount, topicCount, guideChapterCount }) {
  const personId = `${SITE_ORIGIN}/#person`;
  const websiteId = `${SITE_URL}/#website`;
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Person",
        "@id": personId,
        "name": "Jason Xun",
        "url": `${SITE_ORIGIN}/`,
        "sameAs": ["https://github.com/estelledc"],
      },
      {
        "@type": "WebSite",
        "@id": websiteId,
        "url": `${SITE_URL}/`,
        "name": "Embodied AI: Zero to One",
        "inLanguage": "zh-CN",
        "author": { "@id": personId },
      },
      {
        "@type": "LearningResource",
        "@id": `${SITE_URL}/#learning-resource`,
        "url": `${SITE_URL}/`,
        "name": "Embodied AI: Zero to One",
        "description": "中文具身智能技术学习站：从视觉-语言表征、任务规划到端到端动作策略与 Sim-to-Real 的系统教程与论文笔记。",
        "inLanguage": "zh-CN",
        "isAccessibleForFree": true,
        "educationalLevel": "Beginner to Intermediate",
        "learningResourceType": "技术教程与论文阅读站",
        "audience": { "@type": "Audience", "audienceType": "具身智能与机器人学习读者" },
        "creator": { "@id": personId },
        "additionalProperty": [
          { "@type": "PropertyValue", "name": "Guide chapters", "value": guideChapterCount },
          { "@type": "PropertyValue", "name": "Paper notes", "value": paperCount },
          { "@type": "PropertyValue", "name": "Topics", "value": topicCount },
        ],
      },
    ],
  };
}

const PAPER_CARD_IMAGE_SIZES = "(max-width: 600px) calc(100vw - 2.5rem), (max-width: 656px) 92vw, (max-width: 997px) calc(46vw - 0.7rem), (max-width: 1240px) calc(30.667vw - 0.934rem), 360px";

const JPEG_START_OF_FRAME_MARKERS = new Set([
  0xc0, 0xc1, 0xc2, 0xc3,
  0xc5, 0xc6, 0xc7,
  0xc9, 0xca, 0xcb,
  0xcd, 0xce, 0xcf,
]);

export function readJpegIntrinsicWidth(filePath, {
  readFile = fs.readFileSync,
} = {}) {
  let bytes;
  try {
    bytes = readFile(filePath);
  } catch {
    return null;
  }
  if (!Buffer.isBuffer(bytes)) bytes = Buffer.from(bytes);
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;

  let offset = 2;
  while (offset < bytes.length) {
    while (offset < bytes.length && bytes[offset] === 0xff) offset += 1;
    if (offset >= bytes.length) return null;
    const marker = bytes[offset];
    offset += 1;

    if (marker === 0xd9 || marker === 0xda) return null;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (offset + 2 > bytes.length) return null;

    const segmentLength = bytes.readUInt16BE(offset);
    if (segmentLength < 2 || offset + segmentLength > bytes.length) return null;
    if (JPEG_START_OF_FRAME_MARKERS.has(marker)) {
      if (segmentLength < 7) return null;
      const width = bytes.readUInt16BE(offset + 5);
      return width > 0 ? width : null;
    }
    offset += segmentLength;
  }
  return null;
}

export function renderPaperCardThumbnail(note, topicRoman, {
  fileExists = fs.existsSync,
  readImageWidth = readJpegIntrinsicWidth,
} = {}) {
  const realPath = path.join(PAPERS_DIR, note.slug, "images", "img_000.jpg");
  const cardPath = path.join(SITE, "src", "images", "cards", `${note.slug}.webp`);
  const card800Path = path.join(SITE, "src", "images", "cards", `${note.slug}-800.webp`);
  const topicPath = note.topic ? path.join(SITE, "src", "images", "topics", `${note.topic}.webp`) : "";
  const topic800Path = note.topic ? path.join(SITE, "src", "images", "topics", `${note.topic}-800.webp`) : "";

  let src = "";
  let srcset = "";
  let hasWidthDescriptors = false;
  if (fileExists(realPath)) {
    src = url(`/assets/${note.slug}/img_000.jpg`);
    let intrinsicWidth = null;
    try {
      intrinsicWidth = readImageWidth(realPath);
    } catch {}
    if (Number.isSafeInteger(intrinsicWidth) && intrinsicWidth > 0) {
      srcset = `${src} ${intrinsicWidth}w`;
      hasWidthDescriptors = true;
    } else {
      srcset = src;
    }
  } else if (fileExists(cardPath)) {
    const full = url(`/images/cards/${note.slug}.webp`);
    if (fileExists(card800Path)) {
      const compact = url(`/images/cards/${note.slug}-800.webp`);
      src = compact;
      srcset = `${compact} 800w, ${full} 1672w`;
    } else {
      src = full;
      srcset = `${full} 1672w`;
    }
    hasWidthDescriptors = true;
  } else if (topicPath && fileExists(topicPath)) {
    const full = url(`/images/topics/${note.topic}.webp`);
    if (fileExists(topic800Path)) {
      const compact = url(`/images/topics/${note.topic}-800.webp`);
      src = compact;
      srcset = `${compact} 800w, ${full} 1672w`;
    } else {
      src = full;
      srcset = `${full} 1672w`;
    }
    hasWidthDescriptors = true;
  } else {
    return `<div class="thumb thumb-placeholder" aria-hidden="true"><span>${topicRoman}</span></div>`;
  }

  return `<picture class="thumb" aria-hidden="true">
          <source srcset="${srcset}"${hasWidthDescriptors ? ` sizes="${PAPER_CARD_IMAGE_SIZES}"` : ""}>
          <img src="${src}" alt="" loading="lazy" decoding="async" width="800" height="450">
        </picture>`;
}

// --- index page -------------------------------------------------------------
export function buildIndex(notes, latestIssue = null) {
  const total = PAPERS.length;
  const localSourceCount = notes.filter(n => typeof n.sourcePath === "string" && n.sourcePath.startsWith("papers/")).length;
  const issueHref = latestIssue
    ? url(`/issues/${latestIssue.slug.replace("issue-", "")}/`)
    : url("/issues/01/");
  const issueLabel = latestIssue
    ? `Issue Nº ${latestIssue.issueNumber}`
    : "Issue Nº 01";

  const guideParts = [
    { label: "Part 1 · 问题与数学基础", range: "Ch01–03", desc: "具身智能的核心物理约束、刚体位姿变换 SE(3) 与神经网络前置知识" },
    { label: "Part 2 · 技术版图全景", range: "Ch04–07", desc: `${TOPIC_COUNT} 个研究方向如何串联：感知、规划、动作策略、世界模型与数据闭环` },
    { label: "Part 3 · VLA 与扩散策略主线", range: "Ch08–14", desc: "CLIP / LLaVA → SayCan / 代码规划 → RT-2 / OpenVLA → Diffusion Policy / π0" },
    { label: "Part 4 · 世界模型与真机迁移", range: "Ch15–17", desc: "Dreamer / Genie / Cosmos 世界模型、强化学习控制与 Sim-to-Real 域对齐" },
    { label: "Part 5 · 多模态、射频与声学", range: "Ch18–20", desc: "触觉与 3D 表征、毫米波与 Wi-Fi 穿透感知、空间声学定位与分离" },
    { label: "Part 6 · 数据集与动手实践", range: "Ch21–22", desc: "OXE / DROID / BEHAVIOR 基准对比与 LeRobot 策略训练评测" },
  ];

  const body = `<main class="shell showcase-home showcase-home--lean">
    <div class="home-status"><span class="jx-chip" data-state="maintained">${GUIDE_CHAPTER_COUNT} 章教程 · ${total} 篇笔记</span><span class="eyebrow">具身智能技术学习站</span></div>
    <div class="hero-grid">
      <div class="hero-text">
        <h1>从传感器输入到<em>机器人闭环动作</em>。</h1>
        <p class="hero-lede">具身智能解决的核心问题，是让机器人在连续、有接触摩擦、部分可观测的物理世界里看懂画面、听懂任务，并实时输出平滑可执行的关节或末端动作。本站用 ${GUIDE_CHAPTER_COUNT} 章教程把技术主线讲透，配合 ${total} 篇论文笔记供按需查证。</p>
        <div class="hero-actions">
          <a class="jx-action" href="${url("/guide/ch01-why-embodied-ai/")}"><span aria-hidden="true">→</span><span>从第 1 章开始读教程</span></a>
          <a class="jx-action jx-action--secondary" href="${url("/learn/path/")}"><span>30+5 学习路径与公式速查</span></a>
        </div>
      </div>
      <figure class="hero-figure">
        <picture>
          <source type="image/webp" srcset="${url("/images/hero-1200.webp")} 1200w, ${url("/images/hero.webp")} 1672w" sizes="(max-width: 900px) 100vw, 50vw">
          <img src="${url("/images/hero.webp")}" alt="具身智能感知、语言对齐与机器人动作控制示意图" loading="eager" fetchpriority="high" decoding="async" width="1672" height="941">
        </picture>
        <figcaption><span class="plate">Overview</span>— 传感器观测 $o_t$ + 语言指令 $l$ $\\rightarrow$ 策略网络 $\\pi_\\theta$ $\\rightarrow$ 连续动作序列 $a_{t:t+H}$。</figcaption>
      </figure>
    </div>

    <section class="eai-journey" aria-labelledby="eai-journey-title">
      <div class="jx-case-question">
        <p class="jx-case-question__label">阅读路线</p>
        <div>
          <h2 class="jx-case-question__prompt" id="eai-journey-title">先看哪块、后看哪块？</h2>
          <p class="jx-case-question__context">不必从头啃完 ${total} 篇论文：先通过教程掌握输入输出张量与核心损失函数，再按主题横向对比不同路线的取舍，遇到具体细节时检索单篇论文。</p>
        </div>
      </div>
      <ol class="eai-journey__steps">
        <li><span>01</span><div><strong>打通技术主线</strong><p>读 ${GUIDE_CHAPTER_COUNT} 章 Guide 或 30 天核心课表（25 篇主干论文 + 5 个复盘日），把 VLM、VLA、扩散策略与世界模型的机制串起来。</p><a href="${url("/guide/")}">进入系统教程 →</a></div></li>
        <li><span>02</span><div><strong>横向对比算法演进</strong><p>在 ${TOPIC_COUNT} 个技术主题下并排查看奠基工作、核心经典与最新方案，搞清每个新模块到底修补了旧方法的哪个物理失效点。</p><a href="${url("/topics/")}">浏览 ${TOPIC_COUNT} 个技术主题 →</a></div></li>
        <li><span>03</span><div><strong>专题综述与动手实验</strong><p>通过跨论文专题（Issues）、公式速查与 LeRobot 实践指南，把理论推导落到代码与公开基准上。</p><a href="${issueHref}">阅读 ${issueLabel} →</a></div></li>
      </ol>
    </section>

    <section class="guide-overview" aria-labelledby="eai-guide-parts-title">
      <h2 class="home-section-heading" id="eai-guide-parts-title">${GUIDE_CHAPTER_COUNT} 章系统教程模块划分 ↘</h2>
      <div class="guide-part-grid">
        ${guideParts.map(p => `<a class="guide-part-card" href="${url("/guide/")}">
          <span class="guide-part-range">${p.range}</span>
          <strong class="guide-part-title">${p.label}</strong>
          <span class="guide-part-copy">${p.desc}</span>
        </a>`).join("")}
      </div>
      <a class="guide-overview-link" href="${url("/guide/")}">查看全部 ${GUIDE_CHAPTER_COUNT} 章目录 →</a>
    </section>

    <section class="eai-library-gateway" aria-labelledby="eai-library-title">
      <div>
        <span class="jx-source-tag" data-source="build">论文精读与速查库</span>
        <h2 id="eai-library-title">按主题、难度与演进阶段检索 ${total} 篇论文笔记。</h2>
        <p>覆盖视觉-语言基座、高层规划、端到端 VLA、扩散与流匹配策略、模仿学习硬件、世界模型、多模态、射频感知、声学交互、数据集基准与物理仿真器。</p>
      </div>
      <a class="jx-action" href="${url("/papers/")}">进入论文库 →</a>
    </section>

    <details class="eai-method">
      <summary>资料来源与本地阅读进度备份</summary>
      <div class="eai-method__grid">
        <div><h3>原文核对范围</h3><p>站内共收录 ${total} 篇论文笔记（其中 ${localSourceCount} 篇附本地解析全文快照，其余附 arXiv 或官方项目链接）。引用关键实验数字、公式推导与消融结论时，请以原论文对应章节与表格为准。</p></div>
        <div><h3>公开数据接口</h3><p>论文元数据、主题分类、标签共现矩阵与来源哈希均通过 <code>/data/v2/</code> JSON 接口公开，支持离线检索与二次分析。</p></div>
      </div>
      <div class="eai-state-tools">
        <div><h3>本地进度工具</h3><p>已读论文、30 天课表勾选与教程章节进度仅保存在当前浏览器 localStorage，可随时导出 JSON 备份、导入恢复或分区重置。</p></div>
        <div class="eai-state-tools__actions">
          <button class="streak-export" id="eai-state-export" type="button">备份进度</button>
          <button class="streak-export" id="eai-state-import" type="button">导入进度</button>
          <button class="streak-export" id="eai-state-restore-import" type="button" hidden>撤销最近导入</button>
          <button class="streak-export" id="eai-state-reset-path" type="button">重置路径</button>
          <button class="streak-export" id="eai-state-reset-guide" type="button">重置 Guide</button>
          <button class="streak-export" id="eai-state-reset-all" type="button">清空全部</button>
          <input id="eai-state-import-file" type="file" accept="application/json,.json" hidden>
        </div>
      </div>
    </details>
  </main>`;

  const homeDescription = `中文具身智能技术学习站：${GUIDE_CHAPTER_COUNT} 章系统教程、${TOPIC_COUNT} 个技术主题与 ${total} 篇论文笔记，从视觉-语言对齐到机器人动作控制。`;
  return page({
    title: "Embodied AI: Zero to One",
    body,
    active: "index",
    canonicalPath: "/",
    ogType: "website",
    ogTitle: "Embodied AI: Zero to One — 具身智能技术教程与论文笔记",
    ogDescription: homeDescription,
    ogImageAlt: "具身智能感知、语言对齐与机器人动作控制示意图",
    jsonLd: buildHomeJsonLd({
      paperCount: total,
      topicCount: TOPIC_COUNT,
      guideChapterCount: GUIDE_CHAPTER_COUNT,
    }),
  });
}

export function buildPapersIndex(notes) {
  const total = PAPERS.length;
  let libraryHtml = `<section id="paper-library" class="home-section-block">
    <h2 class="home-section-heading">按条件筛选 · ${total} 篇论文笔记 ↘</h2>
    <p class="paper-library-copy">支持按研究主题、阅读难度、技术演进阶段（奠基 / 经典 / 前沿）多维过滤，也可按 <code>/</code> 键唤起全文检索。</p>
  </section>
  <aside class="quick-filter" id="eai-quick-filter">
    <div class="qf-row">
      <span class="qf-label">主题</span>
      <button type="button" class="qf-chip qf-chip-all is-active" data-filter-type="topic" data-value="">全部</button>
      ${TOPIC_ORDER.map(t => `<button type="button" class="qf-chip" data-filter-type="topic" data-value="${t.id}">${t.roman}. ${t.label}</button>`).join("")}
    </div>
    <div class="qf-row">
      <span class="qf-label">难度</span>
      <button type="button" class="qf-chip qf-chip-all is-active" data-filter-type="difficulty" data-value="">全部</button>
      <button type="button" class="qf-chip" data-filter-type="difficulty" data-value="2">★★ 入门</button>
      <button type="button" class="qf-chip" data-filter-type="difficulty" data-value="3">★★★ 进阶</button>
      <button type="button" class="qf-chip" data-filter-type="difficulty" data-value="4">★★★★ 深入</button>
    </div>
    <div class="qf-row">
      <span class="qf-label">阶段</span>
      <button type="button" class="qf-chip qf-chip-all is-active" data-filter-type="era" data-value="">全部</button>
      <button type="button" class="qf-chip" data-filter-type="era" data-value="founder">奠基</button>
      <button type="button" class="qf-chip" data-filter-type="era" data-value="classic">经典</button>
      <button type="button" class="qf-chip" data-filter-type="era" data-value="frontier">前沿</button>
    </div>
    <div class="qf-row">
      <span class="qf-label">类型</span>
      <button type="button" class="qf-chip qf-chip-all is-active" data-filter-type="status" data-value="">全部</button>
      <button type="button" class="qf-chip" data-filter-type="status" data-value="deep-read">深度拆解</button>
      <button type="button" class="qf-chip" data-filter-type="status" data-value="auto-summary">重点摘要</button>
      <button type="button" class="qf-chip" data-filter-type="status" data-value="auto-summary-light">速览卡片</button>
      <span class="qf-count" id="eai-qf-count"></span>
    </div>
  </aside>`;

  for (const t of TOPIC_ORDER) {
    const inTopic = notes.filter(n => n.topic === t.id);
    if (!inTopic.length) continue;
    const topicHeroPath = path.join(SITE, "src", "images", "topics", `${t.id}.webp`);
    const hasTopicHero = fs.existsSync(topicHeroPath);
    libraryHtml += `<section data-topic-section="${t.id}">
      <div class="topic-row">
        <span class="topic-roman">${t.roman}</span>
        <h2>${t.label} <span class="topic-subtitle">${t.subtitle}</span></h2>
        <span class="count">${inTopic.length} paper${inTopic.length > 1 ? "s" : ""}</span>
      </div>
      ${hasTopicHero ? `<figure class="topic-hero">
        <picture>
          <source type="image/webp" srcset="${url(`/images/topics/${t.id}-800.webp`)} 800w, ${url(`/images/topics/${t.id}.webp`)} 1672w" sizes="(max-width: 900px) 100vw, 1200px">
          <img src="${url(`/images/topics/${t.id}.webp`)}" alt="${t.label} — ${t.subtitle}" loading="lazy" width="1672" height="941">
        </picture>
      </figure>` : ""}
      <div class="papers-grid">
      <p class="era-hint">排列顺序：奠基工作 → 核心经典 → 前沿演进</p>`;
    const sorted = [...inTopic].sort(eraComparator({ pinTask: true, tiebreak: "num" }));
    for (const n of sorted) {
      const badge = makeDifficultyBadge(n.difficulty);
      const thumbnail = renderPaperCardThumbnail(n, t.roman);
      libraryHtml += `<article class="paper-card" data-slug="${n.slug}" data-topic="${n.topic}" data-difficulty="${(n.difficulty || "").length || 2}" data-era="${n.era || "classic"}" data-status="${n.status || "auto-summary"}">
        ${thumbnail}
        <span class="num">№ ${String(n.num).padStart(2,"0")}</span>
        <span class="status ${n.status === "stub" ? "stub" : ""}">${n.status === "stub" ? "stub" : n.status === "deep-read" ? "deep" : "auto"}</span>
        <span class="topic">${t.label}</span>
        <h3><a href="${url(`/papers/${n.slug}/`)}">${n.title}</a></h3>
        <div class="paper-card-meta">
          <span class="badge ${badge.class}">${badge.label}</span>
          <span class="paper-card-reading-time">${n.readingTime}min · ${n.wordCount}字</span>
        </div>
        <p>${n.tldr || ""}</p>
      </article>`;
    }
    libraryHtml += `</div></section>`;
  }

  const body = `<main class="shell paper-library-page">
    <section class="paper-library-intro">
      <span class="eyebrow">Papers · 论文笔记库</span>
      <span class="jx-chip" data-state="maintained">${PAPERS.length} 篇笔记 · ${TOPIC_COUNT} 个主题</span>
      <h1>具身智能论文<em>分类检索</em>。</h1>
      <p>按主题、难度、era 与内容状态筛选全部论文笔记。若刚接触该领域，建议先从系统教程（Guide）或各主题的 3 篇入门论文（Primer）读起。</p>
      <div class="hero-actions"><a class="jx-action" href="${url("/guide/")}">进入 22 章系统教程</a><a class="jx-action jx-action--secondary" href="${url("/topics/")}">按 11 个主题查看入门论文</a></div>
    </section>
    ${libraryHtml}
  </main>`;

  return page({
    title: "Papers — Embodied AI: Zero to One",
    body,
    active: "papers",
    canonicalPath: "/papers/",
    ogType: "website",
    ogTitle: `Embodied AI Papers — ${PAPERS.length} 篇论文笔记`,
    ogDescription: `按主题、难度、era 与内容状态浏览 ${PAPERS.length} 篇具身智能论文笔记。`,
    ogImageAlt: "Embodied AI 论文笔记检索页",
  });
}

// --- single note page -------------------------------------------------------
export function buildNotePage(note, backlinks = [], prev = null, next = null, issuesMentioning = [], guideChaptersMentioning = []) {
  resetPageState();
  const enrichedBody = injectInlineFigures(note.slug, note.body, note.title);
  const html = marked.parse(enrichedBody);

  function backlinksByEra(items) {
    const groups = { founder: [], classic: [], frontier: [] };
    for (const b of items) (groups[b.era] || groups.classic).push(b);
    return groups;
  }
  const blGroups = backlinks.length ? backlinksByEra(backlinks) : null;
  const eraLabels = { founder: "奠基工作关联", classic: "经典工作关联", frontier: "前沿工作关联" };
  const backlinksHtml = backlinks.length ? `<aside class="backlinks">
    <div class="backlinks-title">提到本篇的相关笔记 (${backlinks.length})</div>
    ${["founder", "classic", "frontier"].map(era => {
      const list = blGroups[era];
      if (!list.length) return "";
      return `<div class="bl-era-group">
        <div class="bl-era-label">${eraLabels[era]} · ${list.length}</div>
        <ul class="backlinks-list">${list.map(b => `<li><a href="${url(`/papers/${b.slug}/`)}">
          <span class="bl-num">№ ${String(b.num).padStart(2, "0")}</span>
          <span class="bl-title">${b.title}</span>
          <span class="bl-topic">${b.topicLabel}</span>
        </a></li>`).join("")}</ul>
      </div>`;
    }).join("")}
  </aside>` : "";

  const navCardsHtml = (prev || next) ? `<nav class="prev-next-nav">
    ${prev ? `<a class="pn-card pn-prev" href="${url(`/papers/${prev.slug}/`)}" data-slug="${prev.slug}">
      <span class="pn-dir">← 上一篇 · ${prev.topicLabel}</span>
      <span class="pn-title">${prev.title.split(":")[0]}</span>
      <span class="pn-tldr">${(prev.tldr || "").slice(0, 80)}${(prev.tldr || "").length > 80 ? "…" : ""}</span>
    </a>` : `<div class="pn-card pn-empty"></div>`}
    ${next ? `<a class="pn-card pn-next" href="${url(`/papers/${next.slug}/`)}" data-slug="${next.slug}">
      <span class="pn-dir">下一篇 · ${next.topicLabel} →</span>
      <span class="pn-title">${next.title.split(":")[0]}</span>
      <span class="pn-tldr">${(next.tldr || "").slice(0, 80)}${(next.tldr || "").length > 80 ? "…" : ""}</span>
    </a>` : `<div class="pn-card pn-empty"></div>`}
  </nav>` : "";

  const navItems = PAPERS.map(p => {
    const isCurrent = p.slug === note.slug;
    return `<li class="paper-index-item${isCurrent ? " is-current" : ""}"><a class="paper-index-link" href="${url(`/papers/${p.slug}/`)}"${isCurrent ? ' aria-current="page"' : ""}>${p.num}. ${p.title}</a></li>`;
  }).join("");

  const outline = extractOutline(note.body);
  const outlineHtml = outline.length >= 4 ? `<aside class="outline">
    <div class="outline-title">本页目录</div>
    <ul>${outline.map(o => `<li><a href="#${o.id}">${o.text}</a></li>`).join("")}</ul>
  </aside>` : "";

  const sourceHint = typeof note.sourcePath === "string" && note.sourcePath.startsWith("papers/")
    ? "含本地全文快照"
    : "附原文链接";

  const body = `<main class="note-shell ${outlineHtml ? "has-outline" : ""}">
    <div class="note-main">
    <nav class="breadcrumbs" aria-label="breadcrumb">
      <a href="${url("/")}">Home</a>
      <span class="bc-sep">›</span>
      <a href="${url(`/topics/${note.topic}/`)}">${note.topicLabel}</a>
      <span class="bc-sep">›</span>
      <span class="bc-current">№ ${note.num}</span>
    </nav>
    <span class="eyebrow">${note.topicLabel} · № ${note.num}</span>
    <h1>${note.title}</h1>
    ${note.dek ? `<p class="dek">${note.dek}</p>` : ""}
    <div class="reading-meta">
      <span>${note.readingTime} min read</span>
      <span class="dot">·</span>
      <span>${note.wordCount} 字</span>
      <span class="dot">·</span>
      <span>${note.difficulty || ""}</span>
      <span class="dot">·</span>
      <span class="status-chip status-${note.status === "deep-read" ? "deep" : note.status === "auto-summary" ? "summary" : "light"}" title="${sourceHint} · 关键实验数字与公式请对照原论文核对">${note.status === "deep-read" ? "深度笔记" : note.status === "auto-summary" ? "重点摘要" : "速览卡片"}</span>
      <button class="read-btn" data-slug="${note.slug}" type="button" aria-pressed="false">标记已读</button>
      <button class="copy-md-btn" type="button" data-md="[${note.title.split(":")[0]}](${SITE_URL}/papers/${note.slug}/)" title="复制 markdown 链接" aria-label="复制 markdown 链接到剪贴板"><span aria-hidden="true">⧉</span> MD</button>
      <button class="share-btn" type="button" data-share-title="${note.title.replace(/"/g, "&quot;")}" data-share-url="${SITE_URL}/papers/${note.slug}/" data-share-text="${(note.tldr || "").replace(/"/g, "&quot;").slice(0, 100)}" title="分享" aria-label="分享这篇笔记"><span aria-hidden="true">⤴</span></button>
    </div>
    ${(note.tags && note.tags.length) ? `<div class="note-tags">${note.tags.map(t => `<a class="note-tag" href="${url(`/tags/${t}/`)}">#${t}</a>`).join("")}</div>` : ""}
    ${issuesMentioning.length ? `<div class="issue-badges">${issuesMentioning.map(i => `<a class="issue-badge" href="${url(`/issues/${i.slug}/`)}" title="${i.title}">专题综述 Issue Nº ${i.number}</a>`).join("")}</div>` : ""}
    ${guideChaptersMentioning.length ? `<div class="guide-badges">${guideChaptersMentioning.map(ch => `<a class="guide-badge" href="${url(`/guide/${ch.slug}/`)}" title="${ch.title}"><span class="guide-badge-label">Guide</span> Ch${String(ch.num).padStart(2, "0")} 关联章节</a>`).join("")}</div>` : ""}

    <div class="note-content" data-pagefind-body>
      ${html}
      <p class="endmark">◼</p>
    </div>

    ${navCardsHtml}

    <details class="cite-block">
      <summary>引用本页笔记（学术引用请直接引用原论文）</summary>
      <div class="cite-content">
        <div class="cite-tabs">
          <span class="cite-tab-label">BibTeX</span>
        </div>
        <pre class="cite-code">@online{eai_${note.slug.replace(/-/g, "_")}_2026,
  title        = {(Note) ${note.title}},
  author       = {Xun, Jason},
  year         = {2026},${note.year ? `
  note         = {Reading note on a ${note.year} paper},` : ""}
  howpublished = {\\url{${SITE_URL}/papers/${note.slug}/}},
  organization = {Embodied AI: Zero to One}
}</pre>
        <button class="cite-copy" type="button" data-cite-target="cite-${note.slug}">复制 BibTeX</button>
      </div>
    </details>

    ${backlinksHtml}

    <hr class="ornament note-index-separator"/>
    <details class="paper-full-index">
      <summary>全部 ${PAPERS.length} 篇论文索引</summary>
      <ol class="paper-full-index-list">${navItems}</ol>
    </details>
    </div>
    ${outlineHtml}
  </main>`;
  const sceneImg = path.join(SITE, "src", "images", "inline", `${note.slug}-scene.webp`);
  const cardImg = path.join(SITE, "src", "images", "cards", `${note.slug}.webp`);
  const ogImage = fs.existsSync(sceneImg)
    ? `${SITE_URL}/images/inline/${note.slug}-scene.webp`
    : fs.existsSync(cardImg)
      ? `${SITE_URL}/images/cards/${note.slug}.webp`
      : `${SITE_URL}/images/hero.webp`;
  const jsonLd = buildPaperJsonLd(note, ogImage);
  const linkRel = `${prev ? `<link rel="prev" href="${SITE_URL}/papers/${prev.slug}/">` : ""}
${next ? `<link rel="next" href="${SITE_URL}/papers/${next.slug}/">` : ""}`;
  return page({
    title: `${note.title} — Embodied AI: Zero to One`,
    body,
    active: "papers",
    ogTitle: note.title,
    ogDescription: note.tldr || note.dek || "",
    ogImage,
    ogUrl: `${SITE_URL}/papers/${note.slug}/`,
    ogType: "article",
    jsonLd,
    extraHead: linkRel,
  });
}
