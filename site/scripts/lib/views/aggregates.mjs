// 聚合视图页面：topics / topic landing（含同主题对比表） / glossary / timeline。

import fs from "node:fs";
import path from "node:path";
import { SITE, NOTES_DIR, url } from "../config.mjs";
import { TOPIC_ORDER, PAPER_COUNT, eraComparator } from "../content.mjs";
import { page, pageHeroHtml } from "../layout.mjs";

// --- topics index -----------------------------------------------------------
export function buildTopics(notes) {
  const topicCount = TOPIC_ORDER.length;
  const totalPapers = notes.length;
  const sortInTopic = eraComparator({ tiebreak: "year" });

  let body = `<main class="shell">
    <span class="eyebrow">Topics · 技术主题</span>
    <h1><em>${topicCount} 个技术主题</em> · ${totalPapers} 篇论文。</h1>
    <p style="font-size:1.1rem;line-height:1.55;color:var(--ink-soft);max-width:52ch;margin-top:0.8rem">
      每个主题页提供 3 篇入门论文（Primer）、年份演进分布以及“奠基 → 经典 → 前沿”横向对比表。
    </p>
    ${pageHeroHtml("topics-index", "具身智能 11 个技术主题分类配图")}`;

  for (const t of TOPIC_ORDER) {
    const inTopic = notes.filter(n => n.topic === t.id).sort(sortInTopic);
    body += `<section>
      <div class="topic-row">
        <span class="topic-roman">${t.roman}</span>
        <h2><a href="${url(`/topics/${t.id}/`)}" style="color:inherit">${t.label}</a></h2>
        <span class="count">${inTopic.length} paper${inTopic.length > 1 ? "s" : ""}</span>
      </div>
      <p style="margin-left:0.5rem;color:var(--ink-mute);font-size:0.95rem">${t.subtitle} · <a href="${url(`/topics/${t.id}/`)}" style="color:var(--coral)">查看入门 3 篇与横向对比 →</a></p>
      <ul style="list-style:none;margin:0">`;
    for (const n of inTopic) {
      const eraLabel = n.era === "founder" ? "奠基" : n.era === "frontier" ? "前沿" : "经典";
      body += `<li style="border-bottom:1px solid var(--paper-dark);padding:0.7rem 0;display:flex;align-items:baseline;gap:0.8rem;font-family:var(--font-mono);font-size:0.92rem">
        <span style="color:var(--ink-faint);width:2.8em">№ ${String(n.num).padStart(2, "0")}</span>
        <a href="${url(`/papers/${n.slug}/`)}" style="font-family:var(--font-display);font-weight:700;font-size:1.05rem;letter-spacing:-0.01em">${n.title}</a>
        <span style="color:var(--coral);margin-left:auto">${n.difficulty || ""}</span>
        <span style="color:var(--ink-faint);font-size:0.74rem">${eraLabel}</span>
      </li>`;
    }
    body += `</ul></section>`;
  }
  body += `</main>`;
  return page({ title: "Topics — Embodied AI: Zero to One", body, active: "topics", canonicalPath: "/topics/" });
}

// --- per-topic landing (with integrated side-by-side comparison table) ------
export function buildTopicLanding(t, notes) {
  const inTopic = notes.filter(n => n.topic === t.id)
    .sort(eraComparator({ tiebreak: "year" }));

  const primerSlugs = t.primer || [];
  const primerNotes = primerSlugs.map(s => notes.find(n => n.slug === s)).filter(Boolean);

  const heroPath = path.join(SITE, "src", "images", "topics", `${t.id}.webp`);
  const hasHero = fs.existsSync(heroPath);
  const heroHtml = hasHero ? `<picture class="topic-landing-hero">
    <source type="image/webp" srcset="${url(`/images/topics/${t.id}-800.webp`)} 800w, ${url(`/images/topics/${t.id}.webp`)} 1672w" sizes="(max-width: 900px) 100vw, 1200px">
    <img src="${url(`/images/topics/${t.id}.webp`)}" alt="${t.label} — ${t.subtitle}" loading="eager" width="1672" height="941">
  </picture>` : "";

  const founders = inTopic.filter(n => n.era === "founder").length;
  const frontiers = inTopic.filter(n => n.era === "frontier").length;
  const classics = inTopic.filter(n => !n.era || n.era === "classic").length;

  let body = `<main class="shell">
    <nav style="font-family:var(--font-mono);font-size:0.78rem;color:var(--ink-faint);margin-bottom:1rem">
      <a href="${url("/topics/")}" style="color:var(--ink-faint)">← 返回全部主题</a>
    </nav>
    <span class="eyebrow">Topic ${t.roman} · ${t.subtitle}</span>
    <h1>${t.label}</h1>
    ${heroHtml}
    <div class="topic-meta-grid">
      <div><span class="stat-num">${inTopic.length}</span><span class="stat-label">论文数</span></div>
      <div><span class="stat-num">${founders}</span><span class="stat-label">奠基</span></div>
      <div><span class="stat-num">${classics}</span><span class="stat-label">经典</span></div>
      <div><span class="stat-num">${frontiers}</span><span class="stat-label">前沿</span></div>
    </div>
    <aside class="topic-progress" data-topic="${t.id}" data-topic-slugs="${inTopic.map(n => n.slug).join(",")}" hidden>
      <span class="tp-label">你在该主题已读</span>
      <span class="tp-num"><span data-tp-done>0</span> / <span data-tp-total>${inTopic.length}</span></span>
      <div class="tp-bar"><div class="tp-fill"></div></div>
    </aside>
    ${t.intro ? `<p class="topic-intro">${t.intro}</p>` : ""}`;

  if (primerNotes.length) {
    body += `<hr class="ornament"/>
    <section>
      <span class="eyebrow">Primer · 入门 3 篇</span>
      <h2 style="margin-top:0.4rem">先读这<em>三篇</em>。</h2>
      ${t.primerNote ? `<p style="color:var(--ink-soft);font-size:1.02rem;line-height:1.55;max-width:52ch">${t.primerNote}</p>` : ""}
      <ol class="primer-list">`;
    primerNotes.forEach((n, i) => {
      body += `<li class="primer-item">
        <span class="primer-num">${i + 1}</span>
        <div class="primer-body">
          <a href="${url(`/papers/${n.slug}/`)}" class="primer-title">${n.title}</a>
          <span class="primer-meta">${n.year || ""} ${n.venue ? `· ${n.venue}` : ""} ${n.difficulty ? `· ${n.difficulty}` : ""}</span>
          ${n.tldr ? `<p class="primer-tldr">${n.tldr.slice(0, 140)}${n.tldr.length > 140 ? "…" : ""}</p>` : ""}
        </div>
      </li>`;
    });
    body += `</ol></section>`;
  }

  // 年份分布 SVG
  const yearsInTopic = inTopic.map(n => Number(n.year)).filter(Boolean);
  const minYear = yearsInTopic.length ? Math.min(...yearsInTopic) : 2017;
  const maxYear = yearsInTopic.length ? Math.max(...yearsInTopic) : 2026;
  const yearSpan = Math.max(1, maxYear - minYear);
  const W = 800, H = 90;
  const padX = 50, padY = 30;
  const innerW = W - 2 * padX;
  const xOf = y => padX + ((Number(y) - minYear) / yearSpan) * innerW;
  const yearBuckets = new Map();
  for (const n of inTopic) {
    if (!n.year) continue;
    const y = Number(n.year);
    if (!yearBuckets.has(y)) yearBuckets.set(y, []);
    yearBuckets.get(y).push(n);
  }
  const dots = [];
  for (const [y, ns] of yearBuckets) {
    ns.forEach((n, i) => {
      const offset = (i - (ns.length - 1) / 2) * 12;
      dots.push({ n, cx: xOf(y), cy: padY + offset, era: n.era || "classic" });
    });
  }
  const eraColor = { founder: "var(--coral)", classic: "var(--olive)", frontier: "var(--mustard)" };
  const yearTicks = [];
  for (let y = minYear; y <= maxYear; y++) yearTicks.push(y);
  const timelineSvg = `<svg class="topic-timeline" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${t.label} 论文按年份分布">
    <line x1="${padX}" y1="${padY}" x2="${W - padX}" y2="${padY}" stroke="var(--paper-dark)" stroke-width="1"/>
    ${yearTicks.map(y => `<g>
      <line x1="${xOf(y)}" y1="${padY - 4}" x2="${xOf(y)}" y2="${padY + 4}" stroke="var(--paper-dark)"/>
      <text x="${xOf(y)}" y="${padY + 22}" text-anchor="middle" font-family="var(--font-mono)" font-size="9" fill="var(--ink-faint)">${y}</text>
    </g>`).join("")}
    ${dots.map(d => `<a href="${url(`/papers/${d.n.slug}/`)}">
      <circle cx="${d.cx}" cy="${d.cy}" r="${d.era === "founder" ? 5 : 4}" fill="${eraColor[d.era]}" stroke="var(--paper)" stroke-width="1.5">
        <title>${d.n.title.split(":")[0]} (${d.n.year || "?"})</title>
      </circle>
    </a>`).join("")}
  </svg>`;

  body += `<hr class="ornament"/>
    <section class="topic-timeline-section">
      <span class="eyebrow">Distribution · 年份分布</span>
      <h2 style="margin-top:0.4rem">${minYear} 到 ${maxYear}，<em>${inTopic.length} 篇</em>演进分布。</h2>
      <div class="topic-timeline-wrap">${timelineSvg}</div>
      <div class="timeline-legend">
        <span class="lg-item"><span class="lg-dot" style="background:var(--coral)"></span>奠基</span>
        <span class="lg-item"><span class="lg-dot" style="background:var(--olive)"></span>经典</span>
        <span class="lg-item"><span class="lg-dot" style="background:var(--mustard)"></span>前沿</span>
      </div>
    </section>
    <section>
      <span class="eyebrow">Compare · 同主题横向对比</span>
      <h2 style="margin-top:0.4rem">${t.label} 全部 ${inTopic.length} 篇（按阶段与年份排序）。</h2>
      <table class="compare-table">
        <thead><tr><th>阶段</th><th>年份</th><th>论文</th><th>出处</th><th>核心机制</th></tr></thead>
        <tbody>`;
  for (const n of inTopic) {
    const eraLabel = n.era === "founder" ? "奠基" : n.era === "frontier" ? "前沿" : "经典";
    const eraClass = n.era === "founder" ? "era-founder" : n.era === "frontier" ? "era-frontier" : "era-classic";
    body += `<tr>
      <td><span class="era-badge ${eraClass}">${eraLabel}</span></td>
      <td class="cell-year">${n.year || "—"}</td>
      <td class="cell-title"><a href="${url(`/papers/${n.slug}/`)}">${n.title}</a></td>
      <td class="cell-venue">${n.venue || ""}</td>
      <td class="cell-tldr">${n.tldr || ""}</td>
    </tr>`;
  }
  body += `</tbody></table></section>`;

  const idx = TOPIC_ORDER.findIndex(x => x.id === t.id);
  const prevT = idx > 0 ? TOPIC_ORDER[idx - 1] : null;
  const nextT = idx < TOPIC_ORDER.length - 1 ? TOPIC_ORDER[idx + 1] : null;
  if (prevT || nextT) {
    body += `<nav class="prev-next-nav" style="margin-top:3rem">
      ${prevT ? `<a class="pn-card pn-prev" href="${url(`/topics/${prevT.id}/`)}">
        <span class="pn-dir">← 上一主题</span>
        <span class="pn-title">${prevT.roman}. ${prevT.label}</span>
        <span class="pn-tldr">${prevT.subtitle}</span>
      </a>` : `<div class="pn-card pn-empty"></div>`}
      ${nextT ? `<a class="pn-card pn-next" href="${url(`/topics/${nextT.id}/`)}">
        <span class="pn-dir">下一主题 →</span>
        <span class="pn-title">${nextT.roman}. ${nextT.label}</span>
        <span class="pn-tldr">${nextT.subtitle}</span>
      </a>` : `<div class="pn-card pn-empty"></div>`}
    </nav>`;
  }

  body += `</main>`;

  return page({ title: `${t.label} — Embodied AI: Zero to One`, body, active: "topics", canonicalPath: `/topics/${t.id}/` });
}

// --- glossary page ----------------------------------------------------------
export function buildGlossary(notes) {
  const glossPath = path.join(NOTES_DIR, "glossary.json");
  if (!fs.existsSync(glossPath)) return null;
  const { terms } = JSON.parse(fs.readFileSync(glossPath, "utf8"));
  const groups = new Map();
  for (const t of terms) {
    const first = t.term[0].toUpperCase();
    const key = /[A-Z]/.test(first) ? first : "中";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(t);
  }
  const sortedKeys = [...groups.keys()].sort((a, b) => {
    if (a === "中") return 1;
    if (b === "中") return -1;
    return a.localeCompare(b);
  });
  for (const k of sortedKeys) {
    groups.get(k).sort((a, b) => a.term.localeCompare(b.term));
  }

  let body = `<main class="shell">
    <span class="eyebrow">Glossary · 术语字典</span>
    <h1>${terms.length} 个<em>术语</em>，每个一句话讲清楚。</h1>
    <p style="font-size:1.1rem;line-height:1.55;color:var(--ink-soft);max-width:48ch;margin-top:1rem">
      把 ${PAPER_COUNT} 篇笔记里反复出现的核心概念收齐，直接说明它在物理系统或计算图里的含义及代表论文。
    </p>
    <nav class="glossary-nav">${sortedKeys.map(k => `<a href="#g-${k}">${k}</a>`).join("")}</nav>
    <hr class="ornament"/>`;

  for (const k of sortedKeys) {
    body += `<section class="glossary-section">
      <h2 class="glossary-letter" id="g-${k}">${k}</h2>
      <dl class="glossary-list">`;
    for (const t of groups.get(k)) {
      const linked = t.anchor ? notes.find(n => n.slug === t.anchor) : null;
      body += `<dt class="glossary-term">
        <span class="glossary-name">${t.term}</span>
        ${t.full && t.full !== t.term ? `<span class="glossary-full">${t.full}</span>` : ""}
      </dt>
      <dd class="glossary-def">${t.def}${linked ? ` <a class="glossary-source" href="${url(`/papers/${linked.slug}/`)}">→ ${linked.title.split(":")[0]}</a>` : ""}</dd>`;
    }
    body += `</dl></section>`;
  }
  body += `</main>`;
  return page({ title: "Glossary — Embodied AI: Zero to One", body, active: "glossary", canonicalPath: "/glossary/" });
}

// --- timeline page ----------------------------------------------------------
export function buildTimeline(notes) {
  const byYear = new Map();
  for (const n of notes) {
    const y = n.year || "?";
    if (!byYear.has(y)) byYear.set(y, []);
    byYear.get(y).push(n);
  }
  const years = [...byYear.keys()].sort((a, b) => {
    if (a === "?") return 1;
    if (b === "?") return -1;
    return Number(b) - Number(a);
  });

  const datedNotes = notes.filter(n => n.year);
  const total = datedNotes.length;
  const yearMin = Math.min(...datedNotes.map(n => Number(n.year)));
  const yearMax = Math.max(...datedNotes.map(n => Number(n.year)));

  let body = `<main class="shell">
    <span class="eyebrow">Timeline · 演进时间线</span>
    <h1>从 <em>${yearMin}</em> 到 <em>${yearMax}</em>，<em>${total} 篇</em>论文的演进脉络。</h1>
    <p style="font-size:1.12rem;line-height:1.55;color:var(--ink-soft);max-width:50ch;margin-top:1rem">
      按发表年份倒序排列全站 ${total} 篇论文笔记，标注所属主题与出处，对照观察具身智能各条技术主线先后演进的因果顺序。
    </p>
    <nav class="year-nav">${years.filter(y => y !== "?").map(y => `<a href="#y-${y}">${y}</a>`).join("")}</nav>
    <hr class="ornament"/>
  `;

  const ERA_BANDS = [
    { from: 2024, to: 2026, label: "基础模型与高频闭环时代", note: "开源 VLA / 50Hz 流匹配 / 视频世界模型 / 效率与安全深水区" },
    { from: 2022, to: 2023, label: "VLA 与扩散策略确立", note: "RT-1/RT-2 / Diffusion Policy / ACT-ALOHA / LLaVA" },
    { from: 2018, to: 2021, label: "VLM 基座与并行仿真建立", note: "CLIP / Habitat / Isaac Gym / Dreamer" },
    { from: 1900, to: 2017, label: "模仿学习与潜空间早期奠基", note: "DAgger / GAIL" },
  ];
  function bandFor(y) {
    const yn = Number(y);
    return ERA_BANDS.find(b => yn >= b.from && yn <= b.to);
  }
  let lastBand = null;
  const sortInYear = eraComparator({ tiebreak: "num" });
  for (const y of years) {
    const yearNotes = byYear.get(y).sort(sortInYear);
    const band = bandFor(y);
    if (band && band !== lastBand) {
      body += `<div class="timeline-band" data-from="${band.from}" data-to="${band.to}">
        <span class="tb-range">${band.from === band.to ? band.from : (band.from === 1900 ? `≤ ${band.to}` : `${band.from}–${band.to}`)}</span>
        <span class="tb-label">${band.label}</span>
        <span class="tb-note">${band.note}</span>
      </div>`;
      lastBand = band;
    }
    body += `<section class="timeline-year" id="y-${y}">
      <h2 class="timeline-year-label"><span class="year-num">${y}</span><span class="year-count">· ${yearNotes.length} paper${yearNotes.length > 1 ? "s" : ""}</span></h2>
      <ul class="timeline-list">`;
    for (const n of yearNotes) {
      body += `<li class="timeline-item">
        <a href="${url(`/papers/${n.slug}/`)}">
          <span class="timeline-topic" data-topic="${n.topic}">${n.topicRoman}</span>
          <span class="timeline-title">${n.title}</span>
          <span class="timeline-venue">${n.venue || ""}</span>
        </a>
      </li>`;
    }
    body += `</ul></section>`;
  }
  body += `</main>`;
  return page({ title: "Timeline — Embodied AI: Zero to One", body, active: "timeline", canonicalPath: "/timeline/" });
}
