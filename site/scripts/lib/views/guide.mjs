// Guide 教程页面：目录页与章节页。

import { marked } from "marked";
import { TASK_SLUGS } from "../../constants.mjs";
import { url, SITE_URL } from "../config.mjs";
import { resetPageState, rewriteStationLinks, normalizeLatexDelimiters } from "../markdown.mjs";
import { PAPERS, PAPER_SLUGS, PAPER_COUNT, TOPIC_COUNT, GUIDE_CHAPTER_COUNT } from "../content.mjs";
import { page } from "../layout.mjs";

// --- guide pages (22-chapter reading guide) ---------------------------------
export function buildGuideIndex(guideData) {
  const { chapters } = guideData;
  const taskSlugSet = new Set(TASK_SLUGS);

  const chTaskCount = new Map();
  for (const ch of chapters) {
    const m = ch.raw.match(/<!--\s*papers:\s*(.+?)\s*-->/);
    if (!m) continue;
    const slugs = m[1].split(",").map(s => s.trim()).filter(Boolean);
    const count = slugs.filter(s => taskSlugSet.has(s)).length;
    if (count > 0) chTaskCount.set(ch.num, count);
  }

  const parts = [
    { label: "Part 1: 问题定义与基础预备", range: [1, 3], desc: "具身智能的核心物理难题、刚体位姿变换与深度学习前置计算图" },
    { label: "Part 2: 领域技术全景", range: [4, 7], desc: `${TOPIC_COUNT} 个子方向如何分工：感知表征、高层规划、闭环控制与数据基建` },
    { label: "Part 3: 视觉-语言-动作主线", range: [8, 14], desc: "CLIP / LLaVA 视觉对齐 → LLM 任务规划 → RT-2 / OpenVLA → Diffusion Policy / π0 连续动作生成" },
    { label: "Part 4: 世界模型、强化学习与仿真迁移", range: [15, 17], desc: "潜空间动力学预演、GPU 并行策略训练与 Sim-to-Real 域差异消减" },
    { label: "Part 5: 跨模态、射频与听觉感知", range: [18, 20], desc: "触觉/3D 多模态对齐、毫米波与 Wi-Fi 穿透感知、声学定位与分离" },
    { label: "Part 6: 数据集基准与动手实验", range: [21, 22], desc: "Open X-Embodiment / DROID 数据规范、LeRobot 训练评测与实验排错" },
  ];

  let partsHtml = "";
  for (const p of parts) {
    const chs = chapters.filter(c => c.num >= p.range[0] && c.num <= p.range[1]);
    partsHtml += `<section class="guide-part" style="margin-top:2.5rem">
      <h2 style="font-family:var(--font-mono);font-size:0.85rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--ink-mute);margin-bottom:0.5rem">${p.label}</h2>
      <p style="color:var(--ink-soft);font-size:0.95rem;margin-bottom:1rem">${p.desc}</p>
      <div class="papers-grid">
        ${chs.map(c => {
          const tc = chTaskCount.get(c.num) || 0;
          const taskBadge = tc > 0
            ? `<span style="display:inline-block;font-size:0.7rem;padding:0.15em 0.5em;background:var(--coral);color:#fff;border-radius:4px;margin-top:0.4rem" title="本章串讲 ${tc} 篇核心代表论文">核心论文 ×${tc}</span>`
            : "";
          return `<article class="paper-card" style="background:var(--paper-warm)">
          <span class="num">Ch${String(c.num).padStart(2, "0")}</span>
          <span class="topic">${p.label.split(":")[0]}</span>
          <h3><a href="${url(`/guide/${c.slug}/`)}">${c.title.replace(/^Ch\d+:\s*/, "")}</a></h3>
          ${taskBadge}
        </article>`;
        }).join("")}
      </div>
    </section>`;
  }

  const body = `<main class="shell">
    <span class="eyebrow">Guide · 具身智能系统教程</span>
    <h1>${GUIDE_CHAPTER_COUNT} 章<em>技术主线教程</em>：从感知表征到动作控制。</h1>
    <p style="font-size:1.12rem;line-height:1.6;color:var(--ink-soft);max-width:56ch;margin-top:1rem">
      围绕“摄像头与传感器原始信号怎样一步步变成关节控制指令”展开：讲清每类模型的输入输出张量、关键公式推导、实验基准条件与真实工程局限，串联站内 ${PAPER_COUNT} 篇论文笔记。
    </p>
    <hr class="ornament"/>
    ${partsHtml}

    <hr class="ornament" style="margin-top:3rem"/>
    <section style="margin-top:2rem">
      <h2 style="font-family:var(--font-mono);font-size:0.85rem;letter-spacing:0.12em;text-transform:uppercase;color:var(--ink-mute);margin-bottom:1rem">三种常用读法</h2>
      <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:1rem">
        <div style="padding:1.2rem;border:1px solid var(--paper-dark);border-radius:8px">
          <strong style="font-family:var(--font-mono);font-size:0.85rem;color:var(--coral)">VLA 主干速通（约 2 周）</strong>
          <p style="font-size:0.9rem;color:var(--ink-soft);margin-top:0.5rem">Ch01 → Ch03 → Ch08 → Ch09 → Ch10 → Ch12 → Ch13 → Ch22，直接打通视觉-语言-动作与扩散策略主线。</p>
        </div>
        <div style="padding:1.2rem;border:1px solid var(--paper-dark);border-radius:8px">
          <strong style="font-family:var(--font-mono);font-size:0.85rem;color:var(--coral)">完整顺序阅读（约 4 周）</strong>
          <p style="font-size:0.9rem;color:var(--ink-soft);margin-top:0.5rem">按 Part 1–6 顺序推进，同步覆盖世界模型、强化学习、Sim-to-Real 与多模态传感。</p>
        </div>
        <div style="padding:1.2rem;border:1px solid var(--paper-dark);border-radius:8px">
          <strong style="font-family:var(--font-mono);font-size:0.85rem;color:var(--coral)">按问题查章节</strong>
          <p style="font-size:0.9rem;color:var(--ink-soft);margin-top:0.5rem">先看 Ch04 建立全局坐标，再直接跳到对应算法模块的章节与关联论文。</p>
        </div>
      </div>
    </section>
  </main>`;
  return page({
    title: "Guide — 具身智能系统教程",
    body,
    active: "guide",
    canonicalPath: "/guide/",
    ogDescription: `${GUIDE_CHAPTER_COUNT} 章具身智能系统教程：从 CLIP / LLaVA 到 VLA、Diffusion Policy、世界模型与 Sim-to-Real。`,
  });
}

export function buildGuidePage(ch, allChapters) {
  resetPageState();
  const body = normalizeLatexDelimiters(
    rewriteStationLinks(stripLeadingH1IfDuplicate(ch.raw, ch.title), PAPER_SLUGS, { isGuide: true }),
  );
  const html = marked.parse(body);

  const papersMatch = ch.raw.match(/<!--\s*papers:\s*(.+?)\s*-->/);
  const paperSlugs = papersMatch
    ? papersMatch[1].split(",").map(s => s.trim()).filter(Boolean)
    : [];
  const linkedPapers = paperSlugs
    .map(slug => PAPERS.find(p => p.slug === slug))
    .filter(Boolean);

  let papersSection = "";
  if (linkedPapers.length > 0) {
    const eraLabels = { founder: "奠基", classic: "经典", frontier: "前沿" };
    papersSection = `<section class="guide-papers" style="margin-top:3rem;padding-top:2rem;border-top:1px solid var(--paper-dark)">
      <h2 style="font-family:var(--font-display);font-size:1.3rem;color:var(--ink);margin-bottom:0.5rem">本章关联论文 <span style="font-weight:400;font-size:0.85rem;color:var(--ink-mute)">${linkedPapers.length} 篇</span></h2>
      <p style="font-size:0.9rem;color:var(--ink-soft);margin-bottom:1.5rem">点击进入单篇精读笔记核对架构细节与实验表号。</p>
      <div class="papers-grid" style="gap:0.75rem">${linkedPapers.map(p => {
        const eraTag = eraLabels[p.era] || p.era;
        return `<article class="paper-card" data-slug="${p.slug}" style="background:var(--paper-warm);padding:0.8rem 1rem">
          <span class="num" style="font-size:0.75rem">№ ${String(p.num).padStart(2, "0")}</span>
          <span class="topic" style="font-size:0.7rem">${p.topicLabel} · ${eraTag}</span>
          <h3 style="font-size:0.95rem;margin:0.3rem 0 0"><a href="${url(`/papers/${p.slug}/`)}" style="text-decoration:none;color:var(--ink)">${p.title.split(":")[0]}</a></h3>
        </article>`;
      }).join("")}</div>
    </section>`;
  }

  const idx = allChapters.findIndex(c => c.slug === ch.slug);
  const prev = idx > 0 ? allChapters[idx - 1] : null;
  const next = idx < allChapters.length - 1 ? allChapters[idx + 1] : null;

  const partLabels = {
    1: "Part 1: 问题定义与基础预备", 2: "Part 1: 问题定义与基础预备", 3: "Part 1: 问题定义与基础预备",
    4: "Part 2: 领域技术全景", 5: "Part 2: 领域技术全景", 6: "Part 2: 领域技术全景", 7: "Part 2: 领域技术全景",
    8: "Part 3: 视觉-语言-动作主线", 9: "Part 3: 视觉-语言-动作主线", 10: "Part 3: 视觉-语言-动作主线",
    11: "Part 3: 视觉-语言-动作主线", 12: "Part 3: 视觉-语言-动作主线", 13: "Part 3: 视觉-语言-动作主线", 14: "Part 3: 视觉-语言-动作主线",
    15: "Part 4: 世界模型、强化学习与仿真迁移", 16: "Part 4: 世界模型、强化学习与仿真迁移", 17: "Part 4: 世界模型、强化学习与仿真迁移",
    18: "Part 5: 跨模态、射频与听觉感知", 19: "Part 5: 跨模态、射频与听觉感知", 20: "Part 5: 跨模态、射频与听觉感知",
    21: "Part 6: 数据集基准与动手实验", 22: "Part 6: 数据集基准与动手实验",
  };
  const partLabel = partLabels[ch.num] || "Guide";

  const prevTitle = prev ? prev.title.replace(/^Ch\d+:\s*/, "") : "";
  const nextTitle = next ? next.title.replace(/^Ch\d+:\s*/, "") : "";
  const prevNext = `<nav class="guide-nav" style="display:flex;justify-content:space-between;align-items:flex-start;margin-top:3rem;padding-top:1.5rem;border-top:1px solid var(--paper-dark);font-size:0.9rem;font-family:var(--font-mono);gap:1rem">
    ${prev ? `<a href="${url(`/guide/${prev.slug}/`)}" style="color:var(--ink-soft);text-decoration:none;max-width:40%"><span style="display:block;font-size:0.75rem;color:var(--ink-faint)">← 上一章</span>Ch${String(prev.num).padStart(2, "0")}: ${prevTitle}</a>` : `<span></span>`}
    <a href="${url("/guide/")}" style="color:var(--ink-mute);white-space:nowrap">目录</a>
    ${next ? `<a href="${url(`/guide/${next.slug}/`)}" style="color:var(--ink-soft);text-decoration:none;text-align:right;max-width:40%"><span style="display:block;font-size:0.75rem;color:var(--ink-faint)">下一章 →</span>Ch${String(next.num).padStart(2, "0")}: ${nextTitle}</a>` : `<span></span>`}
  </nav>`;

  const completeBtn = `<div style="text-align:center;margin-top:2.5rem">
    <button class="guide-done-btn" data-guide-slug="${ch.slug}" type="button" aria-pressed="false" style="font-family:var(--font-mono);font-size:0.95rem;padding:0.7rem 2rem;border:2px solid var(--coral);border-radius:6px;background:transparent;color:var(--coral);cursor:pointer;transition:background-color 0.2s,color 0.2s">标记本章已完成</button>
  </div>`;

  const pageBody = `<main class="note-shell">
    <span class="eyebrow">Guide · ${partLabel}</span>
    <h1>${ch.title}</h1>
    <hr/>
    <div class="note-content">${html}</div>
    ${papersSection}
    ${completeBtn}
    ${prevNext}
  </main>`;
  const shortTitle = ch.title.replace(/^Ch\d+:\s*/, "");
  return page({
    title: `${ch.title} — Guide`,
    body: pageBody,
    active: "guide",
    canonicalPath: `/guide/${ch.slug}/`,
    ogDescription: shortTitle,
    ogUrl: `${SITE_URL}/guide/${ch.slug}/`,
  });
}

function stripLeadingH1IfDuplicate(raw, title) {
  const cleaned = raw.replace(/^\s*<!--[\s\S]*?-->\s*/, "");
  const m = cleaned.match(/^\s*#\s+([^\n]+)\n+/);
  if (m && m[1].trim() === title.trim()) {
    return raw.replace(/^\s*(?:<!--[\s\S]*?-->\s*)?#\s+[^\n]+\n+/, "");
  }
  return raw;
}
