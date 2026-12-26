// Learn 入门工具箱与 Issues 专题综述页面。

import { marked } from "marked";
import { url } from "../config.mjs";
import { resetPageState, extractOutline } from "../markdown.mjs";
import { PAPER_COUNT, GUIDE_CHAPTER_COUNT } from "../content.mjs";
import { page, pageHeroHtml } from "../layout.mjs";

// --- learn pages (beginner supplements) -------------------------------------
export function buildLearnIndex(pages) {
  const featured = ["path", "math-primer", "faq"];
  const featuredPages = featured.map(s => pages.find(p => p.slug === s)).filter(Boolean);
  const others = pages.filter(p => !featured.includes(p.slug));

  const body = `<main class="shell">
    <span class="eyebrow">Learn · 入门工具箱</span>
    <h1>路线、数学基础与<em>动手指南</em>。</h1>
    <p style="font-size:1.12rem;line-height:1.6;color:var(--ink-soft);max-width:52ch;margin-top:1rem">
      配合 <a href="${url("/guide/")}" style="color:var(--coral);text-decoration:underline">${GUIDE_CHAPTER_COUNT} 章系统教程</a> 与 ${PAPER_COUNT} 篇论文笔记使用的配套工具箱：规划每日阅读节奏、速查具身智能核心数学公式、核对开源环境配置与综述文献。
    </p>

    ${featuredPages.length ? `<section class="learn-featured">
      <div class="lf-grid">
        ${featuredPages.map((p, i) => {
          const labels = {
            "path": "30+5 学习路径",
            "math-primer": "数学与公式速查",
            "faq": "常见问题 FAQ",
          };
          const subs = {
            "path": "25 篇主干论文 + 5 个复盘日 + 5 天扩展",
            "math-primer": "张量变换、SE(3)、InfoNCE、扩散/流匹配与 MDP",
            "faq": "先修门槛、阅读顺序与真机/仿真入门",
          };
          return `<a class="lf-card" href="${url(`/learn/${p.slug}/`)}">
            <span class="lf-num">${["I", "II", "III"][i] || ""}</span>
            <span class="lf-title">${labels[p.slug] || p.title}</span>
            <span class="lf-sub">${subs[p.slug] || p.intro || ""}</span>
          </a>`;
        }).join("")}
      </div>
    </section>` : ""}

    ${others.length ? `<hr class="ornament"/>
    <h2 style="font-family:var(--font-mono);font-size:0.9rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--ink-mute);margin:2rem 0 1rem">配套参考资料</h2>
    <div class="papers-grid">
      ${others.map((p, i) => `<article class="paper-card" style="background:var(--paper-warm)">
        <span class="num">№ ${String(i + 1).padStart(2, "0")}</span>
        <span class="topic">Learn</span>
        <h3><a href="${url(`/learn/${p.slug}/`)}">${p.title}</a></h3>
        <p>${p.intro || ""}</p>
      </article>`).join("")}
    </div>` : ""}
  </main>`;
  return page({ title: "Learn — Embodied AI: Zero to One", body, active: "learn", canonicalPath: "/learn/" });
}

export function buildLearnPage(p, allPages) {
  resetPageState();
  const html = marked.parse(p.body);
  const otherLinks = allPages.filter(x => x.slug !== p.slug).map(x =>
    `<li style="margin-bottom:0.5rem"><a href="${url(`/learn/${x.slug}/`)}">${x.title}</a></li>`
  ).join("");

  const body = `<main class="note-shell">
    <span class="eyebrow">Learn · 入门工具箱</span>
    <h1>${p.title}</h1>
    ${p.intro ? `<p style="font-family:var(--font-serif);color:var(--ink-mute);font-size:1.06rem;margin-top:0.5rem">${p.intro}</p>` : ""}
    ${pageHeroHtml(p.slug, p.title)}
    <hr/>
    <div class="note-content">${html}</div>

    <hr style="margin-top:4rem"/>
    <details style="margin-top:1rem;font-family:var(--font-mono);font-size:0.85rem;color:var(--ink-mute)">
      <summary style="cursor:pointer">工具箱其他页面</summary>
      <ul style="margin-top:1rem;font-family:var(--font-sans);font-size:0.95rem;list-style:none">${otherLinks}</ul>
    </details>
  </main>`;
  return page({ title: `${p.title} — Learn`, body, active: "learn", canonicalPath: `/learn/${p.slug}/` });
}

// --- issue cover pages ------------------------------------------------------
export function buildIssueIndex(issues) {
  const sortedDesc = [...issues].sort((a, b) => b.order - a.order);
  const latest = sortedDesc[0];
  const rest = sortedDesc.slice(1);
  const body = `<main class="shell">
    <span class="eyebrow">Issues · 专题横向综述</span>
    <h1>跨论文<em>专题深潜</em>。</h1>
    <p style="font-size:1.12rem;line-height:1.6;color:var(--ink-soft);max-width:48ch;margin-top:1rem">
      单篇笔记拆解一个具体模型；每一期 Issue 抽取一条关键技术脉络（如 VLA 架构分水岭、扩散策略演进、机器人数据工程或无线/声学感知），把多篇代表作放在同一张桌面上对比优劣与代价。
    </p>

    ${latest ? `<a class="issue-hero-card" href="${url(`/issues/${latest.slug.replace("issue-", "")}/`)}">
      <div class="ihc-meta">
        <span class="ihc-tag">Latest</span>
        <span class="ihc-num">Issue Nº ${latest.issueNumber}</span>
        <span class="ihc-date">${latest.issueDate}</span>
      </div>
      <h2 class="ihc-title">${latest.title.replace(/^Issue Nº \w+ — /, "")}</h2>
      <p class="ihc-intro">${latest.intro}</p>
      <span class="ihc-cta">阅读本期综述 →</span>
    </a>` : ""}

    <hr class="ornament"/>

    <div class="issue-archive">
      <div class="ia-eyebrow">全部专题 ↓</div>
      ${rest.map(i => `<a class="ia-row" href="${url(`/issues/${i.slug.replace("issue-", "")}/`)}">
        <span class="ia-num">Nº ${i.issueNumber}</span>
        <span class="ia-title">${i.title.replace(/^Issue Nº \w+ — /, "")}</span>
        <span class="ia-date">${i.issueDate}</span>
      </a>`).join("")}
    </div>
  </main>`;
  return page({ title: "Issues — Embodied AI: Zero to One", body, active: "issues", canonicalPath: "/issues/" });
}

function toRoman(n) {
  const map = [
    [1000, "M"], [900, "CM"], [500, "D"], [400, "CD"],
    [100, "C"], [90, "XC"], [50, "L"], [40, "XL"],
    [10, "X"], [9, "IX"], [5, "V"], [4, "IV"], [1, "I"],
  ];
  let s = "", x = n;
  for (const [v, sym] of map) { while (x >= v) { s += sym; x -= v; } }
  return s || String(n);
}

export function issuePaperSlugs(body, notes) {
  const refs = new Set();
  for (const n of notes) {
    const esc = n.slug.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const re = new RegExp(`papers/${esc}/`);
    if (re.test(body)) refs.add(n.slug);
  }
  return refs;
}

export function buildIssuePage(issue, notes) {
  resetPageState();
  const html = marked.parse(issue.body);

  const refs = issuePaperSlugs(issue.body, notes);
  const issuePapers = notes.filter(n => refs.has(n.slug)).sort((a, b) => (a.num || 0) - (b.num || 0));
  const plates = issuePapers.map((n, i) => `<a class="issue-plate" href="${url(`/papers/${n.slug}/`)}">
    <span class="plate-num">${toRoman(i + 1)}</span>
    <span class="plate-topic">${n.topicLabel}</span>
    <span class="plate-title">${n.title}</span>
  </a>`).join("");

  const outline = extractOutline(issue.body);
  const outlineHtml = outline.length >= 4 ? `<aside class="outline">
    <div class="outline-title">本页目录</div>
    <ul>${outline.map(o => `<li><a href="#${o.id}">${o.text}</a></li>`).join("")}</ul>
  </aside>` : "";

  const platesSection = issuePapers.length > 0 ? `<hr class="ornament"/>
    <h2 style="font-family:var(--font-mono);font-size:0.9rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--ink-mute);margin:2rem 0 1rem">本期论文 · ${issuePapers.length} plate${issuePapers.length > 1 ? "s" : ""}</h2>
    <div class="issue-toc">${plates}</div>` : "";

  const body = `<main class="issue-cover ${outlineHtml ? "has-outline" : ""}">
    <div class="issue-masthead">
      <span class="issue-title">Embodied AI: Zero to One</span>
      <span>Issue Nº ${issue.issueNumber}</span>
      <span>${issue.issueDate}</span>
    </div>
    <div class="issue-num">${issue.issueNumber}</div>
    <h1 class="issue-headline">${issue.title.replace(/^Issue Nº \w+ — /, "")}</h1>
    <div class="issue-editorial note-content" data-pagefind-body>${html}</div>
    ${outlineHtml}
    ${platesSection}
  </main>`;
  return page({
    title: `${issue.title} — Embodied AI: Zero to One`,
    body,
    active: "issues",
    canonicalPath: `/issues/${issue.slug.replace("issue-", "")}/`,
    ogType: "article",
  });
}
