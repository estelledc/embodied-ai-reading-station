// Learn 入门工具箱与 Issues 专题综述页面。

import { marked } from "marked";
import { url } from "../config.mjs";
import { resetPageState, extractOutline } from "../markdown.mjs";
import { PAPER_COUNT, GUIDE_CHAPTER_COUNT } from "../content.mjs";
import { page, pageHeroHtml } from "../layout.mjs";

// 为 /learn/path/ 的 Day 1–30 表格行注入可交互进度勾选框（Day 31–35 保持可选扩展，不计入 30 天核心）
export function enhanceLearningPathHtml(html) {
  const seenDays = new Set();
  const enhanced = html.replace(/<tr>\s*<td>(\d{1,2})<\/td>/g, (match, dayStr) => {
    const day = Number(dayStr);
    if (!Number.isInteger(day) || day < 1 || day > 30 || seenDays.has(day)) {
      return match;
    }
    seenDays.add(day);
    return `<tr class="syl-day"><td><label class="syl-day-cell" for="syl-${day}"><input type="checkbox" class="syl-check" data-syl-day="${day}" id="syl-${day}"><span>Day ${day}</span></label></td>`;
  });
  const progressBar = `<aside class="syl-progress" id="syl-progress">
    <div class="syl-bar"><div class="syl-fill" style="width:0%"></div></div>
    <div class="syl-num"><span data-syl-done>0</span> / 30 天</div>
  </aside>`;
  return `${progressBar}\n${enhanced}`;
}

// --- learn pages (beginner supplements) -------------------------------------
export function buildLearnIndex(pages) {
  const featured = ["path", "math-primer", "faq"];
  const featuredPages = featured.map(s => pages.find(p => p.slug === s)).filter(Boolean);
  const others = pages.filter(p => !featured.includes(p.slug));

  const body = `<main class="shell">
    <span class="eyebrow">Learn · 入门工具箱</span>
    <h1>路线、公式速查与<em>动手指南</em>。</h1>
    <p style="font-size:1.12rem;line-height:1.6;color:var(--ink-soft);max-width:52ch;margin-top:1rem">
      配合 <a href="${url("/guide/")}" style="color:var(--coral);text-decoration:underline">${GUIDE_CHAPTER_COUNT} 章系统教程</a> 与 ${PAPER_COUNT} 篇论文笔记使用的配套工具箱：按天勾选核心阅读节奏、速查公式与符号、核对开源环境配置与精选综述。
    </p>

    ${featuredPages.length ? `<section class="learn-featured">
      <div class="lf-grid">
        ${featuredPages.map((p, i) => {
          const labels = {
            "path": "30+5 可勾选学习路径",
            "math-primer": "公式与符号速查表",
            "faq": "常见问题 FAQ",
          };
          const subs = {
            "path": "25 篇主干论文 + 5 个复盘日（内置勾选进度）+ 5 天扩展",
            "math-primer": "张量维度、SE(3)、InfoNCE、扩散/流匹配与高频符号",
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
  const renderedHtml = marked.parse(p.body);
  const html = p.slug === "path" ? enhanceLearningPathHtml(renderedHtml) : renderedHtml;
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
