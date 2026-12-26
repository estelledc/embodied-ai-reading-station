// 元页面：next/random/site-map/contributors/changelog/404/about。

import fs from "node:fs";
import path from "node:path";
import { execSync as _execSync } from "node:child_process";
import { SITE, ROOT, DIST, url, SITE_URL } from "../config.mjs";
import { TOPIC_ORDER, PAPER_COUNT, TOPIC_COUNT, GUIDE_CHAPTER_COUNT } from "../content.mjs";
import { buildGovernanceReferences } from "../governance.mjs";
import { page, pageHeroHtml, safeJsonForScript } from "../layout.mjs";

// --- /next/ smart next paper redirect --------------------------------------
export function buildNext(notes) {
  const papers = notes.map(n => ({ slug: n.slug, topic: n.topicLabel, era: n.era || "classic" }));
  const body = `<main class="shell" style="text-align:center;padding-top:6rem" data-eai-page-behavior="next">
    <span class="eyebrow">Next · 推荐下一篇</span>
    <h1>正在<em>挑选下一篇</em>...</h1>
    <p style="color:var(--ink-soft);font-size:1.05rem;margin-top:1rem">根据你已读的主题分布自动匹配。</p>
    <p style="margin-top:2rem"><a id="eai-next-fallback" href="${url("/")}" style="font-family:var(--font-mono);font-size:0.85rem;color:var(--coral)">未自动跳转？返回首页 →</a></p>
    <script id="eai-next-data" type="application/json">${safeJsonForScript(papers)}</script>
  </main>`;
  return page({
    title: "Next — Embodied AI: Zero to One",
    body,
    active: "",
    canonicalPath: "/next/",
    extraScripts: ["/page-behaviors.js"],
  });
}

// --- random paper redirect --------------------------------------------------
export function buildRandom(notes) {
  const slugs = notes.map(n => n.slug);
  const body = `<main class="shell" style="text-align:center;padding-top:6rem" data-eai-page-behavior="random">
    <span class="eyebrow">Random · 随机漫游</span>
    <h1>正在<em>随机抽取</em>...</h1>
    <p style="color:var(--ink-soft);font-size:1.05rem;margin-top:1rem">从 ${notes.length} 篇论文笔记中随机打开一篇。</p>
    <p style="margin-top:2rem"><a id="eai-random-fallback" href="${url("/papers/")}" style="font-family:var(--font-mono);font-size:0.85rem;color:var(--coral)">未自动跳转？进入论文库 →</a></p>
    <script id="eai-random-data" type="application/json">${safeJsonForScript(slugs)}</script>
  </main>`;
  return page({
    title: "Random — Embodied AI: Zero to One",
    body,
    active: "",
    canonicalPath: "/random/",
    extraScripts: ["/page-behaviors.js"],
  });
}

// --- human-readable site map -----------------------------------------------
export function buildSiteMap(notes, issuePages, learnPages) {
  const sections = [
    {
      title: "核心入口",
      items: [
        { url: "/", label: "Home", desc: "具身智能核心问题、教程模块与阅读路线" },
        { url: "/guide/", label: "Guide 系统教程", desc: `${GUIDE_CHAPTER_COUNT} 章具身智能技术主线教程` },
        { url: "/papers/", label: "Papers 论文库", desc: `${PAPER_COUNT} 篇论文笔记 + 多维筛选` },
        { url: "/learn/path/", label: "30+5 学习路径", desc: "30 天核心课表 + 5 天可选方向扩展" },
        { url: "/learn/math-primer/", label: "数学与公式速查", desc: "线性代数、SE(3)、对比学习、扩散与 MDP" },
        { url: "/learn/faq/", label: "FAQ", desc: "入门常见问题解答" },
        { url: "/lists/", label: "Reading lists", desc: "5 套细分专题阅读包" },
      ],
    },
    {
      title: "检索与对比视图",
      items: [
        { url: "/topics/", label: "Topics", desc: `${TOPIC_COUNT} 个技术主题概览` },
        { url: "/compare/", label: "Compare", desc: "同主题奠基、经典与前沿方案对比" },
        { url: "/timeline/", label: "Timeline", desc: "2011→2026 算法演进时间线" },
        { url: "/graph/", label: "Graph", desc: "D3 力导向论文关联图" },
        { url: "/heatmap/", label: "Heatmap", desc: "技术标签共现矩阵" },
        { url: "/eras/founder/", label: "Eras", desc: "奠基 / 经典 / 前沿三阶段索引" },
      ],
    },
    {
      title: "工具与字典",
      items: [
        { url: "/glossary/", label: "Glossary", desc: "核心术语词典" },
        { url: "/cheatsheet/", label: "Cheatsheet", desc: "全站论文一句话核心机制速查" },
        { url: "/syllabus/", label: "Syllabus", desc: "可勾选的 30 天核心学习清单" },
        { url: "/tags/", label: "Tags", desc: "跨主题算法与硬件标签" },
        { url: "/venues/", label: "Venues", desc: "顶会与期刊来源分布" },
        { url: "/stats/", label: "Stats", desc: "年份与主题统计看板" },
      ],
    },
    {
      title: `${TOPIC_COUNT} 个技术主题`,
      items: TOPIC_ORDER.map(t => ({ url: `/topics/${t.id}/`, label: `${t.roman}. ${t.label}`, desc: t.subtitle })),
    },
    {
      title: "Issues 专题综述",
      items: issuePages.map(p => ({
        url: `/issues/${p.slug.replace("issue-", "")}/`,
        label: `Issue Nº ${p.issueNumber}`,
        desc: p.title.replace(/^Issue Nº \w+ — /, ""),
      })),
    },
    {
      title: "入门工具箱",
      items: learnPages.map(p => ({
        url: `/learn/${p.slug}/`,
        label: p.title,
        desc: p.intro || "",
      })),
    },
    {
      title: "公开数据接口",
      items: [
        { url: "/data/v2/index.json", label: "Data API v2 入口", desc: "版本化数据发现与许可元数据" },
        { url: "/data/v2/papers.json", label: "v2/papers.json", desc: `${PAPER_COUNT} 篇结构化元数据` },
        { url: "/data/v2/provenance.json", label: "v2/provenance.json", desc: "笔记与本地原文 SHA-256 清单" },
        { url: "/data/papers.json", label: "papers.json", desc: "兼容裸数组接口" },
        { url: "/data/tags.json", label: "tags.json", desc: "标签频次与共现矩阵" },
        { url: "/data/topics.json", label: "topics.json", desc: `${TOPIC_COUNT} 主题元数据` },
        { url: "/feed.xml", label: "Atom feed", desc: "RSS/Atom 订阅" },
        { url: "/sitemap.xml", label: "sitemap.xml", desc: "搜索引擎站点地图" },
      ],
    },
  ];

  const totalEntries = sections.reduce((sum, sec) => sum + sec.items.length, 0);
  let body = `<main class="shell">
    <span class="eyebrow">Site map · 站点地图</span>
    <h1><em>${notes.length} 篇论文笔记</em>与 <em>${totalEntries} 个</em>导航入口。</h1>
    <p style="color:var(--ink-soft);max-width:48ch;line-height:1.55">按功能整理的完整页面目录；搜索引擎 XML 索引见 <a href="${url("/sitemap.xml")}">/sitemap.xml</a>。</p>
    <hr class="ornament"/>`;
  for (const sec of sections) {
    if (!sec.items.length) continue;
    body += `<section class="sm-section">
      <h2>${sec.title}</h2>
      <ul class="sm-list">
        ${sec.items.map(i => `<li>
          <a class="sm-label" href="${url(i.url)}">${i.label}</a>
          <span class="sm-desc">${i.desc}</span>
          <span class="sm-url">${i.url}</span>
        </li>`).join("")}
      </ul>
    </section>`;
  }
  body += `</main>`;
  return page({ title: "Site map — Embodied AI: Zero to One", body, active: "sitemap", canonicalPath: "/site-map/" });
}

// --- contributors page ------------------------------------------------------
export function buildContributors(notes) {
  const venueCount = new Map();
  for (const n of notes) {
    const v = (n.venue || "Unknown").trim() || "Unknown";
    venueCount.set(v, (venueCount.get(v) || 0) + 1);
  }
  const topVenues = [...venueCount.entries()].sort((a, b) => b[1] - a[1]);
  const totalLab = topVenues.reduce((s, [, c]) => s + c, 0);

  const body = `<main class="shell">
    <span class="eyebrow">Contributors · 原论文作者致谢</span>
    <h1>致<em>原论文研究者</em>。</h1>
    <p style="font-size:1.1rem;line-height:1.55;color:var(--ink-soft);max-width:50ch">
      本站收录的 ${PAPER_COUNT} 篇笔记是对 ${topVenues.length} 个会议/期刊/预印本平台上 ${totalLab} 项研究工作的中文技术拆解与导读。所有算法创新与实验贡献均归属原论文作者。
    </p>
    <hr class="ornament"/>

    <section>
      <h2>收录论文会议与出处分布</h2>
      <p style="color:var(--ink-soft);font-size:0.95rem">详细按会议分类列表见 <a href="${url("/venues/")}">/venues/</a>。</p>
      <div class="venue-bars" style="margin-top:1rem">
        ${topVenues.map(([v, c]) => {
          const pct = (c / topVenues[0][1]) * 100;
          return `<div class="venue-bar-row" style="cursor:default">
            <span class="venue-name">${v}</span>
            <div class="venue-bar-track"><div class="venue-bar-fill" style="width:${pct}%"></div></div>
            <span class="venue-count">${c}</span>
          </div>`;
        }).join("")}
      </div>
    </section>

    <hr class="ornament"/>

    <section>
      <h2>学术引用与勘误反馈</h2>
      <p style="color:var(--ink-soft);font-size:0.95rem;line-height:1.6">每篇笔记均保留原论文出处链接。在学术论文或技术报告中引用具体方法与实验数据时，请直接引用<strong>原论文</strong>。</p>
      <p style="color:var(--ink-soft);font-size:0.95rem;line-height:1.6">若发现某篇笔记在公式符号、架构细节或实验条件表述上有偏差，欢迎通过 <a href="https://github.com/estelledc/embodied-ai-reading-station/issues">GitHub Issues</a> 提交勘误或 Pull Request。</p>
    </section>
  </main>`;
  return page({ title: "Contributors — Embodied AI: Zero to One", body, active: "about", canonicalPath: "/contributors/" });
}

// --- changelog (从 git log 自动生成) ---------------------------------------
export function buildChangelog() {
  let lines = "";
  try {
    const out = _execSync(
      `git -C "${ROOT}" log --pretty=format:'%h|%ad|%s' --date=short`,
      { encoding: "utf8" }
    );
    lines = out;
  } catch {
    return null;
  }
  const entries = lines.split("\n").filter(Boolean).map(l => {
    const [hash, date, subject] = l.split("|");
    let kind = "other";
    if (/^feat[:(]/.test(subject)) kind = "feat";
    else if (/^fix[:(]/.test(subject)) kind = "fix";
    else if (/^docs?[:(]/.test(subject)) kind = "docs";
    else if (/^refactor[:(]/.test(subject)) kind = "refactor";
    else if (/^perf[:(]/.test(subject)) kind = "perf";
    else if (/^chore[:(]/.test(subject)) kind = "chore";
    else if (/^ci[:(]/.test(subject)) kind = "ci";
    return { hash, date, subject, kind };
  });

  const byDate = new Map();
  for (const e of entries) {
    if (!byDate.has(e.date)) byDate.set(e.date, []);
    byDate.get(e.date).push(e);
  }
  const dates = [...byDate.keys()].sort((a, b) => b.localeCompare(a));

  let body = `<main class="shell">
    <span class="eyebrow">Changelog · 更新记录</span>
    <h1><em>${entries.length} 次</em>提交记录。</h1>
    <p style="color:var(--ink-soft);max-width:48ch;line-height:1.55">
      构建时从 Git 提交历史自动生成。
    </p>
    <hr class="ornament"/>`;

  for (const date of dates) {
    body += `<section class="cl-day">
      <h2 class="cl-date">${date}</h2>
      <ul class="cl-list">
        ${byDate.get(date).map(e => `<li class="cl-item">
          <span class="cl-tag cl-tag-${e.kind}">${e.kind}</span>
          <span class="cl-subject">${e.subject.replace(/^\w+[:(].*?:\s*/, "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}</span>
          <a class="cl-hash" href="https://github.com/estelledc/embodied-ai-reading-station/commit/${e.hash}">${e.hash}</a>
        </li>`).join("")}
      </ul>
    </section>`;
  }
  body += `</main>`;
  return page({ title: "Changelog — Embodied AI: Zero to One", body, active: "changelog", canonicalPath: "/changelog/" });
}

// --- 404 page ---------------------------------------------------------------
export function build404(notes) {
  const random6 = [...notes]
    .filter(n => n.status !== "missing" && n.status !== "stub")
    .slice(0, 6);
  const body = `<main class="shell" style="text-align:center;padding-top:5rem;padding-bottom:5rem" data-eai-page-behavior="not-found">
    <div style="font-family:var(--font-display);font-style:italic;font-weight:800;font-size:9rem;line-height:1;color:var(--coral);margin-bottom:1rem">404</div>
    <h1 style="margin-top:0">页面<em>不存在</em>。</h1>
    <p style="font-size:1.1rem;line-height:1.55;color:var(--ink-soft);max-width:42ch;margin:1rem auto 2rem">
      该路径可能已变更或拼写有误，可通过下方导航或按 <code>/</code> 搜索定位所需教程与论文笔记。
    </p>
    <div style="display:flex;gap:0.6rem;justify-content:center;flex-wrap:wrap;margin-bottom:3rem">
      <a href="${url("/")}" style="display:inline-block;padding:0.7rem 1.4rem;background:var(--ink);color:var(--paper);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">返回首页</a>
      <a href="${url("/guide/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">22 章教程</a>
      <a href="${url("/papers/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">论文笔记库</a>
      <a href="${url("/glossary/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">术语字典</a>
    </div>
    <hr class="ornament"/>

    <aside id="eai-404-suggest" hidden style="margin:2rem auto;max-width:38rem;text-align:left;background:var(--paper-warm);border:1px solid var(--coral);padding:1.2rem 1.4rem">
      <div class="eyebrow" style="color:var(--coral);margin-bottom:0.5rem">近似页面匹配 ↓</div>
      <ol id="eai-404-list" style="list-style:none;padding:0;margin:0"></ol>
    </aside>

    <p class="eyebrow" style="margin-top:2rem">核心代表论文 ↘</p>
    <div class="papers-grid" style="margin-top:1.5rem;text-align:left">
      ${random6.map(n => `<article class="paper-card" style="min-height:auto;padding:1rem">
        <h3 style="margin:0 0 0.4rem"><a href="${url(`/papers/${n.slug}/`)}">${n.title.split(":")[0]}</a></h3>
        <p style="margin:0;font-size:0.86rem;color:var(--ink-soft);line-height:1.4">${(n.tldr || "").slice(0, 80)}…</p>
      </article>`).join("")}
    </div>
  </main>`;
  return page({
    title: "404 — 页面不存在 — Embodied AI: Zero to One",
    body,
    active: "",
    canonicalPath: "/404.html",
    robots: "noindex, nofollow",
    jsonLd: false,
    extraScripts: ["/page-behaviors.js"],
  });
}

// --- about page -------------------------------------------------------------
export function buildAbout(notes = []) {
  const governance = buildGovernanceReferences({ route: url });
  const localSourceCount = notes.filter(n => typeof n.sourcePath === "string" && n.sourcePath.startsWith("papers/")).length;
  const remoteSourceCount = Math.max(0, notes.length - localSourceCount);

  let bigNums = "";
  if (notes.length) {
    const ys = notes.map(n => Number(n.year)).filter(Boolean);
    bigNums = `<div class="big-stats" style="margin:1.5rem 0 2rem">
      <div><span class="bs-num">${GUIDE_CHAPTER_COUNT}</span><span class="bs-label">系统教程章节</span></div>
      <div><span class="bs-num">${notes.length}</span><span class="bs-label">论文笔记</span></div>
      <div><span class="bs-num">${TOPIC_COUNT}</span><span class="bs-label">技术主题</span></div>
      <div><span class="bs-num">${ys.length ? Math.min(...ys) + "–" + Math.max(...ys) : "—"}</span><span class="bs-label">论文年份跨度</span></div>
    </div>`;
  }

  const body = `<main class="note-shell">
    <span class="eyebrow">About · 本站说明</span>
    <h1>关于这座<em>具身智能学习站</em></h1>
    ${pageHeroHtml("about", "具身智能阅读站说明配图")}
    ${bigNums}
    <div class="note-content" style="max-width:68ch">
      <p><strong>Embodied AI: Zero to One</strong> 是一座面向具身智能与机器人学习读者的中文技术学习站，聚焦一个具体工程问题：<strong>机器人的摄像头、麦克风、毫米波雷达与本体编码器采集到原始物理信号后，模型怎样表征环境、理解指令，并闭环算出关节或末端控制量？</strong></p>

      <h2>内容结构</h2>
      <ul>
        <li><strong><a href="${url("/guide/")}">${GUIDE_CHAPTER_COUNT} 章系统教程（Guide）</a></strong>：按“问题与数学预备 → 11 个子方向全景 → VLM / 高层规划 / 端到端 VLA / 扩散与流匹配策略 / 模仿学习 → 世界模型 / 强化学习 / Sim-to-Real → 多模态 / 射频 / 声学 → 数据集基准与 LeRobot 动手实验”组织。</li>
        <li><strong><a href="${url("/papers/")}">${PAPER_COUNT} 篇论文笔记（Papers）</a></strong>：围绕真实物理瓶颈、输入输出张量与架构机制、关键公式推导、实验基准条件及真实局限展开拆解。</li>
        <li><strong><a href="${url("/learn/")}">入门工具箱（Learn）</a></strong>：提供 <a href="${url("/learn/path/")}">30 天核心 + 5 天扩展课表</a>、<a href="${url("/learn/math-primer/")}">数学与公式速查</a>、<a href="${url("/glossary/")}">核心术语表</a> 与 <a href="${url("/compare/")}">同主题方法并排对比</a>。</li>
      </ul>

      <h2>来源与核对范围</h2>
      <p>当前馆藏共 ${notes.length || PAPER_COUNT} 篇论文笔记：其中 <strong>${localSourceCount || 46} 篇</strong>在仓库 <code>papers/&lt;slug&gt;/paper.md</code> 保留了本地全文解析文本，其余 <strong>${remoteSourceCount || (PAPER_COUNT - 46)} 篇</strong>链接至 arXiv 或官方项目主页，完整文件哈希记录于 <a href="${governance.provenance.endpoint}">/data/v2/provenance.json</a>。站内导读与笔记由 AI 辅助整理并经构建脚本校验链接与公式闭合；开展严谨研究或引用实验指标时，请务必对照原论文原始图表核实。</p>

      <h2>公开数据接口</h2>
      <p>全站论文与分类元数据均通过静态 JSON / CSV 公开：</p>
      <ul style="font-family:var(--font-mono);font-size:0.9rem">
        <li><a href="${url("/data/v2/index.json")}">/data/v2/index.json</a> — Data API v2 入口与许可说明</li>
        <li><a href="${url("/data/v2/papers.json")}">/data/v2/papers.json</a> — ${PAPER_COUNT} 篇版本化论文元数据</li>
        <li><a href="${url("/data/v2/provenance.json")}">/data/v2/provenance.json</a> — 笔记与本地原文 SHA-256 校验清单</li>
        <li><a href="${url("/data/papers.csv")}">/data/papers.csv</a> — CSV 表格导出（便于 Pandas / R 分析）</li>
        <li><a href="${url("/data/tags.json")}">/data/tags.json</a> — 技术标签频次与共现矩阵</li>
        <li><a href="${url("/data/topics.json")}">/data/topics.json</a> — ${TOPIC_COUNT} 个主题与入门论文清单</li>
      </ul>

      <h2>静态构建栈</h2>
      <ul>
        <li>Node.js 静态预渲染（<code>marked</code> + <code>gray-matter</code>，无前端框架运行时负担）</li>
        <li>全文检索：<a href="https://pagefind.app">Pagefind</a> 本地 WebAssembly 索引</li>
        <li>数学公式：<a href="https://katex.org">KaTeX</a> 自托管渲染</li>
        <li>论文关系图：<a href="https://github.com/d3/d3">D3.js v7</a> 力导向可视化</li>
        <li>离线支持：Service Worker 本地缓存 + 浏览器 <code>localStorage</code> 阅读进度备份/恢复</li>
      </ul>

      <h2 id="license">开源许可与版权边界</h2>
      <ul>
        <li><strong>站点构建代码与前端脚本（<code>project-code</code>）</strong>：<a href="${governance.license.repository_license}">MIT License</a></li>
        <li><strong>原创教程与论文导读文本（<code>project-notes</code>）</strong>：<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>（转载请注明出处并标示修改）</li>
        <li><strong>原论文文本与原始插图（<code>third-party-paper-materials</code>）</strong>：著作权归原论文作者或出版方所有（<code>NOASSERTION</code>），本站仅作教学导读引用，不授予第三方素材再许可</li>
      </ul>

      <h2>勘误与反馈</h2>
      <p>发现公式笔误、原论文数字出入或失效链接，欢迎直接在 <a href="https://github.com/estelledc/embodied-ai-reading-station/issues">GitHub Issues</a> 提交反馈。</p>
    </div>
  </main>`;
  return page({ title: "About — Embodied AI: Zero to One", body, active: "about", canonicalPath: "/about/" });
}
