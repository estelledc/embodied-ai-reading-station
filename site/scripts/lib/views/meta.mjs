// 元页面：404 与 About 本站说明。

import { url } from "../config.mjs";
import { PAPER_COUNT, TOPIC_COUNT, GUIDE_CHAPTER_COUNT } from "../content.mjs";
import { page, pageHeroHtml } from "../layout.mjs";

const REPOSITORY_LICENSE_URL = "https://github.com/estelledc/embodied-ai-reading-station/blob/main/LICENSE";

// --- 404 page ---------------------------------------------------------------
export function build404(notes) {
  const sample6 = [...notes].slice(0, 6);
  const body = `<main class="shell" style="text-align:center;padding-top:5rem;padding-bottom:5rem" data-eai-page-behavior="not-found">
    <div style="font-family:var(--font-display);font-style:italic;font-weight:800;font-size:9rem;line-height:1;color:var(--coral);margin-bottom:1rem">404</div>
    <h1 style="margin-top:0">页面<em>不存在</em>。</h1>
    <p style="font-size:1.1rem;line-height:1.55;color:var(--ink-soft);max-width:42ch;margin:1rem auto 2rem">
      该路径可能已变更或拼写有误，可通过下方导航或按 <code>/</code> 搜索定位所需教程与论文笔记。
    </p>
    <div style="display:flex;gap:0.6rem;justify-content:center;flex-wrap:wrap;margin-bottom:3rem">
      <a href="${url("/")}" style="display:inline-block;padding:0.7rem 1.4rem;background:var(--ink);color:var(--paper);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">返回首页</a>
      <a href="${url("/guide/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">${GUIDE_CHAPTER_COUNT} 章教程</a>
      <a href="${url("/papers/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">论文笔记库</a>
      <a href="${url("/glossary/")}" style="display:inline-block;padding:0.7rem 1.4rem;border:1px solid var(--ink);color:var(--ink);text-decoration:none;font-family:var(--font-mono);font-size:0.78rem;letter-spacing:0.06em;text-transform:uppercase">术语字典</a>
    </div>
    <hr class="ornament"/>

    <aside id="eai-404-suggest" hidden style="margin:2rem auto;max-width:38rem;text-align:left;background:var(--paper-warm);border:1px solid var(--coral);padding:1.2rem 1.4rem">
      <div class="eyebrow" style="color:var(--coral);margin-bottom:0.5rem">近似页面匹配 ↓</div>
      <ol id="eai-404-list" style="list-style:none;padding:0;margin:0"></ol>
    </aside>

    <p class="eyebrow" style="margin-top:2rem">代表论文笔记 ↘</p>
    <div class="papers-grid" style="margin-top:1.5rem;text-align:left">
      ${sample6.map(n => `<article class="paper-card" style="min-height:auto;padding:1rem">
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
        <li><strong><a href="${url("/topics/")}">${TOPIC_COUNT} 个技术主题（Topics）</a></strong>：每个主题页给出 3 篇入门必读（Primer）、年份分布与“奠基 → 经典 → 前沿”横向对比表。</li>
        <li><strong><a href="${url("/learn/")}">入门工具箱（Learn）</a></strong>：提供可勾选的 <a href="${url("/learn/path/")}">30+5 学习路径</a>、<a href="${url("/learn/math-primer/")}">公式与符号速查表</a>、<a href="${url("/learn/tutorials/")}">开源实战教程</a> 与 <a href="${url("/glossary/")}">术语字典</a>。</li>
      </ul>

      <h2>来源与核对范围</h2>
      <p>当前馆藏共 ${notes.length || PAPER_COUNT} 篇论文笔记：其中 <strong>${localSourceCount || 46} 篇</strong>在仓库 <code>papers/&lt;slug&gt;/paper.md</code> 保留了本地全文解析文本与提取插图，其余 <strong>${remoteSourceCount || (PAPER_COUNT - 46)} 篇</strong>链接至 arXiv 或官方项目主页。站内导读与笔记由 AI 辅助整理并经构建脚本校验全量站内链接、图片与公式闭合；开展严谨研究或引用实验指标时，请务必对照原论文原始图表核实，并在学术论文中直接引用原论文。</p>

      <h2>公开数据接口</h2>
      <p>全站论文与分类元数据均通过静态 JSON / CSV 公开：</p>
      <ul style="font-family:var(--font-mono);font-size:0.9rem">
        <li><a href="${url("/data/papers.json")}">/data/papers.json</a> — ${PAPER_COUNT} 篇论文结构化元数据</li>
        <li><a href="${url("/data/topics.json")}">/data/topics.json</a> — ${TOPIC_COUNT} 个主题定义与入门论文清单</li>
        <li><a href="${url("/data/papers.csv")}">/data/papers.csv</a> — CSV 表格导出（便于 Pandas / R 分析）</li>
      </ul>

      <h2>静态构建栈</h2>
      <ul>
        <li>Node.js 静态预渲染（<code>marked</code> + <code>gray-matter</code>，零前端框架运行时负担）</li>
        <li>全文检索：<a href="https://pagefind.app">Pagefind</a> 本地 WebAssembly 索引</li>
        <li>数学公式：<a href="https://katex.org">KaTeX</a> 自托管渲染</li>
        <li>离线支持：Service Worker 本地缓存 + 浏览器 <code>localStorage</code> 阅读进度备份/恢复</li>
      </ul>

      <h2 id="license">开源许可与版权边界</h2>
      <ul>
        <li><strong>站点构建代码与前端脚本</strong>：<a href="${REPOSITORY_LICENSE_URL}">MIT License</a></li>
        <li><strong>原创教程与论文导读文本</strong>：<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>（转载请注明出处并标示修改）</li>
        <li><strong>原论文文本与原始插图</strong>：著作权归原论文作者或出版方所有，本站仅作教学导读引用</li>
      </ul>

      <h2>勘误与反馈</h2>
      <p>发现公式笔误、原论文数字出入或失效链接，欢迎直接在 <a href="https://github.com/estelledc/embodied-ai-reading-station/issues">GitHub Issues</a> 提交反馈。</p>
    </div>
  </main>`;
  return page({ title: "About — Embodied AI: Zero to One", body, active: "about", canonicalPath: "/about/" });
}
