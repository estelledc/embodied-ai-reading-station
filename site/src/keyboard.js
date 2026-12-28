// 全局键盘快捷键 + ? 帮助弹窗
(function () {
  const BASE = (() => {
    const a = document.querySelector('link[rel="stylesheet"][href*="/styles.css"]');
    if (a) {
      const m = a.getAttribute("href").match(/^(.*)\/styles\.css$/);
      if (m) return m[1];
    }
    return "";
  })();

  const SHORTCUTS = [
    { keys: "?", desc: "显示快捷键帮助" },
    { keys: "Cmd K", desc: "唤起站内搜索" },
    { keys: "/", desc: "唤起站内搜索" },
    { keys: "g h", desc: "回首页" },
    { keys: "g u", desc: "去 Guide 系统教程" },
    { keys: "g p", desc: "去 Papers 论文库" },
    { keys: "g t", desc: "去 Topics 技术主题" },
    { keys: "g l", desc: "去 Timeline 演进时间线" },
    { keys: "g g", desc: "去 Glossary 术语字典" },
    { keys: "j", desc: "下一篇论文（在论文页上）" },
    { keys: "k", desc: "上一篇论文（在论文页上）" },
    { keys: "m", desc: "切换“已读”（在论文页上）" },
    { keys: "Esc", desc: "关闭弹窗" },
  ];

  function buildHelp() {
    const dlg = document.createElement("dialog");
    dlg.className = "kb-help-dialog";
    dlg.innerHTML = `
      <button class="kb-close" aria-label="close">×</button>
      <div class="kb-eyebrow">Keyboard · 快捷键</div>
      <h2 class="kb-title">${SHORTCUTS.length} 个快捷键。</h2>
      <table class="kb-table">
        ${SHORTCUTS.map(s => `<tr><td class="kb-keys">${s.keys.split(" ").map(k => `<kbd>${k}</kbd>`).join(" ")}</td><td class="kb-desc">${s.desc}</td></tr>`).join("")}
      </table>
      <p class="kb-foot">在输入框/文本编辑器里时快捷键不生效。</p>
    `;
    document.body.appendChild(dlg);
    dlg.querySelector(".kb-close").addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    return dlg;
  }

  let helpDlg = null;
  function showHelp() {
    if (!helpDlg) helpDlg = buildHelp();
    if (helpDlg.open) helpDlg.close(); else helpDlg.showModal();
  }

  const helpTrigger = document.querySelector(".kb-trigger");
  if (helpTrigger) helpTrigger.addEventListener("click", showHelp);

  function isTyping() {
    const a = document.activeElement;
    if (!a) return false;
    const tag = a.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || a.isContentEditable;
  }

  function navigateRelative(delta) {
    const m = location.pathname.match(/\/papers\/([^/]+)\//);
    if (!m) return false;
    const cur = m[1];
    const items = [...document.querySelectorAll("details ol li a")];
    if (!items.length) return false;
    const idx = items.findIndex(a => a.getAttribute("href").includes(`/papers/${cur}/`));
    if (idx < 0) return false;
    const next = items[idx + delta];
    if (next) { location.href = next.href; return true; }
    return false;
  }

  function toggleRead() {
    const btn = document.querySelector(".read-btn[data-slug]");
    if (!btn) return;
    const slug = btn.dataset.slug;
    if (slug && window.EAI_READ && typeof window.EAI_READ.toggle === "function") {
      window.EAI_READ.toggle(slug);
    } else {
      btn.click();
    }
  }

  function openSearch() {
    const trig = document.querySelector(".search-trigger");
    if (trig) trig.click();
  }

  let pending = null;
  let pendingTimeout = null;

  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openSearch();
      return;
    }

    if (isTyping()) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (pending === "g") {
      clearTimeout(pendingTimeout);
      pending = null;
      const map = {
        h: "/",
        u: "/guide/",
        p: "/papers/",
        t: "/topics/",
        l: "/timeline/",
        g: "/glossary/",
      };
      const dest = map[e.key.toLowerCase()];
      if (dest) {
        e.preventDefault();
        location.href = BASE + dest;
      }
      return;
    }

    if (e.key === "?") { e.preventDefault(); showHelp(); return; }
    if (e.key === "/") { e.preventDefault(); openSearch(); return; }
    if (e.key === "j") { if (navigateRelative(1)) e.preventDefault(); return; }
    if (e.key === "k") { if (navigateRelative(-1)) e.preventDefault(); return; }
    if (e.key === "m") { e.preventDefault(); toggleRead(); return; }
    if (e.key === "Escape") {
      if (helpDlg && helpDlg.open) helpDlg.close();
      return;
    }
    if (e.key === "g") {
      pending = "g";
      pendingTimeout = setTimeout(() => { pending = null; }, 800);
      return;
    }
  });
})();
