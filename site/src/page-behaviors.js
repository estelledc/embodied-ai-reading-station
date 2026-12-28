// 404 fuzzy paper-slug suggestion helper.
(function () {
  "use strict";

  function siteBase() {
    const marker = document.querySelector(".search-container[data-base]");
    if (marker) return String(marker.getAttribute("data-base") || "").replace(/\/$/, "");
    const stylesheet = document.querySelector('link[rel="stylesheet"][href*="/styles.css"]');
    if (!stylesheet) return "";
    return String(stylesheet.getAttribute("href") || "").replace(/\/styles\.css(?:\?.*)?$/, "");
  }

  function route(base, pathname) {
    const p = pathname.startsWith("/") ? pathname : `/${pathname}`;
    return `${base}${p}` || "/";
  }

  function initNotFound(base) {
    let p = location.pathname;
    if (base && p.startsWith(`${base}/`)) p = p.slice(base.length);
    let segment = p.replace(/\/$/, "").split("/").filter(Boolean).pop() || "";
    try { segment = decodeURIComponent(segment); } catch {}
    if (!segment || segment === "404") return;

    const query = segment.replace(/[-_]/g, " ").toLowerCase();
    const endpoint = route(base, "/data/papers.json");

    fetch(endpoint)
      .then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then(papers => {
        if (!Array.isArray(papers)) return;
        const scored = papers.map(paper => {
          const slug = String(paper.slug || "");
          const haystack = `${String(paper.title || "")} ${slug}`.toLowerCase();
          let score = 0;
          for (const word of query.split(/\s+/)) {
            if (word && haystack.includes(word)) score += word.length;
          }
          if (slug === segment) score += 100;
          else if (slug.includes(segment) || segment.includes(slug)) score += 50;
          return { paper, score };
        }).filter(item => item.score > 0).sort((a, b) => b.score - a.score).slice(0, 5);
        if (scored.length === 0) return;

        const aside = document.getElementById("eai-404-suggest");
        const list = document.getElementById("eai-404-list");
        if (!aside || !list) return;
        list.replaceChildren();
        for (const { paper } of scored) {
          const item = document.createElement("li");
          item.className = "not-found-suggestion-item";
          const link = document.createElement("a");
          link.className = "not-found-suggestion-link";
          link.href = route(base, `/papers/${encodeURIComponent(paper.slug)}/`);
          link.textContent = String(paper.title || "");
          const meta = document.createElement("span");
          meta.className = "not-found-suggestion-meta";
          meta.textContent = `${String(paper.topicLabel || paper.topic || "")} · ${String(paper.year || "")}`;
          item.append(link, meta);
          list.append(item);
        }
        aside.hidden = false;
      })
      .catch(() => {});
  }

  function init() {
    const root = document.querySelector('[data-eai-page-behavior="not-found"]');
    if (!root) return;
    initNotFound(siteBase());
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
