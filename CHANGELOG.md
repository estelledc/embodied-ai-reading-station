# Changelog

## [2.0.0]

- **路由与功能瘦身**：收敛 22 个重叠视图为简洁的读者主线（`/`、`/guide/`、`/papers/`、`/topics/`、`/learn/`、`/issues/`、`/glossary/`、`/timeline/`、`/about/`）；将 30 天勾选进度直接合入 `/learn/path/`，将同主题横向对比表合入 `/topics/<id>/`；移除废弃的个人汇报 `deck/` 与冗余视图（`/quality/`、`/syllabus/`、`/cheatsheet/`、`/compare/`、`/lists/`、`/eras/`、`/random/`、`/next/`、`/discover/`、`/contributors/`、`/venues/`、`/stats/`、`/heatmap/`、`/tags/`、`/graph/`、`/changelog/`、`/site-map/`）。
- **笔记与资产去重**：移除与 `3d-diffusion-policy` 重复的 `notes/dp3.md` 及跨站重复的自动驾驶世界模型 `notes/gaia-1.md`（共 200 篇独立具身智能论文笔记，修复 5 组重复编号与综述错链）；清理 70+ MB 装饰性 AI 配图与重复回退拷贝，精简 `site/src/images/` 至 17 MB；清理重复资产生成脚本、未落地的 CSP 报告脚本与双版本 Data API，统一输出 `/data/{papers,topics}.json` 与 `/data/papers.csv`；移除未使用的 `d3` 依赖及前端死代码。
- **内容去重**：移除冗余的 `site/content/related-papers.md`，将 `prerequisites.md` 与 `math-primer.md` 精简为与 `Guide Ch03` 互补的工程工具栈与单页公式速查卡。

## [1.2.0] - 2026-07

- 完成全站 22 章系统教程与论文精读笔记的直白化重写与公式/链接/对比度修复，移除字数与模板八股门禁，自托管字体与 KaTeX 资源，支持本地进度 JSON 备份与恢复。

## [1.0.0] - 2026-07

- 首个正式版本：上线系统教程、11 个技术主题、论文笔记库与 Pagefind 全文检索。
