# 部署说明（GitHub Pages）

本站为纯静态站点，通过 `.github/workflows/deploy.yml` 自动构建并发布到 GitHub Pages。

## 1. 本地构建验证

推送前建议在本地完成单元测试、静态构建与链接/公式校验：

```bash
cd site
npm ci
npm run test:unit
SITE_BASE=/embodied-ai-reading-station npm run build
SITE_BASE=/embodied-ai-reading-station npm run check
```

> 若部署到根域名（自定义域名或 `<user>.github.io` 根站），构建时无需设置 `SITE_BASE`（默认为空字符串）。

## 2. 启用 GitHub Pages

1. 打开 GitHub 仓库的 **Settings → Pages**。
2. 在 **Build and deployment → Source** 中选择 **GitHub Actions**。
3. 推送到 `main` 分支后，`.github/workflows/deploy.yml` 会自动执行：
   - `npm ci`
   - `npm run test:unit`
   - `npm run build`（自动更新构建产物与 Pagefind 搜索索引）
   - `npm run check`（全量站内链接/图片可达性、KaTeX 公式分隔符闭合、数据接口一致性检查）
   - 上传产物并发布至 GitHub Pages。

## 3. 常见问题排查

- **子路径样式或脚本 404**：确认工作流或构建命令传入的 `SITE_BASE` 与仓库路径一致（例如 `/embodied-ai-reading-station`）。
- **论文提取图缺失**：检查对应 `papers/<slug>/images/` 下的图片是否已纳入版本库（`.gitignore` 排除了原始 `.pdf`，但保留提取后的图片与 `paper.md`）。
- **本地离线缓存未刷新**：本地调试过 Service Worker 时，可在浏览器 DevTools → Application → Service Workers 勾选 `Bypass for network` 或执行强制刷新。
