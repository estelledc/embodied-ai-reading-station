# 部署说明（GitHub Pages）

本站为纯静态站点，通过 `.github/workflows/deploy.yml` 自动构建并发布到 GitHub Pages。

## 1. 本地构建验证

推送前在本地运行单元测试、静态构建与健康检查：

```bash
cd site
npm ci
npm run test:unit
SITE_BASE=/embodied-ai-reading-station npm run build
SITE_BASE=/embodied-ai-reading-station npm run check
```

> 部署到根域名（自定义域名或 `<user>.github.io` 根站）时无需设置 `SITE_BASE`（默认为空字符串）。

## 2. 启用 GitHub Pages

1. 打开 GitHub 仓库的 **Settings → Pages**。
2. 在 **Build and deployment → Source** 中选择 **GitHub Actions**。
3. 推送到 `main` 分支后，`.github/workflows/deploy.yml` 自动执行 `npm ci` → `npm run build` → `npm run test:unit` → `npm run check` → 部署 `site/dist`。

## 3. 常见问题排查

- **子路径样式或脚本 404**：确认构建环境变量 `SITE_BASE` 与仓库路径一致（如 `/embodied-ai-reading-station`）。
- **论文原图缺失**：确认对应 `papers/<slug>/images/` 已纳入版本库（`.gitignore` 仅忽略原始 `.pdf` 与 `bundle.zip`）。
- **本地离线缓存未刷新**：在浏览器 DevTools → Application → Service Workers 勾选 `Bypass for network` 或强制刷新。
