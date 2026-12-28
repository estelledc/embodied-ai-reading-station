# Embodied AI: Zero to One

> **中文具身智能技术学习站：22 章系统教程 + 200 篇论文精读笔记，覆盖 11 个核心技术方向。**

在线访问：<https://estelledc.github.io/embodied-ai-reading-station/>

---

## 这座学习站解决什么问题

具身智能（Embodied AI）研究的核心工程问题，是**让机器人在连续、有接触摩擦、部分可观测的真实物理世界里，把摄像头、毫米波雷达、麦克风与关节编码器的原始信号，实时转化为平滑、安全、可执行的控制指令**。

初学者直接扎进顶会论文往往卡在两处：一是跨领域前置断层（同时涉及多模态大模型、刚体位姿变换 $SE(3)$、扩散/流匹配生成模型、强化学习与物理仿真器）；二是孤立看单篇摘要，搞不清新模块到底修补了上一代方案的哪个物理失效点。

本站把内容组织成三层互相对照的结构：

1. **[22 章系统教程（Guide）](https://estelledc.github.io/embodied-ai-reading-station/guide/)**：按技术依赖展开——从刚体变换与视觉-语言对齐（CLIP / BLIP-2 / LLaVA），到高层任务规划（SayCan / Code-as-Policies）、端到端 VLA（RT-1 / RT-2 / OpenVLA）、连续动作生成（ACT / Diffusion Policy / $\pi_0$），再到世界模型、强化学习、Sim-to-Real、射频/声学非视觉感知与 MuJoCo / LeRobot 闭环实战。
2. **[11 个技术主题（Topics）](https://estelledc.github.io/embodied-ai-reading-station/topics/)**：每个主题页给出 3 篇入门论文（Primer）、年份演进分布，以及“奠基 → 经典 → 前沿”横向对比表。
3. **[200 篇论文笔记库（Papers）](https://estelledc.github.io/embodied-ai-reading-station/papers/)**：聚焦具体物理瓶颈、输入输出张量与架构细节、核心公式推导、实验基准条件与真实工程代价。

---

## 推荐阅读路线

- **想从头建立完整技术框架**：直接读 **[22 章系统教程](https://estelledc.github.io/embodied-ai-reading-station/guide/)**（VLA 核心速通线：`Ch01 → Ch03 → Ch08 → Ch09 → Ch10 → Ch11 → Ch12 → Ch13 → Ch22`）。
- **想按天推进代表性论文**：走 **[30+5 学习路径](https://estelledc.github.io/embodied-ai-reading-station/learn/path/)**（30 天核心含 25 篇主干论文 + 5 个复盘日，页内直接勾选保存本地进度；另附 5 天可选扩展覆盖 3D、世界模型、毫米波与空间声学）。
- **读论文卡在公式或术语**：查 **[公式与符号速查表（Math Primer）](https://estelledc.github.io/embodied-ai-reading-station/learn/math-primer/)** 与 **[术语字典（Glossary）](https://estelledc.github.io/embodied-ai-reading-station/glossary/)**。
- **想看跨论文脉络梳理**：读 **[Issues 专题横向综述](https://estelledc.github.io/embodied-ai-reading-station/issues/)** 或 **[演进时间线（Timeline）](https://estelledc.github.io/embodied-ai-reading-station/timeline/)**。

---

## 11 个技术主题

| 编号 | 主题 | 核心问题 | 入门 3 篇（Primer） |
|---|---|---|---|
| I | VLM Foundation | 图像像素如何与语言语义对齐到同一特征空间 | CLIP → BLIP-2 → LLaVA-1.5 |
| II | High-Level Planning | 如何约束 LLM 只输出当前物理环境可执行的子任务序列 | SayCan → Code-as-Policies → Inner Monologue |
| III | End-to-End VLA | 如何从多视角图像与自然语言指令端到端生成机器人动作 | RT-1 → RT-2 → OpenVLA |
| IV | Diffusion Policy | 如何用去噪扩散或流匹配建模多峰连续动作轨迹 | Diffusion Policy → 3D Diffusion Policy → $\pi_0$ |
| V | Imitation Learning | 如何低成本采集高质量人类演示并抑制行为克隆累积误差 | DAgger → ACT/ALOHA → UMI |
| VI | World Model | 如何在潜空间或视频空间预演“执行动作后下一帧会发生什么” | World Models → DreamerV3 → Genie |
| VII | Multimodal Ecology | 触觉、深度、音频、IMU 如何与视觉-语言主干联合表征 | ImageBind → OBELICS → AnyMAL |
| VIII | RF Perception | 如何利用毫米波雷达与 Wi-Fi 信号实现穿墙、抗烟雾空间感知 | RF-Pose → milliMap → PanoRadar |
| IX | Auditory & Acoustic | 机器人在混响与噪声环境中如何完成声源定位、分离与交互 | Whisper → AudioLM → Acoustic Swarms |
| X | Datasets & Benchmarks | 跨本体机器人轨迹如何统一格式与可复现评测 | Open X-Embodiment → DROID → LIBERO |
| XI | Simulation & Sim2Real | 如何利用 GPU 并行物理引擎加速训练并跨越真机动力学鸿沟 | Habitat → Isaac Gym → SIMPLER |

---

## 来源核对与公开数据导出

当前仓库收录 200 篇论文笔记：其中 46 篇在 `papers/<slug>/paper.md` 保留了本地全文解析文本与原论文提取图表，其余笔记通过 frontmatter `来源` 链接至 arXiv 或官方项目主页。站内导读由 AI 辅助整理并经脚本校验链接、图片与公式闭合，引用实验表格数字或公式细节时请对照原论文核实。

构建产物提供以下静态 JSON / CSV 导出：

```bash
curl https://estelledc.github.io/embodied-ai-reading-station/data/papers.json  # 全部 200 篇论文结构化元数据
curl https://estelledc.github.io/embodied-ai-reading-station/data/topics.json  # 11 个主题定义与入门 3 篇
curl https://estelledc.github.io/embodied-ai-reading-station/data/papers.csv   # CSV 表格导出
```

---

## 本地构建与校验

环境要求：Node.js 22+。

```bash
cd site
npm ci
npm run test:unit   # 运行单元测试
npm run build       # 生成静态站点至 site/dist/ 并构建 Pagefind 全文索引
npm run check       # 校验全量站内链接/图片可达性、KaTeX 公式闭合、来源引用与页面安全
npm run serve       # 启动本地预览 http://localhost:8080/
```

若部署在子路径（如 GitHub Pages 项目路径），可通过环境变量指定 `SITE_BASE`：

```bash
SITE_BASE=/embodied-ai-reading-station npm run build
SITE_BASE=/embodied-ai-reading-station npm run check
```

## 目录结构

```text
guide/              22 章具身智能系统教程（Markdown）
notes/              200 篇论文笔记（Markdown + YAML frontmatter）及 topics.json / glossary.json
papers/             本地解析论文文本与原论文提取插图
site/
  content/          30+5 学习路径、公式速查、先修课程、实战教程、综述、社区、FAQ 与 8 期专题综述
  scripts/          Node 静态站构建、链接重写、公式闭合校验与全量健康检查脚本
  src/              样式表、前端交互脚本（搜索、大纲、阅读进度、筛选、离线缓存）与配图
```

## 开源许可

- **站点构建与前端代码**：[MIT License](LICENSE)
- **原创教程与论文笔记文本**：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（转载请注明出处并标示修改）
- **引用的原论文文本与原始图表**：著作权归原论文作者或出版方所有
