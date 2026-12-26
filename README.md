# Embodied AI: Zero to One

> **中文具身智能技术学习站：22 章系统教程 + 202 篇论文精读笔记，覆盖 11 个核心技术方向。**

在线访问：<https://estelledc.github.io/embodied-ai-reading-station/>

---

## 这座学习站解决什么问题

具身智能（Embodied AI）研究的核心工程问题，是**让机器人在连续、有接触摩擦、部分可观测的真实物理世界里，把摄像头、毫米波雷达、麦克风与关节编码器的原始信号，实时转化为平滑、安全、可执行的控制指令**。

初学者直接扎进顶会论文往往会卡在两处：一是跨领域前置概念断层（同时涉及多模态大模型、刚体位姿变换 $SE(3)$、扩散/流匹配生成模型、强化学习与物理仿真器）；二是孤立看单篇摘要，搞不清新模块到底修补了上一代方案的哪个物理失效点。

本站把内容拆成三层互相对照的结构：

1. **[22 章系统教程（Guide）](https://estelledc.github.io/embodied-ai-reading-station/guide/)**：按技术依赖顺序展开——从刚体变换与视觉-语言对齐（CLIP / BLIP-2 / LLaVA），到高层任务规划（SayCan / Code-as-Policies）、端到端 VLA（RT-1 / RT-2 / OpenVLA）、连续动作生成（ACT / Diffusion Policy / $\pi_0$），再到世界模型、强化学习、Sim-to-Real、射频/声学非视觉感知与 LeRobot 动手实验。
2. **[11 个技术主题与方法对比（Topics & Compare）](https://estelledc.github.io/embodied-ai-reading-station/topics/)**：每个主题按“奠基工作 → 核心经典 → 前沿演进”排列，先给 3 篇必读入门论文（Primer），并支持同主题横向对照。
3. **[202 篇论文笔记库（Papers）](https://estelledc.github.io/embodied-ai-reading-station/papers/)**：聚焦具体物理瓶颈、输入输出张量与架构细节、核心公式推导、实验基准条件与真实工程代价。

---

## 推荐阅读路线

- **想从头建立完整技术框架**：直接读 **[22 章系统教程](https://estelledc.github.io/embodied-ai-reading-station/guide/)**（其中 VLA 核心速通线为 `Ch01 → Ch03 → Ch08 → Ch09 → Ch10 → Ch11 → Ch12 → Ch13 → Ch22`）。
- **想按天推进代表性论文**：走 **[30+5 学习路径](https://estelledc.github.io/embodied-ai-reading-station/learn/path/)**（30 天核心学习含 25 篇主干论文 + 5 个复盘日，另附 5 天可选扩展覆盖 3D、世界模型、毫米波与空间声学），可在 **[Syllabus](https://estelledc.github.io/embodied-ai-reading-station/syllabus/)** 勾选保存本地进度。
- **读论文卡在公式或术语**：查 **[数学与公式速查（Math Primer）](https://estelledc.github.io/embodied-ai-reading-station/learn/math-primer/)** 与 **[术语字典（Glossary）](https://estelledc.github.io/embodied-ai-reading-station/glossary/)**。
- **想看跨论文脉络梳理**：读 **[Issues 专题横向综述](https://estelledc.github.io/embodied-ai-reading-station/issues/)** 或 **[5 套细分阅读包](https://estelledc.github.io/embodied-ai-reading-station/lists/)**。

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

## 来源核对与公开数据接口

当前仓库收录 202 篇论文笔记：其中 46 篇在 `papers/<slug>/paper.md` 保留了本地全文解析文本与原论文提取图表，其余笔记链接至 arXiv 或官方项目主页，所有笔记与本地源文件的 SHA-256 校验值统一记录在 `papers/provenance.json`。站内导读由 AI 辅助整理，引用实验表格数字或公式细节时请对照原论文核实。

构建产物提供以下公开静态 JSON / CSV 接口：

```bash
curl https://estelledc.github.io/embodied-ai-reading-station/data/v2/index.json       # Data API v2 入口与许可说明
curl https://estelledc.github.io/embodied-ai-reading-station/data/v2/papers.json      # 全部论文结构化元数据
curl https://estelledc.github.io/embodied-ai-reading-station/data/v2/provenance.json  # 文件路径与 SHA-256 校验清单
curl https://estelledc.github.io/embodied-ai-reading-station/data/papers.csv          # CSV 表格导出
curl https://estelledc.github.io/embodied-ai-reading-station/data/topics.json         # 11 个主题定义
curl https://estelledc.github.io/embodied-ai-reading-station/data/tags.json           # 标签频次与共现矩阵
```

---

## 本地构建与校验

环境要求：Node.js 22+。

```bash
cd site
npm ci
npm run test:unit   # 运行单元测试
npm run build       # 生成静态站点至 site/dist/ 并构建 Pagefind 全文索引
npm run check       # 校验站内全量链接/图片可达性、KaTeX 公式闭合、来源哈希与资源安全策略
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
notes/              202 篇论文笔记（Markdown + YAML frontmatter）及 topics.json / glossary.json
papers/             本地解析论文文本、提取插图与 provenance.json 哈希清单
deck/               LLaVA 视觉指令微调专题演示讲义
site/
  content/          学习路径、数学速查、FAQ、开源实战指南与 8 期专题横向综述
  scripts/          Node 静态站构建、链接重写、公式闭合检查与健康检查脚本
  src/              样式表、前端交互脚本（搜索、阅读进度、关系图、离线缓存）与配图
```

## 开源许可

- **站点构建与前端代码**：[MIT License](LICENSE)
- **原创教程与论文笔记文本**：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（转载请注明出处并标示修改）
- **引用的原论文文本与原始图表**：著作权归原论文作者或出版方所有
