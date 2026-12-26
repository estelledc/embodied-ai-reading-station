# 具身智能系统教程（Guide）

本教程围绕**“如何让视觉-语言模型走出屏幕，在物理约束下驱动真实机器人闭环干活”**这一核心问题展开，结合站内 **202 篇论文精读与导读笔记（覆盖 11 个技术主题）**，从底层几何与控制约束讲到前沿 VLA、扩散/流匹配策略、世界模型与多感官感知。

---

## 一、这门教程解决什么问题、怎么排布？

纯屏幕里的多模态大模型（LLM/VLM）只处理静态图文 token，算错一个词可以退格重来；一旦接入真实机械臂或移动底盘，系统立刻撞上四道物理硬墙：**部分可观测（相机被机械手自身遮挡、看不见摩擦系数与质量分布）**、**非平稳接触动力学（刚体碰撞与柔性形变不可回滚）**、**频率鸿沟（大模型推理 3–10 Hz vs 底层伺服控制 200–1000 Hz）**，以及**闭环复合误差（微小动作偏差随时间步呈二次方累积雪崩）**。

全部 22 章按技术依赖拆成六大部分：

| 部分 | 章节范围 | 解决的核心工程问题 |
|------|----------|-------------------|
| **Part 1: 导读总纲与数学底盘** | Ch01–Ch03 | 具身系统比纯软件 AI 多出哪些量化物理约束？按不同目标该怎么选读？刚体变换 $SE(3)$、相机投影、四类策略损失与 MDP 怎么手算？ |
| **Part 2: 全景架构与审稿读法** | Ch04–Ch07 | 11 大技术模块在全栈系统里怎样咬合？模块化流水线与端到端策略接口差在哪？2021–2026 技术演进卡过哪些关？怎么核查具身论文的实验水分？ |
| **Part 3: 核心主线精读** | Ch08–Ch14 | 如何从图文对齐（CLIP → BLIP-2/LLaVA）走向高层规划（SayCan/CaP）、离散/多感官端到端 VLA（RT-2/OpenVLA/VLAS/MLA），再用扩散/流匹配（Diffusion Policy/$\pi_0$）与模仿学习（DAgger/ALOHA/UMI）输出高频平滑轨迹？ |
| **Part 4: 训练与部署基建** | Ch15–Ch17 | 世界模型（Dreamer/Genie/Cosmos Policy）如何在潜空间预演未来？强化学习（PPO/SAC）与高并行物理仿真如何跨越 Sim-to-Real 物理鸿沟？ |
| **Part 5: 感知模态扩展** | Ch18–Ch20 | 当单目 RGB 在接触、遮挡、浓烟、黑暗或强噪下失效时，如何引入 3D/触觉融合（ImageBind/3DShape2VecSet）、毫米波/WiFi 射频感知（RF-SLAM/mmCLIP）与主动声学阵列（Whisper/Proactive Hearing/Acoustic Swarms）？ |
| **Part 6: 数据基建与闭环实战** | Ch21–Ch22 | 跨构型大规模数据集（OXE/DROID/LIBERO）有哪些坐标系与评测陷阱？如何从零跑通 MuJoCo 仿真闭环、采集轨迹并微调部署 VLA / Diffusion Policy？ |

---

## 二、三条问题驱动选读路线

无需从第 1 章机械读到第 22 章，直接按你当前要攻克的问题切入（详细节点与自检标准见 [Ch02: 阅读路线图](ch02-reading-paths.md)）：

1. **路线 ①：快速打通 VLM → VLA → 闭环控制主干**
   `Ch01` → `Ch03` → `Ch05` → `Ch08` → `Ch09` → `Ch10` → `Ch11` → `Ch12` → `Ch13` → `Ch22`
   *适合想在最短时间内摸透“图像 + 自然语言如何一步步变成高频电机控制量”的读者。*
2. **路线 ②：按 11 大技术模块定向攻关**
   先读 `Ch01` + `Ch04`（全栈数据流）+ `Ch06`（演进脉络）+ `Ch07`（实验核查法），再直接跳入对应专题章（如世界模型 `Ch15`、射频感知 `Ch19`、听觉智能 `Ch20`）。
3. **路线 ③：聚焦真机模仿学习与扩散策略实战**
   `Ch03`（坐标系与标定）→ `Ch14`（遥操作与动作分块）→ `Ch13`（扩散与流匹配策略）→ `Ch17`（仿真迁移）→ `Ch21`（数据格式与基准）→ `Ch22`（MuJoCo 闭环与 VLA 微调排错）。

---

## 三、22 章完整目录

### Part 1: 导读总纲与数学底盘

- [Ch01: 为什么需要具身智能——从离身大模型到物理闭环系统](ch01-why-embodied-ai.md)
- [Ch02: 阅读路线图——按技术问题定制的三条选读路径](ch02-reading-paths.md)
- [Ch03: 数学与系统前置底盘——刚体变换、相机投影、损失函数与马尔可夫决策](ch03-prerequisites.md)

### Part 2: 全景架构与审稿读法

- [Ch04: 11 个主题全景图——具身智能全栈分层与数据流](ch04-landscape.md)
- [Ch05: 两条技术路线——模块化流水线 vs 端到端策略](ch05-two-paradigms.md)
- [Ch06: 具身 AI 技术演进线（2021–2026）——每一代卡在哪里、改了什么、留下什么坑](ch06-timeline.md)
- [Ch07: 如何精读与审视具身智能论文——结构拆解与实验核查清单](ch07-how-to-read-papers.md)

### Part 3: 核心主线精读（VLM → 规划 → VLA → 扩散与模仿）

- [Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](ch08-clip.md)
- [Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](ch09-blip2-llava.md)
- [Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue](ch10-planning.md)
- [Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](ch11-rt1-rt2.md)
- [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](ch12-openvla-vlas-mla.md)
- [Ch13: 扩散策略——Diffusion Policy / 3D-DP / π0，像擦噪声一样擦出动作](ch13-diffusion-policy.md)
- [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI，你做给它看](ch14-imitation-learning.md)

### Part 4: 训练与部署基建

- [Ch15: 世界模型——World Models / Dreamer / Genie / Cosmos Policy](ch15-world-models.md)
- [Ch16: 强化学习基础——PPO / SAC / Reward Shaping](ch16-rl-basics.md)
- [Ch17: Sim-to-Real——仿真训练与真机部署](ch17-sim-to-real.md)

### Part 5: 感知模态扩展

- [Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet](ch18-multimodal.md)
- [Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP](ch19-rf-perception.md)
- [Ch20: 听觉智能——Whisper / AudioLM / Proactive Hearing / NeuralAids / Acoustic Swarms](ch20-auditory.md)

### Part 6: 数据基建与闭环实战

- [Ch21: 数据集全景——Open X-Embodiment / DROID / BridgeData V2 / LIBERO](ch21-datasets.md)
- [Ch22: 具身操作实战指南——从 MuJoCo 仿真闭环到 VLA 微调与评测](ch22-task-guide.md)

---

## 四、站内配套资料索引

教程章节与站内论文库双向关联（每章底部自动挂载涉及的代表论文卡片），阅读时可随时交叉核对：

- [202 篇论文笔记库](../notes/)：按 11 个主题收录的方法拆解、核心实验数字与局限边界分析
- [11 个主题元数据与入门三连](../notes/topics.json)：各方向的奠基作、经典作与前沿代表作索引
- [具身智能术语词典](../notes/glossary.json)：常见感知、学习、控制与硬件术语速查
- [本地论文原文快照](../papers/)：核心精读论文的 Markdown 解析全文与原图资产
