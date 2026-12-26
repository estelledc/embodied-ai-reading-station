---
title: "PaLM-E: An Embodied Multimodal Language Model"
slug: palm-e
topic: planning
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: papers/palm-e/paper.md
venue: ICML
year: 2023
era: founder
num: 78
generated_at: 2026-06-25
---

# PaLM-E: An Embodied Multimodal Language Model

## 核心贡献（TL;DR）

PaLM-E（Google Robotics & TU Berlin，ICML 2023）提出**具身多模态句子（Multimodal Sentences）**机制，将 RGB 图像（ViT-4B / ViT-22B）、连续机器人状态估计向量与无监督三维物体槽表征（**OSRT**）全部投影为与大语言模型词嵌入同维度的连续向量，动态穿插在文本序列的任意位置送入 **PaLM（最高扩展至 540B PaLM + 22B ViT = 562B 参数）** 端到端训练。它首次在真实与仿真多机器人平台上证明了两项奠基结论：(1) **互联网图文数据向机器人规划的强正向迁移**——混入 91.1% 通用视觉-语言数据可使稀缺样本下的 TAMP 机械臂规划成功率从 **30.6% 翻倍跃升至 74.1%**（配合 OSRT 3D 物体槽进一步达 **82.5%**）；(2) **模型规模越大，多模态微调引发的语言灾难性遗忘越轻**（NLG 性能退化从 12B 的 **87.3%** 骤降至 562B 的 **3.9%**）。

---

## 场景与核心痛点

当人类对厨房里的移动操作机器人下令“我把饮料洒了，帮我拿东西擦一下”或让桌面机械臂解一道多步积木堆叠谜题“要想抓到底下被压住的蓝方块，先该挪开谁？”时，决策大脑必须把**开放世界常识**与**现场精细物理几何状态**结合起来做多步闭环规划。

在 PaLM-E（2023 年 3 月）之前，主流具身智能方案卡在三道鸿沟上（原文 §1–§2）：

1. **模块化 LLM 规划器是“睁眼瞎”**：以 [SayCan](/papers/saycan/) 和 [Code as Policies](/papers/code-as-policies/) 为代表的方案把纯文本 LLM 关在黑盒里——LLM 本身看不见相机画面，只能靠外部独立的价值函数（Affordance Model）或检测器转换成文字菜单。一旦任务成败取决于精细空间几何关系（如多块同色积木的遮挡顺序、桌面推块避障角度），纯文本接口丢失的几何信息让 SayCan 即使开了先知（Oracle）可供性函数也几乎无法求解（TAMP 成功率仅 33%–38%，Language-Table 直接 0.0%）。
2. **现成通用 VLM 零样本不懂物理操作约束**：当时最强的通用视觉语言模型 PaLI（17B）虽精通 VQA 与看图写话，但未见过物理交互因果，论文实测其在机器人规划与具身空间问答上得分为 **0.0%**（原文 Table 1 & Table 2）。
3. **多任务通才模型缺乏跨模态正迁移，且真机数据极度昂贵**：DeepMind 早前的 Gato 虽然把游戏、对话与机械臂塞进同一套 Transformer，却未能证明“学通用图文能帮真机少样本操作涨分”；而真机遥操作数据只有几百到几千条，单独拿来微调大模型极易过拟合且会彻底毁掉 LLM 原有的语言推理能力。

---

## 方法拆解

### 1. 连续多模态句子注入公式与前缀交叉熵目标（§3，Eq. 1–3）

PaLM-E 基于自回归 Decoder-only 语言模型 **PaLM**（词表大小 $|\mathcal{W}| = 256{,}000$，三档底座 8B / 62B / 540B 的词嵌入空间 $\mathcal{X} \subset \mathbb{R}^{k}$ 维度分别为 $k = 4096$ / $8192$ / $18{,}432$）。不同于 [Flamingo](/papers/flamingo/) 用旁路交叉注意力在固定层读取图像，PaLM-E **跳过离散视觉分词，直接将连续传感器观测映射为 $\mathbb{R}^{k}$ 中的向量序列，动态替换文本中的占位符**：

```
多模态句子输入前缀 x_(1:n):
  "Human: 帮我从抽屉拿米饼. Robot: 1. 走向抽屉 2. 打开顶层抽屉. 我看到" <img_1> "当前状态" <state>
       │                                                               │                │
       ▼ 词嵌入查表 γ(w_i)                                              ▼ φ_ViT(I_1)     ▼ φ_state(s)
   [∈ R^k] ... [∈ R^k]                                           [256 × R^k]       [m × R^k]
       └──────────────────────────────┬────────────────────────────────┴────────────────┘
                                      ▼ 按文本出现位置原位拼接 (直接复用 PaLM 原生位置编码!)
                    统一连续嵌入序列 x_(1:n) ∈ R^(n × k)
                                      │
                                      ▼
                    [PaLM Decoder (8B / 62B / 540B, 因果自注意力)]
                      (仅在非前缀纯文本目标 token w_(n+1:L) 上算交叉熵损失)
                                      │
                                      ▼ 输出 ~1 Hz 高层文本子目标 / 可供性判断 / 失败检测
                     "3. Pick the green rice chip bag from the drawer."
                                      │
                                      ▼ 作为语言条件输入底层高频控制器
                    [底层技能策略: RT-1 / 桌面推块策略 (5 Hz)] ──► 7-DoF 电机动作 ──► 新观测闭环回灌
```

设第 $j$ 个连续传感器观测 $O _{j} \in \mathcal{O} _{j}$ 经模态专属编码器与投影头 $\phi _{j}: \mathcal{O} _{j} \to \mathcal{X}^{q _{j}}$ 映射为 $q _{j}$ 个 $k$ 维向量。前缀序列中任意第 $i$ 个位置的输入嵌入 $\mathbf{x} _{i} \in \mathbb{R}^{k}$ 由原文 **式 (3)** 统一定义：

$$\mathbf{x} _{i} = \begin{cases} \gamma(w _{i}) \in \mathbb{R}^{k}, & \text{若位置 } i \text{ 为普通文本词元 } w _{i} \in \mathcal{W} \cr \phi _{j}(O _{j}) _{i} \in \mathbb{R}^{k}, & \text{若位置 } i \text{ 属于第 } j \text{ 个连续传感器观测 } O _{j} \end{cases}$$

给定由多模态句子构成的长度为 $n$ 的条件前缀 $\mathbf{x} _{1:n}$，模型仅自回归生成纯文本目标序列 $w _{n+1:L}$（可以是下一步机器人技能指令、可供性 `Yes/No` 回答或普通 VQA 答案）。训练损失**严格屏蔽前缀中的视觉/状态向量，仅在非前缀目标文本词元上求平均交叉熵**（原文 §3 Eq. 2 & §5）：

$$\mathcal{L}(\theta) = -\frac{1}{L - n} \sum _{\ell = n+1}^{L} \log p _{\text{LM}}\big(w _{\ell} \mid \mathbf{x} _{1:n},\; w _{n+1:\ell-1}\big)$$

- **为什么“动态位置自由”比固定位置强？** 因为观测向量直接占用了自注意力序列中的因果时间步，机器人可以把不同时刻拍下的画面按行动顺序写成 `步骤1 → 我看到 <img_1> → 步骤2 → 我看到 <img_2>`；这也让**仅在单图数据上训练的 PaLM-E-562B 天然涌现出零样本多图跨帧对比能力**（原文 Figure 2）。

### 2. 三类具身传感器编码器与 OSRT 三维物体槽（§4）

论文系统对比了从低维状态、二维像素网格到三维物体中心（Object-Centric）的三类编码器 $\phi _{j}$：

1. **连续状态估计编码器（State Vector MLP）**：将仿真或状态估计器输出的物体位姿、尺寸、颜色拼接向量 $\mathbf{s} \in \mathbb{R}^{S}$ 经多层感知机 $\phi _{\text{state}}(\mathbf{s})$ 直接投射进 $\mathbb{R}^{k}$。
2. **二维视觉编码器（ViT-4B / ViT-22B + 仿射投影）**：将单张 RGB 图像 $\mathbf{I} \in \mathbb{R}^{224 \times 224 \times 3}$ 送入预训练的 **ViT-4B**（来自 PaLI）或 **ViT-22B**，提取 $m = 256$ 个二维网格特征 $\tilde{\mathbf{x}} _{1:256} = \tilde{\phi} _{\text{ViT}}(\mathbf{I}) \in \mathbb{R}^{256 \times \tilde{k}}$，再经可学习仿射线性变换 $\psi$ 对齐至词向量维度：
   $$\mathbf{x} _{i} = \psi\big(\tilde{\phi} _{\text{ViT}}(\mathbf{I}) _{i}\big) = \mathbf{W}\tilde{\mathbf{x}} _{i} + \mathbf{b} \in \mathbb{R}^{k}, \quad i = 1, \dots, 256$$
   由此组合成三档主力模型：**PaLM-E-12B**（8B PaLM + 4B ViT）、**PaLM-E-84B**（62B PaLM + 22B ViT）与旗舰 **PaLM-E-562B**（540B PaLM + 22B ViT）。
3. **三维感知物体中心编码器 OSRT（Object Scene Representation Transformer）与实体指代**：
   - 标准 ViT 输出的是扁平的 $16 \times 16$ 静态像素网格，缺乏物理世界天然的“独立刚体实例”边界。OSRT 接收同一场景的 $v$ 张多视角图像 $\mathbf{I} _{1:v}$，在**无需真实分割掩码标注（Unsupervised Object Discovery）**的前提下，通过新视角渲染合成自监督任务，利用 Slot Attention 将三维场景自动解耦为 $J$ 个自带 3D 几何位姿信息的**物体槽（Object Slots）** $\mathbf{o} _{j} = \bar{\phi} _{\text{OSRT}}(\mathbf{I} _{1:v}) _{j} \in \mathbb{R}^{\bar{k}}$，再由 MLP $\psi: \mathbb{R}^{\bar{k}} \to \mathbb{R}^{m \times k}$ 将每个物体槽映射为 $m$ 个连续词元：
     $$\mathbf{x} _{1:m}^{(j)} = \psi\big(\bar{\phi} _{\text{OSRT}}(\mathbf{I} _{1:v}) _{j}\big) \in \mathbb{R}^{m \times k}$$
   - **实体指代标记（Entity Referrals）**：当桌面上有多块颜色完全相同的积木时，自然语言无法靠“抓红色那块”唯一区分。PaLM-E 在输入提示中显式绑定槽位：`Object 1 is <obj_1>. ... Object j is <obj_j>.`，使 LLM 在生成的规划文本中直接输出特殊标记 `First grasp obj_3 and place it on obj_1` 交由底层运动规划器无歧义执行。

- **最小算例（562B 旗舰闭环推理的张量维度与双频控制账本）**：
  - 在真机桌面推块（Language-Table）与厨房移动操作（对接 [RT-1](/papers/rt-1/)）闭环中，假设当前多模态历史包含 $2$ 张 $224 \times 224$ 现场照片与 $48$ 个历史文本词元：在 **PaLM-E-562B**（$k = 18{,}432$）中，$2$ 张图经 ViT-22B 产生 $2 \times 256 = 512$ 个连续视觉向量，拼成总长 $n = 512 + 48 = 560$ 的混合输入张量 $\mathbf{X} _{\text{prefix}} \in \mathbb{R}^{560 \times 18432}$（仅这一条输入前缀嵌入在 BF16 下就重达 $560 \times 18{,}432 \times 2 \approx 20.6\text{ MB}$）。
  - 由于 562B 模型单次自回归生成子目标耗时约 1 秒，系统采用**异步双频分层控制**：PaLM-E 以 **1 Hz** 频率看新图、检测上一步是否失败（或被人为抢走积木）并刷新自然语言子目标，底层轻量策略（RT-1 或推块网络）则以 **5 Hz** 频率将子目标实时闭环转化为连续末端动作（原文 §6.3）。

---

## 关键实验与消融

PaLM-E 的“全量混合训练集（Full Mixture）”由 **91.1% 互联网通用视觉-语言数据**（WebLI 52.4%、VQ²A、CC3M、COCO、纯文本等）与仅 **8.9% 具身机器人数据**（厨房移动操作、Language-Table、TAMP）共同构成。

### 1. TAMP 多步积木规划：少样本正向迁移与 OSRT 3D 优势（原文 Table 1 & Figure 4）

在仅使用 **1% TAMP 训练数据（每个规划任务仅 320 条样本）** 的严苛少样本设定下，对比不同传感器表征与数据配方的规划成功率（%）：

| 方法 / 输入编码器设定 | 冻结/微调 LLM | 训练数据来源 | 具身 VQA ($q _{2}$ 水平 / $q _{3}$ 垂直关系) | 规划任务 $p _{1}$ (%) | 规划任务 $p _{2}$ (%) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| SayCan（配先知 Oracle 可供性） | 冻结 PaLM | — | — / — | 38.7 | 33.3 |
| PaLI-17B（通用 VLM 零样本） | — | 纯网络图文 | 0.0 / 0.0 | — | — |
| PaLM-E + State（真实状态向量, 无预训练 LLM） | 从头训 | 仅 TAMP 1% | 89.8 / 90.3 | 45.0 | 46.1 |
| PaLM-E + State（真实状态向量, 预训练 LLM） | 冻结 | 仅 TAMP 1% | 96.3 / 95.1 | 55.9 | 49.7 |
| PaLM-E + ViT-4B（单机器人孤立训练） | 冻结 | **仅 TAMP 1%** | 45.9 / 78.4 | **30.6** | **32.9** |
| **PaLM-E + ViT-4B（跨模态全量混训）** | 冻结 | **Full Mixture (91% VLM)** | **70.7 / 93.4** | **74.1 (+43.5)** | **74.6 (+41.7)** |
| **PaLM-E + OSRT（3D 物体槽 + 实体指代）** | 冻结 | 仅 TAMP 1% | **98.2 / 100.0** | **82.5** | **76.2** |
| **PaLM-E-12B + ViT-4B（解冻 LLM 全量混训，Fig. 4）** | **全量微调** | **Full Mixture** | — | **两任务均分 94.9%** (vs 单机器人微调 48.6%) |

- **两条硬核实验铁证**：
  1. **互联网 VLM 数据的跨界正迁移**：同样是 320 条 TAMP 样本和 ViT-4B，单训机器人数据成功率仅 **30.6%**；混入 91.1% 看似无关的网络图文与其它机器人数据后，成功率**暴涨至 74.1%（解冻 LLM 后更是冲到 94.9%）**！
  2. **少样本下 3D 物体中心表征碾压 2D 网格**：不借助任何外部网络图文数据，单靠 OSRT 的三维物体槽解耦就把 1% 样本规划成功率推到了 **82.5%**（是同条件 ViT-4B 30.6% 的 **2.7 倍**）。

### 2. 桌面推块、真机厨房可供性、通用 VQA 与抗遗忘缩放律（Table 2, 4, 5 & Figure 6）

| 评测维度 | 具体指标 | 基线对比（SayCan / PaLI / 专用模型） | **PaLM-E 实测成绩** | 核心结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Language-Table 推块** (Table 2) | Task 1 / 2 / 3 成功率 (40/40/80 demos) | SayCan **0.0%**；12B 单训 `50.0 / 2.5 / 28.3` | 12B 混训 `80.0 / 58.8 / 56.3`；**84B `90.0 / 53.8 / 64.4`** | 少样本推块中混合训练将 Task 2 从 2.5% 拉升至 58.8% |
| **真机厨房移动操作** (Table 4) | 失败检测 F1 / 可供性预测 F1 | PaLI `0.73 / 0.62`；QT-OPT 可供性 `0.63` | **12B 混训：失败检测 `0.91` / 可供性 `0.91`** | 单一大模型内生判断“能不能做、做没做成”，替代外部独立小分类器 |
| **通用视觉问答** (Table 5) | OK-VQA (val) / VQAv2 (test-dev) | 专项微调 PaLI `64.5 / 84.3`；Flamingo 32-shot `57.8 / —` | **562B 单一通才权重：OK-VQA `66.1` (新 SOTA) / VQAv2 `80.0`** | 学会开机器人的同时，不经任务微调刷新外部知识视觉问答最高分 |
| **语言遗忘率缩放律** (Figure 6) | 21 个 NLG 纯语言基准相对退化率 | 冻结 LLM 退化 `0%`（但部分机器人规划受限） | 全参微调：**12B 退化 `-87.3%` $\to$ 84B `-61.6%` $\to$ 562B 仅 `-3.9%`** | **参数容量抵消灾难性遗忘**：小模型微调必崩语言，五千亿级可无损双修 |

---

## 失效边界与工程代价

1. **562B 闭源巨无霸的算力门槛与 ~1 Hz 高层规划延迟**：562B 参数在 BF16 下仅模型权重就高达 **1.12 TB**，必须依赖 Google TPU 集群运行，完全无法部署到移动机器人本地机载电脑；且 1 Hz 的文本生成速度决定了它**只能做慢速高层任务分解（Task Planning）**，遇到高速动态障碍物或滑脱瞬间的毫秒级力控反射完全指望不上。
2. **“只动嘴不动手”的底层技能瓶颈**：PaLM-E 输出的是自然语言字符串（如 `Pick up the sponge`），真正驱动 7-DoF 关节运动全靠预先训好的底层策略（如 [RT-1](/papers/rt-1/)）。一旦遇到底层技能库没学过的精细接触动作（如拧开紧瓶盖、柔性布料折叠），高层语言计划写得再完美也会卡死在执行层——这一割裂直接促使同一批核心作者在 4 个月后推出 **[RT-2](/papers/rt-2/)**，把末端连续动作直接离散化为语言词表 token 端到端吐出。
3. **OSRT 的多视角仿真假设难以迁入开放真机**：虽然 OSRT 在仿真 TAMP 上表现惊艳，但它依赖同场景已知相机位姿的多视角图像做新视角渲染自监督训练，面对杂乱未知的真实家庭厨房，主力模型仍不得不退回 2D 的 ViT-4B / ViT-22B 靠海量数据硬扛。
4. **小尺寸基座（7B–12B）全量解冻必毁语言能力**：Figure 6 给开源社区敲响了警钟——12B 模型全参数微调后纯文本生成能力暴跌 **87.3%**！因此普通团队在 7B–8B 级开源 VLM 上做具身微调时，必须配合纯文本混训（[DeepSeek-VL](/papers/deepseek-vl/)）、LoRA 低秩约束（[Idefics2](/papers/idefics-2/)）或解耦动作策略头（[RoboFlamingo](/papers/roboflamingo/)）。

---

## 技术谱系与导读关联

- **教程主线位置**：本篇是连接 **[Ch10: 高层规划（SayCan / Code as Policies）](../guide/ch10-planning.md)** 与 **[Ch11: 端到端 VLA (I)——RT-1 与 RT-2](../guide/ch11-rt1-rt2.md)** 的核心枢纽——它一举终结了 Ch10 中“纯文本 LLM 看不见现场画面、靠外部小模型传话”的拼凑时代，距离 Ch11 的端到端 VLA 只差“把输出从自然语言子目标改成离散动作 token”最后一步。
- **前后演进脉络**：
  - **直接前身与对照**：架构思想源自 Frozen（冻结 LLM 训视觉前缀），在具身规划上正面取代同门前作 [SayCan](/papers/saycan/)，并与几乎同期发布、走“13B 开源小模型 + GPT-4 合成指令数据”极简路线的初代 [LLaVA](/papers/llava/) 形成“闭源巨无霸 vs 开源轻骑兵”双线对照；
  - **直接续作与衍生**：同团队续作 **[RT-2](/papers/rt-2/)** 继承了 PaLM-E“互联网图文与机器人数据联合共训（Co-fine-tuning）”的核心配方并打通直接动作输出；开源界随后用 **[OpenVLA](/papers/openvla/)**（7B）与 **[3D-VLA](/papers/3d-vla/)** 将这一范式平民化与三维化。

---

## 原文信息

- **论文标题**：PaLM-E: An Embodied Multimodal Language Model
- **作者**：Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, Yevgen Chebotar, Pierre Sermanet, Daniel Duckworth, Sergey Levine, Vincent Vanhoucke, Karol Hausman, Marc Toussaint, Klaus Greff, Andy Zeng, Igor Mordatch, Pete Florence（Robotics at Google, TU Berlin, Google Research）
- **发表会议**：ICML 2023
- **论文与资源**：[arXiv:2303.03378](https://arxiv.org/abs/2303.03378) ｜ [项目主页](https://palm-e.github.io) ｜ 本地全文：`papers/palm-e/paper.md`

```bibtex
@inproceedings{driess2023palme,
  title     = {{PaLM-E}: An Embodied Multimodal Language Model},
  author    = {Driess, Danny and Xia, Fei and Sajjadi, Mehdi S. M. and Lynch, Corey and Chowdhery, Aakanksha and Ichter, Brian and Wahid, Ayzaan and Tompson, Jonathan and Vuong, Quan and Yu, Tianhe and Huang, Wenlong and Chebotar, Yevgen and Sermanet, Pierre and Duckworth, Daniel and Levine, Sergey and Vanhoucke, Vincent and Hausman, Karol and Toussaint, Marc and Greff, Klaus and Zeng, Andy and Mordatch, Igor and Florence, Pete},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year      = {2023}
}
```
