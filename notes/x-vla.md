---
title: "X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model"
slug: x-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2510.10274"
venue: arXiv
year: 2025
era: frontier
num: 168
generated_at: 2026-07-14
---

# X-VLA：仅用 0.04% 软提示参数吸收异构机器人差异的 0.9B 跨本体流匹配策略

## 一句话总结（TL;DR）

清华大学智能产业研究院（AIR）、上海 AI 实验室与北京大学团队（Zheng 等人，arXiv:2510.10274，2025 年 10 月）针对跨机器人数据集混训时因相机机位、运动学结构与遥操作习惯迥异导致共享主干发生严重**梯度打架与负迁移**的核心瓶颈，提出极简可扩展架构 **X-VLA（0.9B）**：
1. **0.04% 数据源专属软提示（Heterogeneous Soft Prompts）**：摒弃臃肿的分层路由或复杂适配器，仅为每个异构数据源分配一组极轻量的可学习软提示嵌入向量（占总参数量仅 **$0.04\\%$**），在动作生成 Transformer 入口处提前吸收平台特异性偏差，让其余 **$99.96\\%$** 的标准编码器权重专注沉淀跨本体通用物理操作规律。
2. **末端动作对齐 + 时序意图抽象 + 两步快速适配**：配合统一末端执行器（EEF）动作对齐、时序降采样意图抽象（滤除高频遥操作手抖噪声）与“先预热软提示/动作头、再全量或 $1\\%$ LoRA 微调”的两阶段适配方案，仅 0.9B 参数的 X-VLA 在 [SimplerEnv](/papers/simpler-env/) WidowX 上从暴力混训基线的 $4.1\\%$ 一路飙升至 **$95.8\\%$**，在 [LIBERO](/papers/libero/) 取得 **$98.1\\%$** 平均成功率（仅 10 条示范少样本即达 **$91.1\\%$**），并在真机 Agilex 双臂 **Soft-Fold** 叠衣服任务上实现**接近 $100\\%$ 成功率与每小时连续完成 $33$ 件的高吞吐作业**。

---

## 场景与核心痛点

以 [Open X-Embodiment](/papers/open-x-embodiment/) 为代表的多源机器人数据集拼合了来自不同实验室的数十种机械臂轨迹，但直接把它们塞进同一个稠密 VLA 训练时，往往“数据加得越多，单平台表现反而越烂”：

1. **输出端单独换投影头救不了主干中前期的表征冲突**：许多跨本体方法仅在网络最末端为每台机器人挂一个独立线性输出头（Domain-Specific Action Head），默认中间几十层 Transformer 能自动对齐特征。然而不同数据集不仅末端自由度不同，连**第三人称相机俯仰角、腕部广角畸变、控制采样频率（$5\text{ Hz}\sim 50\text{ Hz}$）以及人类采集员的加减速习惯**都天差地别——主干在不知道“当前样本属于哪套硬件与机位”的前提下提取特征，不同域的梯度会在共享注意力层内激烈互搏（原文 Table 1 中朴素异构混训基线下游成功率惨跌至 **$4.1\\%$**）。
2. **复杂跨本体模块（动态路由/重型适配器）难以稳定扩展**：作者在论文中如实记录了多种尝试过的复杂结构（如动态门控适配器与复杂专家路由），发现参数耦合过重不仅拖慢推理速度，在小样本迁往全新机器人时还极易过拟合崩溃。
3. **原始高频遥操作轨迹充斥微抖噪声**：不同数据集的控制帧率不一，直接逐帧拟合高频末端微小颤动会让预训练损失被局部随机抖动主导，掩盖了跨平台真正可复用的宏观运动意图（如“平移到把手上方 → 下降对准 → 闭合上提”）。

---

## 方法拆解

X-VLA（主力规模 **0.9B**）放弃沉重的数千词元自回归解码器，采用**多模态感知编码 + 软提示标准 Transformer 动作流匹配编码器**的纯编码器双流耦合架构，并围绕异构混训稳定性设计了四项正交机制：

```text
【多源异构训练池：覆盖 5 种机器人本体、7 套硬件机位配置 s ∈ {1, ..., S}】
          │
          ├─► [视觉-语言流] 多视角 RGB 图像 I_t + 语言指令 l ──► 多模态感知主干 ──► 高维语义空间特征 H_VL
          │
          └─► [软提示动作流 (Soft-Prompted Standard Transformer Encoders)]
                1. 查表取出数据源 s 专属可学习软提示 P_s ∈ R^{M × d} (未共享参数仅占全模型 0.04%!)
                2. 低维本体状态 s_t + 流时间 τ + 带噪动作意图块 A^τ ∈ R^{H × d_eef} (时序降采样意图抽象!)
                ──► 拼接序列 [ P_s | Emb(s_t, τ) | Emb(A^τ) ]
                ──► 标准 Transformer 编码层 (融合 H_VL 上下文，P_s 在最早期注意力中注入机位/动力学先验!)
                ──► 预测统一 EEF 空间速度场 v_θ (位姿流匹配 MSE + 夹爪二元交叉熵 BCE)

【迁往新机器人 s_new 的两步适配 (Two-Step Adaptation)】
  Step 1 (冻结 99.9% 主干): 仅初始化并快速热身新软提示 P_{s_new} 与轻量动作头 (对齐新相机外参与动作尺度)
  Step 2 (下游精调): 全量微调 或 仅训 9M 参数 (~1%) 的 LoRA PEFT ──► 10 条示范即可在 LIBERO 达 91.1%!
```

### 1. 数据源专属软提示（Heterogeneous Soft Prompts）与双流分离编码

设预训练混合池包含 $S$ 个异构数据源（原文预训练横跨 $5$ 类机器人平台共 $7$ 套硬件配置，每个源绑定特定的本体结构、相机布局与采样协议）。X-VLA 为每个数据源 $s \in \lbrace 1, \dots, S \rbrace$ 分配一组长度为 $M$、隐藏维度为 $d$ 的**可学习连续软提示矩阵（Soft Prompts）**：

$$\mathbf{P} _ {s} \in \mathbb{R}^{M \times d}$$

与只在最顶层换线性头的做法截然相反，$\mathbf{P} _ s$ 在**动作流第 1 层 Transformer 入口处**便直接与低维本体状态词元 $\mathbf{e} _ {\text{state}}(s _ t)$、流时间嵌入 $\mathbf{e} _ {\text{time}}(\tau)$ 及带噪动作块词元序列 $\mathbf{E} _ {\text{act}}(\mathbf{A} ^ \tau) \in \mathbb{R}^{H \times d}$ 拼接成联合输入张量：

$$\mathbf{X} _ {s}^{(0)} = \big[\, \mathbf{P} _ {s} \ ;\ \mathbf{e} _ {\text{state}}(s _ t) \ ;\ \mathbf{e} _ {\text{time}}(\tau) \ ;\ \mathbf{E} _ {\text{act}}(\mathbf{A} ^ {\tau}) \,\big] \in \mathbb{R}^{(M + 2 + H) \times d}$$

同时，高维图像与文本指令走独立的多模态主干提取语义接地表征 $\mathbf{H} _ {\text{VL}}$，再通过注意力机制注入动作流（**双流编码流水线**，避免低维高频状态噪声污染高维视觉预训练特征）。在每一层自注意力计算 $\text{Attention}(Q, K, V)$ 中，所有动作词元的 Query 都会从第 1 层起读取 $\mathbf{P} _ s$ 的 Key/Value，相当于给共享网络提供了一个隐式的“硬件坐标系与运动学偏置开关”，使主干权重彻底从记忆“这是 WidowX 俯视还是 Franka 侧视”的杂务中解脱出来。

### 2. 统一末端动作空间对齐、时序意图抽象与复合流匹配目标

为消除不同数据源标签空间的物理语义冲突，X-VLA 在监督目标端执行两项标准化：
1. **统一末端执行器（Aligned EEF）空间 + 连续/离散分离损失**：将各机器人的连续控制统一映射至对齐的末端执行器六自由度位姿空间 $\mathbf{a} ^ {\text{pose}} \in \mathbb{R}^{6}$（平移 + 规范化旋转表示），而将非线性突变极强的夹爪开合指令 $a ^ {\text{grip}} \in \lbrace 0, 1 \rbrace$ 单独剥离，用**二元交叉熵（Binary Cross-Entropy, BCE）**替代均方误差回归，防止夹爪在 $0.5$ 半开半闭处犹豫打滑。
2. **时序降采样意图抽象（Intention Abstraction via Temporal Downsampling）**：面对高频采集轨迹 $\lbrace \tilde{\mathbf{a}} _ t \rbrace$，按跨度步幅 $k$ 进行时序降采样抽取稀疏关键路径点 $\mathbf{A} ^ 1 = [\mathbf{a} _ {t+k}, \mathbf{a} _ {t+2k}, \dots, \mathbf{a} _ {t+Hk}]$ 作为动作意图目标，过滤高频人为手抖，让跨平台动作在宏观时间尺度上对齐。

给定数据源均衡采样（Balanced Sampling）抽出的样本 $(s, I _ t, \ell, s _ t, \mathbf{A} ^ 1)$，对连续位姿部分构造流匹配插值 $\mathbf{A} ^ {\text{pose}, \tau} = \tau \mathbf{A} ^ {\text{pose}, 1} + (1 - \tau)\mathbf{A} ^ {\text{pose}, 0}$（$\mathbf{A} ^ {\text{pose}, 0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$），联合优化速度场回归与夹爪分类目标：

$$\mathcal{L} _ {\text{X-VLA}}(\theta, \lbrace \mathbf{P} _ s \rbrace) = \mathbb{E} _ {s, \tau, \mathbf{A} ^ 0, \mathbf{A} ^ 1} \left[ \Big\lVert \mathbf{v} _ {\theta}^{\text{pose}}\big(\mathbf{A} ^ {\tau}, \tau, \mathbf{P} _ {s}, \mathbf{H} _ {\text{VL}}, s _ t\big) - \big(\mathbf{A} ^ {\text{pose}, 1} - \mathbf{A} ^ {\text{pose}, 0}\big) \Big\rVert _ {2}^{2} + \lambda _ {g} \, \text{BCE}\big(\hat{g} _ {\theta}, \mathbf{A} ^ {\text{grip}, 1}\big) \right]$$

### 3. 两步适配（Two-Step Adaptation）与参数开销最小算例

当把预训练好的 `X-VLA-0.9B` 迁移到一台从未见过的新机器人平台 $s _ {\text{new}}$ 时，若直接把随机初始化的新软提示 $\mathbf{P} _ {s _ {\text{new}}}$ 与已收敛的 $0.9\text{B}$ 主干绑在一起全参数更新，初期巨大的接口失配梯度会瞬间冲坏主干预训练先验（Linear Probing vs Fine-Tuning 经典失稳现象）。因此 X-VLA 严格分两步走：
- **第一步（接口热身对齐）**：冻结全部 $0.9\text{B}$ 主干权重，**仅训练新平台软提示 $\mathbf{P} _ {s _ {\text{new}}}$ 与极薄动作输出投影层**，迅速把新机器人的相机外参视角与动作幅值校准进主干熟悉的流形；
- **第二步（策略精调）**：解冻主干做全量微调，或挂载极轻量的 **LoRA 参数高效微调（PEFT）**。

#### 软提示与 PEFT 极简参数账本手算
以原文 `X-VLA-0.9B`（总参数量 $N _ {\text{total}} = 9 \times 10^8 = 900\text{M}$）配置验证其惊人的参数效率：
1. **预训练期未共享软提示占比（Appendix C）**：全部 $7$ 套硬件配置的非共享软提示参数总和仅占全模型的 **$0.04\\%$**：

$$N _ {\text{prompts}} = 900\text{M} \times 0.0004 = \mathbf{3.6 \times 10^{5} = 360\text{K 参数}}$$

平均分摊到每套硬件平台仅约 **$51\text{K}$ 参数**（假设隐藏维度 $d = 1024$，仅相当于每台机器人配 **$M \approx 50$ 个软提示向量**，显存增量不足 $0.1\text{ MB}$ BF16）！
2. **下游 LoRA PEFT 微调开销**：在第二步采用 LoRA 适配新任务时，可训练参数仅 **$9\text{M}$**（$9\text{M} / 900\text{M} = \mathbf{1.0\\%}$），单张消费级显卡即可跑满微调，并在仅给 $10$ 条示范轨迹的严苛少样本条件下于 LIBERO 拿到 **$91.1\\%$** 成功率。

---

## 关键实验与消融

X-VLA 在 **6 个主流仿真基准**与 **3 套真实物理机器人平台**（含高难度双臂柔性布料连续折叠数据集 **Soft-Fold**）上完成了全方位验证。其中最具说服力的是原文 **Table 1 的六级递进消融**，清晰拆解了跨本体混训是如何从“彻底崩溃（$4.1\\%$）”一步步变成“几乎满分的 $95.8\\%$”的。

### 1. 跨本体混训六级递进消融（原文 Table 1，下游 Simpler-WidowX 成功率）

| 递进架构与训练改进配置 | 下游 Simpler-WidowX 成功率 (%) | 单步边际增益与机制归因 |
| --- | :---: | --- |
| ① 朴素异构数据直接混训基线（Naive Heterogeneous Baseline） | $4.1\\%$ | 多源异构动作与视角梯度严重互搏，策略近乎瘫痪 |
| ② + 分模块定制学习率调度（Custom LR） | $39.6\\%$ | $+35.5$ 点：保护预训练视觉主干不被初期大动作梯度冲垮 |
| ③ + 动作空间对齐 + 意图抽象 + 双流编码管线 | $64.6\\%$ | $+25.0$ 点：统一 EEF 语义、滤除手抖噪声并隔离高低维特征流 |
| ④ **+ 异构数据源专属软提示（Soft Prompts，仅 $0.04\\%$ 参数）** | **$73.8\\%$** | **$+9.2$ 点：提前告知主干硬件/机位身份，根治跨域表征混淆** |
| ⑤ + 扩大异构预训练数据与模型规模（Scaling Up 至 0.9B） | $89.6\\%$ | $+15.8$ 点：软提示稳住梯度后，异构数据真正展现出规模正迁移! |
| ⑥ **+ 两步适配微调（Two-Step Adaptation，X-VLA 完整版）** | **$95.8\\%$** | **$+6.2$ 点：先对齐新平台软提示再微调主干，避免迁移初期震荡** |

### 2. 综合仿真、少样本与真机高吞吐柔性操作表现（原文 Tables 2, 6 & 真机章节）

| 评测维度 | 具体基准 / 真机任务设置 | **X-VLA-0.9B 表现** | 对照解读 |
| --- | --- | :---: | --- |
| **多任务仿真（全量微调）** | [LIBERO](/papers/libero/) 四套件平均 / Simpler-WidowX | **$98.1\\% \ / \ 95.8\\%$** | 以 0.9B 体积反超多款 3B–7B 大型 VLA（Table 2） |
| **双臂协同仿真** | RoboTwin (Easy / Hard) | **$70.0\\% \ / \ 39.0\\%$** | 验证单/双臂跨形态统一预训练迁移能力（Table 2） |
| **极少样本 + 1% PEFT** | LIBERO 每任务仅 **50 条 / 10 条**示范（9M 可训参数） | **$92.8\\% \ / \ 91.1\\%$** | 仅 10 条轨迹微调 $1\\%$ 参数即超原版全量 OpenVLA $76.5\\%$（Table 6） |
| **真机双臂柔性衣物折叠** | Agilex 双臂 **Soft-Fold**（1,200 条轨迹训测） | **近 $100\\%$ 成功率，$33$ 件/小时** | 长时间连续闭环叠衣不卡顿，证明纯编码器流匹配极高真机吞吐 |

---

## 失效边界与工程代价

1. **无法对完全未知机器人做“零样本免校准控制”**：软提示 $\mathbf{P} _ s$ 本质是从训练数据中学习出来的硬件隐式身份证。面对一台全新构型与新相机安装角的陌生机械臂，不存在现成可用的 $\mathbf{P} _ {s _ {\text{new}}}$，**必须采集至少 10–50 条目标机器人的示范数据跑通两步适配**，不能插电即用。
2. **双臂高难长程抗干扰能力（RoboTwin Hard $39.0\\%$）受限于 0.9B 主干容量**：虽然在单臂 LIBERO（$98.1\\%$）和 WidowX（$95.8\\%$）上登顶，但在杂乱环境强遮挡的双臂协同 `RoboTwin-Hard` 上跌至 **$39.0\\%$**（对比采用 4B 多模态底座的 [Qwen-VLA](/papers/qwen-vla/) 达 $87.2\\%$），说明 0.9B 紧凑主干在复杂多物体空间语义推理上仍有容量天花板。
3. **统一末端 EEF 空间丢失冗余自由度零空间姿态控制**：将异构机械臂强行对齐到 $6\text{D}$ 末端位姿空间虽然简化了跨平台监督，但对于 $7\text{DoF}$ 冗余臂绕障碍物折肘（零空间避障）或多指灵巧手独立关节力矩控制，纯 EEF 表达并不完备。

---

## 技术谱系与导读关联

- **教程主线锚点**：关联 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（轻量高效跨本体 VLA 设计）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（双臂柔性操作流匹配策略，可与 [ALOHA 2](/papers/aloha-2/) / [ACT](/papers/act-aloha/) 连读）及 [Ch21: 数据集与评测全景](../guide/ch21-datasets.md)（异构机器人混训配方）。
- **“如何化解多源机器人数据异构性”四大技术路线并排对比**：
  - [Universal Actions](/papers/universal-actions/) / [villa-X](/papers/villa-x/)：不直接对齐物理动作，先学跨平台统一的**隐动作码本（Latent Actions）**；
  - [Qwen-VLA](/papers/qwen-vla/)：用**自然语言本体描述 Prompt + 进出口私有 Multi-MLP** 对齐异构维度；
  - [HiMoE-VLA](/papers/himoe-vla/)：用**边界动作空间专家（AS-MoE）+ 异构平衡专家（HB-MoE）**在 4B 模型里按层动态路由；
  - **X-VLA（本文）**：证明只需 **$0.04\\%$ 可学习软提示 + 时序意图抽象 + 两步适配**，就能让一颗紧凑的 0.9B 标准 Transformer 吃下异构预训练红利并跑出工业级叠衣吞吐。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2510.10274](https://arxiv.org/abs/2510.10274)
- **PDF 链接**：[https://arxiv.org/pdf/2510.10274](https://arxiv.org/pdf/2510.10274)

```bibtex
@article{zheng2025xvla,
  title   = {X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model},
  author  = {Jinliang Zheng and Jianxiong Li and Zhihao Wang and others},
  journal = {arXiv preprint arXiv:2510.10274},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.10274}
}
```
