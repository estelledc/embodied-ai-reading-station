---
title: 'Octo: An Open-Source Generalist Robot Policy'
slug: octo
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2405.12213'
venue: RSS
year: 2024
era: classic
num: 111
generated_at: 2026-07-01T00:00:00.000Z
---

# Octo：模块化可微调的开源通用机器人扩散策略基座

## 一句话总结（TL;DR）

**Octo**（Octo Model Team, RSS 2024）从 [Open X-Embodiment](/papers/open-x-embodiment/) 精选 **25 个异构子数据集、约 80 万条真机操作轨迹**，训练出首个**支持下游任意增删传感器模态与更换动作空间的完全开源通用机器人策略（提供 Small $27\text{M}$ 与 Base $93\text{M}$ 两档权重）**。架构上通过 **块级因果注意力掩码（Block-wise Attention Masking）** 统一接纳语言指令与目标图像双条件输入，利用“只读不被读”的 **读出词元（Readout Tokens）** 将 Transformer 主干与 **轻量 3 层 MLP 条件扩散动作头（20 步 DDPM 去噪输出连续动作块）** 解耦——主干每拍仅需前向一次。在跨 4 所机构、9 台异构机器人的真机评测中，仅用约 **100 条目标演示**与统一超参微调数小时，Octo 平均成功率达 **72%**，大幅超越从零训练（**20%**，绝对提升 **+52 个百分点**）与预训练视觉表征 VC-1（**15%**）。

---

## 场景与核心痛点

2023 年底 [Open X-Embodiment（OXE）](/papers/open-x-embodiment/) 汇聚了 22 家机构的百万条跨机器人轨迹，但普通实验室想拿预训练通用策略去驱动自家的非标硬件（例如加装了六维力/力矩传感器的精密装配臂、或是采用 14 维关节角控制的 ALOHA 双臂台）时，前代方案卡在三处死结：

1. **输入输出接口刚性锁死，无法扩展新传感器与新动作空间**：以 `RT-1-X` 与 `RT-2-X` 为代表的早期跨形态模型硬编码了“单路第三人称 RGB 图像 $\to$ 7-DoF 末端笛卡尔位姿增量”的固定签名。一旦下游机器人需要接入第二路腕部相机、本体力矩向量，或改用关节位置控制，就必须推倒重训输入主干或放弃大部分预训练权重。
2. **闭源或百亿参数体量脱离消费级微调预算**：`RT-2-X` 高达 $55\text{B}$ 参数且完全闭源；即便后续 $7\text{B}$ 级 VLM 基座，在单张消费级显卡（如 12–24 GB 显存）上做全参数高频微调与 $>10\text{ Hz}$ 低延迟闭环依然沉重。
3. **跨机构混合数据的多模态轨迹令确定性/离散动作头严重退化**：80 万条跨实验室演示既有带语言标注的轨迹、也有无文本的纯视觉轨迹，且同一指令下操作风格高度多峰。直接做均方误差（MSE）连续回归会引发“对冲保守平均（Hedging）”（夹爪迟疑不转），而粗粒度分箱离散头又在精细对位时频频抓空（原文 Table II 实测两者在 WidowX 上仅 **35%** 与 **18%**，远逊扩散头的 **83%**）。

---

## 方法拆解

### 1. 模块化词元拼接与“主干单次前向 + 小头多步去噪”张量流

Octo 提供 **Octo-Small**（Transformer 主干对标 ViT-S：$12$ 层，隐藏维 $D = 384$，参数量 **$27\text{M}$**）与 **Octo-Base**（对标 ViT-B：$12$ 层，$D = 768$，参数量 **$93\text{M}$**）两套规格，默认回看 $H _ {\text{obs}} = 2$ 帧历史观测、一次预测未来 $H _ {\text{act}} = 4$ 步连续动作块：

```text
【可插拔任务与观测词元化器 (Pluggable Tokenizers, 缺失模态直接填零并置掩码屏蔽)】
  · 语言指令 ℓ ──► 冻结预训练 t5-base (111M) 编码 + 线性投影 ──► T_lang:  [16, D]
  · 目标状态图 I_goal: [256, 256, 3] ──► 浅层 Conv 栈 + 16×16 切块 ──► T_goal:  [256, D]  (事后重标注随机抽取未来帧)
  · 第三人称主相机 I_k^ext: [256, 256, 3] ──► 浅层 Conv + 16×16 切块 ──► T_k^ext: [256, D]  (k ∈ {t-1, t} 共 2 帧)
  · 腕部近景相机 I_k^wrist: [128, 128, 3] ──► 浅层 Conv + 16×16 切块 ──► T_k^wri: [64, D]   (微调期可随时插入 F/T 力矩词元!)
  · 只读汇总槽位 Readout Tokens (每拍插入可学习查询向量)             ──► T_k^R:   [N_R, D]
                                      │
                                      ▼  叠加模态专属可学习位置嵌入，拼成块序列 (Base 典型长度 ~1080 词元)
            12 层 Transformer 主干 (27M Small / 93M Base, 执行块级因果 + 只读掩码注意力)
                                      │  仅在每个控制拍前向运行 1 次! 提取当前拍读出汇总向量 e_t^R ∈ R^D
                                      ▼
        轻量条件扩散动作头 ε_θ (3 层 MLP, hidden_dim = 256, 参数量 < 0.5M, 支持多头并存适配不同动作维度)
          输入: (带噪展平动作块 A_t^{(s)} ∈ R^{4 × D_a}, 余弦调度步嵌入 s, 条件向量 e_t^R)
          循环迭代 S = 20 步 DDPM 去噪 (全在微型 MLP 内完成，耗时仅数毫秒!)
                                      │
                                      ▼
             干净连续动作块 Â_t^{(0)} = [â_t, â_{t+1}, â_{t+2}, â_{t+3}] ∈ R^{4 × D_a}
```

### 2. 核心数学机制：块级只读注意力掩码与解耦扩散去噪目标

**（1）支持无损增删模态的块级注意力掩码（Block-wise Masking）**

将输入词元序列划分为任务块 $\mathcal{B} _ {\text{task}} = \lbrace \mathbf{T} _ {\text{lang}}, \mathbf{T} _ {\text{goal}} \rbrace$、历史第 $k$ 帧观测块 $\mathcal{B} _ {\text{obs}, k}$ 与第 $k$ 帧读出块 $\mathcal{B} _ {\text{read}, k}$（$k \in \lbrace 1, \dots, H _ {\text{obs}} \rbrace$），同时记当前样本缺失的模态词元集合为 $\mathcal{M} _ {\text{pad}}$（例如无语言标注轨迹随机或天然缺失 $\mathbf{T} _ {\text{lang}}$；有语言轨迹在预训练期也按一定概率随机丢弃语言或目标图以实现双条件兼容）。任意词元 $u$ 对词元 $v$ 的可见性指示函数 $A(u \to v) \in \lbrace 0, 1 \rbrace$ 严格定义为（原文 Section III-A）：

$$A(u \to v) = \mathbb{I}(v \notin \mathcal{M} _ {\text{pad}}) \cdot \Big[ \mathbb{I}\big(u \in \mathcal{B} _ {\text{task}} \land v \in \mathcal{B} _ {\text{task}}\big) + \sum _ {k = 1}^{H _ {\text{obs}}} \mathbb{I}\Big(u \in \mathcal{B} _ {\text{obs}, k} \land v \in \mathcal{B} _ {\text{task}} \cup \mathcal{B} _ {\text{obs}, \le k}\Big) + \sum _ {k = 1}^{H _ {\text{obs}}} \mathbb{I}\Big(u \in \mathcal{B} _ {\text{read}, k} \land v \in \mathcal{B} _ {\text{task}} \cup \mathcal{B} _ {\text{obs}, \le k} \cup \mathcal{B} _ {\text{read}, k}\Big) \Big]$$

其中 $\mathcal{B} _ {\text{obs}, \le k} = \bigcup _ {m = 1}^{k} \mathcal{B} _ {\text{obs}, m}$ 表示当前及更早历史帧的观测词元并集。

**核心解耦性质**：不存在任何任务或观测词元能够注意到 $\mathcal{B} _ {\text{read}, k}$（即 $v \in \mathcal{B} _ {\text{read}, k} \implies A(u \to v) = 0$ 对所有 $u \notin \mathcal{B} _ {\text{read}, k}$ 成立）。因此，下游微调时无论新增一个新的六维力传感器观测块，还是挂载一个全新的 14-DoF 双臂读出块与动作头，原有视觉和语言词元在 12 层主干内部的特征交互计算图**完全不被污染**，无需重新初始化主干参数即可平滑衔接。

**（2）解耦条件 DDPM 动作块去噪训练与采样**

记当前拍读出词元输出的上下文向量为 $\mathbf{e} _ {t}^{R} = f _ {\psi}(\mathbf{o} _ {t-1:t}, \mathcal{T})$，未来 $H _ {\text{act}} = 4$ 步真值连续动作块展平向量为 $\mathbf{x}^{0} = \text{vec}(\mathbf{a} _ {t : t+3}) \in \mathbb{R}^{4 D _ {a}}$。采用总步数 $S = 20$ 的余弦噪声调度 $\bar{\alpha} _ {s}$，端到端联合更新 Transformer 主干参数 $\psi$ 与 3 层 MLP 去噪头参数 $\theta$（原文 Section III-B）：

$$\mathcal{L} _ {\text{Octo}}(\psi, \theta) = \mathbb{E} _ {s \sim \mathcal{U}\lbrace 1, \dots, S \rbrace, \, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \Big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\Big(\sqrt{\bar{\alpha} _ {s}}\, \mathbf{x}^{0} + \sqrt{1 - \bar{\alpha} _ {s}}\, \boldsymbol{\epsilon}, \; \mathbf{e} _ {t}^{R}, \; s\Big) \Big\rVert _ {2}^{2}$$

推理期先计算一次 $\mathbf{e} _ {t}^{R}$ 并固定缓存，随后从 $\mathbf{x}^{(S)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，仅在 MLP 头内执行 $s = S, S-1, \dots, 1$ 反向去噪递推：

$$\mathbf{x}^{(s - 1)} = \frac{1}{\sqrt{\alpha _ {s}}} \left( \mathbf{x}^{(s)} - \frac{1 - \alpha _ {s}}{\sqrt{1 - \bar{\alpha} _ {s}}} \boldsymbol{\epsilon} _ {\theta}\big(\mathbf{x}^{(s)}, \mathbf{e} _ {t}^{R}, s\big) \right) + \sigma _ {s} \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

### 3. 最小手算算例：主干与去噪头解耦前后的推理 FLOPs 账本

验证“主干只跑 1 次、20 步去噪全放小 MLP 头”究竟省下多少算力（以 `Octo-Base`，$D = 768$，$12$ 层，单主相机 + 单腕相机 + 语言条件，$H _ {\text{obs}} = 2$，$7$ 维动作为例）：
1. **单拍输入词元总数清点**：
   - 语言词元 $16$ + 历史 $2$ 帧主相机（$2 \times 256 = 512$）+ 历史 $2$ 帧腕部相机（$2 \times 64 = 128$）+ $2$ 帧读出词元（$2$）$= \mathbf{658}$ 个词元。
   - `Octo-Base`（$93\text{M}$ 参数）处理 $L = 658$ 个词元的单次前向乘加运算量约为 $2 \times 93 \times 10^{6} \times 658 \approx \mathbf{1.22 \times 10^{11}\text{ FLOPs}}$（约 $122\text{ GFLOPs}$）。
2. **3 层 MLP 扩散头的 20 步总开销**：
   - 输入拼接维度为 `4×7 (动作 28) + 768 (e_t^R) + 128 (时间步编码) = 924`，三层隐藏维 $256$ 的 MLP 参数量仅约 $924 \times 256 + 256^{2} + 256 \times 28 \approx \mathbf{0.31\text{M}}$（不足主干的 **$0.34\%$**）！
   - 连续循环 $S = 20$ 步去噪的总算力仅为 $20 \times 2 \times 0.31 \times 10^{6} \approx \mathbf{1.24 \times 10^{7}\text{ FLOPs}}$（仅 $0.0124\text{ GFLOPs}$）。
3. **对比收益**：若像早期序列扩散模型那样每步去噪都重跑一遍 Transformer 主干，20 步需消耗 $20 \times 122 = \mathbf{2440\text{ GFLOPs}}$；解耦后总算力为 **$122.01\text{ GFLOPs}$**，**去噪迭代对主干的额外算力税不足 $0.01\%$，整体推理加速接近 $20\times$**，使 Octo-Base 在单张普通消费级 GPU 上即可跑出 $> 10\text{ Hz}$ 实时帧率。

---

## 关键实验与消融

### 1. 跨机构新观测 / 新动作空间 / 新本体下游微调主表（核对自原文 Table I，每域约 100 条演示、20 次真机测试）

所有 6 个下游真机任务**完全共用同一套微调超参**（全参数更新 50,000 步，AdamW + 线性预热余弦衰减，单卡消费级 GPU 数小时内完成），涵盖预训练从未见过的力矩模态与关节角控制空间：

| 方法 | Berkeley Insertion$^{\ast}$ (新增六维力矩输入) | Stanford Coffee (移动操作插装) | CMU Baking (烘焙场景操作) | Berkeley Pick-Up$^{\dagger}$ (新关节位置空间) | Berkeley Coke (未见 ViperX 本体) | Berkeley Bimanual$^{\dagger}$ (14 维双臂 ALOHA) | **6 域总平均** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet + Transformer（从零训练，28M）** | 10% | 45% | 25% | 0% | 20% | 20% | **20%** |
| **VC-1（具身预训练视觉编码器 + MLP）** | 5% | 0% | 30% | 0% | 10% | 50% | **15%** |
| **Octo 微调（本文，统一默认配方）** | **70%** | **75%** | **50%** | **60%** | **100%** | **80%** | **72%** |

*注：$^{\ast}$ 表示引入预训练期不存在的力/力矩传感器新模态词元；$^{\dagger}$ 表示将输出替换为预训练期未见的关节位置动作空间（含 14-DoF 双臂）。Octo 平均成功率比从零训练高出 **+52 个百分点**（相对提升 $2.6\times$），证明端到端跨形态策略预训练远胜于仅预训练“静态视觉编码器（VC-1）”。*

### 2. 开箱零样本多机器人控制对比（核对自原文 Section IV-B / Figure 4）

在预训练分布覆盖的 3 类代表性真机平台上直接做零样本（Zero-Shot）语言/目标条件评测，与同样基于 OXE 训练的 `RT-1-X`（$35\text{M}$，35 万条轨迹）及闭源巨无霸 `RT-2-X`（$55\text{B}$，35 万条轨迹）同台对比：

| 模型 | 参数量 | 预训练 OXE 轨迹数 | WidowX ([BridgeData V2](/papers/bridgedata-v2/)) | UR5 桌面操作 | RT-1 Everyday Robot | 开源与新模态微调支持 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RT-1-X** | 35M | 350k | ~20% | ~35% | ~60% | 发布权重，锁死固定输入输出 |
| **RT-2-X** | 55B | 350k | **~50%** | — | **~85%** | 完全闭源，锁死固定输入输出 |
| **Octo-Base（本文）** | **93M** | **800k**（25 子集） | **~50%** | **~70%** | ~80% | **权重/代码/数据管线全开源 + 可插拔** |

参数量不到 `RT-2-X` **$1/590$** 的 Octo-Base，凭借扩大 $2.3\times$ 的多样化 OXE 混合配比与扩散动作头，在 WidowX 零样本评测上与 $55\text{B}$ 闭源模型打平（50%），在 UR5 上高出 RT-1-X 一倍（70% vs 35%）。

### 3. 核心架构与训练决策消融（核对自原文 Table II，WidowX 40 次真机试验均值）

| 消融维度 | 对比变体 | WidowX 平均成功率 | 失败现象与机制诊断 |
| :--- | :--- | :---: | :--- |
| **动作输出头类型** | **条件扩散动作头（Diffusion Head，默认）** | **83%** | 兼具连续高精度与多模态轨迹采样能力 |
| | 连续动作均方误差回归（MSE Head） | 35%（-48%） | 遭遇多峰演示时策略保守迟疑（Hedging），旋转夹爪不到位 |
| | 256-Bin 离散分箱交叉熵头（Discrete Head） | 18%（-65%） | 虽动作果断，但小主干无大 VLM 先验时分箱量化丢失对位精度 |
| **预训练数据广度** | **800k 跨形态 OXE 混合集** vs 仅单域 Bridge 数据 | 跨形态预训练显著胜出 | 异构机器人轨迹提供了更鲁棒的视觉背景与运动先验 |
| **下游微调范围** | **全模型端到端微调** vs 冻结 Transformer 主干仅训头 | 全量微调显著更优 | 浅层从零训的 ViT 卷积切块编码器需随下游新相机视角同步适应 |
| **历史观测帧数** | **$H _ {\text{obs}} = 2$ 帧** vs $1$ 帧或 $>2$ 帧 | $2$ 帧性价比最优 | $1 \to 2$ 帧带来速度感知增益，继续拉长历史词元数翻倍但收益递减 |

---

## 失效边界与工程代价

1. **无互联网图文预训练底座，开放世界语义与常识推理薄弱**：Octo 的视觉切块编码器是从 80 万条机器人录像上**从零训练**的浅层卷积 + ViT，语言侧仅靠冻结的 `t5-base`（纯文本编码器，无图文对比预训练）。一旦遇到训练集中未见过的物体品类、名人图案或复杂空间指代指令，其零样本语言定位能力显著弱于加载互联网 VLM 的 [OpenVLA](/papers/openvla/)（在 OpenVLA 原文 BridgeData V2 17 任务扩展评测中，OpenVLA 达 **70.6%** 而 Octo 为 **20.0%–24.7%**）。
2. **浅层从零视觉主干对剧烈光照与相机视角偏移敏感**：缺少 [DINOv2 / SigLIP](/papers/siglip/) 级别的十亿图像不变性先验，真机部署时若移动第三人称相机外参或更换高反光杂乱桌布，零样本性能衰减明显，通常必须依赖约 100 条目标场景演示重跑全量微调。
3. **短观测窗口（2 帧）与短动作块（4 步）限制长程记忆与高频平滑度**：$H _ {\text{obs}} = 2$ 无法记住数秒前的遮挡状态（如“刚把苹果放进了左边还是右边抽屉”）；而 $H _ {\text{act}} = 4$ 相比 [ACT](/papers/act-aloha/)（$K = 100$）或 [OpenVLA-OFT](/papers/openvla-oft/)（$K = 25$）偏短，在 $50\text{ Hz}$ 双臂任务上仍需较高频率调用主干。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](../guide/ch12-openvla-vlas-mla.md) 与 [Ch21: 数据集与基准](../guide/ch21-datasets.md) 中承上启下的“开源通用策略基石”。
- **前后演化坐标**：
  - **上游三大支柱**：直接整合了 [Open X-Embodiment](/papers/open-x-embodiment/) 的跨形态数据池、[Diffusion Policy](/papers/diffusion-policy/)（见 [Ch13](../guide/ch13-diffusion-policy.md)）的条件扩散去噪动作生成以及 [ACT](/papers/act-aloha/) 的动作分块思想；
  - **同期两条开源路线分野**：2024 年开源通用策略形成鲜明双子星——**Octo** 走“轻量从零 ViT 主干（27M/93M）+ 模块化可插拔读写掩码 + 连续扩散头”路线，胜在轻快与新传感器即插即用；**[OpenVLA](/papers/openvla/)** 走“7B 互联网预训练 VLM + 256-bin 离散自回归词元”路线，胜在开放语义理解与少样本泛化；
  - **下游合流**：后续 [$\pi _ {0}$](/papers/pi0/)、[CogACT](/papers/cogact/)、[RDT-1B](/papers/rdt-1b/) 与 [SmolVLA](/papers/smolvla/) 将两条路线的长处彻底合流——**前端用互联网预训练 VLM 保住开放语义，后端接解耦的扩散/流匹配连续动作专家保住高频多峰精度**。

---

## 原文信息

- **arXiv**：[2405.12213](https://arxiv.org/abs/2405.12213)（RSS 2024）
- **项目主页、预训练权重与代码**：[octo-models.github.io](https://octo-models.github.io/) · [github.com/octo-models/octo](https://github.com/octo-models/octo)

```bibtex
@inproceedings{octo2024,
  title     = {Octo: An Open-Source Generalist Robot Policy},
  author    = {{Octo Model Team} and Ghosh, Dibya and Walke, Homer and Pertsch, Karl and Black, Kevin and Mees, Oier and Dasari, Sudeep and Hejna, Joey and Kreiman, Tobias and Xu, Charles and others},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```
