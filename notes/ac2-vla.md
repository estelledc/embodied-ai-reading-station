---
title: "AC^2-VLA: Action-Context-Aware Adaptive Computation in Vision-Language-Action Models for Efficient Robotic Manipulation"
slug: ac2-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2601.19634"
venue: arXiv
year: 2026
era: frontier
num: 172
generated_at: 2026-07-14
---

# AC²-VLA：基于动作上下文感知的时-空-深三维自适应计算 VLA 框架

## 一句话总结（TL;DR）

针对大型 VLA 在闭环控制中每步均匀跑满 7B 视觉语言主干导致的高延迟与算力浪费，Yu 等人（arXiv:2601.19634，2026 年 1 月）在 CogACT 基座上提出动作上下文感知的自适应计算框架 AC²-VLA，将推理算力分配与机械臂当前所处的物理操作阶段动态绑定：

1. **动作先验统一路由器（Action-Prior Router）协同三维稀疏**：不同于仅看静态画面复杂度的传统视觉剪枝，路由器联合当前视觉全局摘要、自然语言指令、上一时刻已执行动作 $\mathbf{a} _ {t-1}$ 与缓存状态构建动作上下文，统一调度**时间维认知缓存复用（Temporal Cognition Caching）**、**空间维视觉词元物理裁剪（Spatial Token Pruning）**与**深度维 Transformer 层条件跳过（Depth-Wise Layer Skipping）**。
2. **动作引导自蒸馏（Action-Guided Self-Distillation）实现提速且提准**：冻结稠密基座 [CogACT](/papers/cogact/)（`Prismatic-7B` + `DiT-Base` 动作专家）作为教师，仅在 [BridgeData V2](/papers/bridgedata-v2/) 子集上蒸馏训练约 3,000 步轻量路由模块；在 [SimplerEnv](/papers/simpler-env/) 的 Google Robot Visual Matching 基准上将 **FLOPs 压缩至稠密基线的 $29.4\%$、端到端实测墙钟速度提升 $1.79\times$**，同时平均任务成功率从稠密基线的 **$74.8\%$ 反升至 $76.8\%$**（WidowX 基准从 $51.3\%$ 提升至 $54.5\%$）。

---

## 场景与核心痛点

以 [OpenVLA](/papers/openvla/)（7B）与 [CogACT](/papers/cogact/)（7B VLM + 扩散动作头）为代表的通用视觉-语言-动作策略在闭环部署时面临严峻的算力-精度悖论，而直接套用通用视觉大模型剪枝方法会在物理控制中踩中三处暗礁：

1. **“画面视觉复杂度 $\neq$ 物理动作难度”的严重错配**：纯视觉自适应推理或帧差缓存方法只根据图像纹理复杂度决定算力预算。但在机械臂抓取闭环中，桌面上可能堆满杂物（视觉极复杂），而机械臂正处于**夹爪锁紧后的匀速长距离平移段**——上一帧与当前帧动作方向高度确定，根本无需每步重跑 32 层 7B LLM；反过来，在纯白空旷桌面上**夹爪即将接触抽屉边缘或对准立方体闭合的临界瞬态**，画面极简且相邻帧像素变化微弱，一旦在此刻误触发特征缓存或剪掉接触边缘的视觉 Patch，就会诱发毫米级抓取偏置，并在后续闭环步中雪崩放大。
2. **单维稀疏化的精度悬崖**：VLA 闭环推理的算力冗余同时分布在**时间轴**（稳态移动期相邻步高层语义高度重合）、**空间轴**（墙壁与桌面背景 Patch 与下一步末端增量无关）和**网络深度轴**（简单逼近阶段无需调动深层复杂语义推理层）三个正交方向。实验表明，若只沿单一维度强行把总 FLOPs 压到 $30\%$ 以下（例如无脑砍掉 $75\%$ 视觉 Token 或固定跳过大半解码层），关键接触阶段的任务成功率会断崖下跌近 $10$ 个百分点。
3. **动态跳层/删词元引发的下游扩散动作头分布失配**：在 [CogACT](/papers/cogact/) 架构中，7B VLM 主干提取出一个浓缩认知向量（Cognition Feature），作为下游扩散 Transformer（DiT）动作专家的全局条件。若在推理期直接做无训练的硬剪枝或跳层，认知特征的范数与方向会发生突变抖动，导致下游 DiT 多步去噪积分生成的连续轨迹偏离流形。

---

## 方法拆解

AC²-VLA 建立在 [CogACT](/papers/cogact/)（`Prismatic-7B` 视觉语言主干 + `DiT-Base` 连续动作头）之上，在不修改原基座主干权重的前提下，插入极轻量的**动作先验路由器（Action-Prior Router）**，并通过**动作引导自蒸馏**对齐稀疏学生与稠密教师：

```text
【t 时刻闭环输入】 RGB 观测图 I_t ──► DINOv2 + SigLIP 视觉编码 ──► 原始视觉词元 V_t ∈ R^{N_v × d}
                  语言指令 l ────► 词嵌入 E_l ∈ R^{N_l × d}
                  上一时刻 7-DoF 动作 a_{t-1} ∈ R^7 + 缓存年龄/状态计数 τ_cache
                        │
                        ▼
        ┌──────────────────────────────────────────────────────────┐
        │     轻量动作先验路由器 (Action-Prior Router, 仅训 3k 步)  │
        │  拼接上下文 c_t = Concat(Pool(V_t), Pool(E_l), MLP(a_{t-1}), τ_cache) │
        └───────┬──────────────────────────┬───────────────────────┘
                │ 1. 时间门控 g_t^cache     │ 2 & 3. 空间与深度门控 (m_t^tok, m_t^layer)
        ┌───────▼────────┐                 ▼ (当 g_t^cache = 0 需重算认知特征时)
        │ g_t^cache = 1  │        [空间维物理裁剪] 按 m_t^tok ∈ {0,1}^{N_v} 物理切片重排
        │ (稳态平移阶段)  │        仅保留 K_t << N_v 个动作相关视觉词元 V'_t ∈ R^{K_t × d}
        │ 直接跳过 7B VLM│                 │
        │ 复用缓存 z̃_{t-1}│        [深度维条件跳层] 拼接 [V'_t | E_l | CogToken] 过 L 层 LLM
        └───────┬────────┘        按 m_{t,l}^layer ∈ {0,1} 动态子批执行 H^{(l)} = H^{(l-1)} + m·Block_l
                │                          │ 输出新认知特征 z̃_t ∈ R^d 并刷新缓存
                └────────────┬─────────────┘
                             ▼
        【DiT-Base 扩散动作专家】 以认知特征 z̃_t ∈ R^d 为条件对高斯噪声去噪 ──► 连续动作块 Â_t ∈ R^{H × 7}
                             ▲
        【训练期动作引导自蒸馏】 冻结稠密 CogACT 教师提供 (z_t^dense, A_t^dense) 双重对齐监督 + 算力预算正则
```

### 1. 动作上下文表征与时-空-深三轴门控机制

设单步视觉编码器（DINOv2 与 [SigLIP](/papers/siglip/) 特征拼接投影）输出视觉词元序列 $\mathbf{V} _ t \in \mathbb{R}^{N_v \times d}$（典型 $N_v = 256, d = 4096$），自然语言指令词元为 $\mathbf{E} _ {\ell} \in \mathbb{R}^{N_{\ell} \times d}$，上一控制周期已下发的 7-DoF 末端动作向量为 $\mathbf{a} _ {t-1} = [\Delta x, \Delta y, \Delta z, \Delta \phi, \Delta \theta, \Delta \psi, g _ {\text{grip}}]^{\top} \in \mathbb{R}^{7}$。路由器首先将三模态摘要与当前认知缓存状态 $\boldsymbol{\tau} _ t$（距上次全量刷新的步数及视觉漂移量）映射为紧凑的**动作上下文向量 $\mathbf{c} _ t \in \mathbb{R}^{d_r}$**：

$$\mathbf{c} _ t = \text{MLP} _ {\text{ctx}}\Big(\big[\text{Pool}(\mathbf{V} _ t) \, \Vert \, \text{Pool}(\mathbf{E} _ {\ell}) \, \Vert \, \mathbf{W} _ a \mathbf{a} _ {t-1} \, \Vert \, \boldsymbol{\tau} _ t\big]\Big)$$

其中 $\text{Pool}(\cdot)$ 为全局池化摘要，$\mathbf{W} _ a \in \mathbb{R}^{d_a \times 7}$ 将物理动作状态（如夹爪是否正在闭合、末端线速度/角速度量级）编码进路由特征。基于 $\mathbf{c} _ t$，路由器一次性吐出三组离散决策（训练期采用 Straight-Through Gumbel-Softmax 可微松弛，推理期直接取硬阈值）：

1. **时间维认知缓存复用（Temporal Cognition Caching）**：输出二值标量 $g _ t^{\text{cache}} \in \lbrace 0, 1 \rbrace$。当机械臂处于平稳逼近或搬运段（$g _ t^{\text{cache}} = 1$）时，**整座 7B VLM 主干被完全旁路**，直接读取上一时刻缓存的高层认知向量（结合时间平滑修正）$\tilde{\mathbf{z}} _ t \leftarrow \tilde{\mathbf{z}} _ {t-1} \in \mathbb{R}^{d}$ 送入 `DiT-Base` 动作头；一旦进入接触切换、夹爪开合变化或达到最大缓存步数上限（$g _ t^{\text{cache}} = 0$），则触发主干自适应前向并刷新缓存。
2. **空间维动作相关词元物理裁剪（Spatial Token Pruning）**：当 $g _ t^{\text{cache}} = 0$ 时，路由器结合 $\mathbf{c} _ t$ 对每个视觉 Patch $\mathbf{v} _ {t, i}$ 打分，生成保留掩码 $\mathbf{m} _ t^{\text{tok}} \in \lbrace 0, 1 \rbrace^{N_v}$。不同于仅将注意力权重置零的软掩码，AC²-VLA 执行**物理序列重排压缩（Physical Sequence Compaction）**，将视觉序列从 $N_v$ 缩短至 $K _ t = \sum _ {i=1}^{N_v} m _ {t, i}^{\text{tok}}$ 个词元（$\mathbf{V}' _ t \in \mathbb{R}^{K_t \times d}$），从而真实削减自注意力的二次方开销与 FFN 矩阵乘维度。
3. **深度维 Transformer 层条件跳过（Depth-Wise Layer Skipping）**：路由器同时输出 $L$ 维层执行掩码 $\mathbf{m} _ t^{\text{layer}} \in \lbrace 0, 1 \rbrace^{L}$（对应 `Prismatic-7B` 的 $L = 32$ 个解码层）。第 $l$ 层的隐状态更新写为：

$$\mathbf{H} _ {t}^{(l)} = \mathbf{H} _ {t}^{(l-1)} + m _ {t, l}^{\text{layer}} \cdot \mathcal{F} _ {l}\big(\mathbf{H} _ {t}^{(l-1)}\big), \qquad l \in \lbrace 1, \dots, L \rbrace$$

推理时按各样本激活掩码做动态子批分组（Dynamic Sub-Batch Execution），当 $m _ {t, l}^{\text{layer}} = 0$ 时直接恒等透传残差张量，不启动第 $l$ 层的 QKV 与 FFN 算子。

### 2. 动作引导自蒸馏（Action-Guided Self-Distillation）目标函数

为防止三维动态稀疏破坏 `DiT-Base` 动作头依赖的特征分布，训练期完全冻结原版稠密 `CogACT-Base` 作为教师模型（输出稠密认知向量 $\mathbf{z} _ t^{\text{dense}}$ 与预测噪声/速度目标），仅训练轻量路由器参数 $\phi$。设单步归一化相对计算开销比例为：

$$\mathcal{C}(\mathbf{g} _ t) = (1 - g _ t^{\text{cache}}) \cdot \left(\frac{1}{L} \sum _ {l=1}^{L} m _ {t, l}^{\text{layer}}\right) \cdot \psi\left(\frac{K _ t + N _ {\ell}}{N _ v + N _ {\ell}}\right)$$

其中 $\psi(r)$ 刻画词元保留比例 $r$ 对应的单层相对 FLOPs（线性投影项占主导时近似正比于 $r$，注意力项正比于 $r^2$）。总蒸馏训练目标由**动作一致性损失**、**认知特征蒸馏损失**与**目标算力预算惩罚**三项组成：

$$\mathcal{L} _ {\text{total}}(\phi) = \mathcal{L} _ {\text{act}}(\phi) + \lambda _ {\text{cog}} \big\Vert \tilde{\mathbf{z}} _ t(\phi) - \text{sg}\big(\mathbf{z} _ t^{\text{dense}}\big) \big\Vert _ {2}^{2} + \lambda _ {\text{bud}} \Big(\mathbb{E} _ {t}\big[\mathcal{C}(\mathbf{g} _ t)\big] - \beta _ {\text{target}}\Big)^{2}$$

式中每一项各司其职：
- $\mathcal{L} _ {\text{act}}(\phi)$ 为下游冻结 DiT 动作头在稀疏认知向量 $\tilde{\mathbf{z}} _ t(\phi)$ 条件下的扩散去噪预测误差（兼顾真实专家动作与稠密教师动作块对齐），直接以闭环控制误差梯度反向筛选哪些 Patch 和哪些层在接触瞬间“绝对不能省”；
- $\big\Vert \tilde{\mathbf{z}} _ t(\phi) - \text{sg}(\mathbf{z} _ t^{\text{dense}}) \big\Vert _ {2}^{2}$（$\text{sg}$ 为停止梯度算子）强迫稀疏路径产出的认知向量落在冻结 DiT 熟悉的输入流形上，仅需 **3,000 步蒸馏**即可收敛；
- $\beta _ {\text{target}} \in (0, 1)$ 为用户设定的全局平均相对算力预算（例如 $\beta _ {\text{target}} \approx 0.30$），允许路由器在平稳期“多省算力”以补贴接触期的“全速高精度推理”。

### 3. 最小数值手算算例：10 步抓取周期如何把总 FLOPs 压到 29.4%

用一组不跳步的真实量级数字核算一条 $T = 10$ 个控制步的桌面抓放轨迹。设稠密 `CogACT-Base` 每步运行 32 层 7B VLM（$N_v = 256$ 视觉词元 + $N_{\ell} = 32$ 文本/认知词元，总长 $S _ 0 = 288$）归一化计算量为 $1.000$ 单位，而 `DiT-Base` 动作头、视觉编码及路由器等非 LLM 固定开销合计为 $0.080$ 单位/步（即稠密基线单步总开销 $= 1.080$ 单位，10 步总计 $10.800$ 单位）：

1. **阶段 A（5 步匀速平移靠近与搬运，$t \in \lbrace 1, 2, 3, 7, 8 \rbrace$）**：上一动作 $\mathbf{a} _ {t-1}$ 连续平滑且夹爪状态未变，路由器置 $g _ t^{\text{cache}} = 1$ 直接复用认知缓存，7B VLM 开销为 $0$，每步仅运行固定开销 $0.080$ 单位，$5$ 步合计 $5 \times 0.080 = \mathbf{0.400}$ 单位。
2. **阶段 B（3 步中程视觉对准，$t \in \lbrace 4, 9, 10 \rbrace$）**：路由器置 $g _ t^{\text{cache}} = 0$，空间裁剪删掉一半桌面背景词元（保留 $K_t = 128$ 个视觉词元，序列总长降至 $128 + 32 = 160$，考虑 FFN 线性项 $\frac{160}{288} = 0.556$ 与注意力二次项 $(\frac{160}{288})^2 = 0.309$ 按 $85:15$ 权重折算，单层相对开销 $\approx 0.519$），深度跳层执行 $18 / 32 = 56.25\%$ 的层，故单步 VLM 开销 $= 0.519 \times 0.5625 \approx 0.292$ 单位，加上固定项 $0.080$ 得 $0.372$ 单位/步，$3$ 步合计 $3 \times 0.372 = \mathbf{1.116}$ 单位。
3. **阶段 C（2 步临界接触抓取与精密落位，$t \in \lbrace 5, 6 \rbrace$）**：夹爪即将闭合接触目标边缘，路由器自动拉满预算，保留 $85\%$ 视觉词元（$K_t = 218$，单层相对开销 $\approx 0.860$）并执行 $28 / 32 = 87.5\%$ 的层，单步 VLM 开销 $= 0.860 \times 0.875 = 0.753$ 单位，加上固定项 $0.080$ 得 $0.833$ 单位/步，$2$ 步合计 $2 \times 0.833 = \mathbf{1.666}$ 单位。
4. **整条轨迹相对 FLOPs 与墙钟加速比折算**：

$$\text{Relative FLOPs} = \frac{0.400 + 1.116 + 1.666}{10.800} = \frac{3.182}{10.800} \approx \mathbf{29.46\%}$$

这组账本同时解释了原文两个关键实验现象：① 为什么总 FLOPs 降到 **$29.4\%$** 后成功率不降反升——因为决定抓取成败的第 5、6 步依然拿到了接近稠密模型的视觉细节与网络深度；② 为什么理论 FLOPs 削减至 $29.4\%$（倒数 $3.40\times$），实测端到端墙钟加速比为 **$1.79\times$**（单步平均耗时约为稠密基线的 $55.9\%$）——因为视觉 ViT 编码、多步 DiT 去噪采样、非连续词元切片（Gather/Compact）的显存带宽开销以及 GPU Kernel 启动延迟构成了阿姆达尔定律（Amdahl's Law）中的不可压缩底噪。

---

## 关键实验与消融

实验基于 `CogACT-Base`（`Prismatic-7B` + `DiT-Base`），仅在 [BridgeData V2](/papers/bridgedata-v2/) 子集上对轻量路由器执行 **3,000 步自蒸馏**，随后在 [SimplerEnv](/papers/simpler-env/) 闭环仿真套件的两大异构本体——**Google Robot**（控制频率 $3\text{ Hz}$，含 Visual Matching 视觉匹配与 Variant Aggregation 多变体鲁棒评测）和 **WidowX**（控制频率 $5\text{ Hz}$）上与稠密基线全面对比。

### 1. SIMPLER 跨本体主实验对比（原文 Table 2 & Table 3）

| 评测基准与设置 | 对比策略 | 平均成功率 (%) | 相对计算量 (FLOPs) | 端到端墙钟加速比 |
| --- | --- | :---: | :---: | :---: |
| **Google Robot（Visual Matching）** | Dense [CogACT](/papers/cogact/)-Base | $74.8\%$ | $100.0\%$ | $1.00\times$ |
| **Google Robot（Visual Matching）** | **AC²-VLA（本文）** | **$76.8\%$（$+2.0$）** | **$29.4\%$** | **$1.79\times$** |
| **Google Robot（Variant Aggregation）** | **AC²-VLA（本文）** | **$61.6\%$** | **$34.7\%$** | **$1.67\times$** |
| **WidowX（Visual Matching 平均）** | Dense [CogACT](/papers/cogact/)-Base | $51.3\%$ | $100.0\%$ | $1.00\times$ |
| **WidowX（Visual Matching 平均）** | **AC²-VLA（本文）** | **$54.5\%$（$+3.2$）** | 显著压缩 | 显著提速 |

**核心结果解读**：
- **越省算力反而越准的正则化效应**：在 Google Robot Visual Matching 与 WidowX 两大套件上，砍掉超七成 FLOPs 的 AC²-VLA 平均成功率反而分别高出稠密教师 **$+2.0$ 和 $+3.2$ 个百分点**。根因在于：空间词元裁剪滤除了复杂背景纹理引起的注意力发散，而稳态阶段的认知缓存复用消除了相邻帧微弱光照/噪声导致的认知向量高频抖动，使下游 DiT 生成的平移轨迹更加平顺。
- **跨场景自适应预算弹性**：在光照、桌布纹理与干扰物剧烈变化的 `Variant Aggregation` 设置下，路由器自动将平均算力占用从 $29.4\%$ 上调至 **$34.7\%$**（加速比 $1.67\times$），证明门控并非死记固定步数，而是根据场景不确定性实时动态放缩预算。

### 2. 时-空-深三维门控解耦消融（原文 Table 4，Google Robot Visual Matching）

| 消融变体 | 平均成功率 (%) | 相对 FLOPs (%) | 端到端加速比 | 相对完整版退化剖析 |
| --- | :---: | :---: | :---: | --- |
| **AC²-VLA（三轴全开完整版）** | **$76.8\%$** | **$29.4\%$** | **$1.79\times$** | 时-空-深互补最优平衡点 |
| **w/o Temporal Cache Reuse（关缓存复用）** | $70.5\%$ | $38.6\%$ | $1.66\times$ | 成功率跌 $-6.3\text{ pp}$，每步重算加剧稳态轨迹抖动且 FLOPs 上升 |
| **w/o Spatial Token Pruning（关词元裁剪）** | $72.7\%$ | $66.8\%$ | $1.52\times$ | **FLOPs 暴涨至 $66.8\%$**，全长视觉序列撑大每层矩阵乘开销 |
| **w/o Depth Layer Routing（关深度跳层）** | $67.4\%$ | $29.4\%$ | $1.68\times$ | **成功率暴跌 $-9.4\text{ pp}$**：同为 $29.4\%$ 预算下被迫过度删词元与强行缓存 |

**消融硬核结论**：最后一行与倒数第二行的对照揭示了三轴协同的必要性——去掉**空间词元裁剪**会导致总 FLOPs 直接从 $29.4\%$ 反弹回 $66.8\%$（算力省不下来）；而如果在维持 $29.4\%$ 相同低 FLOPs 预算的前提下关掉**深度层路由**，模型只能被迫在接触关键帧也强行删减视觉 Patch 或拉长缓存间隔，直接造成成功率暴跌 **$9.4$ 个百分点**（$76.8\% \to 67.4\%$）。

---

## 失效边界与工程代价

1. **理论 FLOPs 压缩（$29.4\%$）与硬件实测加速（$1.79\times$）之间的显存带宽鸿沟**：动态空间裁剪需要按索引收集（Gather）保留词元，条件跳层在 Batch 大小大于 1 时需要动态重分组（Dynamic Sub-Batching），再加上视觉编码器与多步 DiT 去噪头不参与 LLM 稀疏化，导致实际墙钟延迟降低约 $44\%$（$1 / 1.79$），在边缘端 NPU/TensorRT 静态图编译器（要求固定输入张量 Shape）上部署难度显著高于静态裁剪模型（如 [SmolVLA](/papers/smolvla/) 的固定半数层截断 + 固定 64 词元 Pixel-Shuffle）。
2. **高度依赖“单认知向量瓶颈（Single Cognition-Token Bottleneck）”的架构前提**：[CogACT](/papers/cogact/) 恰好把整座 7B VLM 的输出浓缩为 1 个认知向量喂给 DiT，因此无论中间删了多少视觉词元、跳了多少层，输出张量维度始终固定为 $\mathbb{R}^{d}$。若迁移到 [$\pi_0$](/papers/pi0/) 或 [SmolVLA](/papers/smolvla/) 这类动作专家需在每一层与 VLM 全部视觉词元 KV Cache 做交叉注意力的架构上，空间词元数随时间步动态变化与跳层缺失的 KV 状态会引发键值维度错位，不能直接即插即用。
3. **突发外部动态干扰下的“平滑动作惯性盲窗”**：路由器高度依赖上一动作 $\mathbf{a} _ {t-1}$ 判断操作阶段。若机械臂在匀速平移途中（$\mathbf{a} _ {t-1}$ 极度平滑），人类协作者突然伸手挪走了目标杯子，仅看动作历史会产生“仍处于安全稳态”的错觉；若视觉摘要池化特征对局部小目标位移不够敏感而未能立刻把 $g _ t^{\text{cache}}$ 置零，机械臂会多走数步陈旧轨迹。
4. **低频仿真评测（$3\text{–}5\text{ Hz}$）向高频真机力控外推的证据边界**：原文实验集中在 [SimplerEnv](/papers/simpler-env/) 的 $3\text{ Hz}$（Google Robot）与 $5\text{ Hz}$（WidowX）视觉匹配闭环中，尚未覆盖 $30\text{–}50\text{ Hz}$ 双臂高动态真机接触任务上的尾延迟抖动（Tail-Latency Jitter，即缓存步极快、全量步突然卡顿导致的控制周期不均匀问题）。

---

## 技术谱系与导读关联

- **教程主线锚点**：直接对应 [Ch04: 具身智能技术版图](../guide/ch04-landscape.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（大模型推理加速与端侧部署）以及 [Ch17: Sim-to-Real 与真实评测](../guide/ch17-sim-to-real.md)（[SimplerEnv](/papers/simpler-env/) 闭环指标解读）。
- **“让大型 VLA 跑得动”的四条技术路线坐标对比**：
  - **架构静态瘦身派**（[SmolVLA](/papers/smolvla/)、[TinyVLA](/papers/tinyvla/)、[RoboMamba](/papers/robomamba/)）：从源头把主干缩至 0.4B–1B、固定截断半数层或换用线性复杂度 Mamba，静态图友好但牺牲了 7B 大底座的开放语义上限；
  - **解码并行化派**（[OpenVLA-OFT](/papers/openvla-oft/)、[Discrete Diffusion VLA](/papers/discrete-diffusion-vla/)）：消除自回归逐词元串行解码瓶颈，一次性并行吐出整段动作块；
  - **快慢双核异步解耦派**（[DuoCore-FS](/papers/fast-slow-vla/)）：保留 3B 慢系统在后台 $1\text{–}3\text{ Hz}$ 异步跑，靠桥接缓冲区让前台快系统独立维持 $32.3\text{ Hz}$；
  - **输入与动作上下文动态路由派（本文 AC²-VLA）**：完整保留 7B [CogACT](/papers/cogact/) 大底座不缩水，在单个模型内部根据物理操作阶段沿“时间缓存 + 空间删词元 + 深度跳层”三轴按需弹性分配 FLOPs（全景综述参见 [Efficient VLA Survey](/papers/efficient-vla-survey/)）。

---

## 原文信息

```bibtex
@article{yu2026ac2vla,
  title   = {AC$^2$-VLA: Action-Context-Aware Adaptive Computation in Vision-Language-Action Models for Efficient Robotic Manipulation},
  author  = {Yu, Wenda and Wang, Tianshi and Li, Fengling and Li, Jingjing and Zhu, Lei},
  journal = {arXiv preprint arXiv:2601.19634},
  year    = {2026},
  url     = {https://arxiv.org/abs/2601.19634}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2601.19634](https://arxiv.org/abs/2601.19634)
- **PDF 链接**：[https://arxiv.org/pdf/2601.19634](https://arxiv.org/pdf/2601.19634)
