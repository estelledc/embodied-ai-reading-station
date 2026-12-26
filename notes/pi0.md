---
title: 'π₀: A Vision-Language-Action Flow Model for General Robot Control'
slug: pi0
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
task: optional
来源: 'https://arxiv.org/abs/2410.24164'
venue: arXiv
year: 2024
era: frontier
num: 47
generated_at: 2026-07-01T00:00:00.000Z
---

# π₀：3B VLM 语义主干 + 300M 流匹配动作专家的跨本体机器人基础模型

## 核心贡献（TL;DR）

早期视觉-语言-动作模型（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）把连续关节指令硬切成 256 个离散词表 token 逐个自回归解码，既受量化精度限制，又卡在 3–5 Hz 低推理频率，做不了叠衣服、装鸡蛋盒这类 50 Hz 连续灵巧活；而擅长高频连续分块的 [Diffusion Policy](/papers/diffusion-policy/) 和 [ACT](/papers/act-aloha/) 又只有几千万参数，缺乏互联网视觉语言常识，困在单机器人单任务里。

Physical Intelligence 提出的 **$\pi_0$**（Black et al., 2024）将两者架构级合一：以预训练 **PaliGemma-3B** 承载多视角图像与语言指令前缀，通过**分块因果注意力（Blockwise Causal Attention）** 挂载一个独立权重的 **300M 流匹配动作专家（Action Expert）**，经 **10 步前向 Euler 积分**一次生成未来 $H = 50$ 步连续动作块（板载 RTX 4090 总耗时仅 **73 ms**，支撑 **50 Hz** 控制环）。配合 **7 种机器人构型、68 类灵巧任务、超 10,000 小时（9.03 亿自采时间步 + 9.1% 开源 OXE）** 的“多样性预训练 $\to$ 高质量后训练（Pre-train + Post-train）”两阶段配方，$\pi_0$ 首次在单一模型范式下跑通了长达 5–20 分钟的移动洗衣折叠、餐桌清理与纸盒折装。

---

## 场景与核心痛点

### 1. 为什么同数据混合下 OpenVLA 仍做不好高频灵巧任务？

考虑论文测试的两类典型长程灵巧场景：**餐桌清理（Table Bussing）** 需要看懂薄塑料杯与粘在垃圾上的餐叉，把餐具归入餐盘箱、垃圾归入垃圾桶（强依赖 VLM 开放语义）；**衣物折叠（Laundry Folding）** 需要双臂以 **50 Hz** 连续协调捏起皱成一团的 T 恤领口、抖平、折袖、对折堆叠（强依赖毫米级平滑连续控制）。

论文在**完全相同的跨形态预训练数据混合**上做了严格同算力对照（Fig. 7），暴露出既有路线的结构性天花板：

| 技术路线 | 代表模型 | 优势 | 在灵巧长程任务上的结构性死穴 |
| :--- | :--- | :--- | :--- |
| **离散自回归 VLA** | RT-2, OpenVLA (7B) | 继承互联网 VLM 视觉语义常识 | 若输出 $H=50$ 步 $\times 14$ 维双臂动作需串行解码 **700 个 token**，延迟达数秒；只能退回单步解码，高频接触剧烈抖动 |
| **小规模连续扩散/分块** | Octo (93M), ACT, DP | 支持连续动作块（Chunking）与多峰分布 | 无十亿级预训练 VLM 初始化，93M 容量在万小时异构数据上严重欠拟合，听不懂细粒度子指令 |

结论非常明确：瓶颈不在“要不要用 VLM”，而在**不能让 VLM 用吐文字的方式逐 token 吐高频电机指令**。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：π₀ 跨本体基础模型总体框架](../papers/pi0/images/img_000.jpg)

*图 1：$\pi_0$ 总体框架——融合多源开源数据集与 7 种异构机器人万小时灵巧数据，基于 PaliGemma VLM 主干与流匹配动作专家输出 50 Hz 连续动作块。*

![Figure 2：预训练通用恢复能力与后训练精细叠衣任务链](../papers/pi0/images/img_001.jpg)

*图 2：移动洗衣完整长程链路——预训练赋予模型跨姿态抓衣与失误恢复能力，高质量后训练进一步对齐平整折叠动作。*

![Figure 3：PaliGemma VLM 主干与 300M Action Expert 双专家架构图](../papers/pi0/images/img_002.jpg)

*图 3：$\pi_0$ 模型内部计算图——图像与语言走 VLM 权重分支，本体状态 $\mathbf{q} _ t$ 与带噪动作块 $\mathbf{A} _ t^{\tau}$ 走独立 Action Expert 权重分支，仅在多头自注意力层通过分块掩码交互。*
<!-- paper-figures:end -->

### 1. 跨本体统一输入输出与双专家 MoE 架构（Transfusion 式耦合）

为了把单臂（UR5e 7 维、Franka 8 维）、双臂（ALOHA / ARX / 双 UR5e 14 维）和移动双臂（非完整底盘 16 维、全向底盘 17 维）塞进同一个网络，$\pi_0$ 将所有本体关节状态 $\mathbf{q} _ t$ 和单步动作 $\mathbf{a} _ t$ **右侧补零对齐到统一最大维度 $D_a = 18$**（缺失相机槽位用零图加注意力掩码屏蔽），预测动作块张量维度固定为 $\mathbf{A} _ t = [\mathbf{a} _ t, \dots, \mathbf{a} _ {t+H-1}] \in \mathbb{R}^{50 \times 18}$。

受多模态混合模型 Transfusion 启发，$\pi_0$（总参数量 **3.3B**）在同一深度 Transformer 的每一层维护**两套独立的前馈与投影权重（Mixture-of-Experts by Modality）**，仅在自注意力层拼接 QKV 交互：

```text
Block 1（视觉+语言前缀）: 2~3 路 RGB 图像 [N_img, d_vlm] + 指令文本 ℓ [N_txt, d_vlm] ──► PaliGemma VLM 专家权重 (3B)
Block 2（本体感受中间块）: 18 维对齐关节状态 q_t 经线性投影 ──► [1, d_exp]             ──► Action Expert 权重 (~300M)
Block 3（流匹配动作后缀）: H=50 步带噪动作 A_t^τ + 正弦流时间 φ(τ) 经 MLP ──► [50, d_exp] ──► Action Expert 权重 (~300M)
                               │
                               ▼ 三分块因果自注意力（Block 1 & 2 KV Cache 算 1 次，Block 3 循环 10 步 Euler 积分）
                         线性输出头映射最后 50 个 token ──► 速度向量场 v_θ(A_t^τ, o_t) ∈ ℝ^{50 × 18}
```

#### 为什么必须切成三块并设计分块因果掩码（Blockwise Causal Mask）？

设输入序列按顺序排成三块：$B_1 = [\text{Images}, \ell]$，$B_2 = [\mathbf{q} _ t]$，$B_3 = [\mathbf{a} _ t^{\tau}, \dots, \mathbf{a} _ {t+49}^{\tau}]$。掩码规则为：**块内全双向注意力，块间严格单向因果（前块绝不能看后块）**：
1. **$B_1$ 绝不能看 $B_2, B_3$（保护 VLM 预训练分布）**：PaliGemma 在互联网图文预训练时从未见过关节角和高斯噪声动作 token；若开全双向注意力让图像 token 去 attend 随机噪声 $\mathbf{A} _ t^{\tau}$，VLM 中间层激活分布会被严重污染。
2. **$B_2$ 单独成块且不看 $B_3$（压榨 10 步积分的 KV Cache 极限速度）**：在同一次控制推理中，流匹配要迭代 10 步更新 $B_3$，但当前时刻的图像、文本（$B_1$）和关节状态（$B_2$）**完全不变**！把 $B_1, B_2$ 与 $B_3$ 单向隔离后，$B_1 \cup B_2$ 数百个 token 的 Key/Value 只需在步前算 **1 次（耗时 14 + 32 = 46 ms）** 并锁进显存缓存；后续 10 步流积分每次只需重算末尾 **50 个动作 token** 的轻量级后缀（10 步合计仅 **27 ms**）！

### 2. 条件流匹配（CFM）公式体系、时间步偏置采样与手算算例

*(符号方向约定核对：按 arXiv:2410.24164 论文正文公式，令 $\tau = 0$ 为纯高斯噪声端、$\tau = 1$ 为干净示范动作端；注：官方开源库 `openpi` 代码实现将时间轴翻转记为 $t = 1 \to 0$，即速度取反并用 $-\delta$ 递减积分，两者代数与几何轨迹完全等价。下文严格采用论文正文 $\tau: 0 \to 1$ 记号保持导数与积分符号自洽。)*

给定示范动作块 $\mathbf{A} _ t \in \mathbb{R}^{50 \times 18}$ 与标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，在流时间 $\tau \in [0, 1]$ 上构造线性插值带噪动作块：

$$\mathbf{A} _ t^{\tau} = \tau \mathbf{A} _ t + (1 - \tau) \boldsymbol{\epsilon}$$

该插值轨迹对 $\tau$ 的导数即从噪声指向真实动作的**条件目标速度场** $\mathbf{u}(\mathbf{A} _ t^{\tau} \mid \mathbf{A} _ t) = \frac{d \mathbf{A} _ t^{\tau}}{d \tau} = \mathbf{A} _ t - \boldsymbol{\epsilon}$。动作专家预测速度向量场 $\mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{o} _ t)$，最小化均方误差：

$$\mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {(\mathbf{o} _ t, \mathbf{A} _ t) \sim \mathcal{D},   \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),   \tau \sim p(\tau)} \left[ \Vert \mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{o} _ t) - (\mathbf{A} _ t - \boldsymbol{\epsilon}) \Vert _ 2^2 \right]$$

#### 偏置向高噪声端的 Shifted Beta 时间步采样 $p(\tau)$

不同于图像生成常用的均匀采样或 Logit-Normal 中间偏置，$\pi_0$ 从截断偏移 Beta 分布采样 $\tau \in [0, s]$（截断上限 $s = 0.999$）：

$$u \sim \text{Beta}(1.5,   1.0), \quad \tau = s \cdot (1 - u) \in [0,   0.999]$$

因为 $\text{Beta}(1.5, 1.0)$ 的概率密度为 $f(u) = 1.5 \sqrt{u}$（偏向 $u \to 1$），变换后 $\tau$ 的密度为 $p(\tau) = \frac{1.5}{s} \sqrt{1 - \tau / s}$，**显著向低 $\tau$（高噪声起点 $\tau \to 0$）倾斜**：
- 在 $\tau = 0$（纯噪声）处密度为 $1.5 / 0.999 \approx 1.50$；在 $\tau = 0.75$（接近干净动作）处密度降至 $1.5 \times \sqrt{0.25} \approx 0.75$；且从不采样 $\tau > 0.999$（因为在 $\tau \approx 1$ 处噪声极小，网络只需恒等输出当前输入即可猜中动作，梯度对 10 步粗步长 Euler 积分毫无帮助）。

#### 10 步前向 Euler 推理与最小手算算例

推理时初始化 $\mathbf{A} _ t^0 = \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，以固定步长 $\delta = 0.1$ 从 $\tau = 0$ 迭代 10 步至 $\tau = 1.0$：

$$\mathbf{A} _ t^{\tau + \delta} = \mathbf{A} _ t^{\tau} + \delta \cdot \mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{o} _ t), \quad \tau \in \lbrace 0,   0.1,   0.2,   \dots,   0.9 \rbrace$$

**最小手算验证**：设单关节目标动作 $a_t = +0.6 \text{rad}$，推理初始抽到噪声 $a_t^0 = \epsilon = -0.4 \text{rad}$。理想速度场恒为 $v = a_t - \epsilon = 0.6 - (-0.4) = +1.0 \text{rad}$。
- 第 1 步（$\tau: 0 \to 0.1$）：$a_t^{0.1} = -0.4 + 0.1 \times 1.0 = -0.3 \text{rad}$（恰等于 $0.1 \times 0.6 + 0.9 \times (-0.4)$）；
- 第 5 步后（$\tau = 0.5$）：$a_t^{0.5} = -0.4 + 5 \times 0.1 \times 1.0 = +0.1 \text{rad}$；
- 第 10 步后（$\tau = 1.0$）：$a_t^{1.0} = -0.4 + 10 \times 0.1 \times 1.0 = +0.6 \text{rad}$，精确抵达目标示范角度！
在 50 Hz 双臂平台上，模型开环执行该 50 步动作块的前 **25 步（0.5 s）** 后重新观测推理（**不使用** ACT 的 Temporal Ensembling，因跨多峰流采样做指数加权平均反而会抹平灵巧操作所需的干脆发力并拉低成功率）。

### 3. 万小时数据重加权与“Pre-train + Post-train”两阶段配方

1. **跨数据集幂律重加权（$n^{0.43}$）**：预训练混合包含 **9.03 亿步（903M timesteps）** PI 自采 68 任务灵巧数据与开源 OXE/Bridge/DROID（占总采样权重的 **9.1%**），合计超 **10,000 小时**。为防止数据量过大的单一机器人-任务组合淹没稀有任务，对样本数为 $n$ 的组合按 $w \propto n^{0.43}$ 做次线性重加权，并混入约 **2 秒粒度**的子轨迹短指令标注。
2. **两阶段分工逻辑**：
   - **Pre-training（700k 步，广覆盖 + 含纠错恢复）**：喂入包含操作失误、掉落重抓、非标准姿态的嘈杂多样数据，教模型掌握物理常识与**偏离轨迹后的自我恢复（Recovery）**；
   - **Post-training（每任务 5–100+ 小时流畅精标数据）**：在特定高难长程任务上微调，教模型收敛到干净利落的最优叠衣/折盒策略。只做 Post-train 不做 Pre-train 会像纯 BC 一样错一步就卡死；只做 Pre-train 零样本上机则动作拖沓不够精细。

---

## 关键实验与消融

论文从板载实时延迟（Table I）、同数据零样本基座对比（Fig. 7）、高层语言跟随（Fig. 9）、小样本新任务微调（Fig. 11）与 5–20 分钟复杂长程精通任务（Fig. 13）五个维度进行了实机验证（来源：arXiv:2410.24164 Table I & Section VI）：

### 1. 板载 RTX 4090 单次控制推理延迟拆解（Table I）

| 推理阶段（输入 3 路 RGB + 文本 + $\mathbf{q} _ t$，输出 $50 \times 18$ 动作块） | 实测耗时 | 占板载总耗时比例 |
| :--- | :---: | :---: |
| **3 路图像 ViT 编码器前向** | 14 ms | 19.2% |
| **VLM 视觉-语言前缀 + $\mathbf{q} _ t$ 单次前向（写入 KV Cache）** | 32 ms | 43.8% |
| **Action Expert 10 步 Flow Euler 后缀积分（复用 KV Cache）** | 27 ms（单步仅 2.7 ms） | 37.0% |
| **板载（On-board GPU）总延迟** | **73 ms** | **100%**（小于 0.5 s 执行窗的 15%） |
| **移动底盘无线局域网（Off-board Wi-Fi）总延迟** | **86 ms**（+13 ms 通信） | 满足 50 Hz 开环分块实时控制 |

### 2. 核心实机评测与对照消融结论

| 实验维度 | 对照基线（每任务 10 次真机评估） | 核心定量/定性结果 |
| :--- | :--- | :--- |
| **同数据混合物零样本评测（Fig. 7，5 项真机任务）** | OpenVLA-7B（同混合物 160k 步）、Octo-93M（320k 步）、$\pi_0$-small（470M 无 VLM 初始化） | $\pi_0$（700k 主模型及 **160k 同算力对齐版**）在叠 T 恤与简单收餐桌上接近满分，全面大幅碾压同数据 OpenVLA 与 Octo；470M $\pi_0$-small 亦击败 7B OpenVLA，直接证明**连续流动作块架构**是胜负手 |
| **细粒度语言跟随与高层 VLM 协同（Fig. 9）** | $\pi_0$ vs $\pi_0$-small（无预训练 VLM，改用 DistilBERT + 独立 ViT + DiT） | 接入每 2 秒发子指令的高层策略（$\pi_0$-HL / 人类指令）后，$\pi_0$ 成功率大幅跃升，而无 VLM 初始化的 $\pi_0$-small 因听不懂中间语义无法从高层规划获益 |
| **少样本新任务微调（Fig. 11，如放保鲜盒进微波炉、换卷纸）** | Scratch ACT / Diffusion Policy、微调 OpenVLA / Octo | 仅用 **1 小时**新任务演示微调预训练 $\pi_0$，即可超越用 **5 小时**数据从头训练的 ACT 与 Diffusion Policy |
| **5–20 分钟长程精通任务（Fig. 13：烘干机取衣→折叠堆叠、折纸箱、装鸡蛋）** | Scratch $\pi_0$（无预训练直接训精标数据）、Zero-shot $\pi_0$ | 完整 `Pre-train + Post-train` 在所有高难任务上平均得分 **> 50%**，对于预训练完全未见过的“平铺纸板折成快递箱”，无预训练 Scratch 版本几乎完全失败 |

---

## 失效边界与工程代价

1. **半秒开环执行窗（25 步 @ 50 Hz）对突发高频接触扰动反应滞后**：为避免 Temporal Ensembling 对多峰动作的过度平滑，$\pi_0$ 每次推理后开环走完 16–25 步（0.5–0.8 s）才重新看图推理；若在 0.2 s 时人手突然抽走目标或发生硬碰撞卡阻，剩余 0.3 s 内低层关节 PD 控制器仍会盲追旧轨迹。
2. **陌生开放家庭环境的场景外（OOD）泛化仍受限**：$\pi_0$ 的高成功率建立在“每个复杂精通任务单独做 Post-training 专用权重”且评测环境与训练桌面/房间分布相近的前提下；若把移动机器人直接推进**从未采过数据的陌生真实住宅**执行多房间家务，纯靠 $\pi_0$ 的隐式指令跟随仍会迷失子步骤（这一短板直接催生了续作 [π₀.₅](/papers/pi05/)）。
3. **9.03 亿步私有灵巧数据与多卡训练门槛**：开源 OXE 数据仅占预训练混合权重的 9.1%，核心多模态恢复能力高度依赖 PI 自建规模化双臂遥操产线采集的万小时高帧率数据，学术界单实验室难以从零复刻全量预训练数据栈。

---

## 技术谱系与导读关联

- **两条主干的合流点**：把 **[Ch12: 开源 VLA 生态](../guide/ch12-openvla-vlas-mla.md)**（OpenVLA 的十亿级 VLM 视觉语言底座）与 **[Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)**（Diffusion Policy / Flow Matching 的高频连续多峰动作块）正式合流为**流匹配 VLA 基础模型**。
- **直系衍生三叉戟**：
  1. **离散训练提速**：[π₀-FAST](/papers/pi0-fast/) 用离散余弦变换（DCT）+ BPE 把 50 步高频动作块压成几十个频域离散 token，使自回归预训练收敛提速 $5\times$；
  2. **开放世界陌生家庭泛化**：[π₀.₅](/papers/pi05/) 将 FAST 离散预训练、高层子任务显式文本生成与低层 Flow Matching 动作专家合一，攻克陌生家庭长程泛化；
  3. **开源社区轻量化**：[SmolVLA](/papers/smolvla/) 将这套“VLM 主干 + 100M Flow Matching 动作专家 + 异步推理”浓缩进单消费级显卡可跑的 450M 开源架构。

---

## 文献信息

```bibtex
@article{black2024pi0,
  title   = {$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control},
  author  = {Kevin Black and Noah Brown and Danny Driess and Adnan Esmail and Michael Equi and Chelsea Finn and Niccolo Fusai and Lachy Groom and Karol Hausman and Brian Ichter and Szymon Jakubczak and Tim Jones and Liyiming Ke and Sergey Levine and Adrian Li-Bell and Mohith Mothukuri and Suraj Nair and Karl Pertsch and Lucy Xiaoyang Shi and James Tanner and Quan Vuong and Anna Walling and Haohuan Wang and Ury Zhilinsky},
  journal = {arXiv preprint arXiv:2410.24164},
  year    = {2024},
  url     = {https://arxiv.org/abs/2410.24164}
}
```

- **arXiv**：[2410.24164](https://arxiv.org/abs/2410.24164)
- **官方开源权重与代码库（openpi）**：`https://github.com/Physical-Intelligence/openpi`
