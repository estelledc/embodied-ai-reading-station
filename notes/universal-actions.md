---
title: "Universal Actions for Enhanced Embodied Foundation Models"
slug: universal-actions
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2501.10105"
venue: arXiv
year: 2025
era: frontier
num: 159
generated_at: 2026-07-14
---

# Universal Actions（UniAct）：用因果向量量化通用动作码本消除跨本体与人类视频预训练的负迁移

## 一句话总结（TL;DR）

针对多机器人与人类视频数据因**动作空间高度异构**（末端位姿增量、关节角、末端速度、双臂协同乃至无动作标签视频）而无法直接合训甚至引发严重负迁移的核心瓶颈，本文提出 **UniAct** 框架：利用因果视觉状态转移与多机器人物理动作联合监督，基于 Gumbel-Softmax 训练一个 256×128 维的**向量量化通用动作码本（Universal Action Codebook）**，再由各本体专属的轻量异构解码头还原底层电机指令。基于该共享动作中间语，仅 **0.5B 参数**的 `UniAct-0.5B` 在 [LIBERO](/papers/libero/) 130 项任务上超越 **14 倍参数量**的 `OpenVLA-7B` 达 **+17.2%**（超 [Octo](/papers/octo/) **+33.6%**），在 WidowX 真机 190 次评测中击败 `OpenVLA-7B` 与 `LAPA-7B`，且接入全新 AIRBOT 机械臂仅需 **约 1 小时**微调轻量解码头。

- **打破跨本体动作语义割裂与负迁移**：不强迫单臂、双臂、关节控制与末端控制机器人硬塞进同一套笛卡尔坐标向量，而是先抽象到与硬件解耦的 256 个原子通用动作词元，彻底消除混训时梯度互相打架的问题。
- **物理控制锚定的因果通用动作提取（优于纯视频 Latent Action）**：不同于 `LAPA` 等纯像素重构潜动作容易把背景光影变化或相机晃动误当成动作，UniAct 在提取帧间因果变化时引入已知机器人的真实控制解码损失联合约束，确保每个通用动作码字都具备明确的可执行物理因果语义。
- **冻结主干 + 即插即用异构解码器极速适配新硬件**：预训练完成后通用码本与 0.5B VLM 策略主干可直接冻结，面对预训练从未见过的新机械臂或 4 种不同控制接口，只需 100–250 条演示微调一个小 MLP 头即可快速上机。

---

## 场景与核心痛点

互联网图文能孕育出通用视觉语言基座，是因为无论来自哪个网站的图片和文字都共享统一的 RGB 像素空间与自然语言子词空间；但把 [Open X-Embodiment](/papers/open-x-embodiment/) 等数十个机器人数据集与海量人类操作视频合起来训练具身基座模型时，立刻撞上**动作空间异构性（Action Space Heterogeneity）**死结（论文 Section 1 & Section 2）：

1. **强行统一物理控制格式既丢数据又产生跨视角负迁移**：[OpenVLA](/papers/openvla/) 等模型为了合训多源数据，强制将所有轨迹对齐到“相机或基座系下的 7D 相对末端执行器位姿增量”。这不仅直接报废了只有关节角速度控制、双臂 14-DoF 协同或完全没有电机标签的人类第一视角视频，而且当两台机器人的相机架设方位不同（如一台正视、一台侧俯视）时，画面里完全相同的“伸手抓杯子”对应着正负号相反的 $\Delta x, \Delta y$ 标签，混在一起训练会产生剧烈的**负迁移（Negative Transfer）**，导致多源混训后性能甚至低于单源微调。
2. **多头分立训练（Separate Heads）无法在动作层共享运动结构**：另一种妥协（如部分多头策略网络）是给每台机器人挂独立的输出头、各算各的回归损失。由于输出空间之间没有任何显式结构约束，主干很难意识到“Franka 关节第 3 轴下压”与“WidowX 末端 $-\Delta z$ 靠近”在物理世界执行的是同一个原子逼近动作。
3. **纯无监督视频潜动作（Latent Actions，如 `LAPA`）缺乏电机因果性**：近期无动作预训练方法尝试用逆动力学自编码器从相邻帧 $(I _ {t}, I _ {t+k})$ 中压出离散潜变量来重建未来帧 $\hat{I} _ {t+k}$。然而画面像素变化不仅由机械手动作引起，还混杂着背景行人走动、阴影闪烁与物体惯性滚动；没有真实控制信号锚定的潜码本只解释“像素怎么变”，下游微调映射回真实关节力矩/位置时经常失灵。

---

## 方法拆解

### 1. UniAct 三模块架构与张量尺寸链路（论文 Section 3, Figure 2）

UniAct 在 **28 个异构数据源**（涵盖末端位置、末端速度、关节位置、双臂控制与无标签视频，如 660 万帧 `Language Table`、28,933 条 [BridgeData V2](/papers/bridgedata-v2/) 等，见论文 Table 5）上分两阶段构建系统，核心实例化模型 **`UniAct-0.5B`** 以轻量级 **[LLaVA-OneVision](/papers/llava-onevision/)-0.5B**（`SigLIP` + `Qwen2-0.5B`）为视觉-语言主干：

| 核心组件 | 关键结构与规模参数 | 输入张量形状 | 输出张量形状与物理角色 |
| :--- | :--- | :--- | :--- |
| **1. 通用动作提取器**（仅训练/对齐阶段） | 视觉特征差分编码器 + Gumbel-Softmax 量化器 | 当前帧与未来第 $t+k$ 帧 $(\mathbf{I} _ {t}, \mathbf{I} _ {t+k})$ | 帧间因果转移分布 $\to$ 选出码本中的通用动作向量 $\mathbf{u} _ {t} \in \mathbb{R}^{128}$ |
| **2. 共享通用动作码本 $\mathcal{C}$** | 离散向量量化字典 **$K = 256, D = 128$** | 离散索引 $z _ {t} \in \lbrace 1, \dots, 256 \rbrace$（或软权重 $\mathbf{w} _ {t}$） | 跨本体共享原子行为嵌入 $\mathbf{u} _ {t} \in \mathbb{R}^{128}$（每步仅 8 bit 信息瓶颈） |
| **3. 共享 VLM 策略主干** | **`LLaVA-OneVision-0.5B`**（约 5 亿参数） | 当前单帧/视角画面 $\mathbf{I} _ {t}$ + 自然语言指令 $l$ | 预测 256 个通用动作码字的对数几率 $\boldsymbol{\ell} _ {t} \in \mathbb{R}^{256} \to \hat{\mathbf{u}} _ {t} \in \mathbb{R}^{128}$ |
| **4. 本体专属异构解码器 $\mathcal{D} _ {m}$** | 每种机器人接口 $m$ 独立挂一个轻量 MLP | 通用动作 $\hat{\mathbf{u}} _ {t} \in \mathbb{R}^{128}$ + 本体状态/视觉上下文 $\mathbf{s} _ {t}^{(m)}$ | 第 $m$ 台机器人的原生硬件控制指令 $\hat{\mathbf{a}} _ {t}^{(m)} \in \mathbb{R}^{d _ {m}}$ |

两阶段“先铸造通用动作词典、再统一预训练与分头解码”的完整数据流如下：

```text
【阶段 A：构建物理锚定的通用动作码本 C ∈ R^{256 × 128} (融合有动作机器人 + 无动作跨视角视频)】
  当前帧 I_t, 未来帧 I_{t+k} ──► 视觉编码与因果转移提取器 E_ext(I_t, I_{t+k}) ──► Logits ℓ ∈ R^{256}
                                                                                       │
                                                        Gumbel-Softmax 可微向量量化查询码本 C (256×128)
                                                                                       ▼
                                                                             通用动作 u_t ∈ R^{128}
                                              ┌────────────────────────────────────────┴───────────────────────────────┐
                                              ▼ [自监督因果视觉预测分支: 适用全部 28 个数据源]                          ▼ [物理动作锚定分支: 适用有标签机器人源]
                                    基于 (I_t, u_t) 预测未来帧特征 z_{t+k}                                   各本体专属轻量 MLP 解码器 D_m(u_t, s_t^{(m)})
                                    (剥离静态背景，只让 u_t 编码状态变化)                                    ──► 监督回归 WidowX 7D 位姿 / Franka 关节等真实动作!

【阶段 B：0.5B 具身基座预测通用动作 + 异构硬件翻译部署】
  实时画面 I_t + 语言指令 l ──► UniAct-0.5B (LLaVA-OneVision-0.5B) ──► 选出码字 u_t ∈ R^{128}
                                                                             │
                         ┌───────────────────────────────────────────────────┼───────────────────────────────────────────────────┐
                         ▼                                                   ▼                                                   ▼
               D_WidowX (轻量 MLP)                                 D_Franka (轻量 MLP)                             D_AIRBOT (新接入，仅训 1 小时!)
         ──► 7D 相对末端位姿控制                              ──► LIBERO 仿真连续控制                         ──► 单臂 4 种接口 / 双臂 14-DoF 控制
```

### 2. 核心数学机制：Gumbel-Softmax 可微量化与双源因果监督损失

#### （1）Gumbel-Softmax 离散码本可微重参数化（论文 Section 3.1）

设通用动作码本包含 $K = 256$ 个可学习原型向量 $\mathcal{C} = \lbrace \mathbf{e} _ {1}, \mathbf{e} _ {2}, \dots, \mathbf{e} _ {K} \rbrace$，每个原型维度 $D = 128$。提取器（或阶段 B 的 VLM 策略）输出未归一化分类得分 $\boldsymbol{\ell} = (\ell _ {1}, \dots, \ell _ {K}) \in \mathbb{R}^{K}$。如果直接取不可导的 $\arg\max _ {i} \ell _ {i}$，下游视觉重构与异构电机解码器的梯度将无法回传更新提取器。

UniAct 采用 **Gumbel-Softmax** 松弛：独立采样标准均匀随机变量 $U _ {i} \sim \operatorname{Uniform}(0, 1)$ 构造 Gumbel 噪声 $g _ {i} = -\log(-\log(U _ {i}))$，在温度系数 $\tau > 0$ 下计算可微软分配权重 $w _ {i}$ 并加权合成通用动作嵌入 $\mathbf{u} _ {t}$：

$$w _ {i} = \frac{\exp\!\left((\ell _ {i} + g _ {i}) / \tau\right)}{\sum _ {j = 1}^{K} \exp\!\left((\ell _ {j} + g _ {j}) / \tau\right)}, \qquad \mathbf{u} _ {t} = \sum _ {i = 1}^{K} w _ {i} \, \mathbf{e} _ {i} \in \mathbb{R}^{128}$$

训练过程中采用直通估计器（Straight-Through Gumbel-Softmax）或退火降低温度 $\tau$：前向传播逼近独热（One-Hot）离散码字选择以强制收紧信息瓶颈，反向传播则沿平滑 Softmax 梯度更新提取器与码本矩阵 $\mathcal{C}$。

#### （2）因果视觉预测 + 异构物理动作联合监督目标（论文 Section 3.1 & Section 3.2）

为了让提取出的 $\mathbf{u} _ {t}$ 既能利用无标签视频，又绝不退化成“背景光影噪声码”，阶段 A 同时最小化两项互补损失：

$$\mathcal{L} _ {\text{StageA}} = \left\lVert \mathcal{P} _ {\text{vis}}\!\left(\Phi _ {v}(\mathbf{I} _ {t}), \, \mathbf{u} _ {t}\right) - \operatorname{sg}\!\left(\Phi _ {v}(\mathbf{I} _ {t+k})\right) \right\rVert _ {2}^{2} + \sum _ {m = 1}^{M} \mathbb{I} _ {\text{act}}^{(m)} \, \lambda _ {m} \left\lVert \mathcal{D} _ {m}\!\left(\mathbf{u} _ {t}, \mathbf{s} _ {t}^{(m)}\right) - \mathbf{a} _ {t}^{(m)} \right\rVert _ {2}^{2}$$

各项物理职责一目了然：
1. **第一项（因果未来特征预测）**：预测器 $\mathcal{P} _ {\text{vis}}$ 已经拿到了完整的当前帧特征 $\Phi _ {v}(\mathbf{I} _ {t})$（其中 $\operatorname{sg}(\cdot)$ 表示停止梯度以防表征坍缩）。因为静态桌面背景在 $\Phi _ {v}(\mathbf{I} _ {t})$ 里全都有，容量极其受限（仅 $\log _ {2} K = 8\text{ bits}$）的瓶颈码字 $\mathbf{u} _ {t}$ 被迫不去编码任何静态背景，只全力编码**从 $t$ 到 $t+k$ 时刻发生的动态物理变化**；
2. **第二项（异构真实控制锚定）**：凡是带有真实动作标签 $\mathbf{a} _ {t}^{(m)} \in \mathbb{R}^{d _ {m}}$ 的第 $m$ 类机器人数据源（指示函数 $\mathbb{I} _ {\text{act}}^{(m)} = 1$），同步通过该本体专属的轻量 MLP 解码器 $\mathcal{D} _ {m}$ 回归底层真实控制量。这相当于给 256 个通用码字打上了严格的“物理可执行性钢印”——任何与机械手真实施力无关的视觉伪影都无法降低第二项误差，从而被排挤出码本。

进入阶段 B 后，冻结通用动作提取器与码本 $\mathcal{C}$，提取器为全部 28 个异构数据源统一标出伪真值通用码字索引 $z _ {t}^{\ast} \in \lbrace 1, \dots, 256 \rbrace$：`LLaVA-OneVision-0.5B` 主干以交叉熵统一学习从 $(\mathbf{I} _ {t}, l)$ 预测通用动作索引 $z _ {t}^{\ast}$，同时与各本体轻量解码器 $\mathcal{D} _ {m}$ 端到端对齐连续控制精度。

### 3. 最小手算算例：8-Bit 语义瓶颈压缩比账本与 Gumbel-Softmax 前向采样

1. **为什么 $256 \times 128$ 码本能逼出跨本体共享语义？（比特率信息瓶颈手算）**
   - 在 [OpenVLA](/papers/openvla/) 中，单步 7-DoF 动作直接离散为 7 个 256 分箱 token，每步向主干索取的信息量为 $7 \times \log _ {2}(256) = 7 \times 8 = \mathbf{56\text{ bits}}$；如果双臂 14-DoF 则高达 $\mathbf{112\text{ bits}}$。如此宽的通道足以让主干偷懒死记硬背某台特定机械臂第 4 个关节的私有偏置角；
   - 在 **UniAct** 中，无论后端接的是 7D WidowX 末端位移还是 14D AIRBOT 双臂关节，主干在每个决策步选出一个通用码字所能传递的离散信息上限严格锁死在：

$$I _ {\text{bottleneck}} = \log _ {2}(K) = \log _ {2}(256) = \mathbf{8\text{ bits}}$$

   - 这 **$56\text{ bits} \to 8\text{ bits}$（压缩比 $7:1$，双臂下 $14:1$）** 的窄门就是迫使多机器人产生正迁移的物理机关：8 比特根本塞不下各机器人的私有运动学冗余，主干只能用这 256 个槽位编码跨 28 个数据源共有的高频原子动作意图（如“向目标上方悬停逼近”“垂直下探闭合夹爪”），再把补齐 32 位浮点硬件几何参数的脏活交给各本体专属的轻量 MLP 解码器 $\mathcal{D} _ {m}(\mathbf{u} _ {t}, \mathbf{s} _ {t}^{(m)})$。
2. **三码字简化版 Gumbel-Softmax 数值走通**：设玩具码本大小 $K = 3$，当前步网络输出 logits $\boldsymbol{\ell} = [2.0, \, 1.0, \, -1.0]$，某次前向采得 Gumbel 扰动 $\mathbf{g} = [0.1, \, -0.2, \, 0.0]$，取温度 $\tau = 0.5$：
   - 叠加噪声并除以温度：$[(\ell _ {i} + g _ {i}) / \tau] = [(2.0 + 0.1)/0.5, \; (1.0 - 0.2)/0.5, \; (-1.0 + 0.0)/0.5] = [4.2, \; 1.6, \; -2.0]$；
   - 取指数：$\exp(4.2) \approx 66.686$，$\exp(1.6) \approx 4.953$，$\exp(-2.0) \approx 0.135$，总和 $Z = 71.774$；
   - 归一化软权重：$\mathbf{w} = [66.686 / 71.774, \; 4.953 / 71.774, \; 0.135 / 71.774] \approx \mathbf{[0.929, \; 0.069, \; 0.002]}$。此时反向传播对三个码字均有平滑非零梯度（主梯度集中在 1 号原子动作，次梯度兼顾邻近的 2 号动作）；而推理部署去掉噪声直接取 $\arg\max \boldsymbol{\ell} = 1$，零随机抖动输出确定性码字 $\mathbf{e} _ {1} \in \mathbb{R}^{128}$。

---

## 关键实验与消融

论文用仅 **0.5B 参数**的 `UniAct-0.5B` 正面迎战参数量大 **14 倍**的 `OpenVLA-7B`、纯视频潜动作大模型 `LAPA-7B`（同样 7B，需在 Bridge 数据集全参微调约 2K 步才能上机）以及跨本体扩散基线 [Octo](/papers/octo/)。

### 1. LIBERO 130 任务仿真与 WidowX 真机 190 回合全面评测（论文 Section 4.2 & 4.3）

| 评测平台与任务规模 | 对比基线（参数量） | **`UniAct-0.5B`（本文，0.5B）表现** | 核心对比结论 |
| :--- | :--- | :--- | :--- |
| **[LIBERO](/papers/libero/) 全套 5 子集**（`Spatial` / `Object` / `Goal` / `Long` / `LIBERO-90`，共 **130 项任务** × 20 次试验） | `OpenVLA-7B`（7B）、`Octo`（93M） | 各子集全面领先（`Object` 约 87%，`Spatial`/`Goal` 约 77%，`Long` 约 70%） | **5 套总平均成功率比 14 倍大的 `OpenVLA-7B` 高出 +17.2%，比 `Octo` 高出 +33.6%** |
| **WidowX 真机泛化评测**（涵盖视觉、运动、物理、语义泛化与语言接地 5 大维度共 **19 项任务、190 次真机试验**） | `OpenVLA-7B`（7B）、`LAPA-7B`（7B 潜动作基线） | 在**视觉干扰、运动位姿变化与物理泛化**三大轴上显著击败 `OpenVLA-7B` 与 `LAPA-7B` | 在最吃大模型容量的语义泛化与语言接地上，**0.5B 小底座亦追平 7B `OpenVLA`** |

两个极具说服力的实验现象：
1. **为什么 0.5B 能反杀 7B `LAPA`？** `LAPA-7B` 虽然也在大规模视频上学离散潜动作，但它的潜码本完全靠像素重建驱动，缺乏真实机器人动作解码锚定，导致微调到 WidowX 真机精细抓取时动作因果映射不准；而 `UniAct-0.5B` 的码本在阶段 A 就受多本体真实电机解码器约束，证明**“物理锚定的通用动作表征”比单纯堆大主干参数更关键**。
2. **消除负迁移实证**：论文对比发现，将异构控制接口与跨视角数据不加通用动作抽象直接塞进常规基线合训时，跨源梯度冲突甚至会拉低基础模型得分；换用 Universal Action 中间层后，混入的数据源越多（包括人类与跨视角操作视频），下游控制成功率单调上升。

### 2. 全新未见本体 AIRBOT 跨 4 种控制接口极速适配与双臂扩展（论文 Section 4.4）

为检验通用动作空间接入全新硬件的真实工程成本，作者拿来一台预训练 28 个数据源中**完全没见过**的 `AIRBOT` 机械臂，冻结 `UniAct-0.5B` 通用码本与提取主干，仅训练新挂载的轻量异构解码头 $\mathcal{D} _ {\text{AIRBOT}}$：

- **单臂 4 种截然不同的底层控制接口盲测**：分别用 **100 条演示**测试 `相对末端位置（Rel EEF）`、`绝对末端位置（Abs EEF）`、`相对关节角（Rel Joint）` 与 `绝对关节角（Abs Joint）` 四种接口。原本绑定末端增量的 `OpenVLA-7B` 与 `Octo` 在切到绝对关节角等异构接口时严重水土不服，而 `UniAct-0.5B` 仅用 **约 1 小时**微调专属 MLP 头就在全部 4 类接口上稳定收敛并大幅领先。
- **双臂 14-DoF 协同迁移**：在双臂 `AIRBOT` 协同操作任务上（每任务采集 **250 条演示**微调双臂解码头），同样验证了单臂为主预训练出的通用动作词典可顺畅迁移驱动双臂协调控制。

---

## 失效边界与工程代价

1. **8-Bit 单一离散码字的高维灵巧操作信息瓶颈**：每步从 $K = 256$ 个码字里挑一个（仅 8 比特信息），对“平移+开合夹爪”的 6-DoF/7-DoF 刚性夹爪机械臂恰到好处；但如果扩展到 **20+ 自由度五指灵巧手（Dexterous Hand）**（如同时用拇指食指搓转瓶盖、无名指小指托住瓶身），单步 256 个离散原子类别根本无法无损承载二十几个独立指关节的并发微动组合，势必需要升级为多码本残差量化（RQ-VAE）或连续潜向量。
2. **“画面几乎不动但力矩剧变”的纯接触力控盲区**：阶段 A 的通用动作提取器完全依赖前后视觉帧 $(\mathbf{I} _ {t}, \mathbf{I} _ {t+k})$ 提取状态转移。在擦拭桌面污渍、拧紧已到底的螺丝或精密轴孔柔顺按压等**等长施力（Isometric Force Application）**阶段，机械手像素位置在 $k$ 帧内几乎零位移（$\mathbf{I} _ {t} \approx \mathbf{I} _ {t+k}$），但底层力矩/阻抗指令正在剧烈变化；纯视觉提取器会把这类关键施力步全部坍缩进同一个“静止码字”，丢失力控动态（需融合触觉/力矩模态如本站 [MLA](/papers/mla/) 或 [Tactile-VLA](/papers/tactile-vla/) 才能破解）。
3. **跨形态物理拓扑鸿沟尚未验证**：论文实验中的 28 个预训练源与下游 WidowX / Franka / AIRBOT 全部属于桌面操作臂（Manipulation）范畴。四足运动（如 [ANYmal](/papers/anymal/) 高频步态平衡）、无人机姿态控制或自动驾驶转向油门与机械臂抓取几乎不存在共享的视觉-运动基元，同一套 256 码本难以横跨轮式、足式与操作臂。
4. **并非“零样本免采集”上新机**：尽管把新机器人接入成本降到了“100–250 条演示 + 1 小时训 MLP 解码头”，但由于码字 $\mathbf{u} _ {t}$ 本身不含具体机器人的连杆长度与关节零位定义，面对一台全新构型机械臂**不可能做到零条演示直接开环上电控制**。

---

## 技术谱系与导读关联

- **多机器人数据规模化的关键拼图**：[Open X-Embodiment](/papers/open-x-embodiment/)、[DROID](/papers/droid/) 与 [RH20T](/papers/rh20t/) 解决了多机器人数据“存成同一种文件格式”的问题，却没解决“动作标签物理含义冲突”的问题；**UniAct** 在模型内部建立跨本体动作中间语（Universal Action IR），是真正榨干异构数据集与无标签人类视频价值的核心桥梁。
- **与三类相关 VLA 路线的精准切分**：
  - **对比空间几何增强 [SpatialVLA](/papers/spatialvla/)**：SpatialVLA 用自适应高斯分位数改造**末端三维几何网格**（仍假定输出是 3D 平移 + 3D 旋转 + 夹爪）；UniAct 则更进一步，连**关节角、末端速度与双臂控制接口差异**一并用可学习 VQ 码本 + 异构解码头抹平。
  - **对比动作离散化 [VQ-BeT](/papers/vq-bet/) 与 [π0-FAST](/papers/pi0-fast/)**：VQ-BeT 与 FAST 主要针对给定动作空间做高保真压缩分词；UniAct 的 VQ 码本则是专门为**跨本体对齐与借力无动作视频**而设计的因果语义瓶颈。
  - **对比大规模异构合训 [π0](/papers/pi0/) / [π0.5](/papers/pi05/)**：π 系列靠 3B 主干 + 300M 连续流匹配动作专家硬吃多机器人动作向量（通过补零对齐最大维度）；UniAct 证明显式引入通用动作中间层后，仅 0.5B 模型就能高效跑通跨本体正迁移。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)** 与 **[Ch21: 具身数据集与基准全景](../guide/ch21-datasets.md)** 的交汇处。

---

## 原文信息

- **论文标题**：Universal Actions for Enhanced Embodied Foundation Models
- **作者**：Jinliang Zheng, Jianxiong Li, Dongxiu Liu, Yinan Zheng, Zhihao Wang, Zhonghong Ou, Yu Liu, Jingjing Liu, Ya-Qin Zhang, Xianyuan Zhan（清华大学智能产业研究院 AIR、北京邮电大学、理想汽车等）
- **发表会议**：IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025（2025 年 1 月公开于 arXiv）
- **论文链接**：https://arxiv.org/abs/2501.10105
- **项目主页与代码**：https://2toinf.github.io/UniAct/ （GitHub: `2toinf/UniAct`）

```bibtex
@inproceedings{zheng2025universal,
  title     = {Universal Actions for Enhanced Embodied Foundation Models},
  author    = {Zheng, Jinliang and Li, Jianxiong and Liu, Dongxiu and Zheng, Yinan and Wang, Zhihao and Ou, Zhonghong and Liu, Yu and Liu, Jingjing and Zhang, Ya-Qin and Zhan, Xianyuan},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2501.10105}
}
```
