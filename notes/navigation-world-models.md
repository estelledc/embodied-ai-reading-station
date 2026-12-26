---
title: "Navigation World Models"
slug: navigation-world-models
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2412.03572"
venue: CVPR
year: 2025
era: frontier
num: 155
generated_at: 2026-07-01
---

## 一句话总结（TL;DR）

Navigation World Models（NWM，CVPR 2025）提出专为第一视角视觉导航设计的 10 亿参数条件扩散 Transformer（CDiT），通过将多帧历史视觉记忆从全局时空自注意力拆解为“目标帧自注意力 + 历史帧交叉注意力”，使计算开销对上下文帧数呈严格线性增长并降低约 $4\times$ FLOPs，支持在未知环境中通过交叉熵方法（CEM）零样本想象并规划满足动态约束的导航轨迹。

## 场景与核心痛点

给移动机器人一张终点照片（Goal-Conditioned Visual Navigation），让它在从未建图的陌生走廊或户外小径中走过去，现有两类主流路线各有明显软肋：

1. **端到端导航策略（如 GNM、ViNT、NoMaD）行为僵化**：这些模型把视觉编码与特定动作分布死绑在权重里。一旦现场临时增加运行时硬约束（例如“前方右侧施工禁止右转”“轮式底盘最大转向曲率受限”或“避开刚洒水的区域”），端到端黑盒策略无法在线插入新约束，只能重采数据微调。
2. **标准视频扩散模型（Full Spatiotemporal DiT）算不动在线轨迹搜索**：若改用动作条件视频世界模型，在推理时同时推演几十条候选路径来挑最优解，模型必须挂载较长的历史观测窗口（$m$ 帧上下文）才能记住刚刚路过的岔路口拓扑。然而标准三维时空 DiT 把 $m$ 帧历史与目标帧的全部潜块拼在一起做全局自注意力，单步去噪计算量按 $\mathcal{O}\left((m+1)^{2}\right)$ 二次方暴涨，根本无法支撑多候选闭环模型预测控制（MPC）。

## 方法拆解

NWM 用一套轻量高效的**条件扩散 Transformer（CDiT）**把“长历史视觉记忆”与“动作/时间双条件控制”装进 1B 参数规模，并在推理期直接耦合零样本轨迹优化器：

```text
历史 m 帧第一视角图像 {I_{τ-m+1}, ..., I_τ} ──► 冻结图像 VAE 编码器 ──► 历史上下文潜特征 K_ctx, V_ctx ∈ R^{(m·n) × d}
                                                                                     │ (固定复用，不重复去噪)
待预测目标帧带噪潜特征 X_t ∈ R^{n × d} ──► [ 目标帧空间自注意力 O(n²d) ] ──► [ 跨帧交叉注意力 O(m·n²d) ] ──► [ FFN ] × L 层
                                                      ▲                                   ▲
相对导航动作 a = (Δx, Δy, Δψ) + 时间跨度 Δt ──► 正弦频率编码 + MLP ──► AdaLN-Zero 缩放/偏移调制 (γ, β, α)
```

### 1. 平面位姿动作与可变时间偏移联合条件

不同于逐帧自回归固定步长生成，NWM 建模的是**跨任意时间跨度 $\Delta t$ 的受控状态跳转**。给定当前时刻 $\tau$ 及其之前的 $m$ 帧第一视角 RGB 序列，控制输入由两部分组成：
- **相对平面动作** $\mathbf{a} = (\Delta x, \Delta y, \Delta \psi) \in \text{SE}(2)$：描述机器人机身坐标系下的纵向推进、横向位移与航向偏角变化；
- **时间步偏移** $\Delta t \in \mathbb{R}$：允许模型直接跨越数秒跳帧预测关键路标画面，同时让没有机器人动作标签的海量人类第一视角视频（如 Ego4D，仅将 $\mathbf{a}$ 置空、保留 $\Delta t$ 条件）也能无缝混入训练集充当三维场景先验正则。

动作向量 $\mathbf{a}$、时间跨度 $\Delta t$ 与扩散噪声时间步 $k$ 分别经正弦位置编码与 MLP 映射后相加，生成每一层 Transformer 块的 `AdaLN-Zero` 通道缩放、偏移与门控系数。

### 2. 条件扩散 Transformer（CDiT）线性复杂度机制

每帧图像经预训练 VAE 压缩并分块为 $n$ 个空间 token（维度 $d$）。在标准全时空 DiT 与本文 CDiT 中，单层注意力的计算结构差异如下：

$$\text{Complexity} _ {\text{Full-DiT}} = \mathcal{O}\left((m + 1)^{2} n^{2} d\right)$$

$$\text{Complexity} _ {\text{CDiT}} = \mathcal{O}\left(n^{2} d + m \cdot n^{2} d\right) = \mathcal{O}\left((m + 1) n^{2} d\right)$$

CDiT 不再让 $m$ 帧历史 token 彼此之间反复重算双向注意力，而是把干净历史帧编码后仅作为交叉注意力（Cross-Attention）的 Key 与 Value 供当前待去噪目标帧的 $n$ 个 Query token 检索。这样复杂度对历史帧数 $m$ **严格降为一次线性关系**，而且在同一时刻评估多条不同候选动作轨迹时，历史上下文表征只需编码一次即可跨所有候选轨迹共享。

### 3. 最小可跟算例：CDiT vs 标准时空 DiT 注意力开销核算

设单帧 RGB 画面经 VAE 下采样与 $2 \times 2$ 分块后产出 $n = 256$ 个潜 token（对应 $16 \times 16$ 空间网格），导航模型挂载 $m = 4$ 帧历史上下文预测 1 帧未来画面：

1. **标准 Full-DiT**：将 $4 + 1 = 5$ 帧全部拼接为 $5 \times 256 = 1,280$ 个 token 做全局自注意力，单层 Query-Key 内积次数为：

$$N _ {\text{Full}} = 1,280 \times 1,280 = 1,638,400$$

2. **NWM 的 CDiT**：第一步仅对目标帧 $256$ 个 token 做帧内空间自注意力（$256 \times 256 = 65,536$ 次内积）；第二步用目标帧 $256$ 个 Query 对 $4 \times 256 = 1,024$ 个历史 token 做交叉注意力（$256 \times 1,024 = 262,144$ 次内积），单层总内积次数为：

$$N _ {\text{CDiT}} = 65,536 + 262,144 = 327,680$$

注意力矩阵计算量直接缩减为原来的 $327,680 / 1,638,400 = 1 / 5$（即 **$5.0\times$ 加速**；计入目标帧 FFN 同样只跑 $256$ 而非 $1,280$ 个 token 后，整网端到端实测 FLOPs 降低约 **$4\times$**）。若将记忆窗口拉长至 $m = 8$ 帧，注意力内积比更扩大至 $(9 \times 256)^{2} / (256^{2} + 8 \times 256^{2}) = 9.0\times$。

### 4. 基于想象画面的 CEM 独立规划与轨迹重排

给定终点目标图像 $I _ {\text{goal}}$，NWM 支持两种导航闭环用法：
- **外部策略轨迹重排（Policy Ranking）**：让现成扩散导航策略（如 NoMaD）一次采样 $K \in \lbrace 16, 32 \rbrace$ 条候选路径，用 NWM 逐一想象终点画面，选与 $I _ {\text{goal}}$ 感知特征距离最近的一条。
- **独立交叉熵规划（Standalone CEM Planning）**：完全抛开外部导航策略，直接在允许动作集合 $\mathcal{A} _ {\text{valid}}$（可随时动态写入“禁止左转”“限制速度”等硬规则）内用交叉熵方法（CEM）采样候选动作序列 $\mathbf{a} _ {1:H}$，通过 NWM 前向推演并迭代收缩高斯采样分布，最小化想象终点与目标图像的潜空间/感知距离（LPIPS / DreamSim）：

$$\mathbf{a} _ {1:H}^{\ast} = \arg\min _ {\mathbf{a} _ {1:H} \in \mathcal{A} _ {\text{valid}}} \; \mathcal{D} _ {\text{perc}}\left(\hat{I} _ {\tau + H}(\mathbf{a} _ {1:H}), \; I _ {\text{goal}}\right)$$

## 关键实验与消融

NWM 联合了 SCAND、TartanDrive、RECON、HuRoN 等多形态轮式/足式机器人导航数据及人类 Ego4D 视频进行训练，最大模型规模达 **1B 参数**。以下导航规划主实验数据核对自原论文（arXiv:2412.03572，CVPR 2025）Table 2（RECON 户外未知环境 2 秒目标图像条件导航，误差越低越好）：

| 导航方法 / 规划配置 | 是否依赖外部策略网络 | 绝对轨迹误差 ATE ($\downarrow$) | 相对位姿误差 RPE ($\downarrow$) |
| :--- | :--- | :--- | :--- |
| `GNM`（经典通用导航策略） | 是（直接回归轨迹） | $1.87$ | $0.73$ |
| `NoMaD`（扩散导航策略基线） | 是（单次采样执行） | $1.93 \pm 0.04$ | $0.52$ |
| `NWM + NoMaD (x16)`（16 候选想象重排） | 是（NoMaD 提议 + NWM 打分） | $1.83 \pm 0.03$ | $0.50$ |
| `NWM + NoMaD (x32)`（32 候选想象重排） | 是（NoMaD 提议 + NWM 打分） | $1.78 \pm 0.03$ | $0.48$ |
| **`NWM`（Standalone CEM 独立世界模型规划）** | **否（纯世界模型在线搜索）** | **$1.13 \pm 0.02$** | **$0.35 \pm 0.01$** |

**核心消融发现**：
1. **模型规模与无标签人类视频混训扩展律**：当 CDiT 参数量从百兆级扩展至 1B，并混入无动作标签的 Ego4D 视频联合训练后，未来画面预测的 FVD 与 LPIPS 呈单调下降趋势；尤其在机器人遇到“拐过墙角后是什么”的遮挡外推场景中，1B 模型能合理补全走廊延伸结构而非糊成色块。
2. **动态约束零样本适应**：在测试时临时强加“只许直行与右转”约束后，端到端策略频繁违规碰撞，而 Standalone NWM 直接在受限动作空间内通过 CEM 搜索出合法绕行轨迹。

## 失效边界与工程代价

1. **秒级在线 CEM 规划延迟难以应对突发高动态避障**：即便 CDiT 省去了 $4\times$ FLOPs，一轮 CEM 优化仍需在数轮迭代中对数十条候选轨迹做多步 1B 扩散去噪，单次重规划耗时处于秒级区间，无法在车载低功耗算力上直接跑进 $>10\text{ Hz}$ 应对突然窜出的行人。
2. **动作空间局限于二维平面 $\text{SE}(2)$**：$(\Delta x, \Delta y, \Delta \psi)$ 参数化假定智能体在近似局部平面上移动，未建模崎岖地形的俯仰/侧倾、上下多层楼梯的高程变化（6-DoF $\text{SE}(3)$）或“推开虚掩房门再通过”的接触式交互导航。
3. **长程未见地标的脑补误导风险**：当目标图像位于连续多个视野盲区之外、历史 $m$ 帧上下文完全不包含通往目标的视觉线索时，世界模型基于统计先验脑补出的走廊分支可能与真实建筑布局相悖，诱使局部 CEM 走入死胡同。

## 技术谱系与导读关联

- **上游基础**：骨干改造自扩散视觉架构 DiT，跨体态视频世界模型思想与 [UniSim](/papers/unisim/)、[GAIA-1](/papers/gaia-1/) 呼应，而在潜空间/想象轨迹上用 CEM 规划则是将强化学习中的模型预测控制（对比 [DreamerV3](/papers/dreamer-v3/)）推向了十亿参数像素级扩散模型。
- **横向对比**：[Cosmos Policy](/papers/cosmos-policy/) 在桌面灵巧操作中把动作塞进视频潜帧做直接策略与 Best-of-N 规划，而 NWM 则针对移动导航的长上下文记忆痛点专门设计了线性复杂度的 CDiT。
- **导读位置**：详见 [世界模型导读](../guide/ch15-world-models.md)。

## 原文信息

- **论文标题**：Navigation World Models
- **作者**：Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell, Yann LeCun（Meta FAIR / NYU / UC Berkeley）
- **发表会议**：CVPR 2025（arXiv:2412.03572）
- **链接**：[https://arxiv.org/abs/2412.03572](https://arxiv.org/abs/2412.03572)
