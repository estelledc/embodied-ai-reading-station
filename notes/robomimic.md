---
title: >-
  What Matters in Learning from Offline Human Demonstrations for Robot
  Manipulation
slug: robomimic
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2108.03298'
venue: CoRL
year: 2021
era: classic
num: 33
generated_at: 2026-07-01T00:00:00.000Z
---

# robomimic：离线人类操作演示中算法、分布与表征关键因素的系统实证与基准

## 一句话总结（TL;DR）

robomimic 构建了涵盖 $5$ 级复杂度操作任务与 **熟练单人（PH）、多人异构混合（MH）、机器策略重放（MG）** 三类离线数据分布的标准化基准，对 $6$ 种主流模仿学习与离线强化学习算法（BC、**BC-RNN**、HBC、IRIS、**BCQ**、**CQL**）展开严格控制变量实证，推翻了“离线 RL 普遍优于行为克隆”的固有认知——证明在非马尔可夫、窄流形的人类遥操轨迹上 BCQ/CQL 全面溃败（在 `Transport` 与 `Tool Hang` 上低至 $0.0\% \sim 7.3\%$），而兼具**观测历史记忆（LSTM）、混合高斯（GMM）多峰动作头与图像随机裁剪增强**的简单 **BC-RNN** 才是统治级基线（`Transport-PH` 达 $71.3\%$，图像版 `Tool Hang-PH` 达 $67.3\%$）。

---

## 场景与核心痛点

在连续控制离线强化学习领域（如基于 MuJoCo 奔跑机器人的 D4RL 基准），学术界曾形成一条广泛流传的经验共识：“纯行为克隆（Behavioral Cloning, BC）受复合误差拖累表现平庸，带保守价值约束的离线强化学习（如 BCQ、CQL）显著更强。”然而，当研究者试图把这套结论搬到**由人类操作员通过 3D SpaceMouse 或 VR 手柄采集的机械臂精密操作演示**上时，却频繁遭遇复现崩盘与结论打架：

1. **机器重放缓冲区（RL Replay Buffer）与真实人类遥操的统计分布截然不同**：D4RL 等基准里的离线数据是由马尔可夫神经网络策略叠加高斯探索噪声生成的，状态空间覆盖宽且严格满足单步马尔可夫性；而真实人类遥操作不仅**轨迹流形极窄（几乎全是贴近成功路径的正样本，极少覆盖偏离后的反例边界）**，还带有强烈的**非马尔可夫时间相关性**（人的犹豫停顿、手腕微调惯性、当前处于长程任务第几阶段的心智状态均无法从单帧静止画面读出），多人共同采数时更会引入剧烈的**多模态路径分叉（Multi-Modality）**。
2. **评估协议碎片化掩盖了真正起效的工程变量**：不同论文各自挑选仿真任务、混用低维特权物体位姿与高维相机像素、甚至只挑单一种子历史最高点汇报分数，导致社区分不清某篇新算法的涨点究竟来自复杂的价值正则项，还是仅仅因为悄悄加了几个像素的数据增强或几帧历史窗口。

robomimic 不以发明新花哨损失函数为目的，而是通过严格的单一变量控制，把**数据来源分布（PH vs MH vs MG）$\times$ 算法家族（模仿 vs 离线 RL）$\times$ 架构细节（历史记忆、动作分布头、视觉增强、模型挑选准则）**彻底拆开称重，并开源了后来成为整个具身模仿学习默认评测台的标准数据集与代码库。

---

## 方法拆解

### 1. 五级任务难度阶梯与三类离线数据分布（PH / MH / MG）

基准底层基于 [robosuite](/papers/robosuite/)（MuJoCo 物理引擎，$20\text{ Hz}$ 末端笛卡尔相对位姿增量 + 夹爪开合连续控制，$\mathbf{a} _ t \in [-1, 1]^{7}$ 或双臂 $\mathbb{R}^{14}$），并配套 $3$ 项真实机械臂操作任务（`Coffee` 装胶囊咖啡、`Threading` 细针穿孔、`Can` 真机抓放）。五个核心仿真任务构成从短程抓放到亚毫米长程双臂装配的严密阶梯：

- **`Lift`**（抬起桌面小立方块，基础诊断级） $\to$ **`Can`**（抓取易拉罐放入对应目标分格） $\to$ **`Square`**（抓取带方孔螺母精准对准套入方柱，容差数毫米） $\to$ **`Transport`**（双机械臂长程协作：一臂掀箱盖取出锤子递交给另一臂，同时清走目标区杂物并将锤子放入目标箱，超长时域） $\to$ **`Tool Hang`**（先将立架底座精准插入桌面极紧配小孔组装成支架，再拿起带小圆孔的扳手挂上支架细横杆，亚毫米级长程极难任务）。

针对上述任务，robomimic 构造了三套性质迥异的离线数据集：
1. **PH（Proficient-Human，熟练单人专家集）**：由 $1$ 名高熟练度人类操作员使用 3D SpaceMouse 连续采集 **$200$ 条**干净流畅的成功演示。
2. **MH（Multi-Human，多操作员异构混合集）**：由 **$6$ 名操作熟练度分三档**的采集员——$2$ 名熟练（`Better`）、$2$ 名中等（`Okay`）、$2$ 名生疏（`Worse`），每人各采 $50$ 条汇成 **$300$ 条**轨迹（并在 `Square` 与 `Can` 上额外拆出各档子集及刻意让同一初始状态拥有左右两套对称动作的 `Paired` 多峰诊断集）。
3. **MG（Machine-Generated，机器策略生成集）**：保存在线 SAC 强化学习训练过程中的多个中间 checkpoint 采样轨迹（如 `Lift-MG` 取 $5$ 个阶段共 $1,500$ 条，`Can-MG` 取 $13$ 个阶段共 $3,900$ 条），复刻传统离线 RL 基准中“随机噪声 + 次优探索 + 专家”的马尔可夫混合分布。

```
[三维对照实验矩阵: 5 级任务 (Lift → Can → Square → Transport → Tool Hang) + 3 项真机任务]
  │
  ├─ 数据分布轴: PH (200条单人专家) | MH (300条 6人三档熟练度混合多峰) | MG (1500~3900条 SAC 机器回放)
  ├─ 观测模态轴: Low-Dim (特权物体 6D 位姿 + 本体关节) vs Image (外部 RGB + 腕部 RGB 84×84 + 本体)
  └─ 受测六算法: BC (无记忆 MLP) | BC-RNN (LSTM) | HBC (分层) | IRIS (潜变量目标规划) | BCQ | CQL (离线 RL)

[BC-RNN 统治级基线的三大核心组件流水线]
  过去 T=10 帧多视角图像 (84×84) ──► 随机像素平移裁剪 (Random Crop 76×76, 破除静态坐标过拟合)
                                  ──► ResNet-18 + Spatial Softmax 二维关键点特征 + 本体状态拼接
                                  ──► 双层 LSTM 时序编码器提取非马尔可夫历史隐状态 h_t
                                  ──► M=5 混合高斯动作头 GMM: p(a_t | h_t) = Σ α_m N(μ_m, σ_m^2)
                                  ──► 推理期低噪声抽样 (σ_eval = 10^-4) 锁定高置信单峰动作输出
```

### 2. BC-RNN 击败离线 RL 与朴素 BC 的三大核心机制与手算算例

同台评测的 $6$ 类算法涵盖：单帧前馈行为克隆 **BC**、循环时序行为克隆 **BC-RNN**、高低两级分层模仿 **HBC**、结合目标状态变分自编码与动作价值评估的 **IRIS**，以及把策略约束在行为分布附近的 **BCQ** 和对分布外动作施加下界惩罚的 **CQL**。实验表明，要在人类操作轨迹上训出强策略，决定成败的是以下三项机制：

1. **观测历史记忆（LSTM，默认窗口 $T = 10$ 步）消解人类非马尔可夫性**：当人类握着螺母悬停在柱子正上方微调对准时，连续多帧视觉观测几乎静止，单帧 MLP 无法区分“刚开始对准需继续下压”与“刚发生卡滞需微微抬起”，而长度 $T = 10$（对应 $0.5\text{ s}$ 运动历史）的 LSTM 隐状态 $\mathbf{h} _ t$ 能隐式推断出人类操作员的速度趋势与当前所处的子阶段。反观 BCQ 与 CQL 依赖单步时序差分自举（Bellman Backup）：在仅有回合末稀疏奖励 $r \in \lbrace 0, 1 \rbrace$、且缺乏失败负样本锚定价值下界的长时域（$400 \sim 700$ 步）人类窄流形数据上，Q 函数估计误差逐层累积发散，导致策略彻底崩溃。
2. **混合高斯模型（GMM）动作头破解多人多峰“均值碰撞”**：使用 $M$ 个高斯分量（默认 $M = 5$）参数化条件动作分布，以负对数似然（NLL）替代均方误差（MSE）训练：

$$p _ \theta(\mathbf{a} _ t \mid \mathbf{h} _ t) = \sum _ {m=1}^{M} \alpha _ m(\mathbf{h} _ t) \, \mathcal{N}\left(\mathbf{a} _ t \,\middle|\, \boldsymbol{\mu} _ m(\mathbf{h} _ t), \, \boldsymbol{\sigma} _ m^2(\mathbf{h} _ t)\right), \quad \mathcal{L} _ {\text{GMM}}(\theta) = -\log p _ \theta(\mathbf{a} _ t \mid \mathbf{h} _ t)$$

   其中混合权重满足 $\alpha _ m(\mathbf{h} _ t) \ge 0$ 且 $\sum _ {m=1}^{M} \alpha _ m(\mathbf{h} _ t) = 1$。在测试部署期，robomimic 引入**低噪声评估采样（Low-Noise Evaluation）**——将预测出的各分量标准差 $\boldsymbol{\sigma} _ m$ 乘以极小缩放系数（如 $10^{-4}$）后再按权重 $\alpha _ m$ 采样，既保留了随机抽选某一合法绕行模态的能力，又消除了高斯尾部采样带来的末端高频抖动。
3. **像素平移随机裁剪（Random Crop / Pixel-Shift）封死背景记忆捷径**：训练视觉策略时，将 $84 \times 84$ 相机画面随机裁剪为 $76 \times 76$ 子图送入带 **Spatial Softmax**（直接输出特征图二维期望坐标点而非全局池化丢弃空间位置）的 ResNet-18。

**最小多峰均值死锁与随机裁剪样本空间手算算例**：
- **为什么多人混合数据用 MSE 会撞柱子，而 GMM 不会？** 在 `Square` 任务中，设柱芯位于横向坐标 $y = 0$，障碍半径为 $1.5\text{ cm}$。在对称初始状态 $\mathbf{s} _ 0$ 下，习惯左手绕行的操作员给出横向速度 $a^{(1)} = +3.0\text{ cm/s}$，习惯右手绕行的操作员给出 $a^{(2)} = -3.0\text{ cm/s}$，两类轨迹在 MH 数据集中各占 $50\%$。
  - 若使用**确定性 MLP 或单峰高斯（MSE 损失）**：目标函数 $J(a) = 0.5(a - 3.0)^2 + 0.5(a + 3.0)^2 = a^2 + 9.0$ 对 $a$ 求导置零得唯一最优解 $a^{\star} = \mathbf{0.0\text{ cm/s}}$——策略把左右绕行平均成了正对柱芯直撞上去的死锁动作！
  - 若使用 **$M = 2$ 的 GMM 头**：网络输出 $\alpha _ 1 = \alpha _ 2 = 0.5$、$\mu _ 1 = +3.0$、$\mu _ 2 = -3.0$；部署期令 $\sigma _ {\text{eval}} = 10^{-4}$ 抽样时，策略以 $0.5$ 概率干净输出 $+3.0\text{ cm/s}$、以 $0.5$ 概率干净输出 $-3.0\text{ cm/s}$，绝不落入 $a = 0$ 的非法均值禁区。
- **随机裁剪打散静态像素过拟合账本**：在仅 $200$ 条人类轨迹中，初始桌面背景几乎静止，无增强 CNN 极易记住“当机械臂阴影压住画面第 $(42, 51)$ 号像素时闭合夹爪”。将 $84 \times 84$ 随机裁成 $76 \times 76$ 时，横纵两轴各有 $84 - 76 + 1 = 9$ 个整数像素平移位，每一帧图像在空间上派生出 $9 \times 9 = \mathbf{81}$ 种不同绝对像素坐标的等价视图，强迫 Spatial Softmax 提取夹爪与螺母之间的**相对位移矢量**。

---

## 关键实验与消融

所有实验统一执行 $3$ 个随机种子，在训练全程定期跑 $50$ 次环境闭环 rollout，统计最优 checkpoint 成功率均值 $\pm$ 标准差（%）。

### 1. 低维状态观测下六大算法在人类演示（PH / MH）与机器数据（MG）上的全面对决（原文 Table 1 & MG 表）

| 数据集与分布类型 | BC（无记忆） | **BC-RNN（本文基线）** | BCQ（离线 RL） | CQL（离线 RL） | HBC（分层 BC） | IRIS（潜目标+Q） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Lift (PH，单人专家)** | $100.0 \pm 0.0$ | **$100.0 \pm 0.0$** | $100.0 \pm 0.0$ | $88.7 \pm 0.9$ | $38.0 \pm 7.5$ | $100.0 \pm 0.0$ |
| **Can (PH)** | $95.3 \pm 1.9$ | $98.0 \pm 0.9$ | $86.7 \pm 2.5$ | $0.7 \pm 0.9$ | — | **$100.0 \pm 0.0$** |
| **Square (PH，毫米套孔)** | $78.7 \pm 1.9$ | **$84.0 \pm 0.0$** | $50.0 \pm 4.9$ | $5.3 \pm 2.5$ | $82.6 \pm 0.9$ | $78.7 \pm 2.5$ |
| **Transport (PH，双臂长程)** | $17.3 \pm 2.5$ | **$71.3 \pm 6.6$** | $7.3 \pm 3.3$ | $0.0 \pm 0.0$ | $48.6 \pm 3.8$ | $41.3 \pm 3.4$ |
| **Tool Hang (PH，极难装配)** | $29.3 \pm 0.9$ | $19.3 \pm 5.0$ | $0.0 \pm 0.0$ | $0.0 \pm 0.0$ | **$30.0 \pm 7.1$** | $11.3 \pm 2.5$ |
| **Can (MH，$6$ 人混合多峰)** | $86.0 \pm 4.3$ | **$100.0 \pm 0.0$** | $62.7 \pm 8.2$ | $22.0 \pm 5.7$ | $91.3 \pm 2.5$ | $92.7 \pm 0.9$ |
| **Square (MH，$6$ 人混合)** | $52.7 \pm 6.6$ | **$78.0 \pm 4.3$** | $14.0 \pm 4.3$ | $0.7 \pm 0.9$ | $60.7 \pm 5.0$ | $52.7 \pm 5.0$ |
| **Transport (MH，$6$ 人双臂)** | $11.3 \pm 2.5$ | **$65.3 \pm 7.4$** | $2.6 \pm 0.9$ | $0.0 \pm 0.0$ | $14.0 \pm 1.6$ | $10.7 \pm 0.9$ |
| *Lift (MG，SAC 机器数据)* | *$65.3 \pm 2.5$* | *$70.7 \pm 3.4$* | *$91.3 \pm 1.9$* | *$64.0 \pm 2.8$* | *$47.3 \pm 4.1$* | ***$96.0 \pm 1.6$*** |
| *Can (MG，SAC 机器数据)* | *$64.7 \pm 3.4$* | *$68.7 \pm 2.5$* | ***$75.3 \pm 0.9$*** | *$1.3 \pm 0.9$* | *$40.7 \pm 3.4$* | *$48.0 \pm 6.5$* |

这张总表一次性澄清了三项颠覆性事实：
1. **离线 RL 在人类演示与机器数据上的两极反转**：在底部的 SAC 机器生成数据（`Lift-MG`、`Can-MG`）上，离线 RL 代表 BCQ（$91.3\% / 75.3\%$）与 IRIS（$96.0\%$）确实如 D4RL 文献所言大幅击败了 BC 与 BC-RNN；然而一旦切回真实人类遥操数据（PH 与 MH），**CQL 在 `Can/Square/Transport/Tool Hang` 上几乎全线归零（$0.0\% \sim 5.3\%$），BCQ 在 `Transport-MH` 与 `Tool Hang-PH` 上同样崩溃至 $2.6\%$ 与 $0.0\%$**！这铁证了此前离线 RL 的成功高度依赖马尔可夫策略随机探索出的宽状态覆盖。
2. **时序记忆在长程与多人混合数据上的决定性统治力**：在双臂长程 `Transport (PH)` 上，仅给 BC 加上 LSTM 历史记忆（BC-RNN），成功率就从 **$17.3\%$ 暴涨至 $71.3\%$（净增 $+54.0$ 个百分点）**；在难度更高的 $6$ 人混合 `Transport (MH)` 上，BC-RNN（**$65.3\%$**）更是领先所有其他模仿与离线 RL 算法超过 **$51$ 个百分点**。

### 2. 高维图像观测评测与关键组件消融量化（原文 Table 2、Table 3 & Section 4.4）

- **图像视觉输入（Table 3，外部相机 + 腕部相机 RGB）反超低维特权状态**：切换到像素输入后，**BC-RNN** 在 `Can-PH`（$96.0\%$）、`Square-PH`（**$82.0\%$** vs 无记忆 BC $62.0\%$、BCQ $50.0\%$、CQL $5.3\%$）、`Transport-PH`（**$70.0\%$** vs BC $18.7\%$、BCQ $0.0\%$）上几乎追平低维真值状态；更惊人的是在最难的 **`Tool Hang (PH)` 上，图像版 BC-RNN 冲上 $67.3 \pm 4.1\%$（远超低维状态版的 $19.3\%$ 以及无记忆图像 BC 的 $20.0\%$、BCQ 的 $3.3\%$）**——原因是腕部近距高维图像直接呈现了扳手挂孔与支架横杆的局部边缘对齐关系，比压缩成单一刚体中心四元数的低维向量更容易拟合精细接触几何。
- **三大视觉与数据消融的精确掉点幅度**：
  1. **剥离像素平移随机裁剪（`– Rand`）**：仿真图像策略在 `Square` 上相对性能暴跌 **$47\%$**，在 `Transport` 上相对暴跌 **$35\%$**；在**真实机械臂 `Can` 抓放实验**中，去掉随机裁剪直接令真机成功率从 **$73.3\%$ 断崖跌落至 $26.7\%$**（掉点达 $-46.6$ 个百分点）。
  2. **剥离腕部第一视角相机（`– Wrist`）**：`Square` 相对掉点 $9\%$，而需要双臂近距交接对准的 `Transport` 相对性能暴跌 **$43\%$**。
  3. **次优生疏操作员数据抗噪（Table 2 `Square-Worse`）**：仅用最生疏两名新手的数据训练时，无记忆 BC 仅 $20.0 \pm 5.9\%$、BCQ 仅 $3.3 \pm 0.9\%$，而配齐 GMM 头与 LSTM 历史的 BC-RNN 依然拿到了 **$67.3 \pm 4.1\%$**；但在刻意构造同态反向双分支的极端诊断集 `Square-Paired` 上，BC-RNN 从 $84.0\%$ 滑落至 $44.7\%$，定量标出了有限分量 GMM 建模复杂多峰分布的天花板。

---

## 失效边界与工程代价

1. **验证集离线损失（Validation Loss）与在线闭环成功率严重背离的模型选择死结**：论文揭示了一个极其棘手的工程痛点——训练中后期策略在留出验证演示集上的 L2 误差或 GMM 负对数似然仍在下降或早已过拟合反弹，与真实环境闭环 rollout 成功率**不存在单调对应关系**（用最低验证损失挑出的权重，闭环成功率经常比峰值权重低 $20\% \sim 40\%$）。仿真里还能靠每 $50$ 个 epoch 跑 $50$ 次环境试跑硬挑最优权重，但在无法成百上千次自动重置试跑的**真实机器人**上，如何离线挑选最优 checkpoint 至今仍是悬而未决的难题。
2. **单步 GMM 无法根治高维长时域轨迹级多模态分叉**：$M = 5$ 的对角协方差 GMM 只能刻画单步瞬时动作的多峰性，无法保证连续几十步动作在时间轴上锁定同一条拓扑分支（因此在视觉版 `Transport-MH` 上 BC-RNN 仍跌至 $42.0\%$，在 `Square-Paired` 上跌至 $44.7\%$）——这一确切瓶颈直接催生了两年后在完全相同的 robomimic 数据集上刷榜的 [Diffusion Policy](/papers/diffusion-policy/)（将视觉 `Transport-MH` 从 $42\%$ 推至 $89\%$，`Tool Hang-PH` 从 $67\%$ 推至 $95\%$）。
3. **窄专家流形下的零恢复能力**：由于 PH 人类轨迹几乎不含失手掉物后的重抓样本，一旦外部扰动把物体推离专家演示管状邻域，纯模仿的 BC-RNN 没有全局价值函数引导回归，只能陷入分布外乱动。
4. **单任务孤立训练缺乏跨任务语义接口**：robomimic 原生设定为“一任务一数据集一权重”，不包含自然语言指令条件或跨场景零样本泛化机制（后续由同团队升级为 [LIBERO](/papers/libero/) 与 [RoboCasa](/papers/robocasa/)）。

---

## 技术谱系与导读关联

- **具身操作模仿学习的“分水岭基准”**：robomimic 终结了 2021 年以前操作模仿学习各自造环境自说自话的局面，它开源的 `Lift / Can / Square / Transport / Tool Hang`（PH 与 MH）HDF5 数据集此后成为检验**几乎所有新型动作生成架构**的第一标准试金石：
  - 隐式能量模型 **[IBC](/papers/ibc/)**、k-means 离散聚类 + 残差 Transformer **[BET](/papers/bet/)** 与向量量化 **[VQ-BeT](/papers/vq-bet/)**；
  - 连续条件去噪扩散 **[Diffusion Policy](/papers/diffusion-policy/)** 及一步蒸馏加速版 **[Consistency Policy](/papers/consistency-policy/)**；
  - 针对长程精细双臂装配提出 CVAE 动作分块的 **[ACT-ALOHA](/papers/act-aloha/)**。
- **导读章节联动**：本篇是本站导读 [Ch14：模仿学习](../guide/ch14-imitation-learning.md) 的实证基石，同时直接连通 [Ch13：扩散策略](../guide/ch13-diffusion-policy.md)（理解为何必须从 BC-RNN 的 GMM 头升级到动作块扩散）、[Ch16：强化学习基础](../guide/ch16-rl-basics.md)（理解离线 RL 为什么在人类窄流形非马尔可夫轨迹上失灵）与 [Ch21：数据集全景](../guide/ch21-datasets.md)（对照其底层仿真器 [robosuite](/papers/robosuite/) 与大规模生成式扩展 [RoboCasa](/papers/robocasa/)）。

---

## 原文信息

- **标题**：What Matters in Learning from Offline Human Demonstrations for Robot Manipulation
- **作者**：Ajay Mandlekar, Danfei Xu, Josiah Wong, Soroush Nasiriany, Chen Wang, Rohun Kulkarni, Li Fei-Fei, Silvio Savarese, Yuke Zhu, Roberto Martín-Martín
- **会议**：5th Annual Conference on Robot Learning (CoRL), PMLR Vol. 164, 2021（Stanford University & UT Austin & NVIDIA）
- **链接**：[arXiv:2108.03298](https://arxiv.org/abs/2108.03298) · [项目主页与文档](https://robomimic.github.io/) · [GitHub 仓库](https://github.com/ARISE-Initiative/robomimic)

```bibtex
@inproceedings{mandlekar2021matters,
  title     = {What Matters in Learning from Offline Human Demonstrations for Robot Manipulation},
  author    = {Mandlekar, Ajay and Xu, Danfei and Wong, Josiah and Nasiriany, Soroush and Wang, Chen and Kulkarni, Rohun and Fei-Fei, Li and Savarese, Silvio and Zhu, Yuke and Mart{\'\i}n-Mart{\'\i}n, Roberto},
  booktitle = {Proceedings of the 5th Conference on Robot Learning (CoRL)},
  year      = {2021},
  url       = {https://arxiv.org/abs/2108.03298}
}
```
