---
title: "Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning"
slug: meta-world
topic: dataset-eval
difficulty: ⭐⭐
status: deep-read
来源: papers/meta-world/paper.md
venue: CoRL
year: 2019
era: founder
num: 26
generated_at: 2026-06-25
---

# Meta-World：多任务与元强化学习机械臂操作的 50 任务基准

## 一句话总结（TL;DR）

Meta-World 在 MuJoCo 中基于统一的 7-DoF Sawyer 机械臂、统一的 **39 维状态观测与 4 维末端增量动作接口**、以及值域对齐至 $[0, 10]$ 的可组合稠密奖励，构建了 **50 个具有质变物理交互差异（非参数变化）的操作任务**与 ML1 / MT10 / MT50 / ML10 / ML45 分级协议；系统评测 7 种主流多任务与元强化学习算法后揭示：**单任务 SAC 能 100% 解出全部 50 题，但 50 任务联合训练峰值成功率暴跌至 38.5%，未见新任务元适应最高仅 39.9%**，一举将“跨任务梯度冲突与多任务容量扩展瓶颈”确立为核心研究问题。

---

## 场景与核心痛点

2019 年前后，元强化学习（Meta-RL，如 MAML、$\text{RL}^2$、PEARL）论文井喷，纷纷宣称智能体学会了“几步试错即可快速适应全新任务”。然而审视当时的测试环境，整个领域陷入了两个极端盲区：

1. **窄参数化变体（Parametric Variation Only）制造虚假泛化**：绝大多数元 RL 实验只在同一个运动任务内部改一个连续标量——例如让二维平面点或 HalfCheetah 猎豹朝不同目标速度 $v _ {\text{goal}} \in [0, 3]\text{ m/s}$ 奔跑。策略只需在隐变量里回归一个一维速度系数就能拿满分，根本没有学会跨越不同物理接触拓扑的通用操作技能。
2. **无共享结构的异构游戏杂烩（如 Atari 57 游戏）阻断正迁移**：另一极端是同时训打砖块、吃豆人和下围棋——像素语义、物理动力学与动作空间毫无交集，学 A 任务直接冲毁 B 任务（严重负迁移），无法用来检验机器人技能复用。

机器人操作真正需要的考场必须同时具备**横向非参数差异（Non-Parametric Variation，如按压按钮、拉开抽屉、拧水龙头、扣篮、敲钉子在接触力学与轨迹拓扑上截然不同）**与**底层物理共享结构（同一只机械臂的伸手靠近 Reach $\to$ 姿态对准 Align $\to$ 施力交互 Act 原语）**。Meta-World 正是为此打造的第一套标准化多任务与元强化学习操作试金石。

![Meta-World 50 项桌面机械臂操作任务全景（涵盖推、抓放、铰链旋转、滑轨抽拉、孔轴插装与工具使用）](../papers/meta-world/images/img_006.jpg)

---

## 方法拆解

### 1. 非参数任务族 $\times$ 参数化位姿随机化的双层任务分布

Meta-World 在 MuJoCo 物理引擎中统一采用 Rethink Robotics **Sawyer 7-DoF 机械臂**配平行夹爪，构建了 50 个单任务均可被独立 SAC 解决的桌面任务 $\mathcal{T} = \lbrace T _ 1, \dots, T _ {50} \rbrace$。每个任务定义为马尔可夫决策过程元组 $T _ i = (\mathcal{S}, \mathcal{A}, P _ i, R _ i, H, \gamma)$（回合上限 $H = 500$ 步）：
- **任务间（横向非参数变化）**：涵盖平面推扫（`push`、`sweep`）、三维抓放（`pick-place`、`basketball`）、旋转铰链（`door-open`、`faucet-turn`）、平移滑轨（`drawer-open`、`window-open`）、窄公差插装（`peg-insert-side`）与复合工具操作（`hammer`）。部分任务对在特定方向上存在动作轨迹交集（如向前关抽屉与向前推木块），为跨任务正迁移留出物理桥梁。
- **任务内（纵向参数变化）**：每道任务内部对物体初始三维坐标 $\mathbf{o} _ 0$ 与目标位置 $\mathbf{g}$ 施加连续均匀采样随机化。原文专门指出：若固定每种任务的初始物体坐标不变，多任务或元学习网络会直接偷看第 1 帧物体坐标 $(x _ 0, y _ 0)$ 当作隐式哈希表背诵题号，彻底绕开试错适应机制。

### 2. 统一 39 维观测、4 维动作与 $[0, 10]$ 组合有界奖励契约

为让单一神经网络架构无需更换输入输出头即可通吃全部 50 个任务，Meta-World 实施了严格的张量与量纲标准化：

```text
观测向量 s_t ∈ ℝ^39 (单帧 + 前一帧差分隐含速度):
  ├─ 当前帧状态 (18 维): 末端 3D 位置 e_t (3) + 夹爪归一化开度 g_t (1)
  │                     + 物体1 位置与四元数 (7) + 物体2 位置与四元数 (7, 单物体任务补 0)
  ├─ 前一帧状态 (18 维): 上述 18 维在 t-1 时刻的历史快照 (免除显式状态差分噪声)
  └─ 目标三维位置 (3 维): g ∈ ℝ^3 (仅 MT 多任务模式可见; ML 元学习模式置零隐藏, 逼迫试错探索!)
                                    │
                                    ▼ 策略网络 π_θ(a_t | s_t, z)
动作向量 a_t ∈ [-1, 1]^4: 末端三维笛卡尔位移增量 (Δx, Δy, Δz) + 夹爪开合力矩指令 (经底层 IK/PD 跟踪)
```

**跨任务奖励尺度对齐公式**：多任务联合优化中最常见的工程事故是“奖励幅度差十倍导致梯度被单一高分任务绑架”。Meta-World 将所有任务的单步稠密塑形奖励统一拆解为**伸手接近项 $r _ {\text{reach}}$、夹持抬升项 $r _ {\text{grasp}}$ 与目标放置/关节到位项 $r _ {\text{place}}$** 的有界组合，并将任意状态下的单步总奖励严格归一化到同一闭区间：

$$R _ i(s _ t, a _ t) = f _ i\big(r _ {\text{reach}}(\mathbf{e} _ t, \mathbf{o} _ t),\; r _ {\text{grasp}}(\mathbf{o} _ t, g _ t),\; r _ {\text{place}}(\mathbf{o} _ t, \mathbf{g})\big) \in [0,\; 10]$$

同时，由于不同任务的塑形奖励积分不可直接横向平均，所有评测一律采用物理意义明确的**二值几何成功判据（Success Metric）**作为唯一排行榜主指标（典型位置容差 $\epsilon = 5\text{ cm}$ 或关节角到位阈值）：

$$\text{Success}(\tau) = \mathbb{I}\!\left[\min _ {0 \le t \le H} \lVert \mathbf{o} _ t - \mathbf{g} \rVert _ 2 < \epsilon\right]$$

### 3. MT 多任务 vs ML 元学习分级考纲与梯度冲突机理

| 评测赛道 | 训练任务数 $\to$ 测试任务数 | 目标坐标 $\mathbf{g}$ 与独热 Task-ID | 核心考核的算法能力 |
|---|---|---|---|
| **ML1** | $1$ 任务内不同目标参数 $\to$ 同任务新目标 | 隐藏 $\mathbf{g}$、无 Task-ID | 同技能内的纯参数化位置探索（对齐旧窄基准难度） |
| **MT10 / MT50** | $10$ 或 $50$ 任务联合训练 $\to$ **同 $10/50$ 任务评测** | 暴露 $\mathbf{g}$ + **提供独热 Task-ID** | 单一策略与价值网络容纳多技能、抵抗**跨任务梯度干扰**的联合优化能力 |
| **ML10 / ML45** | $10$ 或 $45$ 任务元训练 $\to$ **$5$ 个全新未见操作任务** | 隐藏 $\mathbf{g}$、**严禁给 Task-ID** | 在少数试错回合（Adaptation Episodes）内自主识别新任务力学结构并快速适应的真元学习能力 |

**多任务梯度冲突最小算例**：为什么单任务 SAC 能解 $50/50$，合到一起训 `MT50` 就崩到 $38.5\%$？设共享策略参数为 $\theta$，任务 A（如垂直下压按钮）与任务 B（如水平拉抽屉）在相似的初始伸手状态 $s$ 下计算出的策略更新梯度分别为 $\mathbf{g} _ A = \nabla _ \theta J _ A(\theta)$ 与 $\mathbf{g} _ B = \nabla _ \theta J _ B(\theta)$。当两任务所需动作方向相反、梯度夹角大于 $90^\circ$（内积 $\mathbf{g} _ A^\top \mathbf{g} _ B < 0$）时，平均梯度 $\bar{\mathbf{g}} = \frac{1}{2}(\mathbf{g} _ A + \mathbf{g} _ B)$ 在任务 A 方向上的有效投影为：

$$\bar{\mathbf{g}}^\top \mathbf{g} _ A = \frac{1}{2}\Big(\lVert \mathbf{g} _ A \rVert _ 2^2 + \mathbf{g} _ B^\top \mathbf{g} _ A\Big)$$

若任务 B 的梯度模长更大且成钝角，例如 $\lVert \mathbf{g} _ A \rVert _ 2 = 1.0,\; \lVert \mathbf{g} _ B \rVert _ 2 = 2.5,\; \cos\phi = -0.6$，则 $\mathbf{g} _ B^\top \mathbf{g} _ A = -1.5$，代入得 $\bar{\mathbf{g}}^\top \mathbf{g} _ A = \frac{1}{2}(1.0 - 1.5) = \mathbf{-0.25 < 0}$——**合步更新不仅没帮任务 A 进步，反而沿着让任务 A 性能恶化的反方向走了一步！** 当并行任务从 10 个扩至 50 个，外加 Off-policy 经验池（Replay Buffer）中混入 50 种截然不同的状态转移与 Q 值自举目标，价值网络拟合误差与梯度拉扯呈超线性恶化（这直接催生了同团队次年提出的梯度手术算法 PCGrad）。

---

## 关键实验与消融

作者基于统一的 Garage 代码库对 7 种代表性算法（多任务组：Multi-task PPO / TRPO / SAC / Task Embeddings；元学习组：二阶梯度元学习 `MAML`、循环隐状态元学习 `RL²`、变分任务潜变量 Off-policy 元学习 `PEARL`）各跑 10 个随机种子，汇报平均峰值成功率（原文 Table 1）：

![Meta-World MT10/MT50 多任务学习与 ML10/ML45 元学习各主流算法成功率结果对比](../papers/meta-world/images/img_013.jpg)

### 1. 多任务学习结果（提供独热 Task-ID，原文 Table 1 上半表）

| 多任务强化学习算法 | 采样范式 | MT10 平均成功率 | MT50 平均成功率 | 10 $\to$ 50 扩展变化 |
|---|---|---:|---:|---:|
| **Multi-Task SAC** | Off-policy | **68.3%** | **38.5%** | $-29.8\text{ pp}$（相对跌 $43.6\%$） |
| **Multi-Task PPO** | On-policy | 30.5% | 35.4% | $+4.9\text{ pp}$ |
| **Multi-Task TRPO** | On-policy | 31.3% | 21.0% | $-10.3\text{ pp}$ |
| **Task Embeddings (TE)** | On-policy | 20.9% | 11.8% | $-9.1\text{ pp}$ |

*注：单任务独立训练基线（Single-Task SAC）在 50 个任务上逐个单独训练可 **50/50 全部高分解决**，彻底排除了“任务本身物理不可解”的干扰解释。*

### 2. 元强化学习结果（留出 5 个未见新任务、无 Task-ID，原文 Table 1 下半表）

| 元强化学习算法 | 机制类别 | ML10 元训练成功率 | ML10 元测试（新任务） | ML45 元训练成功率 | ML45 元测试（新任务） |
|---|---|---:|---:|---:|---:|
| **$\text{RL}^2$（GRU 记忆式）** | On-policy 循环隐状态 | **86.9%** | **35.8%** | **70.0%** | 33.3% |
| **MAML（二阶梯度式）** | On-policy 参数初始化 | 44.4% | 31.6% | 40.7% | **39.9%** |
| **PEARL（概率上下文）** | Off-policy 变分潜编码 | 23.2% | 13.0% | 14.5% | 22.0% |

实验表揭示了三条关键规律：
1. **Off-policy Replay Buffer 的规模拐点**：在 10 任务（MT10）下，SAC 凭借跨任务样本复用以 $68.3\%$ 遥遥领先 PPO（$30.5\%$）；一旦扩至 50 任务（MT50），异构混合回放缓冲区的 Q 值过估计与梯度冲突使 SAC 暴跌近 30 个百分点至 $38.5\%$，几乎退回与无历史包袱的 On-policy PPO（$35.4\%$）同一水平。
2. **记忆式 vs 梯度式元学习的容量交叉**：$\text{RL}^2$ 在训练任务上死记硬背能力极强（ML10 元训练 $86.9\%$），但遇到未见新任务立刻跌至 $35.8\%$，且任务增至 45 个时固定维度的 GRU 隐状态发生记忆饱和（元测试反降至 $33.3\%$）；相反，`MAML` 不靠隐向量背题，而是寻找一步梯度下降可达各任务的公共参数初值 $\theta _ 0$，训练任务从 10 扩至 45 后元测试泛化率稳步升至全场最高 **$39.9\%$**。
3. **元训练优化本身尚未过关**：在窄基准上大杀四方的 `PEARL` 放到 45 个非参数操作任务上，连元训练集自身都只学到 $14.5\%$，证明元 RL 的第一道拦路虎甚至不是分布外泛化，而是高维多任务底层联合优化的不稳定性。

---

## 失效边界与工程代价

1. **特权低维状态（上帝视角）与零视觉噪声假设**：默认 39 维观测直接由仿真器喂给物体精确三维真值坐标与四元数，完全绕过了真实相机面临的遮挡、反光与三维姿态估计误差；且物理摩擦系数、物体质量全部固定，不含动力学域随机化与任何真机迁移验证。
2. **强依赖手工稠密塑形奖励**：一旦把 $[0, 10]$ 的多阶段距离引导奖励关掉、换成真实世界常见的稀疏 $0/1$ 完成信号，表中所有纯 RL 基线在 500 步时限内几乎全线归零。
3. **仅限单臂短时程原子操作**：50 个任务均为 $500$ 步内的单阶段桌面交互，不存在“打开柜门 $\to$ 取出工具 $\to$ 组装零件”的长时程多技能串联，也不涉及自然语言指令理解、双臂协同或可变形物体。

---

## 技术谱系与导读关联

- **直接催生的多任务优化算法**：针对 MT50 暴露的梯度打架问题，原作者团队及社区相继在 Meta-World 上提出了梯度投影手术 **PCGrad**（Yu et al., NeurIPS 2020）、冲突规避梯度 **CAGrad**、软模块化路由 **Soft Modularization**（Yang et al., NeurIPS 2020）以及持续学习变体 **ContinualWorld**。
- **操作基准演进坐标**：Meta-World 奠定了“同机械臂多任务统一接口”范式；同期 [RLBench](/papers/rlbench/) 补齐了百任务视觉输入与运动规划无限示范，[robosuite](/papers/robosuite/) 补齐了模块化控制器与力控物理，后续 [CALVIN](/papers/calvin/) 与 [LIBERO](/papers/libero/) 则在此基础上补齐了自然语言条件、长时程链式任务与终身遗忘解耦。
- **本站导读衔接**：对应 [Ch16: 强化学习基础](../guide/ch16-rl-basics.md) 与 [Ch21: 数据集与评测基准全景](../guide/ch21-datasets.md)（RL 导向多任务基准起点）。

---

## 原文信息

- **论文标题**：Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning
- **作者与团队**：Tianhe Yu, Deirdre Quillen, Zhanpeng He, Ryan Julian, Avnish Narayan, Hayden Shively, Adithya Bellathur, Karol Hausman, Chelsea Finn, Sergey Levine（Stanford University, UC Berkeley, Google Brain, Hausman/Finn/Levine 团队）
- **发表会议**：Conference on Robot Learning (CoRL), 2019（arXiv:1910.10897）
- **项目与代码**：https://meta-world.github.io
