---
title: "Dream to Control: Learning Behaviors by Latent Imagination"
slug: dreamer-v1
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: papers/dreamer-v1/paper.md
venue: ICLR
year: 2020
era: founder
num: 144
generated_at: 2026-06-25
---

# Dream to Control: Learning Behaviors by Latent Imagination

## 一句话总结（TL;DR）

Dreamer（常称 DreamerV1）首次把“循环状态空间模型（RSSM）潜空间多步想象”、“评论家 $\lambda$-return 远期价值兜底”与“沿可微动力学直接反向传播的解析策略梯度”缝合成端到端飞轮：从 $64 \times 64 \times 3$ 原始像素出发，在仅 $230$ 维的潜状态空间中并行推演 $H = 15$ 步轨迹并精确求导更新 Actor-Critic，在 DeepMind Control Suite 20 个视觉连续控制任务上仅用 $5 \times 10^{6}$ 步真实交互拿到 $823.39$ 平均分，以 $1/20$ 的样本量与 $1/8$ 的训练时间全面超越最强无模型基线 D4PG（$10^{8}$ 步 $786.32$ 分）。

---

## 场景与核心痛点

在 Dreamer 之前，视觉连续控制（从摄像头像素输出机械臂或足式机器人关节力矩）面临三条技术路线的各自死穴：

1. **无模型强化学习（D4PG、SAC、A3C）数据消耗极高**：哪怕只学一个平面猎豹奔跑或单腿跳跃，无模型算法也需要 $10^{8}$ 步真实环境采样；即便使用重参数化解析梯度（如 DDPG/SAC），其梯度 $\nabla _ {\phi} Q(s _ {t}, a _ {t})$ 也只能看单步动作价值，缺乏显式多步动力学链路来分配长程信用。
2. **在线规划类世界模型（PlaNet、PETS）推理慢且目光短浅**：PlaNet 虽提出了 RSSM 潜空间世界模型，但没有策略网络，每走一步都要在线运行交叉熵方法（CEM）随机撒点搜索 $1000$ 条候选动作序列。不仅单任务训练耗时长达 $11$ 小时/百万步，且零阶随机搜索在高维动作空间效率低下，更致命的是**只累加规划视界 $H$ 步内的即时奖励**——遇到 Hopper Hop 这类“必须先下蹲蓄力（短期无分）才能在几十步后高跳拿分”的任务，直接卡在 $0.37$ 分。
3. **两阶段进化世界模型（[World Models](/papers/world-models-ha/)）无法扩展复杂策略**：用 CMA-ES 搜索控制器参数无法利用神经网络现成的可微梯度，控制器被锁死在不足千个参数的线性层，且开局一次性随机采集的数据无法随策略变强而覆盖新状态。

Dreamer 的破局思路是：**保留 RSSM 紧凑潜空间推演的高吞吐优势，砍掉昂贵的在线 CEM 搜索，改在每次想象出的 $H = 15$ 步潜轨迹末端接上 Critic 价值网络估算 $H$ 步以外的无限期回报（$V _ {\lambda}$），并通过重参数化技巧把累计价值梯度沿着冻结的转移模型一路反向传播回 Actor 参数 $\phi$**。

---

## 方法拆解

Dreamer 由三个交替运行的闭环阶段组成（原文 §2 Algorithm 1 & Figure 3）：每执行 $C = 100$ 个梯度步（联合更新一次世界模型 $\theta$，再在想象轨迹上更新一次演员 $\phi$ 与评论家 $\psi$），才让演员加高斯探索噪声（$\sigma = 0.3$）去真实环境采集 $1$ 条长度 $T = 1000$（动作重复 $R = 2$）的真实轨迹写入经验回放池 $\mathcal{D}$。

```
经验池 D: 抽样批次 B=50 条 × 长度 L=50 的真实片段 {(o_t, a_t, r_t)}
  │
  ├──► [阶段 1: 世界模型学习 (更新 θ)]
  │     o_t (64×64×3) ──CNN──► e_t (1024)
  │     确定性记忆路径: h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1}) ∈ R^{200}
  │     后验表示模型(看图): z_t ~ q_θ(z_t | h_t, e_t) ∈ R^{30}  ──┐ KL 正则对齐
  │     先验转移模型(盲推): ẑ_t ~ p_θ(ẑ_t | h_t) ∈ R^{30}      ──┘
  │     潜状态 s_t = [h_t ; z_t] ∈ R^{230} ──► 转置 CNN 重建 ô_t + MLP 预测 r̂_t
  │
  └──► [阶段 2: 潜空间想象行为学习 (冻结 θ，以全部 B×L=2500 个后验 s_t 为起点)]
        脱离像素，纯靠先验转移展开 H=15 步可微计算图 (共 2500×15 = 37,500 个潜状态):
        s_τ ──Actor v_φ──► a_τ = tanh(μ_φ + σ_φ ⊙ ε) ──先验转移 p_θ──► s_{τ+1}
         │                                                               │
         └─► 奖励头 r̂_τ + 评论家 v_ψ(s_τ) ──► 递推多视野目标 V_λ(s_τ) ◄──┘
              ├─ Critic 更新 ψ: 最小化 ½ (v_ψ(s_τ) - sg[V_λ(s_τ)])²
              └─ Actor  更新 φ: 沿可微动力学链式反传 ∂(Σ V_λ(s_τ)) / ∂φ
```

### 1. RSSM 潜动力学世界模型与变分下界（原文 §3）

为了不在每帧 $12,288$ 维的像素空间做昂贵推演，RSSM 将时刻 $t$ 的完整马尔可夫潜状态拆成确定性循环隐状态 $\mathbf{h} _ {t} \in \mathbb{R}^{200}$ 与对角高斯随机潜变量 $\mathbf{z} _ {t} \in \mathbb{R}^{30}$ 的拼接 $\mathbf{s} _ {t} = [\mathbf{h} _ {t} ; \mathbf{z} _ {t}] \in \mathbb{R}^{230}$（原文 Eq. 1 & Appendix A）：

- **编码器**：$64 \times 64 \times 3$ 图像经 4 层步幅 2、核 $4 \times 4$ 的卷积（通道数 $32 \to 64 \to 128 \to 256$，ReLU 激活）输出 $2 \times 2 \times 256 = 1024$ 维特征向量 $\mathbf{e} _ {t}$。
- **确定性时序链**：单层 GRU 更新 $\mathbf{h} _ {t} = f _ {\theta}(\mathbf{h} _ {t-1}, \mathbf{z} _ {t-1}, \mathbf{a} _ {t-1})$。
- **后验表示模型 vs 先验转移模型**：
  - 训练校准时看真图推断后验：$q _ {\theta}(\mathbf{z} _ {t} \mid \mathbf{h} _ {t}, \mathbf{e} _ {t}) = \mathcal{N}(\boldsymbol{\mu} _ {q}, \mathrm{diag}(\boldsymbol{\sigma} _ {q}^{2}))$；
  - 脑内想象时不看真图盲推先验：$p _ {\theta}(\hat{\mathbf{z}} _ {t} \mid \mathbf{h} _ {t}) = \mathcal{N}(\boldsymbol{\mu} _ {p}, \mathrm{diag}(\boldsymbol{\sigma} _ {p}^{2}))$。
- **观测解码器与奖励头**：转置 CNN 从 $\mathbf{s} _ {t}$ 重建像素均值（单位方差高斯似然 $q _ {\theta}(\mathbf{o} _ {t} \mid \mathbf{s} _ {t})$），3 层 $300$ 维隐藏单元（ELU 激活）MLP 预测标量奖励均值（单位方差高斯似然 $q _ {\theta}(r _ {t} \mid \mathbf{s} _ {t})$）。

世界模型最大化序列变分下界（ELBO，原文 Eq. 9–10）：

$$\mathcal{J} _ {\text{REC}} = \mathbb{E} _ {q _ {\theta}(\mathbf{s} _ {1:T} \mid \mathbf{o} _ {1:T}, \mathbf{a} _ {1:T})} \left[ \sum _ {t=1}^{T} \left( \ln q _ {\theta}(\mathbf{o} _ {t} \mid \mathbf{s} _ {t}) + \ln q _ {\theta}(r _ {t} \mid \mathbf{s} _ {t}) - \beta \, D _ {\text{KL}}\!\left( q _ {\theta}(\mathbf{s} _ {t} \mid \mathbf{s} _ {t-1}, \mathbf{a} _ {t-1}, \mathbf{o} _ {t}) \;\middle\|\; p _ {\theta}(\mathbf{s} _ {t} \mid \mathbf{s} _ {t-1}, \mathbf{a} _ {t-1}) \right) \right) \right]$$

连续控制任务中取 $\beta = 1.0$，并设置 **Free Nats = $3.0\text{ nats}$**（即当单步 KL 散度低于 $3.0$ 时截断不予惩罚），防止后验过早坍缩成无信息的先验噪声。原文还推导了不重建像素、改用噪声对比估计（NCE）最大化状态-图像互信息的变体 $\mathcal{J} _ {\text{NCE}}$（原文 Eq. 12）作为表征消融对照。

### 2. 多视野 $\lambda$-Return 价值估计（配最小手算算例）

以世界模型批次里的每个后验状态 $\mathbf{s} _ {t}$ 为根节点，冻结 $\theta$，用 Actor 网络 $a _ {\tau} = \tanh(\mu _ {\phi}(\mathbf{s} _ {\tau}) + \sigma _ {\phi}(\mathbf{s} _ {\tau}) \odot \epsilon)$ 与先验转移模型 $p _ {\theta}(\mathbf{s} _ {\tau+1} \mid \mathbf{s} _ {\tau}, \mathbf{a} _ {\tau})$ 连续展开 $H = 15$ 步想象轨迹 $\lbrace \mathbf{s} _ {\tau}, \mathbf{a} _ {\tau}, \hat{r} _ {\tau} \rbrace _ {\tau=t}^{t+H}$。

若只累加 $H$ 步内的想象奖励，策略会忽略第 $16$ 步之后的长期收益；若只做 $1$ 步时序差分自举（TD(0)），又浪费了世界模型精确的多步推演能力。Dreamer 定义 $k$ 步截断自举回报（原文 Eq. 5，令 $h = \min(\tau + k, t + H)$）：

$$V _ {\text{N}}^{k}(\mathbf{s} _ {\tau}) = \sum _ {n=\tau}^{h-1} \gamma^{n-\tau} \hat{r} _ {n} + \gamma^{h-\tau} v _ {\psi}(\mathbf{s} _ {h})$$

再对 $k = 1, \dots, H$ 按 $\lambda \in [0, 1]$ 做指数加权平均，得到兼顾偏差与方差的 **$\lambda$-return 目标**（原文 Eq. 6，默认 $\gamma = 0.99, \lambda = 0.95$）：

$$V _ {\lambda}(\mathbf{s} _ {\tau}) = (1 - \lambda) \sum _ {n=1}^{H-1} \lambda^{n-1} V _ {\text{N}}^{n}(\mathbf{s} _ {\tau}) + \lambda^{H-1} V _ {\text{N}}^{H}(\mathbf{s} _ {\tau})$$

该式在工程实现上等价于从想象终点 $\tau = t+H$ 反向一步步递推（终点处 $V _ {\lambda}(\mathbf{s} _ {t+H}) = v _ {\psi}(\mathbf{s} _ {t+H})$）：

$$V _ {\lambda}(\mathbf{s} _ {\tau}) = \hat{r} _ {\tau} + \gamma \left[ (1 - \lambda) v _ {\psi}(\mathbf{s} _ {\tau+1}) + \lambda V _ {\lambda}(\mathbf{s} _ {\tau+1}) \right]$$

**最小手算算例（蓄力跳跃任务中 $V _ {\lambda}$ 如何击败短视规划）**：
设简化视界 $H = 3$，折扣 $\gamma = 0.99$，混合系数 $\lambda = 0.95$。机器人在 $\tau = 0, 1, 2$ 下蹲蓄力，想象预测的即时奖励依次为 $\hat{r} _ {0} = 0.0$、$\hat{r} _ {1} = 0.0$、$\hat{r} _ {2} = 1.0$（刚起跳），而评论家对各状态的远期价值评估依次为 $v _ {\psi}(\mathbf{s} _ {1}) = 2.0$、$v _ {\psi}(\mathbf{s} _ {2}) = 5.0$、终点 $v _ {\psi}(\mathbf{s} _ {3}) = 10.0$（腾空滑翔期的高额后续收益）：
1. **无评论家兜底的纯想象累加（如 PlaNet，$V _ {\text{R}}$）**：只看这 3 步内的奖励，$\hat{r} _ {0} + 0.99 \hat{r} _ {1} + 0.99^{2} \hat{r} _ {2} = 0 + 0 + 0.9801 = 0.9801$，远小于“站在原地不动每步拿 $0.5$ 分（合计 $1.485$）”的平庸动作，导致策略永远拒绝下蹲。
2. **Dreamer 反向递推 $V _ {\lambda}$**：
   - 终点 $\tau = 3$：$V _ {\lambda}(\mathbf{s} _ {3}) = v _ {\psi}(\mathbf{s} _ {3}) = 10.0$；
   - $\tau = 2$：$V _ {\lambda}(\mathbf{s} _ {2}) = 1.0 + 0.99 \times [0.05 \times 10.0 + 0.95 \times 10.0] = 1.0 + 9.90 = 10.90$；
   - $\tau = 1$：$V _ {\lambda}(\mathbf{s} _ {1}) = 0.0 + 0.99 \times [0.05 \times 5.0 + 0.95 \times 10.90] = 0.99 \times (0.25 + 10.355) = 10.49895$；
   - 起点 $\tau = 0$：$V _ {\lambda}(\mathbf{s} _ {0}) = 0.0 + 0.99 \times [0.05 \times 2.0 + 0.95 \times 10.49895] \approx 0.99 \times 10.074 = 9.973$。
起点价值从短视的 $0.98$ 被准确拉回 $9.973$，下蹲动作立刻获得强正向激励。

### 3. 穿过想象轨迹的解析策略梯度（原文 Eq. 7–8）

Actor 与 Critic 均为 4 层 $300$ 维 ELU 全连接网络。在想象轨迹上：
- **Critic 目标**：对打上停止梯度算子 $\mathrm{sg}[\cdot]$ 的 $V _ {\lambda}$ 做均方回归：

$$\min _ {\psi} \; \mathbb{E} _ {p _ {\theta}, q _ {\phi}} \left[ \sum _ {\tau=t}^{t+H} \frac{1}{2} \left( v _ {\psi}(\mathbf{s} _ {\tau}) - \mathrm{sg}\!\left[V _ {\lambda}(\mathbf{s} _ {\tau})\right] \right)^{2} \right]$$

- **Actor 目标**：最大化整条想象轨迹的价值总和 $\max _ {\phi} \mathbb{E} _ {p _ {\theta}, q _ {\phi}} \left[ \sum _ {\tau=t}^{t+H} V _ {\lambda}(\mathbf{s} _ {\tau}) \right]$。由于每步随机动作采样 $\mathbf{a} _ {\tau} = \tanh(\boldsymbol{\mu} _ {\phi} + \boldsymbol{\sigma} _ {\phi} \odot \boldsymbol{\epsilon} _ {a})$ 和随机状态采样 $\hat{\mathbf{z}} _ {\tau+1} = \boldsymbol{\mu} _ {p}(\mathbf{h} _ {\tau+1}) + \boldsymbol{\sigma} _ {p}(\mathbf{h} _ {\tau+1}) \odot \boldsymbol{\epsilon} _ {z}$ 全部经过**重参数化**，梯度 $\nabla _ {\phi} V _ {\lambda}(\mathbf{s} _ {\tau})$ 可由链式法则沿冻结的 GRU 与 MLP 权重从 $\tau = t+H$ 一直精确反传回 $\tau = t$ 的策略参数 $\phi$（Adam 学习率：世界模型 $6 \times 10^{-4}$，Actor 与 Critic 均为 $8 \times 10^{-5}$，全局梯度范数裁剪阈值为 $100$）。

---

## 关键实验与消融

### 1. DeepMind Control Suite 20 项视觉控制主结果（原文 Figure 6 & Appendix G）

所有 20 项任务均使用 $64 \times 64 \times 3$ 像素输入（A3C 额外获得特权本体状态输入），且 Dreamer 在全部 20 个任务上使用**完全相同的一套超参数**（5 个随机种子均值）：

| 任务 / 指标 | A3C（本体状态, $10^{8}$ 步） | D4PG（像素, $10^{8}$ 步） | PlaNet（像素, $5 \times 10^{6}$ 步） | **Dreamer（像素, $5 \times 10^{6}$ 步）** |
| --- | --- | --- | --- | --- |
| **20 任务平均分** | $243.70$ | $786.32$ | $332.97$ | **$823.39$** |
| **单任务百万步挂钟耗时** | — | $24\text{ h}$（分布式） | $11\text{ h}$（单 V100） | **$3\text{ h}$（单 V100）** |
| Acrobot Swingup（欠驱动摆起） | $41.90$ | $91.70$ | $3.21$ | **$365.26$** |
| Cartpole Swingup Sparse（稀疏奖励） | $179.80$ | $482.00$ | $0.64$ | **$812.22$** |
| Hopper Hop（蓄力长程跳跃） | $0.50$ | $242.00$ | $0.37$ | **$368.97$** |
| Cheetah Run（高速奔跑） | $213.90$ | $523.80$ | $496.12$ | **$894.56$** |
| Quadruped Walk（高维四足行走） | — | — | $238.90$ | **$931.61$** |
| Finger Spin（高频旋转接触） | $129.40$ | **$985.70$** | $495.25$ | $498.88$ |

两个核心现象值得细看：第一，在固定动作重复 $R = 2$（不许逐任务手调控制频率）的公平设定下，纯在线规划的 PlaNet 在 Hopper Hop（$0.37$）和 Cartpole Sparse（$0.64$）上完全失效，而加上 Actor-Critic 远期价值估计的 Dreamer 分别拿到 $368.97$ 和 $812.22$；第二，在 Finger Spin 上 Dreamer（$498.88$）明显弱于 D4PG（$985.70$），暴露出固定帧率下潜空间模型对高频刚性拨动接触细节的拟合存在瓶颈。

### 2. 核心机制消融（原文 Figure 4 & Figure 8）

1. **想象视界 $H$ 与评论家价值函数耦合消融（Figure 4）**：去掉价值网络只最大化 $H$ 步奖励总和（No value）时，$H = 10$ 平均分跌至约 $200$ 分，必须把 $H$ 拉长到 $40$ 才能勉强爬升，但长视界又会引发动力学累积误差；而完整版 Dreamer 在 $H \in [10, 40]$ 范围内平均分始终稳定在 $800$ 分左右，证明 $V _ {\lambda}$ 彻底解除了对长规划视界的依赖。
2. **世界模型表征监督信号消融（Figure 8）**：
   - **像素重建（Reconstruction，$\mathcal{J} _ {\text{REC}}$）**：20 任务平均约 $823$ 分，在绝大多数任务上大幅领先；
   - **对比互信息（Contrastive，$\mathcal{J} _ {\text{NCE}}$）**：仅能解出一半左右的任务（平均约 $450$ 分），因 NCE 下界能提取的比特量受批次大小 $\ln B$ 限制，丢失了精细姿态几何；
   - **仅预测奖励（Reward only，去掉图像重建项）**：平均分接近 $0$，在训练初期奖励稀疏时潜状态学不到任何动力学结构。

---

## 失效边界与工程代价

1. **离散动作与跳变多模态场景乏力（Atari 短板）**：原文 Appendix C 在部分 Atari 与 DeepMind Lab 离散动作任务上做了初步实验（改用 Straight-Through Gumbel/One-Hot 梯度），发现性能仍明显落后于 Rainbow 与 IMPALA。根本原因是 **$30$ 维单峰连续高斯潜变量无法干净表达“角色瞬移进新房间、怪物突然刷新/消失”这类离散多峰跳变**，两个模态之间的高斯均值插值会产生无意义的模糊幻觉。
2. **像素重建的面积偏置与高频噪声脆弱性**：重建损失按像素等权求和，若任务关键目标在 $64 \times 64$ 画面中只占一两个像素，或真实机器人背景存在大面积晃动树影、反光干扰，潜状态容量会被背景噪声挤占。
3. **无主动探索机制**：环境交互仅靠固定 $\sigma = 0.3$ 的动作高斯抖动，遇到在随机动作下永远触发不了哪怕一次正奖励的迷宫或组合锁任务，奖励预测头输出恒为 $0$，$V _ {\lambda}$ 梯度退化为平坦零向量（同组后续发表 Plan2Explore 引入世界模型分歧度内在奖励专门补齐这一环）。
4. **跨量级奖励与 KL 权重仍需跨领域重调**：连续控制用 $\beta = 1.0$、Free Nats $= 3$，换到离散游戏就得改超参与折扣率，尚未具备开箱跨领域免调参能力。

---

## 技术谱系与导读关联

- **本导读主线位置**：位于 [Ch15: 世界模型](../guide/ch15-world-models.md) 的核心枢纽——它把 [World Models](/papers/world-models-ha/) 的“脑内做梦”从两阶段进化玩具升级成了可微端到端强化学习标准范式。
- **前后演进脉络**：
  - **前驱**：PlaNet（Hafner et al., ICML 2019）奠定了 RSSM 双路径潜动力学骨架，Dreamer 用可微 Actor-Critic 替掉了 PlaNet 的在线 CEM 搜索。
  - **直接续作**：[DreamerV2](/papers/dreamer-v2/) 将 $30$ 维连续高斯潜变量替换为 $32 \times 32$ 离散分类变量并提出 KL Balancing，一举攻克 Atari 离散视觉控制；[DreamerV3](/papers/dreamer-v3/) 进一步引入 Symlog + Twohot + 分位数回报归一化，实现 150+ 任务零调参并攻克 Minecraft 挖钻石。
  - **真机落地**：[DayDreamer](/papers/daydreamer/) 把这套“回放训 RSSM + 潜空间大批量训 Actor-Critic”的异步飞轮搬上 Unitree A1 四足与 UR5/XArm 机械臂，实现 1 小时真机从零学走路。

---

## 原文信息

- **论文标题**：Dream to Control: Learning Behaviors by Latent Imagination
- **作者**：Danijar Hafner, Timothy Lillicrap, Jimmy Ba, Mohammad Norouzi（Google Research Brain Team / University of Toronto / DeepMind）
- **发表会议**：International Conference on Learning Representations（ICLR 2020）
- **原文链接**：https://arxiv.org/abs/1912.01603 ｜ 项目主页：https://danijar.com/dreamer

```bibtex
@inproceedings{hafner2020dream,
  title     = {Dream to Control: Learning Behaviors by Latent Imagination},
  author    = {Hafner, Danijar and Lillicrap, Timothy and Ba, Jimmy and Norouzi, Mohammad},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2020},
  note      = {arXiv:1912.01603}
}
```
