# Ch16: 强化学习基础——PPO / SAC / Reward Shaping

> Part 4: 训练与部署基建
> 前置章节：[Ch15: 世界模型——World Models / Dreamer / Genie / Cosmos Policy](ch15-world-models.md)
> 后续章节：[Ch17: Sim-to-Real——仿真训练与真机部署](ch17-sim-to-real.md)
> [返回目录](README.md)

---

## 16.1 为什么模仿学习之外必须有强化学习？

[Ch14](ch14-imitation-learning.md) 的模仿学习（行为克隆、ACT、Diffusion Policy）把机器人控制转化为监督学习：给定专家在状态 $s_t$ 下的示范动作 $a_t^{\text{demo}}$，最小化预测误差。这条路线启动快，但存在两条无法靠堆叠网络层数突破的上限：

1. **性能锁死在示教者水平以下，且无法从未知错误中自救**：人类遥操作机械臂（通过 VR 手柄、SpaceMouse 或主从同构臂）存在明显延迟与抖动，无法演示高动态运动（如四足机器人 $3\text{ m/s}$ 碎石路奔跑、人形机器人受外力猛推后的动态迈步平衡）；一旦部署时滑入演示数据未覆盖的边界状态（比如物体从指尖滑歪 $1\text{ cm}$），纯模仿策略缺乏“怎么救回来”的反事实恢复经验。
2. **无法利用失败轨迹中的信息**：一次抓取没抓稳导致杯子掉落，对行为克隆而言只是“必须清洗剔除的脏数据”；但对人类和动物而言，“这样捏会滑掉”恰恰是极其珍贵的负反馈边界。

**强化学习（Reinforcement Learning, RL）**彻底换掉了监督信号：不再要求人给出每一步的标准动作标签，而是只定义一个标量评价指标——**奖励函数（Reward Function）** $r_t \in \mathbb{R}$，让策略通过与环境（仿真器或真机）闭环交互，自行寻找使长期累积回报最大化的控制律。在现代具身智能体系中，强化学习承担两大核心职责：
- **底层高动态运动控制的主力引擎**：四足与人形机器人的全身运动控制（Locomotion & Whole-Body Control）以及灵巧手搓转操作，几乎全部依赖在 GPU 并行物理仿真（见 [Ch17](ch17-sim-to-real.md)）中用 **PPO** 训练策略；
- **生成式模仿策略的后训练精调器**：先用模仿学习预训练 VLA 或 Diffusion Policy 获得高成功率初值，再用 **SAC** 或 **DPPO** 在线微调，突破人类遥操作的速度与精度天花板。

---

## 16.2 马尔可夫决策过程（MDP）、折扣回报与 Bellman 方程

### 16.2.1 MDP 五元组与机器人接口实例

强化学习将智能体（Agent）与环境的闭环交互形式化为**马尔可夫决策过程（Markov Decision Process, MDP）**五元组 $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$：

- **状态空间 $\mathcal{S}$**：环境在时刻 $t$ 的完整状态 $s_t \in \mathcal{S}$。满足马尔可夫性质，即下一时刻状态的转移分布仅依赖当前 $(s_t, a_t)$，与更早历史条件独立：$P(s _ {t+1} \mid s_t, a_t, \dots, s_0, a_0) = P(s _ {t+1} \mid s_t, a_t)$。（注：真机往往只能读到带遮挡与噪声的传感器观测 $o_t$，严格属于部分可观测 POMDP；工程上常将最近 $k$ 帧历史观测拼接或用 GRU/Transformer 编码为近似马尔可夫状态。）
- **动作空间 $\mathcal{A}$**：控制指令 $a_t \in \mathcal{A}$。游戏按键是有限离散集合；机器人控制绝大多数是连续向量空间 $\mathcal{A} \subset \mathbb{R}^{d_a}$。
- **状态转移核 $P(s _ {t+1} \mid s_t, a_t)$**：物理世界（接触力学、电机响应与随机扰动）决定的条件概率密度。在无模型（Model-Free）RL 中，算法假设 $P$ 未知且不可微，只能通过采样交互观测结果。
- **奖励函数 $R(s_t, a_t, s _ {t+1}) \in \mathbb{R}$**：单步转移返回的即时标量反馈，简记为 $r_t$。
- **折扣因子 $\gamma \in [0, 1)$**：权衡当前奖励与远期奖励的衰减系数。

以 **7-DoF Franka Panda 机械臂桌面抓方块（$20\text{ Hz}$ 控制周期，$\Delta t = 50\text{ ms}$）**为例，其张量接口如下：
- **状态 $s_t \in \mathbb{R}^{25}$**：7 个关节角 $q \in \mathbb{R}^7$（$\text{rad}$）+ 7 个关节角速度 $\dot{q} \in \mathbb{R}^7$（$\text{rad/s}$）+ 夹爪开合宽度 $w \in \mathbb{R}^1$（$\text{m}$）+ 末端执行器三维位置 $p _ {\text{ee}} \in \mathbb{R}^3$（$\text{m}$）+ 方块位姿 $(p _ {\text{obj}}, q _ {\text{obj}}) \in \mathbb{R}^7$（仿真中直接读取，真机由视觉估计或换用 RGB 特征代替）；
- **动作 $a_t \in [-1, 1]^4$**：末端笛卡尔位置增量 $(\Delta x, \Delta y, \Delta z)$（缩放至每步最大 $\pm 2\text{ cm}$）与夹爪闭合指令 $a _ {\text{grip}}$。

### 16.2.2 折扣回报与有效视野

从时刻 $t$ 起，一条轨迹 $\tau = (s_t, a_t, r_t, s _ {t+1}, a _ {t+1}, r _ {t+1}, \dots)$ 的**累积折扣回报（Discounted Return）**定义为：

$$G_t = \sum _ {k=0}^{\infty} \gamma^k r _ {t+k} = r_t + \gamma r _ {t+1} + \gamma^2 r _ {t+2} + \cdots = r_t + \gamma G _ {t+1}$$

引入 $\gamma < 1$ 有三层硬约束意义：
1. **有界收敛**：若单步奖励有界 $|r_t| \le R _ {\max}$，无穷级数绝对收敛，$|G_t| \le \frac{R _ {\max}}{1 - \gamma}$；
2. **抑制远期方差**：物理演化步数越远，随机扰动累积越大，指数衰减降低远期高噪声奖励对当前梯度的干扰；
3. **定义有效规划视野（Effective Horizon）** $H _ {\text{eff}} \approx \frac{1}{1 - \gamma}$：当 $\gamma = 0.99$ 时，$H _ {\text{eff}} = 100$ 步（在 $20\text{ Hz}$ 控制下对应 $5\text{ s}$），第 $100$ 步后的奖励权重衰减至 $0.99^{100} \approx 0.366$；若任务耗时 $20\text{ s}$（$400$ 步），仍用 $\gamma = 0.90$ 会导致终点奖励传回起点时仅剩 $0.90^{400} \approx 5 \times 10^{-19}$，梯度彻底消失，必须将 $\gamma$ 调至 $0.995$ 附近。

### 16.2.3 价值函数与 Bellman 期望 / 最优方程

策略 $\pi(a \mid s)$ 是在状态 $s$ 下采样动作 $a$ 的条件分布。为定量评估状态与动作的好坏，定义三个核心函数：

- **状态价值函数 $V^{\pi}(s)$**：从状态 $s$ 出发，全程遵循策略 $\pi$ 获得的期望折扣回报：

$$V^{\pi}(s) = \mathbb{E} _ {\tau \sim \pi} \left[ G_t \mid s_t = s \right]$$

- **动作价值函数 $Q^{\pi}(s, a)$**：在状态 $s$ 先执行指定动作 $a$，此后全程遵循策略 $\pi$ 获得的期望折扣回报：

$$Q^{\pi}(s, a) = \mathbb{E} _ {\tau \sim \pi} \left[ G_t \mid s_t = s, \, a_t = a \right]$$

- **优势函数（Advantage Function）$A^{\pi}(s, a)$**：动作 $a$ 相比当前策略平均水平高出的净增益：

$$A^{\pi}(s, a) = Q^{\pi}(s, a) - V^{\pi}(s), \quad \text{且恒有 } \mathbb{E} _ {a \sim \pi(\cdot \mid s)} \left[ A^{\pi}(s, a) \right] = 0$$

利用 $G_t = r_t + \gamma G _ {t+1}$ 的线性递推性质，展开一步期望即可得到 **Bellman 期望方程（Bellman Expectation Equations）**：

$$V^{\pi}(s) = \mathbb{E} _ {a \sim \pi(\cdot \mid s)} \left[ Q^{\pi}(s, a) \right] = \mathbb{E} _ {a \sim \pi(\cdot \mid s), \, s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma V^{\pi}(s') \right]$$

$$Q^{\pi}(s, a) = \mathbb{E} _ {s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma \, \mathbb{E} _ {a' \sim \pi(\cdot \mid s')} \left[ Q^{\pi}(s', a') \right] \right]$$

若对所有可能策略取上确界 $V^{\ast}(s) = \sup _ {\pi} V^{\pi}(s)$、$Q^{\ast}(s, a) = \sup _ {\pi} Q^{\pi}(s, a)$，则最优价值函数满足非线性的 **Bellman 最优方程（Bellman Optimality Equations）**：

$$V^{\ast}(s) = \max _ {a \in \mathcal{A}} Q^{\ast}(s, a) = \max _ {a \in \mathcal{A}} \mathbb{E} _ {s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma V^{\ast}(s') \right]$$

$$Q^{\ast}(s, a) = \mathbb{E} _ {s' \sim P(\cdot \mid s, a)} \left[ R(s, a, s') + \gamma \max _ {a' \in \mathcal{A}} Q^{\ast}(s', a') \right]$$

Bellman 方程把“必须跑完无穷步才能算出回报”简化为相邻两步之间的自举（Bootstrapping）一致性检验。给定价值网络当前的估计 $V _ \psi(s)$，单步**时序差分误差（TD Error）**定义为：

$$\delta_t = r_t + \gamma V _ \psi(s _ {t+1}) - V _ \psi(s_t)$$

单步 $\delta_t$ 方差低但受限于 $V _ \psi$ 的拟合偏差；整条轨迹的蒙特卡洛估计 $G_t - V _ \psi(s_t)$ 无偏但方差极高。**广义优势估计（GAE, Schulman et al., ICLR 2016）**用衰减参数 $\lambda \in [0, 1]$ 对所有多步 TD 误差做指数加权，在偏差与方差间提供连续旋钮：

$$\hat{A} _ t^{\text{GAE}(\gamma, \lambda)} = \sum _ {l=0}^{\infty} (\gamma \lambda)^l \delta _ {t+l} = \delta_t + \gamma \lambda \, \hat{A} _ {t+1}^{\text{GAE}(\gamma, \lambda)}$$

当 $\lambda = 0$ 时退化为一步 TD 误差 $\delta_t$；当 $\lambda = 1$ 时伸缩相消，严格还原为无偏蒙特卡洛优势 $\sum _ {l=0}^{\infty} \gamma^l r _ {t+l} - V _ \psi(s_t)$。工程实践中 $\gamma = 0.99, \, \lambda = 0.95$ 是连续控制的黄金默认配置。

### 16.2.4 最小手算算例：3 步抓取轨迹的 $G_t$、$\delta_t$ 与 $\hat{A} _ t^{\text{GAE}}$

设机械臂执行一段 $T = 3$ 步的终止抓取轨迹（$s_3$ 为成功终止态，故 $V _ \psi(s_3) = 0$），取 $\gamma = 0.90, \, \lambda = 0.95$（故 $\gamma \lambda = 0.855$）。环境观测到的即时奖励序列为 $r_0 = -0.1$（靠近耗时惩罚）、$r_1 = +0.2$（闭合夹爪触碰物体）、$r_2 = +1.0$（成功提起终止）；当前 Critic 网络对各状态估值为 $V _ \psi(s_0) = 0.50, \, V _ \psi(s_1) = 0.80, \, V _ \psi(s_2) = 0.90$。

1. **真实蒙特卡洛折扣回报 $G_t$（从后往前）**：
   - $G_2 = r_2 = 1.000$
   - $G_1 = r_1 + 0.90 \times G_2 = 0.2 + 0.90 \times 1.000 = 1.100$
   - $G_0 = r_0 + 0.90 \times G_1 = -0.1 + 0.90 \times 1.100 = 0.890$

2. **各步单步 TD 误差 $\delta_t = r_t + \gamma V _ \psi(s _ {t+1}) - V _ \psi(s_t)$**：
   - $\delta_2 = 1.0 + 0.90 \times 0 - 0.90 = +0.100$（最后一步真实拿了 $1.0$，比预估的 $0.90$ 超出 $0.10$）
   - $\delta_1 = 0.2 + 0.90 \times 0.90 - 0.80 = 0.2 + 0.81 - 0.80 = +0.210$
   - $\delta_0 = -0.1 + 0.90 \times 0.80 - 0.50 = -0.1 + 0.72 - 0.50 = +0.120$

3. **GAE 优势递推 $\hat{A} _ t = \delta_t + 0.855 \hat{A} _ {t+1}$**：
   - $\hat{A} _ 2 = \delta_2 = +0.1000$
   - $\hat{A} _ 1 = 0.210 + 0.855 \times 0.1000 = +0.2955$
   - $\hat{A} _ 0 = 0.120 + 0.855 \times 0.2955 = 0.120 + 0.2527 = +0.3727$

对比可知：在 $t=0$ 处，单步 TD 优势仅看到 $+0.120$（低估了后续成功抓起的收益），纯蒙特卡洛优势为 $G_0 - V _ \psi(s_0) = 0.890 - 0.500 = +0.390$，而 GAE 给出的 $+0.3727$ 既吸收了终点抓起的正反馈，又压低了长链条采样方差。Critic 的回归目标即为 $\hat{R} _ t = \hat{A} _ t + V _ \psi(s_t)$（例如 $\hat{R} _ 0 = 0.3727 + 0.50 = 0.8727$）。

---

## 16.3 策略梯度定理与基线方差削减

在连续动作空间（如 7 维关节力矩或 12 维四足电机目标角）中，无法枚举所有动作计算 $\arg\max _ {a} Q(s, a)$。**策略梯度（Policy Gradient）**直接参数化随机策略 $\pi _ \theta(a \mid s)$（例如输出高斯分布的均值 $\mu _ \theta(s)$ 与标准差 $\sigma _ \theta(s)$），对期望总回报 $J(\theta) = \mathbb{E} _ {\tau \sim p _ \theta(\tau)}[G_0]$ 求关于参数 $\theta$ 的梯度。

### 16.3.1 对数导数技巧：为什么不需要环境动力学可微？

轨迹 $\tau = (s_0, a_0, \dots, s_T)$ 在策略 $\pi _ \theta$ 下的联合密度为：

$$p _ \theta(\tau) = \rho_0(s_0) \prod _ {t=0}^{T-1} \pi _ \theta(a_t \mid s_t) P(s _ {t+1} \mid s_t, a_t)$$

利用恒等式 $\nabla _ \theta p _ \theta(\tau) = p _ \theta(\tau) \nabla _ \theta \log p _ \theta(\tau)$（对数导数技巧），两边取对数后连乘变成连加，所有与 $\theta$ 无关的初始分布 $\rho_0(s_0)$ 和**未知物理环境转移概率 $P(s _ {t+1} \mid s_t, a_t)$ 对 $\theta$ 求导后全部精确消去**：

$$\nabla _ \theta \log p _ \theta(\tau) = \nabla _ \theta \log \rho_0(s_0) + \sum _ {t=0}^{T-1} \left( \nabla _ \theta \log \pi _ \theta(a_t \mid s_t) + \nabla _ \theta \log P(s _ {t+1} \mid s_t, a_t) \right) = \sum _ {t=0}^{T-1} \nabla _ \theta \log \pi _ \theta(a_t \mid s_t)$$

再根据因果性（时刻 $t$ 的动作不影响 $t$ 之前的历史奖励），得到 **REINFORCE 策略梯度公式**（Williams, 1992）：

$$\nabla _ \theta J(\theta) = \mathbb{E} _ {\tau \sim \pi _ \theta} \left[ \sum _ {t=0}^{T-1} \nabla _ \theta \log \pi _ \theta(a_t \mid s_t) \, G_t \right]$$

物理含义直截了当：$\nabla _ \theta \log \pi _ \theta(a_t \mid s_t)$ 是提高动作 $a_t$ 对数似然的梯度方向，$G_t$ 是标量步长权重——回报为正就推高该动作概率，回报为负就压低该动作概率。

### 16.3.2 状态基线 $b(s_t)$ 零偏差与方差削减证明

直接用原始回报 $G_t$ 作权重存在致命缺陷：假设某任务的回报恒在 $[95, 105]$ 之间（全为正数），那么即便是拿到 $95$ 分的差动作，其梯度系数依然是 $+95$，在有限小批量采样下所有动作概率都被盲目往上推，采样方差极大。

从 $G_t$ 中减去任意**仅依赖状态 $s_t$、不依赖动作 $a_t$ 的基线函数 $b(s_t)$**（通常取 $b(s_t) = V _ \psi(s_t)$），梯度期望严格不变：

$$\mathbb{E} _ {a_t \sim \pi _ \theta(\cdot \mid s_t)} \left[ \nabla _ \theta \log \pi _ \theta(a_t \mid s_t) \, b(s_t) \right] = b(s_t) \int _ {\mathcal{A}} \pi _ \theta(a \mid s_t) \frac{\nabla _ \theta \pi _ \theta(a \mid s_t)}{\pi _ \theta(a \mid s_t)} \, da = b(s_t) \nabla _ \theta \left( \int _ {\mathcal{A}} \pi _ \theta(a \mid s_t) \, da \right) = b(s_t) \nabla _ \theta (1) = 0$$

因此，用优势估计 $\hat{A} _ t \approx G_t - V _ \psi(s_t)$（实践中用 GAE $\hat{A} _ t^{\text{GAE}}$）替换 $G_t$，既**保持策略梯度完全无偏**，又把权重中心对齐到 $0$：高于当前状态平均预期（$\hat{A} _ t > 0$）的动作概率上升，低于平均预期（$\hat{A} _ t < 0$）的动作概率下降。这就构成了现代 **Actor-Critic（演员-评论家）** 架构的标准骨架：Actor $\pi _ \theta$ 输出动作分布，Critic $V _ \psi$ 拟合价值基线并计算 GAE 优势。

---

## 16.4 PPO（近端策略优化）：安全步长与悲观截断

### 16.4.1 策略崩溃的根源与重要性采样比率

普通策略梯度有一个棘手的工程痛点：**参数空间的一小步，可能是行为分布的一大步**。一旦某次梯度更新步长过大，策略把某个关节推向死区，下一轮用这个坏策略采集回来的数据就全是垃圾，紧接着的更新会在垃圾数据上继续恶化，形成不可逆的**策略崩溃（Policy Collapse）**；而如果把学习率设得极小，每批昂贵的交互数据更新一次就扔掉，收敛又慢得无法接受。

Schulman 等人在 **PPO（Proximal Policy Optimization，arXiv:1707.06347, 2017）** 中希望用同一批旧策略 $\pi _ {\theta _ {\text{old}}}$ 采集的轨迹数据连续做 $K$ 个 epoch（通常 $K = 4 \sim 10$）的小批量梯度更新。定义新旧策略在同一状态-动作对上的**重要性采样概率比率（Probability Ratio）**：

$$r_t(\theta) = \frac{\pi _ \theta(a_t \mid s_t)}{\pi _ {\theta _ {\text{old}}}(a_t \mid s_t)} = \exp\left(\log \pi _ \theta(a_t \mid s_t) - \log \pi _ {\theta _ {\text{old}}}(a_t \mid s_t)\right)$$

第一轮更新起点处 $\theta = \theta _ {\text{old}}$，故 $r_t(\theta) = 1$。如果直接最大化未截断代理目标 $L^{\text{CPI}}(\theta) = \mathbb{E} _ t[r_t(\theta) \hat{A} _ t]$，多轮更新会把 $\hat{A} _ t > 0$ 的样本比率 $r_t(\theta)$ 推向无穷大。

### 16.4.2 PPO-Clip 截断目标与双向数值算例

PPO 引入超参数 $\epsilon$（标准取值为 $\epsilon = 0.2$），将概率比率截断在信任区间 $[1 - \epsilon, 1 + \epsilon] = [0.8, 1.2]$ 内，并取未截断项与截断项的**逐样本最小值（悲观下界）**：

$$\mathcal{L} _ {\text{CLIP}}(\theta) = \mathbb{E} _ t \left[ \min\left( r_t(\theta) \hat{A} _ t, \, \text{clip}\left(r_t(\theta), \, 1 - \epsilon, \, 1 + \epsilon\right) \hat{A} _ t \right) \right]$$

为什么外层必须是 $\min$？我们用 $\epsilon = 0.2$ 代入四组具体数值，看清它在正优势和负优势下的不对称刹车逻辑：

| 场景 | 优势 $\hat{A} _ t$ | 当前比率 $r_t(\theta)$ | 未截断项 $r_t \hat{A} _ t$ | 截断项 $\text{clip}(r_t, 0.8, 1.2)\hat{A} _ t$ | $\min(\cdot, \cdot)$ 结果 | 对 $\theta$ 的梯度状态 |
|------|-----------------|----------------------|------------------------|--------------------------------------------|--------------------------|----------------------|
| **好动作已大幅提权** | $+2.0$ | $1.35$（概率涨了 $35\\%$） | $+2.70$ | $1.20 \times 2.0 = +2.40$ | **$+2.40$**（取截断常数） | **梯度归零（停止继续拉高）** |
| **好动作反而掉权了** | $+2.0$ | $0.70$（被其他样本误伤降了 $30\\%$） | $+1.40$ | $0.80 \times 2.0 = +1.60$ | **$+1.40$**（取未截断项！） | **保留完整正梯度（拉回安全区）** |
| **坏动作已大幅压低** | $-2.0$ | $0.72$（概率砍了 $28\\%$） | $-1.44$ | $0.80 \times (-2.0) = -1.60$ | **$-1.60$**（取截断常数，因 $-1.60 < -1.44$） | **梯度归零（停止过度打压）** |
| **坏动作反而涨权了** | $-2.0$ | $1.30$（被误伤涨了 $30\\%$） | $-2.60$ | $1.20 \times (-2.0) = -2.40$ | **$-2.60$**（取未截断项！） | **保留完整负梯度（立刻纠偏）** |

重点看第 2 行与第 4 行：这正是 $\min$ 比“直接对 $r_t$ 硬做 `clamp` 再乘 $\hat{A} _ t$”高明的地方——如果某个好动作在其他 mini-batch 更新时被误伤导致 $r_t = 0.70 < 0.8$，直接 `clamp` 会把梯度锁死为零导致救不回来，而 $\min$ 会自动切换到未截断的 $r_t \hat{A} _ t$，保留梯度把它拉回 $[0.8, 1.2]$ 区间！

在实际训练中，PPO 最小化的总损失函数组合了策略截断损失、价值回归损失与鼓励探索的策略熵奖励 $\mathcal{H}(\pi _ \theta(\cdot \mid s_t))$：

$$\mathcal{L} _ {\text{PPO}}(\theta, \psi) = \mathbb{E} _ t \left[ -\mathcal{L} _ {\text{CLIP}, t}(\theta) + c_1 \left(V _ \psi(s_t) - \hat{R} _ t\right)^2 - c_2 \, \mathcal{H}\left(\pi _ \theta(\cdot \mid s_t)\right) \right]$$

典型系数取 $c_1 = 0.5$，$c_2 \in [0.0, 0.01]$，配合全局梯度范数裁剪 $\lVert \nabla \rVert_2 \le 0.5$。

### 16.4.3 可运行代码：带小批量切分的标准连续动作 PPO

```python
import torch
import torch.nn as nn
from torch.distributions import Normal


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor = None):
        mean = self.actor_mean(obs)
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        # 多维独立高斯动作的联合对数概率等于各维度 log_prob 之和
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                last_value: torch.Tensor, gamma: float = 0.99, lam: float = 0.95):
    """
    支持并行环境张量形状：
    rewards, values, dones: (T, N_envs), last_value: (N_envs,)
    """
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        next_val = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def ppo_epoch_update(model: ContinuousActorCritic, optimizer: torch.optim.Optimizer,
                     b_obs: torch.Tensor, b_act: torch.Tensor, b_old_logp: torch.Tensor,
                     b_adv: torch.Tensor, b_ret: torch.Tensor,
                     clip_eps: float = 0.2, epochs: int = 5, minibatch_size: int = 256):
    """在展平后的 (T * N_envs) 轨迹池上做多轮随机小批量更新"""
    batch_size = b_obs.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(batch_size, device=b_obs.device)
        for start in range(0, batch_size, minibatch_size):
            idx = perm[start : start + minibatch_size]
            _, new_logp, entropy, new_val = model.get_action_and_value(b_obs[idx], b_act[idx])

            ratio = torch.exp(new_logp - b_old_logp[idx])
            mb_adv = b_adv[idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (new_val - b_ret[idx]).pow(2).mean()
            entropy_loss = -entropy.mean()

            loss = policy_loss + value_loss + 0.005 * entropy_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
```

---

## 16.5 SAC（软演员-评论家）：离策略样本复用与最大熵控制

PPO 是典型的**在策略（On-Policy）**算法：每次更新完 $K$ 个 epoch，刚采集的轨迹就因为策略分布已变而必须全部作废。在 GPU 并行仿真（如 Isaac Gym 同时跑 $4,096$ 个环境）里，每秒能生成几十万步廉价数据，用完即弃毫无压力；但在真机微调或高成本精细接触仿真中，把每一条真实交互存入**经验回放池（Replay Buffer $\mathcal{D}$）**反复抽样训练数千次的**离策略（Off-Policy）**算法，样本效率高出一个数量级以上。

**SAC（Soft Actor-Critic，Haarnoja et al., ICML 2018 & arXiv:1812.05905）**是连续控制领域最成熟的离策略算法。它把离策略 Q-Learning 与**最大熵强化学习（Maximum Entropy RL）**融为一体。

### 16.5.1 最大熵目标函数与自动温度调节

标准 RL 只最大化期望奖励和；SAC 在每一步额外奖励策略的香农微分熵 $\mathcal{H}(\pi(\cdot \mid s_t)) = \mathbb{E} _ {a \sim \pi}[-\log \pi(a \mid s_t)]$：

$$J(\pi) = \sum _ {t=0}^{T} \mathbb{E} _ {(s_t, a_t) \sim \rho _ \pi} \left[ r(s_t, a_t) + \alpha \, \mathcal{H}\left(\pi(\cdot \mid s_t)\right) \right] = \sum _ {t=0}^{T} \mathbb{E} _ {(s_t, a_t) \sim \rho _ \pi} \left[ r(s_t, a_t) - \alpha \log \pi(a_t \mid s_t) \right]$$

其中温度系数 $\alpha > 0$（单位与奖励一致）控制探索强度与回报的折中。在机器人控制中，最大熵目标带来两项实打实的收益：
1. **保留多模态备用路径，抗扰动更强**：如果绕过障碍物从左侧走和从右侧走收益相近，标准确定性策略会坍缩到其中一条路径，而最大熵策略对两条路径均赋予高概率，一旦部署时一侧受阻可平滑切换；
2. **抑制连续 Q 网络局部尖峰诱导的过早坍缩**。

### 16.5.2 双 Q 截断软 Bellman 备份与 Tanh 雅可比修正

SAC 维护两个独立初始化的动作价值网络 $Q _ {\psi_1}(s, a), \, Q _ {\psi_2}(s, a)$ 及其指数滑动平均（EMA）目标网络 $Q _ {\bar{\psi} _ 1}, \, Q _ {\bar{\psi} _ 2}$（软更新 $\bar{\psi} _ i \leftarrow \tau \psi_i + (1 - \tau)\bar{\psi} _ i, \, \tau = 0.005$）。从回放池 $\mathcal{D}$ 随机抽取状态转移四元组 $(s_t, a_t, r_t, s _ {t+1}, d_t)$ 时，先用**当前最新策略**在下一状态采样 $a _ {t+1} \sim \pi _ \theta(\cdot \mid s _ {t+1})$，取双 Q 的较小值抑制价值高估（Clipped Double-Q，源自 TD3），构造**软 Bellman 目标 $y_t$**：

$$y_t = r_t + \gamma (1 - d_t) \left( \min _ {j \in \lbrace 1, 2 \rbrace} Q _ {\bar{\psi} _ j}(s _ {t+1}, a _ {t+1}) - \alpha \log \pi _ \theta(a _ {t+1} \mid s _ {t+1}) \right)$$

两个 Critic 各自最小化均方 Bellman 残差 $L_Q(\psi_i) = \mathbb{E} _ {(s_t, a_t, r_t, s _ {t+1}) \sim \mathcal{D}} \left[ \frac{1}{2} \left(Q _ {\psi_i}(s_t, a_t) - y_t\right)^2 \right]$。

**Tanh 压缩重参数化（Squashed Gaussian）与变量代换修正**：
电机力矩或末端步长必须严格限幅在 $[-1, 1]^{d_a}$ 内。若先采样无界高斯向量 $u_t = \mu _ \theta(s_t) + \sigma _ \theta(s_t) \odot \xi$（$\xi \sim \mathcal{N}(0, I)$），再做非线性压缩 $a_t = \tanh(u_t)$，动作的对数概率密度**绝不能直接用无界高斯 $\log \mu(u_t \mid s_t)$**，必须由概率密度变量代换定理减去 $\tanh$ 导数的对数雅可比行列式：

$$\log \pi _ \theta(a_t \mid s_t) = \log \mu _ \theta(u_t \mid s_t) - \sum _ {k=1}^{d_a} \log \left(1 - \tanh^2(u _ {t, k})\right)$$

有了可微的重参数化动作 $a _ \theta(s_t, \xi) = \tanh(\mu _ \theta(s_t) + \sigma _ \theta(s_t) \odot \xi)$，Actor 直接沿 Q 网络的反传梯度更新：

$$L _ \pi(\theta) = \mathbb{E} _ {s_t \sim \mathcal{D}, \, \xi \sim \mathcal{N}(0, I)} \left[ \alpha \log \pi _ \theta\left(a _ \theta(s_t, \xi) \mid s_t\right) - \min _ {j \in \lbrace 1, 2 \rbrace} Q _ {\psi_j}\left(s_t, a _ \theta(s_t, \xi)\right) \right]$$

同时，SACv2（Haarnoja et al., 2018b）通过设定目标熵下界 $\bar{\mathcal{H}} = -\dim(\mathcal{A}) = -d_a$，自动优化对数温度 $\log \alpha$，彻底免去手工调 $\alpha$ 的负担：

$$L(\alpha) = \mathbb{E} _ {a_t \sim \pi _ \theta(\cdot \mid s_t)} \left[ -\alpha \left( \log \pi _ \theta(a_t \mid s_t) + \bar{\mathcal{H}} \right) \right]$$

### 16.5.3 PPO vs. SAC 工程账本对比

| 工程指标 | PPO（在策略 On-Policy） | SAC（离策略 Off-Policy） |
|---------|------------------------|-------------------------|
| **样本复用率（UTD）** | 低：每批数据更新 $4 \sim 10$ 次即丢弃 | 高：单条物理交互可在回放池中被抽样数千次（高 UTD 如 RLPD/DroQ 可达 $20$ 次梯度步/环境步） |
| **GPU 大规模并行吞吐** | **极高**：无超大回放池随机读写瓶颈，完美适配 Isaac Gym/Lab $4,096 \sim 16,384$ 环境单卡全显存闭环 | **较低**：高梯度步比（每环境步更新 1 次以上 Q+Actor）在数千并行环境下反而使梯度计算成为墙钟时间瓶颈 |
| **内存 / 显存账本** | 仅存当前 Rollout：如 $4096 \text{ envs} \times 24 \text{ steps} \times 48 \text{ floats} \approx 18.9\text{ MB}$ | 需存百万级回放池：$10^6$ 条低维状态仅约 $400\text{ MB}$；但若存 $10^6$ 帧 $128 \times 128 \times 3$ `uint8` 图像则高达 **$49.2\text{ GB}$ RAM** |
| **超参稳定性** | 极稳，学习率与 $\epsilon=0.2$ 跨任务鲁棒 | 对回放池预热步数、Q 值发散与奖励尺度较敏感 |
| **具身首选战场** | **仿真大规模全身运动控制**（四足、人形行走、灵巧手仿真预训练）及扩散策略在线微调（DPPO） | **真机直接微调**（如 SERL 真机插装 PCB，30–60 分钟学会精密接触任务）与昂贵慢速仿真 |

---

## 16.6 奖励塑形、奖励黑客（Reward Hacking）与真机微调

### 16.6.1 势函数奖励塑形（Potential-Based Shaping）的最优策略不变性

在 $7$ 自由度三维空间中，纯稀疏奖励（仅当方块落入目标框内距离 $< 2\text{ cm}$ 时 $r = +1$，其余全为 $0$）会让随机初始化的策略连续探索数百万步都拿不到一次非零梯度。为此工程师常手工加入稠密引导项 $F(s_t, a_t, s _ {t+1})$，把奖励改为 $\tilde{r} _ t = r_t + F(s_t, a_t, s _ {t+1})$。

但随意加稠密项极易**篡改原任务的最优解**！例如原任务稀疏奖励为“到达目标得 $+10$，每步耗时 $-0.1$”，若你随手加上未折扣距离奖励 $F(s_t) = -d(s_t, s _ {\text{goal}})$ 或接触加分 $+0.5$，智能体可能发现在目标旁边来回蹭接触点原地刷分的无穷折扣和 $\frac{0.4}{1 - 0.99} = +40$ 远高于立刻完成任务拿 $+10$ 结束回合！

Ng, Harada & Russell（ICML 1999）严格证明了**最优策略不变性充要条件**：当且仅当附加塑形项具有**折扣势函数差分形式**时，对任意状态转移核，塑形后的新 MDP $\tilde{\mathcal{M}}$ 与原 MDP $\mathcal{M}$ 拥有**完全相同的最优策略集合**（其中 $\Phi: \mathcal{S} \to \mathbb{R}$ 为有界状态势函数，且终止态规定 $\Phi(s _ {\text{term}}) = 0$）：

$$F(s_t, a_t, s _ {t+1}) = \gamma \Phi(s _ {t+1}) - \Phi(s_t)$$

**三行伸缩求和验证**：将塑形后的折扣回报展开，所有中间状态的势函数项成对精确抵消：

$$\tilde{G} _ 0 = \sum _ {t=0}^{\infty} \gamma^t \left( r_t + \gamma \Phi(s _ {t+1}) - \Phi(s_t) \right) = \sum _ {t=0}^{\infty} \gamma^t r_t + \sum _ {t=0}^{\infty} \left( \gamma^{t+1} \Phi(s _ {t+1}) - \gamma^t \Phi(s_t) \right) = G_0 - \Phi(s_0)$$

由于起点偏置 $-\Phi(s_0)$ 与智能体后续采取任何策略动作 $a _ {0:\infty}$ 完全无关，最大化 $\mathbb{E} _ \pi[\tilde{G} _ 0]$ 与最大化 $\mathbb{E} _ \pi[G_0]$ 的最优动作完全等价（最优 Q 函数仅平移了常数 $\tilde{Q}^{\ast}(s, a) = Q^{\ast}(s, a) - \Phi(s)$）。例如取负欧氏距离作势函数 $\Phi(s) = -\lVert p _ {\text{ee}}(s) - p _ {\text{obj}}(s) \rVert_2$，每靠近一步都立刻获得正反馈 $\gamma \Phi(s _ {t+1}) - \Phi(s_t) > 0$，但原地停留或来回兜圈的净塑形收益严格为零或负（因为 $\gamma < 1$），绝不会刷分死循环。

### 16.6.2 机器人真机与仿真中的四大典型 Reward Hacking 事故

真实工程中奖励往往包含多项姿态、力矩与速度指标，一旦漏掉物理边界约束，RL 优化器就会化身最刁钻的漏洞猎手（**Reward Hacking**）：

1. **击飞刷速 / 摔倒冲刺漏洞**：
   - *错误写法*：训练四足机器人向前跑，只写质心前向速度奖励 $r_t = v_x$；或训练机械臂推物体靠近目标点，写物体朝目标速度分量为正。
   - *黑客行为*：四足机器人开局猛蹬后腿向前扑倒，利用头部撞地前瞬间的俯冲峰值速度刷分后立刻触发终止；机械臂一巴掌把杯子拍飞越过目标桌沿，在飞越目标上空的几帧里狂刷距离高分。
   - *修复约束*：加入机身姿态直立惩罚 $-\lVert g _ {\text{proj}, xy} \rVert_2^2$、关节力矩平方惩罚 $-c _ \tau \lVert \tau_t \rVert_2^2$、动作二阶平滑度惩罚 $-c _ {\Delta a} \lVert a_t - a _ {t-1} \rVert_2^2$，并要求目标在终点静止保持 $N$ 步才发放完成大奖。
2. **夹爪悬停蹭分，拒绝闭合（Grasp Avoidance）**：
   - *错误写法*：给“末端距物体越近分越高” $+ w_1 \exp(-d)$，同时给“碰撞桌面或大力接触”扣重罚 $- w_2 F _ {\text{contact}}$。
   - *黑客行为*：由于探索初期每次尝试闭合夹爪都容易磕碰桌面挨罚，策略迅速收敛到局部最优——把夹爪停在物体正上方 $3\text{ mm}$ 处纹丝不动，吃满距离分且零碰撞扣分。
   - *修复约束*：距离引导采用势函数差分形式（静止悬停无增量分），或采用**分阶段门控（Staged Gating）**：只有当双指同时产生有效夹持接触且物体高度 $\Delta z > 2\text{ cm}$ 时才解锁后续搬运奖励。
3. **自杀逃避负奖励陷阱**：
   - *错误写法*：每步给追踪误差负奖励 $r_t = -e_t < 0$，而摔倒终止时直接 `done = True` 且无终止重罚。
   - *黑客行为*：既然活着每一步都是负分，越早摔倒累积负分越少（$-1 > -50$），机器人学会开局第 $1$ 步就主动劈叉自杀。
   - *修复约束*：凡有每步存活正偏置或负误差项，必须精确核算终止边界——令单步奖励有正下界（如 $r_t = \exp(-k e_t^2) > 0$），或施加大于剩余步数最大可能负分总和的摔倒惩罚。
4. **单视角视觉遮挡欺骗（Visual Reward Spoofing）**：
   - *错误写法*：真机无特权物体真值，改用固定第三视角相机的 VLM 或分类器给画面打成功分。
   - *黑客行为*：机械臂学会把宽大的手腕挡在相机与物体连线正中间，从特定遮挡角度制造出“物体已被放进盒子里”的分类器高置信假阳性。
   - *修复约束*：双视角交叉校验（固定第三视角 + 腕部内视相机同时判定）或结合夹爪宽度/力传感物理校验。

为减少手工调十几个奖励权重的试错周期，**Eureka**（Ma et al., ICLR 2024）将环境源码（含状态变量名）直接喂给大模型自动编写多组候选 Python 奖励函数，在 Isaac Gym 中并行跑完整 PPO 训练，再把各奖励分量的训练曲线统计量回传大模型反思迭代，在 Shadow Hand 五指灵巧手转笔等高维任务上搜出了超越人类工程师手写奖励的控制策略。

### 16.6.3 真机样本效率瓶颈与生成式策略微调（DPPO）

为什么不能在真机上从零直接跑 PPO？我们算清时间与复位账本：
- 假设任务需要 $2 \times 10^6$ 步环境交互才能从零收敛；在 $20\text{ Hz}$ 真机上，纯运动时间就是 $10^5\text{ s} \approx 27.8$ 小时；
- 更致命的是**无监督环境复位（Reset Problem）**：仿真里一行 `env.reset()` 耗时不到 $0.01\text{ ms}$，真机里杯子掉到地上滚出工作空间，要么靠人工弯腰捡回摆正，要么再专门训练一个复位策略（Reset Policy）。按每 $100$ 步复位一次、每次 $10\text{ s}$ 计，额外复位耗时高达 $2 \times 10^4 \times 10\text{ s} \approx 55.6$ 小时，期间任何一次失控硬撞都可能打碎减速器。

因此，当前真机操作的主流工程闭环是 **“模仿学习预训练 + 强化学习微调”**，其中针对扩散策略的代表性工作是 **DPPO（Diffusion Policy Policy Optimization，Ren et al., arXiv:2409.00588, ICLR 2025）**：
- [Ch13](ch13-diffusion-policy.md) 的 Diffusion Policy 生成一个动作块需要经过 $K$ 步反向去噪链 $a^K \to a^{K-1} \to \dots \to a^0$，直接从环境动作 $a^0$ 反向穿过整条去噪链求似然既难以解析计算，又容易梯度爆炸；
- DPPO 将“环境时间步 $t$ + 内部去噪步 $k$”构建为**双层扩散 MDP（Two-Level Diffusion MDP）**：把每一个去噪中间步骤 $p _ \theta(a_t^{k-1} \mid a_t^k, s_t)$ 本身视作一个单步高斯策略！只有当 $k = 0$ 去噪完成并在环境中真正执行动作块后才收到环境奖励，其余内部去噪步即时奖励为 $0$；随后直接用本章的 **PPO 截断目标 $\mathcal{L} _ {\text{CLIP}}$** 优化最靠近输出端的最后几步去噪高斯转移。这样既完整保留了扩散策略的多峰动作分布表达力，又把装配、插销等精密任务的成功率从人类行为克隆的 $50\\% \sim 70\\%$ 稳定推高至 $90\\%$ 以上。

有了强化学习的优化武器后，如果我们不想在真机上挨个磨损硬件，而是先在物理仿真器里单卡并行开启 $4,096$ 台虚拟机器人练好本领再零样本迁上真机，就会直面物理接触求解与现实鸿沟——这正是下一章 [Ch17: Sim-to-Real](ch17-sim-to-real.md) 的核心主题。

---

> 前置章节：[Ch15: 世界模型——World Models / Dreamer / Genie / Cosmos Policy](ch15-world-models.md)
> 后续章节：[Ch17: Sim-to-Real——仿真训练与真机部署](ch17-sim-to-real.md)
> [返回目录](README.md)

<!-- papers: isaac-gym, dreamer-v3, dppo, diffusion-policy, habitat -->
