---
title: Diffusion Policy Policy Optimization (DPPO)
slug: dppo
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2409.00588'
venue: ICLR
year: 2025
era: frontier
num: 43
generated_at: 2026-07-01T00:00:00.000Z
---

# Diffusion Policy Policy Optimization (DPPO)：双层扩散 MDP 与在线策略梯度微调

## 核心贡献（TL;DR）

模仿学习预训练出的 Diffusion Policy 受限于人类示教分布，一旦在长程精细装配（如拧桌腿、装台灯）中遇到毫米级位置偏差就会失控；而传统强化学习（PPO）又需要策略给出精确的对数似然 $\log \pi _ {\theta}(a \mid s)$，偏偏扩散模型经 $K$ 步反向去噪后的边际动作分布没有闭式概率密度。

**DPPO**（Ren et al., ICLR 2025）把“外部环境时间步 $t$ + 内部反向去噪步 $k$”联合展开为一个**双层扩散马尔可夫决策过程（Diffusion MDP）**：虽然最终动作 $a^0$ 的边际似然不可算，但**每一步反向去噪转移 $p _ {\theta}(a^{k-1} \mid a^k, s_t)$ 都是带显式均值与方差的高斯分布**。由此可直接在单步去噪高斯似然上运行 PPO 裁剪目标，配合“只微调最后 $K'$ 步去噪 + 去噪折扣因子 $\gamma _ {\text{denoise}}$”，在 Furniture-Bench 稀疏奖励长程装配上把桌腿组装成功率从 **57% 推至 97%**、圆桌组装从 **1% 推至 86%**，并零样本迁移到真实 Franka 机械臂取得 **75%–80%** 成功率（高斯微调基线真机为 **0%**）。

---

## 场景与核心痛点

### 1. 为什么模仿预训练不够，直接套 RL 又算不出梯度？

在接触密集的长程机械臂装配中，单靠 50 条人类遥操作演示训练出的 [Diffusion Policy](/papers/diffusion-policy/) 存在上限：示教者极少展示“插销偏了 2 mm 顶死在孔边后如何退回重对准”的恢复动作，开环分块执行几百步后复合误差必然爆发。引入环境稀疏奖励（装好得 $+1$，否则 $0$）做强化学习（RL）微调是最直接的出路，但把 RL 接到扩散策略上会撞上两堵硬墙：

1. **边际对数似然不可计算（Intractable Marginal Likelihood）**：标准策略梯度（REINFORCE / PPO）必须计算 $\nabla _ {\theta} \log \pi _ {\theta}(a_t^0 \mid s_t)$。但扩散策略的动作 $a_t^0$ 是从高斯白噪声 $a_t^K \sim \mathcal{N}(0, I)$ 出发，连续穿过 $K$ 次非线性神经网络去噪积分得到的：
   $$\pi _ {\theta}(a_t^0 \mid s_t) = \int p(a_t^K) \prod _ {k=1}^{K} p _ {\theta}(a_t^{k-1} \mid a_t^k, s_t)   d a_t^{1:K}$$
   该高维积分无解析解，无法直接写出 $\log \pi _ {\theta}(a_t^0 \mid s_t)$。
2. **替代路线的梯度失真与脱靶探索**：
   - **穿过整条去噪链做 Q 值反向传播（DQL / QSM）**：把 Critic $\nabla _ {a} Q(s, a^0)$ 沿 $K$ 步去噪网络做时间反向传播（BPTT），不仅显存随 $K$ 线性暴涨，更容易顺着 $Q$ 网络在分布外的虚假高峰产生梯度爆炸，破坏预训练学到的平滑动作流形；
   - **换回单峰高斯策略做 PPO**：丢失多模态与动作分块（Action Chunking）结构，仿真里靠高频抖动骗取奖励，上真机直接震荡急停（0% 成功率）。

---

## 方法拆解

### 1. 双层扩散 MDP（Two-Layer Diffusion MDP）建模

DPPO 的破局点是**转换状态与动作的定义粒度**：不再把整条 $K$ 步去噪链当成一个黑盒动作采样器，而是把每一次去噪迭代都视为一次子决策。

```text
外层环境步 t                         外层环境步 t+1
s_t ──► [a_t^K (纯噪声)]             s_{t+1} ──► [a_{t+1}^K]
          │ p_θ(a^{K-1} | a^K, s_t)                │
          ▼  r=0 (内层无环境奖励)                    ▼
        [a_t^{K-1}]                                ...
          │  ... (冻结前 K-K' 步，仅微调最后 K' 步)
          ▼
        [a_t^0 (干净动作块 T_a × D_a)] ──► 送入物理环境执行 ──► 获得环境奖励 R(s_t, a_t^0)
```

设环境观测维度为 $s_t \in \mathbb{R}^{D_s}$，扩散策略一次生成执行窗口 $T_a$ 步的动作块 $a_t^0 \in \mathbb{R}^{T_a \times D_a}$（总展开步数为 $\bar{T} = T \cdot K$）。构造双层增广 MDP：

- **增广状态**：$\bar{s} _ {(t, k)} = (s_t, a_t^k)$，同时包含当前物理观测 $s_t$ 与第 $k$ 步带噪动作草稿 $a_t^k$；
- **增广动作**：$\bar{a} _ {(t, k)} = a_t^{k-1}$，即把噪声草稿往干净动作推进一步的去噪结果；
- **转移与奖励分配**：
  - 当 $k > 1$（内层去噪步）：物理状态保持 $s_t$ 不变，下一步增广状态确定性地变为 $(s_t, a_t^{k-1})$，即时奖励 $\bar{r} _ {(t, k)} = 0$；
  - 当 $k = 1$（最后一步去噪产出 $a_t^0$）：物理环境执行动作块 $a_t^0$ 并转移至 $s _ {t+1} \sim P(\cdot \mid s_t, a_t^0)$，获得真实环境奖励 $\bar{r} _ {(t, 1)} = R(s_t, a_t^0)$，同时采样下一轮初始噪声 $a _ {t+1}^K \sim \mathcal{N}(0, I)$。

### 2. 闭式单步高斯似然与裁剪 PPO 目标

在 DDPM / 带随机方差 $\sigma_k^2$ 的 DDIM 反向过程中，给定 $(s_t, a_t^k)$，单步去噪策略是一个对角高斯分布：

$$p _ {\theta}(a_t^{k-1} \mid a_t^k, s_t) = \mathcal{N}\left(a_t^{k-1};   \mu _ {\theta}(a_t^k, k, s_t),   \sigma_k^2 I\right)$$

其中均值由噪声预测网络 $\epsilon _ {\theta}$ 显式给出：

$$\mu _ {\theta}(a_t^k, k, s_t) = \frac{1}{\sqrt{\alpha_k}} \left( a_t^k - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha} _ k}} \epsilon _ {\theta}(a_t^k, k, s_t) \right)$$

因为 $\mu _ {\theta}$ 与固定（或下界截断 $\sigma_k \ge \sigma _ {\min}$）的标准差 $\sigma_k$ 完全已知，单步对数似然可直接逐维求和算出：

$$\log p _ {\theta}(a_t^{k-1} \mid a_t^k, s_t) = -\frac{\Vert a_t^{k-1} - \mu _ {\theta}(a_t^k, k, s_t) \Vert _ 2^2}{2 \sigma_k^2} - d \log \sigma_k - \frac{d}{2}\log(2\pi)$$

其中 $d = T_a \cdot D_a$ 为动作块展平维度。有了精确的 $\log p _ {\theta}$，即可直接计算新旧策略重要性采样比率 $\rho _ {t, k}(\theta) = \frac{p _ {\theta}(a_t^{k-1} \mid a_t^k, s_t)}{p _ {\theta _ {\text{old}}}(a_t^{k-1} \mid a_t^k, s_t)}$，并只对**最后 $K'$ 个细化去噪步**（$k \in \lbrace 1, \dots, K' \rbrace$，冻结早期 $k > K'$ 的粗结构去噪步以节省显存并保持预训练流形）优化 PPO 目标：

$$\mathcal{L} _ {\text{DPPO}}(\theta) = \mathbb{E} _ {t,   k \le K'} \left[ \min\left( \rho _ {t, k}(\theta) \hat{A} _ {t, k},   \text{clip}(\rho _ {t, k}(\theta), 1 - \varepsilon, 1 + \varepsilon) \hat{A} _ {t, k} \right) \right]$$

### 3. 去噪折扣优势估计与最小手算算例

一个极关键的工程设计是**优势函数 $\hat{A} _ {t, k}$ 怎么算**。如果训练一个依赖 $(s_t, a_t^k, k)$ 的内层价值网络 $V(s_t, a_t^k)$，高维噪声输入会让 Critic 极难收敛。DPPO 直接**只训练外层环境状态价值网络 $V _ {\phi}(s_t)$**，算出环境步的 GAE 优势 $\hat{A} _ t^{\text{env}}$ 后，用**去噪折扣因子 $\gamma _ {\text{denoise}} \in (0, 1]$** 按步衰减分配给第 $k$ 个去噪步：

$$\hat{A} _ {t, k} = \gamma _ {\text{denoise}}^{k - 1}   \hat{A} _ t^{\text{env}}, \quad k \in \lbrace 1, \dots, K' \rbrace$$

物理含义非常直白：$k=1$ 是直接决定落点精度的最后一步去噪，享受 $100\\%$ 优势权重；越往前的早期去噪步（$k$ 越大）信噪比越低、对精细接触成败的直接责任越分散，按 $\gamma _ {\text{denoise}}^{k-1}$ 降权能显著压低策略梯度方差。

**最小手算算例**：设一维动作微调最后 $K' = 3$ 步，取 $\gamma _ {\text{denoise}} = 0.8$，外层 Critic 评出当前动作块成功对准插孔，环境优势 $\hat{A} _ t^{\text{env}} = +2.0$。
1. **优势衰减分配**：
   - $k = 1$（末步精修）：$\hat{A} _ {t, 1} = 0.8^0 \times 2.0 = +2.00$；
   - $k = 2$（中步成形）：$\hat{A} _ {t, 2} = 0.8^1 \times 2.0 = +1.60$；
   - $k = 3$（初调轮廓）：$\hat{A} _ {t, 3} = 0.8^2 \times 2.0 = +1.28$。
2. **单步比率与裁剪保护**：在 $k=1$ 步，设 $\sigma_1 = 0.1$，采样时旧策略均值 $\mu _ {\theta _ {\text{old}}} = 0.50$，实际采样出更准的动作 $a_t^0 = 0.55$。旧策略指数项为 $-\frac{(0.55 - 0.50)^2}{2 \times 0.01} = -0.125$。经过几步梯度更新后，新策略均值移向 $\mu _ {\theta} = 0.53$，新指数项变为 $-\frac{(0.55 - 0.53)^2}{2 \times 0.01} = -0.020$。
   则重要性采样比率为：
   $$\rho _ {t, 1} = \exp\left(-0.020 - (-0.125)\right) = \exp(0.105) \approx 1.111$$
   在 PPO 裁剪阈值 $\varepsilon = 0.2$（区间 $[0.8, 1.2]$）内未被截断，贡献目标项 $1.111 \times 2.00 = 2.222$；若某次梯度步过大令 $\mu _ {\theta}$ 猛跳到 $0.55$，此时 $\rho _ {t, 1} = \exp(0.125) \approx 1.133$ 仍安全，但若在多维累加（如 $d = 8 \times 7 = 56$ 维）下总对数差达 $+0.5$，则 $\rho = e^{0.5} \approx 1.649 > 1.2$，PPO 裁剪立刻锁死梯度，防止去噪网络塌缩。

### 4. 流形内结构化探索（On-Manifold Exploration）

为什么 DPPO 微调后的动作上真机依然丝滑，而 Gaussian-MLP 微调在真机上剧烈抖动？
- 高斯策略在动作块末端独立叠加各向同性白噪声 $a_t = \mu _ {\theta}(s_t) + \eta$，相邻时间步之间的探索扰动高频不相关，违背机械臂关节速度/加速度连续性；
- DPPO 的探索噪声是在**去噪链中间层**通过 $\sigma_k \mathcal{N}(0, I)$ 注入的，随后还要穿过预训练好的多步 1D-UNet / Transformer 去噪滤波器——**去噪网络本身把白噪声投影到了示教数据张成的平滑轨迹流形上**，探索出的是“整体向左偏 3 mm 的平滑弧线”，而非高频锯齿抖动。

---

## 关键实验与消融

论文横跨连续控制基准（OpenAI Gym）、接触丰富操作（Robomimic 状态与像素输入）以及超长程稀疏奖励装配（Furniture-Bench，单回合长达数百至上千控制步，仅由 50 条人类演示做 BC 预训练）系统评测了 DPPO（来源：arXiv:2409.00588 Section 5 / Table 1 & Figure 5–8）：

### 1. Furniture-Bench 长程稀疏奖励装配与零样本真机迁移

| 任务（50 条演示预训练 + 稀疏奖励 RL） | 预训练 Diffusion Policy (BC) | Gaussian-MLP + PPO 微调 | IDQL / DQL / QSM 等扩散 RL 基线 | DPPO（本文） |
| :--- | :---: | :---: | :---: | :---: |
| **One-leg（单桌腿对准拧紧，仿真）** | 57% | 虽能刷高仿真分但轨迹剧烈抖动 | 难以突破预训练瓶颈或训练发散 | **97%** |
| **Lamp（台灯底座+灯泡+灯罩组装，仿真）** | 12% | 低（多阶段卡死） | < 30% | **87%** |
| **Round-table（圆桌多部件长程组装，仿真）** | 1% | 接近 0% | 接近 0% | **86%** |
| **One-leg 零样本 Sim-to-Real（真实 Franka）** | ~50% 量级 | **0%**（高频抖动触发硬件失稳） | 未能有效迁移 | **75%–80%** |

### 2. Robomimic 操作基准与核心超参消融结论

- **Robomimic（Lift / Can / Square / Transport）**：在最难的精密方螺母套柱（`Square`）与双臂协同搬运（`Transport`）任务上，无论低维状态还是高维像素输入，DPPO 微调后成功率稳定达到 **> 90%**，全面超越 DIPO、QSM、IDQL、DQL 以及 GMM-PPO。
- **微调去噪步数 $K'$ 的甜点**：状态策略总去噪步 $K=20$（DDPM）时，只微调最后 **$K' = 10$ 步**；像素策略用 DDIM 加速至 $K=5$–$10$ 步时，微调最后 **$K' = 5$ 步**即可拿到近乎全步微调的收益，同时把反向传播显存与每轮更新耗时砍半。
- **末端最小探索噪声下界 $\sigma _ {\min}$**：标准 DDPM 在 $k \to 1$ 时 $\sigma_k \to 0$，会导致 $\log p _ {\theta}$ 分母趋零、比率爆炸；给微调步施加最小标准差截断（如 $\sigma _ {\min} \in [0.01, 0.1]$）是保证 PPO 比率稳定的必要工程护栏。

---

## 失效边界与工程代价

1. **依赖高质量仿真环境做百万步 On-Policy 交互**：PPO 是典型的同策略（On-Policy）算法，Furniture-Bench 上把 `Round-table` 从 1% 推到 86% 需要在 IsaacGym GPU 并行仿真器中采样数百万环境步。若目标任务（如揉面团、叠软布）缺乏高保真并行物理仿真，直接在单台真实机械臂上跑 DPPO 采样时间不可接受。
2. **必须有“能偶尔拿到非零奖励”的模仿预训练底座**：在极端稀疏奖励（几百步装配完才给 $+1$）下，若预训练 BC 成功率为严格的 $0\\%$（连第一阶段抓取都做不对），PPO 拿不到任何正优势样本（$\hat{A} _ t^{\text{env}} \equiv 0$），DPPO 同样无法凭空冷启动。
3. **有效轨迹长度膨胀 $K'$ 倍带来的显存开销**：每次环境动作块更新需要存下 $K'$ 个去噪时间步的中间激活与旧对数概率，单轮 PPO minibatch 计算量约为普通单步 MLP 策略的 $K'$ 倍（5–10 倍）。

---

## 技术谱系与导读关联

- **上游基座**：[Diffusion Policy](/papers/diffusion-policy/)（提供多模态动作分块预训练模型）与 PPO（[Ch16: 强化学习基础](../guide/ch16-rl-basics.md) 中的裁剪策略梯度算子）。
- **同代路线对比**：相比靠 Critic 对动作求导的 DQL / QSM，DPPO 证明了**在扩散去噪转移内部做无导数/一阶高斯策略梯度**远比跨去噪链对 $Q$ 求导更稳；后续针对 Flow Matching 策略（如 [π₀](/papers/pi0/)）的在线 RL 微调（Flow-RL / ReinFlow）也直接沿用了“给确定性 ODE 补微小随机噪声转成离散步高斯 MDP”的同一数学范式。
- **导读定位**：衔接 **[Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)** 与 **[Ch16: 强化学习基础](../guide/ch16-rl-basics.md)**，回答“模仿学习撞上人类示教天花板后，如何用 RL 在线突破而不毁掉扩散模型的平滑流形”。

---

## 文献信息

```bibtex
@inproceedings{ren2025dppo,
  title     = {Diffusion Policy Policy Optimization},
  author    = {Allen Z. Ren and Justin Lidard and Lars L. Ankile and Anthony Simeonov and Pulkit Agrawal and Anirudha Majumdar and Benjamin Burchfiel and Hongkai Dai and Max Simchowitz},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2409.00588}
}
```

- **arXiv**：[2409.00588](https://arxiv.org/abs/2409.00588)
- **项目主页与代码**：`https://diffusion-policy-policy-optimization.github.io`
