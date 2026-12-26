# Ch15: 世界模型——World Models / Dreamer / Genie / Cosmos Policy

> Part 4: 训练与部署基建
> 前置章节：[Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](ch14-imitation-learning.md)
> 后续章节：[Ch16: 强化学习基础——PPO / SAC / Reward Shaping](ch16-rl-basics.md)
> [返回目录](README.md)

---

## 15.1 真机交互的物理瓶颈与世界模型定义

在 [Ch14](ch14-imitation-learning.md) 的模仿学习中，策略只在专家覆盖过的状态分布上做监督拟合，一旦偏离轨迹就会产生复合误差；如果改用纯无模型强化学习（Model-Free RL，详见 [Ch16](ch16-rl-basics.md)）让机器人在试错中自己纠偏，又会立刻撞上**物理时间的硬墙**。

算一笔真机交互账：一台 7 自由度机械臂以 $20\text{ Hz}$ 控制频率执行抓取任务，单条轨迹耗时 $5\text{ s}$（$100$ 步），失败后人工或脚本复位场景平均耗时 $10\text{ s}$。即便全天 $24$ 小时不间断运行，一天最多只能采集约 $5,760$ 条轨迹（约 $5.76 \times 10^5$ 步）——而无模型强化学习从零学会视觉连续控制往往需要 $10^6 \sim 10^8$ 步交互，其间伴随电机发热、线缆磨损以及高速碰撞损坏夹爪的风险。

**世界模型（World Model）**解决的核心问题是：**用历史交互或视频数据训练一个可微分的环境动力学代理模型，把高成本、不可加速的物理试错转移到紧凑潜空间（Latent Space）中并行展开（Rollout）**。

从输入输出接口看，一个面向控制的潜空间世界模型包含三个耦合算子：

1. **观测编码器（Encoder）**：将高维传感器原始观测 $x_t$（例如 $64 \times 64 \times 3$ 的 RGB 图像与关节角向量）压缩为低维潜状态 $s_t \in \mathbb{R}^d$（通常 $d \sim 10^2 \text{--} 10^3$）。
2. **潜空间动力学模型（Dynamics / Transition Model）**：给定当前潜状态 $s_t$ 与候选动作 $a_t$，在不接触真实物理环境、不解码回高维像素的前提下，预测下一时刻潜状态分布 $p(\hat{s} _ {t+1} \mid s_t, a_t)$。
3. **任务评价头（Reward / Value / Continuation Heads）**：从潜状态预测即时奖励 $\hat{r} _ t$、折扣累积价值 $\hat{V}(s_t)$ 以及轨迹未终止概率 $\hat{c} _ t \in [0, 1]$。

```
真实环境采样 (慢 · 物理受限):
  x_t (RGB + 本体状态) ──► 执行 a_t ──► 物理世界演化 (50 ms/步) ──► x_{t+1}, r_t

潜空间世界模型展开 (快 · GPU 批并行):
  x_t ──► Encoder ──► s_t ──┬──► Dynamics(s_t, a_t) ──► ŝ_{t+1} ──► Dynamics(ŝ_{t+1}, a_{t+1}) ──► ...
                            └──► Reward / Value Head ──► r̂_t, V̂(s_t)   (单张 GPU 每秒可推演 >10^5 步)
```

围绕“如何表示潜状态”与“从哪里获取物理先验”，具身世界模型经历了三代演进：
- **两阶段解耦潜模型**：Ha & Schmidhuber (2018) 的 `VAE + MDN-RNN`，证明策略可以完全在“梦境”潜空间内训练并迁移回原环境；
- **端到端循环状态空间模型（RSSM）**：DreamerV1 → V2 → V3 与真机部署框架 DayDreamer，用“确定性循环记忆 + 离散随机潜变量”解决了多步潜空间想象的梯度反传与跨任务数值稳定问题；
- **大规模视频基座世界模型**：Genie 从无动作互联网视频中无监督提取离散潜动作，Cosmos Policy 则通过**隐帧注入（Latent Frame Injection）**将本体状态、动作块、未来观测与价值函数统一塞进预训练视频扩散模型的潜帧序列。

---

## 15.2 Ha & Schmidhuber (2018)：V-M-C 架构与“梦境作弊”教训

David Ha 与 Jürgen Schmidhuber 在 *World Models*（arXiv:1803.10122, NeurIPS 2018）中提出了经典的 **V-M-C 三模块分阶段架构**，在顶视赛车 `CarRacing-v0` 与第一人称射击闪避 `VizDoom: Take Cover` 上首次跑通了纯潜空间策略演化。

### 15.2.1 输入输出维度与三阶段解耦训练

以 `CarRacing-v0` 为例，原始输入是 $64 \times 64 \times 3$ 的 RGB 图像，输出是 $3$ 维连续控制量 $a_t \in \mathbb{R}^3$（转向角 $[-1, 1]$、油门 $[0, 1]$、刹车 $[0, 1]$）：

| 模块 | 网络结构 | 输入张量 | 输出张量 | 参数量 | 训练方式 |
|------|---------|---------|---------|--------|---------|
| **V（Vision）** | 卷积变分自编码器（ConvVAE） | 单帧图像 $x_t \in [0,1]^{64 \times 64 \times 3}$ | 高斯潜向量 $z_t \sim \mathcal{N}(\mu_t, \sigma_t^2 I) \in \mathbb{R}^{32}$ | $4.35 \times 10^6$ | 随机策略采集 $10,000$ 条轨迹，单帧重建 + KL 损失 |
| **M（Memory）** | LSTM + 混合密度网络（MDN-RNN） | $(z_t \in \mathbb{R}^{32}, \, a_t \in \mathbb{R}^3, \, h_t \in \mathbb{R}^{256})$ | $K=5$ 分量高斯混合分布参数与终止预测 | $4.22 \times 10^5$ | 固定 V，最小化下一潜向量 $z _ {t+1}$ 的负对数似然 |
| **C（Controller）** | 单层线性映射（无隐藏层） | 拼接特征 $[z_t; h_t] \in \mathbb{R}^{288}$ | 连续动作 $a_t = \tanh(W_c [z_t; h_t] + b_c) \in \mathbb{R}^3$ | **$867$**（$288 \times 3 + 3$） | 固定 V 与 M，用无梯度进化算法 CMA-ES 搜索权重 |

**为什么 M 模块必须输出高斯混合分布（MDN）而非单高斯均方误差？**
物理环境的未来演化常具有多峰不确定性（例如 `VizDoom` 里的怪兽在下一时刻可能向左发射火球，也可能向右发射火球）。若用单高斯分布或 MSE 损失拟合双峰目标，最优解会落在两个峰正中间的低概率区（“火球分裂在屏幕中央”的模糊伪影）。MDN-RNN 显式建模 $K=5$ 个高斯分量的混合分布，并引入采样温度 $\tau$ 控制不确定性幅度：

$$p(z _ {t+1} \mid a_t, z_t, h_t) = \sum _ {k=1}^{K} \pi_k(a_t, z_t, h_t) \, \mathcal{N}\left(z _ {t+1} \mid \mu_k(a_t, z_t, h_t), \, \tau \sigma_k^2(a_t, z_t, h_t)\right)$$

其中 $\pi_k \ge 0$ 且 $\sum _ {k=1}^{K} \pi_k = 1$ 为第 $k$ 个分支的混合权重，$\mu_k, \sigma_k \in \mathbb{R}^{32}$ 为对应分支的均值与标准差。

### 15.2.2 关键实验证据与“对抗性利用世界模型漏洞”

原论文实验（Section 3 & Section 4）揭示了两个直接影响后续世界模型设计的结论：

1. **特征表示压缩让极简策略具备强控制力**：在 `CarRacing-v0`（平均得分 $\ge 900$ 视为解决）中，仅接收当前帧 $[z_t]$ 的线性控制器得分为 $632 \pm 251$（缺乏速度与角速度记忆）；拼入 LSTM 隐状态 $[z_t; h_t]$ 后，仅 $867$ 个参数的线性层在 $100$ 局测试中取得 **$906 \pm 21$** 分，超越当时全连接深度 RL 基线（A3C 约 $591 \sim 652$ 分）。
2. **确定性梦境会被优化器“钻漏洞”（Dream Exploitation）**：在 `VizDoom: Take Cover`（存活超过 $750$ 步视为解决）中，作者让控制器 **完全在 M 模块生成的虚拟潜轨迹中训练**，再零样本迁回真实 Doom 游戏引擎测试（原论文 Section 4, Table 2）：
   - 当梦境采样温度极低（$\tau = 0.1$，近似确定性动力学）时，控制器在虚拟梦境里轻松刷出超过 $2,000$ 步的“满分”，但迁回真实游戏后平均得分暴跌至 **$193 \pm 58$**（甚至不如随机策略的 $210$ 分）——因为 CMA-ES 发现了一组特定摆动动作，能卡住 LSTM 状态转移的拟合盲区，使虚拟环境永远不生成火球；
   - 当将梦境温度提高到 **$\tau = 1.15$**（人为放大环境转移噪声，让确定性漏洞无法稳定复现）时，虚拟环境变难，但迁回真实游戏后的平均存活步数跃升至 **$1,092 \pm 556$**，成功通关。

**V-M-C 的结构性局限**：V 模块靠纯无监督图像重建训练，会把大量编码容量浪费在云彩、地板纹理等与任务无关的背景像素上，却可能漏掉只有几个像素大小的远处火球或薄零件；同时 CMA-ES 无梯度搜索只适用于百/千级参数的小控制器，无法扩展到百万级参数的深度视觉策略。

---

## 15.3 Dreamer 系列与 RSSM：潜空间想象与跨领域数值稳定

Hafner 等人在 DreamerV1（ICLR 2020）、DreamerV2（ICLR 2021）与 DreamerV3（arXiv:2301.04104, Nature 2025）中打通了端到端梯度链路：一方面让任务奖励梯度共同塑造表征，另一方面用解析梯度（或 Straight-Through 策略梯度）替代进化搜索，直接在潜空间展开的轨迹上训练 Actor-Critic。

### 15.3.1 RSSM（循环状态空间模型）的数学形式化

为什么潜动力学既需要确定性循环向量，又需要随机潜变量？如果只有确定性 GRU 隐状态 $h_t$，多步展开会退化为单均值平滑预测，无法表达部分可观测与随机碰撞；如果只有纯随机马尔可夫潜变量 $z_t$，长时程记忆在多步采样噪声下会迅速耗散。**RSSM（Recurrent State-Space Model）** 将完整模型状态定义为拼接向量 $s_t = [h_t; z_t]$，由五个共享参数 $\phi$ 的子模块协同计算（以 DreamerV3 符号体系为准）：

- **序列模型（确定性记忆，GRU）**：

$$h_t = f _ \phi(h _ {t-1}, z _ {t-1}, a _ {t-1})$$

- **编码器（后验分布，仅在接触真实观测 $x_t$ 时使用）**：

$$z_t \sim q _ \phi(z_t \mid h_t, x_t)$$

- **动力学预测器（先验分布，在潜空间“闭眼想象”时使用）**：

$$\hat{z} _ t \sim p _ \phi(\hat{z} _ t \mid h_t)$$

- **观测解码器、奖励预测头与继续标志预测头**：

$$\hat{x} _ t \sim p _ \phi(x_t \mid h_t, z_t), \quad \hat{r} _ t \sim p _ \phi(r_t \mid h_t, z_t), \quad \hat{c} _ t \sim p _ \phi(c_t \mid h_t, z_t)$$

注意训练阶段与想象阶段的切换开关：**更新世界模型时**，系统拥有回放池中的真实序列 $(x _ {1:T}, a _ {1:T}, r _ {1:T}, c _ {1:T})$，每一步用后验 $q _ \phi(z_t \mid h_t, x_t)$ 提取真实状态，并强迫先验 $p _ \phi(\hat{z} _ t \mid h_t)$ 逼近后验；**训练策略（Imagination Rollout）时**，系统从某个历史状态 $s_0 = (h_0, z_0)$ 出发，完全切断图像编码器与解码器，只用先验 $\hat{z} _ \tau \sim p _ \phi(\hat{z} _ \tau \mid h _ \tau)$ 与当前策略 $a _ \tau \sim \pi _ \theta(a _ \tau \mid \hat{s} _ \tau)$ 在紧凑潜空间向前自回归递推 $H = 15$ 步（DreamerV3 为 $16$ 步）。

### 15.3.2 离散分类潜变量、KL 平衡、Free Bits 与 Symlog 变换

从 DreamerV1 到 DreamerV3 的性能跃迁，来自四项针对潜空间坍缩与梯度爆炸的硬核数值设计：

1. **$32 \times 32$ 离散分类潜空间 + 1% Unimix（DreamerV2/V3）**：
   DreamerV1 用 $30$ 维对角高斯表示 $z_t$，在 Atari 等离散突变场景下容易欠拟合。DreamerV2/V3 改将 $z_t$ 表示为 **$32$ 组独立的 $32$ 类分类分布（Categorical Distribution）**，每次采样得到 $32$ 个 $32$ 维 one-hot 向量（展平为 $1024$ 维稀疏二值向量，共 $32^{32} \approx 1.46 \times 10^{48}$ 种组合），反向传播采用 Straight-Through 梯度估计器：$z_t = \operatorname{onehot}(\operatorname{sample}(p)) + p - \operatorname{sg}(p)$（其中 $\operatorname{sg}(\cdot)$ 为 `stop_gradient`）。
   为防止某类预测概率趋近 $0$ 导致 KL 散度中 $\ln p$ 数值爆炸，DreamerV3 对所有分类分布强制混入 $1\\%$ 均匀分布（Unimix）：

$$p _ {\text{unimix}}(k) = 0.99 \cdot \text{softmax}(\ell) _ k + 0.01 \cdot \frac{1}{K}, \quad K = 32$$

2. **KL 平衡（KL Balancing）与 1 nat Free Bits**：
   直接最小化 $D _ {\text{KL}}[q _ \phi \parallel p _ \phi]$ 会同时对后验编码器 $q _ \phi$ 和先验预测器 $p _ \phi$ 施力：训练初期先验一团糟，后验为了迁就先验会主动丢弃观测信息，输出容易预测的常数噪声（即**后验坍缩 Posterior Collapse**）。DreamerV3 用 `sg` 把双向梯度彻底拆开，并加上 $1\text{ nat}$（约 $1.44\text{ bit}$）的免罚下界（Free Bits）：

$$L _ {\text{dyn}}(\phi) = \max\left(1, \, D _ {\text{KL}}\left[\text{sg}(q _ \phi(z_t \mid h_t, x_t)) \parallel p _ \phi(\hat{z} _ t \mid h_t)\right]\right)$$

$$L _ {\text{rep}}(\phi) = \max\left(1, \, D _ {\text{KL}}\left[q _ \phi(z_t \mid h_t, x_t) \parallel \text{sg}(p _ \phi(\hat{z} _ t \mid h_t))\right]\right)$$

   世界模型总损失为 $L(\phi) = \beta _ {\text{pred}} L _ {\text{pred}}(\phi) + \beta _ {\text{dyn}} L _ {\text{dyn}}(\phi) + \beta _ {\text{rep}} L _ {\text{rep}}(\phi)$，固定取 $\beta _ {\text{pred}} = 1.0, \, \beta _ {\text{dyn}} = 1.0, \, \beta _ {\text{rep}} = 0.1$。这一组权重意味着：**用 $10$ 倍于约束后验的力道逼迫先验追赶后验**，且一旦两者散度小于 $1\text{ nat}$，立刻停止压缩表征，把全部梯度留给预测精度 $L _ {\text{pred}}$。

3. **Symlog 双曲对数压缩（跨任务固定超参的关键）**：
   不同控制任务的奖励与本体观测尺度相差数个数量级（稀疏抓取奖励为 $0/1$，人形奔跑速度奖励可达数百，某些惩罚项达 $-10^4$）。DreamerV3 对连续向量观测、奖励与价值目标统一施加双对称对数变换 $\text{symlog}$ 及其逆变换 $\text{symexp}$：

$$\text{symlog}(x) = \text{sign}(x) \ln(|x| + 1), \quad \text{symexp}(y) = \text{sign}(y)\left(e^{|y|} - 1\right)$$

   在 $|x| \ll 1$ 时，$\text{symlog}(x) \approx x$ 保持近似线性高分辨率；在 $|x| \gg 1$ 时按对数压缩极端离群值，无需按任务裁剪奖励或手工归一化。

4. **潜空间 $\lambda$-Return 想象估值**：
   在长度 $H=15$ 的想象轨迹 $(\hat{s} _ {0:H}, a _ {0:H-1}, \hat{r} _ {1:H}, \hat{c} _ {1:H})$ 上，Critic 预测各步价值 $v _ \psi(\hat{s} _ \tau)$，并自后向前递推 $\lambda$-回报 $R _ \tau^{\lambda}$：

$$R_H^{\lambda} = v _ \psi(\hat{s} _ H), \quad R _ \tau^{\lambda} = \hat{r} _ {\tau+1} + \gamma \hat{c} _ {\tau+1} \left( (1 - \lambda) v _ \psi(\hat{s} _ {\tau+1}) + \lambda R _ {\tau+1}^{\lambda} \right) \quad (\tau = H-1, \dots, 0)$$

### 15.3.3 最小可跟算例：Symlog 压缩、Free Bits 与 3 步想象 $\lambda$-回报

我们用一组具体数字手算一遍 DreamerV3 的单次想象更新：

1. **Symlog 跨尺度压缩**：
   - 微小稠密奖励 $r = 0.05 \implies \text{symlog}(0.05) = \ln(1.05) \approx 0.0488$（几乎无损保留梯度分辨率）；
   - 碰撞大额惩罚 $r = -1000 \implies \text{symlog}(-1000) = -\ln(1001) \approx -6.9088$（幅度缩小 $145$ 倍，不会炸穿网络权重）。
2. **KL Balancing + Free Bits 梯度路由**：
   - 假设第 $t$ 步后验与先验的真实散度 $D _ {\text{KL}} = 2.5\text{ nats} > 1\text{ nat}$：此时 Free Bits 未触发，$L _ {\text{dyn}}$ 对先验网络产生系数为 $1.0$ 的梯度，$L _ {\text{rep}}$ 对编码器产生系数为 $0.1$ 的微弱正则梯度；
   - 训练后期先验已学准，$D _ {\text{KL}}$ 降至 $0.65\text{ nats} < 1\text{ nat}$：$\max(1, 0.65) = 1$（常数），$L _ {\text{dyn}}$ 与 $L _ {\text{rep}}$ 对网络参数的偏导数**同时精确归零**，编码器得以全力保留细小视觉特征。
3. **3 步潜空间想象 $\lambda$-回报递推**：
   设想象步长 $H = 3$，折扣 $\gamma = 0.99$，$\lambda = 0.95$，想象过程未终止（$\hat{c} _ {1:3} = 1$）。世界模型预测奖励 $\hat{r} _ 1 = 0.2, \, \hat{r} _ 2 = 0.5, \, \hat{r} _ 3 = 1.0$；Critic 对潜状态估值 $v(\hat{s} _ 1) = 1.4, \, v(\hat{s} _ 2) = 1.1, \, v(\hat{s} _ 3) = 0.4$。从末端 $\tau = 3$ 倒推：
   - 边界：
     $$R_3^{\lambda} = v(\hat{s} _ 3) = 0.4$$
   - $\tau = 2$：
     $$R_2^{\lambda} = \hat{r} _ 3 + \gamma \left[(1 - 0.95) v(\hat{s} _ 3) + 0.95 R_3^{\lambda}\right] = 1.0 + 0.99 \times 0.4 = 1.396$$
   - $\tau = 1$：
     $$R_1^{\lambda} = \hat{r} _ 2 + 0.99 \left[0.05 \times 1.1 + 0.95 \times 1.396\right] = 0.5 + 0.99 \times (0.055 + 1.3262) = 0.5 + 1.3674 = 1.8674$$
   - $\tau = 0$：
     $$R_0^{\lambda} = \hat{r} _ 1 + 0.99 \left[0.05 \times 1.4 + 0.95 \times 1.8674\right] = 0.2 + 0.99 \times (0.07 + 1.7740) = 0.2 + 1.8256 = 2.0256$$
   Actor 随即最大化这组完全在潜空间算出的优势信号 $R _ \tau^{\lambda} - v(\hat{s} _ \tau)$，无需解码哪怕一帧 RGB 图像。

凭借这套机制，DreamerV3 用**同一组超参数**横跨 Atari、ProcGen、DMC 连续控制等 $150+$ 个任务，并在无需人类演示的情况下首次在 Minecraft 中从零收集钻石（$10^8$ 环境步，单张 A100 GPU）。在机器人真机侧，**DayDreamer**（Wu et al., CoRL 2022, arXiv:2206.14176）将 DreamerV2 直接部署到 **Unitree A1 四足机器人**上：不借助任何物理仿真器预训练，从四脚朝天的零初始策略出发，后台线程异步拟合 RSSM 并每秒做上千步 $H=15$ 潜空间想象，**仅用 1 小时真实物理交互**就学会了四足站立、行走与抗推恢复，并在 UR5 与 XArm 机械臂上学会了视觉拾取。

### 15.3.4 代码实现：带离散 Unimix 与 KL 平衡的最小 RSSM

下面给出严格对齐时间步下标 $h_t = f _ \phi(h _ {t-1}, z _ {t-1}, a _ {t-1})$、包含 $32 \times 32$ 离散采样 Straight-Through 梯度、1% Unimix 与 KL 平衡（含 1 nat Free Bits）的可运行 PyTorch 核心模块：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, kl_divergence


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


class DiscreteRSSM(nn.Module):
    """DreamerV3 风格离散 RSSM 核心模块（向量观测简化版）"""

    def __init__(self, obs_dim=48, act_dim=7, hidden_dim=512, stoch_groups=32, stoch_classes=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.stoch_groups = stoch_groups
        self.stoch_classes = stoch_classes
        self.stoch_dim = stoch_groups * stoch_classes
        state_dim = hidden_dim + self.stoch_dim

        # 1. 序列模型 h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])
        self.in_proj = nn.Sequential(nn.Linear(self.stoch_dim + act_dim, hidden_dim), nn.SiLU())
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # 2. 先验动力学头 p(z_hat_t | h_t) 与 后验编码头 q(z_t | h_t, symlog(x_t))
        self.prior_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.stoch_dim)
        )
        self.post_head = nn.Sequential(
            nn.Linear(hidden_dim + obs_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, self.stoch_dim)
        )

        # 3. 观测解码与奖励预测头（在 symlog 空间回归）
        self.obs_decoder = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, obs_dim))
        self.rew_head = nn.Sequential(nn.Linear(state_dim, 256), nn.SiLU(), nn.Linear(256, 1))

    def _dist_and_sample(self, logits: torch.Tensor, unimix: float = 0.01):
        # logits: (B, 32 * 32) -> (B, 32, 32)
        logits = logits.view(-1, self.stoch_groups, self.stoch_classes)
        probs = F.softmax(logits, dim=-1)
        probs = (1.0 - unimix) * probs + unimix / self.stoch_classes
        dist = OneHotCategorical(probs=probs)
        # Straight-Through 梯度估计：前向为离散 one-hot，反向沿连续 probs 传梯度
        sample = dist.sample() + probs - probs.detach()
        return probs, sample.flatten(start_dim=-2)

    def observe_loss(self, obs_seq: torch.Tensor, act_seq: torch.Tensor, rew_seq: torch.Tensor):
        """
        世界模型训练前向：
        obs_seq: (T, B, obs_dim), act_seq: (T, B, act_dim), rew_seq: (T, B, 1)
        约定 act_seq[t-1] 触发从 t-1 到 t 的状态转移；t=0 时置零前一步动作
        """
        T, B, _ = obs_seq.shape
        device = obs_seq.device
        h = torch.zeros(B, self.hidden_dim, device=device)
        z = torch.zeros(B, self.stoch_dim, device=device)
        prev_a = torch.zeros(B, act_seq.shape[-1], device=device)

        loss_pred, loss_dyn, loss_rep = 0.0, 0.0, 0.0
        obs_target = symlog(obs_seq)
        rew_target = symlog(rew_seq)

        for t in range(T):
            h = self.gru(self.in_proj(torch.cat([z, prev_a], dim=-1)), h)
            prior_probs, _ = self._dist_and_sample(self.prior_head(h))
            post_probs, z = self._dist_and_sample(self.post_head(torch.cat([h, obs_target[t]], dim=-1)))

            feat = torch.cat([h, z], dim=-1)
            loss_obs = F.mse_loss(self.obs_decoder(feat), obs_target[t])
            loss_rew = F.mse_loss(self.rew_head(feat), rew_target[t])
            loss_pred = loss_pred + loss_obs + loss_rew

            # KL Balancing + 1 nat Free Bits（对 32 个分类组求和后再对 batch 取均值）
            kl_dyn = kl_divergence(
                OneHotCategorical(probs=post_probs.detach()),
                OneHotCategorical(probs=prior_probs),
            ).sum(dim=-1).mean()
            kl_rep = kl_divergence(
                OneHotCategorical(probs=post_probs),
                OneHotCategorical(probs=prior_probs.detach()),
            ).sum(dim=-1).mean()

            loss_dyn = loss_dyn + torch.clamp(kl_dyn, min=1.0)
            loss_rep = loss_rep + torch.clamp(kl_rep, min=1.0)
            prev_a = act_seq[t]

        total = (loss_pred + 1.0 * loss_dyn + 0.1 * loss_rep) / T
        return {"total": total, "pred": loss_pred / T, "dyn": loss_dyn / T, "rep": loss_rep / T}

    def imagine_rollout(self, h0: torch.Tensor, z0: torch.Tensor, policy_fn, horizon: int = 15):
        """潜空间闭眼想象：不调用 post_head 与 obs_decoder"""
        h, z = h0, z0
        states, rewards = [], []
        for _ in range(horizon):
            feat = torch.cat([h, z], dim=-1)
            action = policy_fn(feat)
            h = self.gru(self.in_proj(torch.cat([z, action], dim=-1)), h)
            _, z = self._dist_and_sample(self.prior_head(h))
            next_feat = torch.cat([h, z], dim=-1)
            pred_rew = symexp(self.rew_head(next_feat))
            states.append(next_feat)
            rewards.append(pred_rew)
        return torch.stack(states), torch.stack(rewards)
```

---

## 15.4 从无标签视频学可控世界：Genie 的潜动作瓶颈

Dreamer 系列仍受限于一个前提：**训练数据必须带有动作标签 $a_t$**。互联网上存有数以百万小时计的人类第一视角操作、自动驾驶与游戏视频，但它们全都是“无动作裸视频（Action-free Videos）”。如果直接训一个无条件视频预测模型 $p(x _ {t+1} \mid x _ {1:t})$，它只能随机续播视频，无法回答“如果我此刻向左推，画面会怎么变”的反事实控制问题。

**Genie**（Bruce et al., ICML 2024, arXiv:2402.15391，$11\text{B}$ 参数）给出了从纯无标签视频中自监督长出“控制手柄”的机制。它全部基于时空 Transformer（ST-Transformer，空间自注意力与带因果掩码的时间自注意力交替堆叠，使计算复杂度对帧数 $T$ 呈线性增长），由三个模块分两阶段协同工作：

1. **时空视频分词器（Video Tokenizer，ST-ViViT VQ-VAE）**：将连续视频帧序列压缩为离散时空视觉 token $z _ {1:T}$。
2. **潜动作模型（Latent Action Model, LAM）**：在训练阶段同时观察历史原始像素帧 $x _ {1:t}$ 和**未来下一帧原始像素** $x _ {t+1}$，推断导致这一帧间变化的离散潜动作 $\tilde{a} _ t \in \lbrace 0, 1, \dots, |A|-1 \rbrace$。
   - **极窄 VQ 信息瓶颈（$|A| = 8$）**：为什么码本大小强制设成只有 $8$ 个离散值（仅 $\log_2 8 = 3\text{ bits}$ 信息容量）？因为 LAM 在训练时“偷看”了真实下一帧 $x _ {t+1}$。如果 $\tilde{a} _ t$ 是高维连续向量，LAM 会直接把整张 $x _ {t+1}$ 压缩塞进 $\tilde{a} _ t$ 里作弊，导致下游动力学模型退化为恒等拷贝器，推理时一旦拿走 $x _ {t+1}$ 就彻底失效。强制压缩到 $3\text{ bits}$ 后，$\tilde{a} _ t$ 装不下像素纹理，只能编码最核心的控制分支（如“左移”“右移”“跳跃”“静止”）。
   - **直接吃原始像素而非视觉 Token**：原论文消融实验证明，若让 LAM 输入离散化后的视觉 token，高频细微运动信息在量化时丢失，可控性指标 $\Delta\text{PSNR}$（固定同一初始帧、枚举不同潜动作引起的生成画面峰值信噪比差异）会出现显著下滑。
3. **动力学模型（Dynamics Model，MaskGIT 架构）**：输入当前及历史视觉 token $z _ {1:t}$ 与 LAM 提取的潜动作序列 $\tilde{a} _ {1:t}$（通过加性嵌入注入），并行掩码预测下一帧视觉 token $\hat{z} _ {t+1}$。

**推理阶段的模块剥离**：训练完成后，**直接丢弃 LAM**，由人类按键或下游策略网络直接向 Dynamics Model 输入整数动作 $a_t \in \lbrace 0, \dots, 7 \rbrace$。在 $30,000$ 小时无动作 2D 横版游戏视频与 RT-1 机械臂无标签视频上训练后，Genie 涌现出了跨场景一致的潜动作语义——输入任意单张新图像（甚至手绘草图），同一个潜动作编号在不同场景下稳定对应同一类物理位移方向。这一潜动作提取范式直接启发了后续具身基座模型（如 LAPA、UniVLA）利用海量无标注人类操作视频预训练动作先验。

---

## 15.5 视频扩散模型直通控制与规划：Cosmos Policy 的隐帧注入机制

早期把预训练视频模型用于机器人的路线，普遍采用繁琐的“多阶段拼接”：先在机器人视频上微调视频生成模型，再额外拼一个逆动力学网络（IDM）或独立动作扩散头去从生成的视频里反推关节动作。这种串联架构不仅训练链路割裂、推理延迟叠加，而且动作头本身吃不到视频基座模型原有的去噪扩散分布建模能力。

**Cosmos Policy**（Kim et al., NVIDIA & Stanford, 本地原文 `papers/cosmos-policy/paper.md`）走通了一条极简且强悍的路线：**对预训练视频扩散基座模型 `Cosmos-Predict2-2B-Video2World` 不做任何网络结构修改、不加任何独立动作头，仅通过单阶段后训练（Single-Stage Post-Training）与隐帧注入（Latent Frame Injection），让同一个 2B 视频扩散 Transformer 同时充当多视角策略 $\pi$、世界模型 $\hat{T}$ 与价值函数 $V$**。

### 15.5.1 视频基座与 EDM 去噪目标

底座模型 `Cosmos-Predict2-2B` 采用 `Wan2.1` 时空因果 VAE 分词器（原文 Section 3）：一段形状为 $(1 + T) \times H \times W \times 3$ 的 RGB 视频被编码为连续潜帧张量

$$\mathbf{x} _ 0 \in \mathbb{R}^{(1 + T') \times H' \times W' \times 16}, \quad T' = \frac{T}{4}, \quad H' = \frac{H}{8}, \quad W' = \frac{W}{8}$$

其中第 $1$ 帧不做时间下采样以便单帧清晰条件化，后续帧每 $4$ 帧压缩为 $1$ 个潜帧，通道数固定为 $C' = 16$。主干是扩散 Transformer（DiT）去噪器 $D _ \theta$，以 T5-XXL 文本嵌入 $\mathbf{c}$ 做交叉注意力，以噪声水平 $\sigma$ 做 AdaLN 调制，采用 EDM（Karras et al., 2022）去噪分数匹配目标训练：

$$L(D _ \theta, \sigma) = \mathbb{E} _ {\mathbf{x} _ 0, \mathbf{c}, \mathbf{n}} \left\lVert D _ \theta(\mathbf{x} _ 0 + \mathbf{n}; \, \sigma, \mathbf{c}) - \mathbf{x} _ 0 \right\rVert_2^2, \quad \mathbf{n} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$$

### 15.5.2 隐帧注入（Latent Frame Injection）：把动作与价值变成“视频潜帧”

怎样让一个原本只接收和输出 $(H' \times W' \times 16)$ 视觉潜帧的 DiT，同时读写低维关节角、动作块与标量价值？原文 Section 4.1 与 Appendix A.1 给出了**隐帧注入**的精确张量构造步骤：

1. **多视角图像与空白占位帧排布**：
   以带 $1$ 个腕部相机和 $2$ 个第三视角相机的机械臂平台为例，系统在潜空间构造一条固定长度为 **$11$ 个潜帧**的序列，按从左到右因果顺序排列 $(s_t, \, a _ {t:t+K-1}, \, s _ {t+K}, \, V(s _ {t+K}))$（其中 $K$ 为动作块步长）：

```
帧索引:  [1]     [2]      [3]      [4]      [5]      [6]       [7]       [8]       [9]       [10]      [11]
内容:   空白   当前本体  当前腕部  当前视角1 当前视角2  动作块   未来本体   未来腕部  未来视角1  未来视角2  未来价值
对应项: 对齐帧  s_prop   I_wrist   I_3rd_1  I_3rd_2  a_{t:t+K} s'_prop  I'_wrist  I'_3rd_1  I'_3rd_2   V(s')
```

   *注：第 1 帧保留为空白占位帧，是因为 `Wan2.1` VAE 对第 1 帧单独编码、对后续帧按 4 帧一组编码；将当前观测从第 2 个潜帧开始放置（图像端先把每张静态相机图复制 4 份送入 VAE 压成 1 个潜帧），能保证当前时刻 $t$ 与未来时刻 $t+K$ 的图像潜帧具有完全同构的表示分布（原文 Figure 8）。单相机场景直接删去多余视角帧，序列即缩减为 7 个潜帧。*

2. **非图像模态的归一化复制填充（写入）与均值反解（读出）**：
   对于动作块（形状 $K \times d _ {\text{act}}$）、本体状态（形状 $d _ {\text{prop}}$）或标量价值 $V \in [0, 1]$：
   - **注入写入**：先将每个维度线性归一化到 $[-1, +1]$ 并展平为一维向量 $\mathbf{u} \in [-1, 1]^d$；接着将该向量在空间-通道体素上重复复制 $\lfloor \frac{H' \times W' \times C'}{d} \rfloor$ 次（余下不足一份的位置填零或截断对齐），重塑为 $(H' \times W' \times 16)$ 的三维张量，**直接覆盖**掉对应空白占位图生成的潜帧。
   - **推理解码（零 VAE 开销）**：扩散去噪完成后，提取第 6 帧（动作潜帧）或第 11 帧（价值潜帧），直接对体素内所有 $\lfloor \frac{H' \times W' \times C'}{d} \rfloor$ 份副本求算术平均，再反归一化回物理量程。整个动作与价值提取过程**完全绕开沉重的 VAE 图像解码器**，多份空间副本求均值还能进一步抵消单点体素的去噪方差。

**手算算例（ALOHA 双臂动作块潜帧注入账本）**：
在原文真机 ALOHA 双臂实验中（Section 5.1 & Appendix A.2.4），控制频率为 $25\text{ Hz}$，动作块长度 $K = 50$（跨越 $2\text{ s}$），双臂共 $d _ {\text{act}} = 14$ 个关节目标（左右各 6 自由度臂 + 1 夹爪），展平后动作块向量维度为 $d = 50 \times 14 = 700$。
若输入分辨率为 $224 \times 224$，经 $8$ 倍空间下采样后单个潜帧体素容量为 $H' \times W' \times C' = 28 \times 28 \times 16 = 12,544$ 个浮点数。
写入第 6 号潜帧时，$700$ 维归一化动作向量可在该潜帧内完整重复铺放 $\lfloor 12,544 / 700 \rfloor = 17$ 份（占用 $11,900$ 个体素）；推理去噪后，将这 $17$ 份副本对应位置取平均（方差降低至单副本的约 $1/17$），反归一化即可直接送往底层关节控制器执行。对于第 11 号价值潜帧（标量 $d=1$），则是对全部 $12,544$ 个体素求全局均值后映射回 $[0, 1]$。

### 15.5.3 三合一条件掩码训练与高噪声尾部修正

无需拆分三个模型，Cosmos Policy 仅靠切换**哪些前缀潜帧保持干净（$\sigma = 0$ 条件掩码）、哪些后缀潜帧加噪去噪**，就在同一个 mini-batch 内联合训练三种能力（原文 Section 4.2）：

- **$50\\%$ 批次采自专家成功演示集** $\to$ 干净前缀为 $s$，去噪生成 $(a, s', V(s'))$，训练**多模态策略** $p(a, s', V(s') \mid s)$（直接部署时并行一次去噪 $5 \sim 10$ 步，只取动作帧 $a$，丢弃 $s'$ 与 $V(s')$）；
- **$25\\%$ 批次采自含失败轨迹的 Rollout 集** $\to$ 干净前缀为 $(s, a)$，去噪生成 $(s', V(s'))$，训练**动作条件世界模型** $p(s', V(s') \mid s, a)$；
- **$25\\%$ 批次采自 Rollout 集** $\to$ 干净前缀为 $(s, a, s')$，去噪生成 $V(s')$，训练**状态价值函数** $p(V(s') \mid s, a, s')$（标签为蒙特卡洛折扣回报 $G_t = \gamma^{H-t} R(s_H, a_H)$）。

**针对精密控制的噪声调度修正（原文 Appendix A.2.1）**：
原始视频生成基座采用对数正态噪声分布 $\ln \sigma \sim \mathcal{N}(1.39, 1.2^2)$，权重集中在低噪声细节润色区；但推理采样是从 $\sigma _ {\max} = 80$ 的纯噪声起步的，高 $\sigma$ 区间训练不足会导致动作起步方向跑偏，而毫米级操作（如捏住密封袋滑扣）容不得半点初值漂移。Cosmos Policy 将训练噪声改为**混合对数正态-均匀分布**：以 $0.7$ 概率采原对数正态分布，以 $0.3$ 概率采 $\text{Uniform}[1.0, 85.0]$ 补强高噪声区；同时在测试推理时将截断下界从 EDM 默认的 $\sigma _ {\min} = 0.002$ **抬高至 $\sigma _ {\min} = 4$**，避开了极小噪声区极低信噪比带来的末步抖动误差。

### 15.5.4 一手实验结果与规划开销账本

核对原文 Table 1、Table 2、Section 5.2–5.3 及 Appendix A.2：

| 评测基准 | 任务与数据设定 | 对比基线成功率 / 得分 | Cosmos Policy（直接策略） | 关键消融与规划增益 |
|---------|---------------|---------------------|-------------------------|-------------------|
| **LIBERO**（Table 1） | 4 套件共 40 任务，每套件 500 演示，6,000 次评测 | Diffusion Policy $72.4\\%$；$\pi_0$ $94.2\\%$；$\pi _ {0.5}$ $96.9\\%$；OpenVLA-OFT $97.1\\%$；CogVLA $97.4\\%$ | **$98.5\\%$**（Object $100.0\\%$，Long $97.6\\%$） | 去掉未来状态/价值辅助监督掉点 $-1.5\\%$；不加载视频预训练从零训掉点 $-3.9\\%$ |
| **RoboCasa**（Table 2） | 24 厨房任务，全未见物体实例，3,600 次评测 | $\pi_0$（300 演示/任务）$62.5\\%$；GR00T-N1.5（300 演示）$64.1\\%$；FLARE（300 演示）$66.4\\%$ | **$67.1\\%$**（**仅用 50 条人类演示/任务**） | 数据需求量仅为对比 VLA 基线的 $1/6 \sim 1/60$ |
| **真机双臂 ALOHA**（Fig. 4 & 7） | 4 项高难任务（叠 T 恤、抓散糖、开滑扣密封袋装糖等），共 185 演示、101 次真机测试 | OpenVLA-OFT+ 与 $\pi _ {0.5}$ 在滑扣密封袋失手、在多颗散糖间因 L1 均值回归抓向两糖空隙（Fig. 5） | 直接并行解码平均得分 **$93.6$**（从零训练版在叠衣服上暴跌 $-18.7$ 分且动作剧烈抖动） | 收集 $648$ 条策略 rollout 微调规划模型后，用 Best-of-$N$ 规划（每候选动作采样 $3$ 次未来状态 $\times 5$ 次价值取多数派均值），在最难两项任务上平均得分**再提 $+12.5$ 分**，且显式世界模型 $V(s')$ 优于无模型 $Q(s,a)$ |

同时，原文 Section 6 与 Appendix A.2 诚实摊开了这套重型视频世界模型的**工程代价**：
- **训练算力昂贵**：全参数微调 2B 视频扩散模型在 LIBERO 上需 $64$ 张 H100 训练 $48$ 小时（batch size $1920$，$40\text{K}$ 步），在真机 ALOHA 数据集上需 $8$ 张 H100 训练 $48$ 小时（$50\text{K}$ 步）；
- **规划推理延迟达秒级**：直接策略并行去噪仅需 $5 \sim 10$ 步即可输出未来 $2$ 秒动作块；但一旦开启 Best-of-$N$ 模型规划（需在 $N$ 张 GPU 上并行自回归采样动作 $\to 3 \times$ 未来潜状态 $\to 5 \times$ 价值），**每生成一个动作块耗时约 $5$ 秒**，导致机器人每执行完 $2$ 秒动作块就得停顿等待，无法用于高速动态接抛或实时力控顺应任务。

---

## 15.6 世界模型的物理失效边界：长时程幻觉与接触力学盲区

无论采用轻量级 RSSM 还是十亿级参数的视频扩散模型，当前世界模型在**接触丰富（Contact-Rich）与长时程操作**中仍有四条硬边界：

1. **自回归幻觉的指数级累积（Compounding Hallucination）**：
   设单步潜状态预测误差有界 $\lVert \hat{s} _ {t+1} - s _ {t+1} \rVert \le \varepsilon$，且动力学映射局部 Lipschitz 常数为 $L > 1$，则连续闭眼展开 $H$ 步后的最坏误差上界按 $\varepsilon \frac{L^H - 1}{L - 1}$ 指数膨胀。因此 Dreamer 系列通常把想象步长死死卡在 $H = 15 \sim 16$ 步（约 $0.75 \sim 1.5\text{ s}$），Cosmos Policy 的在线规划也只展开 $1$ 层搜索树（预测 $t + K$ 单个未来关键帧）；一旦强行闭眼推演数十秒，画面就会出现刚体穿模、抓取物变形融化或目标凭空消失。
2. **非光滑接触力学的平滑化失真（Stick-Slip & Rigid Impact Smoothing）**：
   真实插拔（如 USB/轴孔装配，公差 $< 0.5\text{ mm}$）和拧瓶盖由库仑摩擦的粘滑跃迁（Stick-Slip）与刚体碰撞冲量主导——位置相差 $0.2\text{ mm}$，接触反力就能从 $0\text{ N}$ 阶跃到 $20\text{ N}$。而基于像素/潜特征 L2 重建或扩散平滑先验训练的视觉世界模型，天然倾向于拟合连续光滑流形，经常预测“夹爪顺滑穿过孔壁插了进去”，实机执行却卡死在孔口边缘。这类毫牛级接触跳变仅靠视觉世界模型无法闭合，必须引入高频力矩/触觉反馈（见 [Ch18](ch18-multimodal.md)）或刚体接触求解器（见 [Ch17](ch17-sim-to-real.md)）。
3. **分布外失败状态的乐观幻觉（Narrow Demonstration Bias）**：
   如 Cosmos Policy 原文 Figure 6 所展示：如果世界模型只在成功演示数据上训练，它从未见过“夹爪滑脱”后的物理演化。当策略输出一个略微偏离滑扣的坏动作时，未见过失败数据的世界模型仍会乐观地脑补出“袋子自动被拉开”的假象，误导价值函数给出高分。必须混入包含大量真实失败样本的在策略（On-policy）Rollout 数据微调，世界模型才能准确预见失误后果。
4. **相关与因果混淆（Causal Confusion）**：
   被动视频观测中常存在虚假相关（例如人类示教视频里“机械臂靠近烤箱门”总是紧跟着“指示灯亮起”）。纯靠观测序列训练的世界模型容易把伴随特征误当成因果触发条件，在测试环境光照或背景状态改变时产生错误的状态转移预测。

---

## 15.7 四类具身世界模型横向选型表

| 路线代表 | 潜状态表示 | 是否需动作标签预训练 | 单步推演开销 | 适用场景与工程边界 |
|---------|-----------|-------------------|------------|------------------|
| **World Models (Ha, 2018)** | $32$ 维高斯 VAE + $256$ 维 MDN-RNN | 需要（随机探索采集） | $< 1\text{ ms}$ | 教学基线；两阶段解耦导致背景重建浪费容量，易被策略钻确定性漏洞 |
| **DreamerV3 / DayDreamer** | $h_t$ (GRU) + $32 \times 32$ 离散分类分布 | 需要（在线交互边采边学） | $\sim 1\text{ ms}$（纯潜空间无像素解码） | 单卡 GPU 可跑，适合真机低维/视觉强化学习在线微调；想象视野受限于 $15 \sim 16$ 步 |
| **Genie (11B)** | 时空 VQ 视觉 Token + $\lvert A \rvert = 8$ 离散潜动作 | **不需要**（纯裸视频自监督） | 数十至数百毫秒/帧 | 从互联网无标注视频挖掘跨场景动作先验；仅输出离散粗粒度控制意图，无精密力位精度 |
| **Cosmos Policy (2B)** | `Wan2.1` $(1+T') \times H' \times W' \times 16$ 连续潜帧（含隐帧注入的本体/动作块/价值） | 基座无需动作，后训练需 $50 \sim 500$ 条目标平台演示 | 直接策略 $5\text{--}10$ 步扩散；**开启 Best-of-$N$ 规划约 $5\text{ s}$/动作块** | 多峰高精度双臂操作 SOTA，极高演示效率；微调需多张 H100，规划模式不适合高频动态任务 |

下一章我们正式进入强化学习的核心数学与工程体系：从马尔可夫决策过程、Bellman 方程出发，一步步推演策略梯度、PPO 截断目标、SAC 最大熵算法，以及机器人奖励黑客与真机样本效率的破局之道。

---

> 前置章节：[Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](ch14-imitation-learning.md)
> 后续章节：[Ch16: 强化学习基础——PPO / SAC / Reward Shaping](ch16-rl-basics.md)
> [返回目录](README.md)

<!-- papers: world-models-ha, dreamer-v1, dreamer-v2, dreamer-v3, daydreamer, genie, cosmos-policy, cosmos-world-foundation, iris-world-model, transformer-world-model, gaia-1, unisim, navigation-world-models, 1x-world-model-2025, diffusion-policy -->
