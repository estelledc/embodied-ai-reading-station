---
title: Transformers are Sample-Efficient World Models
slug: iris-world-model
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2209.00588'
venue: ICLR
year: 2023
era: classic
num: 149
generated_at: 2026-07-01T00:00:00.000Z
---

# IRIS: Transformers are Sample-Efficient World Models

## 一句话总结（TL;DR）

IRIS（Imagination with auto-Regression over an Inner Speech）首次把环境动力学完全重铸为 GPT 式离散序列接龙问题：用离散自编码器（VQ-VAE）将每帧 $64 \times 64 \times 3$ 游戏画面量化为 **$K = 16$ 个（$4 \times 4$ 空间网格）来自 $N = 512$ 词表的视觉词元（tokens）**，再用 $10$ 层因果自回归 Transformer 在 $L = 20$ 步历史窗口（共 $340$ 个词元）上逐词元联合预测下一帧画面、奖励与回合终止；在严苛限制仅 $10$ 万步真实交互（约人类试玩 $2$ 小时）的 **Atari 100k** 基准上，无需任何蒙特卡洛树搜索即取得 **$1.046$（$104.6\%$）的人类归一化平均分与 $0.501$ 的四分位均值（IQM）**，在 26 款游戏中的 10 款上超越人类水平。

---

## 场景与核心痛点

在样本极度受限（如只允许 $10^{5}$ 步交互的 Atari 100k）的强化学习场景中，前代世界模型卡在两处结构性瓶颈上：

1. **RNN 循环瓶颈丢失小目标与同帧空间相关性**：以 [DreamerV2](/papers/dreamer-v2/) 为代表的 RSSM 将整帧画面和全部历史挤压进一个一维 GRU 隐向量 $\mathbf{h} _ {t}$，再假设同一时刻的 $32$ 个分类潜变量在给定 $\mathbf{h} _ {t}$ 下**条件相互独立**同时采样。这带来两个后果：一是历史超过十几步后 GRU 记忆迅速衰减；二是只占一两个像素的关键刚体（如 Breakout 的小球、Assault 的密集子弹）极易在全局瓶颈中被抹平，且条件独立采样无法捕捉同一帧内部局部图块之间的精确几何联动。
2. **像素空间直接回归（SimPLe）误差雪崩**：直接在连续像素空间预测下一帧时，微小的亚像素预测不确定性会表现为画面重影和边缘模糊；多步自回归展开后模糊迅速恶化为分布外伪影，导致在想象轨迹中训练的策略学偏。

IRIS 的核心洞察是引入**有限视觉词表护栏 + 帧内/帧间统一自回归注意力**：VQ-VAE 把连续像素锁定在 $512$ 个清晰的离散局部图块原型上（彻底消灭高斯均值模糊），而因果 Transformer 在生成下一帧第 $k$ 个空间位置词元时，不仅能直接回看过去 $20$ 步的所有局部图块，还能看清**同一帧前面已经采样出的第 $1 \dots k-1$ 个图块**，从而精确建模多峰联合分布。

---

## 方法拆解

IRIS 由**离散视觉分词器 $(E, D)$**、**因果 Transformer 世界模型 $G$** 与**工作在解码图像空间上的 CNN-LSTM Actor-Critic $(\pi, V)$** 三部分交替在线训练组成（原文 §2）：真实环境每采集一批新交互存入回放池，就先更新 $(E, D)$ 与 $G$，随后在 $G$ 脑内推演 $H = 20$ 步虚拟轨迹来训练 $(\pi, V)$。

```
真实环境交互 (累计上限 100,000 动作步 = 400,000 原始帧)
  │ 存入 Replay Buffer
  ▼
[1. 离散自编码器 VQ-VAE (E, D)]
  输入图像 x_t ∈ R^{64×64×3} ──CNN 编码下采样 16×──► 连续特征网格 y_t ∈ R^{4×4×E}
  逐格最近邻查表 (词表 N=512): z_t^k = argmin_i ||y_t^k - e_i||_2 ──► K=16 个离散词元 z_t = (z_t^1 .. z_t^16)
  解码器 D(e_{z_t}) ──► 重建图像 x̂_t ∈ R^{64×64×3} (L1 重建 + 码本/承诺损失 + LPIPS 感知损失)
  │
  ▼ 构造交错事件词元流 (单步 16 视觉 + 1 动作 = 17 tokens; 窗口 L=20 步 = 340 tokens)
[2. 自回归 Transformer 世界模型 G (M=10 层, D=256 维, 4 注意力头, 因果掩码)]
  输入序列: (z_1^1, ..., z_1^16, a_1,  ...,  z_t^1, ..., z_t^16, a_t)
    ├─ 视觉位自回归头: p_G(z_{t+1}^k | z_{≤t}, a_{≤t}, z_{t+1}^{<k})  (16 次串行采样拼出完整下一帧)
    └─ 动作位预测头 (挂在 a_t 输出位): 预测即时奖励 r̂_t 与回合终止概率 d̂_t ∈ [0,1]
  │
  ▼ 冻结 (E, D, G), 从真实帧词元起点展开 H=20 步想象轨迹
[3. 图像空间想象 Actor-Critic (CNN + LSTM)]
  ẑ_τ ──解码器 D──► 想象画面 x̂_τ (64×64×3) ──CNN+LSTM──► 策略 π(a_τ | x̂_{≤τ}) 与价值 V(x̂_{≤τ})
  递推 λ-return 目标 ──► Critic 均方误差回归 + Actor REINFORCE 策略梯度 (含熵正则)
```

### 1. 离散视觉自编码器（VQ-VAE）：$4 \times 4$ 空间词元化

对于每帧缩放至 $64 \times 64 \times 3$ 的 RGB 观测 $\mathbf{x} _ {t}$，卷积编码器 $E$ 通过 4 次步幅为 2 的空间下采样得到 $4 \times 4$ 的连续特征图 $\mathbf{y} _ {t} = \lbrace \mathbf{y} _ {t}^{k} \rbrace _ {k=1}^{16}$（每个格点感受野对应原图一块区域，词元嵌入维度与码本一致）。维护包含 $N = 512$ 个原型向量的码本 $\mathcal{E} = \lbrace \mathbf{e} _ {1}, \dots, \mathbf{e} _ {512} \rbrace \subset \mathbb{R}^{E}$，按欧氏距离最近邻量化（原文 §2.1）：

$$z _ {t}^{k} = \arg\min _ {i \in \lbrace 1, \dots, 512 \rbrace} \lVert \mathbf{y} _ {t}^{k} - \mathbf{e} _ {i} \rVert _ {2}$$

解码器 $D$ 接收查表所得的 $4 \times 4$ 量化特征网格还原出 $\hat{\mathbf{x}} _ {t} \in \mathbb{R}^{64 \times 64 \times 3}$。训练损失由像素重建损失、感知损失 $\mathcal{L} _ {\text{perceptual}}$（帮助保留微小精灵轮廓与颜色对比）、码本更新损失与承诺损失（Commitment Loss，防止编码器输出无界漂移）四项相加，并通过 Straight-Through 直通估计器把解码梯度传回编码器：

$$\mathcal{L} _ {\text{VQ}}(\mathbf{x} _ {t}) = \lVert \mathbf{x} _ {t} - \hat{\mathbf{x}} _ {t} \rVert _ {1} + \mathcal{L} _ {\text{perceptual}}(\mathbf{x} _ {t}, \hat{\mathbf{x}} _ {t}) + \sum _ {k=1}^{16} \left( \lVert \mathrm{sg}[\mathbf{y} _ {t}^{k}] - \mathbf{e} _ {z _ {t}^{k}} \rVert _ {2}^{2} + \beta \lVert \mathbf{y} _ {t}^{k} - \mathrm{sg}[\mathbf{e} _ {z _ {t}^{k}}] \rVert _ {2}^{2} \right)$$

### 2. 因果 Transformer 联合世界模型（配最小手算算例）

每帧的 $K = 16$ 个视觉词元按光栅顺序排成一列，紧跟 $1$ 个离散动作词元 $a _ {t} \in \mathcal{A}$，构成单步 $17$ 个词元的标准块。截取长度 $L = 20$ 个时间步的片段，总序列长度固定为 $L(K + 1) = 20 \times 17 = 340$，送入 $M = 10$ 层、隐藏维度 $D = 256$、$4$ 头因果自注意力 Transformer $G$。

根据链式法则，世界模型对下一帧全部 $16$ 个图块词元的**精确联合转移分布**分解为帧内严格自回归乘积：

$$p _ {G}\!\left(\mathbf{z} _ {t+1} \;\middle|\; \mathbf{z} _ {1:t}, a _ {1:t}\right) = \prod _ {k=1}^{16} p _ {G}\!\left(z _ {t+1}^{k} \;\middle|\; \mathbf{z} _ {1:t}, a _ {1:t}, z _ {t+1}^{1}, \dots, z _ {t+1}^{k-1}\right)$$

在每个动作词元 $a _ {t}$ 对应的 Transformer 顶层隐向量上，额外并联两个线性预测头：奖励头预测当前步奖励（Atari 上离散化为 $\lbrace -1, 0, +1 \rbrace$ 三分类交叉熵，或连续标量回归），终止头输出二元伯努利概率 $\hat{d} _ {t} \in [0, 1]$。世界模型总损失为视觉词元交叉熵、奖励交叉熵与终止二元交叉熵之和。

**最小手算算例（帧内自回归联合分布 vs RSSM 条件独立采样的本质差异 + 词元账本）**：
1. **为什么帧内自回归不会画出“分身断裂球”**：假设球拍击球瞬间，小球速度存在不确定性，下一帧有 $50\%$ 概率落在格子 $k=6$（此时格子 $k=7$ 必为空背景），有 $50\%$ 概率落在格子 $k=7$（此时格子 $k=6$ 必为空背景）。记“有球”为码字 $\text{B}$、“空背景”为码字 $\text{E}$：
   - **RSSM 条件独立采样**：从同一个 $\mathbf{h} _ {t+1}$ 独立输出各槽边缘分布 $p(z^{6}=\text{B}) = 0.5$、$p(z^{7}=\text{B}) = 0.5$。独立采样时，出现 $(z^{6}=\text{B}, z^{7}=\text{B})$（画面同时冒出两颗球！）的概率为 $0.5 \times 0.5 = 25\%$，出现 $(z^{6}=\text{E}, z^{7}=\text{E})$（小球凭空消失！）的概率也是 $25\%$——**高达 $50\%$ 的想象帧物理非法**！
   - **IRIS 帧内自回归采样**：先采样 $z^{6}$，以 $0.5$ 概率抽到 $\text{B}$；接着预测 $z^{7}$ 时，$z^{6}=\text{B}$ 已经作为前缀输入因果注意力，条件概率立刻坍缩为 $p(z^{7}=\text{E} \mid z^{6}=\text{B}) = 1.0$；同理若 $z^{6}=\text{E}$，则 $p(z^{7}=\text{B} \mid z^{6}=\text{E}) = 1.0$。合法物理状态总概率严格保持 $100\%$，零重影零丢球。
2. **数据压缩与想象采样开销账本**：原始 $64 \times 64 \times 3$ 帧占 $12,288\text{ Bytes} = 98,304\text{ bits}$；量化为 $16$ 个 $512$ 词表索引（每个词元 $\log _ {2} 512 = 9\text{ bits}$）后，每帧仅占 **$16 \times 9 = 144\text{ bits}$**，空间比特压缩比高达 **$682.7 : 1$**。代价是在想象中每推演 $1$ 步，Transformer 必须借助 KV-Cache 串行前向推理 **$16$ 次**才能拼齐下一帧词元，推演 $H = 20$ 步共需 $20 \times 16 = 320$ 次增量前向步。

### 3. 为何 Actor-Critic 要解码回像素空间训练（原文 §2.3）

与 Dreamer 全程在潜向量空间喂 MLP 策略不同，IRIS 在想象每一步得到 $\hat{\mathbf{z}} _ {\tau}$ 后，**调用冻结解码器 $D(\hat{\mathbf{z}} _ {\tau})$ 还原出 $64 \times 64 \times 3$ 的想象图像 $\hat{\mathbf{x}} _ {\tau}$**，再送入带单层 LSTM 记忆的卷积 Actor-Critic 网络。这样做的工程原因非常实在：在仅 $100\text{k}$ 步的在线学习中，VQ-VAE 的码本向量 $\mathcal{E}$ 一直在随新探索到的游戏房间剧烈漂移——如果策略直接绑定离散词元编号，码本一更新策略就会失效；而以重建 RGB 像素为统一中间接口，无论底层码本怎么重排，外观语义对策略始终平稳，且真机部署执行时策略直接吃真实像素（连 VQ-VAE 编码器和 Transformer 都不必在推理环中运行！）。策略损失同样采用 $\lambda$-return（$\gamma = 0.995, \lambda = 0.95$）配 REINFORCE 优势估计与熵正则。

---

## 关键实验与消融

### 1. Atari 100k 低样本基准主对比（原文 §3 Table 1 & [DreamerV3](/papers/dreamer-v3/) Table 9–10 核对）

全部方法限制在 26 款 Atari 游戏上最多采集 $100\text{k}$ 个动作步（Action Repeat $= 4$，即 $400\text{k}$ 帧画面，相当于人类实时玩 $2$ 小时），不允许使用蒙特卡洛前瞻树搜索（Lookahead Search）：

| 算法（无在线树搜索类） | 架构类型 | Gamer Mean $\uparrow$ | Gamer Median $\uparrow$ | IQM $\uparrow$ | Optimality Gap $\downarrow$ | 单游戏算力（折算 A100·天） |
| --- | --- | --- | --- | --- | --- | --- |
| PPO（标准无模型基线） | 无模型 CNN | $0.11$ | $0.02$ | — | — | $< 0.1$ |
| SimPLe（Atari 100k 提出者） | 像素级视频预测模型 | $0.33$（$33\%$） | $0.13$（$13\%$） | — | — | $5.0$ |
| CURL（对比表征无模型） | 对比学习 + Rainbow | $0.38$ | $0.17$ | — | — | $< 0.1$ |
| DrQ（图像增强无模型） | 数据增强 + DQN | $0.36$ | $0.27$ | — | — | $< 0.1$ |
| SPR（自预测潜表征） | 潜空间一致性 + 数据增强 | $0.62$（$62\%$） | $0.40$（$40\%$） | $0.337$ | $0.577$ | $0.1$ |
| **[TWM](/papers/transformer-world-model/)（同期 ICLR 2023）** | 整帧分类潜码 + Transformer-XL | $0.96$（$96\%$） | **$0.51$（$51\%$）** | $0.459$ | — | $0.4$ |
| **IRIS（本文，ICLR 2023 Top-5%）** | **$4\times 4$ VQ 词元 + 因果 Transformer** | **$1.046$（$105\%$）** | $0.289$（$29\%$） | **$0.501$** | **$0.512$** | $3.5$ |

*(注：后续发表的 [DreamerV3](/papers/dreamer-v3/) 在同一 400K 帧预算下取得 Mean $125\%$ / Median $49\%$；带在线 MCTS 树搜索与早期重置改动的 EfficientZero 取得 Mean $190\%$ / Median $109\%$，属带规划搜索的另一赛道。)*

### 2. 分游戏胜负机理剖析：局部空间词元到底赢在哪？

把 IRIS 与整帧压成单组潜向量的 [TWM](/papers/transformer-world-model/) 及无模型 SPR 放在单游戏得分（DreamerV3 Table 9 统一汇总）下对照，架构差异一目了然：
- **微小弹体/刚体几何敏感游戏 IRIS 碾压全场**：在 **Breakout**（打砖块小球仅数像素）上 IRIS 拿到 **$84$ 分**（SimPLe $16$、SPR $20$、TWM $20$、DreamerV3 $10$）；在 **Assault** 上拿到 **$1524$ 分**（SPR $566$、TWM $683$）；在 **Demon Attack** 上拿到 **$2034$ 分**（SPR $518$、TWM $350$）；在 **Boxing** 上拿到 **$70$ 分**（人类 $12$ 分，超人类近 6 倍）。原因正是 $4 \times 4$ 局部图块量化 + 帧内自回归完整保住了小目标的精确像素位置与碰撞因果。
- **跨房间长程稀疏探索游戏偏弱**：在 **Frostbite**（$259$ vs TWM $1476$ / DreamerV3 $3377$）与 **Bank Heist**（$53$ vs TWM $467$）上得分偏低，拉低了其中位数（$0.289$），而 IQM（剔除最高与最低 25% 极端值后的均值 $0.501$）与超人类游戏数（**10 / 26 款超人类**）均创当时无树搜索模型新高。

---

## 失效边界与工程代价

1. **每步 16 次串行自回归 + 像素解码导致训练耗时高昂**：推演一帧要串行跑 $16$ 次 Transformer 前向并解码回 $64 \times 64 \times 3$ 像素再过 CNN-LSTM，导致单游戏即使只有 $100\text{k}$ 交互步，训练算力仍高达 **$3.5$ A100 GPU·天**（单张 V100 约需一周，是 TWM $0.4$ 天与 DreamerV3 $0.1$ 天的 $9$–$35$ 倍）。
2. **$4 \times 4$ 粗糙网格与 $N = 512$ 码本的分辨率天花板**：在 $64 \times 64$ 低清街机上 $16$ 个词元刚好够用；若升级到自动驾驶或机器人操作的高清复杂纹理图像（如 $288 \times 512$），每帧词元数会暴涨至 $576$ 个（如 [GAIA-1](/papers/gaia-1/)），$20$ 帧上下文就会超过 $1.1$ 万词元，二次方注意力开销将无法支撑高频在线 RL 循环。
3. **跨长周期记忆受限于 $L = 20$ 步截断窗口**：标准 Transformer 上下文仅覆盖最近 $20$ 个决策步（约 $1.3$ 秒游戏画面），超过窗口的历史事件只能依赖测试时策略自身的轻量 LSTM 维持，遇到跨多房间的钥匙-门机关依然会遗忘。
4. **硬探索任务存在单游戏探索超参特例**：在需要持续向上冲过车流才能拿到第一分的 Freeway 上，默认动作熵系数极易卡在零分，原文为 Freeway 单独调大了探索温度超参（DreamerV3 Table 10 亦专门指出此细节）。

---

## 技术谱系与导读关联

- **本导读主线位置**：对应 [Ch15: 世界模型](../guide/ch15-world-models.md) 与 [Ch16: 强化学习基础](../guide/ch16-rl-basics.md)，标志着世界模型主干正式从“循环状态空间（RNN/RSSM）”跨入“离散视觉词元 + 自回归 Transformer”时代。
- **前后演化脉络**：
  - **承上**：继承了 [World Models](/papers/world-models-ha/) 与 [DreamerV2](/papers/dreamer-v2/) 的“脑内想象训练 Actor-Critic”闭环，借鉴了 VQ-VAE / DALL-E 的视觉离散词元化思想。
  - **同期孪生对照（[TWM](/papers/transformer-world-model/)）**：同在 ICLR 2023 发表，IRIS 选“每帧 $16$ 个空间图块词元 + 解码像素训策略”（保精细小目标、算力重），TWM 选“每步 $3$ 个整帧事件潜词元 + Transformer-XL 纯潜空间训策略”（快近 9 倍、长记忆游戏更强）。
  - **启下放大**：IRIS 验证的 `[图像 VQ tokens, 动作 token]` 交错因果 Transformer 范式，被 Wayve 直接放大 $1000$ 倍成为 $9\text{B}$ 级自动驾驶世界模型 [GAIA-1](/papers/gaia-1/)，并演化出无动作标签的 $11\text{B}$ 交互世界模型 [Genie](/papers/genie/)。

---

## 原文信息

- **论文标题**：Transformers are Sample-Efficient World Models
- **作者**：Vincent Micheli, Eloi Alonso, François Fleuret（University of Geneva）
- **发表会议**：International Conference on Learning Representations（ICLR 2023，Notable-Top-5%）
- **原文链接**：https://arxiv.org/abs/2209.00588 ｜ 官方 PyTorch 代码：https://github.com/eloialonso/iris

```bibtex
@inproceedings{micheli2023transformers,
  title     = {Transformers are Sample-Efficient World Models},
  author    = {Micheli, Vincent and Alonso, Eloi and Fleuret, Fran{\c{c}}ois},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {arXiv:2209.00588}
}
```
