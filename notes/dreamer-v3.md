---
title: "Dreamer V3: Mastering Diverse Domains through World Models"
slug: dreamer-v3
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2301.04104"
venue: Nature
year: 2025
era: classic
num: 148
generated_at: 2026-07-01
---

# Dreamer V3: Mastering Diverse Domains through World Models

## 一句话总结（TL;DR）

DreamerV3 通过 **Symlog 对称对数压缩、Symexp Twohot 255 桶软分类回归、KL Balancing + 1 nat Free Bits + 1% Unimix** 以及 **5%–95% 分位数回报归一化（RetNorm）** 四套解耦目标量纲的数值稳定机制，首次实现**同一套固定超参数横扫 8 大基准领域 150+ 项异构任务**，并在无任何人类示范视频与手工课程的前提下，单张 A100 训练 100M 环境步首次从零在《我的世界》（Minecraft）随机 3D 世界中自主挖到钻石。

---

## 场景与核心痛点

强化学习算法长期困在“每换一个任务域就得重新调一遍超参数”的泥潭中。即便是前作 [DreamerV2](/papers/dreamer-v2/) 或工业界最常用的 PPO，一旦跨出单一基准就会撞上三堵数值墙：

1. **观测、奖励与价值跨越十余个数量级**：Pong 的单局奖励是 $\pm 1$，Atari 部分街机高达几十万分，而 Minecraft 挖钻石在长达 $36,000$ 步（$20\text{ Hz}$ 控制下持续 $30$ 分钟）的回合里总共只有 $12$ 次稀疏的 $+1$ 里程碑反馈。用均方误差（MSE）回归价值会在大奖励任务上梯度爆炸，用 Huber/L1 损失会在稀疏小奖励任务上梯度停滞，而除以运行均值/标准差（Running Mean/Std）又会因为训练过程中策略变强导致回归目标非平稳漂移，甚至在稀疏奖励初期因标准差 $\approx 0$ 把噪声放大成灾难。
2. **视觉复杂度差异导致 KL 正则权重无法固定**：在三维纹理极其丰富的 DMLab 或 Minecraft 中，若 KL 惩罚太弱，先验预测跟不上后验；而在关键物体极小的 2D 街机中，若 KL 惩罚太强，又会直接发生后验坍缩（这也是 V2 在 Atari 取 $\beta=0.1$、在 DMC 取 $\beta=1.0$ 的原因）。
3. **固定探索熵与动态回报尺度冲突**：策略目标为“最大化归一化优势 + $\eta \cdot \text{熵}$”。若优势值在不同游戏里相差百倍，固定的熵系数 $\eta$ 要么太小导致过早停止探索，要么太大导致策略永远随机乱走。

DreamerV3 的目标是把基于世界模型的强化学习改造成一台“免调曝光的傻瓜相机”：**让所有预测头、KL 表示正则与策略优势的梯度幅值在数学上与原始信号量级彻底解耦**，同时验证当模型参数从 $12\text{M}$ 扩展到 $400\text{M}$ 时，样本效率与最终得分能否随算力可预测地单调提升。

---

## 方法拆解

DreamerV3 由**世界模型 $\phi$、评论家 $\psi$、演员 $\theta$** 三个并发更新但**互不回传梯度**的神经网络组成（原文 Figure 3 & Table 4）。经验池容量为 $5 \times 10^{6}$ 步（含在线无重叠最新轨迹队列，并缓存回写潜状态 $(\mathbf{h}, \mathbf{z})$ 以免从头重复编码），每次抽样批大小 $B = 16$、序列长度 $T = 64$，统一使用 **LaProp 优化器（$\text{lr} = 4 \times 10^{-5}, \epsilon = 10^{-20}$）+ 自适应梯度裁剪 AGC（$0.3$）**，骨干激活全部升级为 **Block-diagonal GRU（8 分块）+ RMSNorm + SiLU**。

![Figure 3：DreamerV3 多模态离散 RSSM 世界模型时序编码与重建数据流](../papers/dreamer-v3/images/img_002.jpg)

*上图说明：原文 RSSM 世界模型结构——多模态观测 $\mathbf{x} _ {t}$（含 $64 \times 64 \times 3$ RGB 画面与经 Symlog 压缩的状态向量 $q _ {1..N}$）结合块对角循环状态 $\mathbf{h} _ {t}$ 经 `enc` 推断 $32 \times 32$ 离散网格潜状态 $\mathbf{z} _ {t}$，一方面由 `dec` 重建 $\hat{\mathbf{x}} _ {t}$，另一方面吸收动作 $a _ {t}$ 沿时间轴递推 $\mathbf{h} _ {1} \to \mathbf{h} _ {2} \to \mathbf{h} _ {3}$。*

```
真实环境交互 (Actor 单步采样动作，无需在线树搜索)
  │ 写入 (x_t, a_t, r_t, c_t) 及缓存潜状态
  ▼
均匀 + 在线队列 Replay Buffer (容量 5×10^6, 批次 B=16 × T=64 = 1024 个起点)
  │
  ├──► [1. 世界模型更新 φ (Actor/Critic 梯度绝不反传至 φ)]
  │     向量观测先过 symlog(x) ──► 结合 CNN 图像特征与 Block-GRU h_t
  │     后验 q_φ(z_t | h_t, x_t) 与先验 p_φ(ẑ_t | h_t): 32×32 分类分布 (均混入 1% Unimix)
  │     模型状态 s_t = [h_t ; z_t] ──► 重建图像/symlog向量 + Symexp Twohot(255桶) 预测奖励 r̂_t + 续存概率 ĉ_t
  │     固定权重损失: L(φ) = 1.0·L_pred + 1.0·max(1, KL(sg[q], p)) + 0.1·max(1, KL(q, sg[p]))
  │
  └──► [2. 潜空间想象更新 ψ, θ (冻结 φ, 从 1024 个 s_t 并行盲推 H=15 步, γ=0.997, λ=0.95)]
        ├─ Critic v_ψ(s_τ): 输出 [-20, +20] 等距 255 桶 Symexp Twohot 分布
        │   同时在想象轨迹 (β_val=1.0) 与真实 Replay 轨迹 (β_repval=0.3) 回归 R_τ^λ + EMA(0.98) 自正则
        └─ Actor  π_θ(a_τ | s_τ): 分位数尺度 S = max(1, EMA(Per95(R^λ) - Per5(R^λ)))
            归一化优势 (R_τ^λ - v_τ) / S + 固定熵正则 η = 3×10^{-4} (1% Unimix 保底探索)
```

### 1. 世界模型：1% Unimix、KL Balancing 与 1 nat Free Bits

DreamerV3 定义了从 $12\text{M}$ 到 $400\text{M}$ 的 6 档标准模型尺寸（原文 Table 3）：以隐藏维度 $d \in \lbrace 256, 384, 512, 768, 1024, 1536 \rbrace$ 为单一基准，Block-GRU 循环单元数取 $8d$（默认 $200\text{M}$ 模型对应 $d = 1024$，即 $8192$ 维循环状态，外加 $32$ 个分类潜变量槽）。为彻底消除跨视觉域调 $\beta$ 的需求，V3 对离散潜表示加了两道硬保险：

- **1% Unimix 均匀混合**：所有分类分布（后验编码器、先验动力学预测器与离散动作 Actor）的原始 Softmax 概率 $\mathbf{p} _ {\text{raw}}$ 均与均匀分布混合：

$$\mathbf{p} = 0.99 \cdot \mathbf{p} _ {\text{raw}} + 0.01 \cdot \frac{1}{K} \mathbf{1}$$

这保证了任意类别的概率下界不低于 $0.01 / 32 = 3.125 \times 10^{-4}$，彻底杜绝了某类概率趋近 $0$ 时 $\ln(q/p)$ 出现无穷大 KL 尖峰或不可逆的死类别。
- **带 1 nat Free Bits 截断的固定权重损失**（原文 Eq. 2–3）：固定 $\beta _ {\text{pred}} = 1.0$、$\beta _ {\text{dyn}} = 1.0$、$\beta _ {\text{rep}} = 0.1$，并对动力学损失和表示损失分别施加 $1\text{ nat}$（约 $1.44\text{ bits}$）的下限截断：

$$\mathcal{L} _ {\text{dyn}}(\phi) = \max\!\left( 1, \; D _ {\text{KL}}\!\left( \mathrm{sg}\!\left[q _ {\phi}(\mathbf{z} _ {t} \mid \mathbf{h} _ {t}, \mathbf{x} _ {t})\right] \;\middle\|\; p _ {\phi}(\mathbf{z} _ {t} \mid \mathbf{h} _ {t}) \right) \right)$$

$$\mathcal{L} _ {\text{rep}}(\phi) = \max\!\left( 1, \; D _ {\text{KL}}\!\left( q _ {\phi}(\mathbf{z} _ {t} \mid \mathbf{h} _ {t}, \mathbf{x} _ {t}) \;\middle\|\; \mathrm{sg}\!\left[p _ {\phi}(\mathbf{z} _ {t} \mid \mathbf{h} _ {t})\right] \right) \right)$$

当 KL 已经小于 $1\text{ nat}$ 时，梯度自动归零，世界模型把全部梯度预算投入到优化像素/向量重建与奖励预测 $\mathcal{L} _ {\text{pred}}$ 上，从而让简单 2D 画面和复杂 3D 世界安全共用同一组 $\beta$。

### 2. Symlog / Symexp 压缩与 255 桶 Twohot 分布回归（配最小手算算例）

为处理跨数量级的连续向量观测、奖励和长期价值回报，V3 引入双射对称对数变换（原文 Eq. 6）：

$$\mathrm{symlog}(x) = \mathrm{sign}(x) \ln(\lvert x \rvert + 1), \qquad \mathrm{symexp}(y) = \mathrm{sign}(y) \left( \exp(\lvert y \rvert) - 1 \right)$$

该变换在原点附近近似恒等映射（当 $\lvert x \rvert \ll 1$ 时 $\mathrm{symlog}(x) \approx x$，不扭曲微小奖励），而在绝对值巨大时呈对数压缩（如 $x = 10^{6}$ 被压到 $13.82$）。向量观测编码器输入与解码重建直接采用 Symlog 空间平方误差；而针对多峰且跨度极大的**奖励头与 Critic 价值头**，V3 进一步采用 **Symexp Twohot 软分类损失**（原文 Eq. 8–10）：

1. 在 Symlog 空间区间 $[-20, +20]$ 内等距划分 $K = 255$ 个网格点 $u _ {i} = -20 + \frac{40}{254}(i - 1)$（步长 $\Delta u = \frac{40}{254} \approx 0.15748$），对应原空间指数间隔桶中心 $b _ {i} = \mathrm{symexp}(u _ {i})$（覆盖范围从 $-\mathrm{symexp}(20) \approx -4.85 \times 10^{8}$ 到 $+4.85 \times 10^{8}$，且第 $128$ 个桶严格为 $u _ {128} = 0, b _ {128} = 0$）。
2. 网络输出 $255$ 维 Softmax 概率 $\mathbf{p} _ {\psi}(\mathbf{s} _ {t})$，预测期望值为内积 $v _ {\psi}(\mathbf{s} _ {t}) = \mathbf{p} _ {\psi}(\mathbf{s} _ {t})^{\top} \mathbf{b}$（实现时正负半轴分别累加再相加，避免大浮点数精度抵消），且将**奖励头与 Critic 最后一层权重零初始化**（开局输出均匀分布，期望严格为 $0$，消除训练初期的乐观价值幻觉）。
3. 给定目标标量 $y = R _ {t}^{\lambda}$，先算 $y' = \mathrm{symlog}(y)$，找到其落入的相邻网格区间 $[u _ {k}, u _ {k+1}]$，按线性距离构造仅在 $k$ 与 $k+1$ 两处非零的 **Twohot 软标签** $\mathbf{t} \in \mathbb{R}^{255}$，用交叉熵 $-\mathbf{t}^{\top} \ln \mathbf{p} _ {\psi}$ 训练（分类交叉熵对 logits 的梯度恒为 $\mathbf{p} _ {\psi} - \mathbf{t} \in [-1, 1]^{255}$，与目标绝对值是 $0.01$ 还是 $10^{7}$ 完全无关！）。

**最小手算算例（大回报 $y = 400$ 的 Symlog Twohot 编码与无损还原）**：
设某局 Atari 游戏当前状态目标回报 $y = 400.0$：
1. **Symlog 压缩**：$y' = \ln(400 + 1) = \ln(401) \approx 5.99396$。
2. **定位相邻桶**：网格起点 $u _ {1} = -20$，步长 $\Delta u = \frac{40}{254} \approx 0.1574803$。计算浮点索引偏移 $\frac{5.99396 - (-20)}{0.1574803} = \frac{25.99396}{0.1574803} \approx 165.0617$，故落在第 $k = 166$ 号桶（$u _ {166} = -20 + 165 \Delta u \approx 5.98425$，原空间桶中心 $b _ {166} = e^{5.98425} - 1 \approx 396.12$）与第 $k+1 = 167$ 号桶（$u _ {167} = -20 + 166 \Delta u \approx 6.14173$，原空间桶中心 $b _ {167} = e^{6.14173} - 1 \approx 463.86$）之间。
3. **分配 Twohot 权重**：注意原文在**原空间桶中心 $b _ {k}, b _ {k+1}$** 上做线性插值以保证期望精确无偏：

$$t _ {167} = \frac{\lvert y - b _ {166} \rvert}{\lvert b _ {167} - b _ {166} \rvert} = \frac{400.0 - 396.12}{463.86 - 396.12} = \frac{3.88}{67.74} \approx 0.0573, \qquad t _ {166} = 1 - t _ {167} \approx 0.9427$$

其余 $253$ 个桶标签全为 $0$。验算还原期望：$0.9427 \times 396.12 + 0.0573 \times 463.86 \approx 373.42 + 26.58 = 400.00$，既实现了零量化偏差还原，又把梯度严格锁在 $[-1, 1]$ 内！

### 3. 分位数回报归一化（RetNorm）与固定熵探索（原文 Eq. 11–12）

在 $H = 15$、折扣视界 $\frac{1}{1-\gamma} = 333$（即 $\gamma \approx 0.997$）、$\lambda = 0.95$ 的想象轨迹上，为使固定熵系数 $\eta = 3 \times 10^{-4}$ 在任意奖励密度下都生效，DreamerV3 统计批次内回报 $R _ {t}^{\lambda}$ 的第 $95\%$ 与第 $5\%$ 分位数之差的指数滑动平均（衰减率 $0.99$），并与下限 $L = 1$ 取最大值作为归一化尺度 $S$：

$$S = \max\!\left( 1, \; \mathrm{EMA} _ {0.99}\!\left( \mathrm{Per}(R^{\lambda}, 95) - \mathrm{Per}(R^{\lambda}, 5) \right) \right)$$

Actor 损失（连续动作用重参数化梯度，离散动作用 REINFORCE）将优势统一除以 $S$：

$$\mathcal{L}(\theta) = \sum _ {t=1}^{H} \left( -\text{PolicyGrad}\!\left( \frac{\mathrm{sg}[R _ {t}^{\lambda} - v _ {\psi}(\mathbf{s} _ {t})]}{S} \right) - \eta \, \mathrm{H}\!\left[\pi _ {\theta}(a _ {t} \mid \mathbf{s} _ {t})\right] \right)$$

用 $5\%$–$95\%$ 分位数差代替 $\max - \min$ 可过滤极端偶发高分离群值；而下限 $\max(1, \cdot)$ 保证了在 Minecraft 前期全零奖励阶段不会除以 $10^{-8}$ 把价值噪声放大成随机乱跳，让熵项自然主导均匀探索。

---

## 关键实验与消融

### 1. 八大基准域 150+ 任务零调参横评（原文 Figure 1 & Table 6–12）

![Figure 1：DreamerV3 固定超参在多基准域对比各领域专项最优算法](../papers/dreamer-v3/images/img_000.jpg)

*上图说明：原文 Figure 1 跨领域性能总览——DreamerV3 使用完全相同的超参数表（蓝色柱），在本体控制、视觉控制、Atari 100k、Atari 200M、BSuite 与 Crafter 上全面超越各领域专门调优的代表性基线。*

| 评测基准域（任务数） | 环境交互预算 | DreamerV3（同一套超参） | 同域代表性专门基线成绩 | 核心样本效率/泛化结论 |
| --- | --- | --- | --- | --- |
| **Minecraft Diamond（1）** | $100\text{M}$ 步 | **Return $9.1$（10/10 种子获钻）** | IMPALA $7.1$, Rainbow $6.3$, PPO $5.1$（0% 获钻） | 首个无人类数据、无课程从零挖到钻石的算法 |
| **Atari 200M（57）** | $200\text{M}$ 帧 | **Gamer Median $830\%$ / Mean $3381\%$** | MuZero $693\%$ / $3054\%$，PPO $180\%$ / $892\%$ | 单卡 A100 超越需巨大 MCTS 算力的 MuZero |
| **Atari 100k（26）** | $400\text{K}$ 帧（$100\text{K}$ 步） | **Gamer Mean $125\%$ / Median $49\%$** | [IRIS](/papers/iris-world-model/) $105\%/29\%$, [TWM](/papers/transformer-world-model/) $96\%/51\%$, SPR $62\%/40\%$ | 仅需 $0.1$ A100·天（IRIS 需 $3.5$ 天），且不用生命数早停 |
| **DMLab 3D 迷宫（30）** | $100\text{M}$ 步 | **Human Capped Mean $71.4\%$** | IMPALA（$100\text{M}$ 步 $31.0\%$；$1\text{B}$ 步 $66.3\%$） | 以 $1/10$ 交互步数击败 10 亿步分布式 IMPALA |
| **ProcGen 程序生成（16）** | $50\text{M}$ 步 | **Normalized Mean $66.01\%$** | PPG $64.89\%$，专项调优原版 PPO $41.16\%$ | 在随机生成关卡零样本泛化上追平/超越专用 PPG |
| **DMC 视觉控制（20）** | $1\text{M}$ 步 | **Task Mean $\approx 750+$** | DrQ-v2 $\approx 670$，CURL $\approx 505$，SAC $\approx 225$ | 无需数据增强即可超越专门图像增强的 DrQ-v2 |
| **DMC 本体控制（18）** | $500\text{K}$ 步 | **Task Mean $871$ / Median $754$** | DMPO $801/705$，D4PG $792/733$，PPO $94/215$ | 低维连续物理状态同样无需改参直接领先 |
| **Crafter 2D 生存（1）** | $1\text{M}$ 步 | **Score $14.5$** | LSTM-SP $12.1$，DreamerV2 $10.0$，PPO $4.6$ | 多层级技术树合成与生存基准刷新 SOTA |

### 2. Minecraft 挖钻石里程碑与模型规模缩放规律（原文 Figure 5–6 & Table 5）

![Figure 2：Minecraft 钻石挑战 12 级技术树学习曲线](../papers/dreamer-v3/images/img_001.jpg)

*上图说明：原文 Minecraft 学习曲线——随环境步数从 $10\text{K}$ 推进至 $100\text{M}$，智能体依次攻克原木、木板、木棍、工作台、木镐、圆石、熔炉、石镐、铁矿、铁锭、铁镐直至第 12 级钻石（Max 曲线触顶 12，Mean 曲线持续攀升且未饱和）。*

- **环境修复与对比成本**：作者基于 MineRL v0.4.4 修复了原环境“敲碎钻石矿瞬间提前终止导致来不及捡起钻石漏发奖励”及“跳跃键需后台保持按压 $200\text{ ms}$”两个物理交互缺陷，观测包含 $64 \times 64 \times 3$ 第一视角画面与 $400+$ 维背包状态。相比 OpenAI VPT 动用 **720 张 V100 训练 9 天且强依赖数千小时人类键鼠录屏预训练**，DreamerV3 仅用 **1 张 A100 跑约 8.9 天**（64 个并行环境实例，Replay Ratio $= 32$），在 10 个独立随机种子训练中 **100% 全部成功挖到过钻石**（无模型基线最高止步于铁镐，钻石发现率 $0\%$）。
- **Scaling Law 与表征消融（原文 Figure 6）**：
  1. **参数量与 Replay Ratio 双轴单调扩展**：模型从 $12\text{M}$ 逐步放大到 $25\text{M}, 50\text{M}, 100\text{M}, 200\text{M}, 400\text{M}$，以及 Replay Ratio 从 $1$ 提升到 $32 \to 512$，不仅最终得分单调上升，而且**更大的模型用更少的真实环境交互步数就能学会同一任务**。
  2. **数值稳定组合拳缺一不可**：跨 14 项代表任务消融显示，去掉 KL Balancing + Free Bits、去掉 Symlog/Twohot、或去掉分位数 RetNorm，都会导致特定子集任务彻底崩溃；而**停掉图像/向量重建梯度会让综合性能直接坍塌，停掉奖励/价值向世界模型的梯度则几乎不影响甚至提升性能**。

---

## 失效边界与工程代价

1. **单回合钻石稳定获取率仍很低（$0.4\%$）**：“10/10 训练运行挖到过钻石”指的是训练期内累计突破技术树，但在 $100\text{M}$ 步预算结束时，随机新开一局 30 分钟内拿到钻石的单回合成功率仅为 **$0.4\%$**（原文 Figure 9 坦承曲线仍未收敛，长时程稀疏信用分配远未终结）。
2. **“同一套超参”不等于“同一套多任务权重”**：150+ 项任务是各自从零独立训练一套 $200\text{M}$ 参数模型，模型之间没有任何跨游戏物理常识迁移——离一个预训练权重通玩百种开放世界的基础模型仍有代际差异。
3. **纯随机熵探索在极端深井锁死任务上失效**：在 BSuite 的专项 `Exploration`（深海宝藏类硬探索）子项上，DreamerV3 得分仅为 $0.01$，说明没有好奇心/不确定性内在奖励时，固定熵策略无法攻克极端反直觉的无反馈长通道。
4. **单卡高 Replay Ratio 的算力与边缘部署门槛**：$200\text{M}$ 默认模型配高回放比在 Minecraft/ProcGen 上仍需 $9$–$16$ 张 A100·天的挂钟训练时间，且 $8192$ 维循环状态对低功耗机载芯片内存带宽有一定压力（小机器人控制通常需退回 $12\text{M}$ 档位）。

---

## 技术谱系与导读关联

- **本导读主线位置**：对应 [Ch15: 世界模型](../guide/ch15-world-models.md) §4.3，是经典“环境内在线学习潜空间世界模型”三部曲（[World Models](/papers/world-models-ha/) $\to$ [DreamerV1](/papers/dreamer-v1/) $\to$ [DreamerV2](/papers/dreamer-v2/) $\to$ **DreamerV3**）的工程集大成封顶之作。
- **横向与下游分支**：
  - **真机在线学习**：[DayDreamer](/papers/daydreamer/) 验证了该架构在物理四足与机械臂上的可行性，而 V3 的 Symlog + Free Bits + RetNorm 已成为后续真机世界模型 RL 的默认替换底座。
  - **转向互联网视频预训练基础世界模型**：DreamerV3 证明了“世界模型的表征质量主要来自任务无关的自监督重建”，这一结论直接启发了 [GAIA-1](/papers/gaia-1/)、[UniSim](/papers/unisim/)、[Genie](/papers/genie/) 与 [Cosmos World Foundation](/papers/cosmos-world-foundation/) 走向百亿参数离线视频预训练路线。

---

## 原文信息

- **论文标题**：Mastering Diverse Domains through World Models
- **作者**：Danijar Hafner, Jurgis Pašukonis, Jimmy Ba, Timothy Lillicrap（Google DeepMind / University of Toronto）
- **发表期刊**：Nature, 2025（初版预印本 arXiv:2301.04104 发布于 2023 年 1 月）
- **原文链接**：https://arxiv.org/abs/2301.04104 ｜ 官方 JAX 代码：https://github.com/danijar/dreamerv3

```bibtex
@article{hafner2025dreamerv3,
  title   = {Mastering Diverse Domains through World Models},
  author  = {Hafner, Danijar and Pa{\v{s}}ukonis, Jurgis and Ba, Jimmy and Lillicrap, Timothy},
  journal = {Nature},
  year    = {2025},
  note    = {arXiv:2301.04104}
}
```
