---
title: 'TWM: Transformer-based World Models'
slug: transformer-world-model
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2303.07109'
venue: ICLR
year: 2023
era: classic
num: 150
generated_at: 2026-07-01T00:00:00.000Z
---

# TWM: Transformer-based World Models Are Happy With 100k Interactions

## 一句话总结（TL;DR）

TWM（Transformer-based World Model）将每步环境交互压缩为**整帧离散分类潜状态 $\mathbf{z} _ {t}$、动作 $a _ {t}$、奖励 $r _ {t}$ 三个事件级多模态词元**，以带片段级循环记忆与相对位置编码的 **Transformer-XL** 替代传统 GRU/RSSM，配合**非均匀平衡经验采样**与**纯潜空间无解码想象训练（推理期零 Transformer 开销）**，在 Atari 100k 低样本基准上仅用 **$0.4$ A100·天**（比同期 [IRIS](/papers/iris-world-model/) 快近 $9$ 倍）取得 **$96\%$ 人类归一化平均分与 $51\%$ 中位数得分**。

---

## 场景与核心痛点

在仅有 $100,000$ 步环境交互预算（Atari 100k）的强化学习中，把世界模型从 RNN 升级为 Transformer 需要同时避开两个极端陷阱：

1. **RNN 单向量隐状态（RSSM）的历史遗忘与串行瓶颈**：[DreamerV2](/papers/dreamer-v2/) 必须把过去几十步的所有观测、动作和奖励变化全部挤压进单个 GRU 隐状态 $\mathbf{h} _ {t}$。遇到 Frostbite（踏冰块建冰屋）、Bank Heist、Qbert 这类需要跨数十步回溯早期事件与全局局势的游戏，循环门控梯度衰减导致远期因果丢失。
2. **局部图块级 Transformer（[IRIS](/papers/iris-world-model/)）序列膨胀与推理笨重**：如果像 IRIS 那样把一帧切成 $16$ 个空间 patch 词元并在想象时逐帧解码回像素，推演一步就要串行调用 $16$ 次 Transformer 前向 + $1$ 次图像解码，单款游戏训练耗时长达 $3.5$ A100·天；而且在真实环境执行动作时若还要背负沉重的 Transformer 主干，实时控制延迟很难压低。
3. **低样本回放池的极端类别失衡**：在 $100\text{k}$ 步早期探索中，绝大多数轨迹都是零奖励平庸片段，偶发拿分或触发新场景的关键转移占比极低——标准均匀随机回放会让世界模型把 99% 的容量花在拟合原地打转的无奖励画面上。

TWM 的工程解法非常干脆：**在“整帧事件”粒度而非“局部图块”粒度上做自回归序列建模**（每步仅 $3$ 个词元），用 **Transformer-XL** 跨片段拉长有效历史视野，用**平衡回放采样**放大稀有高信息量样本，并让**轻量级独立策略网络在纯潜空间想象中训练、在部署期脱离 Transformer 独立高速运行**。

---

## 方法拆解

TWM 的训练闭环包含四大紧耦合设计：**分类变分视觉编码器**、**多模态三元组 Transformer-XL 动力学模型**、**平衡经验回放采样**与**免运行时 Transformer 的潜空间 Actor-Critic**（原文 §3）：

```
真实环境交互 (100k 动作步, 仅运行轻量 CNN/MLP 策略网络 π, 不跑 Transformer-XL!)
  │ 存入带优先级权重的 Replay Buffer
  ▼ (按稀有奖励/新近度平衡采样轨迹片段)
[1. 整帧离散分类潜编码器 (Categorical Autoencoder)]
  观测帧 o_t (64×64×3) ──CNN 编码──► 多组离散分类分布 q(z_t | o_t) (如 32×32 one-hot 展平)
  一方面经转置 CNN 解码重建 ô_t 训练表征；另一方面线性投影为单个观测事件词元 e_t^z ∈ R^D
  │
  ▼ 按时间步交错拼装三模态事件序列 (每步仅 3 个词元!)
[2. Transformer-XL 世界模型 (片段级缓存记忆 + 相对位置编码 + 因果掩码)]
  历史缓存记忆 sg[M_{τ-1}] + 当前段 [..., e_{t-1}^z, e_{t-1}^a, e_{t-1}^r, e_t^z, e_t^a]
    ├─ 在 e_t^a 位置预测: 下一帧离散潜状态分布 p(ẑ_{t+1}) + 即时奖励分布 p(r̂_t) + 折扣终止概率 γ̂_t
    └─ (注意: 历史真实奖励 r_{t-1} 也作为显式输入词元喂给注意力，直接辅助推断隐藏游戏阶段!)
  │
  ▼ 冻结编码器与 Transformer-XL，纯潜空间并行展开 H 步想象轨迹 (全程不解码像素!)
[3. 潜空间想象 Actor-Critic]
  短窗口历史潜状态序列 ẑ_{τ-k:τ} ──轻量独立 Actor-Critic──► 动作 â_τ 与价值 v_τ
  递推 λ-return V_τ^λ ──► 回归更新 Critic + REINFORCE (含熵正则) 更新 Actor
```

### 1. 事件级三模态词元化与 Transformer-XL 跨段注意力

与 RSSM 在循环层内部纠缠编码不同，TWM 先用无历史依赖的观测变分自编码器将单帧画面 $\mathbf{o} _ {t}$ 映射为多组离散分类潜变量 $\mathbf{z} _ {t} \in \lbrace 0, 1 \rbrace^{N _ {z} \times C _ {z}}$（沿用 Straight-Through 直通梯度与图像重建损失训练，使 $\mathbf{z} _ {t}$ 成为整帧画面的紧凑离散摘要）。随后将每个时间步 $t$ 的三类异构事件统一投影到 $D$ 维嵌入空间：
- **潜状态词元**：$\mathbf{e} _ {t}^{z} = \mathbf{W} _ {z} \mathbf{z} _ {t} \in \mathbb{R}^{D}$；
- **动作词元**：$\mathbf{e} _ {t}^{a} = \mathbf{E} _ {a}[a _ {t}] \in \mathbb{R}^{D}$；
- **奖励词元**：$\mathbf{e} _ {t}^{r} = f _ {r}(r _ {t}) \in \mathbb{R}^{D}$——**把历史真实奖励显式放入上下文序列是 TWM 的一大特色**：在许多 Atari 游戏中（例如吃掉闪烁能量豆后进入短暂可反杀幽灵阶段），奖励事件本身就是环境隐藏状态切换的直接信号，自注意力可直接跨越几十步检索“几秒前是否刚拿过特定奖励”。

拼接后的序列 $\left(\dots, \mathbf{e} _ {t-1}^{z}, \mathbf{e} _ {t-1}^{a}, \mathbf{e} _ {t-1}^{r}, \mathbf{e} _ {t}^{z}, \mathbf{e} _ {t}^{a}\right)$ 送入 **Transformer-XL**（Dai et al., 2019）。设当前段第 $n$ 层隐状态为 $\mathbf{H}^{(n)}$，上一段缓存并断开梯度的隐状态为 $\mathrm{sg}\!\left[\mathbf{H} _ {\text{mem}}^{(n-1)}\right]$，拼接扩展上下文 $\widetilde{\mathbf{H}}^{(n-1)} = \left[\mathrm{sg}\!\left[\mathbf{H} _ {\text{mem}}^{(n-1)}\right] \mathbin{;} \mathbf{H}^{(n-1)}\right]$。位置 $i$ 对历史位置 $j \le i$ 的相对位置因果注意力打分为：

$$A _ {i, j}^{\text{rel}} = \left(\mathbf{q} _ {i}^{\top} + \mathbf{u}^{\top}\right) \mathbf{W} _ {k, E} \widetilde{\mathbf{h}} _ {j} + \left(\mathbf{q} _ {i}^{\top} + \mathbf{v}^{\top}\right) \mathbf{W} _ {k, R} \mathbf{r} _ {i - j}$$

其中 $\mathbf{r} _ {i - j}$ 为正余弦相对距离编码，$\mathbf{u}, \mathbf{v}$ 为全局内容与位置偏置。这种相对时间编码保证了无论想象推演从片段哪个绝对时刻起步，“距离当前 $3$ 步前的动作词元”始终具有平移不变的相对距离 $i - j$，彻底避免了绝对位置编码在自回归滚动展开时的越界失真。

### 2. 世界模型损失与平衡采样（配最小手算算例）

在动作词元 $\mathbf{e} _ {t}^{a}$ 的顶层输出隐向量上，三个独立预测头一步并行输出下一时刻的全部整帧分类潜变量分布 $p _ {\phi}(\hat{\mathbf{z}} _ {t+1} \mid \mathcal{H} _ {t}, a _ {t})$、奖励分布 $p _ {\phi}(\hat{r} _ {t} \mid \mathcal{H} _ {t}, a _ {t})$（离散化为 $\lbrace -1, 0, +1 \rbrace$ 三分类或分桶交叉熵）以及终止折扣标志 $p _ {\phi}(\hat{\gamma} _ {t} \mid \mathcal{H} _ {t}, a _ {t})$：

$$\mathcal{L} _ {\text{WM}}(\phi) = \sum _ {t=1}^{T} \left( \beta _ {z} \, D _ {\text{KL}}\!\left( \mathrm{sg}\!\left[q(\mathbf{z} _ {t+1} \mid \mathbf{o} _ {t+1})\right] \;\middle\Vert\; p _ {\phi}(\hat{\mathbf{z}} _ {t+1} \mid \mathcal{H} _ {t}, a _ {t}) \right) - \beta _ {r} \ln p _ {\phi}(r _ {t} \mid \mathcal{H} _ {t}, a _ {t}) - \beta _ {\gamma} \ln p _ {\phi}(\gamma _ {t} \mid \mathcal{H} _ {t}, a _ {t}) \right)$$

同时，TWM 在回放抽样与分类交叉熵中引入**经验分布平衡加权**（按样本新近度或稀有非零奖励事件提升采样权重），防止模型在占 95% 以上的零奖励帧上欠拟合关键得分转移。

**最小手算算例（TWM 事件级三元组 vs IRIS 局部图块序列的注意力与采样复杂度账本）**：
同样考察 $L = 20$ 个环境决策步的历史窗口，并在想象中向前推演 $H = 15$ 步：
1. **单步词元数与上下文矩阵面积比**：
   - [IRIS](/papers/iris-world-model/) 每步含 $16$ 个图像词元 $+ 1$ 个动作词元 $= 17$ tokens，$20$ 步总长 $N _ {\text{IRIS}} = 20 \times 17 = 340$，单层自注意力矩阵元素数为 $340^{2} = 115,600$；
   - **TWM** 每步仅含 $(\mathbf{z} _ {t}, a _ {t}, r _ {t})$ 共 $3$ 个事件词元，$20$ 步总长 $N _ {\text{TWM}} = 20 \times 3 = 60$，单层自注意力矩阵元素数仅为 $60^{2} = 3,600$——**单次前向注意力矩阵计算量缩小为原来的 $\frac{3,600}{115,600} \approx \frac{1}{32.1}$**！
2. **想象展开 $H = 15$ 步的串行调用次数与像素解码开销**：
   - IRIS 必须逐个空间图块串行自回归采样，推演 $15$ 步需执行 $15 \times 16 = 240$ 次 Transformer 增量前向，并调用 $15$ 次转置卷积解码器生成 $64 \times 64 \times 3$ 图像再过 CNN；
   - TWM 在动作位**一次性并行输出**下一帧全部离散分类槽，且 Actor-Critic 直接消费紧凑潜状态 $\hat{\mathbf{z}} _ {\tau}$（零像素解码！），推演 $15$ 步仅需执行 **$15 \times 1 = 15$ 次** Transformer-XL 增量前向（串行步数减少 $16$ 倍）。
两项乘积解释了为何在相同 Atari 100k 基准上，TWM 的实测总算力从 IRIS 的 $3.5$ A100·天骤降至 **$0.4$ A100·天**（提速 $8.75$ 倍）。

### 3. 免运行时 Transformer 的独立 Actor-Critic

由于单帧编码器 $q(\mathbf{z} _ {t} \mid \mathbf{o} _ {t})$ 不依赖循环隐状态，TWM 让 Actor $\pi _ {\theta}(a _ {t} \mid \mathbf{z} _ {t-k:t})$ 与 Critic $v _ {\psi}(\mathbf{z} _ {t-k:t})$ 直接以**最近几步的离散潜向量短窗口叠帧**（或轻量循环层）作为输入，而不读取 Transformer-XL 的内部隐藏层。这带来一个极佳的部署性质：Transformer-XL **纯粹作为离线“造梦教练”存在于训练期**；当智能体到真实环境中交互（或部署上机）时，只需运行“轻量 CNN 编码器 + MLP/小网络 Actor”，推理延迟与普通无模型 DQN 相当。

---

## 关键实验与消融

### 1. Atari 100k（26 款游戏，400K 环境帧）主结果与算力效率对比

以下汇总数据来自原文及 [DreamerV3](/papers/dreamer-v3/) Table 9–10 在相同 26 款游戏上的统一评测对比：

| 算法（无在线 MCTS 搜索） | 动力学主干与潜空间粒度 | Gamer Mean $\uparrow$ | Gamer Median $\uparrow$ | IQM $\uparrow$ | 算力开销（A100·天） |
| --- | --- | --- | --- | --- | --- |
| SimPLe | 像素空间自回归视频预测 | $33\%$ | $13\%$ | — | $5.0$ |
| CURL | 无模型对比学习 | $38\%$ | $17\%$ | — | $< 0.1$ |
| SPR | 无模型多步潜一致性 + 数据增强 | $62\%$ | $40\%$ | $33.7\%$ | $0.1$ |
| [IRIS](/papers/iris-world-model/) | $4\times 4$ 空间 VQ 词元 + Transformer | **$105\%$** | $29\%$ | **$50.1\%$** | $3.5$ |
| **TWM（本文）** | **整帧分类潜码 + 动作/奖励三元组 + Transformer-XL** | **$96\%$（$0.956$）** | **$51\%$** | $45.9\%$ | **$0.4$** |
| [DreamerV3](/papers/dreamer-v3/)（后续通用基线） | 块对角 GRU RSSM + Symlog/Twohot | $125\%$ | $49\%$ | — | $0.1$ |

可以看到，TWM 的**人类归一化中位数（$51\%$）在同期所有无树搜索方法中排名第一**（大幅超过 IRIS 的 $29\%$ 和 SPR 的 $40\%$，甚至略高于后续通用版 DreamerV3 的 $49\%$），证明其在大多数游戏上的表现更加均衡稳健，不会严重偏科。

### 2. 长记忆游戏胜利 vs 微小目标游戏妥协（与 IRIS 的精准互补）

对照单游戏成绩（DreamerV3 Table 9），可以清晰看到“整帧事件词元 + 长窗口 Transformer-XL”与“局部空间图块词元”的精确得失边界：

| 游戏名称 | 人类基准 | SimPLe | SPR | [IRIS](/papers/iris-world-model/)（局部 16 词元） | **TWM（整帧三元组 + XL）** | 胜负机理归因 |
| --- | --- | --- | --- | --- | --- | --- |
| **Frostbite**（长程建冰屋） | $4,335$ | $237$ | $1,171$ | $259$ | **$1,476$** | 跨多步阶段状态与奖励记忆，XL 远胜短窗口 |
| **Bank Heist**（迷宫追逃） | $753$ | $34$ | $345$ | $53$ | **$467$** | 全局路径与历史奖励词元直接帮助局势判断 |
| **Qbert**（棋盘变色记忆） | $13,455$ | $1,289$ | $866$ | $746$ | **$3,331$** | 整帧全局拓扑压缩比逐块串行生成更稳 |
| **Up N Down**（纵向长赛道） | $11,693$ | $3,350$ | $10,859$ | $3,546$ | **$15,982$** | 超越人类基准，平衡采样强化稀有得分学习 |
| **Kung Fu Master** | $22,736$ | $14,862$ | $14,783$ | $21,760$ | **$24,555$** | 超过人类水平，动作-状态长程时序对齐准 |
| **Breakout**（1–2 像素小球） | $30$ | $16$ | $20$ | **$84$** | $20$ | **TWM 短板**：整帧单向量瓶颈丢失亚像素弹球轨迹 |

原文消融进一步验证：① **把非均匀平衡采样换回普通均匀采样**，在稀疏得分游戏（如 Frostbite、Freeway）上奖励预测头收敛极慢，整体中位数明显下滑；② **显式在序列中馈入历史奖励词元 $\mathbf{e} _ {t-1}^{r}$** 与 **Transformer-XL 的片段级记忆缓存** 共同支撑了长依赖任务的性能增益。

---

## 失效边界与工程代价

1. **整帧单词元压缩的局部空间精度损失（Breakout / Assault 短板）**：把整张 $64 \times 64$ 图像压成单个扁平分类潜向量词元且在同一时刻并行独立预测各分类槽，重新引入了与 DreamerV2 类似的“微小像素目标丢失”与“同帧不同槽位间缺乏自回归联动”弱点（Breakout 仅 $20$ 分 vs IRIS $84$ 分，Demon Attack $350$ 分 vs IRIS $2034$ 分）。
2. **解耦策略在部署期无法享受 Transformer-XL 的超长工作记忆**：为了让环境执行期轻量化，Actor 只读取最近几帧的编码器潜状态而不接收 Transformer-XL 的循环记忆缓存；这意味着若某个真实部分可观测任务在**执行期**必须依赖 50 步前的单一视觉线索做决策，仅靠短叠帧的 Actor 仍会出现状态混淆（此时只能在 Actor 侧补回 RNN 或直接把世界模型特征喂给 Actor）。
3. **非均匀回放采样与使用生命数信号带来的协议特化**：如 DreamerV3 Table 10 审计指出的，TWM 采用了非均匀采样回放并读取了 Atari 剩余生命丢失信息作为回合/奖励辅助信号；若直接迁移到无明确生命划分、奖励连续嘈杂的真实物理机器人传感器流上，采样权重规则需要重新标定。
4. **想象视界仍受自回归漂移制约**：尽管 Transformer-XL 拉长了历史条件上下文，但向前盲推超过 $H = 15$–$20$ 步后，每步先验采样的分布偏差仍会逐层累加，无法脱离 Critic 的 $\lambda$-return 价值自举。

---

## 技术谱系与导读关联

- **本导读主线位置**：对应 [Ch15: 世界模型](../guide/ch15-world-models.md)，与同届 ICLR 2023 的 [IRIS](/papers/iris-world-model/) 并列构成“世界模型主干从 RNN 迈向 Transformer”的两套互补工程范本（后续 STORM 等高效 Transformer 世界模型正是吸收了 TWM“每步单潜词元 + 纯潜空间并行想象”的高速路线，在保持高分的同时把训练时间进一步压到数小时内）。
- **谱系对照**：
  - **对比 [DreamerV2](/papers/dreamer-v2/) / [DreamerV3](/papers/dreamer-v3/)**：保留了多组 Categorical 离散潜空间与纯潜空间想象的高吞吐优势，把递推动力学从 GRU 换成了能跨步直接注意历史状态与奖励词元的 Transformer-XL。
  - **对比大规模生成式仿真器（[GAIA-1](/papers/gaia-1/) / [UniSim](/papers/unisim/) / [Genie](/papers/genie/)）**：TWM 在极小算力（单卡不到半天）和纯在线交互无预训练设定下证明了“多模态事件序列 = 世界模型”；而后者则把这一序列生成框架喂入数千至数十万小时真实世界视频，走向通用现实仿真器。

---

## 原文信息

- **论文标题**：Transformer-based World Models Are Happy With 100k Interactions
- **作者**：Jan Robine, Marc Höftmann, Tobias Uelwer, Stefan Harmeling（TU Dortmund University / Heinrich Heine University Düsseldorf）
- **发表会议**：International Conference on Learning Representations（ICLR 2023）
- **原文链接**：https://arxiv.org/abs/2303.07109 ｜ 官方代码：https://github.com/jrobine/twm

```bibtex
@inproceedings{robine2023transformer,
  title     = {Transformer-based World Models Are Happy With 100k Interactions},
  author    = {Robine, Jan and H{\"o}ftmann, Marc and Uelwer, Tobias and Harmeling, Stefan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {arXiv:2303.07109}
}
```
