---
title: "World Models"
slug: world-models-ha
topic: world-model
difficulty: "\u2B50\u2B50\u2B50"
status: deep-read
来源: papers/world-models-ha/paper.md
venue: NeurIPS
year: 2018
era: founder
num: 145
generated_at: 2026-06-25
---

# World Models

## 一句话总结（TL;DR）

把视觉强化学习拆解为“大感知记忆 + 极简线性控制器”三段式架构（V-M-C）：先用无监督随机轨迹训练卷积变分自编码器（V）将 $64 \times 64 \times 3$ 图像压缩为 $32$ 或 $64$ 维潜向量，再用混合密度循环网络（M，MDN-RNN）在潜空间建模下一帧的多峰概率转移分布；最后仅含 $867$–$1088$ 个参数的线性控制器（C）可直接在这个学出来的概率“梦境”模拟器中通过 CMA-ES 进化策略完成训练并零样本迁移回真实环境，首次在 CarRacing-v0（$906 \pm 21$ 分）与 VizDoom Take Cover（$1092 \pm 556$ 步）上超越传统无模型强化学习。

---

## 场景与核心痛点

从高维原始像素直接训练强化学习策略长期卡在两个互相掣肘的工程瓶颈上：

1. **高维信用分配与大模型梯度高方差**：无模型强化学习（如 DQN、A3C）把视觉特征提取和动作决策塞进同一个百万参数神经网络，仅靠稀疏标量奖励做端到端反向传播。由于一局游戏上千步才结算一次输赢，奖励信号信噪比极低，导致模型参数规模很难做大——一旦网络变深变宽，策略梯度方差暴增，训练极易发散。
2. **环境仿真交互昂贵与确定性模型漏洞（Model Exploitation）**：每跑一步真实 3D 游戏或物理仿真都要执行渲染与碰撞解算，吞吐率只有几十帧每秒；如果改学一个确定性环境模型 $\hat{z} _ {t+1} = f(z _ {t}, a _ {t})$ 来替代真实环境，策略优化器会迅速搜出神经网络未覆盖的拟合盲区（例如做出特定动作组合卡死预测器，使虚拟怪物永远不发射火球），在脑内模型拿满分、一回真实环境立即崩溃。

Ha 与 Schmidhuber 的切入点是**按监督信号密度彻底拆分参数预算**：几百万参数的视觉压缩（V）与时序动力学预测（M）都有稠密的逐帧像素与未来状态做自监督信号，可以用标准反向传播稳定训练；真正依赖稀疏累计奖励的控制器（C）被压缩到不足一千个线性权重，直接交给无需梯度的协方差矩阵自适应进化策略（CMA-ES）并行搜索，并用**混合高斯概率采样 + 温度系数 $\tau > 1$** 堵死策略钻确定性模型空子的路径。

---

## 方法拆解

整个系统由视觉模块 **V（Vision）**、记忆动力学模块 **M（Memory）** 和控制器 **C（Controller）** 串联组成（原文 §2）：

![Figure 1：V-M-C 跨时间步闭环控制数据流](../papers/world-models-ha/images/img_000.jpg)

*上图说明：原文 V-M-C 时序展开图——每帧原始观测经 V 压缩为潜向量 $z _ {t}$，M 结合历史隐状态 $h _ {t}$ 与上一步动作更新时序记忆，极简控制器 C 拼接 $[z _ {t}, h _ {t}]$ 输出当前动作作用回环境。*

```
真实环境随机采样 10,000 局 (仅收集 x_t, a_t, done_t，无奖励信号)
  │
  ├─► [阶段 1: 训练 V (ConvVAE, 4.34M 参数)]
  │     输入 x_t ∈ [0,1]^{64×64×3} ──► 4 层步幅 2 卷积编码 ──► μ_z, σ_z ∈ R^{d_z}
  │     重参数化采样 z_t = μ_z + σ_z ⊙ ε ──► 4 层转置卷积解码 ──► 重建帧 x̂_t ∈ [0,1]^{64×64×3}
  │
  ├─► [阶段 2: 训练 M (MDN-RNN, 0.42M–1.68M 参数)]
  │     输入拼接 [z_t, a_t] 与 LSTM 隐状态 h_t ∈ R^{d_h} ──► 更新 h_{t+1}
  │     MDN 头输出 K=5 组高斯混合参数 {π_k, μ_k, σ_k} (+ VizDoom 死亡概率 p_done)
  │
  └─► [阶段 3: 在潜空间梦境或真实特征上训练 C (线性层, 867 / 1088 参数)]
        输入特征 [z_t ; h_t] (VizDoom 含细胞态 c_t) ──► a_t = tanh(W_c [z_t ; h_t] + b_c)
        完全脱离像素渲染，按温度 τ 采样 z_{t+1} ~ MDN(h_{t+1}; τ)，用 CMA-ES 搜索 W_c, b_c
```

### 1. V 模块：卷积变分自编码器（ConvVAE）空间降维

V 模块负责把每一帧 $64 \times 64 \times 3$（共 $12,288$ 个浮点数）的 RGB 画面压成低维高斯潜变量 $\mathbf{z} _ {t} \in \mathbb{R}^{d _ {z}}$（CarRacing 取 $d _ {z} = 32$，VizDoom 因弹道与墙壁结构更复杂取 $d _ {z} = 64$）。

![Figure 2：ConvVAE 空间编码与解码重建示意](../papers/world-models-ha/images/img_001.jpg)

*上图说明：原文 ConvVAE 结构——左侧 $64 \times 64 \times 3$ VizDoom 原始帧经 4 层卷积编码器映射为瓶颈潜变量 $z$，再经 4 层转置卷积解码器重建出右侧保留火球方位与走廊几何的画面。*

具体张量流向（原文 Appendix A.1）：
- **编码器**：$64 \times 64 \times 3 \xrightarrow{\text{Conv } 4\times 4, s=2} 31 \times 31 \times 32 \xrightarrow{\text{Conv } 4\times 4, s=2} 14 \times 14 \times 64 \xrightarrow{\text{Conv } 4\times 4, s=2} 6 \times 6 \times 128 \xrightarrow{\text{Conv } 4\times 4, s=2} 2 \times 2 \times 256$（展平为 $1024$ 维，ReLU 激活），再经两个并行全连接层分别输出均值 $\boldsymbol{\mu} \in \mathbb{R}^{d _ {z}}$ 与对数方差 $\ln \boldsymbol{\sigma}^{2} \in \mathbb{R}^{d _ {z}}$。
- **重参数化采样**：引入标准正态噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，采样 $\mathbf{z} _ {t} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$。
- **解码器与损失**：全连接映射回 $1 \times 1 \times 1024$，经 4 层步幅为 2 的转置卷积（核尺寸依次为 $5 \times 5$、$5 \times 5$、$6 \times 6$、$6 \times 6$，最后一层 Sigmoid 激活）还原 $\hat{\mathbf{x}} _ {t} \in [0, 1]^{64 \times 64 \times 3}$。单帧训练目标为 $L _ {2}$ 像素重建误差加对角高斯 KL 正则：

$$\mathcal{L} _ {\text{VAE}}(\mathbf{x} _ {t}) = \lVert \mathbf{x} _ {t} - \hat{\mathbf{x}} _ {t} \rVert _ {2}^{2} - \frac{1}{2} \sum _ {j=1}^{d _ {z}} \left( 1 + \ln \sigma _ {j}^{2} - \mu _ {j}^{2} - \sigma _ {j}^{2} \right)$$

其中 KL 散度项迫使后验分布贴近标准正态先验 $\mathcal{N}(\mathbf{0}, \mathbf{I})$，消除普通自编码器潜空间中的“空洞”：即便后续 M 模块预测的 $\hat{\mathbf{z}} _ {t+1}$ 有轻微偏移，落点仍在平滑流形内，不会解码出结构崩坏的特征。值得一提的是，准备 M 的训练集时，作者不存死板的 $\mathbf{z} _ {t}$ 采样值，而是存下每帧的 $(\boldsymbol{\mu} _ {t}, \boldsymbol{\sigma} _ {t})$，每次组 batch 时动态重采样 $\mathbf{z} _ {t}$，防止 M 过拟合特定噪声样本。

### 2. M 模块：带温度旋钮的混合密度循环网络（MDN-RNN）

V 只看单帧静态空间，M 则在低维潜空间上学习条件时序动力学 $p(\mathbf{z} _ {t+1} \mid \mathbf{a} _ {t}, \mathbf{z} _ {t}, \mathbf{h} _ {t})$（原文 §2.2）：

![Figure 3：MDN-RNN 时序状态推进与混合高斯预测层](../papers/world-models-ha/images/img_002.jpg)

*上图说明：原文 MDN-RNN 结构——底层 RNN（LSTM）随时间步吸收 $(\mathbf{z} _ {t}, \mathbf{a} _ {t})$ 递推隐状态 $\mathbf{h} _ {t}$，顶层混合密度网络（MDN）输出下一帧潜向量的多峰高斯分布参数。*

- **循环主干**：采用单层 LSTM（CarRacing 隐藏维度 $d _ {h} = 256$，VizDoom 取 $d _ {h} = 512$）。在时刻 $t$，将当前潜变量 $\mathbf{z} _ {t}$ 与动作 $\mathbf{a} _ {t}$ 拼接后送入 LSTM，更新确定性记忆隐状态 $\mathbf{h} _ {t+1} = \mathrm{LSTM}([\mathbf{z} _ {t}; \mathbf{a} _ {t}], \mathbf{h} _ {t})$。
- **对角高斯混合输出头**：真实环境中同一状态可能分叉出离散的不同未来（例如 VizDoom 对面的怪物“这一帧发射火球”或“不发射火球”），单高斯只能输出两者的模糊均值。因此 MDN 头从 $\mathbf{h} _ {t+1}$ 线性映射出 $K = 5$ 个对角高斯分量的混合权重 logits $\alpha _ {k}$、均值 $\boldsymbol{\mu} _ {k} \in \mathbb{R}^{d _ {z}}$ 与标准差 $\boldsymbol{\sigma} _ {k} \in \mathbb{R} _ {+}^{d _ {z}}$（对每一维 $j \in \lbrace 1, \dots, d _ {z} \rbrace$ 独立建模混合系数，或按分量加权）：

$$p(\mathbf{z} _ {t+1} \mid \mathbf{a} _ {t}, \mathbf{z} _ {t}, \mathbf{h} _ {t}) = \sum _ {k=1}^{K} \pi _ {k}(\mathbf{h} _ {t+1}) \, \mathcal{N}\!\left( \mathbf{z} _ {t+1} \;\middle|\; \boldsymbol{\mu} _ {k}(\mathbf{h} _ {t+1}), \, \tau \cdot \mathrm{diag}\!\left(\boldsymbol{\sigma} _ {k}^{2}(\mathbf{h} _ {t+1})\right) \right)$$

其中温度参数 $\tau > 0$ 同时作用于混合权重的 Softmax 归一化与各分量的方差缩放：

$$\pi _ {k}(\tau) = \frac{\exp(\alpha _ {k} / \tau)}{\sum _ {m=1}^{K} \exp(\alpha _ {m} / \tau)}$$

训练 M 时固定 $\tau = 1$，最小化真实下一帧潜向量 $\mathbf{z} _ {t+1}$ 的负对数似然 $-\ln p(\mathbf{z} _ {t+1} \mid \mathbf{a} _ {t}, \mathbf{z} _ {t}, \mathbf{h} _ {t})$；在 VizDoom 中额外并联一个 Sigmoid 二分类头预测角色死亡概率 $p _ {\text{done}} = P(d _ {t+1} = 1 \mid \mathbf{h} _ {t+1})$（用交叉熵训练，梦境推演时以 $p _ {\text{done}} > 0.5$ 判定回合终止）。

### 3. C 模块与温度 $\tau$ 反漏洞机制（配最小手算算例）

控制器 C 被刻意压成无隐藏层的单层仿射映射（原文 §2.3）：

$$\mathbf{a} _ {t} = \tanh\!\left( \mathbf{W} _ {c} [\mathbf{z} _ {t} ; \mathbf{h} _ {t}] + \mathbf{b} _ {c} \right)$$

**参数账本核对**：
- **CarRacing-v0**：输入 $[\mathbf{z} _ {t} ; \mathbf{h} _ {t}]$ 维度为 $32 + 256 = 288$，输出连续动作 $\mathbf{a} _ {t} \in \mathbb{R}^{3}$（方向盘 $\in [-1, 1]$，油门与刹车经缩放落入 $[0, 1]$），总参数量为 $288 \times 3 + 3 = 867$（对比 V 的 $4.34\text{M}$ 与 M 的 $0.42\text{M}$，控制器仅占全系统参数的 $0.018\%$）。
- **VizDoom Take Cover**：输入拼接 $[\mathbf{z} _ {t} ; \mathbf{h} _ {t} ; \mathbf{c} _ {t}]$（含 LSTM 细胞态 $\mathbf{c} _ {t} \in \mathbb{R}^{512}$），维度为 $64 + 512 + 512 = 1088$，输出 1 维标量（三等分量化为左移、静止、右移），总参数量为 $1088 \times 1 + 0 = 1088$（无偏置项）。
- **CMA-ES 进化搜索**：每代种群规模 $N _ {\text{pop}} = 64$，每个候选参数向量并行跑 $16$ 个不同随机种子的回合取平均累计回报作为适应度，无需任何反向传播即可在 64 核 CPU 上快速收敛。

**最小手算算例（温度 $\tau$ 如何抑制模型漏洞利用）**：
考虑 VizDoom 潜空间中表征“面前是否有火球生成”的某一维 $z$，假设 $K = 2$ 个高斯分量，MDN 输出未归一化对数权重 $\alpha _ {1} = 2.0$（模态 1：无火球，$\mu _ {1} = 0.0, \sigma _ {1} = 0.2$）与 $\alpha _ {2} = 0.0$（模态 2：发射火球，$\mu _ {2} = 3.0, \sigma _ {2} = 0.4$）：
1. **低温近似确定性（$\tau = 0.1$）**：$\alpha _ {1}/\tau = 20$，$\alpha _ {2}/\tau = 0$，混合概率 $\pi _ {2}(0.1) = \frac{1}{e^{20} + 1} \approx 2.06 \times 10^{-9} \approx 0$，且采样标准差缩为 $\sqrt{0.1}\sigma _ {1} \approx 0.063$。此时“发射火球”的分支被彻底抹除（模式坍塌），CMA-ES 会迅速搜到“原地站桩诱导 $\alpha _ {1} > \alpha _ {2}$”的对抗策略，在梦境中刷出 $2086$ 分的虚假高分，回真环境仅存活 $193$ 步即被炸死。
2. **标准温度（$\tau = 1.0$）**：$\pi _ {1}(1.0) = \frac{e^{2}}{e^{2}+1} \approx 0.881$，$\pi _ {2}(1.0) \approx 0.119$，火球正常出现，但在罕见状态边缘仍存在少量低方差确定性漏洞。
3. **微调高温梦境（$\tau = 1.15$）**：$\alpha _ {1}/1.15 \approx 1.739$，火球触发概率升至 $\pi _ {2}(1.15) = \frac{1}{e^{1.739}+1} \approx 0.149$（比真实频率高出 $25\%$），同时分量采样标准差放大到 $\sqrt{1.15}\sigma _ {2} \approx 0.429$。更频繁且落点更飘忽的火球迫使线性控制器放弃卡边界漏洞、学会看到火球征兆提前大幅横移躲避，搬回 $\tau=1$ 的真实环境后得分反而跃升至 $1092$ 步。

---

## 关键实验与消融

### 1. CarRacing-v0 像素连续控制（原文 §3.3 Table 1，100 局随机赛道均值）

CarRacing-v0 要求连续 100 局平均得分 $\ge 900$ 才算通关（Solved）。此实验中 V 与 M 在 10,000 局随机驾驶图像上无监督预训练，C 在真实环境特征流上用 CMA-ES 进化 $1800$ 代：

| 方法 | 平均累计得分（100 trials） | 关键机制差异 |
| --- | --- | --- |
| DQN（像素端到端） | $343 \pm 18$ | 离散化动作 + 无预测记忆，过弯抖动严重 |
| A3C（连续，像素） | $591 \pm 45$ | 策略梯度方差大，急弯易冲出草地 |
| A3C（离散，叠帧像素） | $652 \pm 10$ | 靠短窗口叠帧维持局部速度感，未达通关线 |
| Gym 排行榜前最优方法 | $838 \pm 11$ | 传统深度 RL 当时最高纪录，仍差通关线 62 分 |
| **World Models（仅 V，去掉 $\mathbf{h} _ {t}$）** | $632 \pm 251$ | $\mathbf{a} _ {t} = \tanh(\mathbf{W} _ {c}\mathbf{z} _ {t} + \mathbf{b} _ {c})$，只看当前帧无预判，急弯失控 |
| **World Models（仅 V + 隐藏层 MLP）** | $788 \pm 141$ | 给控制器加非线性层仍补不回时序前瞻信息 |
| **World Models（完整 V + M + C）** | **$906 \pm 21$** | **首个攻克该基准的方案**，$\mathbf{h} _ {t}$ 提供弯道提前量且方差极小 |

消融结论非常明确：把 $\mathbf{h} _ {t}$ 拿掉后分数从 $906$ 暴跌至 $632$，证明 LSTM 隐状态 $\mathbf{h} _ {t}$ 不仅记忆历史，更把“下一秒赛道曲率即将如何变化”的前瞻预测编码成了线性可分的控制特征。

### 2. VizDoom Take Cover 完全脑内梦境训练与温度 $\tau$ 消融（原文 §4 Table 2）

VizDoom 实验更进一步：**控制器 C 在训练全程一步真实环境都没碰过**，100% 在 M 构建的 `Hallucinated Gym`（64 维潜空间，无任何图像解码渲染）中进化 2000 代，最后直接把 1088 个权重搬回真实 VizDoom 测试 100 局存活步数（解题门槛为 $750$ 步，此前真实环境训练的排行榜最高分为 $820 \pm 58$）：

| 梦境采样温度 $\tau$ | 虚拟梦境得分（Virtual Score） | 迁移回真实环境得分（Actual Score） | 行为动力学诊断 |
| --- | --- | --- | --- |
| $\tau = 0.10$ | $2086 \pm 140$ | $193 \pm 58$ | 混合高斯退化为确定性单点，C 发现卡死怪物的漏洞，真机秒崩 |
| $\tau = 0.50$ | $2060 \pm 277$ | $196 \pm 50$ | 随机性仍不足以掩盖 M 的拟合盲区，严重过拟合虚假动力学 |
| $\tau = 1.00$ | $1145 \pm 690$ | $868 \pm 511$ | 跨越 $750$ 通关线并超前 SOTA（$820$），但部分种子仍钻模型小空子 |
| **$\tau = 1.15$** | **$918 \pm 546$** | **$1092 \pm 556$** | **最佳甜点**：梦境难度高于现实，封堵对抗策略，零真机 RL 刷新 SOTA |
| $\tau = 1.30$ | $732 \pm 269$ | $753 \pm 139$ | 梦境噪声过大导致策略过于保守，上限下降但真实表现方差最小（最稳） |
| 随机策略基准 | — | $210 \pm 108$ | 无规避动作下的平均存活步数 |

---

## 失效边界与工程代价

1. **无监督像素重建的任务盲区**：V 模块在无奖励引导下最小化全图均方误差，会把大量潜空间容量花在背景墙砖纹理上，而忽略面积仅占几个像素但决定生死的微小弹体或远端路肩（原文 §3.3 指出联合奖励训练可聚焦任务特征，但会牺牲模型的跨任务复用性）。
2. **单轮随机探索的数据覆盖死锁**：本文在两项任务中仅靠开局 10,000 局**纯随机策略**即可扫遍主要状态空间；但在带机关锁、多层迷宫或机械臂精细接触任务中，随机乱按永远进不了下一阶段，M 对未探索区域只能输出无意义噪声。原文 §5 虽提出“用 M 与 C 交替采集更新”的迭代框架，但并未在复杂长程环境中实测收敛性（且循环覆写数据会引发 MDN-RNN 灾难性遗忘）。
3. **CMA-ES 的参数维数灾难**：无梯度进化策略在 $10^{3}$ 参数量级极快且并行友好，但一旦复杂任务需要几万到百万参数的非线性策略网络，协方差矩阵 $\mathbf{C} \in \mathbb{R}^{P \times P}$ 的更新复杂度 $\mathcal{O}(P^{2})$–$\mathcal{O}(P^{3})$ 与采样方差会彻底失控——这也是后续工作必须转向潜空间可微解析梯度的根本原因。
4. **单步自回归长程漂移与记忆瓶颈**：单层 256/512 维 LSTM 无法承载三维开放世界的长期空间一致性，梦境连续自回归推演上百步后误差累积明显。

---

## 技术谱系与导读关联

- **本导读主线位置**：对应 [Ch15: 世界模型](../guide/ch15-world-models.md) 开篇第一座里程碑，是从模仿学习跨入“内部环境建模 + 脑内推演策略”的奠基之作。
- **直接演进链路**：
  - **[DreamerV1](/papers/dreamer-v1/)**：将分离阶段训练的 VAE + MDN-RNN 升级为端到端联合训练的循环状态空间模型（RSSM），并用可穿过潜空间动力学反向传播的解析梯度 Actor-Critic 取代了不可微分的 CMA-ES 线性控制器，解决了策略网络无法做大的瓶颈。
  - **[DreamerV2](/papers/dreamer-v2/) / [DreamerV3](/papers/dreamer-v3/)**：把连续高斯潜变量替换为 $32 \times 32$ 离散分类潜变量并引入 Symlog 与 KL Balancing，将脑内想象推向 Atari 全集与 Minecraft 挖钻石。
  - **[IRIS](/papers/iris-world-model/) / [TWM](/papers/transformer-world-model/)**：用离散 VQ-VAE + 自回归 Transformer 替换 LSTM 记忆模块，突破 RNN 长程遗忘限制。
  - **[Genie](/papers/genie/) / [Cosmos-Policy](/papers/cosmos-policy/)**：把 V-M 思想放大至十亿参数级互联网视频基础世界模型。
- **正交路线对照**：[Diffusion Policy](/papers/diffusion-policy/) 在动作输出侧建模多峰概率分布，而 World Models 在环境状态转移侧建模多峰概率分布；[GAIL](/papers/gail/) 依赖专家示教分布匹配，本文则完全不依赖专家轨迹。

---

## 原文信息

- **论文标题**：World Models
- **作者**：David Ha（Google Brain）, Jürgen Schmidhuber（NNAISENSE / IDSIA）
- **发表会议**：Advances in Neural Information Processing Systems（NeurIPS 2018，初版 arXiv 发布于 2018 年 3 月）
- **原文链接**：https://arxiv.org/abs/1803.10122 ｜ 交互式网页版：https://worldmodels.github.io

```bibtex
@inproceedings{ha2018world,
  title     = {World Models},
  author    = {Ha, David and Schmidhuber, J{\"u}rgen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2018},
  note      = {arXiv:1803.10122}
}
```
