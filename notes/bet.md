---
title: "Behavior Transformers: Cloning k Modes with One Stone"
slug: bet
topic: imitation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2206.11251"
venue: NeurIPS
year: 2022
era: classic
num: 53
generated_at: 2026-07-01
---

# Behavior Transformers (BeT)：k-means 动作聚类分类与连续残差双头克隆

## 核心贡献（TL;DR）

Shafiullah 等人（NeurIPS 2022，arXiv:2206.11251）针对无奖励标签人类示范天生具有**多模态（Multi-modal）**与**非马尔可夫历史依赖**两大特征、而传统均方误差（MSE）行为克隆会取均值坍缩的问题，提出 **Behavior Transformer（BeT）**：
1. **“$k$-means 离散选桶 + 掩码连续残差”双头解耦**：离线将连续动作空间聚类为 $k$ 个代表中心 $\lbrace \mathbf{c} _ 1, \dots, \mathbf{c} _ k \rbrace$，由因果 Transformer（minGPT）基于 $h$ 帧历史观测同时输出 $k$ 类动作桶概率（用 **Focal Loss** 克服高频直行动作霸屏）与桶内连续偏移矩阵（用**仅惩罚真值桶的掩码多任务损失**补回量化精度），推理时按概率采样选桶再叠加偏移 $\hat{a} = \mathbf{c} _ j + \Delta\hat{a} _ j$。
2. **单次前向兼顾长程多模态与高速推理**：无需 [Decision Transformer] 的奖励条件，也无需能量模型 [IBC](/papers/ibc/) 昂贵的测试期迭代采样，单次评估耗时仅 **$1.65\text{ 秒}$（比 IBC 快 $10.7$ 倍）**，在强多模态长程任务 Block Push 双块入格上取得 **$71\\%$ 成功率（全部对比基线均为 $0\\%$）**，在 9 自由度 Franka Kitchen 上达 **$44\\%$** 并高度还原人类任务序列熵（$2.47$ vs 真值 $2.96$）。

---

## 场景与核心痛点

从开放采集的人类操控日志（如自动驾驶绕障、桌面推多个物块、厨房自由顺序操作）中直接学习连续控制策略，面临三个相互交织的算法瓶颈：

1. **MSE 回归在多峰分布下的条件期望坍缩**：设同一视觉观测 $o_t$ 下人类有等概率的“向左绕障（$a = -5$）”和“向右绕障（$a = +5$）”两种合法决策。最小化平方损失 $\mathbb{E}[\Vert a - \pi(o_t)\Vert _ 2^2]$ 的理论最优解是条件均值 $\mathbb{E}[a \mid o_t] = 0$——恰好撞向正前方障碍物（原文 Figure 2 实测 MSE-BC 在对称分叉点直接输出零动作卡死）。
2. **显式生成模型与隐式能量模型各自深陷工程泥潭**：混合密度网络（MDN/GMM）在高维动作空间极易数值发散；条件 VAE 与流模型（Normalizing Flow）频繁发生模式坍缩（只剩单一路径）；而隐式行为克隆 [IBC](/papers/ibc/) 虽能借能量函数 $E _ {\theta}(o, a)$ 表达多峰，但每次推理都必须在连续空间跑朗之万动力学（Langevin MCMC）采样寻优，不仅耗时慢一个数量级，维度升至 9-DoF 时采样器更是直接崩溃。
3. **人类操作具有强烈的非马尔可夫时间记忆**：例如推完红块再去推绿块，单帧静态观测看不出“刚才已经决定先走哪套方案”；若每步独立随机切换模态，智能体会在红绿两块之间原地左右摇摆，永远无法把任一物块推到底。

---

## 方法拆解

BeT 借鉴自然语言自回归序列建模与目标检测中的“锚框分类 + 边界框偏移回归”思想，将多模态连续控制拆解为**离线动作分桶、双头因果 Transformer 训练、概率采样重组建**三步：

```text
【阶段一：离线动作空间 k-means 离散化 (无监督预处理，训练期固定不变)】
 训练集全部连续动作 {a ∈ R^{d_a}} ──► k-means 聚类 ──► k 个动作簇中心 {c_1, c_2, ..., c_k}
 任意真值动作无损分解: 离散桶索引 m = argmin_j ||a - c_j||_2 , 连续残差 Δa = a - c_m  (即 a ≡ c_m + Δa)

【阶段二：minGPT 历史条件双头联合训练】
 历史观测窗口 (o_{t-h+1}, ..., o_t)  [图像观测先过冻结 ResNet-18]
        │
        ▼ 因果自注意力 Transformer (minGPT, 参数量 10^4 ~ 10^6)
 隐状态 h_t ──┬─► 分类头 Linear + Softmax ──► 桶概率 p_t ∈ Δ^{k-1}      ──► Focal Loss (γ 抑制高频桶垄断)
              └─► 残差头 Linear           ──► 偏移矩阵 ΔÂ_t ∈ R^{k×d_a} ──► Masked MT-Loss (仅对第 m 列算 L2!)

【阶段三：闭环在线推理 (单次前向 1.65s / rollout)】
 按多峰分布采样桶索引 j ~ Categorical(p_t) ──► 抽出第 j 列偏移 Δâ_j ──► 输出连续动作 â_t = c_j + Δâ_j
```

### 1. 离线 $k$-means 动作分桶与无损残差分解

不同于把每个动作维度独立均匀切格（$d_a = 9$ 维每维切 10 格会产生 $10^9$ 个维数灾难网格），BeT 直接在真实人类示范所占据的**低维动作流形**上运行标准 **$k$-means 聚类**（典型超参 $k \in [24, 64]$），得到 $k$ 个聚类中心 $\lbrace \mathbf{c} _ 1, \dots, \mathbf{c} _ k \rbrace \subset \mathbb{R}^{d_a}$。任意连续动作 $a \in \mathbb{R}^{d_a}$ 由此唯一映射为一对“离散类别 + 局部连续残差”：

$$m = \lfloor a \rfloor \triangleq \arg\min _ {j \in \lbrace 1, \dots, k \rbrace} \big\Vert a - \mathbf{c} _ j \big\Vert _ {2}, \qquad \langle a \rangle \triangleq a - \mathbf{c} _ {\lfloor a \rfloor}$$

粗粒度多模态分支选择由离散索引 $m$ 承担，而有限个聚类中心造成的离散化量化误差则完全保存在局部残差向量 $\langle a \rangle$ 中。

### 2. Focal Loss 分类损失与掩码多任务（Masked MT）残差损失

因果 Transformer 主干（minGPT）读取过去 $h$ 步观测序列 $\mathbf{o} _ {t-h+1:t}$，在时刻 $t$ 同步输出两个分支：

1. **抗类别失衡的 Focal Loss 分类头**：人类操作数据存在极度长尾的桶频次分布（如自动驾驶 $85\\%$ 的帧都在“匀速直行”桶，仅 $5\\%$ 的关键帧在“路口急转”桶）。若用标准交叉熵，网络会被直行桶梯度淹没。分类头预测概率 $p_j = P(\hat{m} = j \mid \mathbf{o} _ {t-h+1:t})$，采用调制指数为 $\gamma$（通常取 $\gamma = 2$）的 **Focal Loss**：

$$\mathcal{L} _ {\text{focal}}\big(\mathbf{p}, m\big) = -\big(1 - p _ {m}\big)^{\gamma} \ln p _ {m}$$

当高频桶已被轻松猜准（如 $p_m = 0.9$）时，权重因子 $(1 - 0.9)^2 = 0.01$ 将其梯度压低 100 倍，迫使参数容量集中攻坚低频转折动作桶。

2. **仅监督真值桶的掩码多任务残差头（Masked MT-Loss）**：残差头一次性输出形状为 $k \times d_a$ 的偏移矩阵 $\big[\Delta\hat{a} _ 1, \dots, \Delta\hat{a} _ k\big]^{\top}$，为每一个候选桶各自准备一个局部微调量。训练时通过艾弗森指示函数 $\mathbb{I}[\lfloor a \rfloor = j]$ **严格屏蔽所有非真值桶的回归梯度**：

$$\mathcal{L} _ {\text{offset}}\big(\Delta\hat{\mathbf{A}}, a\big) = \sum _ {j = 1}^{k} \mathbb{I}\big[\lfloor a \rfloor = j\big] \cdot \Big\Vert \big(a - \mathbf{c} _ j\big) - \Delta\hat{a} _ j \Big\Vert _ {2}^{2} = \Big\Vert \langle a \rangle - \Delta\hat{a} _ {m} \Big\Vert _ {2}^{2}$$

总训练损失为两项加权和 $\mathcal{L} _ {\text{BeT}} = \mathcal{L} _ {\text{focal}} + \alpha _ {\text{off}} \mathcal{L} _ {\text{offset}}$。**为什么绝不能惩罚所有桶去拟合真值 $a$？** 假若取消指示函数掩码、要求任意第 $j$ 列都满足 $\mathbf{c} _ j + \Delta\hat{a} _ j \approx a$，那么每个桶的残差头都会退化成全局均值回归器 $\Delta\hat{a} _ j \to \mathbb{E}[a \mid o] - \mathbf{c} _ j$，无论采样选中哪个桶，相加后又坍缩回同一个“撞墙均值动作”！加掩码后，第 $j$ 列残差头只看落入沃罗诺伊（Voronoi）单峰胞腔 $V_j$ 内部的局部样本，胞腔内部单峰性成立，L2 回归既精准又绝不跨峰平均。

3. **概率采样推理**：测试期先从分类分布中**按概率随机采样**（而非取 $\arg\max$）桶索引 $j \sim \operatorname{Categorical}(p_1, \dots, p_k)$，再查出第 $j$ 列残差合成最终动作：

$$\hat{a} _ t = \mathbf{c} _ j + \Delta\hat{a} _ {t, j}$$

配合长度 $h$ 的历史观测上下文，一旦第 1 步采样踏入“先推红块”分支，后续观测帧中“手已偏向红块”的轨迹历史会经因果自注意力持续锁定该分支概率，实现长时序模态承诺。

### 3. 最小手算算例（对称双模态避障与残差精修）

设一维横向转向速度空间中，$k$-means 聚出 $k = 2$ 个中心：左转桶 $\mathbf{c} _ 1 = -1.0\text{ rad/s}$，右转桶 $\mathbf{c} _ 2 = +1.0\text{ rad/s}$。当前路障居中，示范库中该状态有两条合法精细轨迹：左急转 $a^{(L)} = -1.18\text{ rad/s}$（归属桶 $m = 1$，真值残差 $\langle a^{(L)} \rangle = -0.18$）与右缓转 $a^{(R)} = +0.86\text{ rad/s}$（归属桶 $m = 2$，真值残差 $\langle a^{(R)} \rangle = -0.14$）：
- **传统 MSE-BC**：预测均值 $\hat{a} _ {\text{MSE}} = \frac{-1.18 + 0.86}{2} = \mathbf{-0.16\text{ rad/s}}$，近乎直行撞上路障；
- **纯离散无残差分类**：只能输出 $-1.0$ 或 $+1.0$，在需要 $-1.18$ 急转处存在 $0.18\text{ rad/s}$ 量化截断误差，擦碰路障边缘；
- **BeT 双头训练与推理**：假设对样本 $a^{(L)}$ 当前模型预测分类概率 $\mathbf{p} = [0.40, 0.60]$，Focal Loss（$\gamma = 2$）给出强纠偏损失 $-(1 - 0.40)^2 \ln(0.40) = -0.36 \times (-0.916) = \mathbf{0.330}$；残差头输出 $\Delta\hat{\mathbf{A}} = [-0.18, -0.14]^{\top}$，训练 $a^{(L)}$ 时掩码仅更新第 1 项 $\Delta\hat{a} _ 1$，第 2 项梯度严格为 $0$。收敛后推理得 $\mathbf{p} = [0.50, 0.50]$：若采样命中 $j = 1$，输出 $\hat{a} = -1.0 + (-0.18) = \mathbf{-1.18\text{ rad/s}}$；若命中 $j = 2$，输出 $\hat{a} = +1.0 + (-0.14) = \mathbf{+0.86\text{ rad/s}}$——两条精细模态均被零失真还原。

---

## 关键实验与消融

论文在三大异构基准上对比了确定性回归（RBC）、VAE、Normalizing Flow 与隐式能量模型 [IBC](/papers/ibc/)：① **CARLA 视觉自动驾驶**（$224 \times 224$ 图像经冻结 ResNet-18 输入，路口多路线分叉）；② **Block Push 多模态推双块**（红绿两方块推入两目标格，4 种对称顺序组合）；③ **Franka Kitchen 9-DoF 长程厨房操作**（无奖励人类自由演示，一次连续完成 4 个子任务，共 7 种家具交互）。

### 1. 主实验成功率与多模态行为覆盖熵对照（原文 Table 1 & Table 2）

| 方法 | CARLA 视觉驾驶成功率 | Block Push: 推入 1 块 (P1) | **Block Push: 推入 2 块 (P2)** | **Franka Kitchen: 完成 4 项子任务** | Block Push 先触红/绿比例 (真值 $0.50 / 0.50$) | Kitchen 任务序列香农熵 (真值 $2.96$) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| RBC (MLP + MSE) | **0.98** | 0.00 | 0.00 | 0.00 | $0.00 / 0.98$（彻底坍缩单边） | $0.00$ |
| Conditional VAE | 0.00 | 0.00 | 0.00 | 0.00 | — | — |
| Normalizing Flow | 0.03 | 0.00 | 0.00 | 0.00 | — | — |
| [IBC](/papers/ibc/)（能量采样） | 0.25 | 0.01 | 0.00 | 0.24 | $0.12 / 0.13$ | $2.41$ |
| **BeT（本文）** | **0.98** | **0.96** | **0.71** | **0.44** | **$0.34 / 0.64$（双分支全覆盖）** | **$2.47$** |

### 2. 核心部件消融（归一化得分，完整 BeT $= 1.00$）与计算效率

| 消融设置 | CARLA (2D 低维动作) | Block Push (强多模态长程) | Franka Kitchen (9-DoF 高维动作) | 机制印证与物理归因 |
| --- | :---: | :---: | :---: | --- |
| **移除离散分桶（退化连续回归）** | $0.94$ | **$0.25$** | $0.68$ | 多模态分流核心支柱；去掉后推方块立刻坍缩 |
| **移除连续残差头（仅用桶中心）** | $0.94$ | $0.95$ | **$0.78$** | **动作维度越高（9-DoF），有限桶量化误差越大，残差越关键** |
| **移除历史窗口（$h = 1$ 马尔可夫）** | **$0.65$** | $0.95$ | $0.88$ | 视觉驾驶加减速与长程模态承诺强依赖时间上下文 |
| **主干换为 MLP / LSTM** | $0.90 / 0.03$ | $0.00 / 0.03$ | $0.05 / 0.04$ | Transformer 自注意力远优于循环网络捕获多步交互历史 |

**训练与推理速度对比**：BeT 全模型仅 $10^4\text{--}10^6$ 参数，最大数据集在单张消费级桌面 GPU 上 **$< 1\text{ 小时}$** 训完（IBC 需约 **$14\text{ 小时}$**）；单回合在线推理耗时 **BeT 仅 $1.65\text{ 秒}$，而 IBC 高达 $17.70\text{ 秒}$**。

---

## 失效边界与工程代价

1. **单步平坦 $k$-means 无法扩展至高维动作块（Action Chunk）**：BeT 只对**单步动作** $a_t \in \mathbb{R}^{d_a}$ 做欧氏空间一次性硬聚类。当面对现代精细操作所需的“未来 16–100 步高维动作序列（维度高达数百维）”时，平坦 $k$-means 聚出的有限个中心过于粗糙且缺乏梯度可学性（在 [ACT / ALOHA](/papers/act-aloha/) 的真实双臂毫米级装配表上，单步 BeT 成功率几乎全为 $0\\%\text{--}4\\%$；这一瓶颈直接催生了引入分层残差向量量化的续作 [VQ-BeT](/papers/vq-bet/)）。
2. **视觉主干冻结且无目标/语言条件控制**：原版 BeT 使用冻结的 ImageNet ResNet-18 提取图像特征，看不清细小接触边缘；且模型是**无条件随机采样**所有人类流派——部署时无法按用户指令指定“这次只准走左边流派”，也缺乏判断“物块是否已彻底推入格内”的终止判据（论文披露 Block Push 主要败因是物块差几毫米进格时提前切换去推第二块）。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 与 [Ch13: 扩散策略](../guide/ch13-diffusion-policy.md) 中“离线多模态动作分布建模”的早期奠基节点。
- **前后演进脉络**：
  - **上游破局**：脱胎于离线强化学习 Decision Transformer，砍掉奖励标签改走纯无标签模仿，并以 $10\times$ 推理速度击败能量模型 [IBC](/papers/ibc/)；
  - **两条下游分化**：一条由同团队（NYU Lerrel Pinto 组）将平坦 $k$-means 升级为端到端可学的分层残差码本 + 动作块，推出 **[VQ-BeT](/papers/vq-bet/)**（同样单次前向，并补齐目标条件）；另一条则彻底放弃离散分桶，改用连续多步去噪或流匹配（[Diffusion Policy](/papers/diffusion-policy/)、[$\pi_0$](/papers/pi0/)、[SmolVLA](/papers/smolvla/)）或 CVAE 潜变量（[ACT / ALOHA](/papers/act-aloha/)）。

---

## 原文信息

```bibtex
@inproceedings{shafiullah2022behavior,
  title     = {Behavior Transformers: Cloning $k$ modes with one stone},
  author    = {Nur Muhammad Mahi Shafiullah and Zichen Jeff Cui and Ariuntuya Altanzaya and Lerrel Pinto},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2206.11251}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2206.11251](https://arxiv.org/abs/2206.11251)
- **开源代码与项目主页**：[https://mahis.life/bet](https://mahis.life/bet)
