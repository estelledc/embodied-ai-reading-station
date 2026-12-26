---
title: Behavior Generation with Latent Actions (VQ-BeT)
slug: vq-bet
topic: imitation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2403.03181'
venue: ICML
year: 2024
era: frontier
num: 63
generated_at: 2026-07-01T00:00:00.000Z
---

# VQ-BeT：分层残差向量量化潜动作码本与单步高速多模态行为生成

## 核心贡献（TL;DR）

Lee 等人（ICML 2024，arXiv:2403.03181）针对前作 [BeT](/papers/bet/) 中一次性平坦 $k$-means 聚类在高维连续动作块（Action Chunk）上遭遇维数灾难、表达粗糙且缺乏目标条件控制的问题，提出 **VQ-BeT（Vector-Quantized Behavior Transformer）**：
1. **分层残差向量量化（Residual VQ-VAE）潜动作分词器**：借鉴神经音频编解码器（[SoundStream](/papers/soundstream/)），在第一阶段用端到端可学习的**多层残差码本**将连续 $n$ 步动作块编码为“主码（粗流派）+ 残差次码（精细分支）”的层次化离散词元对，仅用 $2$ 层各 $C = 16$ 个码向量即可组合出 $16^2 = 256$ 种细粒度轨迹基元，彻底淘汰僵化的欧氏 $k$-means。
2. **单步前向推理匹敌甚至反超扩散策略，速度提升约 $5\times\text{--}25\times$**：第二阶段用因果 Transformer（minGPT）基于状态/图像观测与可选目标条件（Goal-Conditioned）联合预测分层离散码与连续动作微调残差，无需像 [Diffusion Policy](/papers/diffusion-policy/) 那样循环执行数十步迭代去噪，在跨越状态输入、视觉输入、无条件多模态生成与长程目标条件控制的 8 大仿真及真机基准上全面追平或超越扩散模型。

---

## 场景与核心痛点

模仿学习要在高维灵巧机械臂与移动导航上同时兼顾**多模态不坍缩、长视界动作分块（Action Chunking）平滑性、以及毫秒级实时控制频率**，当时两条主流路线各有硬伤：

1. **前作 [BeT](/papers/bet/) 的平坦 $k$-means 在高维动作块上彻底失灵**：为了抑制单步复合误差，现代策略普遍需要一次预测未来 $n$ 步动作序列 $a _ {t:t+n} \in \mathbb{R}^{n \times d_a}$（例如 9 自由度厨房机械臂取 $n = 5$ 步，展平后高达 **45 维连续空间**）。在 45 维欧氏空间做单层 $k = 64$ 聚类，不仅欧氏距离失去非线性动作流形的语义区分度，64 个孤立中心在指数膨胀的轨迹组合面前也极其稀疏，强行加大 $k$ 又会导致每个桶样本枯竭、分类头无法收敛。
2. **[Diffusion Policy](/papers/diffusion-policy/) 与 BESO 等扩散策略存在多步迭代推理税**：连续扩散模型虽能高保真拟合高维多峰动作块，但每次闭环决策必须在 GPU 上串行跑 10–100 步去噪网络前向，在算力受限的机载嵌入式端或高频灵巧控制中造成明显控制延迟。
3. **无条件克隆与目标条件（Goal-Conditioned）难以统一在同一轻量框架下**：工业部署既需要在无特定约束时保留全部合理路径（无条件多模态），又需要在给定目标位置或子任务图像序列时精准收敛到指定分支（条件多模态）。

---

## 方法拆解

VQ-BeT 采用严格解耦的**两阶段训练管线**：第一阶段仅在纯动作序列上训练分层残差 VQ-VAE 固化“潜动作词典”，第二阶段冻结码本与解码器，训练状态/目标条件 Transformer 预测“层次码编号 + 连续精修偏移”：

```text
【阶段一：离线训练分层残差 VQ-VAE 动作块分词器 (仅吃动作数据，不看图像/状态)】
 连续动作块 a_{t:t+n} ∈ R^{n × d_a} ──► 编码器 E_φ ──► 连续潜向量 z_0 = r_0 ∈ R^D
   ├─ 第 1 层主码本 {e_{1,1}..e_{1,C}}: 查最近邻 k_1 = argmin_c ||r_0 - e_{1,c}||_2 , 残差 r_1 = r_0 - e_{1,k_1}
   └─ 第 2 层精修码本 {e_{2,1}..e_{2,C}}: 查最近邻 k_2 = argmin_c ||r_1 - e_{2,c}||_2 , 量化和 ẑ = e_{1,k_1} + e_{2,k_2}
 量化潜向量 ẑ (+ 直通梯度 STE) ──► 解码器 D_ψ ──► 重建动作块 ã_{t:t+n}   (L1 重建 + 码本对齐 + β_commit 承诺损失)

【阶段二：冻结 E_φ / 码本 / D_ψ，训练条件因果 Transformer (minGPT)】
 观测历史 o_{t-h+1:t} (+ 可选目标 g) ──► minGPT 隐状态 h_t
   ├─ 分层分类头: 预测主码概率 p(k_1 | h_t) 与次码概率 p(k_2 | h_t) ──► 双层 Focal Loss
   └─ 连续偏移头: 预测细微残差 Δâ ∈ R^{n × d_a}                   ──► 针对真值码重建基准的 L1 偏移损失

【在线单步推理 (零去噪循环，~5x Faster than Diffusion Policy)】
 采样 k_1 ~ p(k_1), k_2 ~ p(k_2) ──► 查表求和 ẑ = e_{1,k_1} + e_{2,k_2} ──► 输出 â_{t:t+n} = D_ψ(ẑ) + Δâ
```

### 1. 阶段一：分层残差向量量化（Residual VQ-VAE）损失与直通梯度

切取长度为 $n$ 的真实示范动作块 $\mathbf{a} = a _ {t:t+n} \in \mathbb{R}^{n \times d_a}$，经多层感知机/卷积编码器 $E _ {\phi}$ 压缩为 $D$ 维连续潜向量 $z_0 = E _ {\phi}(\mathbf{a}) \in \mathbb{R}^{D}$。配置深度为 $N_q$ 层（原文默认取 $N_q = 2$ 层已足够覆盖绝大多数操作任务）、每层容量为 $C$（典型值 $C \in [8, 16]$）的分层码本 $\lbrace \mathbf{e} _ {i, c} \in \mathbb{R}^{D} \rbrace _ {i=1..N_q,  c=1..C}$。

令初始残差 $r_0 = z_0$，第 $i = 1, \dots, N_q$ 层依次对上一层未能表达的量化残差 $r _ {i-1}$ 做最近邻查表与剥离：

$$k_i = \arg\min _ {c \in \lbrace 1, \dots, C \rbrace} \big\Vert r _ {i - 1} - \mathbf{e} _ {i, c} \big\Vert _ {2}, \qquad r_i = r _ {i - 1} - \mathbf{e} _ {i, k_i}, \qquad \hat{z} = \sum _ {i = 1}^{N_q} \mathbf{e} _ {i, k_i}$$

由于 $\arg\min$ 离散查表导数为零，反向传播采用**直通梯度估计器（Straight-Through Estimator, STE）** $\hat{z} _ {\text{STE}} = z_0 + \operatorname{sg}(\hat{z} - z_0)$ 将解码器 $D _ {\psi}(\hat{z})$ 的重建梯度原样传回编码器 $E _ {\phi}$。阶段一完整训练损失包含 **L1 动作轨迹重建项**、**码本中心拉近项**（实现中常用指数滑动平均 EMA 更新代替以防码本坍缩）与权重为 $\beta _ {\text{commit}}$ 的**编码器承诺损失（Commitment Loss，防止潜向量 $z_0$ 无界膨胀频繁跳码）**：

$$\mathcal{L} _ {\text{RVQ}}(\phi, \psi, \mathbf{e}) = \big\Vert \mathbf{a} - D _ {\psi}(\hat{z}) \big\Vert _ {1} + \sum _ {i = 1}^{N_q} \Big( \big\Vert \operatorname{sg}(r _ {i - 1}) - \mathbf{e} _ {i, k_i} \big\Vert _ {2}^{2} + \beta _ {\text{commit}} \big\Vert r _ {i - 1} - \operatorname{sg}(\mathbf{e} _ {i, k_i}) \big\Vert _ {2}^{2} \Big)$$

**为什么必须两阶段分开训练？** 若让 RVQ 码本与下游策略 Transformer 同步从零联训，码本向量每一步都在剧烈漂移，下游分类头的类别语义标签相当于“每轮都在随机改名”，导致交叉熵震荡不收敛；先在纯动作流形上把词典练稳锁死，下游策略才能拥有平稳的离散分类靶标。

### 2. 阶段二：分层分类 Focal Loss + 连续偏移精修

冻结 $E _ {\phi}$、全部码本 $\mathbf{e}$ 与解码器 $D _ {\psi}$ 后，每一段训练样本 $(\mathbf{o} _ {t-h+1:t}, g, \mathbf{a})$ 均可确定性地转为真值分层离散标签 $(k_1^{\ast }, \dots, k _ {N_q}^{\ast })$ 与解码基准动作 $\tilde{\mathbf{a}} = D _ {\psi}\big(\sum _ {i=1}^{N_q} \mathbf{e} _ {i, k_i^{\ast }}\big)$。

因果 Transformer（minGPT，目标条件任务只需在观测窗口前拼接目标状态/目标图像词元 $g$）读取上下文输出隐状态 $\mathbf{h} _ t$，预测各层码本的分类分布 $\hat{p} _ {i}(c \mid \mathbf{h} _ t)$ 以及最终连续空间精修偏移量 $\Delta\hat{\mathbf{a}}$，最小化如下多任务损失：

$$\mathcal{L} _ {\text{VQ-BeT}}(\theta) = \sum _ {i = 1}^{N_q} \Big[ -\big(1 - \hat{p} _ {i}(k_i^{\ast } \mid \mathbf{h} _ t)\big)^{\gamma} \ln \hat{p} _ {i}(k_i^{\ast } \mid \mathbf{h} _ t) \Big] + \lambda _ {\text{off}}   \Big\Vert \mathbf{a} - \big( D _ {\psi}(\hat{z}^{\ast }) + \Delta\hat{\mathbf{a}} _ {(k_1^{\ast }, \dots, k _ {N_q}^{\ast })} \big) \Big\Vert _ {1}$$

### 3. 最小手算算例（两层残差量化如何用 $8$ 个向量击败平坦 $16$ 类聚类）

设二维潜空间 $D = 2$ 中连续动作块编码为 $z_0 = [1.15, -0.88]^{\top}$。配置 $N_q = 2$ 层残差码本，每层仅设 $C = 4$ 个向量（总存储仅 $4 + 4 = 8$ 个二维向量，但笛卡尔组合出 $4 \times 4 = 16$ 个精细网格点）：
- **第 1 层粗码本（跨度 $\pm 1.0$ 象限主方向）**：$\mathbf{e} _ {1,1} = [1, 1]^{\top}, \mathbf{e} _ {1,2} = [1, -1]^{\top}, \mathbf{e} _ {1,3} = [-1, 1]^{\top}, \mathbf{e} _ {1,4} = [-1, -1]^{\top}$。计算 $r_0 = z_0 = [1.15, -0.88]^{\top}$ 到四点距离，最近邻命中第四象限主码 **$k_1 = 2$**（$\mathbf{e} _ {1,2} = [1.00, -1.00]^{\top}$），剥离后的一阶残差为：

$$r_1 = z_0 - \mathbf{e} _ {1,2} = [1.15 - 1.00,  -0.88 - (-1.00)]^{\top} = \mathbf{[+0.15,  +0.12]^{\top}}$$

- **第 2 层精修码本（跨度 $\pm 0.15$ 局部微调）**：$\mathbf{e} _ {2,1} = [0.15, 0.15]^{\top}, \mathbf{e} _ {2,2} = [0.15, -0.15]^{\top}, \mathbf{e} _ {2,3} = [-0.15, 0.15]^{\top}, \mathbf{e} _ {2,4} = [-0.15, -0.15]^{\top}$。一阶残差 $r_1$ 最近邻命中次码 **$k_2 = 1$**（$\mathbf{e} _ {2,1} = [0.15, 0.15]^{\top}$），二阶残差仅剩 $r_2 = [0.00, -0.03]^{\top}$！
- **合成与对比**：两层叠加潜向量 $\hat{z} = \mathbf{e} _ {1,2} + \mathbf{e} _ {2,1} = \mathbf{[1.15, -0.85]^{\top}}$，量化误差范数从单层码本的 $\sqrt{0.15^2 + 0.12^2} = \mathbf{0.192}$ 骤降 $6.4$ 倍至 **$\mathbf{0.030}$**，最后剩 $0.03$ 的亚毫米尾差由线性偏移头 $\Delta\hat{\mathbf{a}}$ 一步抹平。更妙的是，策略分类头每次只需做两次轻量的 **4 选 1** Softmax（样本密度高、极易学准），彻底避开了平坦 $k$-means 直接做 **16 选 1（若 3 层 $C=16$ 则是 $16^3 = 4096$ 选 1！）** 时的稀疏欠拟合。

---

## 关键实验与消融

论文在 **无条件多模态生成（Table 2）**、**目标条件多步控制（Table 1）**、**图像输入操作（PushT / Kitchen Image）** 以及 **真机长程机械臂操作** 四大板块与 [BeT](/papers/bet/)、条件 BeT（C-BeT）、扩散模型 [Diffusion Policy](/papers/diffusion-policy/)（卷积版 DP-C 与 Transformer 版 DP-T）及条件分数扩散 BESO 进行了系统对决。

### 1. 无条件多模态行为生成定量对比（原文 Table 2，期望完成任务数，越高越好）

| 评测基准（最大满分） | MLP-BC (MSE) | [BeT](/papers/bet/) ($k$-means) | Diffusion Policy-C | Diffusion Policy-T | **VQ-BeT（本文）** |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Multimodal Ant 四向蚂蚁导航**（满分 $4.0$） | $0.01$ | $2.73$ | $3.12$ | $2.90$ | **$3.22$** |
| **UR3 BlockPush 双块多序推入**（满分 $2.0$） | $0.11$ | $1.59$ | $1.83$ | $1.82$ | **$1.84$** |
| **BlockPush 平面推块**（满分 $2.0$） | $0.01$ | $1.67$ | $0.47$ | **$1.93$** | $1.79$ |
| **Franka Kitchen (State & Image) / PushT (IoU)** | 显著落后 | 动作块粗糙掉点 | 强基线（推理慢） | 强基线（推理慢） | **全面超越 BeT，追平或夺冠** |

### 2. 目标条件任务（Table 1）、推理延迟与真机实测结论

- **目标条件与视觉条件优势**：在给定子目标序列的 **Conditional Franka Kitchen**（依次指定完成 4 项家电操作）与 **Conditional Multimodal Ant** 上，VQ-BeT 击败 C-BeT 与无分类器引导扩散（CFG-BESO）取得最高完成率；在图像输入的 PushT 与 Kitchen 以及真实机械臂多阶段抓放关门任务上，VQ-BeT 展现出远优于单层 $k$-means BeT 的接触平滑度。
- **推理速度碾压扩散策略（约 $5\times\text{--}25\times$ 加速）**：由于省去了 DDPM/DDIM 的数十步串行去噪循环，VQ-BeT 仅需 **1 次 minGPT 前向 + 1 次极轻量的 MLP 解码器查表**，单步动作块生成耗时比同平台 Diffusion Policy **快约 5 倍以上**（对比百步 DDPM 快达 25 倍量级），在无独立高端显卡的真机闭环控制中彻底消除了推理顿挫。
- **RVQ 层数与偏移头消融**：将残差层数从 $N_q = 1$（单层 VQ）增至 $N_q = 2$（双层残差 VQ）在 Kitchen 与 PushT 上带来显著跃升（继续加到 $N_q = 4$ 边际收益饱和且增加次级码预测难度）；去掉连续偏移头 $\Delta\hat{\mathbf{a}}$ 在精密对位阶段仍会损失末尾数个百分点成功率。

---

## 失效边界与工程代价

1. **严格两阶段离线解耦阻碍在线持续自演进**：必须先用全量动作集把 RVQ-VAE 训熟锁死，才能启动策略训练。如果在真机强化微调或新任务增量学习中出现了**超出原码本覆盖流形的新奇动作姿态**，冻结的解码器 $D _ {\psi}$ 会发生严重重建截断，必须解冻重训分词器并重刷下游策略头。
2. **码本超参敏感与利用率失衡风险**：虽然残差结构大幅降低了单层码本大小，但潜空间维度 $D$、块长 $n$、层数 $N_q$ 与 $\beta _ {\text{commit}}$ 仍需针对任务动作平滑度调节；在数据量极小（如仅 10–20 条真机轨迹）时，第一阶段自编码器可能过拟合噪声轨迹。
3. **超低维简单空间无额外红利**：在仅含 $(\Delta x, \Delta y)$ 二维平移且拥有海量示范的简单平面 `BlockPush` 上，三维以内空间本就不存在欧氏聚类维数灾难，连续扩散 DP-T（$1.93$）或条件 BESO 略微领先于离散量化版 VQ-BeT（$1.79$）。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 与 [Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)，代表“**离散潜动作词元化 + 单步自回归**”对抗“**连续扩散/流匹配多步积分**”的两大技术流派巅峰对决（另一条加速扩散的蒸馏路线见 [Consistency Policy](/papers/consistency-policy/)）。
- **跨模态与 VLA 动作分词思想桥梁**：VQ-BeT 把音频编解码器 [SoundStream](/papers/soundstream/) 的 Residual VQ 成功移植到机器人连续控制中，直接启发了后续大型视觉-语言-动作模型（如 FAST 频域/VQ 动作分词器、ユニ通用潜动作预训练 LAPA 等）用高压缩率层次化动作 Token 替代 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/) 中粗糙的逐维 256 桶均匀标量量化。

---

## 原文信息

```bibtex
@inproceedings{lee2024vqbet,
  title     = {Behavior Generation with Latent Actions},
  author    = {Seungjae Lee and Yibin Wang and Haritheja Etukuru and H. Jin Kim and Nur Muhammad Mahi Shafiullah and Lerrel Pinto},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2403.03181}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2403.03181](https://arxiv.org/abs/2403.03181)
- **开源代码与项目主页**：[https://sjlee.cc/vq-bet/](https://sjlee.cc/vq-bet/)
