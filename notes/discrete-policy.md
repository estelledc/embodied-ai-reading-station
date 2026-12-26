---
title: "Discrete Policy: Learning Disentangled Action Space for Multi-Task Robotic Manipulation"
slug: discrete-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2409.18707"
venue: ICRA
year: 2025
era: frontier
num: 195
generated_at: 2026-07-15
---

# Discrete Policy：基于 VQ-VAE 离散动作解耦与潜空间扩散的多任务操作策略

## 核心贡献（TL;DR）

**Discrete Policy**（Wu et al., ICRA 2025, `arXiv:2409.18707`）针对多任务机器人操作中**跨任务多峰轨迹在连续动作空间严重纠缠（Action Distribution Entanglement）**的痛点，提出两阶段“先离散解耦动作原语、再潜空间条件扩散采样”框架：第一阶段通过向量量化变分自编码器（VQ-VAE）将连续动作块映射为码本（Codebook）中的紧凑离散潜码序列，使不同任务中的共性技能（如抽拉、翻转、精密置入）在潜空间自然聚类分离；第二阶段冻结 VQ-VAE，在低维潜空间训练多视角视觉与语言条件扩散模型生成任务专属潜向量，并由条件解码器还原为精细连续控制指令。在真机单臂 Franka 5 任务（**84.0%**，领先 [Diffusion Policy](/papers/diffusion-policy/) **+26.0%**、领先 [OpenVLA](/papers/openvla/) **+15.0%**）、12 任务扩展（**66.3%** vs Diffusion Policy **33.8%**，优势拉大至 **+32.5%**）以及双臂 UR5 协作套件（**65.8%** vs **37.5%**）上全面刷新多任务成功率。

---

## 场景与核心痛点

单任务模仿学习只需拟合单一目标下的局部多峰轨迹（如左绕或右绕推同一个木块）；但一旦把同一套策略扩展到**同一张桌面上混训 5 到 12 个异构语言条件任务**（例如既要将网球精密塞入细圆筒 *PlaceTennis*，又要拉开抽屉 *OpenDrawer*、扶正倾倒马克杯 *UprightMug*、插吐司 *InsertToast* 或双臂协同扫纸装盒），直接在原始连续动作空间 $\mathbb{R}^{T _ {p} \times D _ {a}}$ 做行为克隆会撞上双重分布纠缠：

1. **跨任务与任务内多峰分布叠加**：多个任务共享高度相似的初始桌面视觉观测（机械臂停在桌面上方，桌上散落杯子、抽屉与积木），但后续动作块的运动学尺度、接触刚度与时域跨度截然不同。原始连续空间中，任务 A 的“下探抓取”与任务 B 的“水平推拉”、任务 C 的“腕部翻转”轨迹流形彼此交叉重叠。
2. **连续空间直接扩散随任务数增长急剧退化**：原版 [Diffusion Policy](/papers/diffusion-policy/) 在单任务上表现优异，但直接在原始高维连续动作块上联合去噪 12 个任务时，噪声预测网络既要从高斯白噪声中分辨“当前语言指令对应哪类宏观技能模式”，又要同时拟合毫米级连续电机轨迹。论文实验证实：当真机单臂任务数从 5 个（MT-5）扩展到 12 个（MT-12）时，标准 Diffusion Policy 的平均成功率从 `58.0%` 断崖跌至 **`33.8%`**，t-SNE 特征可视化呈现碎片化混叠；而 [BET](/papers/bet/) 等单步 $k$-means 聚类方案则因缺乏序列级抽象与潜空间生成能力，在双臂协作任务上仅得 **`21.7%`**。

---

## 方法拆解

Discrete Policy 将“识别并切换多任务技能模态”与“还原高维平滑连续轨迹”拆解进两个解耦阶段：先用 VQ-VAE 把纠缠的连续动作块流形压缩为结构清晰的离散动作词典，再把条件扩散过程整体搬进紧凑潜空间执行。

### 1. 两阶段训练与推理张量数据流

以单臂 7 自由度 Franka（或双臂 14 自由度 UR5）预测动作块长度 $T _ {p} = 16$（或 $32$）、潜空间序列长度 $M = 8$、码本容量 $K = 512$（论文消融覆盖 $256 \to 1024$）为例：

```text
【Stage 1：动作序列 VQ-VAE 离散化预训练（构建解耦技能码本 C = {e_1 ... e_K}）】
真实动作块 a: [B, T_p=16, D_a] (+ 本体状态 s_t)
  │
  ▼ 时序编码器 E(a, s_t)
连续潜特征序列 z_h: [B, M=8, d_z]
  │  逐 token 最近邻欧氏距离查表: k*_m = argmin_j || z_{h,m} - e_j ||_2
  ▼  直通梯度估计器 STE: z_q = z_h + sg(e_{k*} - z_h)
离散量化潜码 z_q: [B, M=8, d_z] ──► 条件解码器 D(z_q, s_t, l) ──► 重建连续动作块 â: [B, 16, D_a]

══════════════════════════════ 冻结 E、码本 C 与解码器 D ══════════════════════════════

【Stage 2：多模态条件潜空间扩散（Conditional Latent Diffusion）】
多视角相机 RGB O_t + 语言指令 l + 本体状态 s_t ──► 视觉-语言条件编码 cond: [B, D_c]
                                                                    │
潜空间高斯白噪声 z^N ~ N(0, I): [B, M=8, d_z] ──► DDIM 反向去噪网络 ε_θ(z^k, k, cond)
                                                                    │ (仅在紧凑潜空间迭代去噪!)
                                                                    ▼
生成连续潜向量 ẑ^0: [B, 8, d_z] ──► 码本最近邻吸附 Lookup(C) ──► ê: [B, 8, d_z]
                                                                    │
                                            拼接当前状态 s_t 与语言 l ▼
                                            冻结解码器 D(ê, s_t, l) ──► 下发执行动作块 â: [B, 16, D_a]
```

### 2. 核心数学公式：VQ-VAE 动作码本学习与潜空间条件扩散

**（1）第一阶段：带承诺损失的动作块向量量化（VQ-VAE）**

设码本包含 $K$ 个可学习原型向量 $\mathcal{C} = \lbrace \mathbf{e} _ {1}, \mathbf{e} _ {2}, \dots, \mathbf{e} _ {K} \rbrace \subset \mathbb{R}^{d _ {z}}$。编码器输出连续潜表示 $\mathbf{z} _ {h} = \mathcal{E}(\mathbf{a}, \mathbf{s} _ {t}) \in \mathbb{R}^{M \times d _ {z}}$ 后，第 $m$ 个潜位置（$1 \le m \le M$）独立吸附至欧氏距离最近的码本条目：

$$\mathbf{z} _ {q, m} = \mathbf{e} _ {k _ {m}^{\ast}}, \qquad k _ {m}^{\ast} = \arg\min _ {j \in \lbrace 1, \dots, K \rbrace} \Vert \mathbf{z} _ {h, m} - \mathbf{e} _ {j} \Vert _ {2}$$

由于 $\arg\min$ 不可导，反向传播采用**直通梯度估计器（Straight-Through Estimator, STE）**令 $\mathbf{z} _ {q} = \mathbf{z} _ {h} + \text{sg}(\mathbf{e} - \mathbf{z} _ {h})$（前向取离散码值 $\mathbf{e}$，反向将解码器梯度 $\nabla _ {\mathbf{z} _ {q}} \mathcal{L} _ {\text{rec}}$ 原封不动拷给编码器输出 $\mathbf{z} _ {h}$）。第一阶段联合总损失由**动作重建项、码本字典更新项与编码器承诺项（Commitment Loss，原文取权重 $\beta = 1.0$）**三部分组成：

$$\mathcal{L} _ {\text{VQ-VAE}} = \Vert \mathbf{a} - \mathcal{D}(\mathbf{z} _ {q}, \mathbf{s} _ {t}, l) \Vert _ {2}^{2} + \Vert \text{sg}(\mathbf{z} _ {h}) - \mathbf{e} \Vert _ {2}^{2} + \beta \Vert \mathbf{z} _ {h} - \text{sg}(\mathbf{e}) \Vert _ {2}^{2}$$

其中第二项仅更新码本向量 $\mathbf{e}$ 使其向编码器聚类中心靠拢；第三项仅约束编码器 $\mathcal{E}$ 不要在码本条目间剧烈游走发散。特别注意**解码器 $\mathcal{D}(\mathbf{z} _ {q}, \mathbf{s} _ {t}, l)$ 显式接收本体状态 $\mathbf{s} _ {t}$ 与指令条件 $l$**：这意味着离散码 $\mathbf{e} _ {k^{\ast}}$ 只需编码高内聚的**宏观技能结构（如“竖直旋拧扶正”或“水平抽拉”）**，具体的目标物位姿微调由条件解码器连续补偿，既解耦了多任务模态，又规避了纯离散分桶的量化阶梯误差。

**（2）第二阶段：潜空间条件 DDIM 去噪生成**

冻结第一阶段全部参数后，将示教动作块编码为目标潜向量 $\mathbf{z}^{0} = \mathcal{E}(\mathbf{a}, \mathbf{s} _ {t})$，按扩散步 $k \in \lbrace 1, \dots, N _ {\text{diff}} \rbrace$ 注入高斯噪声得 $\mathbf{z}^{k} = \sqrt{\bar{\alpha} _ {k}} \mathbf{z}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}$。条件潜扩散网络 $\boldsymbol{\epsilon} _ {\theta}$ 在给定多视角图像、本体状态与语言指令特征 $\mathbf{c} _ {t} = \text{Enc}(\mathbf{O} _ {t}, \mathbf{s} _ {t}, l)$ 下优化标准噪声预测损失：

$$\mathcal{L} _ {\text{Diffusion}}(\theta) = \mathbb{E} _ {k, \mathbf{z}^{0}, \boldsymbol{\epsilon}} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{z}^{k}, k, \mathbf{c} _ {t}\right) \Big\Vert _ {2}^{2}$$

推理时利用 DDIM 快速去噪得到连续潜估计 $\hat{\mathbf{z}}^{0}$，再执行一次码本最近邻吸附 $\hat{\mathbf{e}} _ {m} = \arg\min _ {\mathbf{e} _ {j} \in \mathcal{C}} \Vert \hat{\mathbf{z}} _ {m}^{0} - \mathbf{e} _ {j} \Vert _ {2}$，送入解码器 $\mathcal{D}$ 输出最终连续动作序列 $\hat{\mathbf{a}}$。

### 3. 最小手算算例：码本最近邻吸附如何滤除潜空间扩散残余误差

假设在二维简化潜空间（$d _ {z} = 2$）中，VQ-VAE 已经在多任务数据上学出两个分离良好的技能码字：
- 码字 $\mathbf{e} _ {12} = (-1.0, +1.0)$ 对应“拉开抽屉”原语；
- 码字 $\mathbf{e} _ {27} = (+1.0, -1.0)$ 对应“扶正杯子”原语。

在多任务推理时，即使第二阶段潜空间 DDIM 在有限采样步下存在轻微去噪残差或跨任务干扰，生成的连续潜向量偏离到了 $\hat{\mathbf{z}}^{0} = (-0.65, +0.55)$：
1. 若在连续空间直接解码该带偏向量，误差会线性传递为末端轨迹的姿态漂移；
2. 经过码本欧氏距离查表：
   - 到 $\mathbf{e} _ {12}$ 距离：$\Vert (-0.65, 0.55) - (-1.0, 1.0) \Vert _ {2} = \sqrt{0.35^{2} + (-0.45)^{2}} = \sqrt{0.325} \approx \mathbf{0.570}$；
   - 到 $\mathbf{e} _ {27}$ 距离：$\Vert (-0.65, 0.55) - (1.0, -1.0) \Vert _ {2} = \sqrt{(-1.65)^{2} + 1.55^{2}} = \sqrt{5.125} \approx \mathbf{2.264}$。
3. Voronoi 胞腔吸附机制将带噪的 $\hat{\mathbf{z}}^{0}$ **零误差重置回纯净原型 $\mathbf{e} _ {12} = (-1.0, +1.0)$**！只要潜扩散的预测误差半径小于码字间距的一半（$\frac{1}{2}\Vert \mathbf{e} _ {12} - \mathbf{e} _ {27} \Vert _ {2} = \sqrt{2} \approx 1.414$），量化瓶颈就能充当天然的**非线性去噪投影仪**，彻底阻断跨任务轨迹混叠。

---

## 关键实验与消融

论文在仿真（MetaWorld、BiDexHands 共 23+ 任务）及两套真实机器人硬件平台（单臂 Franka 7-DoF 与双臂 UR5 14-DoF）上与单任务/多任务扩散基线及大规模预训练 VLA 进行了系统对比。

### 1. 单臂 Franka 真机多任务评测：从 MT-5 扩展至 MT-12（原文主实验表）

**MT-5** 包含 5 个异构操作任务，**MT-12** 在此基础上新增 *CloseDrawer、PlaceCan、ArrangeFlower、CloseMicrowave、InsertToast、StoreToyCar、DisposePaper* 共 12 个短中长程混合任务联合训练同一权重：

| 方法 | PlaceTennis | OpenDrawer | OpenBox | StackBlock | UprightMug | **MT-5 平均** | **MT-12 平均（12 任务）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **[Octo](/papers/octo/)（OXE 预训练微调）** | — | — | — | — | — | 43.0% | — |
| **[Diffusion Policy](/papers/diffusion-policy/)** | — | — | — | — | — | 58.0% | 33.8% |
| **MT-ACT（多任务 [ACT](/papers/act-aloha/)）** | — | — | — | — | — | 59.0% | — |
| **[OpenVLA](/papers/openvla/)（7B 预训练微调）** | — | — | — | — | — | 69.0% | — |
| **Discrete Policy（本文）** | **85.0%** | **90.0%** | **100.0%** | **75.0%** | **70.0%** | **84.0%** | **66.3%** |

核心实验洞察：
1. **无需海量跨机体预训练即反超 7B OpenVLA**：仅靠目标任务示教训练，Discrete Policy 在 MT-5 上达到 **84.0%**，领先微调后的 7B OpenVLA **+15.0 个百分点**、领先 Octo **+41.0 个百分点**。
2. **任务规模越大，解耦优势越悬殊**：当联合训练任务数从 5 个翻倍至 12 个时，原始连续空间 Diffusion Policy 跌至 `33.8%`，而 Discrete Policy 维持在 **`66.3%`**，领先幅度从 `+26.0%` 进一步扩大到 **`+32.5%`**。论文 t-SNE 潜空间可视化证实，不同任务中的相似物理技能（如 *OpenDrawer* 与 *OpenBox* 的勾拉阶段）在码本空间内形成了边界分明的紧致簇，而标准 Diffusion Policy 的隐层特征混作一团。

### 2. 双臂 UR5 协同操作评测（6 项双臂任务）

在高维 14 自由度双臂时空协同场景下，Discrete Policy 平均成功率达 **65.8%**（其中 *TennisBallPack* `70%`、*BreadTransfer* `55%`、*StackBlock* `30%`、*BreadDrawer* `85%`、*SweepPaper-1* `85%`、*SweepPaper-2* `75%`），大幅击败多任务 **MT-ACT（55.0%）**、**Diffusion Policy（37.5%）** 与 **[BET](/papers/bet/)（21.7%）**。消融实验同时表明：适当增大码本容量（$K$ 从 256 增至 512/1024）与动作块视野（$T _ {p} = 16 \to 32$）可显著改善多任务可分性，但码本过大而示教不足时会出现未激活死码（Dead Codes），收益趋于饱和。

---

## 失效边界与工程代价

1. **量化瓶颈与码本坍缩（Codebook Collapse）的超参敏感性**：离散码本容量 $K$ 与潜序列长度 $M$ 构成了有损信息瓶颈。若 $K$ 过小，精细几何差异被强行压入同一码字，尽管条件解码器能做局部状态补偿，在双臂毫米级精密堆叠任务（如双臂 UR5 *StackBlock* 仅 **30.0%**）上仍会出现对位精度不足；若 $K$ 过大且缺乏 EMA 码本重置或正交正则，部分码字利用率归零，退化回高维稀疏拟合难题。
2. **两阶段解耦的误差天花板锁死**：第二阶段训练潜扩散时 VQ-VAE 完全冻结。一旦第一阶段动作自编码器在罕见接触姿态上存在重建偏差，后续潜扩散策略哪怕 100% 选对真实码字，最终下发给电机的轨迹也无法突破第一阶段解码器 $\mathcal{D}$ 的重建精度上限。
3. **仅解耦动作流形，不具备开放世界语义与长程任务规划能力**：Discrete Policy 解决的是已知技能集合在动作输出端的分布纠缠，本身不包含大规模图文预训练主干；面对训练分布之外的新物体类别、复杂空间指代或跨阶段视觉状态歧义（需结合 VLM 或历史轨迹记忆），仍受限于封闭示教集的视觉表征。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇归属 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 动作表征扩展支线，同时紧密衔接 [Ch14: 模仿学习](../guide/ch14-imitation-learning.md) 中的离散动作量化家族（[BET](/papers/bet/) → [VQ-BeT](/papers/vq-bet/)）。
- **与邻近动作离散化路线的机制辨析**：
  - **对比 [VQ-BeT](/papers/vq-bet/)**：VQ-BeT 用残差向量量化（RVQ）离散动作后，用确定性 Transformer 直接做单步码本分类 + 残差偏移回归；Discrete Policy 则在 VQ-VAE 潜空间之上叠加了**多步条件扩散（Latent Diffusion）**，兼顾多任务技能解耦与复杂多峰条件采样；
  - **对比 [$\pi _ {0}$-FAST](/papers/pi0-fast/) 与 [Discrete Diffusion VLA](/papers/discrete-diffusion-vla/)**：$\pi _ {0}$-FAST 无需训练神经网络编码器，直接用数学无损可逆的 DCT 频域变换 + BPE 将连续动作块压成自回归语言词元；Discrete Policy 则是通过数据驱动的 VQ-VAE 学习跨任务共享的非线性技能潜码；
  - **对比 [SDP](/papers/primitive-skill-diffusion-policy/)**：SDP 人工预定义 8 个自然语言可解释的基础动作原语（如 `move up`、`close gripper`）并用路由器显式选择；Discrete Policy 的码本条目则完全从连续示教轨迹中无监督聚类涌现。

### 原文与开源链接

- **arXiv**：[2409.18707](https://arxiv.org/abs/2409.18707)（ICRA 2025）
- **项目主页**：[discretepolicy.github.io](https://discretepolicy.github.io)

```bibtex
@inproceedings{wu2025discretepolicy,
  title     = {Discrete Policy: Learning Disentangled Action Space for Multi-Task Robotic Manipulation},
  author    = {Wu, Kun and Zhu, Yichen and Li, Jinming and Wen, Junjie and Liu, Ning and Xu, Zhiyuan and Qiu, Qinru and Tang, Jian},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025}
}
```
