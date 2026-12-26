---
title: "Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation"
slug: consistency-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/consistency-policy/paper.md
venue: RSS
year: 2024
era: classic
num: 40
generated_at: 2026-06-25
---

# Consistency Policy：基于局部一致性轨迹蒸馏的单步实时视觉运动策略

## 核心贡献（TL;DR）

**Consistency Policy（CP）**（Prasad et al., RSS 2024）针对 [Diffusion Policy](/papers/diffusion-policy/) 多步串行去噪在边缘端算力受限平台上的实时性瓶颈，首次将**一致性轨迹蒸馏（Consistency Trajectory Model, CTM）**引入高维视觉运动模仿学习。通过先训练确定性概率流常微分方程（PFODE）的 EDM 教师网络，再利用局部一致性损失（CTM-local）加去噪得分匹配（DSM）锚定监督，蒸馏出能从任意噪声时刻 $t$ 直接跳至任意目标时刻 $s$ 的学生网络 $\mathbf{g} _ {\theta}(\mathbf{x} _ {t}, t, s; \mathbf{o})$。部署时仅需 **1 步**（或高精度 **3 步链式打磨**）网络评估，在仿真与机载笔记本 RTX 3070 Ti 真机上实现 **9–13 倍推理加速**（单次总延迟从 `192 ms` 降至 **`21 ms`**），同时保持与 100 步 DDPM 持平的任务成功率。

---

## 场景与核心痛点

原版 [Diffusion Policy](/papers/diffusion-policy/) 训练时可以一步并行加噪，但推理时必须从高斯白噪声开始一步步串行去噪。在机载算力吃紧的移动机械臂（如论文中的移动底盘 + Kinova Gen3 7-DoF 机械臂，仅配备单块 8GB 显存的笔记本 RTX 3070 Ti GPU，还要同时跑 SLAM 与相机驱动）或动态追踪任务（$\ge 30\text{ Hz}$）中，串行迭代直接卡死闭环控制：

1. **原始 DDPM 延迟灾难与强砍 DDIM 步数的精度雪崩**：在笔记本 RTX 3070 Ti 上跑满 100 步 DDPM 需约 $1.5\text{ s}$，机械臂呈卡顿盲走状态；即便换用 15 步 DDIM，单次策略推理仍需 **`192–198 ms`**（不足 $5\text{ Hz}$）。若试图把 DDIM 采样步数继续强砍至 9 次函数求值（NFE = 9），在精密装配任务 Robomimic **Tool Hang** 上成功率会从 DDPM 的 **`0.79`** 断崖暴跌至 **`0.14`**（原文 Table I），原因是弯曲 PFODE 轨线在大步长欧拉/线性跳步下产生了严重的截断误差。
2. **并行采样与无教师一致性训练（Consistency Training）水土不服**：Picard 并行迭代法（如 ParaDiGMS）虽能换取 $1.6\text{--}3.7\times$ 加速，但需成倍复制中间激活张量，8GB 机载显存直接爆满；而试图跳过教师网络、直接用蒙特卡洛单样本估计得分函数的无教师方案（CT Policy），在高维视觉条件动作空间上方差过大——原文 Table X 实测其在 Robomimic Square 上成功率仅 **`0.55`**（远低于蒸馏方案的 **`0.92`**）。

---

## 方法拆解

Consistency Policy 的核心思想是利用确定性 PFODE 轨线的**自一致性（Self-Consistency）**：既然从纯噪声起点 $\mathbf{x} _ {T}$ 到干净专家动作块 $\mathbf{x} _ {0} \in \mathbb{R}^{T _ {p} \times D _ {a}}$（典型 $T _ {p} = 16, D _ {a} = 10$，共 $D = 160$ 维）躺在同一条确定性积分轨线上，那么轨线上任意两个中间时刻的状态 $\mathbf{x} _ {t}$ 与 $\mathbf{x} _ {u}$ 沿轨线流向终点 $0$ 时，**必须映射到同一个干净动作 $\mathbf{x} _ {0}$**。

### 1. 训练与推理全链路张量架构

```text
【阶段一：训练确定性 EDM 教师 s_φ】
示教观测 o (冻结编码器后供学生复用) + 加噪动作 x_t: [B, 16, D_a]
  └──► 1D 时序卷积 UNet + FiLM(o, t) ──► 最小化 Pseudo-Huber DSM 损失 L_DSM ──► 教师 s_φ(x_t, t; o)

【阶段二：CTM-local 双路径一致性蒸馏学生 g_θ (热启动自 s_φ，终点 s 的新增 FiLM 层零初始化)】
在 EDM 离散时间网格 (ρ = 7) 上采样 0 <= s < u < t <= T，且令局部相邻 u = t - 1:
  x_t: [B, 16, D_a] ─── 蓝色主路径 (回传梯度!) ───► g_θ(x_t, t, s; o) = x_s^(t) ──► sg(g_θ^drop(x_s^(t), s, 0; o)) = x̂_0^(t)
   │                                                                                                                  │
   │ EDM 教师 Heun 二阶积分走 1 小步 (t → u = t-1, 无梯度)                                              Pseudo-Huber 距离 d(·,·)
   ▼                                                                                                                  │
  x_u: [B, 16, D_a] ─── 橙色参考路径 (stopgrad) ──► sg(g_θ(x_u, u, s; o)) = x_s^(u) ─► sg(g_θ^drop(x_s^(u), s, 0; o)) = x̂_0^(u)
  (注：后半段 s → 0 映射强制开启 dropout = 0.2 打破“过度一致性”梯度消失；外加 β·L_DSM 锚定真实专家动作 x_0)

【阶段三：机载极速推理（完全丢弃教师 s_φ）】
  ├─ 1-Step 极速模式 (NFE=1, P5000 1ms / 3070Ti 总计 21ms): 采低方差噪声 z ~ N(0, I) ──► x̂_0 = g_θ(z, T, 0; o)
  └─ 3-Step 链式打磨 (NFE=3, P5000 2ms): z ─g_θ─► x̂_0 ─确定性加噪至 t_{2N/3}─► g_θ ─加噪至 t_{N/3}─► g_θ ──► 精炼动作 x̂_0''
```

### 2. 核心数学公式：EDM 教师、CTM-local 损失与设计机关

**（1）概率流 ODE 与 Pseudo-Huber DSM 教师训练（原文 Section III-B, Eq. 1–4）**

原版 DDPM 是每步注入随机布朗噪声的随机微分方程（SDE），无法定义唯一终点轨线；CP 改用 Karras et al. 的 **EDM** 框架建模等价的确定性概率流 ODE（当漂移项取 $\boldsymbol{\mu}(\mathbf{x} _ {t}, t) = \mathbf{0}, \sigma(t) = \sqrt{2t}$ 时，满足 $\mathrm{d}\mathbf{x} _ {t} / \mathrm{d}t = (\mathbf{x} _ {t} - \mathbf{s} _ {\phi}(\mathbf{x} _ {t}, t; \mathbf{o})) / t$）：

$$\mathrm{d}\mathbf{x} _ {t} = \left[ \boldsymbol{\mu}(\mathbf{x} _ {t}, t) - \frac{1}{2} \sigma(t)^{2} \nabla _ {\mathbf{x} _ {t}} \log p _ {t}(\mathbf{x} _ {t} \mid \mathbf{o}) \right] \mathrm{d}t$$

教师网络 $\mathbf{s} _ {\phi}(\mathbf{x} _ {t}, t; \mathbf{o})$ 通过去噪得分匹配（DSM）直接预测干净动作 $\mathbf{x} _ {0}$，并采用**伪 Huber 距离（Pseudo-Huber Metric）**替代标准 L2 范数，抑制人类遥操作离群样本（Outliers）在蒸馏早期产生的爆炸梯度（其中常数 $c = 0.00054\sqrt{D}$，$D = T _ {p} \times D _ {a}$）：

$$\mathcal{L} _ {\text{DSM}}(\phi) = \mathbb{E} _ {t, \mathbf{x} _ {0}, \mathbf{x} _ {t} \mid \mathbf{x} _ {0}} \Big[ d\left(\mathbf{x} _ {0}, \mathbf{s} _ {\phi}(\mathbf{x} _ {t}, t; \mathbf{o})\right) \Big], \qquad d(\mathbf{x}, \mathbf{y}) = \sqrt{\Vert \mathbf{x} - \mathbf{y} \Vert _ {2}^{2} + c^{2}} - c$$

**（2）学生网络初始化与 CTM-local 双路径目标（原文 Eq. 5–8）**

学生网络 $\mathbf{g} _ {\theta}(\mathbf{x} _ {t}, t, s; \mathbf{o})$ 复用与教师完全相同的 1D Conv UNet 架构与**冻结的视觉编码器**，仅在 FiLM 条件层额外接收目标时间 $s$ 的正弦位置嵌入。训练前用教师权重 $\phi$ 热启动 $\theta$，并将处理 $s$ 的新增 FiLM 线性层**零初始化**（确保第 0 步完全保留教师去噪能力而不被随机权重搅乱）。

采样离散网格索引使 $0 \le s < u < t \le T$ 且限定局部单步 **$u = t - 1$（CTM-local）**，由教师用二阶 Heun 求解器精确积分一步得 $\mathbf{x} _ {u}$。记两条跨步预测分别为 $\mathbf{x} _ {s}^{(t)} = \mathbf{g} _ {\theta}(\mathbf{x} _ {t}, t, s; \mathbf{o})$（唯一保留梯度的分支）与 $\mathbf{x} _ {s}^{(u)} = \text{sg}\big(\mathbf{g} _ {\theta}(\mathbf{x} _ {u}, u, s; \mathbf{o})\big)$（`sg` 为 `stopgrad` 截断梯度），将两者再经 `stopgrad` 学生映射回完全干净的动作空间 $0$ 进行比对，并与绝对监督 $\mathcal{L} _ {\text{DSM}}(\theta)$ 加权组合：

$$\mathcal{L} _ {\text{CTM}}(\theta) = d\left( \mathbf{g} _ {\bar{\theta}}\big(\mathbf{x} _ {s}^{(t)}, s, 0; \mathbf{o}\big),   \mathbf{g} _ {\bar{\theta}}\big(\mathbf{x} _ {s}^{(u)}, s, 0; \mathbf{o}\big) \right), \qquad \mathcal{L} _ {\text{CP}}(\theta) = \alpha \mathcal{L} _ {\text{CTM}}(\theta) + \beta \mathcal{L} _ {\text{DSM}}(\theta)$$

其中 $\bar{\theta} = \text{sg}(\theta)$。这套公式藏着三个决定成败的工程机关：
1. **为什么是 CTM-local（$u = t - 1$，任意 $s$）**：原版 Consistency Distillation 固定 $s = 0$，缺乏中间时刻轨迹约束（Square `0.88`）；原版 CTM 允许 $t - u$ 跨任意多步，每次迭代教师都要串行跑多步 Heun 积分，导致训练慢 **40%**（Square `0.91`）。限定 $u = t - 1$ 让教师每步只跑 1 次积分，而保留任意 $s < u$ 依然强迫学生学会跨任意大步跳跃，训练最快且成功率最高（**`0.92`**）。
2. **为什么 $s \to 0$ 段必须开启 `dropout = 0.2`**：由于学生热启动自强教师，$\mathbf{g} _ {\bar{\theta}}(\cdot, s, 0; \mathbf{o})$ 本身具备极强的单步去噪纠错力——原文实测哪怕中间预测差值 $d(\mathbf{x} _ {s}^{(t)}, \mathbf{x} _ {s}^{(u)})$ 很大，被确定性的 $s \to 0$ 映射拉回原点后差距也会缩小**两个数量级以上**，导致 $\mathcal{L} _ {\text{CTM}} \approx 0$ 梯度消失！在 $s \to 0$ 阶段开启 `dropout = 0.2` 引入随机神经元掩码，打破了这种“过度自洽”，使 Square 成功率从 `0.86` 恢复至 **`0.92`**（Table IX）。
3. **低方差球心初始采样 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$**：图像生成（如 CIFAR-10 $3072$ 维）因高维测度集中效应必须从高方差球壳 $\mathcal{N}(\mathbf{0}, T^{2}\mathbf{I})$ 起步；但机器人动作块仅 $160$ 维左右，原点球心附近仍有充足训练密度支持，且紧贴专家无条件高概率中心能防止分布外漂移（3-step Square 从 `0.91` 提升至 **`0.96`**）。

### 3. 最小手算算例：EDM $\rho = 7$ 离散网格 Chaining 切分点与机载延迟账本

3 步链式推理（Chaining）通过“先一步直跳 $\hat{\mathbf{x}} _ {0}$，再确定性回加噪声至 $t _ {1}$ 去噪、回加至 $t _ {2}$ 去噪”来精修高精度插接细节。为什么原文坚持按 **EDM 离散索引网格的 $2/3$ 与 $1/3$ 处**选 $(t _ {1}, t _ {2})$，而不在连续时间 $[0, T]$ 上三等分？用 Karras 网格公式手算即可一目了然：

$$\sigma _ {i} = \left( \sigma _ {\min}^{1/\rho} + \frac{i}{N - 1}\left( \sigma _ {\max}^{1/\rho} - \sigma _ {\min}^{1/\rho} \right) \right)^{\rho}$$

取典型参数 $\sigma _ {\min} = 0.002, \sigma _ {\max} = 80, \rho = 7$（则 $\sigma _ {\min}^{1/7} \approx 0.411, \sigma _ {\max}^{1/7} \approx 1.871$）：
- **若在连续时间 $[0, 80]$ 上等分 $2/3$ 与 $1/3$**：返工噪声高达 $t _ {1} = 53.3, t _ {2} = 26.7$——噪声方差太大，直接把第一步已经对准的插头孔位彻底冲毁重来（Tool Hang 成功率仅 `0.72`）；
- **按离散网格索引比例 $u _ {1} = 2/3, u _ {2} = 1/3$ 切分**（注意 $i=0$ 对应 $\sigma _ {\min}$，$i=N-1$ 对应 $\sigma _ {\max}$）：
  - $t _ {1} = \big(0.411 + \frac{2}{3}(1.871 - 0.411)\big)^{7} = (1.384)^{7} \approx \mathbf{9.73}$；
  - $t _ {2} = \big(0.411 + \frac{1}{3}(1.871 - 0.411)\big)^{7} = (0.898)^{7} \approx \mathbf{0.47}$！
- $\rho = 7$ 的幂律天然把两次打磨精准锚定在中低噪声段（$9.73$ 修轨迹姿态、$0.47$ 修毫米级末端对齐），使高精密 Tool Hang 成功率跃升至 **`0.77`**（Table VII）。

**机载 3070 Ti 延迟阿姆达尔定律（Amdahl's Law）核算（Table XI）**：单帧总耗时 $=$ 共享 ResNet-18 视觉编码（固定 $6.0\text{ ms}$）$+$ 去噪策略耗时。15 步 DDIM 策略耗时 $179.0\text{ ms}$（总计 $192\text{ ms}$，含前后处理）；1 步 CP 将策略网络压至 **$13.5\text{ ms}$**（策略端加速 **$13.3\times$**），加上固定的 $6.0\text{ ms}$ 图像编码与预处理，端到端总延迟为 **$21\text{ ms}$（约 $47.6\text{ Hz}$，整机加速 $9.1\times$）**。

---

## 关键实验与消融

### 1. 仿真主基准与推理耗时对比（核对自原文 Table I, II, III）

Robomimic 四项为图像输入策略，Push-T（目标面积覆盖率）与 Franka Kitchen（`p4` 为连续完成 4 项家务比例）为状态输入策略，每项 200 次在线评测；注：表中基线 DDPM（原 100 步）与 DDIM（原 15 步）的 NFE 已按 ParaDiGMS 乐观并行加速折算为 27 与 9，而 Table III 实测延迟在单张 NVIDIA P5000 上对比原始串行步数：

| 策略模型 | 等效 NFE | Lift | Can | Square | Tool Hang | Push-T | Kitchen (p4) | P5000 推理耗时 (Table III) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DDPM（Diffusion Policy）** | 27 (原 100) | **1.00** | 0.97 | 0.93 | **0.79** | **0.87** | **0.98** | 110 ms (100 NFE) |
| **DDIM** | 9 (原 15) | **1.00** | 0.82 | 0.85 | 0.14 | 0.78 | 0.93 | 11 ms (15 NFE) |
| **Consistency Policy（1-step）** | **1** | **1.00** | **0.98** | 0.92 | 0.70 | 0.82 | 0.93 | **1 ms** (1 NFE) |
| **Consistency Policy（3-step）** | **3** | **1.00** | 0.95 | **0.96** | 0.77 | 0.84 | 0.94 | **2 ms** (3 NFE) |

核心发现：在极度考验精密接触的 **Tool Hang** 上，9 NFE 的 DDIM 彻底崩盘（`0.14`），而 **1 步 CP 即达 `0.70`**，**3 步 CP 仅耗时 `2 ms` 即恢复至 `0.77`**（并在 Square 上以 **`0.96`** 反超 100 步 DDPM 的 `0.93`）。

### 2. 真机笔记本 RTX 3070 Ti（8GB VRAM）实验（原文 Table IV）

在 Kinova Gen3 7-DoF 机械臂（含固定基座与移动底盘 13D 全身控制）三个长程真机任务上对标 15 步 DDIM：
- **Trash Clean Up**（捡垃圾入桶并合盖）：成功率 **0.80 vs 0.80** 打平，机载推理延迟从 `192 ms` 降至 **`21 ms`**；
- **Plug Insertion**（抓电源适配器对准插孔完全插入，强接触精密任务）：成功率 **0.70 vs 0.60** 反超，延迟从 `198 ms` 降至 **`22 ms`**（高频闭环反馈更快修正插接微偏）；
- **Microwave（移动底盘导航 + 开门 + 取西兰花放入 + 关门按键）**：CP `0.40` 略低于 DDIM `0.50`（因两阶段蒸馏训练耗时过长，受实验窗口限制未训至完全收敛）。

此外，Table VIII 教师质量鲁棒性消融显示：即便把 Square 上的教师成功率从 `0.92` 劣化至 `0.88`，由于 $\beta \mathcal{L} _ {\text{DSM}}$ 直接从真实示教数据提供无偏监督兜底，蒸馏出的 1 步学生依然能保持 **`0.92`** 的成功率。

---

## 失效边界与工程代价

1. **确定性 PFODE 蒸馏导致多峰随机性退化（Mode Dropping）**：原版 DDPM 的多峰表达力很大程度来自反向 SDE 每步注入的随机朗之万噪声；而一致性蒸馏必须建立在确定性 PFODE 之上，导致 EDM 教师与 CP 学生在对称双峰任务（如 Push-T）上表现出明显的**单侧路径偏好**（倾向固定从同一侧推块，丢失了左右等概率探索的多样性）。
2. **两阶段训练算力翻倍与自引用收敛抖动**：部署期省下的 90% 推理耗时是用训练期的重算力换来的——必须先训收敛 EDM 教师，再训学生；且每步学生迭代需调用 1 次二阶 Heun 教师前向 + 4 次学生网络前向（$\mathbf{x} _ {s}^{(t)}, \mathbf{x} _ {s}^{(u)}$ 及两次 $s \to 0$ 映射），总训练时长是标准 Diffusion Policy 的 $3\text{--}5$ 倍，且自引用目标比纯噪声回归更容易出现训练曲线震荡。
3. **视觉骨干固定耗时封顶整机加速比**：学生冻结复用教师的视觉编码器，一旦策略去噪耗时被压到 $1\text{--}13\text{ ms}$，前端多视角高分辨率图像编码（或更大规模 VLM 主干）就成了无法被一致性蒸馏压缩的固定常数项。
4. **超长时序多阶段略逊多步迭代修正**：在 Franka Kitchen `p4`（`0.94` vs DDPM `0.98`）与移动操作 Microwave 上，单步/三步映射缺少 100 步迭代过程中的渐进轨迹纠偏机会；且 $s \to 0$ 段的 `dropout = 0.2` 属于缺乏严格理论闭式指导的经验稳定技巧，迁移新骨干时需重新标定。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 中**采样效率加速分支**的代表作（第 5 节提及的一步蒸馏路线）。
- **技术坐标对比**：
  - **上游理论源头**：将图像生成领域的 EDM（Karras et al., NeurIPS 2022）、Consistency Models（Song et al., ICML 2023）与 CTM（Kim et al., ICLR 2024）针对低维机器人动作流形做了 CTM-local 与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 球心采样改造；
  - **横向加速路线竞合**：与 [FlowPolicy](/papers/flow-policy/)（基于直线速度场的一致性流匹配，在 3D 点云任务上一步出动作）、[TUDP](/papers/time-unified-diffusion-policy/)（无需教师蒸馏的时间步统一速度场 + 动作邻域判别）以及 [$\pi _ {0}$-FAST](/papers/pi0-fast/)（干脆放弃扩散，用 DCT+BPE 频域压缩做极速自回归离散生成）共同构成了实时具身控制的高效推理版图。

### 原文与开源链接

- **arXiv**：[2405.07503](https://arxiv.org/abs/2405.07503)（RSS 2024）
- **项目主页**：[consistency-policy.github.io](https://consistency-policy.github.io)

```bibtex
@inproceedings{prasad2024consistency,
  title     = {Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation},
  author    = {Prasad, Aaditya and Lin, Kevin and Wu, Jimmy and Zhou, Linqi and Bohg, Jeannette},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```
