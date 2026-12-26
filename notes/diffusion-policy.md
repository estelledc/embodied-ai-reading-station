---
title: "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"
slug: diffusion-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/diffusion-policy/paper.md
venue: RSS
year: 2023
era: founder
num: 38
generated_at: 2026-06-25
---

# Diffusion Policy：基于条件动作扩散与滚动时域控制的视觉运动模仿学习

## 核心贡献（TL;DR）

**Diffusion Policy**（Chi et al., RSS 2023）将机器人视觉运动策略从确定性点估计函数 $\hat{\mathbf{a}} = f _ {\theta}(\mathbf{o})$ 重构为条件去噪扩散概率模型 $p(\mathbf{A} _ {t} \mid \mathbf{O} _ {t})$：以单次编码的多帧视觉特征为条件，通过学习多尺度噪声下的动作分布梯度场（Score Function），从高斯白噪声中迭代去噪生成整段连续动作序列，并配合滚动时域控制（Receding Horizon Control）实现 $10\text{ Hz}$ 实时闭环执行。该架构同时解决了行为克隆中长期并存的**多峰均值坍缩、长序列时序抖动与高维能量模型训练失稳**三大痛点，在横跨 4 大基准的 15 个操作任务上较此前最优方法取得平均 **+46.9%** 的成功率提升。

---

## 场景与核心痛点

在真实遥操作采集的专家示教数据集中，**同一视觉观测往往对应多条截然不同但同样正确的动作轨迹**。例如在经典的 **Push-T** 桌面推块任务中，机械臂末端圆杆要把 T 形木块推入目标绿色轮廓：当圆杆正对 T 块中心时，人类操作员既可以从左侧接触横梁逆时针微调，也可以从右侧接触横梁顺时针微调；在 **Franka Kitchen** 七物体家务环境中，先开微波炉还是先移水壶的宏观子目标顺序同样完全任意。

在 Diffusion Policy 提出之前，四类主流行为克隆（Behavior Cloning, BC）建模路线各自卡在明确的数学或工程瓶颈上：

1. **显式 MSE 回归（Explicit Policy）的均值坍缩**：若直接最小化均方误差 $\mathbb{E}\big[\Vert \mathbf{a} - f _ {\theta}(\mathbf{o}) \Vert _ {2}^{2}\big]$，微积分一阶最优解严格等于条件期望 $\hat{\mathbf{a}}^{\ast}(\mathbf{o}) = \mathbb{E}[\mathbf{a} \mid \mathbf{o}]$。当左绕分支 $\mathbf{a} _ {\text{L}}$ 与右绕分支 $\mathbf{a} _ {\text{R}}$ 等概率并存时，网络被迫输出两峰中间的低概率算术平均值，导致机械臂笔直撞向障碍物死区。
2. **动作空间网格离散化（Action Discretization）的维数灾难**：若将每个动作自由度切分为 $B$ 个桶，联合建模 $T _ {p}$ 步、$D _ {a}$ 维动作序列需要 $B^{T _ {p} \cdot D _ {a}}$ 个离散类别（仅单步 7 自由度取 $B = 100$ 即达 $10^{14}$ 桶）；退化为逐维独立分类或 $k$-means 粗聚类（如 [BET](/papers/bet/)）则会丢失跨自由度耦合与精细连续接触平滑性。
3. **混合高斯网络（LSTM-GMM）的模态预设与协方差奇异**：必须人为盲猜混合分量个数 $M$，在 $100$ 维以上的连续轨迹块空间中协方差矩阵极易退化且严重偏向单一主导分支。
4. **隐式能量模型（[IBC](/papers/ibc/)）的高维负采样崩溃**：IBC 学习标量能量函数 $E _ {\theta}(\mathbf{o}, \mathbf{a})$ 并用 InfoNCE 对比损失训练，每步必须构造高维负样本集 $\lbrace \tilde{\mathbf{a}} _ {j} \rbrace$ 来近似配分函数 $\int \exp(-E _ {\theta}(\mathbf{o}, \mathbf{a})) \mathrm{d}\mathbf{a}$。在高维动作序列空间中，随机或 MCMC 采样的负样本极难贴近真实数据流形边界，导致能量地形剧烈震荡——在原文 Table 1 与 Table 2 的 Robomimic 评测中，IBC 在 Can、Square、Transport、ToolHang 等多个任务上的成功率直接跌至 **`0.00`**。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：隐式能量地形与条件动作扩散生成范式对比](../papers/diffusion-policy/images/img_000.jpg)

*Figure 1（局部原图）：显式回归、隐式能量函数 $E _ {\theta}(\mathbf{o}, \mathbf{a})$ 与基于梯度场的条件动作扩散生成方式对比。*

![Figure 2：Diffusion Policy 多帧视觉观测输入与闭环架构](../papers/diffusion-policy/images/img_020.jpg)

*Figure 2（局部原图）：最近 $T _ {o}$ 帧腕部/第三视角图像输入观测窗口，经单次视觉特征提取后条件化 $K$ 步动作去噪网络。*

![Figure 3：Push-T 任务同一初始状态下的短程多峰动作分布](../papers/diffusion-policy/images/img_027.jpg)

*Figure 3（局部原图）：在 Push-T 对称接触状态下，策略需在左绕或右绕分支中坚定承诺其一，而非在两侧之间摇摆或取均值。*
<!-- paper-figures:end -->

Diffusion Policy 的系统设计由四个紧密咬合的模块构成：**条件 DDPM/DDIM 动作序列去噪、单次视觉特征条件注入、双骨干去噪架构（1D 时序 CNN 与因果 Transformer）以及滚动时域位置控制**。注意严格区分两个时间轴：下标 $t$ 表示物理世界控制时刻，上标 $k \in \lbrace 0, 1, \dots, K \rbrace$ 表示单次决策内部的扩散噪声步。

### 1. 张量数据流与整体计算架构

设物理控制频率为 $10\text{ Hz}$（步长 $\Delta t = 0.1\text{ s}$），默认取**观测窗口 $T _ {o} = 2$、预测窗口 $T _ {p} = 16$、执行窗口 $T _ {a} = 8$**，以单臂 7 自由度机械臂（末端 6D 位姿 + 1D 夹爪开合，$D _ {a} = 7$）配双视角 RGB 相机为例：

```text
历史观测窗口 O_t (回看 T_o = 2 帧, 0.2s):
  ├─ 双路 RGB 图像: [B, 2, 2, 3, 96, 96] ──► 定制 ResNet-18 (GroupNorm + Spatial Softmax)
  └─ 本体状态 q:    [B, 2, D_q]          ──► 拼接展平 ──► 视觉-状态条件特征 c_t: [B, D_c] (仅前向计算 1 次!)
                                                                │
带噪动作块 A_t^K ~ N(0, I): [B, T_p=16, D_a=7] (共 112 维)       │ (全程复用同一 c_t，耗时砍掉 K 倍)
  │                                                             ▼
  ├──► 去噪循环 k = K ... 1 (训练 K=100 步 Square Cosine; 推理 10 步 DDIM, 单次总延迟 ~100 ms):
  │      ┌─────────────────────────────────────────────────────────────────────┐
  │      │ 骨干 A (CNN 版): 1D 时序卷积 UNet + FiLM 仿射调制 γ(c_t,k)⊙h + β(c_t,k) │
  │      │ 骨干 B (Transformer 版): 正弦位置编码 + 因果 Self-Attn + Cross-Attn(c_t) │
  │      └──────────────────────────────┬──────────────────────────────────────┘
  │                                     ▼ 预测噪声 ε_θ(A_t^k, k, O_t): [B, 16, 7]
  ▼ 迭代更新 A_t^{k-1}
干净动作轨迹 A_t^0: [B, 16, 7] (覆盖未来 1.6s)
  ├─ 前 T_a = 8 步 [a_t ... a_{t+7}]: [B, 8, 7] ──► 下发底层位置控制器连续执行 (0.8s)
  └─ 后 8 步 [a_{t+8} ... a_{t+15}]:  直接丢弃，于 t+8 时刻读取新观测 O_{t+8} 滚动重规划
```

### 2. 条件动作扩散数学公式与单峰后验直觉

给定干净专家动作序列块 $\mathbf{A} _ {t}^{0} = [\mathbf{a} _ {t}, \mathbf{a} _ {t+1}, \dots, \mathbf{a} _ {t + T _ {p} - 1}] \in \mathbb{R}^{T _ {p} \times D _ {a}}$，前向扩散过程按预设的 Square Cosine 方差调度表 $\beta _ {1}, \dots, \beta _ {K} \in (0, 1)$（记 $\alpha _ {k} = 1 - \beta _ {k}$，累乘信号保留率 $\bar{\alpha} _ {k} = \prod _ {s=1}^{k} \alpha _ {s}$）一步闭式合成任意第 $k$ 步的带噪动作块：

$$\mathbf{A} _ {t}^{k} = \sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

**训练目标（原文 Section 2.2, Eq. 5）**：每次随机采样示教片段 $(\mathbf{O} _ {t}, \mathbf{A} _ {t}^{0})$、均匀时间步 $k \sim \mathcal{U}\lbrace 1, \dots, K \rbrace$ 与标准高斯噪声 $\boldsymbol{\epsilon}$，训练条件噪声预测器 $\boldsymbol{\epsilon} _ {\theta}$ 最小化噪声均方误差，彻底绕开 IBC 的配分函数与负采样：

$$\mathcal{L} _ {\text{DP}}(\theta) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\mathbf{O} _ {t}, \mathbf{A} _ {t}^{0})} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}, k, \mathbf{O} _ {t}\right) \Big\Vert _ {2}^{2}$$

由 Tweedie 公式，最优噪声预测器精确正比于平滑动作边缘密度的负对数梯度（Score Function）：$\boldsymbol{\epsilon} _ {\theta}^{\ast}(\mathbf{A} _ {t}^{k}, k, \mathbf{O} _ {t}) = -\sqrt{1 - \bar{\alpha} _ {k}} \nabla _ {\mathbf{A} _ {t}^{k}} \log p _ {k}(\mathbf{A} _ {t}^{k} \mid \mathbf{O} _ {t})$。**推理反向迭代（原文 Eq. 4）**等价于带退火噪声的随机朗之万动力学（Stochastic Langevin Dynamics）：

$$\mathbf{A} _ {t}^{k-1} = \alpha\left(\mathbf{A} _ {t}^{k} - \gamma \boldsymbol{\epsilon} _ {\theta}(\mathbf{A} _ {t}^{k}, k, \mathbf{O} _ {t}) + \mathcal{N}(\mathbf{0}, \sigma^{2}\mathbf{I})\right)$$

其中标准 DDPM 系数对应 $\alpha = 1/\sqrt{\alpha _ {k}}$、$\gamma = (1 - \alpha _ {k})/\sqrt{1 - \bar{\alpha} _ {k}}$。训练时设 $K = 100$；真机部署时无需重训权重，直接切换为确定性跳步采样器 **DDIM** 仅抽 $10$ 个子步迭代，在单张 RTX 3080 上将单次推理压至 **$0.1\text{ s}$**。

### 3. 最小手算算例：双峰绕障梯度分流与滚动时域时间账本

为看清为什么同样使用 L2 损失，$\mathcal{L} _ {\text{DP}}$ 却不会像直接回归那样撞向双峰均值，取单步二维平面推块动作 $\mathbf{a} \in \mathbb{R}^{2}$：设障碍物位于 $(0, 1.0)\text{ m}$，专家示教在当前观测 $\mathbf{O} _ {t}$ 下等概率走左绕 $\mathbf{a} _ {\text{L}} = (-0.6, 1.0)$ 或右绕 $\mathbf{a} _ {\text{R}} = (+0.6, 1.0)$：
- **直接 MSE 回归**：输入只有 $\mathbf{O} _ {t}$，输出被两峰等距拉扯至 $\hat{\mathbf{a}} = 0.5(-0.6, 1.0) + 0.5(0.6, 1.0) = (0.0, 1.0)$，直撞障碍物中心；
- **条件扩散去噪**：输入不仅有 $\mathbf{O} _ {t}$，**还包含当前带噪坐标 $\mathbf{a}^{k}$**。取中低噪声步 $\bar{\alpha} _ {k} = 0.81$（即 $\sqrt{\bar{\alpha} _ {k}} = 0.9$，$\sqrt{1 - \bar{\alpha} _ {k}} = \sqrt{0.19} \approx 0.436$），假设初始采样随机落入左半平面，当前迭代点在 $\mathbf{a}^{k} = (-0.45, 0.90)$：
  - 若它来自左峰 $\mathbf{a} _ {\text{L}}$：所需噪声为 $\boldsymbol{\epsilon} _ {\text{L}} = \frac{(-0.45, 0.90) - 0.9(-0.6, 1.0)}{0.436} = \frac{(+0.09, 0.00)}{0.436} \approx (+0.206, 0.0)$，高斯似然权重 $\propto \exp(-\frac{1}{2}\Vert\boldsymbol{\epsilon} _ {\text{L}}\Vert^{2}) = \exp(-0.021) \approx 0.979$；
  - 若它来自右峰 $\mathbf{a} _ {\text{R}}$：所需噪声为 $\boldsymbol{\epsilon} _ {\text{R}} = \frac{(-0.45, 0.90) - 0.9(+0.6, 1.0)}{0.436} = \frac{(-0.99, 0.00)}{0.436} \approx (-2.271, 0.0)$，高斯似然权重 $\propto \exp(-\frac{1}{2}\Vert\boldsymbol{\epsilon} _ {\text{R}}\Vert^{2}) = \exp(-2.578) \approx 0.076$。
  - 后验归一化权重中左峰占比高达 $\frac{0.979}{0.979 + 0.076} = \mathbf{92.8\\%}$！预测噪声几乎纯粹指向把 $(-0.45, 0.90)$ 推回左峰 $(-0.6, 1.0)$ 的单峰方向；随着 $k \to 1$（$1 - \bar{\alpha} _ {k} \to 0$），右峰后验权重指数衰减至 $0$，轨迹精确锁定单一分支。

**滚动时域与位置控制设计细节（原文 Section 3–4）**：
- **为何建模 $p(\mathbf{A} _ {t} \mid \mathbf{O} _ {t})$ 而非 [Diffuser](https://arxiv.org/abs/2205.09991) 式的联合分布 $p(\mathbf{A} _ {t}, \mathbf{O} _ {t})$**：联合去噪要求每步迭代都对高维图像（如 $224 \times 224 \times 3 \approx 1.5 \times 10^{5}$ 维）反向传播或前向编码；将视觉移出扩散目标仅作条件后，扩散空间骤降至 $16 \times 7 = 112$ 维，且 ResNet-18 视觉编码单周期只算 1 次。
- **ResNet-18 三处控制专属改造**：① 用 **Spatial Softmax** 替换全局平均池化（GAP），输出显著特征点的期望二维图像坐标 $(u, v)$，避免空间几何方位被池化抹平；② 用 **GroupNorm** 替换 BatchNorm，消除训练期指数滑动平均权重（EMA）与 mini-batch 统计量漂移的冲突；③ 端到端联合训练视觉骨干。
- **位置控制 vs 速度控制**：此前的 LSTM-GMM 与 BET 依赖速度控制，但多步序列预测（$T _ {p} = 16$）下速度误差会沿时间积分累积（$\Delta x = \sum _ {\tau=0}^{15} \delta v _ {\tau} \Delta t$）；Diffusion Policy 直接预测绝对末端/关节目标位置，配合底层高频 PID 位置追踪器消除积分漂移，同时可吸收最高 4 个控制步（$0.4\text{ s}$）的相机-推理-通信延迟而成功率不掉。

---

## 关键实验与消融

原文在 Robomimic、Push-T、Multimodal BlockPush、Franka Kitchen 四大仿真基准（共 15 个子项，每项 3 随机种子 $\times 50$ 初始状态 $= 150$ 次评测）及 UR5 / 双臂 Franka 真机平台上进行了系统对标。为量化训练稳定性，表格统一汇报 **`(训练全程最佳 Checkpoint 成功率) / (最后 10 个 Checkpoint 平均成功率)`**。

### 1. 视觉策略主基准对比（核对自原文 Table 2，Visual Policy）

| 方法 | Lift (ph) | Can (ph) | Square (ph / mh) | Transport (ph / mh) | ToolHang (ph) | Push-T (ph) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM-GMM** | **1.00** / 0.96 | **1.00** / 0.88 | 0.82 / 0.59 · 0.64 / 0.38 | 0.88 / 0.62 · 0.44 / 0.24 | 0.68 / 0.49 | 0.69 / 0.54 |
| **[IBC](/papers/ibc/)** | 0.94 / 0.73 | 0.08 / 0.01 | 0.03 / 0.00 · 0.00 / 0.00 | 0.00 / 0.00 · 0.00 / 0.00 | 0.00 / 0.00 | 0.75 / 0.64 |
| **DiffusionPolicy-C（CNN）** | **1.00** / **1.00** | **1.00** / 0.97 | 0.98 / **0.92** · **0.98** / **0.84** | **1.00** / **0.93** · **0.89** / **0.69** | **0.95** / **0.73** | **0.91** / **0.84** |
| **DiffusionPolicy-T（Transformer）** | **1.00** / **1.00** | **1.00** / **0.98** | **1.00** / 0.90 · 0.94 / 0.80 | 0.98 / 0.81 · 0.73 / 0.50 | 0.76 / 0.47 | 0.78 / 0.66 |

注：`ph` 为熟练单人示教（200 条），`mh` 为多操作员混合多峰示教（300 条）。两点核心结论：
- **长程与双臂精密装配碾压**：在双臂协作传递（Transport-mh）与极高精度挂工具（ToolHang-ph）上，CNN 版最佳成功率分别从 LSTM-GMM 的 `0.44` / `0.68` 跃升至 **`0.89`** / **`0.95`**；在长程多阶段 Franka Kitchen（原文 Table 4，连续完成 $\ge 4$ 个任意顺序子目标 `p4`）上，Diffusion Policy 达到 **`0.99`**（对比 BET `0.44`，相对提升 **+213%**）。
- **收敛极其平稳**：Diffusion Policy 的最佳与末 10 轮均值高度贴合（如 Square-ph `0.98 / 0.92`），而 IBC 全程剧烈跳变甚至完全无法收敛。

### 2. 视觉编码器训练范式消融与真机 Push-T 战绩（原文 Table 5 & Table 6）

在 Robomimic Square (ph) 上固定 CNN 扩散策略，对比三种视觉骨干与三种训练方式（Table 5）：
- **ResNet-18（ImageNet-21k）**：从零端到端训 **`0.94`**，冻结预训练权重仅 **`0.58`**，微调预训练 **`0.92`**；
- **ViT-B/16（CLIP）**：从零训仅 **`0.22`**（200 条示教无法喂饱无卷积归纳偏置的 ViT），冻结预训练 **`0.70`**，端到端微调达最高 **`0.98`**。这证明图像分类/图文对齐预训练特征缺乏精确几何坐标，**必须随控制损失端到端更新视觉特征空间**。

在 **UR5 真机多阶段 Push-T**（Table 6，136 条示教，需把 T 块推入目标区后再令末端退回指定终止区，按末帧 IoU 判定成功）上：端到端 ResNet-18 CNN 版 Diffusion Policy 取得 **95% 成功率（末帧 IoU `0.80`，平均耗时 `22.9 s`，逼近人类遥操作的 `0.84` / `20.3 s`）**，而真机 IBC 为 **0%**，LSTM-GMM 仅 **20%**。在 6DoF 倒酱料（克服人类等待液体滴落时的静态发呆停顿）、翻马克杯及双臂 Franka 叠衬衫（284 条示教，成功率 **75%**）、卷地垫（**75%**）、打蛋器协作（**55%**）上同样稳定运行。

---

## 失效边界与工程代价

1. **串行去噪迭代限制高频控制上限**：即便借 DDIM 将采样从 100 步压至 10 步，单次决策仍需串行执行 10 次去噪骨干前向传播（RTX 3080 上约 $100\text{ ms}$，仅支撑 $10\text{ Hz}$ 控制）。面对 $\ge 50\text{--}100\text{ Hz}$ 的高速灵巧手动态抓取或力矩阻抗控制，串行延迟成为硬瓶颈，直接催生了后续 [Consistency Policy](/papers/consistency-policy/)（一步轨迹蒸馏）与 [$\pi _ {0}$](/papers/pi0/)（轻量动作专家流匹配）。
2. **1D CNN 骨干的低通频谱偏置（Spectral Bias）与 Transformer 调参脆弱性**：CNN 版的时序卷积本质是局部滑动加权滤波，天然偏好平滑低频轨迹；当任务要求相邻时刻发生高频急转弯或阶跃动作（如状态空间 BlockPush `p2` 指标或速度控制）时，CNN 版成功率暴跌至 **`0.11`**，必须换用因果 Transformer 版（**`0.94`**）。但原文基于 Cross-Attention 的 Transformer 版对学习率与权重衰减高度敏感，在大规模真实图像任务上极难稳定训练（后由 [DiT-Policy](/papers/dit-policy/) 的 adaLN-Zero 架构攻克）。
3. **跨块模态跳摆与时序集成（Temporal Ensembling）冲突**：若将执行窗口设得过短（如 $T _ {a} = 1$），相邻周期独立抽样的高斯噪声可能交替落入左右两个对称分支导致原地高频抽搐；同理，**切勿在多峰 Diffusion Policy 上盲目套用 [ACT](/papers/act-aloha/) 的重叠轨迹指数加权平均（Temporal Ensembling）**，否则跨周期的不同模态轨迹在执行端相加会重新退化为撞向障碍物的均值轨迹。
4. **纯单任务模仿边界**：模型既无自然语言指令接口，也依赖单任务数百条昂贵真机遥操作示教（2D RGB 对相机外参挪动与背景换色高度敏感），且无法通过自主环境试错超越人类演示者的速度与分布边界。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 的开山奠基作（第 1–2 节），上承 [Ch12: 端到端 VLA (II)](../guide/ch12-openvla-vlas-mla.md) 对连续动作生成头的需求，横向衔接 [Ch14: 模仿学习](../guide/ch14-imitation-learning.md) 中的 [ACT-ALOHA](/papers/act-aloha/) 与 [UMI](/papers/umi/) 采数体系。
- **后续演进脉络**：
  - **三维空间感知升级**：[3D Diffusion Policy](/papers/3d-diffusion-policy/) 将前端 ResNet-18 替换为单视角无色点云三层 MLP，把样本需求压至 10–40 条示教；
  - **骨干扩展与采样加速**：[DiT-Policy](/papers/dit-policy/) 用 adaLN-Zero 解决扩散 Transformer 训练崩溃；[Consistency Policy](/papers/consistency-policy/) 与 [TUDP](/papers/time-unified-diffusion-policy/) 将多步去噪压至 1–3 步；
  - **通用 VLA 化与长程消歧**：[$\pi _ {0}$](/papers/pi0/) 融合 3B VLM 与流匹配动作专家，[$\pi _ {0}$-FAST](/papers/pi0-fast/) 从频域 DCT 压缩角度让自回归路线追平扩散；[DISCO](/papers/disco-diffusion-policy/)、[SDP](/papers/primitive-skill-diffusion-policy/) 与 [TF-DP](/papers/trace-focused-diffusion-policy/) 则分别补齐开放词汇关键帧约束、可解释原语技能路由与长程视觉轨迹消歧。

### 原文与开源链接

- **arXiv**：[2303.04137](https://arxiv.org/abs/2303.04137)（RSS 2023 / IJRR 2024）
- **项目主页与开源代码**：[diffusion-policy.cs.columbia.edu](https://diffusion-policy.cs.columbia.edu) · [github.com/real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy)

```bibtex
@inproceedings{chi2023diffusionpolicy,
  title     = {Diffusion Policy: Visuomotor Policy Learning via Action Diffusion},
  author    = {Chi, Cheng and Feng, Siyuan and Du, Yilun and Xu, Zhenjia and Cousineau, Eric and Burchfiel, Benjamin and Song, Shuran},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2023}
}
```
