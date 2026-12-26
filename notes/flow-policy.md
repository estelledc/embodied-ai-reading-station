---
title: 'FlowPolicy: 3D Flow-based Policy via Consistency Flow Matching'
slug: flow-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2412.04987'
venue: AAAI
year: 2025
era: frontier
num: 45
generated_at: 2026-07-01T00:00:00.000Z
---

# FlowPolicy：基于一致性流匹配的 1-NFE 单步三维点云控制策略

## 核心贡献（TL;DR）

[3D Diffusion Policy (DP3)](/papers/3d-diffusion-policy/) 凭借单视角三维点云实现了极强的小样本空间泛化，但多步去噪推理单次耗时高达 **~145.7 ms**，难以支撑高动态闭环反应；而普通流匹配（Vanilla Flow Matching）在多模态轨迹交叉处学到的边际速度场依然是弯曲的，强行压成 1 步（1-NFE）推理会直接偏离目标动作流形；另一条加速路线 [Consistency Policy](/papers/consistency-policy/) 又必须先训一个庞大教师扩散模型再做两阶段蒸馏。

**FlowPolicy**（Zhang et al., AAAI 2025）将 **三维点云感知** 与 **一致性流匹配（Consistency Flow Matching, Consistency-FM）** 结合：**无需任何预训练教师蒸馏**，直接在训练期约束同一轨迹上相邻时间点的预测速度向量指向完全相同的终点（速度场自一致性），把弯曲边际流在分段区间内硬拉成直线。在 Adroit 与 Meta-World 等 37 个三维操作基准上，FlowPolicy 以 **1-NFE（单次网络前向，19.9 ms，比 DP3 快 $7.3\times$）** 取得了 **~71.6%** 的高水平平均成功率。

---

## 场景与核心痛点

### 1. 为什么普通 Flow Matching 在 1 步推理（1-NFE）下仍会翻车？

很多初学者容易混淆一个核心几何事实：**条件流是直线，不代表网络学出来的边际流也是直线！**

在标准条件流匹配（CFM）中，单对噪声 $\mathbf{a} _ 0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与专家动作 $\mathbf{a} _ 1$ 之间的连线 $\mathbf{a} _ t = (1 - t)\mathbf{a} _ 0 + t \mathbf{a} _ 1$ 确实是直线。但在多峰机器人操作（例如灵巧手既可以从上方扣住门把手、也可以从侧面拨动门把手）中，来自不同起点 $\mathbf{a} _ 0$ 去往不同模式 $\mathbf{a} _ 1^{(A)}, \mathbf{a} _ 1^{(B)}$ 的直线会在中间状态 $(t, \mathbf{a} _ t)$ 处**相交**。

神经网络在交点 $(t, \mathbf{a} _ t)$ 处最小化均方误差学到的边际速度场 $\mathbf{v} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c})$ 是所有穿过该点的条件速度的条件期望 $\mathbb{E}[\mathbf{a} _ 1 - \mathbf{a} _ 0 \mid \mathbf{a} _ t, \mathbf{c}]$。结果是：
- 积分出的真实 ODE 轨迹 $\frac{d \mathbf{a} _ t}{d t} = \mathbf{v} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c})$ 在交点附近必须**先走折线/曲线再分叉**（需 10 步左右 Euler 积分才能绕开分叉区）；
- 一旦强行用 **1-NFE** 从 $t=0$ 一步跳到 $t=1$（$\hat{\mathbf{a}} _ 1 = \mathbf{a} _ 0 + \mathbf{v} _ {\theta}(0, \mathbf{a} _ 0, \mathbf{c})$），预测点就会一头扎进两条分叉轨迹正中间的低概率空洞区！

同时，若改用 [Consistency Policy](/papers/consistency-policy/)（基于 CTM 一致性轨迹蒸馏），工程上必须走“先训百步 EDM 教师 → 再蒸馏学生”的两阶段流程，教师模型的任何偏差都会封死学生上限。FlowPolicy 要做的是**从零一步训出真正拉直的 3D 速度场**。

---

## 方法拆解

### 1. 整体输入输出与 3D 点云条件流水线

```text
单视角深度相机 RGB-D ──► 反投影 + 工作空间裁剪 + FPS 最远点采样 ──► 稀疏点云 P_t [N, 3] (如 N=1024)
                                                                      │
                                                       轻量级 DP3 MLP + MaxPool 点云编码器
                                                                      ▼
机器人本体状态 q_t [T_o, D_q] ──► MLP ──► 拼接 3D 视觉特征 ──► 条件向量 c_t ∈ ℝ^{D_c}
                                                                      │ FiLM 条件调制
先验高斯噪声 A_0 ~ N(0, I) [T_p, D_a] ──► 1D 条件 U-Net v_θ(t, A_t, c_t)
                                              │
                                              ▼ 推理仅需 1-NFE (19.9 ms)：Â_1 = A_0 + v_θ(0, A_0, c_t)
                                         执行前 T_a 步连续关节/末端动作
```

- **观测输入**（取历史窗口 $T_o = 2$）：裁剪掉背景墙壁后的无色三维点云 $\mathbf{P} _ t \in \mathbb{R}^{1024 \times 3}$（保留纯粹几何形状，免疫光照和桌面颜色干扰）与机械臂/灵巧手关节角 $\mathbf{q} _ t$；
- **动作块输出**：预测窗口 $T_p$（如 $T_p = 4$ 或 $16$）步的动作张量 $\mathbf{A} _ 1 \in \mathbb{R}^{T_p \times D_a}$，采用滚动时域控制（Receding Horizon）执行前 $T_a$ 步。

### 2. 一致性流匹配（Consistency Flow Matching）的速度自一致性方程

一条流轨迹 $\lbrace \mathbf{a} _ t \rbrace _ {t \in [0, 1]}$ 是**严格直线**的充要条件是什么？是沿着这条轨迹走，任意两个时刻 $t$ 和 $t + \Delta t$ 处的瞬时速度向量完全相等，从而从任意时刻按当前速度线性外推到 $t=1$ 都落在**同一个终点** $\hat{\mathbf{f}} _ {\theta}(t, \mathbf{a} _ t)$：

$$\hat{\mathbf{f}} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c} _ t) = \mathbf{a} _ t + (1 - t) \mathbf{v} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c} _ t)$$

为了让网络从零学出这种“直奔同一终点”的速度场，FlowPolicy 引入指数移动平均（EMA，参数 $\theta^-$，阻断反向梯度 $\text{sg}[\cdot]$）目标网络，同时约束**终点对齐**与**速度对齐**：

$$\mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {t,   \mathbf{a} _ 0,   \mathbf{a} _ 1} \left[ \Vert \hat{\mathbf{f}} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c} _ t) - \hat{\mathbf{f}} _ {\theta^-}(t + \Delta t, \mathbf{a} _ {t + \Delta t}, \mathbf{c} _ t) \Vert _ 2^2 + \alpha \Vert \mathbf{v} _ {\theta}(t, \mathbf{a} _ t, \mathbf{c} _ t) - \mathbf{v} _ {\theta^-}(t + \Delta t, \mathbf{a} _ {t + \Delta t}, \mathbf{c} _ t) \Vert _ 2^2 \right]$$

其中在边界 $t + \Delta t = 1$ 处，$\mathbf{a} _ 1$ 就是真实专家演示动作块，此时边界锚定条件自动保证 $\hat{\mathbf{f}} _ {\theta^-}(1, \mathbf{a} _ 1, \mathbf{c} _ t) = \mathbf{a} _ 1$，把真实数据的监督信号从 $t=1$ 一路反向传导至起点 $t=0$，完全不需要额外预训练一个教师扩散模型！

### 3. 多分段一致性流（Multi-Segment CFM）与最小手算算例

当动作空间极度高维复杂（如 24–28 自由度的 Adroit / DexArt 五指灵巧手）时，强行用 1 条贯穿 $[0, 1]$ 全局的单一直线完全消除所有轨迹交叉可能过于严苛。FlowPolicy 提供**多分段推广（Multi-Segment CFM）**：将 $[0, 1]$ 均匀划分为 $K$ 个子区间 $\left[\frac{i}{K}, \frac{i+1}{K}\right]$（$i = 0, \dots, K-1$），在每个子区间内部单独施加局部直线速度自一致性，把全局曲线拉直为 $K$ 段折线（默认 **1-NFE 取 $K=1$**，极端复杂任务取 $K=2$ 也只需 2 次前向）。

**最小手算算例**（直观看清“普通 CFM 交叉弯曲” vs “Consistency-FM 自一致性拉直”）：
设一维双峰避障动作有两个专家模态 $a_1^{(+)} = +1.0$（右绕）和 $a_1^{(-)} = -1.0$（左绕）。
1. **普通 CFM 的 1-NFE 陷阱**：在起点 $t = 0$，采样到噪声 $a_0 = +0.2$。从 $a_0 = +0.2$ 连向 $+1.0$（速度 $+0.8$）与连向 $-1.0$（速度 $-1.2$）的两条条件直线在 $t=0$ 权重相近（假设各占 $0.6$ 与 $0.4$），普通 CFM 回归条件期望速度：
   $$v _ {\text{vanilla}}(0, 0.2) = 0.6 \times (+0.8) + 0.4 \times (-1.2) = 0.48 - 0.48 = 0.0$$
   若用 1-NFE 一步推理：$\hat{a} _ 1 = a_0 + 1.0 \times 0.0 = +0.2$，**既没去 $+1.0$ 也没去 $-1.0$，直接撞在 $0.2$ 处的障碍物上**！
2. **Consistency-FM 的自一致性拉直机制**：往前推一个小步长 $\Delta t = 0.3$，沿正分支走到 $a _ {0.3} = 0.7 \times 0.2 + 0.3 \times 1.0 = +0.44$。在 $t=0.3, a=+0.44$ 处，该点离负模态已经很远，EMA 网络已能明确锁定右绕终点 $\hat{f} _ {\theta^-}(0.3, 0.44) \approx +1.0$（对应速度 $v _ {\theta^-} \approx \frac{1.0 - 0.44}{1 - 0.3} = +0.80$）。
   自一致性损失 $\mathcal{L} _ {\text{CFM}}$ 强制起点 $(0, 0.2)$ 的外推终点 $\hat{f} _ {\theta}(0, 0.2) = 0.2 + 1.0 \cdot v _ {\theta}(0, 0.2)$ 必须对齐 $\hat{f} _ {\theta^-}(0.3, 0.44) = +1.0$，直接把 $v _ {\theta}(0, 0.2)$ 拉向 $+0.80$（把 $a_0 > 0$ 半轴整体划归右绕分支、$a_0 < 0$ 半轴整体划归左绕分支，流线互不交叉）！
   于是推理时 1-NFE 一步到位：$\hat{a} _ 1 = 0.2 + 1.0 \times 0.80 = +1.0$，**单次前向精准落入右绕模态**。

---

## 关键实验与消融

论文在 **Adroit**（高维灵巧手：Hammer、Door、Pen）、**Meta-World**（跨 Easy / Medium / Hard / Very Hard 四档难度的数十个机械臂操作任务）、**DexArt**（铰接物体灵巧操作）共 37+ 项三维仿真任务及真机平台上与 DP3、Simple DP3 等基线进行了正面对比（来源：arXiv:2412.04987 Table 1–2 & Runtime Evaluation）：

### 1. 推理速度（ms / NFE）与跨基准任务成功率对比

| 方法 | 推理步数（NFE） | 训练范式 | 单次推理平均延迟 | 37 项 Adroit + Meta-World 平均成功率 |
| :--- | :---: | :--- | :---: | :---: |
| **DP3（3D Diffusion Policy）** | 10 步 DDIM | 单阶段扩散去噪 | ~145.7 ms | 强基线（约 70%–74% 量级） |
| **Simple DP3（轻量化 3D 扩散）** | 10 步 DDIM | 缩减通道单阶段扩散 | ~63.0 ms | 随模型缩减略有下降 |
| **Vanilla 3D Flow Matching (1-NFE)** | 1 步 Euler | 普通直线插值 CFM | ~19.9 ms | 多峰任务上因流线交叉弯曲明显掉点 |
| **FlowPolicy（本文）** | **1 步（1-NFE）** | **单阶段无教师一致性流** | **19.9 ms（提速 $7.3\times$）** | **~71.6%**（稳健对齐多步 DP3 精度） |

### 2. 核心消融洞察

1. **单阶段免蒸馏 vs 两阶段一致性蒸馏**：相比必须先训好教师再训学生的 Consistency Policy，FlowPolicy 全程单阶段从零训练，既省去教师训练算力，又消除了“教师模型欠拟合封死学生上限”的误差级联；
2. **推理确定性与低动作方差**：1-NFE 一致性流从固定或受控高斯种子出发走确定性直线映射，没有多步朗之万/DDPM 每步叠加随机噪声带来的末端微颤，真机执行轨迹更加平滑。

---

## 失效边界与工程代价

1. **继承 DP3 对相机外参标定与背景点云裁剪的硬依赖**：FlowPolicy 沿用了 DP3 的世界坐标系点云预处理（需精确手眼标定把相机系点云变换到机器人基座系，并用硬边界框裁掉桌面与背景墙壁）。一旦真机相机支架轻微松动或搬到无标定新场景，边界框切错物体就会失效（参见 [iDP3](/papers/idp3/) 对该痛点的改造）。
2. **无颜色点云对纯纹理语义任务失明**：为换取跨光照与跨背景颜色泛化，点云输入丢弃了 RGB 通道只留 $(x, y, z)$。遇到“几何形状完全一样，但指令要求抓红块而非蓝块”或按平面触摸屏图标的任务时，纯几何点云无法区分目标。
3. **EMA 步长 $\Delta t$ 与权重调度敏感性**：自一致性损失依赖在线网络 $\theta$ 与目标网络 $\theta^-$ 在相邻时间点 $(t, t+\Delta t)$ 的自举对齐；若训练早期 $\Delta t$ 过大或 EMA 衰减率失调，bootstrap 目标本身不准会导致早期收敛震荡。

---

## 技术谱系与导读关联

- **两条技术线的交汇点**：
  - **感知线**：2D RGB [Diffusion Policy](/papers/diffusion-policy/) $\to$ 单视角 3D 点云 [DP3](/papers/3d-diffusion-policy/) $\to$ **FlowPolicy**（保持 3D 点云高样本效率）；
  - **生成加速线**：100 步 DDPM $\to$ 10 步 DDIM / 普通 Flow Matching（[π₀](/papers/pi0/)、[Affordance-FM](/papers/flow-matching-manipulation/)）$\to$ 两阶段蒸馏 [Consistency Policy](/papers/consistency-policy/) $\to$ **FlowPolicy 单阶段免教师 1-NFE 一致性流**。
- **导读定位**：对应 **[Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)** 中“3D 空间表征 × 极速单步生成”的前沿交汇代表作，证明了三维扩散策略完全可以压进 `< 20 ms`（50 Hz 级）实时闭环控制预算。

---

## 文献信息

```bibtex
@inproceedings{zhang2025flowpolicy,
  title     = {FlowPolicy: Enabling Fast and Robust 3D Flow-based Policy via Consistency Flow Matching for Robot Manipulation},
  author    = {Qinglun Zhang and Zhen Liu and Haoqiang Fan and Guanghui Liu and Bing Zeng and Shuaicheng Liu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2412.04987}
}
```

- **arXiv**：[2412.04987](https://arxiv.org/abs/2412.04987)
- **项目代码**：`https://github.com/zql-kk/FlowPolicy`
