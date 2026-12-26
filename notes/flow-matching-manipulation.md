---
title: Affordance-based Robot Manipulation with Flow Matching
slug: flow-matching-manipulation
topic: diffusion-policy
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2409.01083'
venue: IROS
year: 2024
era: frontier
num: 44
generated_at: 2026-07-01T00:00:00.000Z
---

# Affordance-based Robot Manipulation with Flow Matching：显式可供性提示微调 + 直线流匹配策略

## 核心贡献（TL;DR）

端到端 2D 视觉扩散策略（[Diffusion Policy](/papers/diffusion-policy/)）同时背负两项冗余负担：一是让策略网络从整张高维 RGB 像素（含大量桌面杂物与背景）里盲找交互接触点，小样本下极易过拟合背景纹理；二是用弯曲的 DDPM/DDIM 随机微分轨迹做多步迭代去噪（通常 16–100 步），拖慢闭环控制频率。

Zhang & Gienger（Honda Research Institute EU，IROS 2024）将操作链路显式拆解为**“前端视觉可供性（Affordance）提取 + 后端条件流匹配（Conditional Flow Matching, CFM）轨迹生成”**：前端冻结预训练视觉基础模型主干、仅通过**深度提示微调（Deep Prompt Tuning）** 预测任务相关的像素级操作热力图（“该碰物体哪一块”）；后端以可供性表示与本体状态为条件，沿**最优传输直线插值路径**训练速度向量场。在 10 项真实日常生活操作（ADL）任务上，**1 步流匹配推理（13.23 ms）即可追平 16 步 DDIM 的操作精度，策略推理耗时削减约 85%**，端到端全链路稳定运行在 **~30 Hz**。

---

## 场景与核心痛点

### 1. 为什么在杂乱日常场景里“直接 RGB 到 DDPM”既脆弱又慢？

在削果皮、开抽屉、按开关、抓杯柄等日常生活操作（Activities of Daily Living, ADLs）中，相机画面里往往摆满无关物品，且同一件工具在不同指令下接触部位完全不同（递刀时抓刀背/刀柄，切菜时刀刃对准食材）：

1. **隐式视觉编码的泛化脆弱性**：如果直接用从零训练或全量微调的 ResNet 把整幅 $H \times W \times 3$ 图像压成单一全局向量，几十条真机演示根本不足以解耦“目标功能部位”与“背景干扰物”，换一块桌布或挪动旁边水杯就会带偏轨迹；若全量微调大型视觉基础模型（ViT），几百条样本又会引发灾难性遗忘与显存膨胀。
2. **扩散弯曲路径的多步积分延迟**：DDPM 的前向加噪路径 $x_k = \sqrt{\bar{\alpha} _ k} x_0 + \sqrt{1 - \bar{\alpha} _ k} \epsilon$ 在概率空间走的是曲线轨迹，即便换用确定性 DDIM 采样器，一步大步长跳跃也会产生显著截断误差，通常仍需 10–16 次网络前向（NFE）才能保住毫米级接触精度。

---

## 方法拆解

### 1. 系统两阶段架构与张量流

系统把“看懂哪里能操作”与“算出怎么伸手过去”解耦成两个轻量级级联模块：

```text
RGB 图像 I_t [3, H, W] + 任务提示 ID
  │
  ▼  冻结预训练 ViT 主干 + 注入每层可学习 Prompt Tokens P_l（Deep Prompt Tuning）
可供性解码器 ──► 像素级可供性热力图 / 接触中心特征 M_t（耗时 18.34 ms）
                    │
                    ▼  与机械臂本体状态 q_t 拼接为条件向量 c_t
条件流匹配网络 v_θ(A^τ, τ, c_t)（1D U-Net / Transformer）
  │
  ▼  从高斯先验 A^0 ~ N(0, I) 出发，1 步（或极少步）前向 Euler 积分（耗时 13.23 ms）
输出未来 T_p 步连续末端动作块 A^1 = [a_t, ..., a_{t+T_p-1}]（总链路 ~31.6 ms ≈ 30 Hz）
```

### 2. 前端：基于深度提示微调（Deep Prompt Tuning）的多任务可供性学习

为了在不破坏预训练视觉特征的前提下适应多任务操作，前端冻结 ViT 全部原始主干权重 $\Phi _ {\text{frozen}}$，在 Transformer 的每一层 $l \in \lbrace 1, \dots, L \rbrace$ 输入序列中拼接少量与任务绑定的可学习提示向量（Learnable Prompt Tokens）$\mathbf{P} _ l \in \mathbb{R}^{N_p \times D}$：

$$[\mathbf{z} _ l^{\text{cls}},   \tilde{\mathbf{P}} _ l,   \mathbf{Z} _ l^{\text{patch}}] = \text{ViTLayer} _ l\left([\mathbf{z} _ {l-1}^{\text{cls}},   \mathbf{P} _ {l-1},   \mathbf{Z} _ {l-1}^{\text{patch}}];   \Phi _ {\text{frozen}}\right)$$

顶层输出的特征图经轻量解码头映射为二维可供性热力图 $\hat{\mathbf{M}} _ t \in [0, 1]^{H' \times W'}$（峰值位置对应机械臂应当交互的功能区域中心）。前端使用像素级 $L_2$ 均方误差监督训练（AdamW 优化器，学习率 $1.5 \times 10^{-4}$）：

$$\mathcal{L} _ {\text{aff}} = \frac{1}{H' W'} \Vert \hat{\mathbf{M}} _ t - \mathbf{M} _ t^{\text{gt}} \Vert _ 2^2$$

相比只改第一层输入的浅层提示（Shallow Prompt）或全量微调（Full Fine-tuning），Deep Prompt Tuning 只更新不到总参数量 **1%–2%** 的提示参数，就能在多任务间切换提取精准的可供性空间锚点（如热力图峰值坐标与局部几何特征 $\mathbf{c} _ t$）。

### 3. 后端：最优传输条件流匹配（OT-CFM）动作生成

设示范动作块为 $\mathbf{A} _ t^1 \in \mathbb{R}^{T_p \times D_a}$（流时间 $\tau = 1$ 对应真实干净动作），先验噪声为 $\mathbf{A} _ t^0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$（流时间 $\tau = 0$ 对应标准高斯噪声）。

不同于 DDPM 的三角/根号方差调度，最优传输条件流匹配（Lipman et al., 2023）直接在单对样本 $(\mathbf{A} _ t^0, \mathbf{A} _ t^1)$ 之间构造**欧氏空间匀速直线插值路径**：

$$\mathbf{A} _ t^{\tau} = (1 - \tau) \mathbf{A} _ t^0 + \tau \mathbf{A} _ t^1, \quad \tau \sim \mathcal{U}(0, 1)$$

对流时间 $\tau$ 求导，该直线路径上的真实条件目标速度（Target Vector Field）在整个 $\tau \in [0, 1]$ 区间上是**与时间无关的常向量**：

$$\mathbf{u} _ t(\mathbf{A} _ t^{\tau} \mid \mathbf{A} _ t^0, \mathbf{A} _ t^1) = \frac{d \mathbf{A} _ t^{\tau}}{d \tau} = \mathbf{A} _ t^1 - \mathbf{A} _ t^0$$

因此，速度场网络 $\mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{c} _ t)$ 的训练目标就是直接回归这条直线位移差：

$$\mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {\tau \sim \mathcal{U}(0,1),   \mathbf{A} _ t^0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),   (\mathbf{c} _ t, \mathbf{A} _ t^1) \sim \mathcal{D}} \left[ \Vert \mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{c} _ t) - (\mathbf{A} _ t^1 - \mathbf{A} _ t^0) \Vert _ 2^2 \right]$$

推理时求解常微分方程 $\frac{d \mathbf{A} _ t^{\tau}}{d \tau} = \mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{c} _ t)$，取 $N$ 步均匀步长 $\Delta \tau = 1 / N$ 做前向 Euler 积分：

$$\mathbf{A} _ t^{\tau + \Delta \tau} = \mathbf{A} _ t^{\tau} + \Delta \tau \cdot \mathbf{v} _ {\theta}(\mathbf{A} _ t^{\tau}, \tau, \mathbf{c} _ t)$$

### 4. 最小手算算例：为什么直线流 1 步就能逼近终点，而弯曲扩散 1 步误差大？

考虑一维目标动作 $a^1 = 0.8$，采样到初始噪声 $a^0 = -0.4$。
- **在直线流匹配下**：整条轨迹的理想速度恒为 $u = a^1 - a^0 = 0.8 - (-0.4) = +1.2$。
  - 在中点 $\tau = 0.5$ 处，插值状态为 $a^{0.5} = 0.5 \times (-0.4) + 0.5 \times 0.8 = +0.2$，目标速度依然是 $+1.2$；
  - 若条件 $\mathbf{c} _ t$（可供性热力图已经指明了杯柄位置）把多峰不确定性收敛为近似单峰或微曲流，训练好的 $\mathbf{v} _ {\theta}(a^0, 0, \mathbf{c} _ t) \approx 1.18$。此时取 **$N = 1$ 步（$\Delta \tau = 1.0$）** 直接跳越：
    $$\hat{a}^1 = a^0 + 1.0 \times \mathbf{v} _ {\theta}(a^0, 0, \mathbf{c} _ t) = -0.4 + 1.18 = 0.78$$
    与真值 $0.80$ 仅差 $0.02$！
- **对比弯曲扩散轨迹**：在余弦调度 DDPM/VP-SDE 下，$x(\tau) = \alpha(\tau) a^1 + \sigma(\tau) a^0$ 的切线方向 $\frac{d x}{d \tau} = \dot{\alpha}(\tau) a^1 + \dot{\sigma}(\tau) a^0$ 随 $\tau$ 剧烈旋转（$\tau$ 接近噪声端时切线几乎指向收缩噪声，接近数据端时才转向目标数据）。在起点 $\tau=0$ 沿着初始切线一步跨完 $\Delta \tau = 1$，切线外推必然严重偏离弯曲终点的真实落点，这就是 DDIM 在 $N=1$ 或 $N=2$ 时成功率骤降的几何根源。

---

## 关键实验与消融

作者在自建的 **10 项真实世界日常生活操作（ADL）数据集**与真机平台上，分别对前端可供性提示微调（Table 1）与后端流匹配 vs 扩散采样效率进行了定量消融（来源：arXiv:2409.01083 Section IV / Table 1 & Runtime Analysis）：

### 1. 前端提示微调效率与后端采样对比核心数据

| 评估模块与对比项 | 关键定量指标 / 实测耗时 | 实验结论 |
| :--- | :--- | :--- |
| **前端：Deep Prompt Tuning vs 基线（Table 1）** | 仅训练极小比例提示参数，最小化热力图 $L_2$ 误差与中心定位误差 | 深度提示微调在参数效率与可供性中心定位精度上优于浅层提示与常规 PEFT 基线 |
| **前端：可供性推理延迟** | **18.340 ms** / 帧 | 冻结 ViT 主干单次前向即可给出空间可供性锚点 |
| **后端：1-Step Flow Matching 策略延迟** | **13.228 ms** / 次（较 **16-Step DDIM 提速约 85%**） | 1 步流匹配达到与 16 步 DDIM 相当的轨迹精度与任务成功率，且训练损失曲线方差更低 |
| **端到端闭环控制频率** | 合计 **31.568 ms**（稳定支持 **~30 Hz** 实时控制） | 显著优于标准 Behavior Cloning（MSE 模态平均失败）与高延迟多步 DDPM |

---

## 失效边界与工程代价

1. **强依赖可供性监督标注（Affordance Supervision Bottleneck）**：前端 $\mathcal{L} _ {\text{aff}}$ 需要真值可供性热力图 $\mathbf{M} _ t^{\text{gt}}$（由人工关键点标注、人手接触轨迹投影或外部视觉基础模型离线伪标生成）。扩展到成百上千种无标注野外任务时，如何自动定义“柔软衣物或流体”的像素级可供性热力图会成为瓶颈。
2. **二维热力图受遮挡与深度缺失限制**：2D 像素热力图无法直接表达三维空间遮挡后的背面抓取点或法向接近角；当机械臂手腕在接近物体过程中挡住主视角相机时，热力图峰值会发生漂移，需配合手腕相机或升级至 3D 点云条件（参见 [FlowPolicy](/papers/flow-policy/)）。
3. **极端对称多峰交叉时的 1 步 Euler 截断误差**：虽然单对样本的条件流是直线，但当同一个可供性条件下仍存在两条完全对称的绕障轨迹时，不同样本直线路径在中间交叉，学到的边际速度场 $\mathbf{v} _ {\theta}$ 仍会产生局部弯曲。此时强行 $N=1$ 步 Euler 积分精度会下降，通常需退回 $N=2$–$4$ 步或引入显式速度自一致性损失（即 [FlowPolicy](/papers/flow-policy/) 的改进点）。

---

## 技术谱系与导读关联

- **承上**：将 [Diffusion Policy](/papers/diffusion-policy/) 的多步 DDPM/DDIM 去噪器替换为 Lipman et al. (ICLR 2023) 的最优传输条件流匹配（OT-CFM），是机器人操作领域最早验证“Flow Matching 少步采样替代 DDPM”的代表工作之一。
- **启下与横向对照**：
  - 往 **3D + 单步严格拉直** 走：[FlowPolicy](/papers/flow-policy/)（AAAI 2025）去掉了 2D 热力图监督，改用 3D 点云条件并引入分段一致性流匹配（Consistency-FM），解决边际流交叉弯曲问题，实现严格 1-NFE（19.9 ms）；
  - 往 **VLA 基础模型规模** 走：[π₀](/papers/pi0/)（Physical Intelligence, 2024）把完全相同的 Conditional Flow Matching 动作头挂在 3B PaliGemma VLM 上，用 10 步 Euler 积分统领 1 万小时跨本体灵巧控制。
- **导读定位**：对应 **[Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)** 中“从多步扩散去噪走向直线流匹配加速”的关键过渡节点。

---

## 文献信息

```bibtex
@inproceedings{zhang2024affordance,
  title     = {Affordance-based Robot Manipulation with Flow Matching},
  author    = {Fan Zhang and Michael Gienger},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2409.01083}
}
```

- **arXiv**：[2409.01083](https://arxiv.org/abs/2409.01083)
- **机构**：Honda Research Institute Europe (HRI-EU)
