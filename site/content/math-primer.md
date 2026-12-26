---
title: "Math Primer — 具身智能核心数学与公式速查"
order: 50
intro: "从张量维度、刚体空间变换 SE(3) 到对比学习 InfoNCE、扩散/流匹配动作生成与马尔可夫决策过程，配完整符号定义与小数值算例。"
---

阅读具身智能（VLM / VLA / 扩散策略 / 世界模型 / 强化学习）论文时，几乎所有核心公式都落在五块数学工具上：**高维张量与注意力变换、三维刚体位姿变换 $SE(3)$、对比学习损失、生成式动作建模（DDPM / Flow Matching）以及马尔可夫决策过程（MDP）**。

本页不堆砌脱离场景的抽象公理，直接按机器人系统的数据流给出公式、每一项的物理/计算含义与可手算核对的小例子。

---

## 1. 张量形状约定与注意力机制（VLM / VLA 主干）

### 1.1 机器人学习中的常见张量维度

在阅读代码或论文架构图时，先把输入输出张量的每一维对齐，架构就清楚了一半：

| 物理量 | 典型符号与形状（Shape） | 各维度含义与常见取值 |
|---|---|---|
| 单帧 RGB 图像 | $I_t \in \mathbb{R}^{B \times 3 \times H \times W}$ | $B$ 为 batch size，$3$ 为 RGB 通道，常见分辨率 $H=W=224$ 或 $336$ |
| 视觉 Patch 序列 | $Z_v \in \mathbb{R}^{B \times N_v \times d_v}$ | ViT 按 $P \times P$ 切块后得到 $N_v = (H/P)(W/P)$ 个视觉 token（如 $224/14 \Rightarrow 16 \times 16 = 256$ 个），每个维度 $d_v$（如 $1024$） |
| 机器人本体状态 | $q_t \in \mathbb{R}^{B \times d_q}$ | 关节角、角速度与夹爪开合度拼接（例如单只 7 自由度机械臂 + 1 维夹爪 $\Rightarrow d_q = 8$） |
| 预测动作块（Action Chunk） | $A_t \in \mathbb{R}^{B \times H_a \times d_a}$ | 一次推理预测未来 $H_a$ 步（如 $16$ 或 $50$ 步），每步控制量维度 $d_a$（末端 6D 位姿增量 + 1D 夹爪 $\Rightarrow d_a = 7$） |

### 1.2 线性投影与缩放点积注意力

在 LLaVA 等模型中，视觉编码器输出 $Z_v \in \mathbb{R}^{N_v \times d_v}$ 需要转换成大语言模型词嵌入维度 $d_{\text{llm}}$（如 $4096$），最直接的做法是逐 token 线性投影或两层 MLP：

$$H_v = Z_v W_p + \mathbf{1} b_p^\top, \quad W_p \in \mathbb{R}^{d_v \times d_{\text{llm}}}, \; b_p \in \mathbb{R}^{d_{\text{llm}}}$$

拼接后的多模态序列 $X = [H_v; H_{\text{text}}] \in \mathbb{R}^{L \times d_{\text{llm}}}$ 送入 Transformer 自注意力层：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

- $Q, K, V \in \mathbb{R}^{L \times d_k}$：分别为查询（Query）、键（Key）和值（Value）矩阵。
- $Q K^\top \in \mathbb{R}^{L \times L}$：第 $(i, j)$ 个元素是第 $i$ 个 token（例如语言词“红杯子”或动作查询 token）与第 $j$ 个 token（例如画面左上角某个图像 patch）的内积相关性。
- $\frac{1}{\sqrt{d_k}}$：当维度 $d_k$ 较大（如 $64$ 或 $128$）时，内积方差随 $d_k$ 线性增长，不除以 $\sqrt{d_k}$ 会使 $\text{softmax}$ 饱和到接近 one-hot，梯度趋近于 $0$。
- $M \in \{0, -\infty\}^{L \times L}$：掩码矩阵。自回归解码时上三角为 $-\infty$（禁止偷看未来词元）；双向动作块专家（如 $\pi_0$ 的动作头内部）则为全 $0$。

---

## 2. 三维刚体运动与旋转表示（$SO(3)$ 与 $SE(3)$）

机器人末端执行器在三维空间运动，不能只输出 $(x, y, z)$ 位置，还必须描述**朝向（Orientation）**。

### 2.1 旋转矩阵 $SO(3)$ 与齐次变换 $SE(3)$

三维旋转群定义为满足正交且右手系（不带镜像翻转）的 $3 \times 3$ 实矩阵集合：

$$SO(3) = \left\{ R \in \mathbb{R}^{3 \times 3} \;\middle|\; R^\top R = I_3, \; \det(R) = +1 \right\}$$

把三维旋转 $R \in SO(3)$ 与三维平移 $p = [x, y, z]^\top \in \mathbb{R}^3$ 合写成一个 $4 \times 4$ 齐次变换矩阵，就构成了特殊欧式群 $SE(3)$：

$$T_{B A} = \begin{bmatrix} R_{B A} & p_{B A} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in SE(3)$$

若夹爪局部坐标系 $A$ 下某抓取点坐标为 ${}^A q \in \mathbb{R}^3$，变换到基座坐标系 $B$ 下的坐标直接通过矩阵乘法得到：

$$\begin{bmatrix} {}^B q \\ 1 \end{bmatrix} = T_{B A} \begin{bmatrix} {}^A q \\ 1 \end{bmatrix} = \begin{bmatrix} R_{B A} \, {}^A q + p_{B A} \\ 1 \end{bmatrix}$$

链式坐标变换（基座 $\leftarrow$ 腕部相机 $\leftarrow$ 物体）只需将齐次矩阵顺次相乘：$T_{\text{base, obj}} = T_{\text{base, cam}} T_{\text{cam, obj}}$。

### 2.2 为什么策略网络常输出 6D 连续旋转而非欧拉角？

- **欧拉角 $(\text{roll}, \text{pitch}, \text{yaw}) \in \mathbb{R}^3$**：存在万向锁（Gimbal Lock），且在 $\pm \pi$ 边界处发生数值跳变（$-\pi$ 与 $+\pi$ 物理上是同一姿态，但网络算 $L_2$ 损失时相差 $2\pi$）。
- **单位四元数 $q \in S^3 \subset \mathbb{R}^4$（$\|q\|_2 = 1$）**：存在双重覆盖（$q$ 与 $-q$ 表示完全相同的三维旋转），直接回归容易在正负半球交界震荡。
- **6D 连续旋转表示（Zhou et al., CVPR 2019，Diffusion Policy / UMI 标配）**：网络输出两个三维向量 $a_1, a_2 \in \mathbb{R}^3$（共 6 个连续实数），通过 Gram-Schmidt 正交化可微地还原出唯一合法的旋转矩阵 $R = [b_1, b_2, b_3] \in SO(3)$：

$$b_1 = \frac{a_1}{\|a_1\|_2}, \quad u_2 = a_2 - (b_1^\top a_2) b_1, \quad b_2 = \frac{u_2}{\|u_2\|_2}, \quad b_3 = b_1 \times b_2$$

映射在 $SO(3)$ 上处处连续，神经网络梯度平滑，因此在现代模仿学习策略中被广泛采用（3D 平移 + 6D 旋转 + 1D 夹爪 = **10 维动作向量**）。

---

## 3. 视觉-语言对比对齐（InfoNCE 与 SigLIP）

### 3.1 CLIP 的对称 InfoNCE 损失

给定一个 batch 的 $B$ 对配对图文 $\{(I_i, T_i)\}_{i=1}^B$，图像编码器与文本编码器分别提取特征并做 $L_2$ 单位归一化：

$$u_i = \frac{f_{\text{img}}(I_i)}{\|f_{\text{img}}(I_i)\|_2}, \quad v_j = \frac{f_{\text{txt}}(T_j)}{\|f_{\text{txt}}(T_j)\|_2}$$

此时内积 $s_{ij} = u_i^\top v_j = \cos\theta_{ij} \in [-1, 1]$ 即为余弦相似度。图像到文本方向的交叉熵损失为：

$$\mathcal{L}_{I \to T} = -\frac{1}{B} \sum_{i=1}^B \log \frac{\exp(u_i^\top v_i / \tau)}{\sum_{j=1}^B \exp(u_i^\top v_j / \tau)}$$

其中 $\tau > 0$ 是可学习的温度系数（CLIP 训练收敛时 $\tau \approx 0.01$，即放大系数 $1/\tau \approx 100$）。总损失为对称平均 $\mathcal{L}_{\text{CLIP}} = \frac{1}{2}(\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$。

**最小手算例子（$B=2$）**：设第 1 张图与配对文本余弦相似度 $s_{11} = 0.8$，与错配文本相似度 $s_{12} = 0.2$：
- 若 $\tau = 1.0$：配对概率 $p_{11} = \frac{e^{0.8}}{e^{0.8} + e^{0.2}} \approx \frac{2.226}{2.226 + 1.221} \approx 0.646$，仍有较大梯度推动两者拉开；
- 若 $\tau = 0.1$：配对概率 $p_{11} = \frac{e^{8}}{e^{8} + e^{2}} \approx \frac{2981.0}{2981.0 + 7.39} \approx 0.9975$。温度 $\tau$ 控制了模型对困难负样本（Hard Negatives）的惩罚锐度。

### 3.2 SigLIP 的成对 Sigmoid 损失

CLIP 的分母需要对全 batch $B$ 个样本求和，在多卡分布式训练（$B = 32768$）时必须做跨卡全局通信。SigLIP（[SigLIP](/papers/siglip/)）把多分类 Softmax 改成 $B \times B$ 个独立的二分类逻辑回归（配对标签 $y_{ij} = +1$，错配标签 $y_{ij} = -1$）：

$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^B \sum_{j=1}^B \log \frac{1}{1 + \exp\!\left(-y_{ij} (t \cdot u_i^\top v_j + b)\right)}$$

不需要全局归一化分母，既省去跨卡同步瓶颈，又在小 batch 下更稳定，成为 OpenVLA 与 PaliGemma（$\pi_0$ 主干）的默认视觉编码器之一。

---

## 4. 为什么单步 MSE 回归会撞墙？扩散策略与流匹配推导

### 4.1 行为克隆的多峰坍缩（Mode Averaging）算例

假设桌面正中央有个水杯（横坐标 $0$），人类演示绕过水杯时，$50\%$ 的轨迹往左走（动作 $a = -1.0$），$50\%$ 往右走（动作 $a = +1.0$）。若用确定性网络 $f_\theta(o)$ 最小化均方误差（MSE）：

$$\mathcal{L}_{\text{MSE}}(\theta) = \mathbb{E}_{(o, a) \sim \mathcal{D}} \left[ \| f_\theta(o) - a \|_2^2 \right]$$

对预测值求导并令导数为零，理论上最优解严格等于条件期望：

$$f^*(o) = \mathbb{E}[a \mid o] = 0.5 \times (-1.0) + 0.5 \times (+1.0) = 0.0$$

网络输出 $a = 0.0$——**直直撞向水杯正中央**。这就是为什么灵巧操作必须对完整条件分布 $p(A_t \mid o_t)$ 建模，而不能只回归条件均值。

### 4.2 扩散策略（Diffusion Policy / DDPM）

设真实动作块为 $A^{(0)} \in \mathbb{R}^{H_a \times d_a}$。前向过程在第 $k \in \{1, \dots, K\}$ 步按预设噪声表 $\bar{\alpha}_k \in (0, 1)$ 混入标准高斯白噪声 $\epsilon \sim \mathcal{N}(0, I)$：

$$A^{(k)} = \sqrt{\bar{\alpha}_k}\, A^{(0)} + \sqrt{1 - \bar{\alpha}_k}\, \epsilon$$

训练一个以当前观测 $o_t$ 和步数 $k$ 为条件的噪声预测网络 $\epsilon_\theta(A^{(k)}, k, o_t)$，最小化：

$$\mathcal{L}_{\text{DDPM}}(\theta) = \mathbb{E}_{A^{(0)}, \, k, \, \epsilon \sim \mathcal{N}(0, I)} \left[ \left\| \epsilon - \epsilon_\theta\!\left(\sqrt{\bar{\alpha}_k} A^{(0)} + \sqrt{1 - \bar{\alpha}_k}\epsilon, \; k, \; o_t\right) \right\|_2^2 \right]$$

推理时从纯随机噪声 $A^{(K)} \sim \mathcal{N}(0, I)$ 出发，迭代去噪 $K$ 步（DDPM 常取 $K=100$，DDIM 加速可降至 $8\text{–}16$ 步）。因为每次初始噪声抽样落在左峰或右峰的吸引域内，去噪后会收敛到明确向左或明确向右的单一光滑轨迹，彻底避开中间的 $0.0$ 陷阱。

### 4.3 条件流匹配（Conditional Flow Matching，$\pi_0$ 核心动作头）

扩散模型的加噪轨迹是弯曲的随机微分方程路径，推理步数偏多。流匹配（[$\pi_0$](/papers/pi0/)）直接在噪声 $A_0 \sim \mathcal{N}(0, I)$（注意流匹配惯例记 $t=0$ 为噪声，$t=1$ 为真实动作 $A_1$）之间构造**直线线性插值**：

$$A_\tau = (1 - \tau) A_0 + \tau A_1, \quad \tau \in [0, 1]$$

该插值点对伪时间 $\tau$ 的真实瞬时速度恒为常数向量 $\frac{d A_\tau}{d\tau} = A_1 - A_0$。网络 $v_\theta(A_\tau, \tau, o_t)$ 直接回归这个速度场：

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{A_1 \sim \mathcal{D}, \, A_0 \sim \mathcal{N}(0, I), \, \tau} \left[ \left\| v_\theta\!\left((1-\tau)A_0 + \tau A_1, \; \tau, \; o_t\right) - (A_1 - A_0) \right\|_2^2 \right]$$

**推理欧拉积分算例（$N=10$ 步，$\Delta \tau = 0.1$）**：
1. 采样 $A_{\tau=0} \sim \mathcal{N}(0, I)$；
2. 循环 $m = 0, 1, \dots, 9$：$A_{(m+1)\Delta\tau} = A_{m\Delta\tau} + \Delta\tau \cdot v_\theta(A_{m\Delta\tau}, m\Delta\tau, o_t)$；
3. $\tau = 1.0$ 时直接得到未来 $H_a=50$ 步连续动作块（耗时约十余毫秒，支撑 $50\text{Hz}$ 实时控制）。

---

## 5. 马尔可夫决策过程（MDP）、强化学习与可供性规划

### 5.1 折扣回报与 Bellman 方程

将机器人闭环控制建模为元组 $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$：在状态 $s_t \in \mathcal{S}$ 执行动作 $a_t \in \mathcal{A}$，环境按动力学 $P(s_{t+1} \mid s_t, a_t)$ 转移并给出标量奖励 $r_t = r(s_t, a_t)$。策略 $\pi(a \mid s)$ 追求最大化期望折扣累积回报（$\gamma \in [0.95, 0.999]$ 为折扣因子）：

$$J(\pi) = \mathbb{E}_{\tau \sim \pi} \left[ \sum_{k=0}^{\infty} \gamma^k r_{t+k} \right]$$

状态-动作价值函数 $Q^\pi(s, a)$ 衡量“在状态 $s$ 先做动作 $a$，此后一直按策略 $\pi$ 行动能拿到的期望总分”，满足 Bellman 递推方程：

$$Q^\pi(s_t, a_t) = r(s_t, a_t) + \gamma \, \mathbb{E}_{s_{t+1} \sim P, \, a_{t+1} \sim \pi} \left[ Q^\pi(s_{t+1}, a_{t+1}) \right]$$

### 5.2 SayCan 的语义可行性分解

若奖励设为稀疏终态奖励（任务成功完成得 $r=1$，失败得 $r=0$，且 $\gamma \approx 1$），则技能 $\pi_i$ 的价值函数 $V^{\pi_i}(s_t) \in [0, 1]$ 在物理意义上恰好等于**当前状态 $s_t$ 下执行该技能的成功概率（Affordance）**。[SayCan](/papers/saycan/) 据此选出既符合用户高层指令 $l$、当前又做得到的技能：

$$\pi^* = \arg\max_{\pi_i \in \Pi} \; \underbrace{p_{\text{LLM}}(\pi_i \mid l, h_t)}_{\text{语言上合不合理}} \times \underbrace{V^{\pi_i}(s_t)}_{\text{物理上做不做得到}}$$

**小数值对照**：用户说“把洒了的水擦干净”。
- 候选 A“拿起海绵”：$p_{\text{LLM}} = 0.70$，但桌面上根本没有海绵，$V^{\pi_A}(s_t) = 0.02 \Rightarrow$ 乘积 $= 0.014$（淘汰）；
- 候选 B“拿起抹布”：$p_{\text{LLM}} = 0.25$，抹布就在夹爪前方，$V^{\pi_B}(s_t) = 0.92 \Rightarrow$ 乘积 $= 0.230$（胜出执行）。

---

## 6. 高频数学符号速查表

| 符号 | 读法 / 名称 | 计算与物理含义 | 常见出现位置 |
|---|---|---|---|
| $\theta, \phi, \psi$ | 网络参数向量 | 待优化的神经网络权重与偏置集合（如策略 $\pi_\theta$、编码器 $q_\phi$） | 所有学习方法 |
| $\nabla_\theta \mathcal{L}(\theta)$ | 损失关于 $\theta$ 的梯度 | 指向损失上升最陡方向的偏导向量；优化器沿 $-\nabla_\theta \mathcal{L}$ 更新权重 | 反向传播与策略梯度 |
| $\mathbb{E}_{x \sim p}[g(x)]$ | 期望（Expectation） | 按分布 $p(x)$ 加权平均后的 $g(x)$ 均值；代码中用 mini-batch 样本算术平均近似 | 强化学习、扩散损失 |
| $D_{\text{KL}}(q \,\|\, p)$ | KL 散度 | 分布 $q$ 偏离参考分布 $p$ 的非对称信息差，$\mathbb{E}_{z \sim q}[\log q(z) - \log p(z)] \ge 0$ | ACT (CVAE)、DreamerV3、PPO |
| $\|x\|_2, \; \|x\|_1$ | $L_2$ / $L_1$ 范数 | $\|x\|_2 = \sqrt{\sum_i x_i^2}$（欧氏长度）；$\|x\|_1 = \sum_i |x_i|$（ACT 常用 $L_1$ 回归动作抑制模糊） | 动作回归、特征归一化 |
| $\odot$ | Hadamard 积 | 两个同形状张量按对应位置元素逐个相乘 | 门控网络、FiLM 特征调制 |
| $\text{sg}[\cdot]$ | Stop-Gradient | 前向传播保留数值，反向传播截断梯度为 $0$ | DreamerV3、VQ-VAE 码本更新 |
