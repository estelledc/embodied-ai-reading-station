---
title: "Math Primer — 核心公式与符号速查表"
order: 50
intro: "阅读具身智能论文时随手翻查的紧凑公式与张量约定卡片；完整物理推导与手算算例见 Guide Ch03 与各对应专题章。"
---

本页定位为**单页速查卡（Cheat Sheet）**：读论文遇到陌生张量形状、旋转表示、损失函数或符号时快速核对定义。若需从零跟算完整推导与踩坑算例，请直接看 [Guide Ch03: 数学与系统前置底盘](/guide/ch03-prerequisites/)。

---

## 1. 常见张量形状约定

| 物理量 | 典型符号与形状 | 维度含义与常见取值 |
|---|---|---|
| 单帧 RGB 图像 | $I_t \in \mathbb{R}^{B \times 3 \times H \times W}$ | $B$ 为 batch size，常见分辨率 $224\times224$ 或 $336\times336$ |
| 视觉 Patch 序列 | $Z_v \in \mathbb{R}^{B \times N_v \times d_v}$ | ViT 切块数 $N_v=(H/P)(W/P)$（如 $224/14 \Rightarrow 256$），特征维 $d_v$（如 $1024$） |
| 机器人本体状态 | $q_t \in \mathbb{R}^{B \times d_q}$ | 关节角、角速度与夹爪开合度（如 7-DoF 单臂 + 夹爪 $\Rightarrow d_q=8$） |
| 预测动作块（Action Chunk） | $A_t \in \mathbb{R}^{B \times H_a \times d_a}$ | 单次预测未来 $H_a$ 步（如 $16$ 或 $50$），每步控制维度 $d_a$（如末端 6D 位姿 + 夹爪 $=7$，或 3D 平移 + 6D 旋转 + 夹爪 $=10$） |

---

## 2. 五组核心公式速查

### 2.1 多模态投影与缩放点积注意力（[Guide Ch09](/guide/ch09-blip2-llava/)）

$$H_v = Z_v W_p + \mathbf{1} b_p^\top, \qquad \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

- 除以 $\sqrt{d_k}$ 防止大维度点积使 $\text{softmax}$ 饱和；掩码 $M$ 在自回归文本解码时上三角取 $-\infty$，在双向动作专家（如 [$\pi_0$](/papers/pi0/)）内部取全 $0$。

### 2.2 刚体位姿 $SO(3)/SE(3)$ 与 6D 连续旋转（完整算例见 [Guide Ch03 §2](/guide/ch03-prerequisites/)）

$$SO(3) = \{ R \in \mathbb{R}^{3 \times 3} \mid R^\top R = I_3, \, \det(R) = +1 \}, \qquad T_{BA} = \begin{bmatrix} R_{BA} & p_{BA} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in SE(3)$$

- 坐标链式变换：$T_{\text{base, obj}} = T_{\text{base, cam}} T_{\text{cam, obj}}$；逆变换 $T_{BA}^{-1} = \begin{bmatrix} R_{BA}^\top & -R_{BA}^\top p_{BA} \\ \mathbf{0}^\top & 1 \end{bmatrix}$。
- **6D 连续旋转**（无欧拉角万向锁与四元数 $\pm q$ 双倍覆盖）：网络输出 $a_1, a_2 \in \mathbb{R}^3$，经 Gram-Schmidt 正交化还原 $R = [b_1, b_2, b_3]$：

$$b_1 = \frac{a_1}{\|a_1\|_2}, \quad u_2 = a_2 - (b_1^\top a_2) b_1, \quad b_2 = \frac{u_2}{\|u_2\|_2}, \quad b_3 = b_1 \times b_2$$

### 2.3 视觉-语言对比对齐：CLIP InfoNCE 与 SigLIP（[Guide Ch08](/guide/ch08-clip/)）

单位归一化特征 $u_i, v_j$（$u_i^\top v_j = \cos\theta_{ij}$）：

$$\mathcal{L}_{I \to T} = -\frac{1}{B} \sum_{i=1}^B \log \frac{\exp(u_i^\top v_i / \tau)}{\sum_{j=1}^B \exp(u_i^\top v_j / \tau)}, \qquad \mathcal{L}_{\text{CLIP}} = \frac{1}{2}(\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I})$$

$$\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^B \sum_{j=1}^B \log \frac{1}{1 + \exp\!\left(-y_{ij} (t \cdot u_i^\top v_j + b)\right)}, \quad y_{ij} \in \{+1, -1\}$$

- [SigLIP](/papers/siglip/) 用成对二分类替代全 batch Softmax，省去超大 batch 跨卡全局同步，是 [OpenVLA](/papers/openvla/) 与 PaliGemma 的默认视觉编码器。

### 2.4 生成式动作策略：DDPM 与条件流匹配（完整推导见 [Guide Ch03 §4](/guide/ch03-prerequisites/) & [Ch13](/guide/ch13-diffusion-policy/)）

单峰 MSE 回归在对称多峰轨迹下会输出均值 $\mathbb{E}[a \mid o] = 0$ 直接撞障；生成式动作头对完整条件分布 $p(A_t \mid o_t)$ 建模：

- **扩散策略（[Diffusion Policy](/papers/diffusion-policy/)）**：前向加噪 $A^{(k)} = \sqrt{\bar{\alpha}_k} A^{(0)} + \sqrt{1 - \bar{\alpha}_k} \epsilon$，预测噪声（或 [DP3](/papers/3d-diffusion-policy/) 直接预测干净样本 $A^{(0)}$）：

$$\mathcal{L}_{\text{DDPM}}(\theta) = \mathbb{E}_{A^{(0)}, k, \epsilon} \left[ \left\| \epsilon - \epsilon_\theta(A^{(k)}, k, o_t) \right\|_2^2 \right]$$

- **条件流匹配（[$\pi_0$](/papers/pi0/)）**：在噪声 $A_0 \sim \mathcal{N}(0, I)$ 与真实动作 $A_1$ 间线性插值 $A_\tau = (1-\tau)A_0 + \tau A_1$，直接回归常数速度场 $A_1 - A_0$：

$$\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{A_1, A_0, \tau} \left[ \left\| v_\theta(A_\tau, \tau, o_t) - (A_1 - A_0) \right\|_2^2 \right]$$

推理期做 $N \approx 10$ 步欧拉积分 $A_{\tau + \Delta\tau} = A_\tau + \Delta\tau \cdot v_\theta(A_\tau, \tau, o_t)$ 即可输出 50Hz 连续动作块。

### 2.5 马尔可夫决策过程与可供性规划（[Guide Ch10](/guide/ch10-planning/) & [Ch16](/guide/ch16-rl-basics/)）

$$Q^\pi(s_t, a_t) = r(s_t, a_t) + \gamma \, \mathbb{E}_{s_{t+1} \sim P, \, a_{t+1} \sim \pi} \left[ Q^\pi(s_{t+1}, a_{t+1}) \right]$$

$$\pi^*_{\text{SayCan}} = \arg\max_{\pi_i \in \Pi} \; \underbrace{p_{\text{LLM}}(\pi_i \mid l, h_t)}_{\text{语义合理性}} \times \underbrace{V^{\pi_i}(s_t)}_{\text{物理可供性}}$$

---

## 3. 高频数学符号速查表

| 符号 | 名称 | 计算与物理含义 | 常见出现位置 |
|---|---|---|---|
| $\theta, \phi, \psi$ | 网络参数向量 | 待优化的权重与偏置集合（策略 $\pi_\theta$、编码器 $q_\phi$） | 所有学习方法 |
| $\nabla_\theta \mathcal{L}(\theta)$ | 梯度向量 | 指向损失上升最陡方向的偏导；优化器沿 $-\nabla_\theta \mathcal{L}$ 更新 | 反向传播、策略梯度 |
| $\mathbb{E}_{x \sim p}[g(x)]$ | 期望 | 按分布 $p(x)$ 加权的均值；训练中用 mini-batch 平均近似 | RL、扩散/流匹配损失 |
| $D_{\text{KL}}(q \,\|\, p)$ | KL 散度 | 分布 $q$ 偏离参考分布 $p$ 的非对称信息差，$\ge 0$ | ACT (CVAE)、DreamerV3、PPO |
| $\|x\|_2, \; \|x\|_1$ | $L_2$ / $L_1$ 范数 | 欧氏距离 / 绝对误差和（ACT 常用 $L_1$ 抑制动作模糊） | 动作回归、特征归一化 |
| $\odot$ | Hadamard 积 | 同形状张量按对应位置逐元素相乘 | 门控机制、FiLM 调制 |
| $\text{sg}[\cdot]$ | Stop-Gradient | 前向保留数值，反向截断梯度为 $0$ | DreamerV3、VQ-VAE |
