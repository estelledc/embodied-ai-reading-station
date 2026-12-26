---
title: "milliEgo: Single-chip mmWave Radar Aided Egomotion Estimation via Deep Sensor Fusion"
slug: milliego
topic: rf
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2006.02266"
venue: SenSys
year: 2020
era: classic
num: 88
generated_at: 2026-07-01
---

# milliEgo：单芯片毫米波雷达与惯性深度混合注意力融合的六自由度里程计

## 一句话总结（TL;DR）

milliEgo 摒弃了在稀疏单芯片毫米波雷达点云上极易发散的传统 ICP 几何配准，直接用卷积网络从连续帧雷达空间回波剖面中端到端提取相对运动特征，并通过“模态内自注意力 + 跨模态交叉注意力”两阶段混合注意力机制与高频 IMU（及可选视觉/深度相机）动态融合，在黑暗、强眩光、白墙走廊与浓烟场景下将三维绝对轨迹误差（ATE）压至 $1.857\text{ m}$（较 IMU+ICP 降低 68.2%），长程三维轨迹漂移率仅约 1.3%。

---

## 场景与核心痛点

移动机器人、搜救头盔与室内无人机要在陌生环境中自主导航，底层基石是实时解算自身六自由度自运动（6-DoF Egomotion / Odometry，即每一步相对上一时刻的三维平移与三维旋转）。主流里程计方案在恶劣救援或退化建筑环境中面临三重困境：

1. **视觉惯性里程计（VIO，如 VINS-Mono、VINet）遇光退化与无纹理崩溃**：单目相机本身缺乏绝对物理尺度（Metric Scale），一旦遭遇全黑断电、迎面强光眩光、长条纯白无纹理走廊或浓烟遮蔽，特征点跟踪立刻中断，系统迅速退化为纯 IMU 积分并在数秒内发散。
2. **激光雷达里程计（LOAM 等）惧怕烟尘米氏散射**：火场浓烟微粒与近红外激光波长相当，激光束在半米内即被剧烈散射成伪障碍雾团，且多线激光雷达成本、体积与功耗难以装入微型手持/头戴终端。
3. **传统毫米波雷达几何配准（如 IMU-ICP）甚至不如不用雷达**：单颗数十美元的商用单芯片毫米波雷达（TI AWR1843 / IWR6843，$76 \sim 81\text{ GHz}$）既具备绝对测距尺度又能无视黑暗与浓烟，但其板载 $3\text{ TX} \times 4\text{ RX}$ 小孔径天线角分辨率低至约 $15^\circ$，回波呈 $\operatorname{sinc}$ 状旁瓣扩散，且伴随严重的斜射墙面镜面漏检与多径杂散假点。在原文实测（Table 1）中，用 IMU 初值引导传统最近邻点云配准的 **IMU-ICP 三维轨迹误差高达 $5.843\text{ m}$，反而比纯 IMU 网络 IONet（$3.452\text{ m}$）恶化了 69%**——错误的跨帧假点配对直接把里程计带偏。

milliEgo 要解决的核心问题是：**彻底绕开脆弱的显式点对点几何匹配，在保留单芯片雷达空间能量结构的前提下，让神经网络学会在每一时刻动态评估“该信雷达的绝对尺度约束，还是该信 IMU 的短时高频动力学”。**

---

## 方法拆解

### 1. 系统流水线与张量数据流

硬件核心采用 **TI AWR1843**（$77\text{ GHz}$ 单芯片 FMCW 毫米波雷达，支持多芯片环视拼接扩展视场）配合商用微机械 **IMU**（如 $100\text{ Hz}$ Xsens MTi-1 六轴加速度计与陀螺仪），并可无缝扩展接入第三模态（Intel RealSense D435i 的 RGB 或 Depth 流）。

```
连续两帧毫米波回波 (TI AWR1843, ~10 Hz)
  R_{t-1}, R_t (保留弱反射与空间分布的雷达图像/点特征张量)
      │
      ▼  跨帧拼接 → 9层卷积位姿子网 (Conv + LeakyReLU, 类 FlowNet 光流相关性提取)
  雷达相对运动特征 f_r ∈ R^{d} ──► [Stage 1: 模态内自注意力] ──► f̃_r ──┐
                                                                       ├──► [Stage 2: 跨模态交叉注意力]
  帧间高频 IMU 序列 (~100 Hz)                                          │     动态生成逐维软信任掩码并拼接
  {(a_τ, ω_τ)}_{τ=1}^L ──► 循环惯性编码子网 ──► f_i ∈ R^{d} ──► [Stage 1: 模态内自注意力] ──► f̃_i ──┘
                                                                                    │
                                                                                    ▼
                                                            双层双向/单向 LSTM (512 隐状态, 跨窗口时序平滑)
                                                                                    │
                                                                                    ▼
                                                            全连接回归头: Δp_t ∈ R^3 (平移), Δr_t ∈ R^3 (旋转)
                                                                                    │ SE(3) 链式位姿递推
                                                                                    ▼
                                                                     全局 6-DoF 轨迹 T_t = T_{t-1} · ΔT_t
```

### 2. 从原始回波到跨帧卷积位姿编码（替代 ICP）

若采用传统恒虚警率（CFAR）硬阈值在单芯片雷达频谱上挑峰值点，每帧仅剩几十个随视角闪烁跳变的稀疏散点，大量隐含墙面轮廓的弱回波被一刀切丢弃。milliEgo 从原始 I/Q 拍频信号经三维 FFT（距离-方位-俯仰）生成保留完整空间强度分布的二维/三维雷达伪图像表示，将相邻时刻 $(t-1, t)$ 的两帧雷达张量沿通道维拼接后送入 **$9$ 层卷积特征提取器（每层配 LeakyReLU 激活）**。

这一设计的物理直觉与视觉光流网络（FlowNet / DeepVO）一致：尽管单个目标在雷达图上表现为宽旁瓣斑块而非锐利角点，但当机器人平移或旋转时，整片空间能量斑块的平移包络在相邻两帧间具有强相关性。深层宽感受野卷积直接从全图能量相关性中回归出具有真实物理米制尺度（Metric）的运动嵌入 $\mathbf{f} _ r \in \mathbb{R}^{d}$，同时自动抑制孤立跳变的多径鬼影。与此同时，两帧雷达间隔内的 $L$ 组高频六轴 IMU 读数 $\mathbf{I} _ t \in \mathbb{R}^{L \times 6}$（三轴比力加速度 $\mathbf{a}$ 与三轴角速度 $\boldsymbol{\omega}$）经循环编码子网压缩为同维惯性运动嵌入 $\mathbf{f} _ i \in \mathbb{R}^{d}$。

### 3. 两阶段混合注意力机制（Two-Stage Mixed Attention）与损失函数

由于雷达在狭窄多金属反射区会出现突发多径污染，而 IMU 在变速急转或长时间匀速段存在零偏漂移，静态权重拼接（Concatenation）会让劣化模态拖垮全局估计。milliEgo 设计了两级递进注意力：

1. **第一阶段：模态内自注意力（Intra-Sensor Self-Attention）**：分别在雷达分支与 IMU 分支内部独立执行特征重标定，压制各自传感器内部的瞬态噪声通道（例如某帧雷达特定方位扇区的旁瓣伪影，或 IMU 触地振动尖峰）：

$$\tilde{\mathbf{f}} _ r = \operatorname{Attention} _ {\text{self}}(\mathbf{f} _ r) = \sigma(\mathbf{W} _ {r} \mathbf{f} _ r) \odot \mathbf{f} _ r, \quad \tilde{\mathbf{f}} _ i = \operatorname{Attention} _ {\text{self}}(\mathbf{f} _ i) = \sigma(\mathbf{W} _ {i} \mathbf{f} _ i) \odot \mathbf{f} _ i$$

其中 $\sigma(\cdot)$ 为 Sigmoid 门控激活（或缩放点积自注意力映射 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^{\top} / \sqrt{d _ k})\mathbf{V}$），$\odot$ 为逐元素乘积。

2. **第二阶段：跨模态交叉注意力（Inter-Sensor Cross-Modal Attention）**：将净化后的全部模态特征拼成联合上下文向量 $\mathbf{g} = [\tilde{\mathbf{f}} _ r \mathbin{\Vert} \tilde{\mathbf{f}} _ i]$（若接入视觉/深度特征 $\tilde{\mathbf{f}} _ v$ 则拼为三模态联合向量），让每个模态同时审视自身质量与互补传感器的状态，动态生成逐维软信任掩码 $\boldsymbol{\alpha} _ m \in (0, 1)^{d}$：

$$\boldsymbol{\alpha} _ m = \sigma\left(\mathbf{W} _ {\text{cross}, m} [\tilde{\mathbf{f}} _ r \mathbin{\Vert} \tilde{\mathbf{f}} _ i]\right), \quad \mathbf{z} _ {\text{fused}} = \left[ (\boldsymbol{\alpha} _ r \odot \tilde{\mathbf{f}} _ r) \mathbin{\Vert} (\boldsymbol{\alpha} _ i \odot \tilde{\mathbf{f}} _ i) \right]$$

例如在三模态融合（毫米波 $M$ + 惯性 $I$ + 视觉 $V$）进入浓烟或全黑房间时，视觉特征 $\tilde{\mathbf{f}} _ v$ 退化为全零噪点，跨模态门控自动将 $\boldsymbol{\alpha} _ v \to \mathbf{0}$，把位姿主导权平滑移交给 $\boldsymbol{\alpha} _ r$ 与 $\boldsymbol{\alpha} _ i$。

3. **时序记忆与 SE(3) 位姿回归损失**：融合特征序列 $\mathbf{z} _ {\text{fused}, 1:K}$ 送入 **双层 LSTM（$512$ 个隐藏单元）** 追踪连续运动惯性，再经全连接层输出相邻帧相对三维位移 $\Delta \hat{\mathbf{p}} _ k \in \mathbb{R}^3$ 与相对三维旋转向量（欧拉角/对数四元数）$\Delta \hat{\mathbf{r}} _ k \in \mathbb{R}^3$。网络端到端最小化滑动窗口 $K$ 帧上的加权均方误差：

$$\mathcal{L} = \frac{1}{K} \sum _ {k=1}^{K} \left( \lVert \Delta \mathbf{p} _ k - \Delta \hat{\mathbf{p}} _ k \rVert _ 2^2 + \beta \lVert \Delta \mathbf{r} _ k - \Delta \hat{\mathbf{r}} _ k \rVert _ 2^2 \right)$$

其中尺度平衡超参数 $\beta$ 用于对齐米制平移误差与弧度旋转误差的梯度量级。

**最小手算账本——为什么单芯片雷达粗糙的米制锚点能救回 IMU 的二次方爆炸？**
设消费级 MEMS 加速度计残余未标定零偏仅为 $b _ a = 0.02\text{ m/s}^2$（约 $2\text{ mg}$）。若失去外部尺度观测、仅靠纯惯性二次积分推算位移，位置累积误差随时间 $t$ 按平方律增长：

$$\Delta s _ {\text{IMU}}(t) = \frac{1}{2} b _ a t^2$$

当机器人以 $0.5\text{ m/s}$ 行走 $200\text{ s}$（路程 $100\text{ m}$）时，纯动力学积分漂移高达 $\frac{1}{2} \times 0.02 \times 200^2 = \mathbf{400\text{ m}}$（彻底失控）；即便使用深度学习步态/动力学先验（如 IONet），长程无锚点累积在百米尺度仍产生 $3.45\text{ m}$ 级均方误差。而毫米波雷达直接测量电磁波飞行差频 $f _ b = \frac{2 B R}{c T _ c}$，每一帧提供的帧间位移观测都是**零时间积分的绝对米制量**（距离误差有界且不随时间平方放大），与高频陀螺仪/加速度计短时姿态互补后，把百米级三维累积漂移压低到约 **1.3%（走 $100\text{ m}$ 仅偏约 $1.3\text{ m}$）**。

---

## 关键实验与消融

作者在多栋真实办公楼、长走廊、中庭与人工烟雾测试舱中，使用移动地面机器人与手持采集平台构建了包含未见楼层（Unseen Floors）的多模态真值数据集（以高精度激光/光学动捕轨迹为真值）。

### 1. 移动机器人三维绝对轨迹误差对比（原文 Table 1，单位：米）

| 里程计方法 | 传感器配置 | 3D ATE Mean $\downarrow$ | 3D ATE Std $\downarrow$ | 3D ATE Max $\downarrow$ | 核心成败原因 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **IMU-ICP** | 毫米波点云 + IMU 初值几何配准 | $5.843\text{ m}$ | $2.966\text{ m}$ | $11.712\text{ m}$ | 稀疏噪点 + 多径假点导致最近邻错配，甚至劣化了纯 IMU |
| **IONet** | 纯 IMU 深度序列网络 | $3.452\text{ m}$ | $1.769\text{ m}$ | $7.071\text{ m}$ | 无外部绝对距离观测，转弯与变速段尺度持续漂移 |
| **milliEgo（本文）** | **单芯片毫米波雷达 + IMU** | **$1.857\text{ m}$** | **$1.026\text{ m}$** | **$4.193\text{ m}$** | 卷积直接提空间能量位移 + 两阶段混合注意力动态去噪 |

### 2. 混合注意力消融与恶劣视觉退化场景验证（Table 2 & Table 3）

- **注意力消融增益显著**：在原文 Table 3 消融实验中，去掉两阶段混合注意力、改用直接特征拼接（Direct Concatenation）或单级注意力时，轨迹误差明显反弹；**完整“自注意力 + 跨模态交叉注意力”相比无注意力融合基线带来约 40% 的定位精度提升**。
- **三模态退化兜底（$M + I + V$ / $M + I + D$）**：在光照纹理良好的常规走廊中，接入 RGB/深度相机的三模态融合进一步刷新最高精度；当人为制造全黑关灯、强光直射镜头或浓烟遮蔽时，纯视觉/视觉惯性基线（如 VINet、ORB-SLAM2、VINS-Mono）发生严重漂移乃至完全跟丢，而融合了毫米波分支的 milliEgo 通过交叉注意力自动屏蔽失效视觉通道，保持平稳的 约 1.3% 三维轨迹漂移率。
- **跨环境泛化与边缘可部署性**：在训练阶段从未见过的全新楼层与户型上直接盲测，模型未出现房间记忆过拟合，且轻量 CNN+LSTM 架构可在嵌入式计算板上实时运行。

---

## 失效边界与工程代价

1. **纯开环里程计的线性累积漂移不可消除**：milliEgo 本质是帧间相对运动递推（Dead Reckoning），不含地图维护与全局回环检测（Loop Closure）。1.3% 的漂移率在百米室内救援中仅偏 $1\text{ m}$ 左右，但在数公里级无回环路线上误差仍会线性累积——若需全局零漂移地图，必须进一步结合回环与位姿图优化（见 [RadarSLAM](/papers/radarslam/) 或 [CartoRadar](/papers/rf-slam/)）。
2. **高动态拥挤环境中的自运动误判**：算法隐含“场景主反射体为静态建筑结构”的假设。若机器人周围被密集行走的人群或车流包围，大面积移动反射体的能量位移会混入跨帧卷积特征，诱使网络把“周围物体在动”误判为“自身反向移动”。
3. **跨载体外参标定与运动模式分布偏移**：雷达与 IMU 之间的刚体旋转外参以及载体运动学特性（轮式机器人平稳滑行 vs 手持/足式剧烈上下颠簸）直接影响跨模态特征对齐，跨平台换装时需重新采集少量配对轨迹微调（需要动捕或高精度激光 SLAM 提供训练期 6-DoF 真值）。

---

## 技术谱系与导读关联

- **牛津极端环境感知谱系**：出自牛津大学 Niki Trigoni 与 Andrew Markham 团队（Chris Xiaoxuan Lu 一作），与同年用毫米波 cGAN 穿烟建二维地图的 [milliMap](/papers/millimap/)（MobiSys 2020）互为姊妹篇——milliEgo 负责回答“浓烟里我在哪（6-DoF 定位）”，milliMap 负责回答“浓烟里墙在哪（2D 语义占据图）”。
- **导读定位与后续演进**：在本站导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) 中，milliEgo 代表了**单芯片毫米波多模态深度里程计**的起点：
  - 对比纯几何旋转大雷达全栈系统 [RadarSLAM](/papers/radarslam/)：RadarSLAM 使用昂贵机械旋转扫描雷达做 2D $\text{SE}(2)$ 室外大尺度 SLAM（免训练、带回环），而 milliEgo 用廉价芯片级固态雷达 + IMU 做室内 3D 6-DoF 运动估计；
  - 对比后续三维雷达点云与隐式 SLAM：后来 [RadarHD](/papers/radarhd/) 先把单芯片雷达超分为激光级点云再直接喂给标准 LiDAR SLAM，而 [CartoRadar](/papers/rf-slam/)（MobiCom 2025）则通过旋转合成孔径 + 免训练不确定性隐式场，在单颗商用毫米波雷达上实现了 $14.1\text{ cm}$ ATE 的完整三维闭环 SLAM。

---

## 原文信息

- **标题**：milliEgo: Single-chip mmWave Radar Aided Egomotion Estimation via Deep Sensor Fusion
- **作者**：Chris Xiaoxuan Lu, Muhamad Risqi U. Saputra, Peijun Zhao, Yasin Almalioglu, Pedro P. B. de Gusmao, Changhao Chen, Ke Sun, Niki Trigoni, Andrew Markham
- **会议**：Proceedings of the 18th ACM Conference on Embedded Networked Sensor Systems (SenSys), 2020
- **链接**：[arXiv:2006.02266](https://arxiv.org/abs/2006.02266)

```bibtex
@inproceedings{lu2020milliego,
  title     = {milliEgo: Single-chip mmWave Radar Aided Egomotion Estimation via Deep Sensor Fusion},
  author    = {Lu, Chris Xiaoxuan and Saputra, Muhamad Risqi U. and Zhao, Peijun and Almalioglu, Yasin and de Gusmao, Pedro P. B. and Chen, Changhao and Sun, Ke and Trigoni, Niki and Markham, Andrew},
  booktitle = {Proceedings of the 18th ACM Conference on Embedded Networked Sensor Systems (SenSys)},
  year      = {2020},
  url       = {https://arxiv.org/abs/2006.02266}
}
```
