---
title: "RFPose-OT: RF-Based 3D Human Pose Estimation via Optimal Transport Theory"
slug: rfpose-ot
topic: rf
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2301.13013"
venue: TCSVT
year: 2023
era: classic
num: 93
generated_at: 2026-07-01
---

# RFPose-OT：基于熵正则最优传输特征域对齐的射频三维人体姿态估计

## 一句话总结（TL;DR）

RFPose-OT 指出了传统射频姿态估计直接用坐标回归损失硬压射频热力图时的“跨模态结构域鸿沟”，在训练阶段引入三维真值姿态编码器作为潜空间锚点，利用基于 **Sinkhorn 迭代的熵正则最优传输（Entropic Optimal Transport）** 以最小传输代价将水平/垂直双视角毫米波特征分布显式搬运对齐至人体骨架特征流形（推理期彻底丢弃姿态编码器，零额外开销）；在室内常规、挡板完全遮挡（$1180$ 组盲测）及室外环境中全面刷新精度，将室内平均三维关节定位误差从 RF-Pose3D 的 $11.27\text{ cm}$ 压降至 **$8.68\text{ cm}$**（最难的足踝末端误差从 $21.10\text{ cm}$ 骤降至 $12.60\text{ cm}$，降幅达 40.3%）。

---

## 场景与核心痛点

在隔板遮挡的室内办公区、卧室康养看护与无照明半室外场地中，利用毫米波无线电信号（RF）非接触恢复人体三维关节点骨架（$J \times 3$ 三维欧氏坐标），既能穿透非金属挡板，又彻底杜绝光学图像隐私泄漏。然而，前代主流方法（如 **RF-Pose3D**、**mm-Pose**）普遍停留在**信号/输出层直接回归（Signal-Level Direct Mapping）**——把水平与垂直射频热力图喂入卷积编码器后，直接用关节点欧氏距离或置信热图损失反向传播硬训，暴露出严重的结构失配瓶颈：

1. **射频反射分布与人体运动学流形的拓扑鸿沟**：原始射频信号（经波束形成后的水平距离-方位热力图 $\mathbf{S}^H$ 与垂直距离-俯仰热力图 $\mathbf{S}^V$）本质上是受天线旁瓣、镜面反射和环境多径调制的高维电磁能量场；而三维人体姿态 $\mathbf{Y} \in \mathbb{R}^{J \times 3}$ 是受骨骼刚体拓扑与关节自由度强约束的低维树状几何结构。
2. **末端小反射面关节在硬回归中沦为重灾区**：躯干与髋部雷达散射截面大，直接回归尚能维持 $5 \sim 7\text{ cm}$ 误差；但手腕与脚踝面积小、挥动速度快且频繁遭遇躯干自遮挡或地面多径混叠，信号空间微小扰动对应骨架空间剧烈跳变。在原文实测（Table IV）中，RF-Pose3D 的**手腕与脚踝误差飙升至 $15.74\text{ cm}$ 与 $21.10\text{ cm}$**，是躯干误差的 $3 \sim 4$ 倍。

RFPose-OT 的破局逻辑是：**不要逼单路网络一步跨越“电磁能量场 $\to$ 欧氏骨架树”的巨大鸿沟；训练期先把真值三维骨架也编码进潜特征空间，利用最优传输（Optimal Transport, OT）理论求出总搬运成本最低的概率传输矩阵，在潜特征层把射频特征分布有原则地对齐到姿态特征流形上，再解码输出三维坐标。**

---

## 方法拆解

### 1. 训练双流对齐与推理单流轻量化架构

数据采集系统由正交排布的 $77\text{ GHz}$ 频段双视角 FMCW MIMO 毫米波雷达（同步采集水平热力图 $\mathbf{S}^H$ 与垂直热力图 $\mathbf{S}^V$）与多视角光学相机系统组成（多相机三角化重建真实三维人体骨架 $\mathbf{Y} \in \mathbb{R}^{J \times 3}$ 仅作训练监督）。网络严格划分为三大精确子网（核对原文 Table I–III 架构规格）：

```
[训练期: 双域特征编码 + Sinkhorn OT 分布搬运]
  水平射频热图 S^H ─► 6层 Conv 子编码器 ─┐
                                         ├─► 射频特征分布 μ_RF = {f_i^r}_{i=1}^M  ─┐
  垂直射频热图 S^V ─► 6层 Conv 子编码器 ─┘                                          │ 构造代价矩阵 C_{ij}
                                                                                    ├─► Sinkhorn-Knopp 熵正则迭代
  真值 3D 骨架 Y ───► 姿态教师编码器 E_Pose (5层 Conv + 1层 Linear)                 │   求解最优传输计划 P* 与 L_OT
                      ──► 姿态特征分布 ν_Pose = {f_j^p}_{j=1}^N  ───────────────────┘
                                         │ (搬运对齐后的射频特征)
                                         ▼
                      关键点预测器 G_Pose (4层 Linear 全连接网络) ──► 预测 3D 姿态 Ŷ ∈ R^{J × 3} (算 L_pose)

[部署推理期: 彻底裁剪 E_Pose 与 Sinkhorn 算子，零额外推理开销]
  实时射频热图 (S^H, S^V) ──► 已对齐的射频编码器 E_RF (双 6层 Conv) ──► G_Pose (4层 Linear) ──► 实时 3D 骨架 Ŷ
```

- **射频编码器 $E _ {\text{RF}}$**：由两路结构完全对称的并行卷积子编码器组成，每路包含 **$6$ 层卷积层**（配批归一化与非线性激活），分别提取水平与垂直电磁投影的高层空间特征并融合为射频潜特征集合 $\boldsymbol{\mu} _ {\text{RF}} = \lbrace \mathbf{f} _ i^r \in \mathbb{R}^d \rbrace _ {i=1}^{M}$。
- **姿态教师编码器 $E _ {\text{Pose}}$（仅训练期存在）**：包含 **$5$ 层卷积层 + $1$ 层线性全连接层**，将多视角相机提取的三维真值姿态映射为同维度的理想姿态潜特征分布 $\boldsymbol{\nu} _ {\text{Pose}} = \lbrace \mathbf{f} _ j^p \in \mathbb{R}^d \rbrace _ {j=1}^{N}$。
- **三维关键点预测器 $G _ {\text{Pose}}$**：由 **$4$ 层线性全连接层（Linear Layers）** 组成，将对齐到姿态特征流形上的表征直接映射为三维关节点坐标 $\hat{\mathbf{Y}} \in \mathbb{R}^{J \times 3}$。
- **工程部署零负担**：一旦训练完成，$E _ {\text{RF}}$ 的卷积核权重已内化了“向姿态特征分布看齐”的跨域映射，**推理阶段完全卸载 $E _ {\text{Pose}}$ 与 OT 求解器**，在线前向仅需跑两路 $6$ 层卷积 + $4$ 层全连接。

### 2. 熵正则最优传输与可微 Sinkhorn-Knopp 算法推导

把一个 mini-batch（或特征通道切片）内的射频特征集与姿态特征集分别视作经验离散概率测度 $\boldsymbol{\mu} _ {\text{RF}} = \sum _ {i=1}^{M} a _ i \delta _ {\mathbf{f} _ i^r}$ 与 $\boldsymbol{\nu} _ {\text{Pose}} = \sum _ {j=1}^{N} b _ j \delta _ {\mathbf{f} _ j^p}$，其中边缘质量向量满足均匀归一化 $a _ i = \frac{1}{M}$、$b _ j = \frac{1}{N}$（$\sum _ i a _ i = \sum _ j b _ j = 1$）。

1. **成对跨模态代价矩阵（Cost Matrix）**：定义把单位质量从第 $i$ 个射频特征点 $\mathbf{f} _ i^r$ 搬运到第 $j$ 个姿态特征点 $\mathbf{f} _ j^p$ 的单位几何代价 $C _ {ij}$（采用特征空间余弦不相似度或平方欧氏距离）：

$$C _ {ij} = 1 - \frac{\langle \mathbf{f} _ i^r, \mathbf{f} _ j^p \rangle}{\lVert \mathbf{f} _ i^r \rVert _ 2 \, \lVert \mathbf{f} _ j^p \rVert _ 2} \quad \text{（或 } C _ {ij} = \lVert \mathbf{f} _ i^r - \mathbf{f} _ j^p \rVert _ 2^2 \text{）}$$

2. **Kantorovich 熵正则松弛目标**：精确求解线性规划最优传输复杂度高达 $\mathcal{O}(N^3 \log N)$ 且对参数不可微。引入熵正则项 $-\epsilon H(\mathbf{P})$（正则温度 $\epsilon > 0$），在联合耦合多面体 $\Pi(\mathbf{a}, \mathbf{b}) = \lbrace \mathbf{P} \in \mathbb{R} _ {+}^{M \times N} \mid \mathbf{P} \mathbf{1} _ N = \mathbf{a}, \, \mathbf{P}^{\top} \mathbf{1} _ M = \mathbf{b} \rbrace$ 上求解严格凸优化问题：

$$\mathcal{L} _ {\text{OT}}(\boldsymbol{\mu} _ {\text{RF}}, \boldsymbol{\nu} _ {\text{Pose}}) = \min _ {\mathbf{P} \in \Pi(\mathbf{a}, \mathbf{b})} \sum _ {i=1}^{M} \sum _ {j=1}^{N} P _ {ij} C _ {ij} + \epsilon \sum _ {i=1}^{M} \sum _ {j=1}^{N} P _ {ij} \left( \ln P _ {ij} - 1 \right)$$

3. **Sinkhorn-Knopp 矩阵交替缩放可微迭代**：由拉格朗日对偶条件，唯一最优传输计划矩阵具有分解形式 $\mathbf{P}^{\ast} = \operatorname{diag}(\mathbf{u}) \, \mathbf{K} \, \operatorname{diag}(\mathbf{v})$，其中 Gibbs 核矩阵元素为 $K _ {ij} = \exp\left(-\frac{C _ {ij}}{\epsilon}\right)$。从初值 $\mathbf{v}^{(0)} = \mathbf{1} _ N$ 出发，只需执行 $L$ 步纯矩阵-向量乘法交替归一化（每步对网络梯度完全可微）：

$$\mathbf{u}^{(l+1)} = \frac{\mathbf{a}}{\mathbf{K} \mathbf{v}^{(l)}}, \quad \mathbf{v}^{(l+1)} = \frac{\mathbf{b}}{\mathbf{K}^{\top} \mathbf{u}^{(l+1)}} \quad (l = 0, \dots, L-1)$$

（式中分号表示逐元素相除），即得近似最优传输计划 $\mathbf{P}^{(L)} = \operatorname{diag}(\mathbf{u}^{(L)}) \, \mathbf{K} \, \operatorname{diag}(\mathbf{v}^{(L)})$ 及传输距离 $\widehat{\mathcal{L}} _ {\text{OT}} = \sum _ {i, j} P _ {ij}^{(L)} C _ {ij}$。结合三维关节欧氏回归损失，端到端联合训练总目标为：

$$\mathcal{L} _ {\text{total}} = \frac{1}{J} \sum _ {k=1}^{J} \lVert \hat{\mathbf{y}} _ k - \mathbf{y} _ k \rVert _ 2 + \lambda _ {\text{OT}} \, \widehat{\mathcal{L}} _ {\text{OT}}(\boldsymbol{\mu} _ {\text{RF}}, \boldsymbol{\nu} _ {\text{Pose}})$$

### 3. 最小手算算例：$2 \times 2$ Sinkhorn 特征搬运如何揪出跨模态对应关系？

设一个包含 $2$ 个动作样本（样本 1“站立挥手”、样本 2“深蹲”）的微型批次，均匀边缘质量 $\mathbf{a} = [0.5, 0.5]^{\top}, \mathbf{b} = [0.5, 0.5]^{\top}$，熵正则系数取 $\epsilon = 0.25$。设当前射频特征与姿态特征间的代价矩阵为：

$$C _ {11} = 0.25, \quad C _ {12} = 1.00, \quad C _ {21} = 0.75, \quad C _ {22} = 0.25$$

1. **构造 Gibbs 核 $\mathbf{K} = \exp(-\mathbf{C} / 0.25)$**：
   - $K _ {11} = e^{-1} \approx 0.368$，$K _ {12} = e^{-4} \approx 0.018$；
   - $K _ {21} = e^{-3} \approx 0.050$，$K _ {22} = e^{-1} \approx 0.368$。
2. **第 1 轮 Sinkhorn 缩放**（$\mathbf{v}^{(0)} = [1, 1]^{\top}$）：
   - 行和 $\mathbf{K} \mathbf{v}^{(0)} = [0.386, 0.418]^{\top} \implies \mathbf{u}^{(1)} = [0.5 / 0.386, 0.5 / 0.418]^{\top} = [1.295, 1.196]^{\top}$；
   - 列和 $\mathbf{K}^{\top} \mathbf{u}^{(1)} = [0.368 \times 1.295 + 0.050 \times 1.196, \, 0.018 \times 1.295 + 0.368 \times 1.196]^{\top} = [0.536, 0.463]^{\top}$；
   - 更新 $\mathbf{v}^{(1)} = [0.5 / 0.536, 0.5 / 0.463]^{\top} = [0.933, 1.080]^{\top}$。
3. **合成传输计划 $\mathbf{P}^{(1)} = \operatorname{diag}(\mathbf{u}^{(1)}) \, \mathbf{K} \, \operatorname{diag}(\mathbf{v}^{(1)})$**：
   - 对角同语义配对质量：$P _ {11}^{(1)} = 1.295 \times 0.368 \times 0.933 \approx \mathbf{0.445}$，$P _ {22}^{(1)} = 1.196 \times 0.368 \times 1.080 \approx \mathbf{0.475}$；
   - 非对角错配质量：$P _ {12}^{(1)} \approx 0.025$，$P _ {21}^{(1)} \approx 0.056$；
   - 总传输损失 $\widehat{\mathcal{L}} _ {\text{OT}} \approx (0.445 + 0.475) \times 0.25 + 0.025 \times 1.00 + 0.056 \times 0.75 = \mathbf{0.297}$。

对比简单逐样本 $L _ 2$ 特征蒸馏：Sinkhorn 双重随机矩阵约束（每行每列概率和严格等于 $0.5$）不仅自动把 约 92% 的传输权重聚焦到正确的同姿态对角线上，还利用非对角结构对比排斥相似动作间的特征坍缩（防止所有射频特征挤向同一个均值点），以平滑可微梯度把射频特征整体牵引至姿态流形。

---

## 关键实验与消融

作者自建同步双视角毫米波雷达 + 多视角光学动捕真值平台，在**基础无遮挡室内（Basic Indoor）**、**挡板完全视觉遮挡室内（Occlusion Indoor，额外 $1,180$ 组盲测射频样本）** 与**开阔室外（Outdoor）** 三类真实场景下评测各主要关节及全局平均三维定位误差（**MPJPE，原文单位：cm**，越低越好）。

### 1. 各关节三维姿态精度全面对比（核对原文 Table IV，单位：cm $\downarrow$）

| 测试环境与对比方法 | 鼻子 (Nose) | 颈部 (Neck) | 双肩 (Shoulders) | 双肘 (Elbows) | **手腕 (Wrists)** | 髋部 (Hips) | **双膝 (Knees)** | **脚踝 (Ankles)** | **全局平均 (Overall)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basic — RF-Pose3D** | $8.11$ | **$5.21$** | $7.57$ | $9.92$ | $15.74$ | $6.64$ | $11.31$ | $21.10$ | $11.27$ |
| **Basic — mm-Pose** | $8.19$ | $5.30$ | $7.23$ | $9.67$ | $15.29$ | **$6.20$** | $10.83$ | $19.04$ | $10.72$ |
| **Basic — RFPose-OT（本文）** | **$7.90$** | $6.14$ | **$6.76$** | **$7.99$** | **$11.67$** | $6.39$ | **$8.34$** | **$12.60$** | **$8.68$** |
| **Occlusion — RFPose-OT（挡板遮挡）** | **$7.85$** | **$6.42$** | **$6.78$** | **$7.90$** | **$11.41$** | **$6.82$** | **$9.35$** | **$14.05$** | **$9.07$** |

### 2. 实验数据背后的核心物理结论

1. **攻克末端小关节长尾误差是最大胜负手**：在基础室内场景，RFPose-OT 将全局误差较 RF-Pose3D 与 mm-Pose 分别大幅降低 **23.0%**（$11.27 \to 8.68\text{ cm}$）与 **19.0%**（$10.72 \to 8.68\text{ cm}$）。拆解到具体部位可见，收益最惊人的是回波最微弱的四肢远端——**脚踝误差从 $21.10\text{ cm}$ 砍到 $12.60\text{ cm}$（直降 $8.50\text{ cm}$ / -40.3%），手腕误差从 $15.74\text{ cm}$ 压到 $11.67\text{ cm}$（-25.9%），双膝误差从 $11.31\text{ cm}$ 压到 $8.34\text{ cm}$（-26.3%）**。这直接验证了：潜特征层的 OT 流形对齐赋予了模型极强的全身结构相关性先验，当末端反射被多径污染时仍能靠躯干-肢体联合分布准确锚定手脚。
2. **穿挡板遮挡仅微退化 $0.39\text{ cm}$**：在雷达前架设不透明挡板完全阻断光学视线（$1,180$ 组遮挡测试集）时，视觉相机彻底致盲，而毫米波穿透挡板后经已对齐的 $E _ {\text{RF}}$ 提取特征，全局 MPJPE 保持在 **$9.07\text{ cm}$**（手腕甚至达 $11.41\text{ cm}$），相对无遮挡状态仅轻微上升 4.5%。
3. **室外开阔空间泛化（原文 Fig. 6–7）**：室外无墙壁封闭多径，反射背景分布与室内截然不同；定性骨架重建与连续运动轨迹跟踪证实，经 OT 提纯的射频特征聚焦于人体本征散射而非记忆室内墙面多径，在户外开阔场地依然保持连贯稳定的三维步态还原。

---

## 失效边界与工程代价

1. **跨全新异构房间的无监督泛化仍受多径偏移制约**：训练期 Sinkhorn OT 对齐的是“已采训练环境下的射频特征 $\leftrightarrow$ 真实姿态特征”；若直接部署到金属家具密集、多径干扰模式剧变的全新陌生房间而不做任何目标域数据采集，前端卷积编码器 $E _ {\text{RF}}$ 提取的特征本身发生协变量偏移，仍会出现一定程度的精度退化。
2. **训练期 Sinkhorn 超参数与 Batch 规模敏感性**：熵正则系数 $\epsilon$ 过大会退化为均匀模糊平均传输（丧失局部结构区分力），$\epsilon$ 过小则导致 $\exp(-C _ {ij} / \epsilon)$ 数值下溢梯度爆炸；同时经验分布对齐质量依赖足够大的训练 mini-batch 样本数以覆盖多样姿态模态（尽管这一代价仅限离线训练期，不影响在线推理）。
3. **多人近距交错遮挡下的信号混叠**：本文主攻单人及清晰分离场景下的高精度特征对齐；当多人在近距离拥抱、擦肩交错时，水平与垂直热力图上的反射能量斑块发生非线性相干混叠，缺乏类似 [RFMask](/papers/rfmask/) 的显式实例级 RPN 检测分离机制会导致跨人关节错位。

---

## 技术谱系与导读关联

- **从跨模态硬回归到分布对齐与生成式去噪的三代演进**：把本站导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) 中的射频三维人体姿态论文串联起来，可以清晰看到方法论的三次跃迁：
  1. **第一代（信号层判别式直接回归）**：MIT [RF-Pose](/papers/rf-pose-through-wall/) / RF-Pose3D 与 [Person-in-WiFi](/papers/person-in-wifi/)，证明了用视觉相机跨模态监督射频网络的可行性，但受制于跨域拓扑鸿沟，手脚末端误差偏大（$\sim 15 \sim 21\text{ cm}$）；
  2. **第二代（潜特征层最优传输流形对齐）**：本文 **RFPose-OT**（中科大团队，与同组做二维稠密剪影的 [RFMask](/papers/rfmask/) 互补），引入 Sinkhorn 最优传输在特征层显式消除电磁分布与人体骨架流形的结构差异，且推理期零额外计算负担；
  3. **第三代（多步条件扩散生成与可穿戴网格重建）**：[mmDiff](/papers/mmdiff/)（CVPR 2024）进一步把点云姿态估计变成 $25$ 步条件扩散生成以应对整截肢体点云归零，而 [Argus](/papers/argus-mmego/)（SenSys 2024）则把传感器微缩至双耳磁吸配件直接回归 $6890$ 顶点的三维 SMPL 人体网格。

---

## 原文信息

- **标题**：RFPose-OT: RF-Based 3D Human Pose Estimation via Optimal Transport Theory
- **作者**：Cong Yu, Dongheng Zhang, Zhi Wu, Zhi Lu, Chunyang Xie, Yang Hu, Yan Chen（中国科学技术大学 USTC）
- **期刊**：IEEE Transactions on Circuits and Systems for Video Technology (TCSVT), 2023
- **链接**：[arXiv:2301.13013](https://arxiv.org/abs/2301.13013)

```bibtex
@article{yu2023rfposeot,
  title   = {RFPose-OT: RF-Based 3D Human Pose Estimation via Optimal Transport Theory},
  author  = {Yu, Cong and Zhang, Dongheng and Wu, Zhi and Lu, Zhi and Xie, Chunyang and Hu, Yang and Chen, Yan},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)},
  year    = {2023},
  url     = {https://arxiv.org/abs/2301.13013}
}
```
