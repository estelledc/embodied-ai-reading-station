---
title: SpatialVLA
slug: spatialvla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2501.15830'
venue: arXiv
year: 2025
era: frontier
num: 121
generated_at: 2026-07-01T00:00:00.000Z
---

# SpatialVLA：用单目 Ego3D 位置编码与自适应高斯动作网格打通三维空间跨本体迁移

## 一句话总结（TL;DR）

SpatialVLA 针对主流 2D VLA 缺乏三维几何深度感知、且 7 维均匀线性动作分箱浪费分辨率并阻碍跨机器人迁移的两大表示缺陷，在 `PaliGemma 2`（约 4B）底座上同时改造输入与输出表征：输入端通过单目度量深度估计构建无需相机-机械臂外参标定的 **Ego3D 位置编码**，输出端将平移/旋转解耦至极坐标后按经验高斯分布等概率分位数构建 **自适应动作网格（Adaptive Action Grids）**。在 **110 万条**真实机器人轨迹上预训练后，SpatialVLA 在 [SimplerEnv](/papers/simpler-env/)（Google Robot 零样本 71.9% / 微调 75.1%，WidowX 零样本 34.4%）与 [LIBERO](/papers/libero/)（均值 **78.1%**，空间子集 **88.2%**）上全面刷新开源 VLA 表现。

- **无需深度相机与手眼外参标定的相机自中心 3D 注入**：用单目深度网络 `ZoeDepth` 反投影像素坐标得到相机坐标系下的三维点 $(X, Y, Z)$，经正弦高频编码叠加到 `SigLIP` 2D 视觉块上，既保留海量纯 RGB 数据兼容性，又赋予策略真实的物理距离感。
- **高斯分位数自适应分箱 + 极坐标紧凑动作 Token**：顺应机器人动作“高频毫米级微调、低频大幅挥臂”的钟形统计规律，把词表分辨率密集分配给零点附近精细操作区间，并将每步 7 个独立动作 token 压缩为“3D 平移网格 + 3D 旋转网格 + 夹爪”共 **3 个空间动作 token**。
- **支持新机器人免重训词表的动态重划格**：迁移到运动范围与控制频率迥异的新机械臂时，只需统计新本体少量数据的动作均值与方差即可重新映射高斯网格边界，直接复用预训练空间动作语义。

---

## 场景与核心痛点

以 [RT-2](/papers/rt-2/)、[Octo](/papers/octo/) 和 [OpenVLA](/papers/openvla/) 为代表的通用机器人策略在跨视角、跨本体（Cross-Embodiment）部署时，受困于输入端与输出端双重几何失配（论文 Section 1 & Section 2）：

1. **纯 2D 视觉块丢失深度尺度且跨焦距视角脆弱**：标准 VLA 直接把 `SigLIP` / `DINOv2` 提取的 $16 \times 16$ 二维图像块拼上序列下标喂入 LLM。不同机器人的相机安装倾角、距离与焦距千差万别——在焦距较短的广角腕部相机里占 40 像素宽的杯子，与长焦第三人称相机里占 40 像素宽的杯子真实物理距离相差数倍，纯 2D 模型被迫死记特定机位像素偏置，换机位即抓空；而显式点云路线（如 [3D-VLA](/papers/3d-vla/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/)）又强依赖硬件深度传感器与精密手眼外参标定（Camera-to-Robot Extrinsics），无法利用 [Open X-Embodiment](/papers/open-x-embodiment/) 中大量无外参纯 RGB 历史数据。
2. **均匀线性分箱严重浪费精细操作分辨率**：[OpenVLA](/papers/openvla/) 将每个动作维度的 $[-1, 1]$ 归一化区间一刀切为 **256 个等宽分箱**。然而真实操作轨迹中超过 $80\%\text{–}90\%$ 的时间步集中在目标附近的毫米级对准与插接微调，大跨度挥臂只占极少数尾部样本。等宽分箱把大量词表槽位空耗在罕见大位移区，导致零点附近分箱过粗、插孔与叠块频频撞边。
3. **7 维逐轴独立 Token 化割裂三维运动方向且拖慢自回归**：把 $(\Delta x, \Delta y, \Delta z)$ 拆成 3 个独立一维标量依次自回归输出，既人为割裂了三维空间运动矢量的“方向-步幅”几何耦合，又迫使 LLM 每步串行解码 7 个 token（若预测 4 步动作块则高达 28 个 token）。

---

## 方法拆解

### 1. 端到端模型架构与张量链路（论文 Section 3, Figure 2）

SpatialVLA（开源标准版 `spatialvla-4b-224-pt`）以 **`PaliGemma 2`**（`SigLIP` 视觉编码器 + `Gemma-2` 语言主干，总计约 3.5B–4B 参数）为骨架，附加冻结的单目度量深度网络 `ZoeDepth` 与自适应空间动作编解码器：

| 组件模块 | 核心算子与配置 | 输入张量形状 | 输出张量形状与物理含义 |
| :--- | :--- | :---: | :--- |
| **2D 语义视觉分支** | `SigLIP` ViT（patch 大小 $14 \times 14$） | RGB 图像 $\mathbf{I} \in \mathbb{R}^{3 \times 224 \times 224}$ | 二维语义块特征 $\mathbf{F} _ {\text{2D}} \in \mathbb{R}^{256 \times d _ {v}}$ |
| **单目度量深度分支** | 预训练 `ZoeDepth` + 针孔反投影 | 同一 RGB 图像 $\mathbf{I} \in \mathbb{R}^{3 \times 224 \times 224}$ | 像素级度量深度 $\mathbf{D} \in \mathbb{R}^{224 \times 224}$（米）$\to$ 相机系 3D 点云 |
| **Ego3D 位置编码器** | 块级池化 + 多频正弦编码 + MLP | 每块三维均值/网格点 $\mathbf{P} _ {\text{ego}} \in \mathbb{R}^{256 \times 3}$ | 自中心三维几何嵌入 $\mathbf{E} _ {\text{Ego3D}} \in \mathbb{R}^{256 \times d _ {v}}$ |
| **VLM 多模态主干** | `PaliGemma 2`（在 **1.1M** 轨迹预训练） | $(\mathbf{F} _ {\text{2D}} + \mathbf{E} _ {\text{Ego3D}})$ + 指令文本 token | 自回归预测每步 **3 个空间动作网格 token**（动作块长 $H = 4$ 时共 12 个） |
| **自适应动作反量化器** | 高斯分位数三维网格查表 + 极坐标逆变换 | 离散 token $(a _ {\text{trans}}, a _ {\text{rot}}, a _ {\text{grip}})$ | 连续 7-DoF 动作 $(\Delta x, \Delta y, \Delta z, \Delta r, \Delta p, \Delta y, g)$ |

整体前向与反向解码计算图如下：

```text
单目 RGB 图像 I ∈ R^{3 × 224 × 224}
  ├──► SigLIP 视觉编码器 (16×16 网格) ──────────────────────────► 2D 语义特征 F_2D ∈ R^{256 × d_v}
  │                                                                                │
  └──► ZoeDepth 度量深度估计 ──► D(u,v) ∈ R^{224 × 224} (单位: m)                  ▼ 逐元素相加注入 3D 几何!
         └── 相机内参反投影 (无需手眼外参!) ──► (X, Y, Z) ──► Sinusoidal+MLP ──► + E_Ego3D ∈ R^{256 × d_v}
                                                                                   │
自然语言指令 l ("把绿色积木叠到黄色积木上") ──► 文本嵌入 E_txt ────────────────────┼─► PaliGemma-2 主干 (~4B)
                                                                                   │
                                ┌──────────────────────────────────────────────────┘
                                ▼ 自回归输出紧凑空间动作块 (每步仅需 3 个 Token, H=4 步共 12 个 Token)
             [ 3D 平移网格 Token a_trans ,  3D 旋转网格 Token a_rot ,  夹爪 Token a_grip ] × H
                                │
                                ▼ 反查目标本体高斯分位数网格 (Adaptive Action Grids) + 球坐标转笛卡尔坐标
             连续控制指令 (Δx, Δy, Δz [m],  Δroll, Δpitch, Δyaw [rad],  gripper ∈ {0,1})
```

### 2. 核心数学机制：Ego3D 反投影编码与高斯分位数自适应空间网格

#### （1）免外参的相机自中心 Ego3D 位置编码（论文 Section 3.2）

为什么跨数据集预训练不能转换到机器人基座世界坐标系（Robot Base Frame）？因为 [Open X-Embodiment](/papers/open-x-embodiment/) 与 [RH20T](/papers/rh20t/) 等二十余个子数据集中，绝大多数**根本没有记录精准的相机到机械臂基座外参矩阵 $\mathbf{T} _ {\text{cam} \to \text{base}}$**。SpatialVLA 的核心取舍是：**以当前相机光心自身为三维原点（Egocentric Camera Frame）**建立统一度量空间。

给定像素坐标 $(u, v)$、`ZoeDepth` 预测的度量深度值 $Z = d(u, v)$（单位：米）以及相机内参 $(f _ {x}, f _ {y}, c _ {x}, c _ {y})$（数据集中已知则直接读取，未知则由图像尺寸按标准视场角估计），针孔相机反投影直接给出该像素在相机三维空间中的真实物理坐标 $(X, Y, Z)$（或等价转换为球面极坐标 $(r, \theta, \phi)$）：

$$Z = d(u, v), \qquad X = \frac{(u - c _ {x}) \cdot Z}{f _ {x}}, \qquad Y = \frac{(v - c _ {y}) \cdot Z}{f _ {y}}$$

对每个 $14 \times 14$ 图像块内的三维坐标聚合后，经多频正弦位置映射 $\gamma(\cdot)$ 与两层 MLP 投影到与 `SigLIP` 相同的通道维度 $d _ {v}$，直接以残差相加方式注入视觉特征：

$$\tilde{\mathbf{F}} _ {v} = \mathbf{F} _ {\text{2D}}(\mathbf{I}) + \operatorname{MLP}\!\left(\gamma(X, Y, Z)\right) \in \mathbb{R}^{256 \times d _ {v}}$$

如此一来，无论使用广角镜头还是长焦镜头，“位于镜头右前方 $10\text{ cm}$、距离 $40\text{ cm}$ 处的杯柄”在 $\tilde{\mathbf{F}} _ {v}$ 中获得完全一致的三维度量编码。

#### （2）极坐标解耦与高斯 CDF 自适应动作网格（论文 Section 3.3）

在输出端，SpatialVLA 先将笛卡尔三维平移增量 $\Delta \mathbf{p} = (\Delta x, \Delta y, \Delta z)$ 解耦为**运动方向角 $(\phi, \theta)$** 与**运动步幅 $r$** 的球面极坐标表示（使模型把“往哪走”和“走多远”拆开学习）：

$$r = \sqrt{\Delta x^{2} + \Delta y^{2} + \Delta z^{2}}, \qquad \theta = \arccos\!\left(\frac{\Delta z}{r + \varepsilon}\right) \in [0, \pi], \qquad \phi = \operatorname{atan2}(\Delta y, \Delta x) \in [-\pi, \pi)$$

接着，针对连续动作分量 $x$（如距离幅值或各旋转角分量 $\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}$）在多机器人语料中高度集聚于小幅微调区的分布特征，论文用经验高斯分布 $\mathcal{N}(\mu, \sigma^{2})$ 拟合训练轨迹统计量。记标准正态分布的累积分布函数（CDF）为 $\Phi(z) = \frac{1}{\sqrt{2\pi}} \int _ {-\infty}^{z} e^{-t^{2}/2}\,\mathrm{d}t$，若要将变量划分为 $B$ 个离散分箱，不再等间距切分，而是按 **CDF 等概率分位数**确定第 $k$ 条分箱边界 $b _ {k}$：

$$b _ {k} = \mu + \sigma \cdot \Phi^{-1}\!\left(\frac{k}{B}\right), \qquad k = 1, 2, \dots, B - 1$$

每个分箱在经验高斯分布下恰好承载 $1 / B$ 的等量样本概率质量：概率密度越高的零点精细微调区，相邻边界 $b _ {k+1} - b _ {k}$ 越窄（分辨率极高）；密度极低的边缘大幅挥臂区，分箱自动放宽。

最后，将三维平移的三个离散分箱索引 $(i _ {\phi}, i _ {\theta}, i _ {r}) \in \lbrace 0, \dots, B _ {\phi}-1 \rbrace \times \lbrace 0, \dots, B _ {\theta}-1 \rbrace \times \lbrace 0, \dots, B _ {r}-1 \rbrace$ 展平组合为**单个三维平移空间网格 Token**（$a _ {\text{trans}} = i _ {\phi} B _ {\theta} B _ {r} + i _ {\theta} B _ {r} + i _ {r}$），同理将三维旋转组合为**单个三维旋转网格 Token** $a _ {\text{rot}}$，外加二值夹爪 Token $a _ {\text{grip}}$。单步动作仅占 **3 个词表槽位**（对比 OpenVLA 的 7 个 token 缩短 $57\%$ 解码步数）；下游迁移至新机器人时，直接用新机器人的 $(\mu _ {\text{new}}, \sigma _ {\text{new}})$ 重算上式分箱边界 $b _ {k}^{\text{new}}$ 即可完成动作空间无损对齐！

### 3. 最小手算算例：高斯分位数网格 vs 均匀分箱的毫米级精度增益与反投影不变量

1. **同样 $B = 16$ 个分箱，零点精细插接分辨率差多少？**
   设某机械臂单步位移范围在 $[-0.10\text{ m}, +0.10\text{ m}]$（$\pm 100\text{ mm}$），实测轨迹分布近似服从 $\mu = 0, \sigma = 0.020\text{ m}$（即 $\sigma = 20\text{ mm}$，$95.4\%$ 的日常微调落在 $\pm 40\text{ mm}$ 内），给该维度分配 $B = 16$ 个分箱：
   - **传统均匀分箱**：每个格子宽度固定为 $200\text{ mm} / 16 = \mathbf{12.50\text{ mm}}$。凡是小于 $\pm 6.25\text{ mm}$ 的精密对孔微调全部被量化成同一个零值箱，量化死区超半厘米；
   - **高斯 CDF 自适应网格**：考察紧贴零点中心右侧的第一个分箱（分位数从 $8/16 = 0.5000$ 到 $9/16 = 0.5625$）。查标准正态逆函数得 $\Phi^{-1}(0.5000) = 0$，$\Phi^{-1}(0.5625) \approx 0.1573$。代入边界公式得 $b _ {8} = 0\text{ mm}$，$b _ {9} = 0 + 20\text{ mm} \times 0.1573 = \mathbf{3.15\text{ mm}}$！
   - **直观对比**：一分钱词表预算没多花（同为 16 个分箱），零点核心操作区的空间量化分辨率直接从 $12.50\text{ mm}$ 提升至 **$3.15\text{ mm}$（精细度暴增 $3.97\times$）**，而尾部第 15 到第 16 箱（分位数 $0.875 \to 0.9375$，$\Phi^{-1}$ 从 $1.150$ 到 $1.534$）自动放宽至 $20 \times (1.534 - 1.150) = 7.68\text{ mm}$ 及无界外侧箱以覆盖快速挥臂。
2. **跨相机焦距的 Ego3D 坐标不变性验证**：设目标杯子真实位于相机正右方 $X = +0.10\text{ m}$、深度 $Z = 0.40\text{ m}$、等高 $Y = 0\text{ m}$（图像中心 $c _ {x} = c _ {y} = 112$）：
   - 在焦距 $f _ {x} = 224\text{ px}$ 的相机 A 中，杯子成像在像素 $u _ {A} = 112 + 224 \times (0.10 / 0.40) = \mathbf{168\text{ px}}$（偏右第 12 列 patch）；
   - 换到广角相机 B（焦距减半 $f _ {x}' = 112\text{ px}$），同一个物理位置的杯子跳到了像素 $u _ {B} = 112 + 112 \times (0.10 / 0.40) = \mathbf{140\text{ px}}$（偏右第 10 列 patch）；
   - 纯 2D VLA 看到特征偏移了 28 像素，而 Ego3D 反投影对相机 B 计算 $(140 - 112) \times 0.40 / 112 = \mathbf{+0.10\text{ m}}$，给该视觉块打上的三维坐标签依然精确等于 $(+0.10, 0.00, 0.40)\text{ m}$！

---

## 关键实验与消融

SpatialVLA 先在来自 [Open X-Embodiment](/papers/open-x-embodiment/) 与 [RH20T](/papers/rh20t/) 的 **110 万条（1.1M）**多本体真实机器人轨迹上完成通用预训练，随后在两大主流仿真基准与多款真机平台上测试零样本控制与微调迁移能力。

### 1. SimplerEnv 跨本体零样本与微调评测（论文 Table 1 & Table 2）

在 [SimplerEnv](/papers/simpler-env/) 的 Google Robot 与 WidowX（[BridgeData V2](/papers/bridgedata-v2/) 域）两大评测集上，SpatialVLA 展现出极强的开箱即用空间泛化能力：

- **Google Robot 评测（Table 1）**：在考察真实-仿真像素级对齐的 **Visual Matching（零样本预训练直接测）** 上，SpatialVLA 平均成功率达 **71.9%**；在跨背景、光照、桌面纹理剧烈变化的 **Variant Aggregation（微调/域内）** 上平均成功率进一步达到 **75.1%**，大幅抛离 7B `OpenVLA`、`RT-1-X` 与 `Octo`。
- **WidowX 机器人 4 项桌面操作对比（Table 2）**：

| 策略模型 | Put Carrot on Plate | Stack Green on Yellow | Put Eggplant in Basket | 综合平均成功率 |
| :--- | :---: | :---: | :---: | :---: |
| `RT-1-X`（零样本） | 16.7% | 0.0% | 20.8% | **1.1%**（跨配置均值） |
| [Octo-Base](/papers/octo/)（零样本） | 34.7% | 12.5% | 52.8% | **16.0%** |
| [OpenVLA-7B](/papers/openvla/)（零样本） | 4.1% | 0.0% | 33.3% | **1.0%**（部分视角严重退化） |
| `RoboVLM`（微调） | 54.2% | 29.2% | 25.0% | **31.3%** |
| **SpatialVLA（零样本预训练直测）** | 25.0% | **20.8%** | **41.7%** | **34.4%** |
| **SpatialVLA（目标域微调）** | 20.8% | 16.7% | 29.2%（特定子项达 100%） | **42.7%（变体聚合达 62.5%）** |

注意在极吃三维高度对齐的 `Stack Green Block on Yellow Block`（叠积木）任务上，`RT-1-X` 与 `OpenVLA-7B` 零样本全部挂零（$0.0\%$），而 `SpatialVLA` 零样本直接拿下 **20.8%**，整体零样本均值（**34.4%**）甚至超过了经过微调的 `RoboVLM`（31.3%）。

### 2. LIBERO 四大任务套件微调对比（论文 Table 3）

在 Franka 机械臂 [LIBERO](/papers/libero/) 基准的 4 个 10 任务子集（重点考察空间布局变化 `Spatial`、新物体 `Object`、新目标 `Goal` 与长程组合 `Long`）上：

| 模型 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | 四套总平均成功率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [Diffusion Policy](/papers/diffusion-policy/)（从零训） | 78.3% | **92.5%** | 68.3% | 50.5% | 72.4% |
| [Octo](/papers/octo/)（微调） | — | — | — | — | 约 65.2% |
| [TraceVLA](/papers/tracevla/)（7B 微调） | 84.6% | 85.2% | 75.1% | 54.1% | 74.8% |
| [OpenVLA](/papers/openvla/)（7B 微调） | 84.7% | 88.4% | **79.2%** | 53.7% | 76.5% |
| **SpatialVLA（~4B 微调，本文）** | **88.2%** | 89.9% | 78.6% | **55.5%** | **78.1%** |

参数量仅约 4B 的 `SpatialVLA` 总均分（**78.1%**）反超 7B 的 `OpenVLA`（76.5%）与 `TraceVLA`（74.8%），其中在专门考核物体三维相对方位变化的 **`LIBERO-Spatial` 上跃升至 88.2%（领先 OpenVLA +3.5 个百分点）**，直接印证了 Ego3D 几何注入的针对性收益。

### 3. 核心消融与真机跨本体实验（论文 Section 4.3 & Section 4.4）

1. **双模块正交消融**：在相同 `PaliGemma 2` 底座与预训练数据下，单独剥离 `Ego3D 位置编码` 退回纯 2D `SigLIP` 特征会导致涉及高度判断、遮挡抓取与相机机位偏移的任务大幅掉点；单独将 `自适应动作网格` 退回 7 维独立均匀分箱，则既拖慢动作 token 解码速度，又显著削弱新机械臂少样本微调收敛速度——证实“输入 3D 化”与“输出自适应离散化”各自独立贡献涨点。
2. **真机跨机械臂与变化机位迁移**：在真实单臂/不同夹爪构型机器人上改变相机架设高度与俯仰角，或在仅有少量演示的新本体上重拟合高斯动作网格微调，SpatialVLA 均显著优于固定 256 均匀分箱的 2D VLA。

---

## 失效边界与工程代价

1. **透明、高反光与无纹理表面的单目深度塌陷**：Ego3D 的三维坐标 $X, Y, Z$ 全部乘在单目深度估计器 `ZoeDepth` 输出的 $Z = d(u, v)$ 之上。面对透明玻璃水杯、镜面不锈钢锅具、纯白桌面或强逆光阴影时，单目深度网络极易预测出穿透桌面或漂浮半空的伪深度 $\hat{Z}$，不仅深度维错乱，连横向物理尺寸 $X, Y$ 也会按比例同步失真，此时可靠性明显不如硬件双目/结构光 RGB-D 传感器。
2. **每帧双视觉塔（`SigLIP` + `ZoeDepth`）的额外算力与显存税**：虽然省去了硬件深度相机，但代价转嫁到了机载 GPU——每一次控制循环除运行 3.5B–4B 的 `PaliGemma 2` 外，前端还必须串行或并行跑一趟稠密深度预测网络 `ZoeDepth`（基于重型 ViT 编码-解码器），增加约 $15\text{–}30\text{ ms}$ 预处理延迟与额外数 GB 显存开销。
3. **非标裁剪图像或鱼眼镜头的内参估计偏差**：对于未记录真实内参的互联网/开源机器人视频，按默认视场角估算 $(f _ {x}, f _ {y}, c _ {x}, c _ {y})$ 在标准针孔镜头上近似尚可；一旦遇到经过非对称偏心裁剪（Off-center Crop）的画面或大畸变手腕鱼眼镜头，主点 $(c _ {x}, c _ {y})$ 与线性针孔模型失效会导致反投影点云发生系统性球面翘曲。
4. **三维联合离散网格的词表组合爆炸与残余量化台阶**：将 $(\phi, \theta, r)$ 三个维度打包成单一三维网格 token 时，总词表槽位数等于三轴分箱数的乘积 $B _ {\phi} \times B _ {\theta} \times B _ {r}$。受限于 LLM 扩展词表容量（通常控制在数千至上万 token 以内），每根轴只能分到十几至几十个分箱；尽管高斯分位数把精度集中到了零点附近，它本质上仍是**分段常数离散量化**，在高速平滑跟踪或亚毫米力控柔顺装配上不如连续流匹配（如 [π0](/papers/pi0/)、[EO-1](/papers/eo-1/)）平滑（这一局限也促使同团队后续在 [EO-1](/papers/eo-1/) 中转向连续 Rectified Flow 动作头）。

---

## 技术谱系与导读关联

- **3D 具身感知两条路线的折中锚点**：一边是完全不显式建 3D、全靠 2D ViT 硬悟的 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/)（数据最广但空间感脆弱）；另一边是要求完整点云/体素输入与精确外参标定的 [3D-VLA](/papers/3d-vla/) / [3D Diffusion Policy](/papers/3d-diffusion-policy/)（几何极准但吃不到海量纯 RGB 数据）。**SpatialVLA** 用“单目估计度量深度 + 免外参相机自中心 3D 位置编码”在两者之间架起了兼顾百万级 RGB 预训练与显式三维几何的桥梁。
- **动作离散化技术演进对照**：
  - 均匀一维独立分箱（[RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）$\to$ 按高斯统计分位数划分的极坐标三维空间网格（**SpatialVLA**）$\to$ 端到端学习残差量化码本（[VQ-BeT](/papers/vq-bet/)）与跨本体共享向量量化通用动作词典（[Universal Actions / UniAct](/papers/universal-actions/)）$\to$ 频域 DCT 压缩动作 token（[π0-FAST](/papers/pi0-fast/)）。
- **团队后续演进**：SpatialVLA 核心作者团队（上海 AI Lab 等）随后进一步将空间推理、交错图文问答与连续流匹配统一进单主干具身基座 **[EO-1](/papers/eo-1/)**。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)** 中“空间几何与动作表征增强”主线。

---

## 原文信息

- **论文标题**：SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model
- **作者**：Delin Qu, Haoming Song, Qizhi Chen, Yuanqi Yao, Xinyi Ye, Yan Ding, Zhigang Wang, Jiayuan Gu, Bin Zhao, Dong Wang, Xuelong Li（上海人工智能实验室、西北工业大学等）
- **发表年份**：arXiv Preprint, 2025（2025 年 1 月公开）
- **论文链接**：https://arxiv.org/abs/2501.15830
- **项目与开源代码**：https://spatialvla.github.io/

```bibtex
@article{qu2025spatialvla,
  title   = {SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model},
  author  = {Qu, Delin and Song, Haoming and Chen, Qizhi and Yao, Yuanqi and Ye, Xinyi and Ding, Yan and Wang, Zhigang and Gu, Jiayuan and Zhao, Bin and Wang, Dong and Li, Xuelong},
  journal = {arXiv preprint arXiv:2501.15830},
  year    = {2025},
  url     = {https://arxiv.org/abs/2501.15830}
}
```
