---
title: "3DRIMR: 3D Reconstruction and Imaging via mmWave Radar based on Deep Learning"
slug: 3drimr
topic: rf
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2108.02858"
venue: IPCCC
year: 2021
era: classic
num: 87
generated_at: 2026-07-01
---

# 3DRIMR：基于两级条件 GAN 的少快照毫米波雷达三维点云重建

## 一句话总结（TL;DR）

3DRIMR 利用两级条件生成对抗网络（3D 雷达强度体到 2D 深度图的卷积生成器 $G _ {\text{r2i}}$ + 多视角粗点云到稠密平滑点云的 PointNet 生成器 $G _ {\text{p2p}}$），将商用 $60\text{ GHz}$ 单芯片毫米波雷达每个视角的采样量从传统合成孔径的 $64$ 张快照压缩至 $2$ 张快照，在抑制多径鬼影错误点的同时还原出完整三维物体几何（汽车测距误差 $16\text{ cm}$、朝向误差 $4.8^\circ$，Chamfer 距离较无判别器基线降低 32.2%）。

---

## 场景与核心痛点

在火场浓烟、粉尘弥漫或完全黑暗的室内搜救场景中，RGB 相机因缺光或烟雾遮挡失效，近红外激光雷达（LiDAR，波长 $\lambda \approx 905 \sim 1550\text{ nm}$）因烟尘微粒（粒径 $1 \sim 100\text{ }\mu\text{m}$）引发剧烈米氏散射而把近处烟团误判为实体障碍。工作在 $60\text{ GHz}$（波长 $\lambda = 5.0\text{ mm}$）的毫米波调频连续波（FMCW）雷达瑞利散射截面与 $\lambda^{-4}$ 成正比，能低损耗穿透浓烟与灰尘，但直接用商用单芯片毫米波雷达重建物体三维形状面临四项物理障碍：

1. **原生角分辨率极低**：单芯片天线孔径仅厘米级，方位与俯仰波束宽达 $15^\circ$ 量级，三维回波强度图把物体边缘糊成宽主瓣与旁瓣团块。
2. **镜面反射导致大片表面缺失（Specularity）**：日常金属车身与光滑盒面起伏远小于 $\lambda / 8 \approx 0.625\text{ mm}$，电磁波遵循严格镜面反射；只有法向量恰好指向雷达的局部小面片才能返回能量，其余倾斜表面在强度图中呈空洞。
3. **多径虚像产生系统性错误点（Multipath Ghost Points）**：电磁波在地面、墙面与目标表面之间二次反弹后才回到接收阵列，飞行路径变长且波达方向偏移，在真实物体外侧凭空生成整片系统性假点。
4. **传统合成孔径（SAR）扫描耗时过长**：前作 HawkEye（CVPR 2020）沿俯仰方向机械滑轨密集采集 $64$ 张 SAR 快照来换取角分辨率，单次扫描耗时数分钟，且输出止步于单视角二维深度图；而视觉点云补全网络（如 PCN）默认输入点云是“干净真值的残缺子集”，面对毫米波雷达携带的系统性多径假点会连同鬼影一并拟合。

3DRIMR 的目标是：**每个视角仅采集 $2$ 张毫米波快照（省去慢速稠密 SAR），先在规则网格域生成高分辨率二维深度图，再融合 $k = 4$ 个视角的反投影粗点云，剔除系统性鬼影点并补全出稠密平滑的三维物体点云。**

---

## 方法拆解

### 1. 信号处理与两级架构全景

系统硬件采用 TI **IWR6843ISK**（$60 \sim 64\text{ GHz}$ 单芯片毫米波雷达）配合 **DCA1000EVM** 原始数据采集卡。整体数据流把规则网格上的局部卷积推理与无序点集上的全局几何修正解耦为两级条件 GAN：

```
每个视角仅 2 张 FMCW 快照 (TI IWR6843ISK, 60 GHz)
  │
  ▼  3D FFT (Range + Azimuth + Elevation) + 球坐标转笛卡尔重采样
三维雷达强度体 m_r ∈ R^{64 × 64 × 256}  (方位 × 俯仰 × 距离, 含旁瓣模糊与多径鬼影)
  │
  ▼  Stage 1: G_r2i (6层 3D Conv 编码 + 距离维 Top-8 跳连 + 9层 2D Deconv 解码)
  │           对抗判别器 D_r2i + L1 像素损失 + VGG 感知损失
k = 4 个视角的二维深度图 ĝ_{2d, i} (i = 1..4)
  │
  ▼  相机内参/外参三维反投影与多视角并集拼接
合并粗点云 P_r ∈ R^{n × 3}  (表面不连续、稀疏且夹杂系统性鬼影错点)
  │
  ▼  Stage 2: G_p2p (双层堆叠 PointNet 全局-局部编码 + 3层 FC 解码)
  │           双流判别器 D_p2p + Chamfer 距离损失 + 体素化 IoU 损失
稠密平滑三维点云 P̂ ∈ R^{m × 3}
```

### 2. 前置物理链路：为什么砍掉 32 倍快照后距离维依然精准？

FMCW 雷达发射扫频带宽为 $B$、时长为 $T _ c$ 的线性调频 Chirp 信号，目标回波混频后的差频为 $f _ b = \frac{2 B R}{c T _ c}$。沿快时间采样轴、水平虚拟阵元轴与俯仰快照轴依次执行三次快速傅里叶变换（3D FFT），再重采样至笛卡尔网格，得到三维雷达强度张量 $\mathbf{m} _ r \in \mathbb{R}^{64 \times 64 \times 256}$（其中 $256$ 为距离维采样格，$64 \times 64$ 为横向与纵向空间维）。

距离分辨率 $\Delta R$ 与角度分辨率 $\Delta \theta$ 遵循截然不同的物理约束：

$$\Delta R = \frac{c}{2 B}, \quad \Delta \theta \approx \frac{\lambda}{L _ {\text{ap}}}$$

**最小数值算例**：取 IWR6843ISK 典型带宽 $B = 3.75\text{ GHz}$、中心频率 $60\text{ GHz}$（$\lambda = 5.0\text{ mm}$）：
- **距离分辨率**：$\Delta R = \frac{3 \times 10^8}{2 \times 3.75 \times 10^9} = 0.04\text{ m} = 4.0\text{ cm}$。它**只取决于单帧扫频带宽 $B$**，与滑轨扫描多少张快照完全无关！因此把 HawkEye 的 $64$ 张快照削减到 $2$ 张快照（采集提速一个数量级以上），雷达沿视线纵深方向依然保有 $4\text{ cm}$ 级的原生测距分辨力。
- **角度分辨率**：快照数削减直接缩短了俯仰合成孔径长度 $L _ {\text{ap}}$，导致角度维严重混叠涂抹。3DRIMR 的破局思路正是“守住高精度的距离维（$256$ bins），用多视角深度预测 + 三维对抗点云网络去补偿低分辨率的角度维”。

### 3. Stage 1：三维雷达强度体到二维深度图（$G _ {\text{r2i}}$ 与 $D _ {\text{r2i}}$）

直接在三维体素网格上生成高分辨率三维形状会导致显存与算力按 $\mathcal{O}(N^3)$ 立方级爆炸。Stage 1 先把单视角三维强度张量 $\mathbf{m} _ r \in \mathbb{R}^{64 \times 64 \times 256}$ 压缩翻译为同一视角下的二维深度图 $\hat{\mathbf{g}} _ {\text{2d}}$：

- **3D-to-2D 跨维编解码架构**：编码器由 $6$ 层三维卷积（3D Conv + BatchNorm + LeakyReLU）组成，逐步压缩方位、俯仰与距离维并扩张特征通道，将三维能量分布编码为紧凑潜向量；解码器由 $9$ 层二维转置卷积（2D Transposed Conv + BatchNorm + ReLU）组成，逐级上采样恢复高分辨率二维深度图。
- **距离维 Top-8 跳跃连接（Skip Connection）**：深层 3D 编码容易丢失精确的飞行时间峰值位置。网络直接从原始输入 $\mathbf{m} _ r$ 沿长度为 $256$ 的距离轴提取最大的 $8$ 个反射强度值，构成一张 $8$ 通道二维特征图，跨层拼接到解码器第 $6$ 层特征图上，让原始高精测距线索直达深度图重建末端。
- **Stage 1 复合对抗损失**：条件判别器 $D _ {\text{r2i}}$ 接收 $(\mathbf{m} _ r, \mathbf{g} _ {\text{2d}})$ 真值对或 $(\mathbf{m} _ r, \hat{\mathbf{g}} _ {\text{2d}})$ 生成对判别真伪；生成器同时受像素级 $L _ 1$ 损失与预训练 VGG 高层特征感知损失 $\mathcal{L} _ {\text{VGG}}$ 约束：

$$\mathcal{L} _ {G _ {\text{r2i}}} = \mathcal{L} _ {\text{cGAN}}(G _ {\text{r2i}}, D _ {\text{r2i}}) + \lambda _ 1 \lVert \hat{\mathbf{g}} _ {\text{2d}} - \mathbf{g} _ {\text{2d}} \rVert _ 1 + \lambda _ p \lVert \phi _ {\text{VGG}}(\hat{\mathbf{g}} _ {\text{2d}}) - \phi _ {\text{VGG}}(\mathbf{g} _ {\text{2d}}) \rVert _ 2^2$$

其中超参数取 $\lambda _ 1 = 1000$、$\lambda _ p = 20$，在压低像素绝对测距偏差的同时抑制纯 $L _ 1$ 回归造成的边缘模糊。

### 4. 多视角反投影与 Stage 2：抗鬼影三维点云生成（$G _ {\text{p2p}}$ 与 $D _ {\text{p2p}}$）

围绕目标在 $k = 4$ 个正交/环绕视角分别运行 $G _ {\text{r2i}}$ 得到 $4$ 张预测深度图 $\lbrace \hat{\mathbf{g}} _ {\text{2d}, i} \rbrace _ {i=1}^{4}$，按各视角相机内外参反投影回统一三维世界坐标系并取并集，得到粗点云 $\mathbf{P} _ r = \bigcup _ {i=1}^{4} \mathbf{P} _ {r,i} \in \mathbb{R}^{n \times 3}$。由于单视角深度预测在镜面盲区与多径干扰处仍会产生跳变误差，$\mathbf{P} _ r$ 不仅存在局部空洞，还夹杂成片偏离真实表面的系统性错误点。

Stage 2 设计点到点条件对抗网络 $G _ {\text{p2p}}$ 对 $\mathbf{P} _ r$ 执行全局纠错与稠密化：
- **双层堆叠 PointNet 编码器 + 全连接解码器**：第一层 PointNet 用共享逐点 MLP 提取局部特征 $\mathbf{f} _ j$，经对称最大池化（Max Pooling）聚合出中间全局向量，再将该全局向量拼接到每个点的局部特征 $\mathbf{f} _ j$ 后送入第二层 PointNet，提取兼具局部几何与整体轮廓的全局形状特征 $\mathbf{g} _ f$（具备严格点序置换不变性）。随后经 $3$ 层全连接（FC）网络输出 $3m$ 维向量并重排为稠密点云 $\hat{\mathbf{P}} \in \mathbb{R}^{m \times 3}$。
- **双流点云判别器 $D _ {\text{p2p}}$**：条件粗点云 $\mathbf{P} _ r$ 与待判别点云（$\hat{\mathbf{P}}$ 或真值 $\mathbf{P}$）点数不同且均无序，$D _ {\text{p2p}}$ 采用两路并行 PointNet 编码器分别抽取全局特征向量后拼接，经 $2$ 层全连接层输出条件真实度评分。
- **Chamfer + 体素化 IoU 互补损失**：生成器损失融合对抗项、对称倒角距离（Chamfer Distance）与空间体素交并比（Voxel IoU）损失：

$$\mathcal{L} _ {\text{cf}}(\hat{\mathbf{P}}, \mathbf{P}) = \frac{1}{|\hat{\mathbf{P}}|} \sum _ {\hat{\mathbf{x}} \in \hat{\mathbf{P}}} \min _ {\mathbf{x} \in \mathbf{P}} \lVert \hat{\mathbf{x}} - \mathbf{x} \rVert _ 2^2 + \frac{1}{|\mathbf{P}|} \sum _ {\mathbf{x} \in \mathbf{P}} \min _ {\hat{\mathbf{x}} \in \hat{\mathbf{P}}} \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert _ 2^2$$

$$\mathcal{L} _ {\text{iou}}(\hat{\mathbf{P}}, \mathbf{P}) = 1 - \frac{|V(\hat{\mathbf{P}}) \cap V(\mathbf{P})|}{|V(\hat{\mathbf{P}}) \cup V(\mathbf{P})|}$$

$$\mathcal{L} _ {G _ {\text{p2p}}} = \mathcal{L} _ {\text{cGAN}}(G _ {\text{p2p}}, D _ {\text{p2p}}) + \lambda _ {\text{cf}} \mathcal{L} _ {\text{cf}}(\hat{\mathbf{P}}, \mathbf{P}) + \lambda _ {\text{iou}} \mathcal{L} _ {\text{iou}}(\hat{\mathbf{P}}, \mathbf{P})$$

原文设定权重 $\lambda _ {\text{cf}} = 100$、$\lambda _ {\text{iou}} = 10$（其中 $V(\cdot)$ 为点云映射到的规则三维占据体素集合）。

**为什么有 Chamfer 距离还不够，必须加 $\mathcal{L} _ {\text{iou}}$？** 考虑一个边长 $1\text{ m}$ 的立方盒表面：若预测点云把 90% 的点扎堆挤在朝向雷达的前表面，其余 $5$ 个面只零星撒几个点，第一项 $\hat{\mathbf{x}} \to \mathbf{x}$ 距离几乎为 $0$，仅第二项受温和惩罚，总 $\mathcal{L} _ {\text{cf}}$ 依然偏低，但点云空间分布极不均匀；而体素化后前表面再多点也只占同一批表面体素，缺失体素直接拉低 $|V(\hat{\mathbf{P}}) \cap V(\mathbf{P})|$，令 $\mathcal{L} _ {\text{iou}}$ 显著升高，从而强迫生成点均匀铺满整个三维物体包络。

---

## 关键实验与消融

实验在两类刚体目标上评测：**Cars**（平均尺寸 $445 \times 175 \times 158\text{ cm}$，$8$ 种车型 $\times 300$ 种朝向 $\times 4$ 视角，共 $9600$ 组训练样本、$6400$ 组测试样本，结合 CAD 电磁射线追踪合成与 TI IWR6843ISK 实测）与 **L-Box**（L 形纸箱/刚体盒，尺寸 $95 \times 73 \times 59\text{ cm}$）。

### 1. Stage 1 深度图几何精度：2 快照 3DRIMR vs 64 快照 HawkEye

| 评测指标 | 3DRIMR-Cars（仅 2 快照） | HawkEye-avg（64 快照 SAR） | 3DRIMR-Lbox（尺度折算） | 物理与方法解读 |
| :--- | :---: | :---: | :---: | :--- |
| **测距误差 (Range)** | **$16\text{ cm}$** | $34\text{ cm}$ | **$8\text{ cm}$** | 笛卡尔网格 + 距离维 Top-8 跳连优于球坐标直接回归 |
| **朝向误差 (Orientation)** | **$4.8^\circ$** | $28.7^\circ$ | $12.4^\circ$ | 朝向误差降低 83.3% |
| **宽度 / 高度误差** | $37\text{ cm}$ / $10\text{ cm}$ | $37\text{ cm}$ / $9\text{ cm}$ | $34\text{ cm}$ / $3\text{ cm}$ | 少扫 $32$ 倍快照仍保持同档横截面尺寸精度 |
| **长度误差 (Length)** | $84\text{ cm}$ | **$65\text{ cm}$** | $32\text{ cm}$ | 砍快照牺牲角分辨率，在车身最长延展轴上有所吃亏 |
| **假反射占比 / 表面缺失率** | 1.9% / 15.4% | 1.8% / 12.8% | 0.2% / 16.1% | 多径假反射压至 <2%，但镜面缺失仍剩约 15% |

### 2. Stage 2 三维点云消融：条件判别器与体素 IoU 损失缺一不可

作者对比了完整 **3DRIMR**、去掉 Stage 2 判别器 $D _ {\text{p2p}}$ 的纯回归双 PointNet（**DPN**），以及去掉体素 $\mathcal{L} _ {\text{iou}}$ 损失（仅保留对抗与 Chamfer 损失）的 **CLN**：

| 数据集与模型变体 | Chamfer 距离 $\downarrow$ | 体素 IoU $\uparrow$ | F-score $\uparrow$ | 消融结论 |
| :--- | :---: | :---: | :---: | :--- |
| **Cars — 3DRIMR（完整）** | **$0.0789$** | **$0.0129$** | **$0.0841$** | 最优几何贴合度与空间覆盖 |
| Cars — DPN（无判别器 $D _ {\text{p2p}}$） | $0.1164$ | $0.0121$ | $0.0806$ | 缺全局对抗约束，Chamfer 恶化 47.5%，抗鬼影能力下降 |
| Cars — CLN（无 $\mathcal{L} _ {\text{iou}}$ 损失） | $0.1485$ | $0.0120$ | $0.809^{\dagger}$ | 性能退化最剧烈（Chamfer 翻近一倍），证实 $\mathcal{L} _ {\text{iou}}$ 权重最关键 |
| **L-Box — 3DRIMR（完整）** | **$0.0205$** | **$0.0937$** | **$0.5575$** | 小尺度刚体 F-score 达 55.8% |
| L-Box — DPN（无判别器 $D _ {\text{p2p}}$） | $0.0303$ | $0.0862$ | $0.4808$ | F-score 跌落 $7.67$ 个百分点 |
| L-Box — CLN（无 $\mathcal{L} _ {\text{iou}}$ 损失） | $0.0367$ | $0.0845$ | $0.5103$ | Chamfer 误差较完整版上升 79.0% |

（注：$^{\dagger}$ 原文表中 Cars-CLN 的 F-score 印刷值为 `0.809`，结合相邻两行 `0.0841` / `0.0806` 及正文关于 CLN 性能最差的论述，属原文小数点排版笔误 `0.0809`。）

---

## 失效边界与工程代价

1. **合成到真实的域鸿沟（Sim-to-Real Gap）**：由于实测采集 $9600$ 组多朝向三维雷达扫描成本过高，训练集主要依赖 CAD 射线追踪电磁仿真生成；真实火场包含复杂室内墙地多径、高温电离扰动与非均匀介质损耗，原文仅展示了少量真实采集样本的 Stage 1 定性深度图，缺乏大规模真实杂乱场景下的定量退化表。
2. **多视角环绕观测前提（$k = 4$ 视角）**：虽然单视角只需 $2$ 张快照，但 Stage 2 依赖围绕目标布置或移动采集 $4$ 个互补视角才能闭合隐藏面；单侧单视角盲测时无法凭空恢复背面结构（这一单侧穿遮挡补全难题直至后续 [Wave-Former](/papers/wave-former/) 才借助 Transformer 形状先验系统求解）。
3. **固定点数全连接解码器的拓扑瓶颈**：$G _ {\text{p2p}}$ 末端使用 $3$ 层全连接层一次性输出固定 $m \times 3$ 坐标，倾向于拟平滑凸包/大刚体（汽车、箱体），难以表达镂空椅背、细手柄或非刚性人体关节细节，且单视角灾难性误测会沿两级级联流水线向下游传递。

---

## 技术谱系与导读关联

- **上游基础**：Stage 1 的 3D-to-2D 雷达强度编码-深度解码脱胎于 **HawkEye**（Guan et al., CVPR 2020），将输入门槛从 $64$ 张慢速 SAR 快照压缩到 $2$ 张快照；Stage 2 的双层 PointNet 编码借鉴自点云补全网络 **PCN**（Yuan et al., 3DV 2018），通过引入点云条件判别器与体素 IoU 损失，把能力从“补齐干净残缺点”拓展到“剔除系统性多径鬼影错点”。
- **同章横向对照**：在本站导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) 的谱系中，3DRIMR 是早期**物体级毫米波三维点云重建**的代表作。沿着“突破毫米波低角分辨率与镜面缺失”同一主线：
  - 若转向**纯物理亚厘米级曲面重建**（无需神经网络黑盒脑补），可对照 [mmNorm](/papers/nlos-mmwave/)（利用合成孔径复相位反演表面法向量场）；
  - 若转向**单侧完全遮挡下的三维形状补全**，可继续阅读 [Wave-Former](/papers/wave-former/)（等值面候选生成 + 物理感知 Transformer + 熵引导表面选择）；
  - 若转向**室内全景三维建图与可穿戴人体网格重建**，可分别对照 [RadarHD](/papers/radarhd/)、[PanoRadar](/papers/panoradar/) 与 [Argus](/papers/argus-mmego/)。

---

## 原文信息

- **标题**：3DRIMR: 3D Reconstruction and Imaging via mmWave Radar based on Deep Learning
- **作者**：Yue Sun, Zhuoming Huang, Honggang Zhang, Zhi Cao, Deqiang Xu
- **会议**：IEEE International Performance, Computing, and Communications Conference (IPCCC), 2021
- **链接**：[arXiv:2108.02858](https://arxiv.org/abs/2108.02858)

```bibtex
@inproceedings{sun20213drimr,
  title     = {3DRIMR: 3D Reconstruction and Imaging via mmWave Radar based on Deep Learning},
  author    = {Sun, Yue and Huang, Zhuoming and Zhang, Honggang and Cao, Zhi and Xu, Deqiang},
  booktitle = {2021 IEEE International Performance, Computing, and Communications Conference (IPCCC)},
  year      = {2021}
}
```
