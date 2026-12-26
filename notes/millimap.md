---
title: "See Through Smoke: Robust Indoor Mapping with Low-cost mmWave Radar"
slug: millimap
topic: rf
difficulty: "\u2B50\u2B50\u2B50"
status: deep-read
来源: papers/millimap/paper.md
venue: MobiSys
year: 2020
era: founder
num: 85
generated_at: 2026-06-25
---

# milliMap：浓烟环境下基于单芯片毫米波雷达与跨模态生成网络的室内语义建图

## 一句话总结（TL;DR）

**milliMap**（ACM MobiSys 2020）面向火灾浓烟等光学相机与激光雷达完全失效的应急响应场景，将低成本单芯片 $77 \sim 81\text{ GHz}$ 毫米波雷达装上移动机器人：先通过里程计融合的**贝叶斯三态占据栅格**聚合多帧极度稀疏的雷达点云，再利用训练期共轴激光雷达（LiDAR）提供跨模态真值监督的条件生成对抗网络（cGAN + 室内结构几何先验损失）修补镜面反射缺失墙段与多径鬼影，同时反过来**化害为利地提取多径散射特征识别墙体、木门与玻璃电梯语义**，在真实浓烟室内测试中实现 **$< 0.2\text{ m}$ 的稠密建图误差**与 **$\sim 90\\%$ 的关键建筑构件语义分类准确率**。

---

## 场景与核心痛点

在建筑火灾与工业烟雾泄漏事故中，应急搜救机器人必须在未知楼层平面图的前提下快速穿烟建图。可见光摄像头、红外热成像与近红外激光雷达（LiDAR，$\lambda \approx 905\text{ nm}$）受制于烟尘颗粒的强烈米氏散射与高温热辐射干扰，有效视距往往骤降至不足半米；超声波传感器则测距短且在吸音表面严重衰减。

单芯片 $77\text{ GHz}$ FMCW 毫米波雷达（如 TI IWR1443，波长 $\lambda \approx 3.8\text{ mm}$ 远大于微米级烟尘粒径）可无损穿透浓烟，但直接拿原始雷达输出做传统栅格 SLAM 会撞上三道物理障碍（原文 Section 1 & Section 2）：

1. **极端稀疏与低角分辨率**：商用板载天线阵孔径仅厘米级，水平方位角分辨率约 $15^\circ$，单帧扫描仅返回寥寥数十个高能量散射点（不及 2D 激光雷达单圈上千点的 $1/20$），直接建出的墙面支离破碎。
2. **镜面反射盲区与多径鬼影并存**：平滑石膏墙和玻璃门在毫米波频段近似镜面——大入射角照射时回波弹向别处造成墙段“凭空消失”；而在墙角或狭窄走廊经二次弹跳回来的多径信号又会在实心墙体背后投射出虚假的“鬼影障碍”。
3. **难以靠单一镜面回波区分材质语义**：搜救机器人不仅要知道哪里被挡住，还要区分前面是**不可逾越的混凝土墙、可推开的木门还是玻璃隔断**，而建筑材料的内部多层透射与漫散射耦合使传统阈值法频频误判。

---

## 方法拆解

milliMap 由**移动贝叶斯多帧栅格聚合**、**跨模态 LiDAR 监督的条件生成重建网络（Map Reconstruction）**以及**利用多径散射指纹的语义建图模块（Semantic Mapping）**三级流水线构成（核对原文 Section 2–5）：

![milliMap 系统架构：(1) 移动机器人融合轮式/惯性里程计与毫米波多帧扫描生成粗糙贝叶斯局部栅格块；(2) 训练期借共轴 LiDAR 跨模态监督 cGAN 恢复稠密几何墙面；(3) 利用多径回波分布分类门/墙/玻璃语义并合并为全局可达性地图](../papers/millimap/images/img_000.jpg)

```
单芯片 77~81 GHz FMCW 雷达 (B=4 GHz, ΔR≈3.75 cm) + 机器人里程计
   │ Range-FFT: d = (f_IF · c)/(2S)  +  Angle-FFT/MUSIC: θ = arcsin(λ ω / 2πd_ant)
   ▼
[1. 贝叶斯三态栅格预聚合 (§4.1)]
   多帧稀疏极坐标点投影至局部二维占据网格 (自由 Free / 占据 Occupied / 未知 Unknown) ──► 粗糙局部地图块 s
   ▼
[2. 跨模态 LiDAR 监督多尺度 cGAN 稠密重建 (§4.2)]
   生成器 G(s) 修补镜面断裂墙面 + 擦除多径噪点  ◄──(仅训练期)── 多尺度判别器 D_k + 特征匹配损失 L_FM + 室内直线几何损失 + 共轴 LiDAR 真值图 x
   ▼
[3. 多径特征语义分类器 (§5)]
   提取目标表面主回波背后的拖尾多径能量簇 (层内多次折射/背散射) ──► 区分混凝土墙 / 木门 / 玻璃门 / 电梯 ──► 拼接输出全局稠密语义地图
```

### 1. FMCW 测距测角与贝叶斯三态栅格聚合（Section 2.1 & 4.1）

雷达发射调频斜率为 $S = B / T_c$ 的线性 Chirp（$77 \sim 81\text{ GHz}$，带宽 $B = 4\text{ GHz}$），混频输出中频频率 $f _ {\text{IF}}$，并由间距为 $d _ {\text{ant}}$ 的均匀线阵测量相邻接收通道相位差 $\omega$，联合解算散射点二维极坐标 $(r, \theta)$：

$$r = \frac{c \cdot f _ {\text{IF}}}{2 S}, \quad \theta = \arcsin\left(\frac{\lambda \, \omega}{2 \pi d _ {\text{ant}}}\right)$$

单帧雷达点过于稀疏（原文 Table 1 证明直接在单帧扫描上跑生成网络 L1 误差高达 $2.31 \sim 3.72$）。milliMap 先结合机器人自身里程计位姿，将一段连续运动轨迹上的多帧雷达射线融合进经典的**对数几率（Log-Odds）贝叶斯三态占据栅格**，显式区分**自由通行区（射线穿过）、占据反射区（射线终点）与未探测阴影区**：

![贝叶斯栅格建图三态单元示意：随机器人移动累加多视角毫米波射线概率，把单帧零星散点初步聚拢为带噪声的局部地图块](../papers/millimap/images/img_005.jpg)

### 2. 跨模态 LiDAR 监督与几何约束多尺度 cGAN（Section 4.2）

以粗糙毫米波局部栅格块 $\mathbf{s}$ 为条件输入、以无烟环境下同车同步采集的 **2D 激光雷达稠密局部栅格图 $\mathbf{x}$** 为监督真值（部署进浓烟时完全拆掉 LiDAR），milliMap 采用多尺度条件生成对抗网络（基于 Pix2PixHD 扩展，含粗细双生成器 $G$ 与 $K$ 个多感受野判别器 $D_k$）。为防止 GAN 在弱回波走廊瞎编弯曲歪墙，总优化目标联合了对抗损失 $\mathcal{L} _ {\text{cGAN}}$、判别器多层特征匹配损失 $\mathcal{L} _ {\text{FM}}$ 以及鼓励墙面横平竖直对齐的**室内结构几何先验损失**：

$$\min_G \max _ {D_1, \dots, D_K} \sum _ {k=1}^{K} \mathcal{L} _ {\text{cGAN}}(G, D_k) + \lambda_1 \sum _ {k=1}^{K} \mathcal{L} _ {\text{FM}}(G, D_k) + \lambda_2 \mathcal{L} _ {\text{struct}}(G)$$

其中单判别器条件对抗损失为：

$$\mathcal{L} _ {\text{cGAN}}(G, D_k) = \mathbb{E} _ {(\mathbf{s}, \mathbf{x})}\left[\log D_k(\mathbf{s}, \mathbf{x})\right] + \mathbb{E} _ {\mathbf{s}}\left[\log\left(1 - D_k(\mathbf{s}, G(\mathbf{s}))\right)\right]$$

### 3. 变废为宝：利用内部多径微特征做建筑语义识别（Section 5）

几何重建阶段把墙后大尺度多径鬼影当作噪声滤除；但在材质语义识别阶段，milliMap 发现不同建筑构件因介电常数与内部多层结构不同，会在主表面回波后方产生截然不同的**局部短程多径拖尾特征**：实心厚混凝土墙高衰减无背透；空心复合木门前后面板之间产生双峰层间反射；金属电梯门强镜面高幅值窄峰；玻璃隔断则伴随高透射与框架角反射。分类模块提取目标点邻域的距离-角度-强度多径分布切片，实现不依赖任何视觉纹理的穿烟语义标注。

---

## 关键实验与消融

作者在多栋教学与办公楼宇（如 Building A 与 Building B 跨楼层未知环境）及人工释放高浓度烟雾的场景中部署移动机器人原型，对比变分自编码器（CVAE）与通用图像翻译基线（核对原文 Section 7 **Table 1 & Table 2**）：

| 实验组与对比方法 | Building A 栅格 L1 误差 $\downarrow$ | Building A 占据 IoU $\uparrow$ | Building B 栅格 L1 误差 $\downarrow$ | Building B 占据 IoU $\uparrow$ |
|---------------|------------------------------------|-------------------------------|------------------------------------|-------------------------------|
| **单帧直接超分（Scan before Mapping + Pix2PixHD）** | $2.309$ | $0.226$ | $3.722$ | $0.152$ |
| **多帧贝叶斯聚合后（Patch + CVAE）** | $2.408$ | $0.323$ | $3.082$ | $0.221$ |
| **多帧贝叶斯聚合后（Patch + Pix2PixHD）** | $2.096$ | $0.380$ | $2.752$ | $0.239$ |
| **milliMap（本文：贝叶斯聚合 + 几何约束多尺度 cGAN）** | **$1.976$** | **$0.402$** | **$2.536$** | **$0.247$** |

**核心实测结论**：
1. **“先物理贝叶斯多帧积分、后神经生成补全”不可或缺**：对比 Table 1/2 第一行与第三行，先用里程计做贝叶斯栅格聚合使 Building A 的占据 IoU 从 $0.226$ 跃升至 $0.380$；在此基础上加入室内几何先验的 milliMap 再将 L1 误差压低至 **$< 0.2\text{ m}$**（较 Pix2PixHD 进一步降低约 $9.6\\%$ L1 误差、提升约 $5\\%$ IoU）。
2. **浓烟鲁棒性与语义精度**：在光学相机与激光雷达完全致盲的浓烟房间内，毫米波建图精度几乎无衰减，且对墙面、门、玻璃/电梯等关键救援语义类别的识别准确率稳定在 **$\sim 90\\%$**。

---

## 失效边界与工程代价

1. **仅限二维水平切片，缺乏三维高度与悬空障碍感知**：单芯片板载水平线阵仅扫描机器人雷达安装高度处的二维平面，既看不见低矮地面绊脚杂物与楼梯落差，也测不出上方悬空横梁（后续被旋转三维合成孔径 [PanoRadar](/papers/panoradar/) 与 [CartoRadar](/papers/rf-slam/) 攻克）。
2. **强依赖轮式/惯性里程计短期精度与曼哈顿室内先验**：第一步局部栅格聚合与全局拼接没有闭环毫米波位姿图优化，若灾后地面湿滑导致轮式里程计打滑漂移，局部块输入本身就会重影；且 cGAN 学到的横平竖直走廊几何先验在非规则洞穴或垮塌废墟中可能产生过度拉直幻觉。

---

## 技术谱系与导读关联

- **毫米波机器人建图演进线**：`milliMap (2020, 浓烟 2D 栅格 + cGAN 语义)` $\to$ [RadarHD](/papers/radarhd/) `(2022, 2D 高密点云超分)` $\to$ [PanoRadar](/papers/panoradar/) `(2024, 旋转 SAR 单帧 3D 全景)` $\to$ [CartoRadar](/papers/rf-slam/) `(2025, 免训练不确定性 3D 隐式 SLAM)`。
- **具身导读连接**：FMCW 测距 $r = \frac{c f _ {\text{IF}}}{2S}$ 与线阵测角原理详见 [Ch19: 射频感知](../guide/ch19-rf-perception.md)。

---

## 原文信息

- **标题**：See Through Smoke: Robust Indoor Mapping with Low-cost mmWave Radar (milliMap)
- **作者**：Chris Xiaoxuan Lu, Stefano Rosa, Peijun Zhao, Bing Wang, Changhao Chen, John A. Stankovic, Niki Trigoni, Andrew Markham（University of Oxford & University of Virginia）
- **发表会议**：ACM MobiSys 2020（18th Annual International Conference on Mobile Systems, Applications, and Services）
- **DOI**：`https://doi.org/10.1145/3386901.3388945`
