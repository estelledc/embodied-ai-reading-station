---
title: "Enabling Visual Recognition at Radio Frequency (PanoRadar)"
slug: panoradar
topic: rf
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2405.19516"
venue: MobiCom
year: 2024
era: frontier
num: 96
generated_at: 2026-07-01
---

# PanoRadar：旋转圆柱合成孔径与跨模态学习驱动的激光级射频全景三维视觉

## 一句话总结（TL;DR）

PanoRadar 将单颗数十美元级的商用 **TI AWR1843** 毫米波雷达竖直安装在半径 $r = 8\text{ cm}$、转速 $2\text{ Hz}$ 的旋转平台上，每 $0.5\text{ s}$ 合成 $8 \times 1200$ 圆柱虚拟天线阵，结合基于 AoA-多普勒解耦的亚毫米级射频自运动相位补偿与玻璃掩码跨模态 2D CNN 俯仰角超分，从纯射频回波生成 $360^\circ$ 全景距离图（Range Image）；在 $12$ 栋建筑跨楼留一法盲测中实现中位测距误差 $3.39\text{ cm}$（均值 $15.76\text{ cm}$）、语义分割 mIoU 48.00%、三维目标检测 $\text{AP}^{30}$ = 52.34%，首次在单一商用毫米波芯片上跑通“全景深度 + 表面法向 + 语义分割 + 目标检测”全套三维视觉任务。

---

## 场景与核心痛点

当搜救或巡检移动机器人进入浓烟滚滚的火场走廊、水雾弥漫的地下空间或含大量落地玻璃幕墙的现代办公楼时：
- **相机与多线激光雷达（如造价约 9000 美元的 Ouster OS0-64）** 面临双重物理失灵：浓烟微粒对可见光与近红外激光产生剧烈米氏散射；而在透明落地玻璃窗前，激光束直接穿透不返射，在激光距离图上留下一大片错误的“无障碍白洞”。
- **单芯片商用毫米波雷达（约 10 美元级芯片成本，77–81 GHz）** 既能无损穿透浓烟，又能对高介电常数的玻璃产生清晰回波，但受限于厘米级板载天线尺寸（如 $8$ 根虚拟阵元），其**原生角分辨率粗糙至约 $14^\circ \sim 15^\circ$**（在 $4\text{ m}$ 远处横向光斑宽达 $1\text{ m}$），分不清走廊墙壁、楼梯台阶与人体轮廓。
- **既有合成孔径（SAR）方案无法用于移动机器人全景感知**：长导轨线性 SAR（如 $1.2\text{ m}$ 滑轨扫描数分钟）无法装车实时运行；而借机器人自身直线平移做 SAR 的方案仅在运动正侧方有孔径增益，正前方与机器人驻停时角分辨率瞬间退化回 $15^\circ$。

PanoRadar 的破局思路是**“旋转物理扩孔径 + 自估运动保相干 + 跨模态学习补俯仰”**：让竖直排布的 $8$ 天线线阵绕竖直轴高速旋转合成大直径圆柱阵列，物理上把方位角分辨率推进至 $0.96^\circ$；再用多径静态回波自解算底座微运动完成亚毫米级相位对齐，最后借助训练期配对的 64 线激光雷达监督 2D CNN 将 $14.2^\circ$ 的粗糙俯仰维超分为稠密全景距离图，直接无缝接入成熟的计算机视觉分割与检测网络。

<!-- paper-figures:begin -->

![PanoRadar 全景射频三维感知与下游视觉识别总览](../papers/panoradar/images/img_000.jpg)

*图 1（原论文 Figure 1）：PanoRadar 室内大厅实测多任务输出与 Ouster 64 线 LiDAR 真值逐项对照。(a) LiDAR 全景距离图在左侧落地窗与右侧高光楼梯处出现大片白色漏检失效区；(b) 纯射频生成的 PanoRadar 全景距离图不仅清晰还原走廊立柱、栏杆、台阶与行人轮廓，还完整恢复了玻璃窗真实深度；(c)–(e) 在该射频距离图上直接运行表面法向估计、11 类语义分割与三维目标/行人检测；(f)–(g) 反投影后的语义三维点云在几何结构上高度逼近 64 线激光雷达。*

<!-- paper-figures:end -->

---

## 方法拆解

### 1. 旋转圆柱虚拟阵列硬件与信号系统架构

硬件载体为麦卡纳姆轮移动底盘，搭载工作在 $77 \sim 81\text{ GHz}$（扫频带宽 $B = 4\text{ GHz}$，中心波长 $\lambda \approx 3.8\text{ mm}$，单 Chirp 采样 $256$ 点，最大量程 $10\text{ m}$）的 **TI AWR1843** + DCA1000EVM 采集板。雷达天线板**竖直旋转 $90^\circ$ 安装**在半径 $r = 8\text{ cm}$ 的 Nema 23 步进电机转台上，以 $\omega / (2\pi) = 2\text{ Hz}$（每圈约 $0.5\text{ s}$）匀速旋转：竖直方向由板载 $A = 8$ 根虚拟阵元负责俯仰角波束形成，水平方向每转一圈密集发射 $1200$ 组 Chirp，在空间上扫出一个 **$8 \times 1200$ 的圆柱面虚拟天线阵列**。训练采集期车顶刚性共轴安装一台 Ouster OS0-64 激光雷达提供监督真值；**部署推理期彻底拆掉激光雷达**。

<!-- paper-figures:begin -->

![PanoRadar 旋转电机原型与 8×1200 合成圆柱虚拟阵列几何](../papers/panoradar/images/img_001.jpg)

*图 2（原论文 Figure 2）：左图为竖直挂载于旋转步进电机侧壁、偏心半径 $r = 8\text{ cm}$ 的 TI AWR1843 天线板实物；右图为合成圆柱孔径几何示意——板载竖直 $8$ 阵元（$\times 8$）随转台旋转一周连续采样 $1200$ 个方位步（$\times 1200$），在三维空间等效合成 $8 \times 1200$ 圆柱面虚拟阵列。*

![PanoRadar 四阶段端到端信号处理与视觉识别流水线](../papers/panoradar/images/img_002.jpg)

*图 3（原论文 Figure 3）：PanoRadar 端到端计算管线——圆柱孔径原始复基带 RF 信号同步送入“自运动估计与相位补偿”与“圆柱阵列波束形成成像”模块，生成 $512 \times 64 \times 256$ 三维射频热力图，经 2D CNN 分辨率增强模型输出 $512 \times 64$ 全景距离图，最后并行驱动表面法向、语义分割与目标/行人检测三个下游视觉头。*

<!-- paper-figures:end -->

```
TI AWR1843 (77-81 GHz, B = 4 GHz) + 转台 (r = 8 cm, 2 Hz, 0.5 s/圈 → 8×1200 虚拟圆柱阵)
  │
  ├─► ① AoA-多普勒非线性相位拉直 + Hough 直线检峰 + 多反射体 RANSAC 正弦拟合
  │      ──► 自估机器人底座平移速度 (v, θ_v) [精度: 8.48 mm/s, 1.09°]
  │
  ▼  ② 运动补偿二维级联波束形成 (90° 滑动方位窗 + Range FFT, 11.36 GFLOPs)
三维射频能量体 X ∈ R^{512 × 64 × 256}  (方位 512 × 俯仰 64 × 距离 256; 方位锐利 0.96°, 俯仰涂抹 14.2°)
  │
  ▼  ③ 距离维作通道的 7 阶段 2D ResNet (首层 4× 压缩距离通道; 玻璃掩码 L1 + 0.1·LPIPS 感知损失)
全景射频距离图 Ŷ ∈ R^{512 × 64}  (环形 Circular Padding 无缝闭合 0°/360° 边界)
  │
  ├──► 表面法向头 (1层卷积) ───────────────────► 法向图 (中位误差 2.17°)
  ├──► DeepLabv3+ (ResNet-101) ───────────────► 11 类室内全景语义分割 (mIoU 48.00%)
  └──► 全景 FPN + Faster R-CNN (跨边界框复制) ─► 3D 投影框检测 (AP^30 52.34%) & 人体定位
```

### 2. 圆柱合成孔径波束形成与三维分辨率算例（原文 §4 & Lemma 4.1）

当机器人静止、仅转台以角速度 $\omega$ 旋转时，第 $a \in \lbrace 1, \dots, 8 \rbrace$ 根竖直阵元在慢时间 $t$ 的三维空间坐标为 $\mathbf{p} _ {t}^{a} = (r \cos(\omega t), r \sin(\omega t), h _ a)^{\top}$。对任意待求观测方向单位向量 $\mathbf{d}(\theta, \phi) = (\cos\phi \cos\theta, \cos\phi \sin\theta, \sin\phi)^{\top}$（方位角 $\theta$、俯仰角 $\phi$），将中频拍频信号 $S _ t^a$ 做球面/平面波相位补偿相干叠加，再沿快时间采样轴执行 Range-FFT，即得该方向的距离功率谱：

$$B(\mathbf{d}) = \sum _ {a = 1}^{A} \sum _ {t \in \mathcal{W}(\theta)} S _ t^a \exp\left( j \frac{4 \pi \, \mathbf{d} \cdot \mathbf{p} _ t^a}{\lambda} \right)$$

考虑到贴片天线并非全向辐射（超过 $\pm 45^\circ$ 增益滚降且分辨率边际收益递减），方位求和窗口 $\mathcal{W}(\theta)$ 截取以目标方位 $\theta$ 为中心的 **$90^\circ$ 扇区**，并将二维求和拆解为“先竖直 $1\text{D}$ 俯仰波束形成、后水平 $1\text{D}$ 方位快速卷积/FFT”，把计算复杂度从朴素延迟求和的 $\mathcal{O}(\Theta \Phi W A N^2)$ 压降至 $\mathcal{O}(\Theta \Phi W N \log N)$（整圈仅需 **$11.36\text{ GFLOPs}$**），输出对齐激光雷达球面网格的三维射频张量 $\mathbf{X} \in \mathbb{R}^{512 \times 64 \times 256}$。

**最小手算账本——PanoRadar 原生三维物理分辨率与半波长相干容差**：
代入 $B = 4\text{ GHz}$、中心频率 $79\text{ GHz}$（$\lambda = \frac{3 \times 10^8}{7.9 \times 10^{10}} \approx 3.80\text{ mm}$）、转台半径 $r = 8.0\text{ cm}$、竖直阵元数 $A = 8$（间距 $\lambda / 2$），按原文 Lemma 4.1 逐维核算：
1. **距离分辨率**：$\Delta R = \frac{c}{2 B} = \frac{3 \times 10^8}{2 \times 4 \times 10^9} = \mathbf{3.75\text{ cm}}$。
2. **方位角分辨率（旋转合成孔径增益）**：圆柱阵列在 $90^\circ$ 有效扇区内合成等效大孔径，理论主瓣半功率宽度为

$$\Delta \theta _ {\text{az}} \approx \frac{0.36 \, \lambda}{r} = \frac{0.36 \times 3.80\text{ mm}}{80\text{ mm}} = 0.0171\text{ rad} \approx \mathbf{0.98^\circ}\text{（原文精确值 } \mathbf{0.96^\circ}\text{）}$$

相比静止单芯片雷达的 $14.3^\circ$，**方位角分辨率物理提升了约 $15$ 倍**！
3. **俯仰角分辨率（物理短板）**：竖直方向没有机械合成孔径，仅靠 $A = 8$ 根半波长阵元，主瓣宽度为

$$\Delta \phi _ {\text{el}} \approx \frac{1.98}{A}\text{ rad} = \frac{1.98}{8} = 0.2475\text{ rad} \approx \mathbf{14.2^\circ}$$

导致三维热力图 $\mathbf{X}$ 在水平切面上极锐利，但在上下俯仰维呈长条状涂抹——这正是第 4 步必须引入 2D CNN 利用室内几何先验做俯仰超分的物理动因。
4. **为什么移动时轮速计和 IMU 救不了合成孔径？** 相干叠加要求整圈 $0.5\text{ s}$ 内所有虚拟阵元的空间相对定位误差严格小于半波长 $\frac{\lambda}{2} \approx \mathbf{1.9\text{ mm}}$（否则正反相消，图像糊成鬼影）。机器人在 $0.5\text{ s}$ 内以平均 $0.39\text{ m/s}$ 行进约 $19.5\text{ cm}$，若速度估计偏差哪怕 $2\text{ cm/s}$，半圈累积位置误差就达 $5\text{ mm} > 1.9\text{ mm}$；普通消费级 IMU 与麦轮打滑里程计远达不到毫米每秒级精度。

### 3. AoA-多普勒解耦与亚毫米级射频自运动补偿（原文 §5）

PanoRadar 直接利用雷达自身收到的满屋静态反射体回波反推底盘平移速度向量 $(v, \theta _ v)$。设第 $n$ 个静态环境反射体方位角为 $\theta _ n$、初始距离为 $R _ n$，转台旋转与底盘匀速平移叠加后的瞬时距离近似为：

$$d _ n(t) \approx R _ n - r \cos(\omega t - \theta _ n) - v t \cos(\theta _ v - \theta _ n)$$

对慢时间中心 $t _ c$ 做短时傅里叶分析时，瞬时多普勒频移同时混叠了转台切向运动（携带波达方向 $\theta _ n$）与底盘平移多普勒：

$$f _ n(t _ c) = \frac{2}{\lambda} \left[ r \omega \sin(\omega t _ c - \theta _ n) + v \cos(\theta _ v - \theta _ n) \right]$$

小角度近似下旋转项产生非线性余弦弯曲。算法分三步解耦：
1. **旋转非线性相位拉直**：先乘以已知转台半径与角速度构造的相位核 $\exp\left(j \frac{4\pi r \cos(\omega(t _ c - t))}{\lambda}\right)$，把慢时间频谱中的弯曲轨迹拉直成斜率固定为 $\frac{2 \omega^2 r}{\lambda}$ 的平行直线簇；
2. **Hough 变换检峰分离 AoA 与径向速度**：沿已知斜率做霍夫直线检测，每条直线在时间轴截距唯一确定该反射体的真实方位角 $\theta _ n$，频率偏移量给出该方向上的底盘径向速度分量；
3. **多反射体 RANSAC 正弦拟合**：室内不同方位的墙角、立柱与家具提供数十个 $(\theta _ n, f _ {\text{doppler}, n})$ 观测点，在 $(\theta, f)$ 平面上严格落在正弦曲线 $f(\theta) = \frac{2 v}{\lambda} \cos(\theta _ v - \theta)$ 上。用 RANSAC 剔除走动行人等动态离群点后拟合正弦幅值与初相，在 $12$ 栋大楼实测中实现**速度误差 $8.48\text{ mm/s}$（$0.25\text{ s}$ 孔径窗内位移残差仅 $\sim 2\text{ mm}$ 级）、航向角误差 $1.09^\circ$**。最后将累积位移 $\mathbf{v} \cdot t$ 代回波束形成指数项 $\mathbf{p} _ t^a + \mathbf{v} t$，彻底消除边走边转的运动拖影。

### 4. 距离维作通道的 2D CNN 俯仰增强与环形全景视觉头（原文 §6）

1. **用 2D 卷积高效处理 3D 射频体**：若在 $20 \times 20 \times 5\text{ m}$ 空间按 $2\text{ cm}$ 体素跑 3D CNN，网格高达 $1000 \times 1000 \times 250$ 且 > 99% 为空体素。PanoRadar 抓住“激光雷达监督信号本质是每个 $(\theta, \phi)$ 方向第一可见表面的二维球面距离图 $\mathbf{Y} \in \mathbb{R}^{512 \times 64}$”这一几何等价性，直接把 $\mathbf{X} \in \mathbb{R}^{512 \times 64 \times 256}$ 的 **$256$ 个距离维当作 2D 图像的输入通道**，送入 7 阶段 2D ResNet（首层 $4 \times$ 压缩稀疏距离通道，每阶段 $4$ 个残差块），显存直降一个数量级。
2. **玻璃掩码 L1 + LPIPS 感知损失**：针对激光雷达穿透玻璃产生无穷远/零值错误标签的问题，利用语义掩码构造非玻璃区指示矩阵 $\mathbf{M} _ {\text{valid}} \in \lbrace 0, 1 \rbrace^{512 \times 64}$，结合权重 $\alpha = 0.1$ 的 LPIPS 感知损失保留楼梯台阶与椅背高频边缘（防止纯 $L _ 1$ 中值平滑抹平棱角）：

$$\mathcal{L} _ {\text{range}} = \frac{\lVert \mathbf{M} _ {\text{valid}} \odot (\hat{\mathbf{Y}} - \mathbf{Y} _ {\text{LiDAR}}) \rVert _ 1}{\lVert \mathbf{M} _ {\text{valid}} \rVert _ 1 + \epsilon} + \alpha \, \mathcal{L} _ {\text{LPIPS}}(\hat{\mathbf{Y}}, \mathbf{Y} _ {\text{LiDAR}})$$

屏蔽玻璃区的错误激光惩罚后，网络凭借其它墙面学到的“第一强回波峰值即实体表面”规律，在推理期**自动恢复出激光雷达看不见的落地玻璃窗精确深度**，并抑制走廊背后的二次多径鬼影。
3. **环形填充（Circular Padding）全景下游视觉栈**：增强后的 $512 \times 64$ 射频距离图首尾相接对应 $0^\circ / 360^\circ$ 同一物理方位。所有卷积层在水平边界采用**环形循环填充（Circular Padding）**，并在 Faster R-CNN 的 RoI Pooling 前做水平边界特征拼接与跨界框 IoU 合并，确保恰好站在 $0^\circ / 360^\circ$ 接缝处的行人不会被劈成两个残缺半框；同时并行挂载表面法向头与 DeepLab（ResNet-101）$11$ 类语义分割头（墙、地板、天花板、门、窗、楼梯、电梯、栏杆、桌椅、人、垃圾桶）。

---

## 关键实验与消融

数据集涵盖宾夕法尼亚大学校园内建于 $1906 \sim 2013$ 年的 **$12$ 栋不同年代与建材的大楼**，共 **$11,033$ 帧同步 RF-LiDAR 全景对（$461\text{ GB}$）**、$20,546$ 个三维物体实例。评测严格采用 **$12$ 折跨建筑留一法（Leave-One-Building-Out, LOBO）**：每次用 $11$ 栋楼训练，在从未见过的第 $12$ 栋楼上盲测。

### 1. 三维几何重建消融与下游全栈视觉指标（原文 Table 2–3）

| 任务与评测指标 | 仅圆柱波束形成 (BF Only) | **PanoRadar (BF + 运动补偿 + ML)** | 核心增益与物理含义 |
| :--- | :---: | :---: | :--- |
| **全景距离误差 Range MAE / Median** | — | **$15.76\text{ cm}$ / $3.39\text{ cm}$** | 中位误差逼近 $3.75\text{ cm}$ 物理带宽极限（长尾主要在边界遮挡处） |
| **3D 点云 Chamfer Distance (CD)** | $26.6\text{ cm}$ | **$6.96\text{ cm}$** | 2D CNN 俯仰超分 + 除多径副瓣将三维点云误差削减 **73.8%** |
| **3D Modified Hausdorff (MHD)** | $12.0\text{ cm}$ | **$3.23\text{ cm}$** | 最大结构离群失配压缩近 $4$ 倍 |
| **表面法向量角度误差 MAE / Median** | — | **$8.83^\circ$ / $2.17^\circ$** | 足以清晰区分水平地面、垂直墙面与倾斜楼梯坡度 |
| **11 类全景语义分割 mIoU / pAcc** | — | **48.00% / 86.33%** | 首次在纯商用毫米波芯片上实现室内多类密集像素分割 |
| **三维投影目标检测 $\text{AP}^{30}$ / $\text{AP}^{50}$** | — | **52.34% / 38.30%** | 环形全景检测避免跨 $0^\circ/360^\circ$ 边界漏检 |
| **人体定位误差 (距离 / 方位角)** | — | **$12.24\text{ cm}$ / $1.47^\circ$** | 黑暗浓烟下可直接支撑搜救机器人寻人与避障 |

### 2. 计算复杂度与端侧运行时账本（原文 Table 4）

| 子模块 | 计算量 (GFLOPs) | RTX 3090 耗时 | Jetson Orin Nano 边缘端说明 |
| :--- | :---: | :---: | :--- |
| **射频自运动估计 (§5)** | $0.24$ | 极小（含于前端） | Hough + RANSAC 算力占比 < 0.1% |
| **级联圆柱波束形成 (§4)** | $11.36$ | 含于 $51\text{ ms}$ 前端 | 两次 1D BF 避免了三维网格暴力遍历 |
| **7 阶段 Range 2D CNN (§6.1)** | $103.51$ | 合计 **$51\text{ ms}$**（出深度图） | 相比 3D CNN 节省数量级显存 |
| **下游法向 + 分割 + 检测三头合计** | $165.92$ | **$44\text{ ms}$** | 复用标准 2D 视觉骨干 |
| **全链路总计** | **$281.03\text{ GFLOPs}$** | **$\sim 95\text{ ms}$/帧** | 桌面 GPU 远快于转台 $500\text{ ms}$ 采样周期；Orin Nano 实测约 **$726\text{ ms}$** |

---

## 失效边界与工程代价

1. **机械旋转机构依赖与高动态目标运动模糊**：$0.96^\circ$ 的高方位分辨率完全建立在转台每 $0.5\text{ s}$ 机械旋转一圈合成孔径之上——若电机停转，角分辨率立刻退化回 $\sim 14.3^\circ$；且 $90^\circ$ 扇区合成窗口（约 $0.125\text{ s}$）默认目标静止，快速奔跑的行人在慢时间谱中会产生方位涂抹伪影。
2. **欠定区的“十倍长尾测距刺点”隐患**：虽然中位测距误差仅 $3.39\text{ cm}$，但均值达 $15.76\text{ cm}$（后续工作测得其第 $90$ 分位误差约 $32\text{ cm}$）——当波束大倾角斜掠过光滑不锈钢电梯门时回波弹飞，CNN 在局部低信噪比区容易猜出偏离几十厘米的长尾伪影点，直接多帧拼接会扭曲全局地图（此痛点由同组后续 [CartoRadar](/papers/rf-slam/) 引入免训练扰动不确定性加权解决）。
3. **远距信噪比滚降与室外开阔场景退化**：受 $R^{-4}$ 路径损耗及室内多面墙提供正弦速度拟合锚点所限，超过 $6 \sim 10\text{ m}$ 后测距与分割精度显著下滑；若置于无丰富静态反射物的大尺度室外空旷广场，多反射体 RANSAC 自运动估计可能因内点不足而失准。
4. **边缘嵌入式算力开销偏重**：全套流水线达 $281\text{ GFLOPs}$，在低功耗车载边缘板 Jetson Orin Nano 上单帧耗时约 $726\text{ ms}$（慢于 $2\text{ Hz}$ 转台帧率），轻量化上车需对 ResNet-101 分割头等做剪枝量化。

---

## 技术谱系与导读关联

- **UPenn Mingmin Zhao 组射频三维感知演进主线**：
  1. [RF-Pose](/papers/rf-pose-through-wall/)（CVPR 2018，MIT 时期开创跨模态视觉监督射频穿墙人体骨架）；
  2. **PanoRadar**（MobiCom 2024，用旋转圆柱 SAR + 激光雷达跨模态监督，攻克单帧 $360^\circ$ 激光级深度图与全栈三维视觉识别）；
  3. [CartoRadar](/papers/rf-slam/)（MobiCom 2025，在 PanoRadar 前端之上补齐免训练白噪声扰动不确定性量化与在线神经隐式占据场 SLAM，把单帧全景感知闭环为多楼层厘米级全局定位与三维建图）。
- **与导读 Ch19 同类工作的分工对照**：对应本站导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) §19.3 核心基石：
  - 对比 [milliMap](/papers/millimap/) 与 [RadarHD](/papers/radarhd/)：后两者仅使用不旋转的固定固态单芯片雷达，主要恢复二维俯视平面（BEV）占据地图或二维高度压缩点云；PanoRadar 借助 $8\text{ cm}$ 旋转圆柱孔径第一次在消费级芯片上打开了完整的 $360^\circ \times$ 俯仰三维全景几何与 11 类语义理解；
  - 对比零样本语义对齐路线 [mmCLIP](/papers/mmclip/)：PanoRadar 走的是闭集有监督高精度几何+语义分割路线，而 mmCLIP 则探索将毫米波表征直接对齐进开放词汇 CLIP 语义空间。

---

## 原文信息

- **标题**：Enabling Visual Recognition at Radio Frequency
- **作者**：Haowen Lai, Gaoxiang Luo, Yifei Liu, Mingmin Zhao（宾夕法尼亚大学 University of Pennsylvania）
- **会议**：ACM International Conference on Mobile Computing and Networking (MobiCom), 2024
- **链接**：[arXiv:2405.19516](https://arxiv.org/abs/2405.19516)

```bibtex
@inproceedings{lai2024panoradar,
  title     = {Enabling Visual Recognition at Radio Frequency},
  author    = {Lai, Haowen and Luo, Gaoxiang and Liu, Yifei and Zhao, Mingmin},
  booktitle = {Proceedings of the 30th Annual International Conference on Mobile Computing and Networking (MobiCom)},
  year      = {2024}
}
```
