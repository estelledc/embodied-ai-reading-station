# Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP

> Part 5: 感知模态扩展
> 前置章节：[Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet](ch18-multimodal.md)
> 后续章节：[Ch20: 听觉智能——Whisper / AudioLM / Proactive Hearing / NeuralAids / Acoustic Swarms](ch20-auditory.md)
> [返回目录](README.md)

---

## 19.1 光学与激光传感器的物理盲区：为什么机器人需要射频感知？

在真实搜救、家庭服务与仓储分拣现场，纯光学传感器（RGB 相机、双目深度相机与近红外 LiDAR，工作波长 $\lambda \approx 400 \sim 1550\text{ nm}$）在三类高频场景下会从物理层面失效：

1. **浓烟、水雾与沙尘米氏散射（Mie Scattering）**：火灾烟尘与浓雾微粒的直径集中在 $1 \sim 100\text{ }\mu\text{m}$，恰好大于或接近可见光与近红外激光的波长，光束打上去立刻向四面八方剧烈散射——相机画面一片惨白，LiDAR 把距离枪口半米的烟团误判为实体墙壁，红外热成像仪也会被充满走廊的高温烟气淹没。
2. **日常非金属介质的非视距遮挡（Non-Line-of-Sight, NLOS）**：当目标人物站在石膏板隔墙后面，或者待抓取零件装在封口的瓦楞纸箱、帆布袋与杂物堆下方时，可见光被表面百分百阻挡。
3. **透明玻璃与高光镜面伪影**：商场与办公楼大量采用的落地玻璃窗会让 LiDAR 激光束直接穿透（或者在特定斜角全反射丢失回波），导致视觉/激光 SLAM 地图在玻璃幕墙处出现致命的“无障碍空洞”。

**射频（Radio Frequency, RF）电磁波**之所以能补齐这块拼图，根本原因在于**波长比可见光长了四个到五个数量级**：
- **Sub-6 GHz 频段（如 $2.4 / 5\text{ GHz}$ Wi-Fi，波长 $\lambda \approx 6.0 \sim 12.5\text{ cm}$）**：衰减极小，能够穿透混凝土薄墙、木门与砖石隔断，适合跨房间人体定位与姿态感知；代价是衍射强、空间分辨率在分米级。
- **毫米波频段（mmWave，工业与车载主流为 $60\text{ GHz}$ 与 $77 \sim 81\text{ GHz}$，波长 $\lambda \approx 3.7 \sim 5.0\text{ mm}$）**：波长远大于烟尘雾滴粒径（瑞利散射截面与 $\lambda^{-4}$ 成正比，对浓烟几乎完全透明），同时能低损耗穿透纸箱、织物、薄木板与塑料外壳，并在高介电常数的玻璃、墙面、人体与日常物体表面产生清晰回波；单颗商用 CMOS 毫米波雷达芯片（如 TI AWR1843 / IWR1443）仅售数十美元、功耗仅数瓦，却具备亚毫米级多普勒相位灵敏度。

但射频感知不是免费午餐。毫米波波长比光波大一万倍，同等物理尺寸天线孔径下的**原生角分辨率极差**，且日常光滑表面在毫米波频段普遍呈现强烈的**镜面反射（Specular Reflection）与多径虚像（Multipath Ghosting）**。理解射频感知的全部算法创新，必须先算透 FMCW 测距、阵列测角与镜面几何这三组底层方程。

---

## 19.2 FMCW 毫米波雷达物理与信号处理链路

### 19.2.1 差频测距公式与带宽决定的距离分辨率

商用毫米波雷达几乎全部采用**调频连续波（Frequency-Modulated Continuous Wave, FMCW）**体制。若直接发射超窄脉冲并测量纳秒级飞行时间来算厘米级距离，需要数十 GSPS 的天价高速 ADC；FMCW 则通过发射频率随时间线性爬升的扫频信号（Chirp），把“微小飞行时间差 $\tau$”巧妙转换成“低频易采样的中频差频 $f_b$”。

设单个线性 Chirp 的起始载波频率为 $f_0$，扫频带宽为 $B$，持续时间为 $T_c$，则调频斜率为 $S = \frac{B}{T_c}$。时刻 $t \in [0, T_c]$ 发射信号的瞬时频率为 $f _ {\text{tx}}(t) = f_0 + S t$。当电磁波（真空/空气传播速度 $c \approx 3 \times 10^8\text{ m/s}$）遇到距离为 $R$ 的目标反射回接收天线时，双程飞行时延为 $\tau = \frac{2 R}{c}$。

接收机混频器（Mixer）将当前发射信号与延迟回波共轭相乘并经低通滤波，输出复基带**中频信号（Intermediate Frequency, IF / Beat Signal）**，其恒定差频 $f_b$（忽略极小的多普勒频移项时）严格正比于目标距离 $R$：

$$f_b = S \cdot \tau = \frac{B}{T_c} \cdot \frac{2 R}{c} = \frac{2 B R}{c T_c} \implies R = \frac{c T_c f_b}{2 B}$$

```
频率 f
  ▲         / 发射 Chirp: f_tx(t) = f_0 + (B / T_c) t
f_0+B ─ ─ ─/─ ─ ─ ─╱─ ─ ─
  │       /       ╱  接收回波: 延迟 τ = 2R / c
  │      / ↕ f_b ╱   混频差频: f_b = S · τ = 2BR / (c T_c)
f_0 ────/───────╱──────────► 时间 t
        0  τ   T_c
```

**距离分辨率 $\Delta R$ 为什么只与扫频带宽 $B$ 有关，与 Chirp 时长 $T_c$ 无关？**
两个相距 $\Delta R$ 的相邻反射面对应的差频间隔为 $\Delta f_b = \frac{2 B \Delta R}{c T_c}$。根据傅里叶变换的测不准下界，一段持续时间为 $T_c$ 的有限长信号在频域上能分辨的最小频率间隔为 $\Delta f _ {\min} = \frac{1}{T_c}$（即做一次快时间维 Range-FFT 的单个频率 bin 宽度）。令 $\Delta f_b \ge \frac{1}{T_c}$，时长 $T_c$ 在分子分母精确约去：

$$\frac{2 B \Delta R}{c T_c} \ge \frac{1}{T_c} \implies \Delta R = \frac{c}{2 B}$$

此外，一帧（Frame）内连续发射 $N_c$ 个间隔为 $T_c$ 的相同 Chirp，以径向速度 $v_r$ 运动的目标在相邻两个 Chirp 间产生微小位移 $v_r T_c$，尽管差频 $f_b$ 几乎不变，但回波初相会发生大幅旋转 $\Delta \phi_v = \frac{4 \pi v_r T_c}{\lambda}$。沿慢时间维（跨 Chirp 维）做第二次 FFT（Doppler-FFT），即可解出径向速度，其最大无混叠测速上限（由 $|\Delta \phi_v| < \pi$ 决定）为 $v _ {\max} = \frac{\lambda}{4 T_c}$。

### 19.2.2 阵列天线波达方向（AoA）相位差与瑞利角分辨率

单根收发天线只能测出目标离雷达有多远（球面半径 $R$），分不清目标在左边还是右边。要解算方位角 $\theta$（相对阵列法线方向的夹角），雷达需排布间距为 $d$ 的 $N _ {\text{ant}}$ 根均匀线性阵列（ULA，通常利用 $N _ {\text{tx}}$ 发 $\times N _ {\text{rx}}$ 收的时分/码分 MIMO 合成 $N _ {\text{ant}} = N _ {\text{tx}} N _ {\text{rx}}$ 根虚拟阵元）。

在远场平面波近似下，方向 $\theta$ 入射的回波到达相邻两根接收阵元时存在波程差 $\Delta r = d \sin\theta$，对应复基带信号的**空间阵元间相位差 $\Delta \phi$**：

$$\Delta \phi = \frac{2 \pi \Delta r}{\lambda} = \frac{2 \pi d \sin\theta}{\lambda}$$

- **半波长防混叠约束（$d \le \frac{\lambda}{2}$）**：相位测量只能唯一落在 $[-\pi, \pi)$ 主值区间内。为保证全视场 $\theta \in [-90^\circ, +90^\circ]$ 内不出现多峰方向伪影（栅瓣 Grating Lobes），必须满足 $\frac{2 \pi d}{\lambda} \le \pi \implies d \le \frac{\lambda}{2}$。
- **角分辨率与孔径长度定律**：取标准半波长阵元间距 $d = \frac{\lambda}{2}$ 时，$\Delta \phi = \pi \sin\theta$。沿 $N _ {\text{ant}}$ 根天线做第三次空间维 FFT（Angle-FFT），空间相位分辨率为 $\Delta \phi _ {\min} = \frac{2 \pi}{N _ {\text{ant}}}$。对 $\Delta \phi = \pi \sin\theta$ 求微分 $\delta(\Delta \phi) = \pi \cos\theta \, \Delta \theta$，即得阵列角分辨率（总有效孔径长度 $L _ {\text{ap}} = N _ {\text{ant}} d$）：

$$\Delta \theta(\theta) = \frac{\lambda}{N _ {\text{ant}} d \cos\theta} = \frac{2}{N _ {\text{ant}} \cos\theta}\text{ (rad)}$$

### 19.2.3 最小手算算例：单芯片 TI AWR1843 雷达的分辨率与采样账本

代入本章多篇论文（PanoRadar、CartoRadar）实际搭载的商用单芯片雷达 **TI AWR1843** 典型工程参数手算一遍：
- 起始载频 $f_0 = 77\text{ GHz}$（中心频率约 $79\text{ GHz}$，波长 $\lambda = \frac{3 \times 10^8}{7.9 \times 10^{10}} \approx 3.80\text{ mm}$）；
- 商用法规允许的最大扫频带宽 $B = 4\text{ GHz}$，单个 Chirp 有效采样时长 $T_c = 40\text{ }\mu\text{s}$（调频斜率 $S = 100\text{ MHz}/\mu\text{s}$）；
- 天线板载 $3\text{ TX} \times 4\text{ RX}$，水平方向合成 $N _ {\text{ant}} = 8$ 根间距 $d = \lambda / 2 = 1.90\text{ mm}$ 的虚拟线阵（物理水平孔径仅 $1.52\text{ cm}$）。

1. **中频带宽优势**：假设走廊尽头墙面距离 $R = 6.0\text{ m}$，双程飞行时间仅 $\tau = \frac{12}{3 \times 10^8} = 40\text{ ns}$；经混频转换后的差频为
   $$f_b = \frac{2 \times 4 \times 10^9 \times 6.0}{3 \times 10^8 \times 40 \times 10^{-6}} = 4.0\text{ MHz}$$
   一颗廉价的 $10\text{ MSPS}$ 基带 ADC 就能轻松无损采样（无需数十 GHz 采样器）！
2. **距离分辨率硬墙**：
   $$\Delta R = \frac{3 \times 10^8}{2 \times 4 \times 10^9} = 0.0375\text{ m} = 3.75\text{ cm}$$
   任何靠传统距离-角度能量投影（Backprojection）成像的 $4\text{ GHz}$ 雷达，沿视线方向的厚度至少糊成约 $4\text{ cm}$。
3. **方位角分辨率痛点**：若目标位于右前方 $\theta = 30^\circ$，相邻天线接收相位差为 $\Delta \phi = \pi \sin 30^\circ = \frac{\pi}{2}\text{ rad}$（$90^\circ$）。而在正前方视轴 $\theta = 0^\circ$ 处，这 $8$ 根虚拟天线的原生角分辨率为：
   $$\Delta \theta = \frac{2}{8} = 0.25\text{ rad} \approx 14.3^\circ$$
   $14.3^\circ$ 是什么概念？在 $R = 4.0\text{ m}$ 远处，雷达单帧横向光斑宽度高达 $4.0 \times 0.25 = \mathbf{1.0\text{ m}}$（而 64 线激光雷达角分辨率约 $0.2^\circ$，横向光斑仅 $1.4\text{ cm}$）！如果不靠**合成孔径雷达（SAR，让雷达随电机旋转或随机械臂平移，把有效孔径 $L _ {\text{ap}}$ 扩大几十倍）**与深度先验超分，原始单帧毫米波点云稀疏模糊得根本无法建图或抓物体。

### 19.2.4 多径镜面反射几何与瑞利粗糙度判据

除角分辨率低外，毫米波与可见光在物体表面的反射物理截然不同。根据电磁散射的**瑞利粗糙度判据（Rayleigh Roughness Criterion**，核对 `papers/nlos-mmwave/paper.md` Section 2.1 Footnote 5），当物体表面微观起伏高度 $\Delta h$ 满足下式时，该表面对电磁波表现为电磁光滑的**镜面（Mirror）**：

$$\Delta h < \frac{\lambda}{8 \cos\theta_i}$$

其中 $\theta_i$ 为入射角。对于可见光（$\lambda \approx 500\text{ nm}$），$\frac{\lambda}{8} \approx 62.5\text{ nm}$，因此水泥墙、木桌、塑料壳在人眼里全是向全方向均匀散射光线的漫反射体；但对于 $77\text{ GHz}$ 毫米波（$\lambda \approx 3.89\text{ mm}$），阈值放宽到了 **$\frac{\lambda}{8} \approx 0.49\text{ mm}$**！这意味着石膏墙、金属电梯门、玻璃幕墙乃至日常杯碗工具在毫米波频段几乎全遵循**镜面反射定律（反射角严格等于入射角）**。这带来正反两重几何后果：

```
(a) 斜射镜面盲区 (盲成空洞)          (b) 二次多径虚像 (墙后鬼影)          (c) 法向反演强约束 (mmNorm 核心)
  Radar ──► ╲                         Radar ◄═══ 墙面1                   Radar p_j ◄═══► 表面点 v_i
             ╲ 入射 θ_i                 ║          ▲                       只有当表面法向量 n_i 正好指向
      ════════╬════════ 金属门          ▼          ║ 二次镜面反弹          雷达位置 p_j 时，强镜面回波才原路
               ╲ 弹飞丢失!            目标 ════════╝   (误算成墙1背后的虚像)  返回 p_j ──► 由此反解精确曲率!
```

1. **大倾角平面盲区与多径鬼影**：当雷达斜向照射光滑金属门时，主波束全部向远处弹开，回波信噪比骤降，容易被误判为“前方无障碍走廊”；而电磁波经墙面-人体-墙面二次反弹才回到雷达时，总声程变长且波达方向指向墙面反射点，会在一堵实心墙背后投影出一个虚假的“镜中人/鬼影墙”。
2. **表面法向量与孔径位置的严格对应约束**：反过来看，既然收发同置（Monostatic）的雷达在位置 $\mathbf{p} _ j$ 处收到了来自表面点 $\mathbf{v} _ i$ 的强镜面回波，那么点 $\mathbf{v} _ i$ 处的**表面单位法向量 $\mathbf{n} _ i$ 就必定指向 $\mathbf{p} _ j$**！这一纯物理几何约束正是 §19.5 中 mmNorm 突破 $4\text{ cm}$ 带宽极限、重建隐蔽物体毫米级曲面的钥匙。

---

## 19.3 跨模态师生蒸馏与旋转合成孔径：RF-Pose、milliMap 与 PanoRadar

在深入最新三维 SLAM 与非视距三维重建前，先看清射频感知从“穿墙识人”走向“激光级三维全景感知”的三块里程碑基石：

1. **RF-Pose**（Zhao et al., MIT CSAIL, CVPR 2018）与 **Person-in-WiFi**（Wang et al., ICCV 2019）：
   - **真痛点**：没有人能用肉眼看懂一张复数射频热力图并在上面手工标出人体的肘关节和膝盖坐标。
   - **跨模态师生监督（Cross-Modal Teacher-Student Supervision）**：训练采集阶段将 RGB 相机与射频阵列（RF-Pose 用 $5.4 \sim 7.2\text{ GHz}$ T 型水平+垂直双线阵 FMCW 雷达；Person-in-WiFi 直接用商用三发三收 Wi-Fi 网卡提取 $3 \times 3 \times 30$ 子载波信道状态矩阵 $\text{CSI}$）刚性共轴安装；用现成视觉姿态网络 OpenPose 从无遮挡同步图像自动提取人体关键点置信热图，作为监督标签训练时空射频编码-解码网络。**部署阶段彻底拆掉相机**，仅凭穿墙射频信号即可在完全黑暗或隔着石膏板墙的条件下实时输出多人骨骼姿态。
2. **milliMap**（Lu et al., Oxford, MobiSys 2020，核对本地原文 `papers/millimap/paper.md`）：
   - 将单芯片毫米波雷达搬上浓烟环境下的移动机器人做室内二维栅格建图。针对原始毫米波点云稀疏、镜面墙段断裂与多径杂波重的问题，训练期以同机搭载的 2D 激光雷达建图真值作跨模态监督，用条件生成对抗网络（cGAN）从多帧累积稀疏雷达扫描中补全连续墙面结构并利用多径反射特征分类门、墙与玻璃语义，在浓烟实测中实现建图重构误差 **$< 0.2\text{ m}$**、语义分类准确率 **$\sim 90\\%$**。
3. **PanoRadar**（Lai et al., UPenn WAVES Lab, MobiCom 2024）：
   - 首次用单颗几十美元的 TI AWR1843 逼近 $9000$ 美元级 64 线激光雷达的三维全景测距与语义识别。其物理破局点是**电机旋转圆柱合成孔径**：把竖直排布 $8$ 根天线的雷达装在半径 $r = 8\text{ cm}$、转速 $2\text{ Hz}$ 的无刷转台上，旋转一周密集发射 Chirp 合成 **$8 \times 1200$ 虚拟圆柱阵列**——水平有效孔径从 $1.5\text{ cm}$ 暴涨至 $16\text{ cm}$ 圆周，把方位角分辨率从 $14.3^\circ$ 直接压进亚度级！针对机器人在旋转半秒内的底座平移（毫米级位移就会破坏 $3.8\text{ mm}$ 波长的相干相位合成），利用全场静态环境多普勒分布自估亚毫米级自运动做相位补偿，再以 Ouster 64 线 LiDAR 深度图作监督训练 2D CNN 补齐俯仰角分辨率，在 12 栋建筑留一法跨楼盲测中实现中位测距误差 **$3.39\text{ cm}$**、三维目标检测 $\text{AP}^{30} = 52.34\\%$。

---

## 19.4 CartoRadar（RF-SLAM）：免训练不确定性量化与厘米级三维隐式建图

PanoRadar 解决了“单处旋转一圈拍出一张射频三维深度图”，但移动机器人在陌生大楼里自主导航需要的是**同时定位与三维建图（3D SLAM）**——边走边把成百上千帧局部射频深度图对齐拼接成全局一致的三维地图，并实时反推自身六自由度位姿。

### 19.4.1 真问题：学习型射频成像的“十倍长尾误差”毒化多帧配准

核对本地原文 `papers/rf-slam/paper.md`（Lai, Zheng & Zhao, UPenn, **ACM MobiCom 2025**, *RF-Based 3D SLAM Rivaling Vision Approaches / CartoRadar*，Section 1 & Section 3）：为什么直接把 PanoRadar 等学习型射频深度图喂进现成的激光/视觉 SLAM 后端会立刻建歪地图？

症结在于**欠定射频逆问题的重长尾误差分布（Long-Tail Error Distribution）**：虽然深度网络预测的三维射频测距**中位误差仅有 $3.4\text{ cm}$**，但**第 90 分位（P90）误差高达 $32\text{ cm}$（几乎是中位数的 $10$ 倍！）**。例如当机器人斜向路过光滑的不锈钢电梯门时（原文 Figure 4a），镜面回波全部弹飞，热力图局部能量极弱——该热力图既可能对应“空旷走廊深处”，也可能对应“近处斜向高反光金属门”。神经网络在这些欠定像素上只能强行瞎猜，一旦这些偏离真值 $30 \sim 50\text{ cm}$ 的幻觉点被等权重送入帧间 ICP 或占据场融合，不仅会把走廊扭弯，还会覆盖掉另一视角下拍准的真实墙面。

### 19.4.2 免训练射频扰动不确定性量化（Training-Free RF Uncertainty）

常规深度学习不确定性估计要么得改网络结构重训贝叶斯层/MC-Dropout，要么得独立训练 $M$ 个大模型做 Deep Ensembles（显存与训练成本翻 $M$ 倍）。CartoRadar（原文 Section 3.1–3.2）利用射频逆问题的欠定物理特性，设计了一套**完全免重训、单次 GPU 批并行**的不确定性量化机制：

1. **输入输出张量定义**：
   旋转合成孔径处理后的三维射频能量热力图记为 $\mathbf{X} \in \mathbb{R}^{N _ \phi \times N _ \theta \times N_r}$（分别为俯仰角 $\phi$、方位角 $\theta$ 与距离 $r$ 三个维度）。预训练射频成像网络 $f$ 输出二维全景球面距离图 $\mathbf{Y} = f(\mathbf{X}) \in \mathbb{R}^{N _ \phi \times N _ \theta}$，其中像素 $(i, j)$ 的预测距离 $r _ {ij} = \mathbf{Y} _ {ij}$ 通过球坐标变换直接映射为三维点：

$$x _ {ij} = r _ {ij} \cos\phi_i \cos\theta_j, \quad y _ {ij} = r _ {ij} \cos\phi_i \sin\theta_j, \quad z _ {ij} = r _ {ij} \sin\phi_i$$

2. **白噪声注入敏感度探测**：
   对同一帧原始射频热力图 $\mathbf{X}$，并行构造 **$N = 16$ 份**叠加独立同分布高斯白噪声 $\boldsymbol{\epsilon}^{(k)} \sim \mathcal{N}(\mathbf{0}, \sigma _ {\text{rf}}^2 \mathbf{I})$ 的微扰输入，拼成一个 batch size 为 $16$ 的张量在 GPU 上一次前向跑过冻结网络 $f$，得到 $16$ 张预测距离图 $\mathbf{Y}^{(k)} = f(\mathbf{X} + \boldsymbol{\epsilon}^{(k)})$，逐像素计算经验标准差/方差作为**不确定度图 $\mathbf{U} \in \mathbb{R}^{N _ \phi \times N _ \theta}$**：

$$\bar{\mathbf{Y}} _ {ij} = \frac{1}{N} \sum _ {k=1}^{N} \mathbf{Y} _ {ij}^{(k)}, \quad \mathbf{U} _ {ij} = \sqrt{\frac{1}{N - 1} \sum _ {k=1}^{N} \left(\mathbf{Y} _ {ij}^{(k)} - \bar{\mathbf{Y}} _ {ij}\right)^2}, \quad N = 16$$

   **为什么这招对射频热力图极灵？** 粗糙白墙或垂直墙面在热力图 $\mathbf{X}$ 的特定距离层上有高信噪比的清晰能量脊线（良定约束），加微弱白噪声后预测距离稳如磐石（$\mathbf{U} _ {ij}$ 极小）；而斜射电梯门、物体遮挡边缘或超远弱回波区在 $\mathbf{X}$ 中本就处于多解鞍点，微小的热力图白噪声就会让网络在几种候选几何解释间大幅跳变（$\mathbf{U} _ {ij}$ 飙升），精准揪出长尾离群点（原文 Figure 5 展示了 $N=16$ 时 $\mathbf{U}$ 与真实 LiDAR 残差空间分布高度重合）。

### 19.4.3 基于 ToF 直接监督的在线隐式占据场 SLAM 与实测账本

拿到带逐点不确定度的射频距离图 $(\mathbf{Y}, \mathbf{U})$ 后，CartoRadar 构建了一个多进程并行（通过共享内存队列解耦前端射频推理与后端地图更新）的**不确定性感知神经隐式占据场 SLAM**：
- **砍掉昂贵体渲染**：视觉 NeRF-SLAM 因为单目像素没有深度，必须沿每条光线密集采样上百个点做透明度体积分；而 FMCW 雷达自带飞行时间（ToF）距离 $r _ {ij}$，CartoRadar 直接在测量表面点前后局部截断区间抽样点监督隐式占据场（射线上 $r < r _ {ij}$ 为自由空间 $0$，$r \approx r _ {ij}$ 为占据表面 $1$），训练速度提升一个数量级，满足移动机器人在线运行。
- **不确定度自适应加权**：在位姿跟踪与地图场二元交叉熵/距离损失中，以不确定度 $\mathbf{U} _ {ij}$ 的单调递减函数对每个观测像素赋权——机器人斜看金属门时高不确定度伪影被自动屏蔽，等机器人往前走两步正对金属门拿到强回波（低 $\mathbf{U} _ {ij}$）时再高权重写入全局隐式地图，仅不确定度加权一项就带来 **$12\\%$** 的建图指标提升。

核对原文 Section 1 与 Section 7.1 在 **5 栋建筑共 14 个楼层**上的真机实测结果（移动机器人同步搭载 TI AWR1843 旋转雷达、ZED 2i 双目相机、Intel RealSense D455f RGB-D 相机、iPad Pro M2 激光/视觉 RTAB-Map，并以约 $9000$ 美元的 **Ouster 64 线激光雷达**建图作为地面真值）：

| 评测维度与指标 | CartoRadar（单颗商用毫米波雷达） | 相比最强视觉/RGB-D SLAM 基线的提升幅度 | 关键物理现象（原文 Fig. 1） |
|--------------|-------------------------------|-------------------------------------|--------------------------|
| **机器人轨迹绝对定位误差 (ATE)** | **$14.1\text{ cm}$**（相对姿态误差 RPE **$0.9^\circ$**） | 误差降低 **$72.1\\%$** | 长白墙走廊与弱纹理大厅中视觉里程计严重漂移，射频几何保持全局稳健 |
| **3D 建图精度 (Map Accuracy)** | **$7.4\text{ cm}$** | 误差降低 **$46.2\\%$** | 成功消除单帧射频 $32\text{ cm}$ P90 长尾刺点，恢复楼梯台阶与家具法向细节 |
| **3D 建图完整度 (Map Completion)** | **$8.1\text{ cm}$** | 缺漏误差降低 **$67.6\\%$** | **完整重建出走廊大面积透明玻璃窗**，而所有相机与消费级 RGB-D 基线在玻璃处全部漏建穿透 |

---

## 19.5 mmNorm（NLOS 三维重建）：用表面法向量场突破 4 GHz 带宽分辨率墙

CartoRadar 在房间尺度上做到了 $7 \sim 8\text{ cm}$ 级三维建图；但如果机械臂要隔着封口的瓦楞纸箱或杂物遮挡（**Non-Line-of-Sight, NLOS**），抓起里面的电钻、马克杯或锅铲，就需要**亚厘米级的物体三维曲面与手柄几何**。前面 §19.2.3 刚算过：受政府无线电法规限制，商用毫米波雷达带宽 $B \le 4\text{ GHz}$，传统反向投影（Backprojection）的距离分辨率被死死锁在 $\Delta R = \frac{c}{2B} \approx 3.75\text{ cm}$，重建出的点云体积比真物体膨胀近一倍（糊成一团分不清杯身与杯把）。在不增加哪怕 $1\text{ Hz}$ 带宽、也不用任何黑盒神经网络脑补的前提下，怎么打破这道物理分辨率墙？

**mmNorm**（Dodds, Boroushaki, Zhou & Adib, MIT, **ACM MobiSys 2025**, 核对本地原文 `papers/nlos-mmwave/paper.md`）给出了一个纯电磁几何的精妙解法：**放弃直接对模糊的反射功率体素卡阈值，转而从合成孔径各阵元的复相位响应中直接反演物体的三维表面法向量场（Surface Normal Vector Field），再积分反演出精确等值曲面！**

### 19.5.1 三阶段纯物理法向反演与等值面寻优公式

设机械臂末端带着单颗毫米波雷达（TI IWR1443Boost）在被遮挡目标上方扫过一个包含 $A$ 个采样位置 $\lbrace \mathbf{p} _ j \in \mathbb{R}^3 \rbrace _ {j=1}^{A}$ 的二维平面合成孔径。按原文 Section 2–4（Eq. 1–11），完整计算链路分三步：

1. **相干复投影滤波估计三维表面法向量场（Section 2.2，Eq. 1–6）**：
   对空间待求网格内的任意体素 $\mathbf{v} _ i \in \mathbb{R}^3$，连接它与第 $j$ 个雷达采样点得到候选单位法向量：

$$\mathbf{u} _ {i,j} = \frac{\mathbf{p} _ j - \mathbf{v} _ i}{\lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2}$$

   由 §19.2.4 的镜面反射准则，若 $\mathbf{v} _ i$ 位于真实曲面上，只有恰好落在其真实法线方向上的雷达位置 $\mathbf{p} _ {j^{\ast}}$ 才能收到强同相镜面回波。对第 $j$ 个雷达点采集的 $T$ 个 FMCW Chirp 频点基带复采样 $h_j(t)$（对应瞬时波长 $\lambda_t$），按双程距离 $2\lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2$ 做近场宽带相位补偿得到单站复响应 $I_j(\mathbf{v} _ i)$，并求全孔径相干总和 $S(\mathbf{v} _ i)$：

$$I_j(\mathbf{v} _ i) = \sum _ {t=1}^{T} h_j(t) \exp\left(j 2\pi \frac{2 \lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2}{\lambda_t}\right), \quad S(\mathbf{v} _ i) = \sum _ {j=1}^{A} I_j(\mathbf{v} _ i)$$

   如何量化第 $j$ 个雷达点对总回波 $S(\mathbf{v} _ i)$ 的真实同相贡献？mmNorm 在 I/Q 复平面上计算 $I_j(\mathbf{v} _ i)$ 向总和复向量 $S(\mathbf{v} _ i)$ 的**有符号标量投影**作为候选法向投票权重 $w _ {i,j}$，加权求和归一化即得该体素的法向量估计 $\hat{\mathbf{n}} _ i$：

$$w _ {i,j} = \frac{\operatorname{Re}\lbrace I_j(\mathbf{v} _ i) \rbrace \operatorname{Re}\lbrace S(\mathbf{v} _ i) \rbrace + \operatorname{Im}\lbrace I_j(\mathbf{v} _ i) \rbrace \operatorname{Im}\lbrace S(\mathbf{v} _ i) \rbrace}{|S(\mathbf{v} _ i)|}, \quad \hat{\mathbf{n}} _ i = \frac{\sum _ {j=1}^{A} w _ {i,j} \mathbf{u} _ {i,j}}{\left\lVert \sum _ {j=1}^{A} w _ {i,j} \mathbf{u} _ {i,j} \right\rVert_2}$$

   *两个极漂亮的物理自洽性质*：① 偏离真法线很远的雷达位置，其复相位快速旋转导致投影权重 $w _ {i,j}$ 正负交替振荡，矢量求和时自动正负抵消；② 对于墙体/木材等带有一定方向性漫散射（以镜面角为中心对称展宽）的材质，法线左右两侧对称雷达点的加权矢量之和依然严格指向中心真法向！

2. **相对有向距离场（RSDF）离散线积分反演（Section 3.2，Eq. 7–9）**：
   有了法向量场 $\hat{\mathbf{n}} _ i$，如何还原三维曲面？微分几何告诉我们：曲面有向距离场（SDF）$f(\mathbf{v})$ 的空间梯度正好等于单位法向量 $\nabla f(\mathbf{v}) = \mathbf{n}(\mathbf{v})$，真实曲面对应零水平集 $f(\mathbf{v}) = 0$。但梯度场积分永远相差一个未知积分常数 $C$（同一簇法向量场对应无穷多层像洋葱皮一样平行的等值曲面，原文 Figure 8）。
   mmNorm 先对传统粗毫米波图像按功率阈值分割出各连通高反射区（如横放马克杯的“杯筒区”与“杯把区”，避免中间法向盲区断联），在每个连通分量内任选参考锚点体素 $\mathbf{v} _ 0$ 置零 $f^R(\mathbf{v} _ 0) = 0$，沿连接 $\mathbf{v} _ 0 \to \mathbf{v} _ i$ 的体素路径 $P$（步进位移向量 $\mathbf{d} _ k = \mathbf{v} _ k - \mathbf{v} _ {k-1}$）做离散线积分，构造**相对有向距离场（Relative SDF, RSDF）**：

$$f^R(\mathbf{v} _ i) = \sum _ {k \in P} \left(\hat{\mathbf{n}} _ k \cdot \mathbf{d} _ k\right) + f^R(\mathbf{v} _ 0), \quad f(\mathbf{v} _ i) = f^R(\mathbf{v} _ i) - C$$

   至此，原本无穷维的未知三维曲面搜索问题，被一举降维成**每个连通曲面片只需寻找 $1$ 个标量偏置常数 $C_n$**！

3. **前向电磁反射仿真匹配寻优（Section 4，Eq. 11）**：
   枚举/优化候选等值面偏置向量 $\mathbf{C} = (C_1, \dots, C_M)$：对每组候选等值面通过镜面射线追踪找出对应各雷达位置的反射点集 $R_n(C_n)$（双程路径长 $d_r(C_n)$），按自由空间路径损耗模拟接收基带信号 $\hat{h} _ j(t, \mathbf{C}) = \sum _ {r \in R_n(C_n)} \frac{1}{d_r(C_n)} \exp\left(-j 2\pi \frac{d_r(C_n)}{\lambda_t}\right)$，选出与真实雷达测量信号 $h_j(t)$ 相位-幅度残差最小的那一层等值面作为最终三维重建表面。

### 19.5.2 YCB 遮挡实测结果与物理边界

在 UR5e 机械臂携带 TI IWR1443Boost 跨越 **$60+$ 件 YCB 标准日常操作物体**（电钻、扳手、马克杯、锅铲、罐头等）、**$110+$ 组真实视距与非视距（隔着闭合纸板箱/布帘遮挡）**实验中（原文 Section 1 & Section 6）：
- **重建三维 F-Score 从最优反向投影基线的 $78\\%$ 跃升至 $96\\%$**；
- 逐点细看，基线方法仅有 $44\\%$ 的重建点相对物体尺寸位移误差 $< 5\\%$，而 mmNorm 高达 **$85\\%$**，清晰还原了遮挡箱内马克杯手柄与工具凹槽的可抓取几何。

**诚实的失效边界**：① **孔径法向可见锥限制**——由镜面反射定律，只有表面法向量指向合成孔径扫描张角内部的曲面片才能被雷达看见（若物体竖直侧壁的法向水平朝外、完全偏离上方平面孔径，则该侧壁无回波，需机械臂环绕多角度补扫）；② **扫描时延与穿透介质限制**——机械臂物理移动扫出二维合成孔径需数秒钟，仅适用于静态隐蔽物体探测，且毫米波无法穿透金属箱或厚含水障碍物（如人体躯干遮挡）。

---

## 19.6 mmCLIP：三维人体网格射频合成与五属性解耦零样本动作对齐

前面解决的都是几何定位与形状重建（“在哪、长什么样”）；要让家庭协作机器人看懂遮挡或暗光下人类的行为语义（“人在干什么”，且不装侵犯卧室/浴室隐私的光学摄像头），还需要打通**毫米波信号与开放词汇自然语言的零样本对齐**。

核对本地原文 `papers/mmclip/paper.md`（Cao et al., Purdue & UNC Charlotte, **ACM SenSys 2024**, *mmCLIP: Boosting mmWave-based Zero-shot HAR via Signal-Text Alignment*），把 CLIP 迁移到毫米波人体动作识别（HAR）横亘着两座大山，mmCLIP 分别给出了系统级解法：

1. **用“三维动态人体网格电磁仿真 + 真机 LoRA 微调”攻克配对数据荒（Section 2.1–2.2）**：
   互联网上没有百万条配好文字描述的毫米波雷达中频文件，但计算机视觉界有带精细动作语言标注的大规模三维人体动态网格数据集 **BABEL**。mmCLIP 调用毫米波信号传播与三角网格表面反射物理仿真器，从 BABEL 动态人体网格批量合成海量配对的虚拟毫米波中频（IF）信号完成预训练；随后仅采集少量商用毫米波雷达真机数据，使用 **LoRA（低秩适应）** 微调信号特征与聚合层的极小部分参数，低成本弥合仿真信号与真实硬件噪声间的 Sim-to-Real 差距。

2. **五维运动属性解耦与重组（Attribute Decomposition & Recomposition，Section 3.1–3.4）**：
   直接拿原始动作短语去对齐雷达信号会撞上“字面远离、物理同构”陷阱——例如 `"drink water"`（喝水）与 `"pick up an object"`（捡东西）在英文词面上毫无交集，但两者在毫米波雷达眼里的躯干微倾与单臂抬升多普勒轨迹高度相似。mmCLIP 引入细粒度运动学属性作为中间语义桥梁：
   - **文本属性分支**：通过上下文学习（In-Context Learning）提示大语言模型（ChatGPT），把任意未见过的动作标签自动拆解为 **$N = 5$ 个与射频回波直接挂钩的物理属性句子**：① 动作整体动力学概述、② **躯干（Torso）**姿态变化、③ **手臂（Arms）**挥动模式、④ **腿部（Legs）**屈伸状态、⑤ **全局空间位置（Location）**是否发生平移；分别送入冻结的 CLIP 文本编码器得到 $5$ 个文本属性嵌入 $\lbrace \mathbf{t}^n \rbrace _ {n=1}^{5}$ 并聚合为全局文本嵌入。
   - **信号属性分支**：先对原始毫米波 IF 信号做快慢时间与阵列三维预处理，生成 **距离（Range）、多普勒速度（Doppler）、角度（Angle）** 三幅动态热力图，送入分层 Transformer 编码器提取与文本端一一对应的 $5$ 个信号属性嵌入 $\lbrace \mathbf{s}^n \rbrace _ {n=1}^{5}$ 及全局信号嵌入。
   - **双层对比对齐与零样本推理**：训练期在“$5$ 个细粒度肢体属性层”和“全局动作聚合层”同时施加对称对比损失；推理面对训练期**既没见过雷达信号、也没见过精确动作词条**的全新候选动作时，只需让 LLM 即时拆解候选词的五属性描述并匹配雷达信号嵌入，在商用雷达真机 **10 类零样本动作分类上取得 $76.4\\%$ 平均准确率**。

---

## 19.7 具身射频感知技术栈全景对照表

| 代表系统 | 硬件平台与频段 | 核心物理 / 算法机制 | 一手实测核心指标 | 适用场景与物理失效边界 |
|---------|--------------|-------------------|----------------|----------------------|
| **RF-Pose / Person-in-WiFi** | $5.4\text{--}7.2\text{ GHz}$ FMCW 阵列 / 商用 $2.4\text{--}5\text{ GHz}$ Wi-Fi | 跨模态视觉教师（OpenPose）监督射频时空网络 | 穿石膏墙输出多人 2D/3D 骨骼关键点 | 智能看护与穿墙搜救；米级孔径或低分辨率，无法识别厘米级操作物体 |
| **milliMap** | 单芯片毫米波雷达 | 多帧稀疏扫描累积 + LiDAR 监督 cGAN 补全镜面缺失墙段 | 浓烟室内 2D 建图误差 $< 0.2\text{ m}$，门/墙分类 $\sim 90\\%$ | 浓烟消防应急探索；仅限二维水平切片栅格，无三维高度细节 |
| **PanoRadar** | 单颗 TI AWR1843 + $8\text{ cm}$ 半径 $2\text{ Hz}$ 旋转台 | $8 \times 1200$ 圆柱合成孔径 + 多普勒亚毫米自运动补偿 + LiDAR 监督 | 12 栋楼跨建筑中位测距误差 $3.39\text{ cm}$，3D 检测 $\text{AP}^{30}=52.34\\%$ | 全暗/浓烟全景三维环境理解；单帧仍存 $10\times$ 长尾镜面离群误差 |
| **CartoRadar (RF-SLAM)** | 单颗 TI AWR1843 旋转雷达 | **$N=16$ 白噪声敏感度免训练不确定性量化** + ToF 直接监督隐式占据场 SLAM | 14 层楼实测定位 **ATE $14.1\text{ cm}$**（超视觉 SLAM $72.1\\%$），建图精度 **$7.4\text{ cm}$**，重建透明玻璃 | 烟雾/玻璃幕墙/弱纹理大楼在线三维 SLAM；旋转扫描帧率受限于电机转速（秒级一圈） |
| **mmNorm (NLOS)** | TI IWR1443Boost + UR5e 机械臂合成孔径 | **复投影滤波表面法向场估计 + RSDF 线积分 + 电磁反射前向寻优**（零神经网络） | 60+ YCB 物体穿纸箱/遮挡三维重建 **F-score $96\\%$**（传统反向投影仅 $78\\%$） | 抓箱内/遮挡下未知物体几何建模；仅恢复法向落入扫描孔径的曲面片，机械扫描耗时数秒 |
| **mmCLIP** | 商用毫米波雷达 | **BABEL 3D 人体网格射频信号合成 + 五肢体属性解耦信号-文本对齐** + LoRA | 10 类未见动作真机零样本识别准确率 **$76.4\\%$** | 无相机隐私保护人机交互理解；依赖肢体宏观多普勒运动，难以分辨静止手指微动作 |

电磁波帮机器人看穿了浓烟、玻璃与纸箱；而在人类日常交流与精细接触的物理世界里，还有一种传播速度仅 $343\text{ m/s}$、天生自带全向绕射、材质振动指纹与语言意图的机械波——声波。下一章 [Ch20: 听觉智能](ch20-auditory.md)，我们将从双耳微秒级时差与端侧毫瓦级神经加速器出发，拆解机器人与可穿戴具身设备如何在嘈杂多人环境中主动听清、定位并理解声音。

---

> 前置章节：[Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet](ch18-multimodal.md)
> 后续章节：[Ch20: 听觉智能——Whisper / AudioLM / Proactive Hearing / NeuralAids / Acoustic Swarms](ch20-auditory.md)
> [返回目录](README.md)

<!-- papers: rf-pose-through-wall, rfpose-ot, person-in-wifi, millimap, panoradar, rf-slam, mmclip, rfmask, radarhd, radarslam, milliego, nlos-mmwave, 3drimr, clip -->
