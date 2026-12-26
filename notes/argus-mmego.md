---
title: "Argus: Multi-View Egocentric Human Mesh Reconstruction Based on Stripped-Down Wearable mmWave Add-on"
slug: argus-mmego
topic: rf
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2411.00419"
venue: SenSys
year: 2024
era: frontier
num: 94
generated_at: 2026-07-01
---

# Argus：基于双耳微型毫米波配件的多视角第一人称人体三维网格重建

## 一句话总结（TL;DR）

Argus 在耳机或 VR 头显左右两侧各磁吸一枚仅 $7.5\text{ g}$、$0.35\text{ W}$ 的 $60\text{ GHz}$ 极简毫米波雷达（$1\text{ TX} \times 3\text{ RX}$），通过“距离能量补偿 + 双区距离门控 + 数字波束成形”定制信号处理链与“上半身引导下半身跨注意力 + KAN 网络”，并利用单目 RGB（HMR 2.0）在训练期提供免动捕棚的 SMPL 伪标签，在超过 $20$ 万帧实测数据上实现 $6.5\text{ cm}$ 平均顶点误差，以约 $1/18$ 的单侧重量击败基于大体积专业雷达的第三视角与单第一视角基线。

---

## 场景与核心痛点

在 VR/AR 全身虚拟化身驱动、居家康复训练与具身人机协作中，系统需要实时恢复佩戴者完整的三维人体表面网格（Human Mesh Reconstruction, HMR，输出参数化 SMPL 模型的 $6890$ 个三维顶点，而非仅十几个骨架关节点）。现有技术路线存在明显工程死角：
- **外部相机与正面毫米波雷达**（如 mmMesh）：传感器固定在房间一角，活动范围受视场限制，旁人走动会引入严重多径干扰，且光学相机存在暗光失效与居家隐私顾虑。
- **全身穿戴式 IMU 动捕服**：需在四肢与躯干绑缚多枚惯性节点，穿戴繁琐且长时间积分存在漂移。
- **前代单视角第一人称毫米波雷达（mmEgo, SenSys 2023）**：首次把雷达戴在头部向下俯视身体，使感知场随人移动，但卡在三道现实瓶颈上：
  1. **专业雷达体积功耗过大，无法日常佩戴**：mmEgo 采用 TI IWR6843（$3\text{ TX} \times 4\text{ RX}$，等效 $4 \times 4$ 阵列），单板重达 $137\text{ g}$、功耗 $1.75\text{ W}$，且为避开胸腹遮挡需用长支架伸到头前远处，无法集成进普通耳机或轻薄头显。
  2. **第一视角特有的“近距肩峰强镜面反射 + 远距下肢躯干自遮挡”**：雷达贴近耳侧向下照射时，距离 $< 0.3\text{ m}$ 的肩部近似垂直于波束，产生极强静态镜面回波淹没全身信号；而腿脚距离雷达 $> 1.0\text{ m}$，既受双程球面波衰减又被胸腹与手臂遮挡，传统阈值选点出来的点云几乎 100% 挤在上半身。
  3. **光学动捕棚标注成本高昂**：VICON / OptiTrack 动捕系统造价高且锁定在实验室内，难以在多样日常环境中低成本扩充训练数据。

Argus 的核心命题是：**改用真正能磁吸在耳机两侧的“阉割版”超微型雷达（仅 $1\text{ TX} \times 3\text{ RX}$），依靠左右双视角几何互补、针对第一视角衰减物理设计的信号清洗流水线，以及普通单目摄像头蒸馏伪标签，低成本重建高精度全身 SMPL 网格。**

---

## 方法拆解

### 1. 硬件架构与训练/部署双阶段流水线

Argus 每侧配件由一块 $17 \times 12.7\text{ mm}^2$ 的英飞凌 **BGT60TR13C**（$60 \sim 63\text{ GHz}$，$B = 3\text{ GHz}$，$1$ 发 $3$ 收 L 形半波长天线阵）子板与 Cortex-M7 MCU（ATSAMS70Q21）基板组成，连同四对防呆极性磁吸外壳总尺寸 $3.9 \times 2.4\text{ cm}$、单侧重 $7.5\text{ g}$、功耗 $0.35\text{ W}$，对称贴合在双耳外侧约 $8\text{ cm}$ 处（单雷达最大视场角 $90^\circ$、量程 $3.2\text{ m}$）。训练阶段用单目 $640 \times 480$ RGB 相机（$30\text{ Hz}$）运行预训练 **HMR 2.0**（ViT + Transformer 解码器）自动提取 SMPL 伪标签（因雷达与头部共坐标系，将全局朝向矩阵固定为单位阵 $\mathbf{I} _ 3$），并通过 NTP 时间戳对齐将双雷达帧（$10\text{ Hz}$，左右同步偏差 $< 10\text{ ms}$）与图像帧的时间配准误差严格卡在 $\le 20\text{ ms}$ 内；**部署阶段完全撤除相机**。

```
左耳 BGT60TR13C (60-63GHz, 1TX×3RX) ──┐  原始 FMCW 回波: 每侧 [3, 128, 128] @ 10 Hz
右耳 BGT60TR13C (60-63GHz, 1TX×3RX) ──┴─► ① MTI 动目标滤波 + Range FFT + 跨 Chirp 均值杂波消除 + Doppler FFT
                                          ② 距离能量补偿 + 双区距离门控 ([0.3, 0.9]m 上肢 / [0.9, 1.5]m 下肢, 切掉 <0.3m 肩部镜面峰)
                                          ③ 31 波束数字波束成形 (DBF, 3° 步进) + (-3.5 dB & 极值速度 Top-32 选点)
                                          ▼
                                 结构化双视角点云: 64 点 × 2 身体分区 × 2 视角 = 256 点/帧
                                          │
                                          ▼  轻量网络 (总计仅 42.4K 参数)
  PointNet++ 3级多尺度特征 (128→64→全局) ─► 多头交叉注意力 (Q=下肢特征, K/V=上肢姿态线索)
                                          ─► LSTM 时序平滑 + KAN 高维非线性回归 ─► SMPL 关节旋转 θ ─► 3D 人体网格
  [仅训练期开启]: 单目 RGB (30Hz) ─► HMR 2.0 ─► NTP 对齐 (≤20ms) SMPL 伪标签监督
```

### 2. 第一视角定制信号处理链与物理账本

单帧配置为：帧周期 $100\text{ ms}$（$10\text{ Hz}$），每帧发射 $N _ c = 128$ 个 Chirp，单 Chirp 扫频带宽 $B = 3\text{ GHz}$、时长 $T _ c = 700\text{ }\mu\text{s}$、采样点数 $N _ s = 128$。因此每侧雷达每帧输出复基带原始张量 $\mathbf{S} \in \mathbb{C}^{3 \times 128 \times 128}$。

**最小物理手算算例——为什么不做能量补偿与距离门控会彻底丢失双腿？**
1. **原生距离与多普勒边界**：由 $B = 3\text{ GHz}$ 与中心波长 $\lambda \approx 4.92\text{ mm}$（$61\text{ GHz}$），距离分辨率与最大无混叠径向速度分别为：

$$\Delta R = \frac{c}{2 B} = \frac{3 \times 10^8}{2 \times 3 \times 10^9} = 5.0\text{ cm}, \quad v _ {\max} = \frac{\lambda}{4 T _ c} = \frac{4.92 \times 10^{-3}}{4 \times 700 \times 10^{-6}} \approx 1.76\text{ m/s}$$

2. **$R^{-4}$ 双程衰减账本**：根据雷达方程，接收回波功率 $P _ r \propto \frac{\sigma}{R^4}$。第一视角下，肩胸距离耳侧雷达仅 $R _ {\text{up}} \approx 0.35 \sim 0.45\text{ m}$，而小腿与脚踝距离达 $R _ {\text{low}} \approx 1.35\text{ m}$。即便雷达散射截面积 $\sigma$ 相同，脚踝回波功率也比上肢弱：

$$\frac{P _ r(1.35\text{ m})}{P _ r(0.45\text{ m})} = \left(\frac{0.45}{1.35}\right)^4 = \frac{1}{81} \approx -19.1\text{ dB}$$

若直接全局按能量挑点，几乎全部点都会落在肩胸处。为此 Argus 串联四项针对性算子：
- **MTI + 杂波消除（动态注意力）**：Range-FFT 前做动目标指示（MTI）抑制墙壁等环境静态杂波，Range-FFT 后在每个距离 bin 上减去跨 $128$ 个 Chirp 的复均值，剥离相对头部近似静止的肩峰强镜面回波，凸显四肢微动。
- **距离能量补偿 + 双区距离门控（空间注意力）**：按距离 bin 乘以递增增益系数拉平远近信噪比，并硬性切分两个距离窗口——**上半身区 $[0.3, 0.9]\text{ m}$**（直接切除 $< 0.3\text{ m}$ 的耳肩近场饱和伪影）与**下半身区 $[0.9, 1.5]\text{ m}$**。每个分区在距离-多普勒谱上筛出 $> -3.5\text{ dB}$ 的候选峰，再按多普勒速度保留正向最快与反向最快的各 $32$ 个运动点，确保每侧雷达上、下半身严格各得 $64$ 点，双耳合计 **$64 \times 2 \times 2 = 256\text{ 点/帧}$**。
- **数字波束成形（DBF）规整角度网格**：BGT60TR13C 的 $3$ 根接收天线呈 L 形构成水平对与垂直对（阵元间距 $d = \lambda / 2$）。对只有 $2$ 阵元的单轴直接做补零 Angle-FFT 主瓣极宽且点云随机弥散；Argus 改用 $31$ 个导向波束做数字波束成形（步进达 $3^\circ$ 规整角度网格）：

$$P _ {\text{DBF}}(\theta _ k, \phi _ m, r, v) = \left| \sum _ {i=1}^{3} w _ i(\theta _ k, \phi _ m) \, Y _ i(r, v) \right|^2, \quad w _ i(\theta _ k, \phi _ m) = \exp\left(-j \frac{2\pi}{\lambda} \mathbf{p} _ i \cdot \mathbf{u}(\theta _ k, \phi _ m)\right)$$

其中 $Y _ i(r, v)$ 为第 $i$ 根接收天线的距离-多普勒复频谱，$\mathbf{p} _ i$ 为 L 形阵元坐标，$\mathbf{u}(\theta _ k, \phi _ m)$ 为第 $(k, m)$ 个波束方向单位向量。

### 3. 上肢引导跨注意力与 KAN 轻量网格回归网络

整套神经网络参数量仅 **$42.4\text{K}$**，包含三个核心模块：
1. **三级 PointNet++ 局部-全局几何提取**：对上、下半身多视角点云分别经三层 Set Abstraction 逐级聚合（第 1 层采样 $128$ 点，多尺度球半径 $0.1 / 0.2 / 0.4\text{ m}$；第 2 层采样 $64$ 点，半径 $0.2 / 0.4 / 0.8\text{ m}$；第 3 层全局池化），再经 Feature Propagation 恢复逐点/分区多尺度几何表征。
2. **非对称上肢引导多头交叉注意力（Upper-Guided Cross-Attention）**：第一视角下上半身离雷达近、无遮挡、观测置信度高，而下半身常被手臂或腹部半遮挡。Argus 显式固定信息流方向——以**下半身特征作 Query（$\mathbf{Q} _ {\text{low}}$）**，以**可靠的上半身姿态表征作 Key 与 Value（$\mathbf{K} _ {\text{up}}, \mathbf{V} _ {\text{up}}$）**：

$$\mathbf{F} _ {\text{low}}^{\ast} = \operatorname{Softmax}\left(\frac{\mathbf{Q} _ {\text{low}} \mathbf{K} _ {\text{up}}^{\top}}{\sqrt{d _ k}}\right) \mathbf{V} _ {\text{up}}$$

利用人体运动学耦合（如迈步摆臂协同、深蹲躯干前倾）修正被遮挡下肢的姿态歧义。
3. **LSTM + KAN（Kolmogorov-Arnold Network）高维关节旋转映射**：相邻帧特征先经 LSTM 建模运动连续性，随后放弃传统固定激活函数的 MLP，改用基于 Kolmogorov-Arnold 表示定理的 **KAN 层**回归 SMPL 的 $24$ 个三维关节旋转表示（如 6D 连续旋转矩阵 $\boldsymbol{\theta}$）：

$$\Phi(\mathbf{z}) = \sum _ {q=1}^{2 n + 1} \Phi _ q \left( \sum _ {p=1}^{n} \phi _ {q, p}(z _ p) \right), \quad \phi _ {q, p}(z _ p) = w _ b \, \operatorname{SiLU}(z _ p) + w _ s \sum _ {k} c _ k B _ k(z _ p)$$

其中边上可学习的单变量 B 样条函数 $\phi _ {q, p}$ 能以极少参数精细解耦左右视角与不同肢段间的非线性角度耦合，避免小样本过拟合，最后经可微 SMPL 蒙皮层输出三维人体网格顶点 $\hat{\mathbf{V}} \in \mathbb{R}^{6890 \times 3}$。

---

## 关键实验与消融

作者采集了 **$16$ 名受试者、$10$ 类日常全身运动（每类 $2$ 分钟）、累计超过 $200,000$ 帧**的同步双耳毫米波与单目 RGB 数据集，以平均顶点误差 **$V$（cm）**、平均关节点定位误差 **$S$（cm）** 与平均关节旋转角误差 **$Q$（$^\circ$）** 评测。

### 1. 主实验与消融对比：微型 1TX×3RX 双雷达 vs 专业 3TX×4RX 大雷达

| 方法 | 视角形态与硬件规格 | 单板重 / 功耗 | 顶点误差 $V \downarrow$ | 关节误差 $S \downarrow$ | 旋转误差 $Q \downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **mmMesh** (MobiSys'21) | 第三视角正面单雷达 (TI AWR1843, 3TX×4RX) | $\sim 137\text{ g}$ / $1.75\text{ W}$ | $9.4\text{ cm}$ | $8.7\text{ cm}$ | $9.9^\circ$ |
| **mmEgo** (SenSys'23 同级评测) | 第一视角头前单雷达 (TI IWR6843, 3TX×4RX) | $\sim 137\text{ g}$ / $1.75\text{ W}$ | $7.9\text{ cm}$ | $6.8\text{ cm}$ | $7.5^\circ$ |
| **Argus (MLP 回归头)** | 第一视角双耳磁吸 (BGT60TR13C×2, 1TX×3RX) | $7.5\text{ g}\times 2$ / $0.35\text{ W}\times 2$ | $6.9\text{ cm}$ | $5.3\text{ cm}$ | $6.6^\circ$ |
| **Argus (KAN 完整版)** | 第一视角双耳磁吸 (BGT60TR13C×2, 1TX×3RX) | **$7.5\text{ g}\times 2$ / $0.35\text{ W}\times 2$** | **$6.5\text{ cm}$** | **$5.0\text{ cm}$** | **$6.4^\circ$** |

- **系统级设计越级补偿器件劣势**：单颗 BGT60TR13C 仅等效 $2 \times 2$ 虚拟阵元，远弱于 IWR6843 的 $4 \times 4$ 阵列，但依靠双耳互补消除躯干自遮挡 + 距离能量补偿救回下肢点云，顶点误差较 mmEgo 与 mmMesh 分别降低 **17.7%** 与 **30.9%**；KAN 相比同维度 MLP 进一步将顶点误差从 $6.9\text{ cm}$ 压至 $6.5\text{ cm}$。
- **跨用户、跨宿主与跨分辨率鲁棒性**：全数据集平均 $V = 6.8\text{ cm}, S = 5.3\text{ cm}, Q = 6.6^\circ$（最难动作“侧向平衡触碰” $V = 7.7\text{ cm}$）；新未见用户仅采集 **30% 数据（约 $4.2$ 分钟）** 微调即可达到甚至超越单用户从头训练的精度；将磁吸配件从头戴耳机迁移至 VR 头显，$V$ 与 $S$ 仅轻微波动约 3.0% 与 5.7%；训练期 RGB 相机分辨率从 $640 \times 480$ 降至 $320 \times 240$ 伪标签监督质量依然稳健。

### 2. 端到端运行时账本

| 流水线阶段 | 运行硬件与实现 | 单帧耗时 | 瓶颈诊断 |
| :--- | :--- | :---: | :--- |
| **前端信号处理 (FFT+MTI+DBF)** | Intel i7 CPU (未优化纯 Python) | **$880.0\text{ ms}$** | 占总时延 98.5%，是当前阻碍在线 $10\text{ Hz}$ 实时的唯一卡口 |
| **PointNet++ + Attention + KAN 推理** | 移动端/边缘端轻量网络 ($42.4\text{K}$ 参数) | **$11.6\text{ ms}$** | 计算极轻，完全满足 $> 60\text{ Hz}$ 实时余量 |
| **SMPL 网格蒙皮渲染** | 标准线性混合蒙皮 | **$1.5\text{ ms}$** | 开销可忽略（若将前端信号处理移植为 C/DSP 预计总延迟 $< 80\text{ ms}$） |

---

## 失效边界与工程代价

1. **双耳水平面以上的头顶盲区**：两枚雷达朝下安装于耳侧以覆盖躯干与下肢，天线方向图无法照亮耳平面上方区域，遇到“双手高举过头顶、引体向上”等动作时上肢点云直接丢失。
2. **$1.5\text{ m}$ 距离门控上限对高身高用户的截断**：实验显示顶点误差与受试者身高呈明显正相关（身高 $1.90\text{ m}$ 的受试者误差最大），原因是硬门控区间 $[0.9, 1.5]\text{ m}$ 会切掉高个子用户直立时超出 $1.5\text{ m}$ 的足踝回波。
3. **蓬松大反射面衣物的镜面遮蔽**：穿着厚羽绒服等具有宽大光滑表层的衣物时，上肢与胸腹处的镜面反射显著增强并进一步遮蔽下肢，导致关节旋转误差明显抬升。
4. **Python 前端延迟与树莓派中转体积**：当前原型依赖树莓派 4 经 USB 同步双雷达，尚未集成为无线耳戴单芯片 SoC；且 $0.88\text{ s}$/帧的 Python 信号处理必须重写为嵌入式 C/硬件 FFT 加速后才具备真正实时交互能力。
5. **非零样本即戴即用**：由于不同用户臂展、腿长及佩戴间距引发近场散射分布偏移，完全未见用户仍需约 $4.2$ 分钟视频辅助校准微调。

---

## 技术谱系与导读关联

- **直接演进链**：**mmMesh**（Xue et al., MobiSys 2021，固定第三视角毫米波 SMPL 重建）$\to$ **mmEgo**（Li et al., SenSys 2023，开创第一视角头戴大雷达 HMR）$\to$ **Argus**（SenSys 2024，极简双耳配件多视角互补 + HMR 2.0 单目伪标签蒸馏 + KAN 轻量回归）。
- **与本站导读和其他射频论文的联系**：对应导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) 中的“跨模态师生蒸馏”与“人体姿态/网格感知”分支：
  - **监督范式同源**：与 [RF-Pose](/papers/rf-pose-through-wall/)、[RFMask](/papers/rfmask/) 及 [PanoRadar](/papers/panoradar/) 共享“训练期光学老师白送标签、部署期纯射频独立工作”的跨模态特权学习框架，但把老师从造价高昂的 13 相机阵列 / 64 线激光雷达降级为一颗普通网络摄像头 + HMR 2.0。
  - **人体感知粒度对照**：[RFPose-OT](/papers/rfpose-ot/) 与 [mmDiff](/papers/mmdiff/) 输出三维稀疏关节点骨架（$J \times 3$），[RFMask](/papers/rfmask/) 输出二维人形稠密剪影，而 Argus 直接恢复带体型与扭转姿态的完整三维人体表面网格（SMPL）。

---

## 原文信息

- **标题**：Argus: Multi-View Egocentric Human Mesh Reconstruction Based on Stripped-Down Wearable mmWave Add-on
- **作者**：Di Duan, Shengzhe Lyu, Mu Yuan, Hongfei Xue, Tianxing Li, Weitao Xu, Kaishun Wu, Guoliang Xing
- **会议**：ACM Conference on Embedded Networked Sensor Systems (SenSys), 2024
- **链接**：[arXiv:2411.00419](https://arxiv.org/abs/2411.00419)

```bibtex
@inproceedings{duan2024argus,
  title     = {Argus: Multi-View Egocentric Human Mesh Reconstruction Based on Stripped-Down Wearable mmWave Add-on},
  author    = {Duan, Di and Lyu, Shengzhe and Yuan, Mu and Xue, Hongfei and Li, Tianxing and Xu, Weitao and Wu, Kaishun and Xing, Guoliang},
  booktitle = {Proceedings of the ACM Conference on Embedded Networked Sensor Systems (SenSys)},
  year      = {2024}
}
```
