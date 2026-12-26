---
title: "Through-Wall Pose Imaging in Real-Time with a Many-to-Many Encoder/Decoder Paradigm"
slug: rf-pose-through-wall
topic: rf
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: papers/rf-pose-through-wall/paper.md
venue: arXiv
year: 2019
era: classic
num: 91
generated_at: 2026-06-25
---

# Through-Wall Pose Imaging：基于多对多时空编解码与区域提议的实时穿墙人体姿态感知

## 一句话总结（TL;DR）

本文围绕 MIT **RF-Pose** 开创的宽带射频穿墙姿态感知范式，针对 Sub-10 GHz 射频波长（$\lambda \sim 5\text{ cm}$）下人体肢体呈**镜面反射导致单帧只有部分肢体可见**的物理痛点，基于商用 $3 \sim 10\text{ GHz}$ 宽带 FMCW 阵列（Walabot）构建了一套**跨模态 OpenPose 视觉教师监督 + 显式穿障碍物采集 + 残差 CNN + 区域提议网络（RPN）+ 多对多 LSTM 时序拼接**的实时穿墙多人 15 关键点（BODY-15）姿态估计管线。

---

## 场景与核心痛点

在地震废墟搜救、浓烟火场生命探测与养老院非接触监护场景中，被困者或老人往往被木板、砖墙、石膏干墙（Drywall）或浓烟彻底遮挡。高频毫米波（$77 \sim 100\text{ GHz}$）虽分辨率较高，但在砖石与混凝土墙体中衰减极大难以穿墙；而 **$3 \sim 10\text{ GHz}$（中心波长 $\lambda \approx 5\text{ cm}$）超宽带/Wi-Fi 频段电磁波**既能穿透木板、干墙、砖块等常见非金属建筑材料，又能在高含水量的人体表面产生显著反射。

![穿墙射频姿态感知系统物理链路：3~10 GHz 宽带射频阵列穿透中间墙体障碍捕捉人体反射回波，经深度时空解码器还原被挡人体的 15 关节点骨架](../papers/rf-pose-through-wall/images/img_000.jpg)

然而，把 $3 \sim 10\text{ GHz}$ 射频回波变成完整人体骨架，面临与光学相机截然不同的两个物理瓶颈（原文 Section II & Section VII）：

1. **人体肢体的镜面反射闪烁效应（Limb Specularity & Flickering）**：可见光波长（$\sim 0.5\text{ }\mu\text{m}$）远小于皮肤和衣物纤维粗糙度，单帧照片即可通过漫散射同时看清全身四肢；而在 $\lambda \approx 5\text{ cm}$ 的射频波段下，人体躯干、大腿与小臂对电磁波如同一面面**弯曲的镜子**——单帧时刻只有表面法线恰好正对天线阵列的那个肢体片段会把能量反射回来，倾斜的手臂和小腿回波直接弹向别处而“隐身”！单帧一对一映射注定残缺不全。
2. **穿墙衰减畸变与手工标注不可行**：三维射频功率体素没有直观边缘轮廓，人工根本无法在射频热力图上标出膝盖和手肘；且电磁波穿过砖墙、木板时会引入额外的介质折射延迟、功率衰减与杂波。

![可见光漫散射与 5 cm 波长射频镜面反射对比：单帧射频只能捕获法线朝向天线的局部肢体，必须靠跨时间步运动把不同时刻闪现的肢体拼回完整人体](../papers/rf-pose-through-wall/images/img_003.jpg)

---

## 方法拆解

系统将 FMCW 三维阵列预处理、显式置入障碍物的跨模态视觉师生采集，以及“CNN 空间编码 $\to$ RPN 多人实例框提议与重识别 $\to$ 多对多 LSTM 时序肢体聚合”串联为端到端架构（核对原文 Section V–VIII）：

![多对多时空编解码整体架构：双投影射频热力图经残差 CNN 提取特征，由 RPN 定位并关联场景内各独立人员实例，再送入 LSTM 跨时间步累积镜面闪现肢体输出连续 15 点骨架](../papers/rf-pose-through-wall/images/img_004.jpg)

```
3~10 GHz 宽带 FMCW 天线阵 (Walabot)
   │ 差频测距 Δt = Δf / k (Δr = c / 2B) + 阵列波束测角 (Δθ = 0.886 λ / nd)
   │ 球坐标反射功率体素 R(θ, φ, r) ──► 笛卡尔坐标变换 (x, y, z) ──► 水平 (XY) 与垂直 (XZ) 双通道射频投影热力图 x_t^[RF]
   ▼
[1. 残差卷积特征编码 (ResCNN)]  提取单帧抗杂波多尺度空间射频特征
   ▼
[2. 区域提议与跨帧身份关联 (RPN + Re-ID 损失)]  框出场景中所有独立人体实例 P，用特征对比损失保持同人跨帧 ID 一致
   ▼
[3. 多对多循环解码 (Many-to-Many LSTM)]  聚合连续多帧历史隐状态 (拼接不同步闪现的躯干与四肢)
   ──► 指数加权分类头输出每人每帧 BODY-15 (15 关节点) 二维坐标 ŷ_t  ◄──(训练期跨模态监督)── 共轴无遮挡相机 OpenPose 教师 y_t
```

### 1. 宽带 FMCW 阵列物理分辨率与球-笛卡尔双投影（Section V & VI）

前端采用覆盖 $3 \sim 10\text{ GHz}$ 频段的宽带天线阵（Walabot Developer 平台）。设发射线性调频斜率为 $k = B / T_c$，扫频带宽为 $B$，阵元数为 $n$、间距为 $d$，系统的物理距离分辨率 $\Delta r$ 与半功率波束角分辨率 $\Delta \theta$ 分别为（原文 Eq. 1–3）：

$$\Delta t = \frac{\Delta f}{k}, \quad \Delta r = \frac{c}{2 B}, \quad \Delta \theta = 0.886 \frac{\lambda}{n d}$$

**参数量级算例**：在 $3 \sim 10\text{ GHz}$（若取有效工作带宽 $B = 2 \sim 7\text{ GHz}$，中心波长 $\lambda \approx 5\text{ cm}$）下，距离分辨率可达 $\Delta r \approx 2.1 \sim 7.5\text{ cm}$，远优于 $20\text{ MHz}$ 窄带 Wi-Fi 的 $7.5\text{ m}$；但受限于便携设备十余厘米的物理孔径 $n d \approx 15\text{ cm}$，角分辨率 $\Delta \theta \approx 0.886 \times \frac{5}{15} \approx 0.30\text{ rad} \approx 17^\circ$，在 $3\text{ m}$ 外横向光斑仍达约 $0.9\text{ m}$。

SDK 输出球坐标系下的三维反射能量场 $R(\theta, \phi, r)$ 后，先按球-笛卡尔公式（原文 Eq. 4）：

$$x = r \sin\theta, \quad y = r \cos\theta \sin\phi, \quad z = r \cos\theta \cos\phi$$

重采样至三维直角空间，为压缩三维卷积开销（参考 MIT RF-Pose 的双平面分解思想），将其正交投影为**水平俯视热力图（Horizontal XY）与垂直前视热力图（Vertical XZ）**两个二维射频通道 $\mathbf{x} _ t^{[\text{RF}]}$。

### 2. 带真实物理遮挡板的跨模态师生采集设计（Section VIII-B & C）

同步采集的每个时间步包含 $5$ 个通道：$2$ 个射频热力图通道 + $3$ 个共轴光学相机 RGB 通道。预训练视觉教师模型 $\mathcal{M} _ T$（OpenPose）从 RGB 画面自动解算 **BODY-15** 骨架标签 $\mathbf{y} _ t = \mathcal{M} _ T(\mathbf{x} _ t^{[\text{RGB}]})$（包含头、双肩、双肘、双手、双髋、双膝、双脚共 $15$ 个核心大关节，主动舍弃射频波长无法分辨的手指/五官细点）。

**防纯视距过拟合技巧**：如果在训练时雷达和人之间毫无遮挡，学生模型 $\mathcal{M} _ S$ 一旦在测试时隔墙就会因信噪比衰减与相位折射而崩盘；但若真砌一堵墙，训练期旁边的教师摄像头也被挡住提不出真值标签了！作者专门在雷达天线正前方架设一块**仅遮挡射频视场、同时把光学摄像头架高/错位避开遮挡**的附加测试架，在训练采集阶段交替插入**木板、红砖、石膏干墙、混凝土板、塑料、纸板、隔热棉、地毯与水雾树叶**等十余种介质，迫使学生模型直接学会剥离真实穿墙衰减与介质杂波。

### 3. RPN 多人实例关联与多对多 LSTM 时序拼接（Section VIII-E ~ I）

1. **残差 CNN + 区域提议网络（RPN）**：残差卷积主干从双通道射频热力图提取空间特征后，由 Faster R-CNN 风格的 RPN 预测场景中所有潜在人体候选框，并引入跨时间步实例对比关联损失（同人跨帧特征内积拉向 $+1$，异人推向 $-1$），解决多人穿墙跟踪时的身份跳变。
2. **多对多（Many-to-Many）LSTM 时序解码**：不同于单帧一对一回归，LSTM 接收连续时间窗口内每个人的感兴趣区域特征序列 $\lbrace \mathbf{f} _ {p, t-W:t} \rbrace$，将人物迈步过程中第 $t-3$ 帧闪现的左小腿回波、第 $t-1$ 帧闪现的右前臂回波与当前帧躯干回波在记忆单元中融合成完整的 15 点全身姿态序列，并采用指数加权像素分类损失抑制高维输出网格上的背景过拟合。

---

## 关键实验与消融

- **穿多材质遮挡的连续骨架恢复**：在隔着木板、干墙、砖块等不透明遮挡物的测试场景下（光学相机画面完全被遮挡失效），系统仅凭射频回波即可实时连续输出被挡活动人员的 15 关节点二维骨架与步态轨迹。
- **时序多对多 LSTM vs. 单帧模型消融**：去掉 LSTM 仅做单帧 CNN 解码时，由于 $\sim 5\text{ cm}$ 波长镜面反射效应，静止或斜向摆动的手肘、小腿关键点频繁出现帧间丢失与剧烈闪烁（Flickering）；引入多对多时序记忆后，四肢连续性与完整性显著改善。
- **显式障碍物增强训练增益**：在训练集中混入十余种建筑介质穿墙样本后，模型在未见隔墙厚度下的信噪比鲁棒性明显优于纯视距训练模型。

---

## 失效边界与工程代价

1. **完全静止人体的肢体不可见边界**：多对多 LSTM 能拼齐全身的前提是“人在走动或做动作，使各肢体法线在不同时刻扫过天线方向”外加呼吸胸腔微动；若被困者完全昏迷静止且四肢法线恰好斜偏离雷达阵列，远离法向的四肢末端很难仅凭静态杂波还原。
2. **金属屏蔽墙与远距角分辨率退化**：钢筋密集的厚承重混凝土墙或金属防盗门会强烈反射/屏蔽 $3 \sim 10\text{ GHz}$ 信号；且便携阵列孔径仅十余厘米，距离超过 $5 \sim 8\text{ m}$ 后两人并排紧挨站立时难以在角度维拆开。

---

## 技术谱系与导读关联

- **谱系定位**：承接 MIT **RF-Pose**（Zhao et al., CVPR 2018）的跨模态视觉监督与双平面射频表征思想，将其落地到便携消费级宽带 FMCW 模块（Walabot）并强化了 RPN + 多对多 LSTM 时空聚合；向下延伸至零硬件改造的 [Person-in-WiFi](/papers/person-in-wifi/)、轮廓分割 [RFMask](/papers/rfmask/) 与三维扩散姿态生成 [mmDiff](/papers/mmdiff/)。
- **具身导读连接**：Sub-10 GHz 穿墙能力与 77 GHz 毫米波高分辨成像的频段物理权衡详见 [Ch19: 射频感知](../guide/ch19-rf-perception.md)。

---

## 原文信息

- **标题**：Through-Wall Pose Imaging in Real-Time with a Many-to-Many Encoder/Decoder Paradigm
- **作者**：Kevin Meng, Yu Meng
- **年份与来源**：2019（本地全文快照 `papers/rf-pose-through-wall/paper.md`；核心基础方法亦参见 MIT CSAIL 同系经典 M. Zhao et al., *Through-Wall Human Pose Estimation Using Radio Signals*, IEEE/CVF CVPR 2018）
