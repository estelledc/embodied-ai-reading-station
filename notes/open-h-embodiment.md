---
title: "Open-H-Embodiment: A Large-Scale Dataset for Enabling Foundation Models in Medical Robotics"
slug: open-h-embodiment
topic: dataset-eval
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2604.21017"
venue: arXiv
year: 2026
era: frontier
num: 184
generated_at: 2026-07-15
---

# Open-H-Embodiment：面向医疗手术机器人基础模型与世界模型的跨本体开放数据底座

## 一句话总结（TL;DR）

Open-H-Embodiment 联合全球 $50+$ 家科研与临床机构，汇集 $119$ 个医疗机器人子数据集、总计约 $780$ 小时**时间同步的配对内窥镜/医疗影像与机器人运动学轨迹（Paired Video & Kinematics）**，横跨 $20$ 种医疗机器人平台、$33$ 类手术与诊疗任务族及 $5$ 类环境层级；通过构建统一的 **$44$ 维跨本体动作空间**，支撑训练出首个开源医疗机器人基础 VLA 模型 **GR00T-H**（在 SutureBot 全流程自主缝合基准上实现 $25\%$ 端到端闭环打通，对照基线均为 $0\%$；离体猪腹壁组织 $29$ 步缝合序列平均成功率达 $64\%$）与跨 $9$ 种平台的动作条件手术世界模型 **Cosmos-H-Surgical-Simulator**。

---

## 场景与核心痛点

在通用桌面与家务机器人领域，[Open X-Embodiment](/papers/open-x-embodiment/) 与 [DROID](/papers/droid/) 已经通过百万级跨机构轨迹推动了多本体 VLA 基座模型落地；然而在对操作精度与安全性要求严苛得多的**医疗与微创手术机器人（Surgical & Medical Robotics）**领域，基础模型训练长期受困于四重结构性壁垒：

1. **带运动学配对的公开数据体量极度匮乏**：互联网虽有大量纯手术教学录像，但缺乏对应的器械关节角与末端位姿监督，无法直接训练闭环控制策略。此前社区长期依赖的经典基准 **JIGSAWS** 仅包含约 **$3$ 小时**（$103$ 条轨迹）台架干式模型操作，近期的 **SutureBot**（约 $6$ 小时自主缝合）与 **ImitateCholec**（约 $20$ 小时胆囊切除片段）仍停留在单平台十小时量级，相差通用机器人数据两到三个数量级。
2. **高度异构的丝传动机构与微创运动学约束**：微创腔镜手术机器人（如 da Vinci、dVRK、CMR Versius、Virtual Incision MIRA）普遍采用细长丝索驱动（Cable-Driven）腕部多自由度器械，且必须严格围绕腹壁戳卡支点做**远端运动中心（Remote Center of Motion, RCM）**枢轴运动；而医疗超声与辅助穿刺则使用刚性串联机械臂（如 Kuka LBR Med 14、Franka、UR5e），柔性内窥镜机器人又遵循连续体弯曲运动学——单平台小模型完全无法跨硬件迁移。
3. **通用桌面 VLA 零样本/微调迁移至精细外科直接失效**：桌面抓放水杯或积木的几何容差通常在 $\pm 15 \sim 30\text{ mm}$；而外科持针器夹持毫米级弧形缝合针、双臂空中交接针（Needle Handover）及软组织穿刺的有效几何容差仅为 **$\pm 0.5 \sim 1.5\text{ mm}$**。此前在 SutureBot 上的评测表明，直接拿通用 VLA（如 [OpenVLA](/papers/openvla/)、[$\pi _ 0$](/papers/pi0/)、GR00T-N1）与从零训练的小型多任务 [ACT](/papers/act-aloha/) 对比，缺乏大规模外科领域后训练的通用 VLA 反而大幅落败。
4. **活体试错禁区呼唤高保真动作条件仿真器**：临床与离体动物组织实验不允许未验证策略盲目探索，而传统有限元软组织加流体出血仿真极慢且存在显著视觉域鸿沟，亟需能根据器械动作预测组织视觉形变与交互后果的手术世界模型。

Open-H-Embodiment 的核心目标，正是联合多国医疗机器人实验室打通隐私合规与异构运动学接口，建立医疗机器人领域的首个大规模跨本体“视频 + 运动学”公共底座。

---

## 方法拆解

### 1. 五环境层级 $\times$ 二十种医疗本体的多源数据汇聚架构

Open-H-Embodiment 并非松散的手术视频合集，而是强制要求每份入库轨迹均具备**时间对齐的视觉观测流与机器人运动学/控制流**，在五个关键维度上构建分布覆盖：

- **规模与机构广度**：整合自 **$50+$ 家机构**贡献的 **$119$ 个独立数据集**，累计约 **$780$ 小时**（$770 \sim 780$ 小时）同步配对数据，较经典 JIGSAWS 扩容约 **$260$ 倍**。
- **$20$ 种医疗机器人与器械平台**：涵盖主流与新型微创手术机器人（Intuitive **da Vinci** 临床系统、开源科研套件 **dVRK / dVRK-Si**、**CMR Versius** 模块化手术臂、**Rob Surgical BiTrack**、**Virtual Incision MIRA** 微型单孔腔内机器人、**Moon Surgical Maestro** 持镜辅助系统）、医疗级与改装协作机械臂（**Kuka LBR Med 14**、**Franka Emika Panda**、**UR5e**，用于自主超声扫查与组织辅助牵引）、**柔性内窥镜机器人（Flexible Endoscopes）**、高保真手术仿真器以及带位姿追踪的手持腔镜器械。
- **$33$ 类医疗任务族（双粒度覆盖）**：既收录完整临床手术级别（Procedure-level）长程记录——如前列腺根治术（Prostatectomy）、腹腔镜胆囊切除术（Cholecystectomy）、子宫切除术（Hysterectomy）、疝修补术（Hernia Repair）；也密集覆盖高精度基础外科原语（Subtask-level）——如自主缝合（Suturing）、器械绕线打结（Knot Tying）、双臂缝合针交接（Needle Handover）、弯针拾取（Needle Pickup）、软组织牵拉暴露、血管夹闭与自主超声探头贴合扫查。
- **$5$ 类环境真实度阶梯**：数字物理仿真（Digital Simulation） $\to$ 硅胶/台架干式体模（Dry-lab Phantom） $\to$ 离体动物组织（*Ex Vivo* Tissue，如带皮猪腹壁） $\to$ 尸体解剖标本（Cadaveric） $\to$ 脱敏活体临床手术（Live Clinical Procedures）。

```
[50+ 医疗机构 · 119 个子数据集 · ~780 小时配对视频 + 运动学数据]
  • 20 种本体: da Vinci / dVRK(-Si) / CMR Versius / MIRA / BiTrack / Maestro / Kuka Med 14 / 柔性内镜...
  • 33 类任务族 × 5 类环境 (仿真 → 硅胶体模 → 离体组织 Ex Vivo → 大体标本 → 临床手术)
  │
  ▼  跨平台时空对齐、隐私脱敏与运动学标准化 ETL
[统一 44 维医疗跨本体动作空间 (a_t ∈ R^44) + 多视角内窥镜/超声/外视视频帧 + 任务语言指令]
  │
  ├───────────────────────────┬───────────────────────────┐
  ▼                           ▼
[下游基础策略: GR00T-H]      [下游手术世界模型: Cosmos-H-Surgical-Simulator]
 • 基座: NVIDIA GR00T-N1.6    • 基座: Cosmos-Predict 2.5 视频世界模型
 • 在 Open-H 上后训练 65k 步  • 输入初始内镜画面 + 未来运动学动作轨迹 a_{1:T}
 • 统一相对末端位姿增量动作块 • 单一权重横跨 9 种机器人平台自回归预测 (6×12=72 帧)
        │                                   │
        ▼                                   ▼
 SutureBot 全流程缝合 / OOD 扰动 /   硅胶体模与离体/临床软组织交互的
 33% 少样本微调 / 29 步离体猪组织     in-silico 视觉推演与策略预筛选 (L1 / SSIM)
```

### 2. 跨丝传动与串联臂的统一 $44$ 维动作空间映射

不同外科平台的原始关节空间完全不可通约：dVRK 单条患者侧操作臂（PSM）包含外俯仰、外偏航、套管轴向进给（棱柱关节）加上器械腕部滚转、俯仰、双钳片独立偏航，而 CMR Versius 或 Kuka Med 14 又是 $7\text{-DoF}$ 旋转关节臂，且双臂手术往往伴随第 $3$ 条辅助牵引臂与内窥镜持镜臂（ECM）协同移动。

Open-H 的核心接口设计是**放弃在异构电机关节角上硬对齐，转而在统一的相对末端执行器（Relative End-Effector, EEF）笛卡尔空间构建标准化的 $44$ 维动作张量 $\mathbf{a} _ t \in \mathbb{R}^{44}$**：
- 将主左手器械臂、主右手器械臂、辅助第三器械臂及持镜/超声探头臂分配至固定的语义槽位（每条分支槽位编码相对于当前相机/局部参考系的三维平移增量 $\Delta \mathbf{p} \in \mathbb{R}^{3}$、连续六维旋转矩阵列表示或轴角增量，以及归一化钳口开合角 $g \in [0, 1]$，外加有效臂槽激活掩码）；
- 对于单臂超声或双臂台架数据，仅激活对应槽位并对空缺槽位施加损失屏蔽（Action Masking），从而让同一套扩散/流匹配动作解码器同时吸收双臂腔镜缝合、三臂组织牵拉与单臂超声扫查的几何运动先验。

**最小微创支点（RCM）杠杆误差与外科容差手算算例**：
为什么外科策略不能容忍普通桌面机器人常见的“几度姿态抖动”？考虑一根经腹壁套管支点（RCM 点 $\mathbf{p} _ {\text{RCM}}$，该点在腹壁上严禁产生横向平移以免撕裂创口）伸入腹腔的微创持针器：设支点到体腔内器械腕部的插入深度为 $L _ {\text{in}} = 120\text{ mm}$，持针器钳口夹持一枚半径 $r _ n = 8\text{ mm}$ 的半圆弧形缝合针。
- 若策略在器械杆俯仰/偏航角上出现看似微不足道的角度预测偏差 $\delta \theta = 1.8^\circ \approx 0.0314\text{ rad}$，仅由支点杠杆臂放大在腕部产生的横向位置误差就达到：

$$\Delta x _ {\text{wrist}} = L _ {\text{in}} \cdot \sin(\delta \theta) \approx 120\text{ mm} \times 0.0314 = \mathbf{3.77\text{ mm}}$$

- 若叠加腕部滚转角偏差 $\delta \phi = 8^\circ \approx 0.140\text{ rad}$，弯针针尖还会额外偏移 $r _ n \cdot \delta \phi \approx 1.12\text{ mm}$，最坏合成空间偏差接近 **$4.9\text{ mm}$**！
- 而 SutureBot 双臂空中交接针（Needle Handover）中，对侧持针器钳口宽度仅约 $1.5 \sim 2.0\text{ mm}$，弯曲金属针身直径不足 $0.8\text{ mm}$——**约 $1.5\text{ mm}$ 以上的空间偏差就会直接夹空或把弯针弹飞**。这组几何账本直观揭示了为何通用桌面 VLA 必须经过 $780$ 小时高精度外科运动学数据的领域后训练（Post-training）才能收敛到毫米级控制流形。

### 3. 双下游基础模型：GR00T-H 与 Cosmos-H-Surgical-Simulator

论文用两类互补的基础模型验证 Open-H 数据底座的赋能价值：
1. **GR00T-H（医疗机器人基础 VLA）**：以 NVIDIA **GR00T-N1.6** 通用多模态基座为起点，在 Open-H 跨本体混合语料上执行 **$65,000$ 步**领域后训练。视觉语言骨干编码内窥镜双目/单目帧与外科子任务文本提示，底层条件动作专家在 $44$ 维统一动作空间中输出高频平滑动作块，并在训练集中显式保留“掉针重拾、穿刺偏位退针重扎”等错误恢复（Recovery）轨迹，赋予长程闭环纠错能力。
2. **Cosmos-H-Surgical-Simulator（跨平台动作条件手术世界模型）**：基于 **Cosmos-Predict 2.5** 视频生成基座在 Open-H 外科混合子集上微调。给定初始内窥镜图像 $I _ 0$ 与未来一段 $44$ 维器械运动学动作序列 $\mathbf{a} _ {1:T}$，模型以每次 $12$ 帧为一块自回归推演长达 $72$ 帧（$6$ 个生成块）的未来内窥镜画面，单套模型权重即可驱动 **$9$ 种不同手术机器人平台**的器械-软组织视觉交互模拟。

---

## 关键实验与消融

### 1. 医疗手术机器人数据集代际规模对比（原文 Table 1）

| 数据集 | 发布年份 | 配对运动学总时长 | 子数据集 / 机构数 | 机器人平台数 | 环境与任务覆盖范围 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **JIGSAWS** | 2014 | $\sim 3\text{ 小时}$（$103$ 条） | $1$ / $1$ | $1$（da Vinci） | 单一硅胶干式台架：$3$ 项基础训练动作（缝合/打结/穿环） |
| **SutureBot** | 2025 | $\sim 6\text{ 小时}$ | $1$ / $1$ | $1$（dVRK） | 单平台高精度台架多阶段自主缝合基准 |
| **ImitateCholec** | 2025 | $\sim 20\text{ 小时}$ | $1$ / $1$ | $1$ | 单一胆囊切除术分段操作演示 |
| **Open-H-Embodiment** | **2026** | **$\sim 780\text{ 小时}$** | **$119$ / $50+$** | **$20$ 种平台** | **$33$ 类任务族 $\times 5$ 类环境（仿真/台架/离体/大体/临床）** |

### 2. SutureBot 自主缝合基准、数据效率与离体组织验证（原文 Figure 3 & Figure 4）

在基于 dVRK 的多阶段长程自主缝合基准 **SutureBot**（串联拾针、双臂交接针、组织穿刺入针、拔针出针等全链条，包含正常演示与恢复轨迹）及真实生物组织上，GR00T-H 与主流通用 VLA 及专用模仿基线的定量对比如下：

| 评测维度与实验设置 | GR00T-H（本文，Open-H 后训练） | GR00T-N1.6（无 Open-H 后训练） | 多任务 ACT（从零训练） | LingBot-VA 等其他对照 | 核心实验结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SutureBot 全流程端到端闭环完成率** ($n=20$) | **$25.0\%$**（$5 / 20$） | $0.0\%$（$0 / 20$） | $0.0\%$（$0 / 20$） | $0.0\%$（$0 / 20$） | **唯一打通多阶段全链条自主缝合的模型** |
| **OOD 未见创口构型与光照扰动**（$3$ 子任务均值） | **$54.0\%$** | $30.0\%$ | $5.0\%$ | — | 抗视觉与几何偏移能力达从零 ACT 的 **$10.8$ 倍** |
| **少样本微调效率（$33\%$ 数据 $\approx 2\text{h}$ vs $100\% \approx 6\text{h}$）** | $33\%$ 数据即追平/反超全量基线 | 显著落后于 GR00T-H | 低数据区退化剧烈 | — | Open-H 预训练大幅降低单医院本地采数负担 |
| **离体带皮猪腹壁（*Ex Vivo*）$29$ 步缝合序列** ($n=290$) | **$64\%$**（$64\% \sim 65\%$） | — | — | — | 在真实黏滑形变生物软组织上保持逾六成子步可靠度 |

补充实验发现：
- **跨新型商业手术平台正迁移**：将 Open-H 后训练权重迁移微调至模块化手术臂 **CMR Versius**、微型单孔腔内机器人 **Virtual Incision MIRA** 及 **dVRK-Si** 时，任务收敛速度与成功率一致优于未经过医疗预训练的初始化权重。
- **Cosmos-H 世界模型生成保真度（Table S4）**：在横跨 $9$ 种平台的 $72$ 帧（$6 \times 12$ 帧）动作条件自回归滚动推演中，Cosmos-H 在干式台架体模（Benchtop/Phantom）与真实生物组织（*Ex Vivo* / 大体 / 临床内镜）两类域上均保持平稳的低逐帧 $L _ 1$ 像素误差与高结构相似度（SSIM），能够忠实响应动作输入渲染出持针器开合与软组织局部牵拉凹陷。

---

## 失效边界与工程代价

1. **学术基准突破绝不等于临床手术安全可用（$25\%$ vs 临床零容忍红线）**：GR00T-H 在 SutureBot 全流程端到端缝合上的 $25\%$（$5 / 20$）完成率与离体猪皮组织的 $64\%$ 平均子步成功率，虽是自主外科研究从 $0\%$ 迈出的重要一步，但距离活体临床手术要求的极高可靠性、血管神经零误伤以及三类医疗器械监管认证仍有质的鸿沟，严禁将其解读为“已可独立替医生主刀”。
2. **丝传动非线性迟滞与无尖端接触力传感器的物理盲区**：dVRK 等丝驱器械随着钢丝绳疲劳松弛与套管摩擦变化，电机端编码器解算出的名义正运动学末端位姿与内窥镜画面里的真实钳口位置常存在 **$1 \sim 3\text{ mm}$ 动态滞回误差**；且现有临床腔镜器械绝大多数缺乏尖端六维力传感器，策略只能靠视觉画面里组织的微小形变间接猜测拉线张力，在打结收紧或脆弱实质脏器缝合时存在撕裂组织或拉断缝线的风险。
3. **长尾平台偏置与严格医疗合规限制**：$119$ 个子数据集中 dVRK / da Vinci 等主流腔镜系统与常见子任务占据时长大头，罕见专科器械与高风险出血应急处置样本依然高度稀疏；同时临床与尸体标本数据受伦理审查（IRB）、患者隐私脱敏及各机构独立非商业开源协议（License）严格约束，不可随意混入商业闭源训练管线。
4. **视频世界模型的生物力学幻觉**：Cosmos-H 通过像素级扩散生成高 SSIM 的未来内镜帧，但在极端大力牵拉、动脉突发喷射出血或未见病灶解剖变异下，缺乏底层连续介质力学守恒约束，可能生成“器械穿过组织却未撕裂出血”的物理幻觉画面。

---

## 技术谱系与导读关联

- **从通用跨本体到高危垂直领域跨本体**：Open-H-Embodiment 将 [Open X-Embodiment](/papers/open-x-embodiment/) 的社区数据联邦模式与 [Cosmos World Foundation Model](/papers/cosmos-world-foundation/) / [UniSim](/papers/unisim/) 的动作条件世界模型范式系统引入医疗机器人领域，回答了“当目标容差收缩至亚毫米且物理试错受严格伦理限制时，如何构建垂直领域具身基座”。
- **导读与站内论文联动**：对应本站导读 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch15：具身世界模型](../guide/ch15-world-models.md)：
  - 对比同属精细双臂操作的 [ACT-ALOHA](/papers/act-aloha/)（桌面双臂准静态装配），可看清丝索传动 RCM 约束与生物软组织黏弹性带来的额外控制维度；
  - 对比通用开源 VLA [OpenVLA](/papers/openvla/) 与 [$\pi _ 0$](/papers/pi0/)，Open-H 的 SutureBot 实验给出了强有力的实证——**互联网通用图文与家务抓放预训练无法替代高精度专业领域的配对运动学后训练**；
  - 若关注另一种依赖高频六维力/触觉传感器的接触丰富真机数据集，可横向对照阅读 [RH20T](/papers/rh20t/)。

---

## 原文信息

- **标题**：Open-H-Embodiment: A Large-Scale Dataset for Enabling Foundation Models in Medical Robotics
- **作者**：Open-H-Embodiment Consortium, Nigel Nelson, Juo-Tung Chen, Jesse Haworth, Xinhao Chen, Axel Krieger, Mathias Unberath, et al.
- **发表状态**：arXiv preprint, 2026
- **链接**：[arXiv:2604.21017](https://arxiv.org/abs/2604.21017) · [项目主页](https://open-h.github.io/open-h-embodiment/) · [GitHub 仓库](https://github.com/open-h/open-h-embodiment)

```bibtex
@article{nelson2026openh,
  title   = {Open-H-Embodiment: A Large-Scale Dataset for Enabling Foundation Models in Medical Robotics},
  author  = {{Open-H-Embodiment Consortium} and Nelson, Nigel and Chen, Juo-Tung and Haworth, Jesse and Chen, Xinhao and others},
  journal = {arXiv preprint arXiv:2604.21017},
  year    = {2026}
}
```
