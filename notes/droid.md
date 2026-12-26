---
title: "DROID"
slug: droid
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.12945"
venue: RSS
year: 2024
era: frontier
num: 34
generated_at: 2026-07-01
---

# DROID：统一硬件栈下的大规模真实开放场景操作数据集

## 一句话总结（TL;DR）

DROID 由全球 13 家机构使用 **18 套软硬件完全一致的便携式 Franka Panda 采集台**，在 **52 栋建筑的 564 个真实室内场景**中采集了 **76,000 条成功遥操作轨迹（约 350 小时、1,417 个已标定第三视角相机机位）**；在固定 Diffusion Policy 架构下采用 50/50 批次混训（Co-training），相比次优的 Open X-Embodiment 混训基线在域内与分布外（OOD）评测中分别取得 **+22% 与 +17% 的平均绝对成功率提升**。

---

## 场景与核心痛点

机器人操作策略长期受困于“温室过拟合”：在实验室固定桌面、固定顶光和固定三脚架机位上达到 90% 成功率的模仿学习模型，一旦推入真实家庭厨房或办公室——台面高度改变 $15\text{ cm}$、窗外逆光变化、相机外参微调或桌角多出几件杂物——成功率便断崖式下跌。

在 DROID 之前，大规模真机数据集沿着两条路线各自撞上了瓶颈：
- **单本体窄场景数据集**：如 [RT-1](/papers/rt-1/)（约 13 万条轨迹但集中在少数办公室厨房区域）、[BridgeData V2](/papers/bridgedata-v2/)（60,096 条轨迹、82 类动词，但仅覆盖 24 个玩具/实验室台面场景）与 [RH20T](/papers/rh20t/)（仅 7 类实验室桌面场景），视觉背景与空间三维工作域分布过窄。
- **跨本体异构聚合数据集**：[Open X-Embodiment (OXE)](/papers/open-x-embodiment/) 汇聚了 22 种机械臂形态共 140 万余条轨迹，但由于各实验室自由度、控制器频率、夹爪行程与相机配置完全不同，只能被迫做粗粒度 7D 末端动作归一化，且绝大多数子集缺失逐场景相机外参标定（Camera Extrinsics），无法支撑依赖精确多视角三维几何的操作策略。
- **无本体手持夹具路线**：如 Dobb-E 用手持抓取杆在 216 个家庭场景采集数据，成本虽低，却丢失了真实 7-DoF 机械臂的关节运动学约束与遮挡动力学。

DROID 要回答的核心科学问题是：**锁死单一标准化的工业级机械臂硬件与控制栈，将采集预算全部投入到跨洲、跨建筑、跨机位的真实世界（In-the-Wild）场景与视角多样性上，能否直接转化为下游策略的分布外泛化增益？**

![DROID 动作动词长尾分布与 13 大类交互物体语义分布（对照 Bridge V2 / RH20T / RT-1）](../papers/droid/images/img_001.jpg)

---

## 方法拆解

### 1. 分布式同构便携采集平台与传感器张量契约

为让北美、欧洲、亚洲 13 家机构的 50 名采集员能够在一年内把机器人推进真实卧室、洗手间、住户厨房与办公室，DROID 设计了单电源线供电、带脚轮的可升降便携式工作台（见下图），全站点严格锁定同一套硬件 BOM 与实时控制频率 $f _ c = 15\text{ Hz}$：

![DROID 便携式同构采集硬件栈：升降移动底座、Franka Panda 7-DoF、Robotiq 2F-85 夹爪、双 ZED 2 外部立体相机、ZED Mini 腕部立体相机与 Quest 2 遥操手柄](../papers/droid/images/img_000.jpg)

每个控制时间步 $t$（采样间隔 $\Delta t = 66.7\text{ ms}$）同步落盘的多模态观测与动作契约如下：
- **三路硬件同步双目立体视觉**：两台架设在可调魔术臂上的第三视角 **ZED 2** 双目相机 + 一台固连在法兰末端的腕部 **ZED Mini** 双目相机，同步录制双目 RGB 图像流（及视差恢复深度所需的基线内参 $K _ {1:3}$）。
- **逐机位相机外参标定 $T _ {B, C _ i} \in SE(3)$**：每次移动机位后，采集员手持棋盘格运行 OpenCV 手眼标定，在数据集中精确写入全部 **1,417 个独立外部视角**相对于机械臂基座系 $B$ 的刚体变换：

$$\mathbf{p} _ {B} = R _ {B, C _ i}\,\mathbf{p} _ {C _ i} + \mathbf{t} _ {B, C _ i}, \qquad T _ {B, C _ i} = \begin{bmatrix} R _ {B, C _ i} & \mathbf{t} _ {B, C _ i} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in SE(3)$$

- **双空间本体状态与动作指令**：基于开源 Polymetis 实时阻抗控制栈，操作员通过 **Meta Quest 2** VR 手柄以空间 6-DoF 位姿加连续扳机控制机械臂。底层**同时记录关节空间与笛卡尔末端空间**两组真值状态与目标动作——关节角 $\mathbf{q} _ t \in \mathbb{R}^7$、关节角速度 $\dot{\mathbf{q}} _ t \in \mathbb{R}^7$、末端位姿 $\mathbf{x} _ t \in \mathbb{R}^6$（三维平移 + 欧拉角/旋转）以及 Robotiq 2F-85 连续夹爪开度 $g _ t \in [0, 1]$。下游无论是训练关节空间策略还是末端空间策略，均无需事后补跑存在奇异解误差的正逆运动学转换。

### 2. 防采样偏置的短驻场协议与三维工作空间覆盖

为防止采集员图省事在同一张桌子上连录几千条简单抓放，DROID 在采集 GUI 中内置了强约束协议：
1. **短驻场强制轮换**：单个场景通常采集不超过 $100$ 条轨迹（约 $20$ 分钟）即推车转移至下一个房间或工作台面；且原文严格界定“新场景（Scene）”必须更换物理房间或实质性转换工作区域，仅铺一块桌布或换几个物体不计入新场景。最终覆盖 10 大建筑功能区（工业办公区、家庭厨房、工业茶水间、办公室、客厅、走廊储物间、卧室、餐厅、浴室、洗衣房，共 **564 个真实场景**）。
2. **周期性在线场景扰动（Scene Augmentation）**：采集途中 GUI 随机弹窗强制要求采集员执行四类物理扰动之一——轻推升降桌底座改变基座相对几何、挪动第三视角相机并重标定外参、开关室内灯光或拉合窗帘、增减桌面杂物（Clutter），同时由系统从当前场景可行任务池中随机抽取目标任务，打破人为偏好。
3. **多标注语言对齐与失败样本开源**：事后通过众包平台（tasq.ai）为每条轨迹补充最多 **3 条独立撰写的自然语言指令**（经 GPT-4 语义归一化提取出 86 类核心操作动词）；除主数据集 76,000 条成功轨迹外，还将采集过程中标记失败的约 **16,000 条失败轨迹**一并开源供离线强化学习与错误恢复研究。

![DROID 与 Bridge V2、RT-1、RH20T 在 10 类真实室内建筑场景上的数量分布对比](../papers/droid/images/img_002.jpg)

### 3. 数据存储账本与 50/50 混训（Co-training）验证管线

```text
[18 套同构 Franka 台 @ 564 真实场景] ──► 76k 成功轨迹 (15 Hz × 平均 ~16.6 s ≈ 1.89×10^7 帧对)
                                                │
       ┌────────────────────────────────────────┴────────────────────────────────────────┐
       ▼ 50% 目标域少量示范 (50~150 条)                                                  ▼ 50% 预训练大池混采
  𝒟_in-domain                                                        𝒟_DROID (76k)  或  𝒟_OXE (Octo 筛选集)
       └────────────────────────────────────────┬────────────────────────────────────────┘
                                                ▼
      固定 Diffusion Policy: 2×RGB(128×128)→ResNet-50 + 语言→冻结 DistilBERT + Proprio
                                                ▼
                 U-Net 1D 扩散头输出 H_p = 16 步 7D 绝对末端动作块，开环执行 H_a = 8 步
```

**轨迹时间与采样账本手算**：总有效交互时长约 $350\text{ 小时} = 1.26 \times 10^6\text{ 秒}$，分摊至 $76{,}000$ 条成功轨迹，平均每条轨迹物理时长为 $\bar{T} = 1.26 \times 10^6 / 76{,}000 \approx 16.58\text{ s}$，对应 $15\text{ Hz}$ 下约 $N _ {\text{step}} \approx 249$ 个控制步，全集共约 $1.89 \times 10^7$ 个多视角同步时间步（其中三路双目共 6 路高清视频流原始压缩存储达数 TB 量级）。

为纯粹检验**数据分布本身**的价值而不混入大模型架构变量，作者固定采用 Robomimic 实现的 **[Diffusion Policy](/papers/diffusion-policy/)** 作为统一探针，训练小批量（Batch）按混合比 $\alpha = 0.5$ 构造联合去噪目标：

$$\mathcal{L} _ {\text{co-train}}(\theta) = \frac{1}{2}\,\mathbb{E} _ {(\mathbf{o}, \mathbf{A} _ 0) \sim \mathcal{D} _ {\text{in}}}\Big[\big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ \theta(\mathbf{A} _ k, \mathbf{o}, k) \big\rVert _ 2^2\Big] + \frac{1}{2}\,\mathbb{E} _ {(\mathbf{o}, \mathbf{A} _ 0) \sim \mathcal{D} _ {\text{aux}}}\Big[\big\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ \theta(\mathbf{A} _ k, \mathbf{o}, k) \big\rVert _ 2^2\Big]$$

其中 $\mathbf{A} _ 0 \in \mathbb{R}^{16 \times 7}$ 为未来 $16$ 步绝对末端位姿与夹爪动作序列（推理期开环执行前 $8$ 步），辅助数据池 $\mathcal{D} _ {\text{aux}}$ 分别代入：(1) 空集（仅训目标任务少量示范）、(2) DROID 全集（剔除 1.6 万条失败轨迹）、(3) 经 Octo 团队筛选的 OXE 高质量子集（剔除占 5% 但场景高度单一且原始体积过大的 Language Table）。

---

## 关键实验与消融

### 1. 主流真机操作数据集横向参数对比（原文 Table I）

| 数据集 | 成功轨迹数 | 独立物理场景数 | 动词类别数 | 本体形态 | 自然语言标注 | 逐场景相机外参标定 |
|---|---:|---:|---:|---|---|---|
| [BridgeData V2](/papers/bridgedata-v2/) | 60.1k | 24 | 82 | 单一 WidowX 250 | 有 | 无 |
| [RH20T](/papers/rh20t/) | 110k（含多视角拆分） | 7 | 33 | 7 种机械臂 | 模板级 | 有 |
| [RT-1](/papers/rt-1/) | 130k | 少数办公厨房区 | 16 | 单一 Google Robot | 模板级 | 无 |
| [Open X-Embodiment](/papers/open-x-embodiment/) | 1.4M+ | ~311 | 217 | 22 种异构本体 | 部分子集有 | 无 |
| **DROID（本文）** | **76k** | **564（52 栋楼）** | **86** | **统一 Franka Panda** | **每条 3 句独立众包标注** | **全部 1,417 视角完整标定** |

### 2. 跨 4 类真实地点的 6 项真机任务 Co-training 结果（原文 Section V-B, Fig. 6）

评测横跨实验室、办公室与真实住户厨房共 6 项任务（`Close Waffle Maker` 70 条示范、`Place Chips on Plate` 50 条、`Put Apple in Pot` 60 条、`Toasting` 150 条、`Clean up Desk` 50 条、长程三步任务 `Cook Lentils` 50 条），每项任务分别测试**域内（ID，仅初始位姿微扰）**与**分布外（OOD，加入未见干扰杂物、替换目标物体外观或移动外部相机机位）**各 10 次真机试验：

- **跨任务平均成功率增益**：`In-domain + DROID` 相比次优的 `In-domain + OXE` 在域内平均高出 **+22 个百分点**，在 OOD 扰动下平均高出 **+17 个百分点**；相比完全不混训的 `No Co-training` 基线优势更为悬殊（无混训策略在 OOD 干扰物与相机移位下几乎全面崩溃）。
- **长程家庭厨房压力测试（`Cook Lentils`）**：需要在真实厨房连续完成“揭开锅盖 $\to$ 抓起扁豆盒倒入锅中 $\to$ 旋开炉灶开关”三步长时程操作；纯本域示范与 OXE 混训多在第 1–2 步被杂物干扰或抓偏中断，唯有 DROID 混训策略在相机偏移 OOD 条件下仍能稳定跑通全链条。

### 3. 控制轨迹总量的场景多样性消融（原文 Section V-C, Fig. 8）

为了剥离“轨迹数量多”与“场景覆盖广”两项因素，作者固定辅助数据量均为 **$7{,}362$ 条轨迹**构造严格单变量对照：
- `DROID (7k, 20 Scenes)`：仅从采集量最大的前 20 个单一场景中抽取 $7{,}362$ 条轨迹；
- `DROID (7k, Diverse Scenes)`：从全部 564 个场景中均匀随机抽取 $7{,}362$ 条轨迹。

在 `Waffle Maker`、`Chips on Plate`、`Cook Lentils` 三项 OOD 真机测试中，**同样 $7{,}362$ 条轨迹下，`Diverse Scenes` 成功率显著且一致地击败 `20 Scenes`**，而全量 76k DROID 进一步优于 7k 子集。这直接证伪了“在同一张实验桌上死磕几万条数据就能涌现泛化”的侥幸假设——**跨场景几何与光照方差是无法靠单场景堆样本量替代的独立 scaling 维度**。

---

## 失效边界与工程代价

1. **单一机械臂本体的形态锁定**：全量数据绑死在固定底座的 Franka Panda + Robotiq 2F-85 平行夹爪上，既不包含灵巧五指手接触操作，也不包含轮式底盘全身移动操作（Mobile Manipulation），无法单独解决跨异构本体的零样本控制迁移。
2. **15 Hz 控制带宽与遥操延迟限制**：$15\text{ Hz}$ 阻抗跟随足以覆盖常规桌面抓放、开合抽屉与倾倒，但面对高速动态抛接、精细力控插装或双臂高频柔顺折衣（通常需 $50\text{ Hz}$ 以上，如 [ALOHA 2](/papers/aloha-2/) 或 [Pi0](/papers/pi0/)）时存在明显带宽天花板。
3. **重人力线性采集成本与混合比未寻优**：尽管便携台降低了换场门槛，76k 轨迹仍耗费 50 名熟练操作员历时 12 个月人工遥操，无法像互联网图文那样低边际成本爬取；且论文仅固定测试了 $50/50$ 批次混合比，当目标任务仅有 5–10 条极少样本时，无筛选混入全量 76k 异分布轨迹可能稀释目标任务梯度，实际微调需按场景/任务语义检索近邻子集。

---

## 技术谱系与导读关联

- **上游与同代互补数据基座**：与走“22 种异构本体大聚合”路线的 [Open X-Embodiment](/papers/open-x-embodiment/) 正交互补（OXE 拓宽跨本体广度，DROID 砸穿单本体真实世界场景深度）；在场景覆盖与逐机位外参标定上大幅推进了 [BridgeData V2](/papers/bridgedata-v2/) 与 [RH20T](/papers/rh20t/)。
- **下游基座模型消费方**：已成为 [OpenVLA](/papers/openvla/)、[Octo](/papers/octo/)、[Pi0](/papers/pi0/) 等开源/通用视觉-语言-动作（VLA）模型不可或缺的核心真机预训练数据源。
- **本站导读衔接**：对应 [Ch21: 数据集与评测基准全景](../guide/ch21-datasets.md) 中真机大规模数据集双支柱章节，策略骨干原理详见 [Diffusion Policy](/papers/diffusion-policy/) 与 [Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)。

---

## 原文信息

- **论文标题**：DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset
- **作者与团队**：Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti 等（Stanford, UC Berkeley, Toyota Research Institute,Google DeepMind 等 13 家机构联合发布）
- **发表会议**：Robotics: Science and Systems (RSS), 2024
- **原文链接**：https://arxiv.org/abs/2403.12945
- **项目与开源协议**：https://droid-dataset.github.io （CC BY 4.0，含完整 RLDS/HDF5 轨迹、标定参数、硬件 BOM 与 Robomimic 混训代码）
