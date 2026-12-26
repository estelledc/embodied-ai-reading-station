---
title: "Open X-Embodiment"
slug: open-x-embodiment
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2310.08864"
venue: ICRA
year: 2023
era: frontier
num: 35
generated_at: 2026-07-01
---

# Open X-Embodiment：跨 22 种机器人本体的百万轨迹聚合与正迁移实证

## 一句话总结（TL;DR）

Open X-Embodiment（OXE）联合全球 34 个机器人实验室（21 家核心机构），将 **60 个异构机器人子数据集、22 种物理本体、527 项操作技能（超 100 万条真机轨迹）**统一标准化为 **RLDS 序列格式**；并在不对齐底层坐标系与控制频率的“粗对齐 7-DoF 末端动作接口”下训练 **RT-1-X（35M）** 与 **RT-2-X（55B）**，通过 **6 种真实机器人共 3,600 次真机评测**首次大规模证实了跨本体正迁移：**小数据域平均相对成功率提升约 50%，跨本体涌现技能成功率提升至单域训练的近 3 倍（75.8% vs 27.3%）**。

---

## 场景与核心痛点

计算机视觉与自然语言处理依靠 ImageNet、Common Crawl 等通用数据池走通了“大规模异构预训练 $\to$ 下游零样本/微调迁移”的路线；而直到 2023 年，机器人操作学习仍困在高度割裂的“单机数据孤岛”里：

- **本体运动学与控制接口碎片化**：A 实验室用 7 自由度 Franka 跑 $15\text{ Hz}$ 阻抗控制，B 实验室用 6 自由度 WidowX 跑 $5\text{ Hz}$ 笛卡尔位移，C 实验室用移动底座机械臂跑 $3\text{ Hz}$ 速度指令；相机安装角、内参焦距、夹爪二值/连续定义乃至数据落盘格式（ROS bag、私有 HDF5、裸 NumPy）彼此完全不通。
- **单实验室样本量过小与负迁移疑虑**：绝大多数高校实验室针对单个任务只能采集几百条演示轨迹，单域行为克隆（BC）稍遇光照或位置变化即告失效；但学界长期怀疑——“把相机俯仰角相差 $40^\circ$、连坐标系正方向都没对齐的二十多种机械臂数据强行塞进同一个神经网络，究竟会产生**正迁移（Positive Transfer）**，还是因动作语义冲突引发灾难性的**负迁移（Negative Transfer）**？”

OXE 的核心突破正在于：先把全球存量真机数据拉通到统一的工业级流式存储底座上，再用严格控制架构变量的对比真机实验正面回答了“跨本体混训何时有效、何时欠拟合、何时涌现跨机技能”。

![Open X-Embodiment 跨 22 种机器人本体的数据集数量、场景占比、轨迹占比以及常见技能与操作对象长尾分布](../papers/open-x-embodiment/images/img_000.jpg)

---

## 方法拆解

### 1. RLDS 统一序列数据模式与采样配比

OXE 没有强迫各实验室改装硬件或重采数据，而是制定了统一的 **RLDS（Reinforcement Learning Datasets，基于 TFRecord / TensorFlow Datasets 的嵌套回合-时间步序列化标准）** ETL 转换规范：
- 每条轨迹（Episode）包含元数据（本体型号、控制频率、动作语义描述）与长度可变的步序列（Steps）；
- 每个时间步 $t$ 标准化为字典结构：`observation`（支持多路主/腕部 RGB 图像、深度图、点云、本体关节/末端状态向量与自然语言指令字符串）、`action`、`reward`、`is_first`、`is_last`、`is_terminal`。

在论文发布节点，仓库共收录 **60 个数据集、22 种本体（涵盖单臂、双臂、轮式移动机械臂与四足等）、1,000,000+ 条真机轨迹（覆盖 160,266 个具体任务实例与 PaLM 抽取的 527 类技能动词）**。其中 Franka Panda 贡献了最丰富的跨实验室场景多样性，xArm、Google Robot 与 Kuka iiwa 贡献了最大的轨迹体量。

### 2. 刻意“粗对齐（Coarse Alignment）”的观测—动作统一接口

面对不同机械臂在工作空间尺寸、基座朝向与底层控制器上的巨大差异，OXE 采取了一个极具工程启发性的设计：**只对齐张量形状与高层物理槽位，刻意不做跨机器人的外参坐标系标定与底层控制律对齐**。

![RT-1-X（35M）与 RT-2-X（55B）共享粗对齐输入输出接口：统一图像+自然语言输入，自回归输出 8 维 256-bin 离散末端动作控制不同频率异构真机](../papers/open-x-embodiment/images/img_001.jpg)

1. **视觉与语言输入对齐**：从每个子数据集中指定 **1 路主视角（Canonical View）RGB 相机**缩放至模型输入分辨率，搭配原始自然语言任务指令 $L$（**不**显式输入机器人型号 ID 或相机内外参矩阵，迫使模型直接从画面中的机械臂外观隐式辨识当前本体与相机视角！）。
2. **8 维 256-bin 离散末端动作空间**：将各数据集原始控制指令统一映射为 7 维笛卡尔末端执行器动作加 1 维回合终止标志：

$$\mathbf{a} _ t = \big[\Delta x,\; \Delta y,\; \Delta z,\; \Delta \phi,\; \Delta \theta,\; \Delta \psi,\; g,\; e _ {\text{term}}\big] \in \mathbb{R}^8$$

关键细节在于：**各子数据集保留原有的坐标轴朝向约定与控制模式**（原数据集是基座系相对位移就存相对位移，是绝对末端位置或末端线速度就存位置/速度）。训练前先按各子数据集 $d$ 自身的动作统计上下界 $[\mathbf{a} _ {\min}^{(d)}, \mathbf{a} _ {\max}^{(d)}]$ 线性归一化至 $[-1, 1]$，再均匀量化为 $B = 256$ 个离散整数词元（Action Bins）：

$$q _ {t, j} = \text{clip}\!\left(\text{round}\!\left(\frac{a _ {t, j} - a _ {\min, j}^{(d)}}{a _ {\max, j}^{(d)} - a _ {\min, j}^{(d)}} \cdot 255\right),\; 0,\; 255\right), \qquad j \in \lbrace 1, \dots, 8 \rbrace$$

**最小反归一化手算算例**：假设模型在推理时对纵向轴 $j=1$ 预测出同一个离散动作词元 $q _ {t,1} = 192$（归一化比例 $192 / 255 \approx 0.7529$）：
- 部署在控制频率 $10\text{ Hz}$、单步位移范围 $[-0.02, +0.02]\text{ m}$ 的精巧穿线台（Cable Routing）上，反归一化解码出的物理指令为 $\Delta x = -0.02 + 0.7529 \cdot 0.04 \approx \mathbf{+1.01\text{ cm}}$；
- 部署在控制频率 $3\text{ Hz}$、单步位移范围 $[-0.10, +0.10]\text{ m}$ 的大型移动操作臂（Google Robot）上，同一个词元 $192$ 解码出的物理位移则为 $\Delta x = -0.10 + 0.7529 \cdot 0.20 \approx \mathbf{+5.06\text{ cm}}$。

也就是说，同一个数字词元在不同本体上代表截然不同的物理尺度甚至速度量纲，全靠视觉画面上下文完成条件消歧。

### 3. 双尺度验证模型：RT-1-X（35M）与 RT-2-X（55B）

为隔离“数据池增益”与“模型容量阈值”，作者在当时已完成清洗的 **9 种机械臂混合集（RT-X Mixture）**上原封不动复用了两代代表性架构，最小化自回归动作词元交叉熵损失 $\mathcal{L} = -\sum _ {j=1}^{8} \ln P _ \theta(q _ {t, j} \mid \mathbf{I} _ {\le t}, L, q _ {t, < j})$：

```text
[9 种机械臂混合池 (RT-1 / Bridge / QT-Opt / Jaco / UR5 / Sawyer / xArm / Kuka...)]
       │
       ├──► RT-1-X (35M 参数, 本地实时推理 3~10 Hz):
       │      15 帧 RGB 历史 → ImageNet EfficientNet-B3 (经 USE 语言向量 FiLM 调制)
       │      → TokenLearner 压缩为 81 个视觉语言令牌 → Decoder Transformer 输出 8×256 专属动作桶
       │
       └──► RT-2-X (55B / 5B 参数, PaLI-X ViT + UL2 大模型, 云端推理):
              单帧或 2 帧 RGB + 指令文本 → 与 WebLI 互联网图文数据约 1:1 协同微调 (Co-fine-tuning)
              → 直接将 256 个动作桶复用为 LLM 文本数字字符串词元自回归生成
```

---

## 关键实验与消融

全篇真机验证横跨 6 台物理机械臂，累计执行 **3,600 次真机闭环抓取与操作试验**，揭示出清晰的**模型容量—数据规模相变规律**：

### 1. 小数据实验室域：35M 小模型混训即斩获 +50% 平均相对提升（原文 Fig. 2）

在单数据集仅有数百至千余条轨迹的 5 个中小规模独立实验室基准上（`Kitchen Manipulation / Jaco`、`Cable Routing`、`NYU Door Opening`、`Berkeley Autolab UR5`、`Robot Play`），将**完全相同架构**的 `RT-1`（仅在各实验室自有小数据上训练）与 `RT-1-X`（在 9 本体混合池上联合训练）以及各数据集原论文自研 SOTA 方法同台实测：
- `RT-1-X` 在 **5 个真机域中的 4 个大幅胜出**，跨全部 5 域平均绝对成功率显著超越各实验室原生 SOTA（**平均相对提升约 50%**），证明跨本体视觉-动作先验能够有效拯救小样本过拟合。

### 2. 大数据丰富域：小模型欠拟合，55B 大模型突破容量瓶颈（原文 Table I）

当回到原本就拥有数万条本域数据的“大户”（WidowX 上的 Bridge 评测与 Google Robot 上的 RT-1 六大核心技能）时，小模型与大模型发生了剧烈分化：

| 大数据真机评测集 | 原数据集基线 (LCBC) | 单域专训 `RT-1` (35M) | 跨本体混训 `RT-1-X` (35M) | 跨本体混训 `RT-2-X` (55B) |
|---|---:|---:|---:|---:|
| Bridge @ IRIS (WidowX) | 13% | 40% | 27%（欠拟合退步） | **50%** |
| Bridge @ RAIL (WidowX) | 13% | 30% | 27%（欠拟合退步） | **30%** |
| RT-1 6 Skills (Google Robot) | — | **92%** | 73%（欠拟合退步） | **91%** |

**核心机理**：仅 $35\text{M}$ 参数的 `RT-1-X` 被迫同时记忆 9 种不同坐标系与动力学的机器人数据，模型容量饱和导致在原本数据充足的大域上发生**欠拟合（从 $92\%$ 跌至 $73\%$，从 $40\%$ 跌至 $27\%$）**；一旦扩容至 $55\text{B}$ 的 `RT-2-X`，不仅完全追回本域性能，更在 Bridge IRIS 上反超单域专训 $10$ 个百分点（$50\%$ vs $40\%$）。

### 3. 跨本体技能涌现（Emergent Skills）与关键消融（原文 Table II）

最具说服力的实验是在 **Google Robot** 真机上测试一批**在 Google Robot 自身训练集中从未出现过，但在 WidowX（Bridge 数据集）中存在过**的细粒度空间介词与动作技能（如“把物体挪到另一物体正上方/紧挨某侧”）：

| 模型与消融配置 | 跨本体涌现技能成功率 (Google Robot) | 分布外（OOD 新物体/背景）泛化率 | 消融归因结论 |
|---|---:|---:|---|
| `RT-2`（55B，仅训 Google Robot 单本体数据） | 27.3% | **62%** | VLM 自带视觉泛化，但缺跨机动作经验 |
| **`RT-2-X`（55B，全 9 本体混合池）** | **75.8%（$\approx 2.8\times$）** | 61% | **成功将 WidowX 技能零样本迁移至 Google Robot！** |
| `RT-2-X`（55B，**从混合池中剔除 Bridge 数据**） | **42.8%**（暴跌 $33.0\text{ pp}$） | 54% | 直接锁定涌现技能确由 WidowX $\to$ Google 跨形态迁移贡献 |
| `RT-2-X`（5B，输入 **2 帧图像历史**） | 44.4% | 52% | 短时序历史对消除粗对齐下的速度/状态歧义至关重要 |
| `RT-2-X`（5B，无历史帧，仅单帧图像） | 14.5% | 30% | 单帧无法辨别夹爪正在闭合还是张开，性能腰斩 |
| `RT-2-X`（5B，**去掉互联网 Web VLM 预训练从零训**） | **0.0%** | 1% | **互联网图文预训练是跨本体语义接地的绝对前提** |

---

## 失效边界与工程代价

1. **零样本泛化仅限“训练池已见过的本体”，无法直接上全新陌生机械臂**：由于粗对齐完全依赖从图像外观认出“这是混合池里的第几种机器人”并绑定对应的归一化区间，面对一台训练集中从未出现过的全新构型机械臂，模型既不知道其坐标系正负号，也缺乏反归一化尺度，无法免微调零样本上机（后续 [RDT-1B](/papers/rdt-1b/) 等才引入物理可解释统一动作空间与少样本校准）。
2. **数据质量良莠不齐与场景密度短板**：60 个历史子集拼接后存在严重的采样偏斜（少数大户占走绝大部分帧数，部分老数据集无语言标注或相机分辨率极低）；且总计仅覆盖约 311 个实验室场景且普遍缺失相机外参标定——这也是在单本体泛化上 [DROID](/papers/droid/)（564 个真实标定场景）混训表现反超 OXE 的直接原因。
3. **55B 自回归推理时延硬墙**：`RT-2-X`（55B）无法装入常规机载边缘显卡，只能通过网络请求多卡 TPU/GPU 云端推理，控制频率被限制在 $1\sim 3\text{ Hz}$，难以胜任高动态接触控制。

---

## 技术谱系与导读关联

- **直接前驱**：架构完全承接自 [RT-1](/papers/rt-1/) 与 [RT-2](/papers/rt-2/)，子集骨干吸收了 [BridgeData V2](/papers/bridgedata-v2/) 等社区积累。
- **下游开源 VLA 浪潮的母港**：OXE 的 RLDS 标准与混合采样权重直接孕育了开源通用策略 [Octo](/papers/octo/)（97 万条 OXE 轨迹扩散/Transformer 基座）、[OpenVLA](/papers/openvla/)（7B Llama-2 + DINOv2/SigLIP 在 97 万条 OXE 上预训练）以及 [Pi0](/papers/pi0/) 的跨本体预训练阶段；而 [DROID](/papers/droid/) 与 [LeRobot](/papers/lerobot/) 则分别在真机场景多样性与现代化 `Parquet+MP4` 轻量化存储格式上推进了下一代演进。
- **本站导读衔接**：对应 [Ch11: RT-1 与 RT-2](../guide/ch11-rt1-rt2.md)、[Ch12: OpenVLA 与开源 VLA](../guide/ch12-openvla-vlas-mla.md) 及 [Ch21: 数据集与评测基准全景](../guide/ch21-datasets.md)。

---

## 原文信息

- **论文标题**：Open X-Embodiment: Robotic Learning Datasets and RT-X Models
- **作者与团队**：Open X-Embodiment Collaboration（Abhishek Padalkar, Acorn Pooley, Ajinkya Jain, Bewley 等来自 Google DeepMind、UC Berkeley、Stanford、CMU、TUM 等 34 个实验室联合署名）
- **发表会议**：IEEE International Conference on Robotics and Automation (ICRA, Best Paper Award), 2024（arXiv 首发 2023-10）
- **原文链接**：https://arxiv.org/abs/2310.08864
- **项目与数据仓库**：https://robotics-transformer-x.github.io
