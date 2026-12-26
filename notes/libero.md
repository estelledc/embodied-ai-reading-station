---
title: "LIBERO"
slug: libero
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2306.03310"
venue: NeurIPS
year: 2023
era: classic
num: 31
generated_at: 2026-07-01
---

# LIBERO：解耦陈述性与程序性知识的机器人终身学习基准

## 一句话总结（TL;DR）

LIBERO 基于 [robosuite](/papers/robosuite/)（MuJoCo）构建了语言到 PDDL 谓词的程序化任务生成管线，发布 **130 个语言条件桌面操作任务（每个任务配 50 条 SpaceMouse 人类专家轨迹，共 6,500 条）**，通过 **Spatial / Object / Goal / LIBERO-100** 四大套件将**陈述性知识（在哪/是什么）**与**程序性知识（怎么做）**显式解耦，并揭示了“顺序微调前向迁移强于经典防遗忘算法”与“朴素短任务预训练反而损害下游长程终身学习”两大反直觉结论。

---

## 场景与核心痛点

当通用家政机器人在现场按顺序持续学习新技能时（第 1 周学收纳碗碟，第 2 周学开关多层抽屉，第 3 周学烹饪备菜），神经网络参数更新极易冲毁旧技能表示，引发**灾难性遗忘（Catastrophic Forgetting）**。

在 LIBERO 出现前，持续学习（Continual / Lifelong Learning）与机器人操作基准之间存在两道断裂带：
1. **静态分类持续学习缺失程序性动作维度**：Split-CIFAR、ImageNet-CL 等经典视觉基准只考察识别“杯子/碗是什么”的**陈述性知识（Declarative Knowledge）**；而机器人决策（LLDM, Lifelong Learning in Decision-Making）还必须记住“先捏住抽屉把手沿滑轨水平拉出、再抬腕放入物品”的连续闭环**程序性知识（Procedural Knowledge）**。
2. **既有操作基准混杂多维分布偏移，无法归因遗忘机理**：[Meta-World](/papers/meta-world/)（及 ContinualWorld）、[RLBench](/papers/rlbench/) 与 [CALVIN](/papers/calvin/) 在切换任务时，往往同时改变了场景物体类别、空间相对排布与动作目标谓词——一旦策略在旧任务上成功率暴跌，研究者根本无法诊断模型究竟是忘了“目标物体长什么样”，还是忘了“抽屉该怎么发力拉开”。

与此同时，2024 年以来 [OpenVLA](/papers/openvla/)、[Pi0](/papers/pi0/) 等视觉-语言-动作（VLA）基座模型又将 LIBERO 的四套十任务卷广泛用作**多任务/分套件微调成功率考场**。读懂 LIBERO，必须同时厘清其**原始顺序终身学习协议**与**现代 VLA 社区微调评测协议**的数学边界。

![LIBERO 四大任务套件对陈述性/程序性知识的解耦设计及五大终身学习研究维度](../papers/libero/images/img_000.jpg)

---

## 方法拆解

### 1. Ego4D 语言模板到 PDDL 符号谓词的程序化任务生成

LIBERO 不靠人工逐题硬写奖励函数，而是打通了可扩展的三级程序化生成管线（原文 Section 4.1，见下图）：

![LIBERO 程序化任务生成流：从人类活动动词模板合成语言指令，编译为 PDDL 对象区域、初始布局谓词与合取目标态](../papers/libero/images/img_001.jpg)

1. **人类活动模板抽取**：从大规模第一视角人类日常视频集 Ego4D 中提取高频高频操作动词-宾语结构（如 `Open ...`、`Put ... in ...`、`Turn on ...`），实例化为精确的自然语言指令 $L$（例如 `"Open the top drawer of the cabinet and put the bowl in it"`）。
2. **初始状态分布 $\mu _ 0$ 采样**：基于 PDDL（Planning Domain Definition Language）定义场景家具固定件（`:fixture`）、可操作物体（`:object`）与平面采样矩形域（`:regions`），由初始谓词集合 `(:init (On bowl_1 bowl_init_region) ...)` 随机采样无碰撞初始位姿。
3. **符号合取目标态 $g$ 自动判分**：将任务完成条件形式化为一元谓词（如 `Open(X)`、`TurnOn(X)`）与二元空间谓词（如 `On(A, B)`、`In(A, B)`）的逻辑合取 `(:goal (and ...))`。仿真器在每步物理积分后精确检验全部目标谓词真值，全满足即判定回合成功（二值回报 $R = 1$），彻底消除了手工塑形奖励（Reward Shaping）的跨任务尺度偏差。

### 2. 四大受控偏移套件（130 任务 × 50 专家轨迹）

所有任务统一运行在 [robosuite](/papers/robosuite/) 的 7-DoF Franka Emika Panda 桌面上，由熟练操作员通过 3Dconnexion SpaceMouse 6-DoF 鼠标为每个任务采集 50 条成功轨迹（观测含多视角 RGB 图像、关节与夹爪本体状态及语言指令 $L$）：

| 任务套件 | 任务数 | 严格锁定的不变量 | 受控变化的唯一变量 | 专项考核的知识迁移维度 |
|---|---:|---|---|---|
| **LIBERO-Spatial** | 10 | 相同物体集（两个同款黑碗与盘子）及相同抓放动作 | 目标黑碗相对于周边参照物的**空间方位关系** | 空间几何关系的陈述性知识 |
| **LIBERO-Object** | 10 | 相同布局结构与相同抓放进篮动作 | 每次任务更换**全新的日常物品类别与几何外形** | 物体视觉与抓点概念的陈述性知识 |
| **LIBERO-Goal** | 10 | **完全相同的桌面物体集与完全相同的初始空间布局** | 更换**目标动作与终态谓词**（开抽屉 vs 放碗上灶 vs 开炉灶） | 运动技能序列的程序性知识 |
| **LIBERO-100** | 100 | 开放组合（拆为 **LIBERO-90** 短任务预训练集 + **LIBERO-Long** 10 个多步长程评测任务） | 物体、空间布局、背景材质与多阶段复合技能同步变化 | 纠缠态知识与长时程组合迁移 |

### 3. 顺序终身决策形式化与 FWT / NBT / AUC 三维指标

设智能体按时间顺序依次学习 $K$ 个任务 $T^1, T^2, \dots, T^K$，其中每个任务定义为部分可观测马尔可夫决策过程元组 $T^k = (\mathcal{S}, \mathcal{A}, \mathcal{T}, H, \mu _ 0^k, g^k)$。当推进到第 $k$ 个任务时，智能体仅能访问当前任务的 50 条专家轨迹 $\mathcal{D}^k = \lbrace \tau _ m^k \rbrace _ {m=1}^{50}$（不再直接读取旧任务全集 $\mathcal{D}^{1..k-1}$，仅允许记忆回放类算法在极小缓冲区中留存少量样本），最小化历史观测序列 $o _ {\le t}$ 条件下的混合高斯（GMM）行为克隆负对数似然：

$$\mathcal{L} _ {\text{BC}}(\theta; \mathcal{D}^k) = \mathbb{E} _ {\tau \sim \mathcal{D}^k}\left[ -\frac{1}{l}\sum _ {t=0}^{l-1} \ln \pi _ \theta\big(a _ t \mid o _ {\le t},\; L^k\big) \right]$$

![LIBERO 终身学习三项核心指标 FWT（前向迁移）、NBT（负向后迁移/遗忘量）与全周期 AUC 的成功率面积几何定义](../papers/libero/images/img_002.jpg)

为避免单看验证集动作损失（Action Loss）与闭环成败严重脱节，LIBERO 每训练 $5$ 个 epoch（$e \in \lbrace 0, 5, \dots, 50 \rbrace$，共 11 个检查点）就在仿真器中做真实闭环推演。记 $c _ {i, j, e} \in [0, 1]$ 为正在学第 $i$ 个任务的第 $e$ 个 epoch 时在任务 $j$ 上测得的闭环成功率，并令 $e _ i^\star = \min \arg\max _ e c _ {i, i, e}$ 为第 $i$ 个任务最早达到峰值性能的收敛时刻，记收敛后在任意任务 $j$ 上的得分为 $c _ {i, j} \equiv c _ {i, j, e _ i^\star}$。三项核心终身指标定义为（原文 Section 5.1 Eq. 3–5）：

1. **前向迁移（Forward Transfer, FWT $\uparrow$）**——衡量借用过往经验**学新任务有多快**（当前任务 $k$ 在 11 个训练检查点上的学习曲线平均高度）：

$$\text{FWT} _ k = \frac{1}{11}\sum _ {e \in \lbrace 0, 5, \dots, 50 \rbrace} c _ {k, k, e}, \qquad \text{FWT} = \frac{1}{K}\sum _ {k=1}^{K} \text{FWT} _ k$$

2. **负向后迁移（Negative Backward Transfer, NBT $\downarrow$）**——衡量学完后续任务 $\tau > k$ 后**把旧任务 $k$ 忘掉了多少**（数值越小代表抗遗忘越强）：

$$\text{NBT} _ k = \frac{1}{K - k}\sum _ {\tau = k + 1}^{K} \big(c _ {k, k} - c _ {\tau, k}\big), \qquad \text{NBT} = \frac{1}{K - 1}\sum _ {k=1}^{K-1} \text{NBT} _ k$$

3. **全周期曲线下面积（AUC $\uparrow$）**——综合新任务学习速率与全生命周期旧技能保持率的总体指标：

$$\text{AUC} _ k = \frac{1}{K - k + 1}\left(\text{FWT} _ k + \sum _ {\tau = k + 1}^{K} c _ {\tau, k}\right), \qquad \text{AUC} = \frac{1}{K - 1}\sum _ {k=1}^{K-1} \text{AUC} _ k$$

**最小手算算例**：设在 $K = 3$ 个任务的迷你序列中，策略刚学完任务 1 时峰值成功率 $c _ {1,1} = 0.90$（学习期均值 $\text{FWT} _ 1 = 0.72$）；学完任务 2 后回测任务 1 掉到 $c _ {2,1} = 0.40$；学完任务 3 后回测任务 1 仅剩 $c _ {3,1} = 0.10$。则任务 1 的遗忘度为：

$$\text{NBT} _ 1 = \frac{(0.90 - 0.40) + (0.90 - 0.10)}{3 - 1} = \frac{0.50 + 0.80}{2} = \mathbf{0.65}$$

而全周期综合得分被严重拉低至 $\text{AUC} _ 1 = \frac{0.72 + 0.40 + 0.10}{3} \approx \mathbf{0.407}$。这就是顺序微调（SeqL）“学新极快（$\text{FWT}$ 高）却忘旧极狠（$\text{NBT}$ 飙升导致 $\text{AUC}$ 崩溃）”的定量写照。

---

## 关键实验与消融

论文系统评测了 **3 类视觉-语言-时序骨干**（`ResNet-RNN` 带 FiLM+LSTM、`ResNet-T` 卷积+Transformer 解码器、`ViT-T` 纯视觉自注意力+Transformer 解码器）与 **5 类持续学习范式**（朴素顺序微调 `SeqL`、经验回放 `ER`、弹性权重巩固正则 `EWC`、参数掩码隔离 `PackNet` 以及同时访问全部任务数据的离线多任务上界 `MTL`）：

### 1. 持续学习算法在四大套件上的对决（固定 `ResNet-T`，原文 Table 2）

| 套件 | `SeqL` (FWT $\uparrow$ / NBT $\downarrow$ / AUC $\uparrow$) | `ER` 经验回放 (FWT / NBT / AUC) | `EWC` 权重正则 (FWT / NBT / AUC) | `PackNet` 子网隔离 (FWT / NBT / AUC) |
|---|---|---|---|---|
| **LIBERO-Spatial** | **0.72** / 0.81 / 0.20 | 0.65 / 0.29 / 0.56 | 0.23 / 0.33 / 0.06 | 0.55 / **0.07** / **0.63** |
| **LIBERO-Object** | **0.78** / 0.74 / 0.26 | 0.56 / 0.32 / 0.44 | 0.23 / 0.34 / 0.06 | 0.60 / **0.17** / **0.60** |
| **LIBERO-Goal** | **0.77** / 0.82 / 0.22 | 0.63 / 0.35 / 0.49 | 0.32 / 0.48 / 0.06 | 0.69 / **0.06** / **0.75** |
| **LIBERO-Long** | **0.54** / 0.52 / 0.15 | 0.39 / 0.29 / **0.32** | 0.12 / 0.20 / 0.02 | 0.22 / **0.08** / 0.25 |

实验表支撑四条硬核结论：
1. **时序 Transformer 全面碾压 LSTM（原文 Table 1）**：无论配 `ER` 还是 `PackNet`，`ResNet-T` 与 `ViT-T` 的 `AUC` 普遍是 `ResNet-RNN` 的 $1.5\sim 2.5$ 倍——视觉 token 与时序自注意力对动作历史的建模能力决定了持续学习的底盘高度。
2. **可塑性—稳定性两难（Plasticity-Stability Dilemma）**：任何防遗忘约束都在伤害前向迁移！什么防遗忘都不做的 `SeqL` 在全部四套卷上拿到了最高的 `FWT`（$0.54\sim 0.78$），但遗忘率 `NBT` 高达 $0.52\sim 0.82$；`EWC` 的 Fisher 二次惩罚把参数锁得过死，导致新任务根本学不会（`AUC` 仅 $0.02\sim 0.06$）；`PackNet` 在 10 任务的单维偏移卷上抗遗忘最佳（`Goal AUC = 0.75`），但到了复杂长程 `LIBERO-Long`，固定网络被掩码切碎后剩余容量不足，`FWT` 跌至 $0.22$，反被经验回放 `ER`（`AUC = 0.32`）反超。
3. **语义语言嵌入退化为独热任务编号（原文 Table 3）**：在 `LIBERO-Long` 上将任务指令编码器分别替换为 `BERT`（AUC $0.32$）、`CLIP`（$0.35$）、`GPT-2`（$0.30$）与毫无语义的整数 `Task-ID`（$0.33$），四者无统计显著差异——中小规模从零训练的 BC 策略只是把句向量当成了区分任务编号的哈希键，根本没读懂组合语义。
4. **短任务监督预训练可能造成负迁移（原文 Fig. 5）**：先在 `LIBERO-90`（4,500 条短任务轨迹）上做标准监督 BC 预训练，再迁移到 `LIBERO-Long` 上做顺序终身学习，多种架构与算法下的 `FWT` 和 `AUC` **反而显著低于从随机初始化开始学习**——预训练把特征空间坍缩到了短平快抓放的局部极小值，丧失了长程技能重组的可塑性。

---

## 失效边界与工程代价

1. **VLA 社区“刷单科微调分”与原文终身协议的严重错位**：现代 VLA 论文（如 [OpenVLA](/papers/openvla/)、[Pi0](/papers/pi0/)）汇报的“LIBERO 四套件平均成功率 $90\%+$”，绝大多数是在每个套件内部把 10 个任务的 500 条数据**混合多任务微调（对应原文不可在线部署的上界 `MTL`）或单任务独立微调**后测得的静态成功率，**完全没有运行顺序隔离训练，更没有测量遗忘指标 `NBT`**！阅读榜单时严禁把“LIBERO 微调高分”误读为“已解决机器人灾难性遗忘”（详见 [Ch21 §21.4](../guide/ch21-datasets.md) 与 [Ch22 实战排错](../guide/ch22-task-guide.md)）。
2. **PDDL 符号真值与真机物理容差的鸿沟**：仿真里只要碗的包围盒中心落入抽屉触发区且抽屉关节位移越过阈值即判 `100%` 成功，忽略了碰撞冲击力、液体洒出与滑移微调；MuJoCo 仿真 $95\%$ 的策略直接搬上真机必然遭遇显著的视觉与接触力学 Sim-to-Real 退化。
3. **顺序排列方差与计算开销**：`PackNet` 等结构隔离方法对 10 个任务的先后出场顺序高度敏感（原文 Fig. 4 五组随机排列方差显著）；且完整跑完 10 任务 $\times$ 50 epoch $\times$ 11 次多回合闭环仿真评估需消耗十余小时 A100 GPU 与多核 CPU 并行仿真资源。

---

## 技术谱系与导读关联

- **底层引擎与同层基准**：构建于 [robosuite](/papers/robosuite/) 之上；相比纯状态多任务 RL 基准 [Meta-World](/papers/meta-world/)、规划器合成示范基准 [RLBench](/papers/rlbench/) 以及单场景连续长程链基准 [CALVIN](/papers/calvin/)，LIBERO 独创了受控四维知识类型切分。
- **下游评测生态**：与专攻真机策略排序保真度的 [SimplerEnv](/papers/simpler-env/) 及厨房大规模场景集 [RoboCasa](/papers/robocasa/) 共同构成当前开源 VLA 模型（[OpenVLA](/papers/openvla/)、[Octo](/papers/octo/)、[RDT-1B](/papers/rdt-1b/)）的三大标准仿真考场。
- **本站导读衔接**：对应 [Ch21: 数据集与评测基准全景](../guide/ch21-datasets.md) 与 [Ch22: 具身操作实战指南](../guide/ch22-task-guide.md) 中的 LIBERO 双协议排错说明。

---

## 原文信息

- **论文标题**：LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning
- **作者与团队**：Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, Peter Stone（UT Austin）
- **发表会议**：Advances in Neural Information Processing Systems (NeurIPS, Datasets and Benchmarks Track), 2023
- **原文链接**：https://arxiv.org/abs/2306.03310
- **项目与代码**：https://libero-project.github.io
