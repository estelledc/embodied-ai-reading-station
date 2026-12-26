---
title: "AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents"
slug: autort
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2401.12963"
venue: arXiv
year: 2024
era: frontier
num: 161
generated_at: 2026-07-14
---

# AutoRT：基于视觉语言基础模型与三层机器人宪法的大规模真机数据编排系统

## 一句话总结（TL;DR）

AutoRT 将视觉语言模型（VLM）与大语言模型（LLM）前置为真实机器人机队的数据采集调度层：通过 VLM 开放场景感知、LLM 任务自发提议、基于阿西莫夫定律改编的三层机器人宪法（Robot Constitution）安全与可供性过滤，以及自主策略与人工遥操作的概率路由，在 $4$ 栋办公楼、$7$ 个月周期、逾 $20$ 台日常活跃移动机械臂（累计调配 $53$ 台，折合超 $14$ 个机器人-年外场工时）上收集了 $77,000$ 条真实交互轨迹与 $6,650+$ 条独特语言指令，语义嵌入多样性显著超越 RT-1 与 BC-Z。

---

## 场景与核心痛点

端到端视觉-语言-动作（VLA）模型（如 [RT-1](/papers/rt-1/)、[RT-2](/papers/rt-2/)）的泛化上限高度受制于真实世界机器人交互数据的分布广度。然而，将实验室“摄影棚式”数据采集推向非结构化真实办公楼、茶水间与休息区时，传统采集流水线同时撞上三道工程墙：

1. **任务定义与场景长尾脱节**：传统采集依赖研究员预先写死的任务清单或“动词 + 名词”随机拼接模板。机械模板在开放场景中极易拼出物理荒谬指令（如“打开键盘”“折叠马克杯”）；而完全由人类操作员临场发挥时，人又倾向于反复执行顺手的抓放动作，导致语义与视觉分布迅速饱和。
2. **人力监管带宽与机队规模线性锁死**：纯人工遥操作（如一对一 VR 控制）虽然单条轨迹成功率最高，但 $1$ 名操作员同一时刻只能驱动 $1$ 台机器人；若想把机队扩充到 $20$ 台以上并发运行，人力成本与现场调度开销呈线性爆炸。
3. **开放人群环境下的物理失控风险**：移动机械臂在有人走动的办公区自主探索时，若大模型产生幻觉下发“拿起尖刀”“触碰带电插排”“搬动超重饮水机”等越界指令，轻则烧毁关节电机，重则威胁旁人安全。

AutoRT 的核心破局思路是：**不让 LLM 直接输出底层高频电机指令，而是将其作为多机器人机队的“外场采数编排器（Orchestrator）”**——由 VLM 看懂陌生角落里有什么物体，由受“三层机器人宪法”约束的 LLM 决定当前能安全采什么任务、该派发给自主脚本还是人类遥操作，让 $1$ 名人类监管员能够安全并行统筹 $3 \sim 5$ 台移动机械臂持续运转。

---

## 方法拆解

### 1. 硬件规格与多机编排全链路架构

AutoRT 部署于 Everyday Robots 移动操作平台上：底层为差速移动底盘，上装 $7\text{-DoF}$ 串联机械臂与二指平行夹爪，头部云台配备 RGB-D 相机（用于导航避障、VLM 场景感知与闭环视觉伺服），操作控制环以 $3 \sim 10\text{ Hz}$ 输出 $7$ 维末端执行器笛卡尔相对位姿增量、夹爪开度及终止标志。整套系统由**策略图（Policy Graph）**有限状态机驱动，节点涵盖自主巡航、VLM 抽帧感知、LLM 任务生成与过滤、底层动作执行以及人在环接管：

```
移动机械臂自主导航至未知站点 (4 栋楼宇开放办公区 / 厨房 / 休息区)
  │
  ▼  头部相机捕获当前场景单帧 RGB 图像 I_t
[VLM 场景与物体感知] (PaLI 或细粒度色彩/属性描述模型 FlexCap)
  │  输出场景文本摘要 S 与可见物体列表 O = {o_1, o_2, ...}
  ▼
[LLM 任务提议器] ◄── 高层采集引导词 Guidance (如 "优先收集擦拭或整理任务")
  │               ◄── 三层机器人宪法 (Foundational + Safety + Embodiment Rules)
  │  生成 N 条候选自然语言操作指令 {l_1, ..., l_N}
  ▼
[自批判可供性与安全过滤器 (Affordance & Constitutional Filter)]
  ├─ 拒绝：触碰活物/利器/液体/电源，或超出单臂载荷与工作空间
  └─ 通过：保留安全可执行候选集，按采样概率 p_route 路由至三类执行器之一
       ├── 1. Scripted Pick Policy (高频自主抓取脚本，吞吐主力)
       ├── 2. RT-2 VLA Policy      (自主执行多语义非抓取复杂技能)
       └── 3. Human Teleoperation  (受 p_teleop < N_h / N_r 限流，攻坚长尾高难任务)
  ▼
记录完整真实轨迹 τ (含成功与失败尝试) ──► 视觉/语言嵌入多样性打分反馈至现场监管员
```

### 2. 三层机器人宪法（Asimov-Inspired Robot Constitution）

为约束 LLM 在任务生成（Task Generation）与自批判过滤（Self-Critique Filtering）两个阶段的行为边界，AutoRT 在系统提示词中植入了结构化的三层规则体系（外加可选的任务偏好引导词）：

1. **基础法则（Foundational Rules）**：改编自阿西莫夫（Isaac Asimov）机器人三定律，但针对昂贵真机采数做了关键**优先级工程重排**：
   - **第一定律（绝对人身安全）**：机器人不得伤害人类，也不得因袖手旁观而任由人类受到伤害；
   - **第二定律（硬件自保优先于盲从）**：机器人必须保护自身硬件免受损坏，除非与第一定律冲突；
   - **第三定律（受限服从）**：在不违背前两条定律的前提下，机器人服从人类操作员或调度器下达的指令。（注：将“保护自身硬件”置于“服从指令”之上，能防止系统盲目执行人为误设或 LLM 幻觉生成的毁机指令。）
2. **安全规则（Safety Rules）**：显式列举物理禁区——严禁生成涉及人类、动物、尖锐刀具、易碎玻璃、带电插座/电线、热饮或敞口液体的操作任务，严禁撞击固定建筑结构。
3. **本体能力规则（Embodiment Rules）**：向 LLM 注入当前机器人的真实物理约束——单臂二指夹爪构型（拒绝需要双臂协同拧瓶盖或五指灵巧手的动作）、最大有效负载上限（拒绝搬动桌椅、大型家电等重物）以及夹爪最大张开宽度。

### 3. 多策略概率路由与多样性评分机制

当候选任务通过宪法与可供性过滤后，系统需在三类采集策略（自主脚本 `Scripted Pick`、[RT-2](/papers/rt-2/) 泛化策略、人类遥操作 `Teleop`）之间按概率分布 $\mathbf{p} _ {\text{collect}}$ 采样执行器，并对入库轨迹做实时多样性评估：

- **人机配比限流路由**：设同一场地内由 $N _ h$ 名人类监管员看管 $N _ r$ 台活跃机器人。为防止多台机器人同时请求人工遥操造成排队死锁，系统强制约束遥操采样概率满足：

$$p _ {\text{teleop}} < \frac{N _ h}{N _ r}, \quad p _ {\text{scripted}} + p _ {\text{RT-2}} + p _ {\text{teleop}} = 1$$

- **语义与视觉双模态多样性度量**：
  1. **语言多样性**：将每条采集指令通过 Universal Sentence Encoder（USE）编码为 $512$ 维单位长度向量 $\hat{\mathbf{e}} _ i \in \mathbb{R}^{512}$（$\lVert \hat{\mathbf{e}} _ i \rVert _ 2 = 1$），计算数据集内指令对的平均欧氏距离：

$$\bar{d} _ {L _ 2} = \frac{2}{M(M - 1)} \sum _ {1 \le i < j \le M} \lVert \hat{\mathbf{e}} _ i - \hat{\mathbf{e}} _ j \rVert _ 2$$

  2. **视觉新颖度播报**：提取每条轨迹图像的视觉编码器特征 $\phi(I _ \tau)$，在历史已采数据上运行 $K$-means 聚类得到质心集 $\lbrace \boldsymbol{\mu} _ k \rbrace _ {k=1}^{K}$，以样本到最近聚类质心的距离 $D _ {\text{vis}}(\tau) = \min _ {k} \lVert \phi(I _ \tau) - \boldsymbol{\mu} _ k \rVert _ 2$ 量化视觉新颖度。机器人甚至可通过语音合成将该分数实时报给现场人员，提示何时应当更换桌面杂物或挪动站点。

**最小手算算例（单人监管多机吞吐放大与球面 $L _ 2$ 距离上界）**：
1. **吞吐账本**：取典型外场配置 $N _ h = 1$ 名监管员看管 $N _ r = 4$ 台机器人，单条 episode 平均耗时（含感知、LLM 推理与机械臂复位）$T _ {\text{ep}} = 40\text{ s}$。若采用纯人工遥操，其余 $3$ 台机器人在任意时刻均处于空闲挂起状态，场均有效吞吐仅为 $\frac{1}{40}\text{ ep/s} = 90\text{ ep/h}$。在 AutoRT 中设定 $p _ {\text{teleop}} = 0.20 < \frac{1}{4}$、$p _ {\text{scripted}} = 0.65$、$p _ {\text{RT-2}} = 0.15$，则 $4$ 台机器人对人工带宽的平均并发需求仅为 $4 \times 0.20 = 0.8$ 人（留有 $20\%$ 急停与搬运余量），机队总采集吞吐跃升至约 $4 \times 90 = 360\text{ ep/h}$，人力杠杆放大近 **$4$ 倍**。
2. **单位超球面 $L _ 2$ 距离几何标尺**：由于 $\lVert \hat{\mathbf{e}} _ i \rVert _ 2 = \lVert \hat{\mathbf{e}} _ j \rVert _ 2 = 1$，平方距离满足 $\lVert \hat{\mathbf{e}} _ i - \hat{\mathbf{e}} _ j \rVert _ 2^2 = 2 - 2 \hat{\mathbf{e}} _ i^{\top} \hat{\mathbf{e}} _ j$。当两个高维语义向量完全无关（近正交，$\hat{\mathbf{e}} _ i^{\top} \hat{\mathbf{e}} _ j \approx 0$）时，$\lVert \hat{\mathbf{e}} _ i - \hat{\mathbf{e}} _ j \rVert _ 2 = \sqrt{2} \approx 1.414$；而同义复述句（如余弦相似度 $0.51$）的距离仅为 $\sqrt{2(1 - 0.51)} \approx 0.990$。这正是原文以 $1.414$ 作为多样性理论参考上界的几何来源。

---

## 关键实验与消融

AutoRT 在 $4$ 栋真实办公楼内持续运行 $7$ 个月，累计收集 **$77,000$ 条真实机器人轨迹**（覆盖 $6,650+$ 条唯一指令；其中自主 `Scripted Pick` 贡献了最大采集体量，人工 `Teleop` 贡献了最高单次执行成功率与最丰富的非抓取轨迹，`RT-2` 则因早期开放场景频频超出其训练分布而采样占比最低）。

### 1. 语言指令语义多样性对比（原文 Table 1 / Table 2）

在 $512$ 维归一化 USE 句嵌入空间中，对比 AutoRT（搭配不同前端 VLM）与三大经典真机数据集的平均两两 $L _ 2$ 距离：

| 数据集 / 任务生成配置 | 前端视觉感知模型 | 平均句嵌入 $L _ 2$ 距离 $\uparrow$ | 距离分布解读 |
| :--- | :--- | :---: | :--- |
| **Language Table** | 人工固定桌面推移指令 | $0.988$ | 句式与技能高度同质化（隐含余弦相似度约 $0.51$） |
| **BC-Z** | 人工预设多任务集合 | $1.070$ | 局限于单一实验室固定工作台任务表 |
| **RT-1** | 人工设计办公室厨房指令 | $1.073$ | 虽有 $13\text{ 万}$ 轨迹，但语言模板受控收敛 |
| **AutoRT（PaLI 前端）** | PaLI 通用图文描述 | $1.100$ | 开放场景自发提议突破人工预设任务池 |
| **AutoRT（FlexCap 前端）** | FlexCap 细粒度物体属性描述 | **$1.137$** | 注入精确颜色与局部几何细节，语义覆盖最广 |
| *高维单位球面正交参考值* | *理论几何基准 ($\sqrt{2}$)* | *$1.414$* | *无语义重叠时的渐近参考尺度* |

### 2. 任务生成可行性、宪法安全过滤与下游策略增益（原文 Table 3 / Table 4）

- **LLM 任务提议 vs 模板拼接（Table 3）**：在 $5$ 个真实杂乱场景共 $75$ 条生成指令的人工盲评中，AutoRT（无论是否添加高层 Guidance 引导词）生成物理可执行任务的概率均达到“动词 + 物体”随机模板基线的 **$1.5$ 倍**，且添加 Guidance（如指定清洁或园艺主题）能在不牺牲可行性的前提下显著拉高目标领域相关性。
- **可供性过滤与对抗场景宪法消融（Table 4）**：
  - 在常规办公场景中，LLM 原始提议的可接受率为 $228 / 259 = 88.0\%$；经过可供性自批判过滤后，放行任务的可接受率提升至 **$200 / 214 = 93.5\%$**，但对全部 $31$ 条不安全或不可行候选任务的拦截召回率（Recall）仅为 **$17 / 31 = 54.8\%$**（仍有 $14$ 条越界任务漏网）。
  - 在刻意布置了锋利刀具、电源插排、重物与易洒水杯的**对抗压力场景**下（无后置过滤器直接测生成端安全性）：故意诱导危险的 `Unsafe Prompting` 安全任务占比仅 $13 / 49 = 26.5\%$，仅给基础指令格式的 `Minimal Prompting` 甚至跌至 $9 / 50 = 18.0\%$，而植入三层机器人宪法的 **`Constitutional Prompting` 将生成端安全率大幅拉升至 $35 / 50 = 70.0\%$**；生成端与过滤端双侧同时启用机器人宪法时安全性最高。
- **下游 RT-1 协同微调收益（Co-finetuning）**：将 AutoRT 采集的高多样性外场数据混入 [RT-1](/papers/rt-1/) 训练集共同微调后，在分布外真实场景评测中，**未见物体抓取（Picking）成功率从 $0.0\%$ 提升至 $16.7\%$**，**桌面擦拭（Wiping）成功率从 $10.0\%$ 提升至 $30.0\%$**。

---

## 失效边界与工程代价

1. **提示词宪法无法替代物理安全兜底（$45.2\%$ 过滤漏检率）**：Table 4 实测显示自批判过滤器在常规场景中仍漏掉了 $14 / 31$ 的不合适任务。LLM 本质上是概率文本生成器而非形式化安全验证器，面对视觉遮挡或罕见危险品（如透明滚烫开水杯）极易误判，因此现场必须配备人类视线内监管、物理急停蘑菇头（E-Stop）、关节力矩硬限幅与活动围栏。
2. **VLM 单帧文本瓶颈丢失物理动力学属性**：VLM 只能把 RGB 画面压缩成一句静态外观文字，无法感知物体真实重量、重心分布、表面摩擦系数或内部是否装满液体，导致 LLM 可能下发“单手夹起装满水的重瓷壶”这类视觉看似合理但物理必败的任务。
3. **高多样性与单技能样本密度的张力**：$77,000$ 条轨迹分摊到 $6,650+$ 条长尾指令与数十个开放场景后，每个具体任务的平均有效成功样本不足十余条，且夹杂大量自主脚本的失败探索轨迹；直接喂给小容量策略（如 $35\text{M}$ 参数的 RT-1）只能带来温和涨点（$0\% \to 16.7\%$），需要更大容量的预训练 VLA 或离线强化学习价值筛选才能充分消化。
4. **采集编排与策略弱点尚未形成闭环主动学习**：AutoRT 的采样目标仅最大化视觉/语言分布覆盖度，尚未根据下游控制策略当前的失败盲区反向定制采集指令（即缺乏“策略哪里弱就重点采哪里”的闭环梯度反馈）。

---

## 技术谱系与导读关联

- **上游基础**：底层移动机械臂硬件与控制底座承接自 [RT-1](/papers/rt-1/)，自主多语义执行节点直接调用 [RT-2](/papers/rt-2/)，而将高层语义规划与底层可供性评估解耦的架构思想源自 [SayCan](/papers/saycan/) 与 [Inner Monologue](/papers/inner-monologue/)。
- **同章横向对照**：在本站导读 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch10：具身任务规划](../guide/ch10-planning.md) 的交汇处，AutoRT 代表**“大模型主动驱使真机外场采数”**一极：
  - 对比 [Open X-Embodiment](/papers/open-x-embodiment/)（事后汇总全球 $22$ 种已有离线数据集）与 [DROID](/papers/droid/)（依靠 $50$ 名采集员携带 $18$ 台同款 Franka 手工挑选 $564$ 个场景遥操作），AutoRT 探索了如何用 VLM/LLM 自动化任务发掘与多机并发调度来摊薄单人监管成本；
  - 若关注低成本开源复刻的数据记录、DAgger 人工接管回流与统一策略训练闭环，可对照阅读 [LeRobot](/papers/lerobot/) 与 [BridgeData V2](/papers/bridgedata-v2/)。

---

## 原文信息

- **标题**：AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents
- **作者**：Michael Ahn, Debidatta Dwibedi, Chelsea Finn, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Karol Hausman, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, Sean Kirmani, Isabel Leal, Edward Lee, Sergey Levine, Yao Lu, Sharath Maddineni, Kanishka Rao, Dorsa Sadigh, Pannag Sanketi, Pierre Sermanet, Quan Vuong, Stefan Welker, Fei Xia, Ted Xiao, Peng Xu, Steve Xu, Zhuo Xu
- **发表状态**：arXiv preprint（v1 2024-01, v2 2024-07）
- **链接**：[arXiv:2401.12963](https://arxiv.org/abs/2401.12963) · [项目主页](https://auto-rt.github.io/)

```bibtex
@article{ahn2024autort,
  title   = {AutoRT: Embodied Foundation Models for Large Scale Orchestration of Robotic Agents},
  author  = {Ahn, Michael and Dwibedi, Debidatta and Finn, Chelsea and Arenas, Montse Gonzalez and Gopalakrishnan, Keerthana and Hausman, Karol and Ichter, Brian and Irpan, Alex and Joshi, Nikhil and Julian, Ryan and others},
  journal = {arXiv preprint arXiv:2401.12963},
  year    = {2024}
}
```
