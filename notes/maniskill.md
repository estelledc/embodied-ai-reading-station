---
title: "ManiSkill"
slug: maniskill
topic: sim
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2107.14483"
venue: NeurIPS
year: 2021
era: classic
num: 102
generated_at: 2026-07-01
---

# ManiSkill：面向跨拓扑铰接物体类别级泛化的大规模三维操作基准

## 一句话总结（TL;DR）

ManiSkill 基于 SAPIEN 仿真器与 PartNet-Mobility 构建了涵盖 4 类移动操作任务、162 个多拓扑铰接家具资产的类别级泛化基准，配套 36,000 条（约 150 万帧）点云/RGB-D 成功示范轨迹，定量揭示了离线模仿与离线强化学习在跨越未见关节拓扑时的剧烈泛化断崖。

## 场景与核心痛点

家用与仓储操作机器人走进陌生环境时，面对的绝不是实验室里那唯一一只固定尺寸的木块，而是千奇百怪的**带活动关节物体（Articulated Objects）**：有的橱柜是左开单门，有的是对开双门配竖直长把手，有的是横向隐形拉槽抽屉，办公转椅则带有底部万向滑轮与可旋转椅背。

在 ManiSkill（2021）出现之前，机器人操作基准在**“跨物体拓扑泛化”**与**“三维视觉数据规模”**上存在三块明显盲区：
1. **主流基准以简单刚体为主**：[Meta-World](/papers/meta-world/)、[RLBench](/papers/rlbench/) 与 [robosuite](/papers/robosuite/) 的绝大部分任务聚焦桌面刚体拾放或单一款式抽屉，同一技能下几乎没有跨形状、跨把手结构、跨自由度拓扑的物体变化，模型只需背住固定几何特征就能刷出 90% 以上的高分；
2. **铰接物体研究各自为战且缺乏严格实例划分**：零散研究往往自建几个家具模型，且把同一批物体的不同随机摆放位置当作测试集（Instance-level overfitting），无法检验策略是否真正理解了“绕转轴沿圆弧拉开门扇”的通用三维几何规律；
3. **缺少大规模高质量三维点云示范**：在多关节耦合与双臂协同的高维连续控制空间中，仅靠纯视觉强化学习从零试错极难收敛，社区迫切需要百万帧级、同时覆盖点云与 RGB-D 观测的标准化示范库，以公平评测三维视觉策略、行为克隆（BC）与离线强化学习（Offline RL）。

ManiSkill 依托同团队底层引擎 [SAPIEN](/papers/sapien/)，首次把**“跨未见物体拓扑的零样本三维操作泛化”**立为核心考题，并把示范轨迹规模推至 3.6 万条。

## 方法拆解

ManiSkill 的核心工程架构由 **PartNet-Mobility 多拓扑资产筛选与物理修复**、**四类单/双臂移动操作任务定义**、**分治式大规模示范采集管线**，以及 **PointNet + Transformer 点云策略基线**四部分组成：

```text
[PartNet-Mobility 铰接资产库] ──(清洗碰撞网格/补全摩擦阻尼/按拓扑拆分)──► [162个多样铰接资产]
   • 训练集与测试集严格按“未见物体实例”隔离 (例如: 42个训练橱柜 vs 10个未见测试橱柜)
                                        │
                                        ▼
┌───────────────────── SAPIEN 物理与全景 3D 传感仿真环境 ─────────────────────┐
│ • 机器人本体: 单臂移动底盘 (开柜门/抽屉) | 双臂移动底盘 (推转椅/抬水桶)     │
│ • 观测三档可选: 特权低维 state / 自车全景 RGB-D / 语义分割 3D 点云 [N_p, C] │
│ • 连续动作空间: 底盘线/角速度 + 机械臂关节速度增量 + 平行夹爪开合指令       │
└─────────────────────┬───────────────────────────────────┬───────────────────┘
                      │ 分治采集 (按单个物体实例特化 RL+规划)│ 跨拓扑测试集评测
                      ▼                                   ▼
     [36,000 条成功示范 (~150万帧点云/RGB-D)]    [三维离线策略基线: BC / BCQ / TD3+BC]
     (每个训练物体约 300 条多样轨迹)             (骨干: PointNet / PointNet+Transformer)
```

### 1. 基于 SAPIEN + PartNet-Mobility 的 162 个多拓扑关节资产与四类任务

作者从 PartNet-Mobility 中人工筛选并深度修复了 **162 个拓扑与几何差异悬殊的铰接物体**（补全非流形破洞、执行凸分解碰撞体、校准关节阻尼与限位），严格划分不相交的训练物体集与测试物体集，设计了四项覆盖不同运动学约束与臂数协同的核心任务：

| 任务名称 | 运动学约束与核心难点 | 机器人构型 | 总资产规模 | 训练集划分 | 未见测试集划分 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`OpenCabinetDoor`** | 绕竖轴单自由度旋转铰链（Revolute），门扇宽度与把手位置千差万别 | 单臂移动机械臂 | 52 个柜子（82 扇门） | 42 个（66 扇门） | **10 个（16 扇门）** |
| **`OpenCabinetDrawer`** | 沿直线滑轨平移关节（Prismatic），需对准多屉层级中的指定目标抽屉 | 单臂移动机械臂 | 35 个柜子（70 个抽屉） | 25 个（49 个抽屉） | **10 个（21 个抽屉）** |
| **`PushChair`** | 多向万向轮平面滑移与椅背旋转，需双臂前后夹稳防止推翻或原地打转 | **双臂移动机械臂** | 36 把办公转椅 | 26 把 | **10 把** |
| **`MoveBucket`** | 桶内含一颗自由滚动小球，需双臂协同抓提桶沿并平稳挪至高台不甩出 | **双臂移动机械臂** | 39 只水桶 | 29 只 | **10 只** |

每个任务的观测空间均原生支持三档接口：低维特权状态 `state`、由机身周围环视深度相机拼接而成的自车全景 `RGB-D` 图像，以及反投影并附带部件语义掩码（区分机器人本体、目标连杆与静态柜体）的三维点云张量 $\mathbf{P} _ {t} \in \mathbb{R} ^ {N _ {p} \times (3 + C _ {\text{feat}})}$。

任务成功判据直接绑定底层物理引擎中的广义关节坐标 $q _ {\text{joint}}$ 与刚体速度：以 `OpenCabinetDoor` / `OpenCabinetDrawer` 为例，目标关节在回合结束时必须同时满足开启行程超过阈值比例 $\eta$ 且保持静稳停住（防止暴力猛甩反弹）：

$$q _ {\text{joint}}(T) \ge q _ {\min} + \eta \cdot (q _ {\max} - q _ {\min}), \quad |\dot{q} _ {\text{joint}}(T)| \le \epsilon _ {\text{vel}}$$

### 2. 分治式大规模示范采集（36,000 条轨迹）与三维点云策略架构

如何低成本攒齐 **36,000 条**覆盖 162 个异构物体、总计约 **150 万帧点云/RGB-D** 的成功示范？

若直接试图训一个全局视觉强化学习策略去解所有柜子，在线探索完全无法收敛；若全靠人类遥操作，采集三万多条双臂移动轨迹的人力成本不可承受。ManiSkill 采取巧妙的**分治策略（Divide-and-Conquer Demonstration Generation）**：在数据采集阶段拥有仿真器特权物理状态，针对**每一个单独的训练物体实例**，分别设计贴合该物体几何的阶段化稠密塑形奖励与运动规划启发式，用低维状态强化学习（SAC / PPO）快速训出一个专属该物体的高成功率“单物体特化专家”，再由所有单物体专家并发回放并渲染自车全景相机，录制出大规模高多样性三维点云示范库（每个训练物体保留约 300 条成功轨迹）。

拿到示范库后，离线策略网络需要解决“如何在无序三维点云中同时定位机械臂末梢、目标把手与柜体相对位姿”的问题。单纯用经典 PointNet 对全场景点云做一次全局最大池化（Global Max-Pooling），会把机械臂特征与柜门把手特征混成一团。ManiSkill 提出并评测了 **PointNet + Transformer** 对象级点云骨干：
1. 利用分割掩码将全景输入点云 $\mathbf{P} _ {t}$ 切分为机械臂连杆、目标可动部件、目标静态基座与背景等 $M$ 组局部子点云，每组分别经共享 PointNet 编码为局部几何词元 $\mathbf{z} _ {m} \in \mathbb{R} ^ {d}$；
2. 将所有部件词元与机器人本体关节状态词元拼接，送入多层自注意力 **Transformer** 计算跨部件空间交互关系，最终输出连续动作 $\hat{\mathbf{a}} _ {t} = \pi _ {\theta}(\mathbf{P} _ {t}, \mathbf{s} _ {\text{prop}})$。

在离线学习目标上，论文系统对比了三大流派：
- **纯行为克隆（BC）**：直接最小化示范动作的均方回归误差 $\mathcal{L} _ {\text{BC}}(\theta) = \mathbb{E} _ {(o, a ^ {\star}) \sim \mathcal{D}} [ \lVert \pi _ {\theta}(o) - a ^ {\star} \rVert _ {2} ^ {2} ]$；
- **批量约束 Q 学习（BCQ）与保守离线强化学习（TD3+BC）**：在动作回归基础上引入价值函数 $Q _ {\phi}(o, a)$ 约束策略不偏离示范分布支撑集，其中 TD3+BC 的策略更新目标为：

$$\pi ^ {\star} = \arg\max _ {\pi} \mathbb{E} _ {(o, a ^ {\star}) \sim \mathcal{D}} \left[ \lambda _ {Q} \cdot Q _ {\phi}(o, \pi(o)) - \lVert \pi(o) - a ^ {\star} \rVert _ {2} ^ {2} \right]$$

其中自适应归一化权重 $\lambda _ {Q} = \frac{\alpha}{\frac{1}{B} \sum _ {i=1} ^ {B} |Q _ {\phi}(o _ {i}, a _ {i})|}$ 用于平衡 Q 值最大化与行为克隆锚定项。

**最小手算账本（跨拓扑旋转门弧线偏移核算）**：
为什么背住训练柜子的策略遇到新柜子立刻拉空？设训练柜 A 的竖直门轴位于 $x = 0$，门宽（把手到转轴的旋转半径）$R _ {A} = 0.30\text{ m}$；当门打开角度从 $0 ^ {\circ}$ 转到 $\theta = 60 ^ {\circ}$ 时，把手端点在平面内划出的真实圆弧位移为 $\Delta x _ {A} = -R _ {A}(1 - \cos 60 ^ {\circ}) = -0.15\text{ m}$，$\Delta y _ {A} = R _ {A} \sin 60 ^ {\circ} \approx 0.260\text{ m}$。
若测试集新柜 B 的门宽增至 $R _ {B} = 0.50\text{ m}$（且铰链换到了右侧，旋转方向相反）：
- 按新柜实际半径，转到 $60 ^ {\circ}$ 时把手需移动 $\Delta x _ {B} = +0.25\text{ m}$、$\Delta y _ {B} \approx 0.433\text{ m}$；
- 仅在宽度差上，如果点云策略未能从局部三维结构准确推理出铰链轴心位置与半径，仍沿旧弧线回拉，末端夹爪与新把手之间的横向强迫偏移误差立刻高达 $\sqrt{(0.25 - (-0.15)) ^ {2} + (0.433 - 0.260) ^ {2}} \approx 0.436\text{ m}$——哪怕夹爪初始抓住了把手，拉出不到 $10 ^ {\circ}$ 就会因与刚性旋转约束剧烈对抗而被扯脱或卡死机械臂。

## 关键实验与消融

### 1. 单物体实例下的示范规模缩放曲线（原论文 Table 2：`OpenCabinetDrawer`）

先在单个固定抽屉柜实例上固定测试环境，考察点云观测下不同三维骨干与离线算法随示范轨迹数从 10 条增至 1,000 条时的成功率变化（每项评估 100 条回合）：

| 网络架构与离线算法 | 10 条示范（2k 步） | 30 条示范（4k 步） | 100 条示范（10k 步） | 300 条示范（20k 步） | 1,000 条示范（40k 步） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PointNet + BC** | $0.13$ | $0.23$ | $0.37$ | $0.68$ | $0.76$ |
| **PointNet + Transformer + BC** | **$0.16$** | **$0.35$** | **$0.51$** | **$0.85$** | **$0.90$** |
| **PointNet + Transformer + BCQ** | $0.02$ | $0.05$ | $0.23$ | $0.45$ | $0.55$ |
| **PointNet + Transformer + TD3+BC** | $0.03$ | $0.13$ | $0.22$ | $0.31$ | $0.57$ |

Table 2 清晰展现了两点：第一，引入部件级 **Transformer 空间交互编码**在 300 条示范时将单物体 BC 成功率从 $0.68$ 推升至 **$0.85$**，1,000 条时高达 **$0.90$**；第二，在高维点云离线设置下，需要同时拟合三维点云 Q 函数的 **BCQ（$0.55$）与 TD3+BC（$0.57$）显著落后于纯 BC（$0.90$）**——原因是点云编码器在离线 Bellman 备份中极易出现严重的 Q 值外推过估计与训练震荡。

### 2. 跨未见拓扑关节物体的类别级泛化对比（原论文 Table 3）

当把 4 类任务全部拉满到多物体联合训练（每个训练物体提供 300 条点云示范，5 次随机种子平均），并在**从未见过的 10 个测试物体实例**上做零样本评测时，结果暴露了触目惊心的**跨拓扑泛化断崖**：

| 任务名称 | 划分集 | PointNet + BC | **PointNet + Transformer + BC / BCQ（主基线对照）** | PointNet + Transformer + TD3+BC |
| :--- | :--- | :---: | :---: | :---: |
| **`OpenCabinetDoor`** | 训练集 / **未见测试集** | $0.18 \pm 0.02$ / $0.04 \pm 0.03$ | **$0.30 \pm 0.06$ / $0.11 \pm 0.02$** | $0.16 \pm 0.02$ / $0.04 \pm 0.02$ |
| **`OpenCabinetDrawer`** | 训练集 / **未见测试集** | $0.24 \pm 0.03$ / $0.11 \pm 0.03$ | **$0.37 \pm 0.06$ / $0.12 \pm 0.02$** | $0.22 \pm 0.04$ / $0.11 \pm 0.03$ |
| **`PushChair`**（双臂） | 训练集 / **未见测试集** | $0.11 \pm 0.02$ / $0.09 \pm 0.02$ | **$0.18 \pm 0.02$ / $0.08 \pm 0.01$** | $0.11 \pm 0.01$ / $0.08 \pm 0.01$ |
| **`MoveBucket`**（双臂） | 训练集 / **未见测试集** | $0.03 \pm 0.01$ / $0.02 \pm 0.01$ | **$0.15 \sim 0.21$ / $0.08 \sim 0.09$** | $0.08 \pm 0.01$ / $0.06 \pm 0.01$ |

（注：表中主基线栏汇总了原论文 Table 3 围绕 PointNet+Transformer 骨架评测的核心训练/测试对比，在单物体能飙到 $0.90$ 的模型，一旦面对几十个不同拓扑的橱柜与双臂转椅/水桶，训练集平均成功率即腰斩至 $0.18 \sim 0.37$，零样本测试集更是全线跌破 **$0.12$**。）

这一对比把 ManiSkill 作为基准的核心价值彻底立住了：
1. **单物体过拟合与类别级泛化是两码事**：同一个 PointNet + Transformer + BC 模型，在单个抽屉上拿 $0.90$，换到 25 个混合拓扑抽屉上训练仅拿 $0.37$，去考 10 个没见过的抽屉只剩 $0.12$——说明简单视觉端到端回归极度缺乏对**三维几何流形、关节轴向与多峰抓取轨迹**的结构化归纳偏置；
2. **双臂协同难度再升一档**：`PushChair` 与 `MoveBucket` 在测试集上全部跌破 10%，暴露出单峰均方误差回归在双臂接触包络时的严重动作平均失效（这后来直接推动了扩散策略与 3D 扩散策略在 ManiSkill 系列上的爆发）。

## 失效边界与工程代价

1. **分治专家轨迹的多峰冲突（Multi-Modal Demonstration Conflict）**：因为 36,000 条示范是由几十个独立的单物体特化 RL 专家各自录制的，不同专家面对相似外形的柜子可能采用完全相反的解法（有的从上方抓把手、有的从侧面扣门板），直接拿 MSE 行为克隆去拟合混合多峰分布会产生指向两个动作中点的“非法平均动作”，压低了基线表现（也是后续决策序列建模与扩散策略取代纯 MSE BC 的核心诱因）。
2. **第一代 CPU 物理步进吞吐受限**：ManiSkill v1（2021）建立在 CPU 单环境步进的 SAPIEN 1 引擎上，开启自车全景多目点云渲染后单核吞吐仅数十 FPS，在线视觉 RL 训练成本极高，因此 v1 论文主要聚焦离线模仿学习评测。
3. **无真实场景上下文与纯仿真干净点云**：162 个铰接资产均孤立放置在空旷平坦地板上，没有真实房间墙壁遮挡、桌面杂物干扰或传感器深度噪点与飞点，且未提供真机 Sim-to-Real 闭环校准。
4. **第一代任务广度偏窄**：仅包含 4 个固定家具交互技能，无自然语言指令条件，也无柔性体与流体任务——这些短板成为后续 ManiSkill2 与 ManiSkill3 重点迭代的靶心。

## 技术谱系与导读关联

- **SAPIEN → ManiSkill 家族三代跃迁（必看技术主线）**：
  - **底层底座**：[SAPIEN](/papers/sapien/)（CVPR 2020）首次将 PartNet-Mobility 大规模铰接家具库接入带光追渲染的物理引擎；
  - **ManiSkill v1（本文，NeurIPS 2021）**：确立“4 任务 / 162 资产 / 跨未见拓扑实例泛化 + 3.6 万条三维点云示范”范式；
  - **ManiSkill2（ICLR 2023）**：将任务扩充至 **20 个技能家族、逾 2,000 个物体模型**、400 万+ 帧示范，引入基于物质点法（MPM）的柔性黏土/液体倾倒，并通过点云渲染优化提速至 2,000+ FPS；
  - **ManiSkill3（2024–2025）**：全面重构为**全链路 GPU 并行物理（PhysX GPU）+ GPU 批量并行渲染引擎**，将视觉与状态仿真吞吐一举推升至 **30,000+ FPS** 量级，正式跨入与 [Isaac Lab](/papers/isaac-lab/)、[MuJoCo Playground](/papers/mujoco-playground/) 同台竞技的 GPU 并行仿真时代。
- **同代操作基准与下游三维策略关联**：与桌面刚体基准 [Meta-World](/papers/meta-world/)、[RLBench](/papers/rlbench/)、[robosuite](/papers/robosuite/) 形成“刚体 vs 跨拓扑铰接体”的鲜明对照；ManiSkill 的点云多峰操作难题直接催生了 [DP3](/papers/dp3/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/) 与 [EquiBot](/papers/equibot/) 等新一代三维扩散策略，并成为评测 [RoboCasa](/papers/robocasa/)、[BEHAVIOR-1K](/papers/behavior-1k/) 等新一代基准时的关键前哨参照。
- **导读衔接**：三维仿真基准设计原则与虚实迁移见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；离线强化学习与模仿学习对比见 [Ch16：强化学习基础](../guide/ch16-rl-basics.md)；操作基准选型地图见 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch22：任务指南](../guide/ch22-task-guide.md)。

## 原文信息

- **标题**：ManiSkill: Generalizable Manipulation Skill Benchmark with Large-Scale Demonstrations
- **作者**：Tongzhou Mu, Zhan Ling, Fanbo Xiang, Derek Yang, Xuanlin Li, Stone Tao, Zhiao Huang, Zhiwei Jia, Hao Su
- **发表会议**：NeurIPS 2021（Datasets and Benchmarks Track）
- **论文链接**：[arXiv:2107.14483](https://arxiv.org/abs/2107.14483)
- **项目与开源生态**：[https://maniskill.ai](https://maniskill.ai)

```bibtex
@inproceedings{mu2021maniskill,
  title     = {ManiSkill: Generalizable Manipulation Skill Benchmark with Large-Scale Demonstrations},
  author    = {Mu, Tongzhou and Ling, Zhan and Xiang, Fanbo and Yang, Derek and Li, Xuanlin and Tao, Stone and Huang, Zhiao and Jia, Zhiwei and Su, Hao},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2021},
  url       = {https://arxiv.org/abs/2107.14483}
}
```
