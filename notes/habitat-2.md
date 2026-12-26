---
title: Habitat 2.0
slug: habitat-2
topic: sim
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2106.14405'
venue: NeurIPS
year: 2021
era: classic
num: 101
generated_at: 2026-07-01T00:00:00.000Z
---

# Habitat 2.0：基于局部休眠物理优化与可交互公寓资产的高吞吐家务重排仿真

## 一句话总结（TL;DR）

Habitat 2.0 构建了含铰接家具的艺术家精修公寓资产库 ReplicaCAD，将 Bullet 刚体动力学与局部物理激活/休眠岛渲染缓存深度耦合，使 Fetch 移动机械臂交互仿真在单卡达 8,186 SPS、单机 8 卡突破 25,734 SPS，并在 Home Assistant Benchmark 上揭示了分层强化学习 TP-SRL 的技能交接死区。

## 场景与核心痛点

第一代 [Habitat 1.0](/papers/habitat/) 通过轻量化渲染管线将三维室内导航推到了单卡近万帧的速度，但它的底层场景是扫描重建出的**整块静态死网格（Static Mesh）**：机器人在厨房里看到冰箱和桌上的水杯，实际上只是贴在墙壁多边形上的静止三角面，既拉不开冰箱门，也拿不起水杯。

当具身智能从“只看不碰的视觉导航（PointNav / ObjectNav）”迈向“动手整理房间的移动操作（Mobile Manipulation & Rearrangement）”时，传统机器人仿真器立刻陷入“保真度、交互性与采样吞吐”的不可能三角：
- **离散状态切换平台（如早期 AI2-THOR）**：靠近柜门直接播放预设开合动画、发出拾取指令物体瞬移吸附，跳过了刚体碰撞与机械臂轨迹运动学，策略迁往真实移动机械臂时会在柜门扫掠碰撞和机身位姿死角上频频撞车；
- **通用连续物理仿真器（如 ROS Gazebo、PyBullet 或原生 [SAPIEN](/papers/sapien/) 全屋加载）**：虽然老实计算整屋数百件物体的刚体接触线性互补问题（LCP）并每帧同步渲染树，但带上 RGB-D 腕部/头部双相机后，单进程吞吐往往跌至 **10 至 200 SPS**。强化学习训练一套包含“走到橱柜 → 开门 → 取碗 → 关门 → 端上餐桌”的长程策略动辄需要 $10 ^ {8}$（一亿）环境步，按 50 SPS 计需要连续跑 **23 天**，普通实验室根本无法迭代。

Habitat 2.0 要攻克的工程与科学问题非常明确：第一，如何把真实扫描公寓改造成全尺寸、带铰链滑轨的可交互三维资产；第二，如何在接入连续刚体动力学后把单节点吞吐重新顶回**每秒上万步**；第三，当仿真速度不再是借口时，端到端强化学习与模块化分层强化学习在分钟级家务长链条上究竟卡在哪里。

## 方法拆解

Habitat 2.0 由**可重构铰接公寓数据集 ReplicaCAD**、**局部物理与休眠岛加速的 Habitat-Sim 2.0 引擎**，以及**家务重排基准 Home Assistant Benchmark（HAB）与分层基线 TP-SRL** 三层组成：

```text
[Replica 真实公寓三维扫描] ──(3D美术师逐件逆向参数化建模)──► [ReplicaCAD 资产库]
   • 90+ 套可重构公寓布局 (5大宏布局×微变体) / 约 2,831 个物体实例 / 39 类物体 / 8 类铰接家具
   • 每件家具含: PBR 视觉网格 + 凸分解碰撞簇 + URDF 铰链/滑轨关节限位 + 语义盛放区(Receptacle)
                                        │
                                        ▼
┌──────────────────── Habitat-Sim 2.0 物理与渲染解耦加速管线 ────────────────────┐
│ 控制步 Δt_ctrl = 1/30 s: Fetch 底盘(2维) + 7-DoF 机械臂 + 抽象吸附夹爪动作 a_t │
│   ├─ 物理内循环 (120 Hz, 4个子步): Bullet 刚体/Featherstone 铰接求解           │
│   │    • 局部物理激活 (Localized Physics): 仅对机器人交互邻域与运动岛做窄相碰撞│
│   │    • 休眠岛剪枝 (Sleeping Islands): 远端静止餐具/家具零动力学积分开销      │
│   └─ 渲染外循环 (30 Hz): 头部+腕部 128×128 RGB-D 批量光栅化                     │
│        • 变换矩阵缓存: 休眠岛跳过 CPU→GPU 场景图遍历，直接复用显存世界矩阵     │
└────────────────────┬───────────────────────────────────────────────────────────┘
                     │ 单卡 8 进程最高 8,186 SPS | 单机 8 卡最高 25,734 SPS
                     ▼
┌──────────────────── Home Assistant Benchmark (HAB) 与基线策略 ─────────────────┐
│ • 三大长程家务: Tidy House (归位5件杂物) / Prepare Groceries / Set Table       │
│ • Monolithic RL (DD-PPO 端到端)  vs  TP-SRL (PDDL 高层规划 + 7个独立 RL 技能链)│
└────────────────────────────────────────────────────────────────────────────────┘
```

### 1. ReplicaCAD：艺术家逆向重建的可交互铰接公寓

直接对 RGB-D 扫描网格做自动分割，内部抽屉导轨和冰箱隔板全是缺失破洞。团队以 Replica 数据集中一套真实公寓扫描为蓝本，由专业三维美术师从零逆向重建了 **ReplicaCAD**：
- **几何、物理与关节三合一**：包含 **39 个家具与日常用品类别**（另融合 YCB 操作物体库）、共计约 **2,831 个独立三维物体实例**，其中 **8 类核心大家具为铰接物体（Articulated Objects）**——冰箱双开门、厨房吊柜门、推拉抽屉、房门均按真实尺寸配置了 URDF 旋转铰链（Revolute）或平移滑轨（Prismatic）限位、关节摩擦阻尼，以及手工精修的水密凸包碰撞体（彻底消除自动凸包封死抽屉内腔的问题）。
- **宏微两级布局泛化**：美术师在同一户型骨架上设计了 5 套完全不同的家具宏布局（Macro-variations），再通过对餐桌、椅子及小物件在标注好的三维“语义盛放包围盒（Receptacles，如台面、冰箱中层隔板、抽屉内部）”内做无碰撞程序化采样，衍生出 **90 余套（含测试集逾 105 套配置）可交互公寓变体**，专门考核策略跨布局与跨盛放容器的空间泛化。

### 2. Habitat-Sim 2.0：局部物理激活、休眠岛缓存与吞吐账本

如果在装有近百件刚体与多自由度橱柜的公寓里直接裸跑 Bullet 引擎，哪怕 Fetch 移动机械臂只在客厅茶几旁伸手，引擎每 $1/120\text{ s}$ 也要对厨房抽屉里的刀叉、卧室书架上的摆件重复执行宽相包围盒扫描、约束雅可比拼装与 CPU 到 GPU 渲染场景图（Scene Graph）节点矩阵更新。

Habitat-Sim 2.0 针对“家庭环境中 95% 的物体在 95% 的时刻处于静止状态”这一物理稀疏性，实施了三项硬核系统优化：

1. **局部物理与激进休眠岛（Localized Physics & Island Sleeping）**：将相互接触的刚体与铰接连杆划分为独立的连通接触岛（Contact Islands）。除 Fetch 机器人本体及当前被触碰激活的邻域岛外，线速度与角速度低于阈值的远端家具和物品立即强制置入 `ISLAND_SLEEPING` 状态，在每步 $120\text{ Hz}$ 物理子步中跳过窄相 GJK 碰撞与动力学积分，仅当运动物体的包围盒侵入其邻域时才按需唤醒。
2. **休眠变换矩阵显存缓存（Render Transform Caching）**：传统渲染器每帧遍历整棵场景树同步刚体位姿；Habitat-Sim 2.0 为休眠岛打上脏标记（Dirty Flag），未唤醒物体零 CPU-GPU 矩阵拷贝，直接复用 GPU 显存中的静态变换缓冲，并支持同一进程内多环境共享静态网格纹理解析批次渲染（Batch Rendering）。
3. **运动学抽象吸附抓取（Kinematic Snap Grasp）**：精细模拟两指橡胶垫与光滑杯壁的高频微滑移需要极小积分步长，会拖垮整屋吞吐。Habitat 2.0 采取明确的工程折中——机械臂底座与 7-DoF 关节走完整刚体碰撞检测（撞到柜门或桌沿会被真实弹开或卡住），但当夹爪末端进入目标物体 $15\text{ cm}$ 抓取阈值球内并发出闭合指令时，直接建立运动学刚性约束将物体绑定在夹爪上，从而守住数千 SPS 的高吞吐底线。

**吞吐量与墙钟训练时间手算账本**：
设单节点开启 $N _ {\text{GPU}}$ 张显卡、每张显卡并行运行 $N _ {\text{proc}}$ 个仿真工作进程，每次策略决策控制周期为 $\Delta t _ {\text{ctrl}} = \frac{1}{30}\text{ s}$（内含 $K _ {\text{sub}} = 4$ 个 $\Delta t _ {\text{phys}} = \frac{1}{120}\text{ s}$ 的 Bullet 物理积分步），单步平均墙钟耗时为 $\Delta t _ {\text{wall}}$，则系统每秒环境步数（SPS）与相对于物理实时流逝速度的加速倍率 $\Gamma$ 分别为：

$$\text{SPS} = \frac{N _ {\text{GPU}} \cdot N _ {\text{proc}}}{\Delta t _ {\text{wall}}}, \quad \Gamma = \text{SPS} \cdot \Delta t _ {\text{ctrl}}$$

代入原论文 Table 2 实测数据走一遍算力账：
- **单卡单进程无优化基线**（$N _ {\text{GPU}} = 1, N _ {\text{proc}} = 1$）：交互态仅 $\text{SPS} _ {\text{base}} = 177\text{ step/s}$，跑完强化学习标准的 $N _ {\text{total}} = 10 ^ {8}$（1 亿）步需耗时 $T _ {\text{base}} = \frac{10 ^ {8}}{177 \cdot 3600} \approx 156.9\text{ 小时}$（**6.5 天**）；
- **单卡 8 进程开启全部优化**：空闲导航态达 $\text{SPS} = 8,186\text{ step/s}$，重度物理交互态达 $\text{SPS} = 1,660\text{ step/s}$，1 亿步交互训练压缩至 $\frac{10 ^ {8}}{1660 \cdot 3600} \approx 16.7\text{ 小时}$；
- **单节点 8 卡（共 64 进程）开启全部优化**：巡航态吞吐飙至 **$\text{SPS} = 25,734\text{ step/s}$**，对应实时加速比 $\Gamma = 25734 \cdot \frac{1}{30} \approx 857.8\times$（**约 850 倍实时速度**），即物理世界里 **1 年**的不间断家务经验在不到 **10.3 小时**内即可模拟完毕；重度碰撞交互态亦达 $\text{SPS} = 7,699\text{ step/s}$（$\Gamma \approx 256.6\times$），1 亿步完整训练仅需 **3.6 小时**。

### 3. Home Assistant Benchmark（HAB）与分层策略 TP-SRL 交接机制

在 Fetch 移动机械臂（配备差速底盘、7-DoF 机械臂、头部与腕部双 $128 \times 128$ 深度相机、底盘里程计与关节编码器）上，论文定义了三道递进的长程家务考题：
1. **`Tidy House`（整理房间）**：将散落在公寓各处的 5 件日常物品逐一搬回指定台面（无需开关柜门，但需连续执行 5 轮跨房间导航 + 拾取 + 放置）；
2. **`Prepare Groceries`（备菜归置）**：从已打开或待操作的冰箱与台面之间双向取放多件杂货；
3. **`Set Table`（摆餐桌）**：必须先拉开厨房抽屉取出碗摆上餐桌，再走去拉开冰箱门取出水果放入碗旁，最后把抽屉和冰箱门全部关好（串联多达十余个异构子步骤）。

除了直接用分布式近端策略优化（**DD-PPO**）训练单网络端到端策略（**Monolithic RL**），作者重点构建了**任务规划与技能强化学习分层基线（TP-SRL, Task-Planning with Skills RL）**：
- **高层符号规划器**：给定任务的 PDDL 逻辑目标，自动分解出有向技能调用序列（例如 `Nav(drawer) → OpenDrawer → Pick(bowl) → Nav(table) → Place(bowl) → CloseDrawer ...`）；
- **底层 7 个独立 RL 神经网络技能**：分别为 `Nav`、`Pick`、`Place`、`OpenFridge`、`CloseFridge`、`OpenDrawer`、`CloseDrawer`，每个技能只需几百步视野，在各自独立采样的局部初始分布 $\rho _ {\text{init}} ^ {(k)}$ 上用 DD-PPO 稠密奖励单独训熟，运行时按高层规划器顺序依次接力切换控制权。

## 关键实验与消融

### 1. 局部物理与休眠岛渲染缓存吞吐消融（原论文 Table 2）

作者在完全相同的 ReplicaCAD 交互基准上，分“纯底盘巡航（Idle）”与“机械臂高频碰撞抓取（Interact）”两种负载，严格拆解了去掉物理休眠优化（`- physics opts.`）与去掉渲染缓存优化（`- render opts.`）的每秒步数（SPS，均值 $\pm$ 标准误）：

| 引擎配置方案 | Idle (1进程/1卡) | Interact (1进程/1卡) | Idle (8进程/1卡) | Interact (8进程/1卡) | Idle (64进程/8卡) | Interact (64进程/8卡) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`- all opts.`**（裸 Bullet + 全场景更新） | $242 \pm 2$ | $177 \pm 3$ | $2,223 \pm 3$ | $941 \pm 2$ | $7,192 \pm 55$ | $4,829 \pm 50$ |
| **`- physics opts.`**（关闭局部物理激活） | $271 \pm 3$ | $358 \pm 6$ | $2,290 \pm 5$ | $1,606 \pm 6$ | $7,942 \pm 50$ | $6,119 \pm 51$ |
| **`- render opts.`**（关闭休眠岛渲染缓存） | $781 \pm 9$ | $282 \pm 2$ | $6,709 \pm 89$ | $1,035 \pm 3$ | $18,844 \pm 285$ | $5,517 \pm 31$ |
| **Habitat 2.0 完整版（开启全部优化）** | **$1,191 \pm 6$** | **$429 \pm 2$** | **$8,186 \pm 47$** | **$1,660 \pm 6$** | **$25,734 \pm 301$** | **$7,699 \pm 177$** |

消融数据非常清晰：在巡航为主的阶段（家务任务中机器人大半时间都在端着东西走路），局部物理休眠让 SPS 暴涨近 **3.6 倍**（从 $2,290$ 到 $8,186$）；而在贴近柜门高频碰撞阶段，休眠岛渲染矩阵缓存消除冗余 GPU 上传则是提速主力（从 $1,035$ 推升至 $1,660$）。

### 2. 单技能空间泛化与 HAB 全流程长程评测

在拆解出的单一 `Pick` 抓取技能上，DD-PPO 训练 $10 ^ {8}$ 步后表现强劲，但随着测试分布外推逐级衰减：
- **已见公寓布局 + 已见物体**：成功率高达 **91.7%**；
- **未见新公寓布局（Unseen Layouts）**：微降至 **86.3%**；
- **未见新几何物体（Unseen Objects）**：降至 **74.7%**；
- **未见新盛放容器（Unseen Receptacles，如从开放桌面换到狭窄冰箱层架）**：大幅滑落至 **52.7%**。

当进入串联十余个子动作的 **HAB 三大完整长程任务**时，端到端与分层策略均遭遇严峻挑战：

| 策略架构 | 单子技能平均成功率 | `Tidy House` 全程成功率 | `Prepare Groceries` 全程成功率 | `Set Table` 全程成功率 | 核心失效机理 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Monolithic RL**（端到端 DD-PPO） | 仅短技能有效 | **0.0%** | **0.0%** | **0.0%** | 上千步跨度信用分配断裂，连前两件物体都无法稳定归位 |
| **TP-SRL**（PDDL 规划 + RL 技能链） | 第一步 60%–90% | **约 2.0%–3.2%** | **约 0%–5.0%** | **0.0%** | **技能链交接死区（Handoff Problem）**：上游终止位姿落在下游可行域之外 |

### 3. 技能链交接死区（Skill-Chaining Handoff Dead-Zone）定量拆解

为什么每个独立 RL 技能单独测都有 70%–90% 成功率，由完美无误的 PDDL 规划器串起来跑 `Set Table` 却直接跌到 **0.0%**？论文通过逐阶段存活曲线揭示了分层架构最致命的**交接分布失配（Handoff Distribution Shift）**：

设整条任务共需串联 $L$ 个子技能，第 $k$ 个技能在自身人工设计的训练初态分布 $\rho _ {\text{init}} ^ {(k)}(s)$ 上独立测试成功率为 $p _ {k}$；但在真实长链执行时，它的实际起点是上一个技能 $k-1$ 结束瞬间留下的终止状态分布 $p _ {\text{term}} ^ {(k-1)}(s)$。记交接折损后的条件成功率为 $q _ {k} = \Pr(\text{Skill } k \text{ 成功} \mid s \sim p _ {\text{term}} ^ {(k-1)})$，则全程联合成功率为：

$$P _ {\text{chain}} = p _ {1} \cdot \prod _ {k=2} ^ {L} q _ {k}$$

**最小手算对比**：以包含 $L = 12$ 个顺序技能调用的 `Set Table` 为例，即便每个子技能独立测试都达到 $p _ {k} = 0.85$，在无交接失配的理想独立假设下，全程成功率已衰减至 $0.85 ^ {12} \approx 14.2$%。而在真实物理空间中，两处典型交接死区会把条件成功率 $q _ {k}$ 直接砸穿：
1. **底盘停靠位姿锁死开门弧线**：`Nav(fridge)` 技能的目标只是“把底盘停在离冰箱 $0.8\text{ m}$ 扇区内”，它为了尽快拿奖励常正对门缝贴近停死；紧接着 `OpenFridge` 拉开门扇旋转到 $45 ^ {\circ}$ 时，门板边缘直接撞上 Fetch 自己的底盘前保险杠卡死（$q _ {\text{open}} < 0.30$）；
2. **开抽屉行程不足遮挡取碗视野**：`OpenDrawer` 只要把抽屉拉开超过阈值就算子技能达标，但抽屉只拉出一半时，后排深处的碗仍被上层台面挡住腕部深度相机视线，导致紧随其后的 `Pick(bowl)` 面对的是自己训练时从未见过的全遮挡死角（$q _ {\text{pick}} \to 0.05$）。哪怕仅有两个交接环节跌至 $0.20$，其余保持 $0.80$，$P _ {\text{chain}} = 0.80 ^ {10} \cdot 0.20 ^ {2} \approx 0.43$%，在评测集上直接归零。这一发现直接催生了后续移动端“协调技能边界与全身移动操作（Skill Chaining / Mobile Skill Coordination）”整条研究线。

## 失效边界与工程代价

1. **运动学吸附抓取牺牲了接触力闭环保真度**：为换取每秒数千至上万步的采样速度，Habitat 2.0 跳过了指腹摩擦锥、滑动掉落与抓取姿态力矩平衡求解。在仿真中只要手腕凑近 $15\text{ cm}$ 内就能“磁吸”端走碗碟，直接迁移真机时必须额外外接专门的六自由度抓取姿态检测与力控模块（如 Contact-GraspNet），否则在真实抓握阶段极易打滑脱手。
2. **CPU 多进程物理架构无法与 GPU 张量策略零拷贝直连**：Habitat-Sim 2.0 的 Bullet 动力学仍运行在多核 CPU 工作进程池中，每步需将物理状态与 GPU 渲染出的 $128 \times 128$ 深度图汇总喂给 PyTorch DD-PPO。虽然单节点 64 进程能跑到 2.5 万 SPS，但相比全链路驻留单卡显存的 GPU 原生刚体引擎（如 [Isaac Gym](/papers/isaac-gym/)、[Isaac Lab](/papers/isaac-lab/) 或 ManiSkill3），跨进程通信与内存带宽限制了它向单卡数千并行环境继续扩展。
3. **仅支持刚体与一维铰链，无流体柔体与动态人类**：Bullet 刚体管线无法模拟擦桌子、倒水或叠衣服（这正是 [BEHAVIOR-1K](/papers/behavior-1k/) 转向 PhysX 5 多物理场的动因）；同时整间公寓空无一人，机器人无需避让走动的家庭成员（后由续作 [Habitat 3.0](/papers/habitat-3/) 补齐）。
4. **手工精修 CAD 资产扩展成本高昂**：ReplicaCAD 的高质量无穿模铰接家具依赖美术师耗费数百工时手工拆件建模，底座户型仅源于单一公寓骨架，跨户型结构多样性远不及程序化生成的 [ProcTHOR](/papers/procthor/)。

## 技术谱系与导读关联

- **Habitat 三部曲演进轴**：[Habitat 1.0](/papers/habitat/)（2019，纯静态扫描网格高速视觉导航）$\to$ **Habitat 2.0**（2021，引入 ReplicaCAD 铰接家具 + Bullet 局部休眠物理，开启高速室内移动操作）$\to$ [Habitat 3.0](/papers/habitat-3/)（2024，引入 HSSD-200 合成场景库与 SMPL-X 人形化身，升级为人机共处协作）。
- **横向仿真器生态对照**：若关注细粒度跨拓扑铰接零件点云操作与接触抓取，对照基于 [SAPIEN](/papers/sapien/) 的 [ManiSkill](/papers/maniskill/)；若关注千项多物理场家务语义，对照 [BEHAVIOR-1K](/papers/behavior-1k/)；若追求纯 GPU 显存内百万级 SPS 控制训练，对照 [Isaac Lab](/papers/isaac-lab/) 与 [MuJoCo Playground](/papers/mujoco-playground/)。
- **导读衔接**：仿真吞吐账本、抽象抓取取舍与虚实迁移主线见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；长程强化学习信用分配与分层策略设计见 [Ch16：强化学习基础](../guide/ch16-rl-basics.md)；室内重排数据集对比见 [Ch21：数据集全景](../guide/ch21-datasets.md)。

## 原文信息

- **标题**：Habitat 2.0: Training Home Assistants to Rearrange their Habitat
- **作者**：Andrew Szot, Alexander Clegg, Eric Undersander, Erik Wijmans, Yili Zhao, John Turner, Noah Maestre, Mustafa Mukadam, Devendra Singh Chaplot, Oleksandr Maksymets, Aaron Gokaslan, Vladimir Vondrus, Sameer Dharur, Franziska Meier, Wojciech Galuba, Angel Chang, Zsolt Kira, Vladlen Koltun, Jitendra Malik, Manolis Savva, Dhruv Batra
- **发表会议**：NeurIPS 2021（Advances in Neural Information Processing Systems）
- **论文链接**：[arXiv:2106.14405](https://arxiv.org/abs/2106.14405)
- **项目主页**：[https://aihabitat.org](https://aihabitat.org)

```bibtex
@inproceedings{szot2021habitat2,
  title     = {Habitat 2.0: Training Home Assistants to Rearrange their Habitat},
  author    = {Szot, Andrew and Clegg, Alexander and Undersander, Eric and Wijmans, Erik and Zhao, Yili and Turner, John and Maestre, Noah and Mukadam, Mustafa and Chaplot, Devendra Singh and Maksymets, Oleksandr and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021},
  url       = {https://arxiv.org/abs/2106.14405}
}
```
