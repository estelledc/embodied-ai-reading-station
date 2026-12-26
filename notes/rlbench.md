---
title: "RLBench: The Robot Learning Benchmark & Learning Environment"
slug: rlbench
topic: dataset-eval
difficulty: ⭐⭐
status: deep-read
来源: papers/rlbench/paper.md
venue: RA-L
year: 2019
era: founder
num: 27
generated_at: 2026-06-25
---

# RLBench：面向视觉操作与少样本学习的百任务机器人基准与无限示范生成器

## 一句话总结（TL;DR）

RLBench 基于 CoppeliaSim（V-REP）与自研 PyRep 高速接口，在统一的 **7-DoF Franka Emika Panda + 多视角立体/腕部 RGB-D 视觉实验台**上构建了 **100 项手工设计的真实家务与装配任务**，通过“手工几何关键路点（Waypoints）+ OMPL 采样运动规划器”实现了**零边际成本的无限专家示范生成**，并以 `Task → Variation → Episode` 三层抽象与纯稀疏 $0/1$ 奖励奠定了三维关键帧视觉模仿学习（如 PerAct、RVT、3D Diffuser Actor）及少样本元操作评测的标准基座。

---

## 场景与核心痛点

2019 年前后，机器人视觉操作研究面临严重的“自命题自阅卷”危机：各实验室分别在自家 UR5、Sawyer 或 Baxter 桌面上定义三五个抓取任务，手工拼凑仅对本任务有效的距离塑形奖励（Shaped Reward），甚至预设机械臂开局就已经握着工具。

这种生态导致三大硬伤：
1. **缺少多视角视觉与长时程多阶段操作考场**：OpenAI Gym 与 DeepMind Control Suite 主打低维状态向量下的连续运动控制（<100 步）；同期 [Meta-World](/papers/meta-world/) 虽扩展至 50 个机械臂任务，但默认仍喂给策略 39 维特权物体真值坐标与稠密引导奖励，未覆盖从多相机原始像素/深度图到长时程多步操作（如“拉开洗碗机门 $\to$ 抽出托盘 $\to$ 取出餐盘”，长达 800–1,000 步）的真实视觉感知闭环。
2. **模仿学习专家轨迹采集成本高昂**：[RoboMimic](/papers/robomimic/) 等人类遥操路线每扩充一道新任务都需耗费大量人工工时，制约了百任务级模仿学习与元学习预训练的数据供给。
3. **任务与变体粒度定义混乱**：把“拿红苹果”与“拿绿香蕉”算作两个独立任务还是同一任务的不同实例，直接改变了同族泛化与跨任务少样本迁移的评测分母。

![RLBench 基于 CoppeliaSim 与 PyRep 的统一多相机桌面环境、百任务视觉多样性与接口栈](../papers/rlbench/images/img_000.jpg)

---

## 方法拆解

### 1. 统一传感器—动作空间契约与 8 种控制模式解耦

RLBench 将全部 100 项任务锁定在同一张物理桌面与同一台开局空手归位的 **7-DoF Franka Emika Panda** 机械臂上（支持一行配置替换为其他机械臂 URDF 以开展跨本体 Sim-to-Real 研究），并在三盏定向光源（或开启纹理/光照/相机位姿域随机化）下提供全模态同步观测字典 $o _ t$：
- **多视角多通道视觉**：架设头顶过肩立体双目相机（提供全局场景与双目视差深度）与腕部单目眼在手上相机（Eye-in-Hand，提供末端接触近场细节与部分可观测视角；后续社区常扩展为左肩、右肩、前视与腕部 4 路标定相机），每路同步输出 **RGB 彩图、米制深度图（Depth）与像素级实例分割掩码（Segmentation Mask）**，附带精确相机内外参 $(K _ c, T _ {W, c})$。
- **本体感知向量（Proprioception）**：关节角 $\mathbf{q} _ t \in \mathbb{R}^7$、关节角速度 $\dot{\mathbf{q}} _ t \in \mathbb{R}^7$、关节力矩 $\boldsymbol{\tau} _ t \in \mathbb{R}^7$、末端三维位置与四元数姿态 $\mathbf{p} _ {\text{ee}} \in \mathbb{R}^7$ 以及平行夹爪开合状态 $g _ t \in \lbrace 0, 1 \rbrace$。
- **8 种可切换动作空间（`ActionMode`）**：底层控制层提供**绝对/增量关节位置、绝对/增量关节角速度、绝对/增量关节力矩**（6 种，面向连续控制 RL）；高层规划层提供**绝对末端位姿与增量末端位姿**（2 种，面向视觉模仿学习与关键帧 VLA）。
- **纯稀疏奖励硬约束**：全任务不设任何人工距离塑形项，仅当全部几何/传感器成功条件满足的终止步给 $r _ T = +1$，其余所有中间步恒为 $r _ t = 0$。

### 2. `Task → Variation → Episode` 三层任务拓扑与评测切分

为彻底理清泛化层次，RLBench 将任意任务形式化为变体集合 $\mathcal{T} = \lbrace \nu _ 1, \dots, \nu _ M \rbrace$（见下图）：

![RLBench 任务三层抽象结构（Task / Variation / Episode）与自然语言变体描述绑定示意](../papers/rlbench/images/img_004.jpg)

```text
Task 𝒯 (操作技能族, 如 StackBlocks / TakeLidOffSaucepan, 共 100 类)
  └── Variation ν_m ∈ 𝒯 (语义/属性子配置: 如“叠 3 块红积木” vs “叠 4 块蓝积木”, 绑定语言指令列表 L_m)
        └── Episode τ ~ ν_m (连续几何随机化实例: 桌面物体初始 SE(2)/SE(3) 位姿无碰撞随机采样)
              └── Trajectory τ = [(o_1, a_1), (o_2, a_2), ..., (o_T, a_T)]
```

这套三层结构用同一套题库无缝支撑四档难度递增的泛化协议：
1. **单变体位姿泛化**：固定 $( \mathcal{T} _ i, \nu _ m )$，测试新采样初始位姿 $\tau \sim \nu _ m$；
2. **同任务跨属性与语言条件泛化**：在同一 $\mathcal{T} _ i$ 内用部分变体训练，测试未见颜色/数量/目标组合 $\nu _ {\text{unseen}}$；
3. **百任务联合多任务学习**：在全部 100 个 $\mathcal{T} _ {1:100}$ 上训练单一视觉-语言策略（如后续 PerAct 标准 18 任务子集）；
4. **严格少样本跨任务元挑战（Few-Shot Challenge v1.0）**：留出 $10\%$（10 个未见 Task）作为 `meta-test`、其余 90 个作为 `meta-train`；测试期仅给定未见任务的 $K \in \lbrace 1, 5, 20 \rbrace$ 条专家观测轨迹，严禁泄露测试任务奖励函数、动力学模型或整数 Task-ID。

### 3. 基于附着路点与 OMPL 规划器的无限示范生成机制

为什么 RLBench 能免费生成无限条无碰撞示范轨迹？作者将每道新任务的开发拆解为 **CoppeliaSim 场景文件（`.ttm`）**与 **Python 判定脚本（约 30 行）**两部分：
- **物体相对附着关键路点（Object-Relative Waypoints）**：任务设计者在 3D 界面中相对于待操作物体局部坐标系放置少量离散关键帧序列 $\lbrace T _ {O, w _ 1}, \dots, T _ {O, w _ K} \rbrace \subset SE(3)$（例如针对“揭开锅盖”：`w_1` 悬停于锅盖把手上空 $10\text{ cm}$ $\to$ `w_2` 垂直下降对准把手并闭合夹爪 $\to$ `w_3` 垂直抬升至接近传感器触发区）。
- **实时坐标变换与 OMPL 路径求解**：当新回合随机摆放锅的世界位姿 $T _ {W, O}$ 后，第 $k$ 个路点的世界目标位姿自动随动更新为 $T _ {W, w _ k} = T _ {W, O}\, T _ {O, w _ k}$。系统先求逆运动学得到目标关节角 $\mathbf{q} _ {w _ k} \in \mathbb{R}^7$，再调用 **OMPL（Open Motion Planning Library，如 RRT-Connect）**（或在直线段采用笛卡尔雅可比线性路径插值）在无碰撞自由配置空间 $\mathcal{C} _ {\text{free}} \subset \mathbb{R}^7$ 中搜索连接 $\mathbf{q} _ {w _ {k-1}} \to \mathbf{q} _ {w _ k}$ 的连续关节轨迹，由底层控制器闭环跟踪录制完整多模态帧序列。
- **模块化布尔成功条件校验**：通过组合 `GraspedCondition(gripper, lid) ∧ DetectedCondition(lid, proximity_sensor)` 等原子谓词自动判定成败；新任务合入仓库前须通过自动化校验器连续多次采样验证规划成功率。

### 4. 高频连续轨迹 vs 关键帧（Keyframe）压缩账本算例

RLBench 生成的规划器轨迹天然具有鲜明的分段平滑几何结构，这直接启发了后续三维视觉操作领域最重要的**下一最佳关键帧（Next-Best-Pose / Keyframe Extraction，如 C2F-ARM、PerAct、RVT）**范式：
- **连续步行为克隆困境**：以长程任务 `Empty Dishwasher` 为例，单条轨迹长达 $T \approx 900$ 个控制步（中短任务亦达 $150\sim 500$ 步）。若直接以高频增量步训练单步行为克隆，在复合误差 $\mathcal{O}(T^2 \epsilon)$ 放大与纯稀疏奖励下极易在中途漂移抓空。
- **速度零点与夹爪跳变关键帧提取手算**：扫描示范轨迹，仅保留满足**关节角速度趋零（路点折返停顿点 $\lVert \dot{\mathbf{q}} _ t \rVert _ 2 < \delta _ v$）或夹爪开合状态翻转（$g _ t \neq g _ {t-1}$）**的关键帧时刻 $t _ 1, \dots, t _ K$。一条 $T = 400$ 步的“开抽屉放物品”轨迹通常仅提取出 **$K = 5\sim 8$ 个关键末端位姿**！有效决策序列步长被直接压缩 **$50 \sim 80$ 倍**，神经网络只需在三维体素/多视角点云上预测下一个关键末端 6-DoF 位姿，中间过渡交还给运动规划器或线性插值执行，一举攻克了 RLBench 的长时程稀疏奖励难题。

---

## 关键实验与基准规格对标

RLBench 原文作为纯基础设施与评测协议论文，核心实验聚焦于跨 75+ 代表性任务的规划器轨迹长度分布统计与同类基准规格对比（原文 Table I & Fig. 7）：

| 对比维度 | OpenAI Gym (Robotics) | RoboTurk | [Meta-World](/papers/meta-world/) | **RLBench（本文）** |
|---|---:|---:|---:|---|
| **独立操作任务数** | <10 | 3 | 50 | **100（带数百语义变体）** |
| **专家示范来源与上限** | 无内置示范 | 人类众包（数百条/题） | 无内置示范 | **OMPL 规划器在线合成（$\infty$ 无限量）** |
| **默认观测模态** | 低维真值状态 | RGB + 本体 | 39 维特权状态 | **双目/腕部 RGB + 深度 + 分割 + 力矩/本体** |
| **可选动作空间种类** | 1 种 | 1 种 | 1 种（4D 末端位移） | **8 种（关节位/速/力矩 + 末端绝对/增量）** |
| **单回合典型步长跨度** | $50\sim 100$ 步 | $200\sim 400$ 步 | $\le 500$ 步 | **$100$ 步（触碰）至 $1{,}000$ 步（清空洗碗机）** |
| **默认奖励结构** | 稀疏 / 稠密双版 | — | $[0, 10]$ 稠密塑形 | **严格稀疏（完成 $+1$，其余 $0$）** |

---

## 失效边界与工程代价

1. **开环运动规划器示范缺乏力觉试探与闭环纠偏分布**：OMPL 依赖仿真器内部上帝视角无误差几何网格做无碰撞直线/采样连接，产出的轨迹“过于完美且机械”，不包含人类在拧紧瓶盖、盲摸插孔或抓滑后微调重抓的触觉闭环纠错行为（[RoboMimic](/papers/robomimic/) 后续专门对比证实了机器合成轨迹与熟练人类遥操轨迹在分布特性上的本质差异）。
2. **关键帧方法对 OMPL 规划假设的反向过拟合**：由于 RLBench 的物体在抓持前大多静止、示范本身就由路点拼成，导致“预测稀疏关键帧 + 调运动规划器”的方法在 RLBench 上刷出极高分数，但一旦迁移到需要连续力控擦拭、动态接球或推挤非刚性杂物的真实连续动力学任务时便失去适用前提。
3. **CoppeliaSim 单进程 CPU 物理吞吐瓶颈**：相比 [Isaac Gym](/papers/isaac-gym/) 或 [ManiSkill](/papers/maniskill/) 后续的 GPU 万级并行物理引擎，基于 CoppeliaSim（Bullet/ODE 后端）的 RLBench 单实例运行速率仅数十至百余 FPS，在大规模在线强化学习采样时吞吐受限，因此社区绝大多数工作将其作为离线视觉模仿学习（10–100 条预采示范/任务）基准使用。

---

## 技术谱系与导读关联

- **同代三维仿真坐标**：与主打特权状态多任务 RL 的 [Meta-World](/papers/meta-world/)、主打 MuJoCo 控制器模块化与人类 SpaceMouse 遥操的 [robosuite](/papers/robosuite/)、以及主打 2,346 件零件级可动家具跨实例泛化的 [SAPIEN](/papers/sapien/) 共同构成第一代四大桌面操作仿真基石。
- **直接支撑的视觉 3D 策略与泛化基准**：孵化了 PerAct、RVT / RVT-2、Act3D、3D Diffuser Actor 等整条三维体素/点云关键帧操作路线，并被 [GEMBench](/papers/gembench/) 进一步拓展为 L1–L4 四级组合泛化评测基准。
- **本站导读衔接**：对应 [Ch21: 数据集与评测基准全景](../guide/ch21-datasets.md) §21.4.2 视觉与百任务基准专节。

---

## 原文信息

- **论文标题**：RLBench: The Robot Learning Benchmark & Learning Environment
- **作者与团队**：Stephen James, Zicong Ma, David Rovick Arrojo, Andrew J. Davison（Imperial College London, Dyson Robotics Lab）
- **发表期刊**：IEEE Robotics and Automation Letters (RA-L) with ICRA Presentation, 2020（arXiv 首发 2019-09, arXiv:1909.12271）
- **项目与代码**：https://sites.google.com/view/rlbench / https://github.com/stepjam/RLBench
