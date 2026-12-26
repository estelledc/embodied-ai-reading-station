---
title: "3D Generation for Embodied AI and Robotic Simulation: A Survey"
slug: embodied-3d-generation-survey
topic: sim
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2604.26509"
venue: arXiv
year: 2026
era: frontier
num: 186
generated_at: 2026-07-15
---

# 3D Generation for Embodied AI：从静态视觉网格迈向可交互仿真资产与世界生成

## 一句话总结（TL;DR）

本综述（arXiv:2604.26509）按资产生成器（Data Generator）、交互仿真环境（Simulation Environments）与虚实桥梁（Sim2Real Bridge）三大角色重构具身三维生成体系，系统拆解从纯视觉网格/3DGS 跨越到物理可交互资产（Sim-Ready）的四道几何与物理硬门槛。

## 场景与核心痛点

以 [Isaac Lab](/papers/isaac-lab/)、[MuJoCo Playground](/papers/mujoco-playground/)、[Habitat 3.0](/papers/habitat-3/) 为代表的现代 GPU 仿真器已经能在一秒钟内并行推演数万至上百万个物理时间步，但机器人策略的泛化上限很快撞上了**上游三维可交互资产的供给瓶颈**。像 [Habitat 2.0](/papers/habitat-2/) 的 ReplicaCAD 或 [BEHAVIOR-1K](/papers/behavior-1k/) 那样靠三维美术师手工拆分柜门、绑定旋转轴、调整碰撞凸包，不仅单件带关节资产耗费数小时人工，总规模也长期卡在百级至千级模型。

与此同时，计算机视觉与图形学领域的文生 3D / 图生 3D（如 DreamFusion、LRM、Trellis 及 3D Gaussian Splatting）虽能在几秒内生成照片级外观模型，一旦直接导入 PhysX 5、MuJoCo 或 [SAPIEN](/papers/sapien/) 训练机械臂，就会连环触发四类致命故障：

1. **非流形破洞与单一凸包封死凹腔**：扩散模型提取的三角网格常含自交面、法向翻转与内部碎面，物理引擎无法在其上计算稳定的有符号距离场（SDF）；若直接调用默认全局凸包（Convex Hull），马克杯的杯口凹槽、把手的穿指孔洞与抽屉的收纳内腔会被一层隐形塑料膜彻底封死，夹爪根本伸不进去。
2. **缺失质量、惯量张量与摩擦系数**：视觉生成模型只输出颜色贴图与几何顶点，不含密度 $\rho$、质心偏移 $\mathbf{c}$、正定转动惯量矩阵 $\mathbf{I}$ 以及静/动摩擦系数 $\mu$；默认赋予单位质量会让空塑料瓶重如铁块，或因主惯量违背三角不等式在高速碰撞步引发求解器数值爆炸。
3. **整块冻结死网格无运动学关节树**：生成的微波炉或双门橱柜只是单块连通表面，门板与柜体焊死在一起，既没有部件级分割，也导不出带旋转/平移轴向与限位的 URDF、MJCF 或 OpenUSD 关节拓扑。
4. **房间级布局穿模悬空与导航死锁**：纯视觉室内生成只优化渲染美观度（FID / CLIP 分数），常把餐椅腿嵌入桌腿内部（$t = 0$ 刚体解算即被巨大排斥冲量弹飞），或者把过道宽度缩窄至小于移动底盘半径，导致导航与抓取任务在几何上无解。

本综述正是围绕**“如何把以人眼观看为目标的 Visual-Ready 3D 生成，改造成以物理引擎执行与真机策略迁移为目标的 Sim-Ready 3D 生成”**建立全领域技术坐标系。

## 方法拆解

综述摒弃了传统按骨干网络（NeRF / 3DGS / Diffusion）切分的视觉综述视角，按生成内容在具身训练闭环中承担的功能，将 2023–2026 年的技术演进划分为**三大角色（Three-Role Taxonomy）**，并归纳出贯穿其中的**四道 Sim-Ready 物理化硬门槛**。整体技术栈如下：

```text
[多模态输入: 文本指令 / 单目或多视角 RGB-D / 真实场景扫描点云 / 任务描述]
        │
        ▼
┌────────────── 角色 1：Data Generator（单体可交互 Sim-Ready 资产生成） ──────────────┐
│ • 几何与碰撞层：部件级 3D 分割 → 水密流形修复 → CoACD 近似凸分解碰撞簇 {C_1..C_K}     │
│ • 物理材质层：VLM 常识先验 / 视频动力学反演 → 密度 ρ、质心 c、惯量张量 I、摩擦 μ、杨氏模量│
│ • 运动学拓扑层：铰链/滑轨关节图识别 → 导出带轴向 u 与限位 [q_min, q_max] 的 URDF/MJCF/USD│
└──────────────┬──────────────────────────────────────────────────────────────────────┘
               │ 可交互刚体 / 铰接物体 / 柔性体资产库
               ▼
┌────────────── 角色 2：Simulation Environments（任务导向交互场景合成） ──────────────┐
│ • 结构感知户型与场景图 → 语义功能摆放 → 零穿透 SDF 校验 + 重力静力平衡 + NavMesh 可达性 │
│ • Agentic 闭环世界引擎（如 SAGE / EmbodiedGen V2）：仿真器在环物理裁判迭代修正违规布局 │
└──────────────┬──────────────────────────────────────────────────────────────────────┘
               │ 可直接加载进 Isaac Sim / MuJoCo / SAPIEN 的任务竞技场
               ▼
┌────────────── 角色 3：Sim2Real Bridge（虚实双向对齐与轨迹增广） ────────────────────┐
│ • Real-to-Sim 数字孪生/数字表亲重建 + 生成式外观/物理域随机化 + 合成专家轨迹（RoboTwin）│
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### 1. 三大角色功能定位

- **角色一：资产生成器（Data Generator）**——解决“单个物体能不能被机械臂合法交互”。细分为四条技术支路：(1) **铰接物体生成**（如 URDFormer、Articulate-Anything、CAGE、Singapo），从图像或文本直接恢复部件网格与铰链/滑轨连接关系；(2) **物理接地的刚体生成**，联合预测几何外形与内部非均匀质量分布、表面摩擦材质；(3) **可变形物体生成**（如 PhysDreamer 等），为布料、绳索、弹性海绵赋予连续介质本构参数以支持软体仿真；(4) **端到端 Sim-Ready 流水线**（如 EmbodiedGen、PhysX-Omni），一键导出物理引擎原生可读的 URDF / MJCF / OpenUSD 资产包。
- **角色二：交互仿真环境（Simulation Environments）**——解决“整间屋子能不能支撑长程导航与移动操作”。从早期的规则程序化生成（如 [ProcTHOR](/papers/procthor/)），演进到结构感知与布局图可控生成（如 Holodeck、PhyScene、3D-GRAND），再升级为 **Agentic 3D 世界引擎**（如 SAGE、EmbodiedGen V2）：由 VLM/LLM 编写场景布局代码，立刻送入物理引擎做重力跌落测试、导航网格（NavMesh）连通性搜索与机械臂逆运动学（IK）可达性检验，发现穿模或死角后自动把物理报错反馈给智能体迭代重摆。
- **角色三：虚实迁移桥梁（Sim2Real Bridge）**——解决“生成世界里训出的策略能不能零样本上真机”。涵盖三条路径：(1) **Real-to-Sim 数字孪生与数字表亲（Digital Twin / Digital Cousins）**，将手机或深度相机拍到的真实桌面还原为带关节与摩擦参数的仿真副本；(2) **生成式几何与动力学增广**，围绕真实任务目标批量生成拓扑相似但尺寸、把手位置、光照纹理各异的变体资产；(3) **合成交互示范轨迹**（如 RoboTwin、[GenSim](/papers/gensim/)），在生成场景中利用特权物理状态与运动规划自动合成成千上万条无碰撞专家轨迹，喂给视觉-语言-动作（VLA）或扩散策略预训练。

### 2. 迈向 Sim-Ready 的四大硬门槛与核心约束公式

要让一团三维表面网格在物理求解器中不穿模、不炸飞、能开关，必须依次闯过四道数学与工程关卡：

#### 门槛一：水密流形修复与碰撞近似凸分解（CoACD）
刚体引擎的窄相碰撞检测（GJK / EPA 算法）仅对**凸多面体**具备微秒级解析效率与数值稳定性。对于带凹腔的操作对象，必须将水密流形网格 $\mathcal{M}$ 切分为一组近似凸部件的并集 $\mathcal{C} = \lbrace C _ {1}, C _ {2}, \dots, C _ {K} \rbrace$。当前主流管线普遍采用 **CoACD（Collision-Aware Approximate Convex Decomposition）**，通过度量每个子块表面 $\partial C _ {k}$ 与其自身凸包表面 $\partial \text{CH}(C _ {k})$ 之间的最大豪斯多夫/有向凹陷距离（Concavity），递归寻找最优切割平面直至所有子块满足凹度上限 $\tau _ {c}$：

$$\text{Concavity}(C _ {k}) = \max _ {\mathbf{x} \in \partial C _ {k}} d(\mathbf{x}, \partial \text{CH}(C _ {k})) \le \tau _ {c}$$

$\tau _ {c}$ 越小，杯口内壁与把手孔洞保留越精准，但凸块总数 $K$ 越多，窄相碰撞对的开销随之增长。

#### 门槛二：物理材质辨识与正定转动惯量约束
给定部件三维占据体积 $\Omega$ 及辨识出的空间密度场 $\rho(\mathbf{x}) > 0$（由 VLM 材质分类查材料力学表，或由触觉/视频受迫振动反演），其总质量 $m$、质心 $\mathbf{c}$ 及相对于质心的 $3 \times 3$ 转动惯量张量 $\mathbf{I}$ 必须由体积分一致导出，而非随意填独立随机数：

$$m = \int _ {\Omega} \rho(\mathbf{x}) \, \mathrm{d}V, \quad \mathbf{I} = \int _ {\Omega} \rho(\mathbf{x}) \left( \lVert \mathbf{r} \rVert _ {2} ^ {2} \mathbf{E} _ {3} - \mathbf{r} \mathbf{r} ^ {\top} \right) \mathrm{d}V$$

式中 $\mathbf{r} = \mathbf{x} - \mathbf{c}$ 为微元相对质心的位移向量，$\mathbf{E} _ {3}$ 为三阶单位矩阵。写入 URDF `<inertial>` 或 MJCF `<geom>` 前，主转动惯量 $(I _ {1}, I _ {2}, I _ {3})$ 必须严格满足正定性与刚体三角不等式 $I _ {1} + I _ {2} \ge I _ {3}$，同时配齐静/动摩擦系数 $\mu _ {s} \ge \mu _ {d} > 0$ 与接触恢复系数 $e \in [0, 1]$，否则 Featherstone 关节空间质量矩阵求逆会直接产生 NaN 发散。

#### 门槛三：运动学关节树拓扑恢复（URDF / MJCF / OpenUSD）
对于铰接家具或工具，生成器需将静态部件集恢复为有向无环运动学树 $\mathcal{G} = (\mathcal{V}, \mathcal{E})$。每条有向边 $e = (p \to c)$ 连接父连杆 $p$ 与子连杆 $c$，需要显式预测关节类型（旋转铰链 `revolute` 或平移滑轨 `prismatic`）、单位轴向向量 $\hat{\mathbf{u}} \in \mathbb{R} ^ {3}$（$\lVert \hat{\mathbf{u}} \rVert _ {2} = 1$）、轴心锚点 $\mathbf{o} \in \mathbb{R} ^ {3}$、行程上下限 $[q _ {\min}, q _ {\max}]$ 以及关节阻尼 $b$。当关节广义坐标取 $q \in [q _ {\min}, q _ {\max}]$ 时，子连杆上任一点 $\mathbf{p} _ {c}$ 变换到父连杆坐标系的刚体运动学约束为：

$$\mathbf{p} _ {p}(q) = \mathbf{o} + \mathbf{R}(\hat{\mathbf{u}}, \alpha _ {\text{rev}} q)(\mathbf{p} _ {c} - \mathbf{o}) + \alpha _ {\text{pris}} q \hat{\mathbf{u}}$$

其中旋转门取 $(\alpha _ {\text{rev}}, \alpha _ {\text{pris}}) = (1, 0)$，$\mathbf{R}(\hat{\mathbf{u}}, q) \in SO(3)$ 为绕轴 $\hat{\mathbf{u}}$ 旋转角 $q$ 的罗德里格斯旋转矩阵；抽屉滑轨取 $(\alpha _ {\text{rev}}, \alpha _ {\text{pris}}) = (0, 1)$（此时旋转矩阵退化为 $\mathbf{E} _ {3}$）。一旦轴向 $\hat{\mathbf{u}}$ 偏斜 $5 ^ {\circ}$，抽屉拉出时侧壁就会与柜框碰撞凸包死死卡住。

#### 门槛四：房间级场景布局的零穿透、静力支撑与可达性优化
将 $N$ 件资产位姿 $\lbrace \mathbf{T} _ {i} \rbrace _ {i=1} ^ {N}$ 摆入房间时，物理感知的场景生成器（如 PhyScene 与 Agentic 世界引擎）在语义对齐目标之外，必须联合最小化刚体间有符号距离穿透惩罚与支撑面悬空高度差：

$$\mathcal{L} _ {\text{phys}} = \sum _ {i=1} ^ {N} \sum _ {j=i+1} ^ {N} \max\left(0, -\text{SDF}(C _ {i}(\mathbf{T} _ {i}), C _ {j}(\mathbf{T} _ {j}))\right) + \lambda _ {\text{sup}} \sum _ {i=1} ^ {N} \left( z _ {i} ^ {\text{bottom}} - z _ {\text{support}}(i) \right) ^ {2}$$

并在导出前执行两轮硬门禁校验：(1) 在无控重力下空跑 $1\text{ s}$ 物理仿真，核验所有物体线速度 $\lVert \mathbf{v} _ {i} \rVert _ {2} < \epsilon _ {v}$（零弹飞、零倾倒）；(2) 在地面投影构建膨胀半径为机器人底盘半径 $r _ {\text{base}}$ 的导航网格，确认起点到所有目标交互点存在无碰撞路径且目标门扇开启扫掠扇区内无障碍物阻挡。

### 3. 最小手算账本：单目生成陶瓷马克杯的 Sim-Ready 转化核算

拿图生 3D 模型输出的一只带柄陶瓷马克杯为例，具体几何尺寸为：杯身外半径 $R = 0.040\text{ m}$、内半径 $r = 0.035\text{ m}$、总高 $h = 0.100\text{ m}$、杯底厚 $d = 0.005\text{ m}$，侧壁把手圆环内孔净宽 $0.030\text{ m}$。我们逐项核对不做物理化与做 Sim-Ready 处理的定量差异：

1. **碰撞凸分解账本**：
   - 若直接用**单一凸包**包裹整只杯子：杯口顶部被平面封死，杯底内表面点到凸包顶面的凹陷距离高达 $\text{Concavity} = h - d = 0.095\text{ m}$，把手穿孔处凹陷距离也达 $0.015\text{ m}$——机器人既无法把茶匙放进杯内，手指也穿不过把手。
   - 若运行 **CoACD** 并设凹度阈值 $\tau _ {c} = 0.004\text{ m}$：杯底被切为 $1$ 个圆盘凸块，环形杯壁沿圆周切分为 $12$ 个梯形棱柱凸块，弯曲把手切分为 $5$ 个小凸块，总计 $K = 18$ 个凸多面体，所有子块凹陷误差均小于 $4\text{ mm}$。既完整打通了杯腔与把手孔，又把每次碰撞检测控制在 $18$ 次轻量凸包查询之内。
2. **质量与握持摩擦力账本**：
   - 若偷懒按外包围圆柱实心体积乘以默认水密度（$1000\text{ kg/m} ^ {3}$）赋质量，或直接填默认单位质量 $m _ {\text{bad}} = 1.00\text{ kg}$；
   - 按真实薄壳体积与陶瓷材质密度 $\rho = 2400\text{ kg/m} ^ {3}$ 积分：侧壁体积 $V _ {\text{wall}} = \pi (0.040 ^ {2} - 0.035 ^ {2}) \cdot 0.095 \approx 1.119 \times 10 ^ {-4}\text{ m} ^ {3}$，杯底体积 $V _ {\text{base}} = \pi \cdot 0.040 ^ {2} \cdot 0.005 \approx 0.251 \times 10 ^ {-4}\text{ m} ^ {3}$，加上把手约 $0.130 \times 10 ^ {-4}\text{ m} ^ {3}$，总实心体积 $V \approx 1.50 \times 10 ^ {-4}\text{ m} ^ {3}$，真实质量为 $m = 2400 \cdot 1.50 \times 10 ^ {-4} = 0.36\text{ kg}$。
   - 假设橡胶指腹与釉面陶瓷静摩擦系数 $\mu _ {s} = 0.50$，重力加速度 $g = 9.8\text{ m/s} ^ {2}$，双指对捏悬停所需的最小单侧法向夹持力为 $F _ {n} \ge \frac{m g}{2 \mu _ {s}} = \frac{0.36 \cdot 9.8}{2 \cdot 0.50} \approx 3.53\text{ N}$；而错误赋予 $1.00\text{ kg}$ 会要求 $9.80\text{ N}$ 夹持力（虚高 **2.78 倍**），直接诱导策略在真机上用力过猛捏碎薄壁纸杯或触发灵巧手电机堵转保护。

## 关键实验与消融

由于本文为体系化领域综述，其核心实证贡献在于对 2023–2026 年跨图形学与机器人学代表性方法的结构化能力矩阵对比，以及评测基准从“视觉打分”向“仿真可执行打分”的范式迁移。

### 1. 三大角色代表方法与 Sim-Ready 能力对比矩阵（据 `arXiv:2604.26509` 分类归纳）

| 角色分类 | 代表性工作 / 框架 | 输入模态 | 导出格式 | 碰撞与物理属性支持 | 关节与任务级闭环验证 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **传统视觉 3D 生成（对照基线）** | DreamFusion / LRM / Trellis / 原始 3DGS | 文本或单图 | 开放 Mesh / 高斯椭球 | 无碰撞分解、无质量摩擦 | 无关节拓扑，不可直接进物理引擎交互 |
| **角色 1：Data Generator（铰接与物理资产）** | URDFormer / Articulate-Anything / Singapo | 单图、点云或文本 | **URDF / MJCF** | 部件级碰撞凸包，基础关节阻尼 | 恢复旋转/平移轴向与行程限位，支持开关操作 |
| **角色 1：Data Generator（全栈端到端管线）** | **EmbodiedGen / PhysX-Omni / PhysDreamer** | 文本、单图或视频 | **URDF / OpenUSD / 软体场** | CoACD 水密分解 + VLM 密度/摩擦/弹性模量辨识 | 刚体、铰接体与可变形体一站式导入仿真器 |
| **角色 2：Simulation Environments（场景合成）** | [ProcTHOR](/papers/procthor/) / Holodeck / PhyScene / 3D-GRAND | 户型规则、语言或场景图 | AI2-THOR / USD 场景 | 穿透惩罚优化、重力支撑约束 | 保证房间连通性，但早期方法缺乏在环策略修正 |
| **角色 2：Agentic 世界引擎** | **SAGE / EmbodiedGen V2** | 自然语言任务指令 | **Isaac Sim / SAPIEN 完整任务场** | 物理引擎在环跌落与碰撞自检 | VLM 裁判闭环修复穿模死锁，自动配齐奖励与初态 |
| **角色 3：Sim2Real Bridge（虚实迁移）** | RialTo / Digital Cousins / RoboTwin / [GenSim](/papers/gensim/) | 真机 RGB-D 扫描或示范 | 对齐的数字孪生/表亲 + 合成轨迹 | 系统辨识校准摩擦/关节参数 + 域随机化 | 直接产出专家轨迹并在真机机械臂验证零样本成功率 |

### 2. 传统图形学指标与具身 Sim-Ready 评测体系对比

综述特别指出，评估瓶颈（Fragmented Evaluation）是当前最大痛点之一——视觉分数高的生成模型在物理引擎中常常表现垫底，两套指标体系存在显著解耦：

| 评测层级 | 传统视觉/图形学指标 | 具身 Sim-Ready 硬核指标 | 失配典型反例 |
| :--- | :--- | :--- | :--- |
| **几何与碰撞层** | Chamfer Distance（CD）、F-Score | 水密流形合格率、**CoACD 凹腔保留误差**、单步碰撞检测耗时 | 杯口覆盖一层薄三角面，CD 误差极小，但内部凹腔完全不可放入物体 |
| **运动学结构层** | 部件分割 IoU | **关节类型准确率、转轴角度误差（deg）、轴心偏移（cm）**、无自锁开合率 | 柜门视觉分割 IoU 达 0.92，但转轴偏入柜体内部 $3\text{ cm}$，开门 $10 ^ {\circ}$ 即卡死 |
| **动力学稳定性层** | 无对应指标 | **无控重力静置稳定率**（零弹飞/零穿透）、质量与摩擦辨识相对误差 | 渲染极其逼真，但初态桌腿微穿模 $8\text{ mm}$，PhysX 首帧释放即把桌面餐具炸飞 |
| **任务与真机迁移层** | CLIP Score、渲染 FID | **NavMesh 连通率、机械臂 IK 可达率、下游策略真机零样本成功率** | 客厅审美 FID 极佳，但茶几紧贴沙发留缝 $20\text{ cm}$，移动底盘根本进不去 |

## 失效边界与工程代价

1. **纯视觉物理参数辨识存在本质病态性（Ill-Posed Ambiguity）**：单凭一张静态 RGB 图片让 VLM 猜测质量与摩擦系数，无法区分“空心塑料道具哑铃”与“实心铸铁哑铃”，也看不出老旧抽屉滑轨内部的生锈阻尼。缺乏真实机械臂轻推试探（Interactive Probing）或触觉力反馈校准时，生成物理参数只能提供宽泛的域随机化先验，做不到高精度数字孪生。
2. **细粒度凸分解与大规模 GPU 并行吞吐正面冲突**：为保住精细卡扣、钥匙孔或螺母凹槽，若将 CoACD 阈值压低至 $\tau _ {c} = 0.001\text{ m}$，单件资产会碎裂成 $K > 150$ 个凸包。当在 [Isaac Lab](/papers/isaac-lab/) 或 [MuJoCo Playground](/papers/mujoco-playground/) 中同时复制 $N _ {\text{env}} = 4096$ 个并行环境时，数百万个凸包对会直接撑爆 GPU 接触缓冲区（Contact Buffer），使仿真吞吐从数十万 SPS 暴跌一个数量级以上。
3. **3DGS 渲染外壳与底层代理碰撞网格的几何错位**：近年流行的 Real-to-Sim 方案常用 3D Gaussian Splatting 做照片级第一视角渲染，底层叠加粗糙的三角碰撞代理网格。高斯椭球边缘的模糊不透明度常与硬碰撞表面产生 $3\text{ mm}$ 至 $10\text{ mm}$ 的“幽灵偏差”——相机画面里夹爪已经贴紧杯壁，物理引擎里却还差 $5\text{ mm}$ 抓了个空，严重误导高精度视觉闭环策略。
4. **多物理场软体、流体与长时破坏性交互依然匮乏**：现有自动导出 URDF / MJCF 的生成流水线 90% 以上局限于刚体与一维铰链树；对于切碎蔬菜、揉面团、折叠湿毛巾等拓扑结构动态改变或涉及弹塑性本构关系的资产，自动生成与高吞吐仿真仍处于早期探索阶段。

## 技术谱系与导读关联

- **下游承接仿真平台**：本综述梳理的 Sim-Ready 资产最终都要注入物理仿真引擎运行——大规模刚体/多模态 GPU 训练底座见 [Isaac Lab](/papers/isaac-lab/)、[Isaac Gym](/papers/isaac-gym/) 与 [MuJoCo Playground](/papers/mujoco-playground/)；铰接零件基准见 [SAPIEN](/papers/sapien/) 与 [ManiSkill](/papers/maniskill/)；室内移动操作与人机共处平台见 [Habitat 2.0](/papers/habitat-2/)、[Habitat 3.0](/papers/habitat-3/) 与 [BEHAVIOR-1K](/papers/behavior-1k/)。
- **同源环境与任务生成工作**：程序化户型合成的奠基作见 [ProcTHOR](/papers/procthor/)，面向大型厨房场景与生成式资产的基准见 [RoboCasa](/papers/robocasa/)，由大模型自动编写仿真任务与代码的工作见 [GenSim](/papers/gensim/)。
- **与视频世界模型的分工互补**：显式三维物理生成（输出 URDF + 进刚体引擎）与隐式像素/潜空间视频世界模型（如 [UniSim](/papers/unisim/)、[Cosmos World Foundation Model](/papers/cosmos-world-foundation/)）构成两条平行路线：前者接触力学严密、无长程几何幻觉但难建复杂软体，后者视觉表征通用但易违背刚体物理守恒，二者融合（用显式 3D 物理校验世界模型或用世界模型补全材质外观）正是前沿演进方向。
- **导读衔接**：虚实迁移与域随机化系统方法论见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；仿真与真机数据集对比见 [Ch21：数据集全景](../guide/ch21-datasets.md)；按任务选仿真资产工具链参考 [Ch22：任务指南](../guide/ch22-task-guide.md)。

## 原文信息

- **标题**：3D Generation for Embodied AI and Robotic Simulation: A Survey
- **作者**：Tianwei Ye, Yifan Mao, Minwen Liao, Jian Liu, Chunchao Guo, Dazhao Du, Quanxin Shou, Fangqi Zhu, Song Guo
- **发表渠道**：arXiv 预印本（2026）
- **论文链接**：[arXiv:2604.26509](https://arxiv.org/abs/2604.26509)
- **项目主页**：[https://3dgen4robot.github.io](https://3dgen4robot.github.io)

```bibtex
@article{ye2026generationembodied,
  title   = {3D Generation for Embodied AI and Robotic Simulation: A Survey},
  author  = {Ye, Tianwei and Mao, Yifan and Liao, Minwen and Liu, Jian and Guo, Chunchao and Du, Dazhao and Shou, Quanxin and Zhu, Fangqi and Guo, Song},
  journal = {arXiv preprint arXiv:2604.26509},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.26509}
}
```
