---
title: "BEHAVIOR-1K"
slug: behavior-1k
topic: sim
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.09227"
venue: CoRL
year: 2024
era: frontier
num: 105
generated_at: 2026-07-01
---

# BEHAVIOR-1K：基于人类真实家务需求与多物理场仿真的千项具身基准

## 一句话总结（TL;DR）

BEHAVIOR-1K 基于 1,461 名公众的家务偏好调查选出 1,000 项日常活动，用 BDDL 一阶谓词逻辑定义任务初态与部分完成度指标 $Q$，并在基于 NVIDIA Omniverse / PhysX 5 的 OmniGibson 中统一仿真刚体、柔性布料、流体粒子与热相变，定量揭示了长程移动操作与真实物理抓取的核心瓶颈。

## 场景与核心痛点

家用服务机器人进入真实家庭前必须在仿真器里完成训练与标准化评测，但此前主流具身基准长期困在两个结构性断层里：

第一是**研究者拍脑袋出题偏离真实人类需求**。桌面基准（如 [Meta-World](/papers/meta-world/)、[RLBench](/papers/rlbench/)）习惯设计“推木块”“插销钉”等单台面短程任务，室内导航基准聚焦“走到指定坐标或找到某件家具”，却从未系统调查普通家庭最迫切希望机器人代劳哪些日常劳动。

第二是**任务多样性与物理保真度的二选一死结**。一端是以 VirtualHome、ALFRED 和早期 AI2-THOR 为代表的符号化交互环境：虽然覆盖上百种家务指令，但底层采用离散“魔法动作”——机器人靠近脏盘子发出一个 `CleanObject` 指令，盘子贴图瞬间变干净，既没有水流浸湿抹布的粒子动力学，也没有法向接触压力擦除污渍的过程；另一端是以 [Habitat 2.0](/papers/habitat-2/)、SoftGym 为代表的物理仿真环境：刚体或单一软体力学更扎实，但仅覆盖寥寥几种刚体搬运或孤立叠布任务，无法支撑跨房间的日常家务。

一旦面对真实家务，纯刚体或离散状态机立刻失效：
- **擦洗脏餐桌（`CleanTable`）**：要求柔性抹布网格先与水槽中的流体粒子接触达到浸湿阈值，再由机械臂夹持抹布贴合桌面，依靠真实接触摩擦清除表面污渍粒子；
- **烹饪加热与冷藏保鲜**：需要热源向食材持续传热，使物体内部温度跨越类别专属的熟化阈值（例如鸡肉与苹果的熟化温度完全不同），并触发烟雾或蒸汽视觉变化；
- **跨房间长程收纳（`CollectTrash`、`StoreDecoration`）**：移动机械臂必须在数十平方米的多房间住宅中巡航、拉开铰接抽屉、抓取散落各处的数十件杂物，还要在局部视野遮挡下记住“哪间屋子已经清理过”。

BEHAVIOR-1K 的目标正是同时打穿“真实人类需求驱动”“千项跨场景语义规模”与“刚体—柔体—流体—热力学统一物理仿真”三重门槛。

## 方法拆解

BEHAVIOR-1K 由三层紧耦合架构组成：**公众问卷驱动的任务与常识知识库**、**BDDL 一阶谓词逻辑评测协议**，以及 **OmniGibson 多物理场仿真引擎**。整体数据流如下：

```text
[ATUS时间调查 + WikiHow 约2000候选活动]
        │  1,461名公众 × 每项50份1-10分代劳意愿打分 (Gini = 0.158)
        ▼
[Top-909 高优家务 + 91项 BEHAVIOR-100 = 1,000项日常活动]
        │  WordNet 2,964叶节点对齐 + 属性参数库(cookTemperature/fillable/foldable)
        ▼
[BDDL 一阶谓词任务定义: 初始条件 Φ_init 与目标条件 Φ_goal]
        │
        ├──► 场景采样器 (在 50场景 / 373房间 / 9,318资产模型 中拒绝采样合法初态)
        │
        ▼
┌─────────────────── OmniGibson 统一仿真循环 (Omniverse + PhysX 5) ───────────────────┐
│ 物理求解层: 铰接刚体(Featherstone) + 柔性布料(XPBD/FEM) + 流体/污渍粒子(PBD)        │
│ 扩展状态机: 温度场 T(t) 热传导 / 浸湿粒子吸收度 soaked / 污渍覆盖率 stained / 开关  │
│ 渲染与传感: RTX 光线追踪 PBR 相机 RGB-D [H, W, 4] + 机器人本体关节/底盘状态 [D_prop]│
└───────────────────┬─────────────────────────────────────────────────┬───────────────┘
                    │ 观测张量 o_t                                     │ 实时查询谓词真值
                    ▼                                                 ▼
      [策略层: RL-VMC 连续控制 / RL-Prim. 采样运动规划原语]   [BDDL自动判分器: S 与 Q 分数]
```

### 1. 基于公众偏好调查的千项家务选题与资产知识库

研究团队先从美国时间使用调查（ATUS）与 WikiHow 家务指南中清洗出约 2,000 项日常候选活动，随后在 Amazon Mechanical Turk 上对 **1,461 名美国公众**发起问卷调查。每项活动收集 50 份 1 至 10 分的李克特量表评分，核心问题是：“你有多希望机器人替你完成这项活动？”

统计结果揭示了两个关键事实：
1. **人类家务需求高度分散**：偏好得分分布的基尼系数（Gini coefficient）仅为 $G = 0.158$，不存在“做好三五个杀手级任务就能满足所有人”的捷径，机器人必须具备广谱家务能力；
2. **苦活累活优先级远高于娱乐社交**：刷洗浴室地板、清理马桶、洗碗备菜等高重复度清洁（约 200 项）与烹饪收纳（200 余项）高居榜首，而下棋、打游戏等娱乐活动垫底。

团队选取人类偏好得分最高的 909 项活动，合并继承自前作 BEHAVIOR-100 的 91 项活动，构成 **1,000 项标准活动**。为支撑这 1,000 项任务在三维空间落地，BEHAVIOR-1K 构建了 **50 个全交互大型场景**（共 373 个房间，涵盖住宅、超市、餐厅、办公室等多元业态，超越前作仅限住宅的局限）与 **1,949 个物体类别、9,318 个高精度 3D 资产模型**（单任务涉及 3 至 47 件物体）。所有资产与 **2,964 个 WordNet 叶子同义词集（synsets）** 严格对齐，除了水密碰撞网格、UV 材质和铰接关节（URDF/USD 旋转与平移限位），还在常识知识库中标注了细粒度物理状态属性（如 `cookable` 物体的具体熟化温度 `cookTemperature`、`fillable` 容器腔体、`foldable` 布料拓扑、`soakable` 吸水率）。

### 2. BDDL 一阶谓词逻辑任务定义与满足度指标 $Q$

如果用“目标图像像素误差”或“固定三维坐标”定义家务终点，就会把“将四个盘子放进洗碗机”强行绑死成唯一摆法，扼杀大量合法解。BEHAVIOR-1K 采用 **BDDL（BEHAVIOR Domain Definition Language）**，通过一阶谓词逻辑在语义层定义每道题的**初始条件 $\Phi _ {\text{init}}$** 与**目标条件 $\Phi _ {\text{goal}}$**：

- **一元物理/语义状态谓词**：如 `cooked(x)`、`frozen(x)`、`soaked(x)`、`stained(x)`、`folded(x)`、`sliced(x)`、`toggled_on(x)`；
- **二元空间与运动学关系谓词**：如 `inside(x, y)`、`ontop(x, y)`、`under(x, y)`、`nextto(x, y)`、`touching(x, y)`；
- **一阶量词与布尔连接词**：支持全称量词 $\forall$（`forall`）、存在量词 $\exists$（`exists`）、合取 $\land$、析取 $\lor$ 与否定 $\lnot$。

仿真器启动时，**场景采样器**读取 $\Phi _ {\text{init}}$，通过碰撞检测与支撑面拒绝采样，自动生成无穷多种物理合法、摆放各异的初始房间状态；每步物理推进后，判分器实时求值 $\Phi _ {\text{goal}}$ 的逻辑语法树。

由于 1,000 项家务普遍包含十几个子步骤，传统二值成功率 $S \in \lbrace 0, 1 \rbrace$ 极易全军覆没归零，无法区分“完全没动”与“收完了 90% 垃圾只差最后一件”的策略。为此，BEHAVIOR-1K 引入基于谓词语法树递归求值的**部分目标满足度指标 $Q \in [0, 1]$**：

对于单个原子谓词字面量 $\ell$，满足记 $Q(\ell) = 1$，否则记 $0$；对于由 $K$ 个子命题组成的合取式（必须全部完成的并列子目标）与由 $M$ 个子命题组成的析取式（任选一种合法摆法即可），递归得分定义为：

$$Q\left(\bigwedge _ {k=1} ^ {K} \phi _ {k}\right) = \frac{1}{K} \sum _ {k=1} ^ {K} Q(\phi _ {k})$$

$$Q\left(\bigvee _ {m=1} ^ {M} \psi _ {m}\right) = \max _ {m \in \lbrace 1, \dots, M \rbrace} Q(\psi _ {m})$$

在整个测试回合 $t \in [0, T]$ 中，最终任务得分取终止时刻（或回合峰值）对 $\Phi _ {\text{goal}}$ 语法树的求值结果，并可进一步乘以参考路径比值折算时间效率指标 $Q _ {\text{time}}$ 与移动距离效率指标 $Q _ {\text{dist}}$。

**最小手算账本（$S$ 与 $Q$ 的区分度核算）**：
假设某次垃圾清理加桌面清洁复合任务的目标公式 $\Phi _ {\text{goal}}$ 由 $K = 5$ 个顶层合取子句组成：前 4 项要求 4 个空瓶分别放入垃圾桶 $\phi _ {k} = \text{inside}(\text{bottle} _ {k}, \text{bin} _ {1})$（$k = 1, 2, 3, 4$），第 5 项要求餐桌表面无污渍 $\phi _ {5} = \lnot \text{stained}(\text{table} _ {1})$，其中每个瓶子又允许放进厨房桶或客厅桶（析取 $M = 2$）：$\phi _ {k} = \text{inside}(\text{bottle} _ {k}, \text{bin} _ {1}) \lor \text{inside}(\text{bottle} _ {k}, \text{bin} _ {2})$。
若机器人在回合结束时把 3 个瓶子扔进了厨房桶 $\text{bin} _ {1}$，第 4 个瓶子掉在地板上，且抹布擦除了桌面污渍：
- 前 3 个析取子句：$Q(\phi _ {1}) = Q(\phi _ {2}) = Q(\phi _ {3}) = \max(1, 0) = 1$；
- 第 4 个析取子句：$Q(\phi _ {4}) = \max(0, 0) = 0$；
- 第 5 个否定子句（污渍已擦除）：$Q(\phi _ {5}) = 1$；
- **二值成功率**：因 $\phi _ {4}$ 未满足，整体合取为假，$S = 0$；
- **满足度指标 $Q$**：$Q(\Phi _ {\text{goal}}) = \frac{1 + 1 + 1 + 0 + 1}{5} = 0.80$。

这笔账直观解释了为何长程基准必须同时汇报 $S$ 与 $Q$：二值 $S = 0$ 会彻底抹平 80% 的子目标进展，而 $Q = 0.80$ 能精准量化长链条在哪一环断裂。

### 3. OmniGibson 多物理场引擎与扩展状态耦合

前作 iGibson 基于纯刚体引擎 PyBullet，无法模拟水流、柔体与温度。BEHAVIOR-1K 基于 **NVIDIA Omniverse 与 PhysX 5** 研发了 **OmniGibson**，在同一 GPU 物理步中耦合三类求解器与一套扩展物理状态机：

1. **统一多物理场求解**：铰接家具与机器人本体采用广义坐标 Featherstone 刚体动力学求解；毛巾、衣物等柔性体采用扩展位置动力学（XPBD）/有限元网格求解，支持弯曲折叠与自碰撞；水流、泼洒液体与表面灰尘污渍采用基于位置的流体/粒子系统（PBD particles）建模。
2. **物理驱动的扩展语义状态机（Extended States）**：BDDL 中的高级语义谓词并非靠离散指令直接改布尔值，而是绑定底层连续物理量触发状态跃迁：
   - **热传导与熟化**：热源（烤箱、炉灶开启 `toggled_on`）根据空间距离与封闭腔体关系持续更新物体连续温度 $T _ {x}(t + \Delta t) = T _ {x}(t) + \kappa \cdot (T _ {\text{env}} - T _ {x}(t)) \Delta t$；仅当 $T _ {x}(t) \ge T _ {\text{cook}}(x)$ 时，`cooked(x)` 才自动置真，同时触发蒸汽粒子渲染；
   - **浸湿与去污**：海绵或抹布接触水粒子时吸收粒子计入内部含水量，超过饱和比即置真 `soaked(cloth)`；当满足 `soaked(cloth)` 的柔性网格以接触法向力压过附着在桌面网格上的污渍粒子邻域（半径 $\epsilon _ {c}$）时，污渍粒子被物理移除，直至残留粒子比例低于阈值，`stained(table)` 才转为假。
3. **高保真传感器渲染**：依托 Omniverse RTX 光线追踪与基于物理的材质（PBR），OmniGibson 输出带真实镜面反射、软阴影与景深的 RGB-D 观测张量（人类视觉真实感盲评得分达 **3.20**，接近翻倍超越 BEHAVIOR-100 的 1.69），原生支持 Fetch、Tiago（双臂移动底盘）、Stretch、Franka 等多种机器人构型。

## 关键实验与消融

### 1. 基准规模与物理真实度对比（原论文 Table 1）

| 评测维度 | BEHAVIOR-1K（本文） | BEHAVIOR-100（前作） | 典型桌面操作基准（RLBench / Meta-World） |
| :--- | :---: | :---: | :---: |
| 日常活动总数 | **1,000** | 100 | 10 – 100 |
| 源自公众真实偏好调查 | **是（1,461 人打分）** | 否（研究者自定） | 否（研究者自定） |
| 交互场景数 / 房间数 | **50 / 373**（住宅/商超/餐厅/办公） | 15 / 100（仅住宅） | 单桌面（1） |
| 物体类别数 / 3D 资产模型数 | **1,949 / 9,318** | 391 / 1,217 | 十几 – 数百 |
| 单任务涉及交互物体数 | **3 – 47** | 3 – 34 | 1 – 5 |
| 物理模态覆盖 | **刚体 + 柔性布料 + 流体 + 温度/污渍** | 刚体 + 离散魔法状态 | 纯刚体（或单一软体） |
| 视觉真实度人类盲评（1–5 分） | **3.20** | 1.69 | 约 1.7 |

### 2. 三类代表性多物理场任务基线评测（原论文 Table 2 与 Appendix Table A.13）

作者选取横跨三大物理模态的代表任务（均仅给稀疏任务完成奖励，无人工稠密塑形奖励）评测三档强化学习基线：
- `StoreDecoration`：铰接物体操作（打开多个抽屉并将装饰品分类归位）；
- `CollectTrash`：跨区域长程刚体移动操作（最优原语序列长达 **16 步以上**，收集散落空瓶入桶）；
- `CleanTable`：流体 + 柔性布料耦合操作（最优原语序列 **6 步**，将抹布浸水后擦净脏桌面）。

三档策略分别为：**RL-VMC**（基于 PPO 直接输出连续底盘与关节速度指令的端到端视觉运动控制）、**RL-Prim.**（离散调用基于采样运动规划的 `pick`、`place`、`push`、`navigate`、`dip`、`wipe` 动作原语，默认开启接触即刚性吸附的辅助抓取）、**RL-Prim.Hist.**（在动作原语之上加入历史视觉观测记忆缓冲）。

| 策略方法 | `StoreDecoration` 成功率 $S$ | `StoreDecoration` 满足度 $Q$ | `CollectTrash` 成功率 $S$ | `CollectTrash` 满足度 $Q$ | `CleanTable` 成功率 $S$ | `CleanTable` 满足度 $Q$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RL-VMC**（端到端连续控制） | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ | $0.00 \pm 0.00$ |
| **RL-Prim.**（无记忆动作原语） | $0.48 \pm 0.06$ | $0.50 \pm 0.05$ | $0.42 \pm 0.02$ | $0.49 \pm 0.04$ | $0.77 \pm 0.08$ | $0.77 \pm 0.08$ |
| **RL-Prim.Hist.**（动作原语 + 历史记忆） | **$0.55 \pm 0.05$** | **$0.59 \pm 0.03$** | **$0.63 \pm 0.03$** | **$0.68 \pm 0.02$** | **$0.88 \pm 0.02$** | **$0.88 \pm 0.02$** |

数据清晰指向两条底层规律：
1. **原始动作空间的长程信用分配彻底崩溃**：每完成一次原语相当于底层数百个物理控制步，16 个原语步对应数千步连续电机控制。在稀疏奖励下，端到端 `RL-VMC` 连单个子目标都无法随机撞中（$S$ 与 $Q$ 全为 $0.00$），证明**时间与动作抽象是长程家务的必要前提**。
2. **局部可观测下的状态混淆必须靠记忆破局**：在最短的 `CleanTable`（6 步）上，加历史记忆仅将成功率从 $0.77$ 推至 $0.88$；但在跨区域的 `CollectTrash`（$\ge 16$ 步）上，当机器人面朝垃圾桶投放完一个瓶子时，第一视角相机看不到身后已清扫过的角落，无记忆策略会在已清空区域反复徘徊，加入历史记忆直接将成功率从 $0.42$ 拉升至 **$0.63$**（+21 个百分点）。

### 3. 物理简化假设消融与真机数字孪生校准

当作者逐步撤掉 `RL-Prim.` 训练与评测中的辅助假设时，暴露了最核心的物理瓶颈：

| 物理执行保真度设置（`RL-Prim.` 消融） | `StoreDecoration` 成功率 | `CollectTrash` 成功率 | `CleanTable` 成功率 |
| :--- | :---: | :---: | :---: |
| 默认设置（辅助吸附抓取 + 仅检验终点运动规划可行性） | $0.48 \pm 0.06$ | $0.42 \pm 0.02$ | $0.77 \pm 0.08$ |
| 辅助吸附抓取 + **全轨迹物理碰撞运动执行** | $0.46 \pm 0.04$ | $0.36 \pm 0.08$ | $0.73 \pm 0.03$ |
| **全物理摩擦接触抓取** + 全轨迹物理碰撞运动执行 | **$0.00 \pm 0.00$** | **$0.00 \pm 0.00$** | **$0.00 \pm 0.00$** |

启用完整轨迹运动执行仅带来 2% 至 6% 的轻微衰减，说明自由空间无碰撞运动规划已相对成熟；但**一旦关闭辅助吸附、要求夹爪完全依靠多点接触摩擦力稳定抓取多样三维几何与柔性湿抹布，三项任务成功率瞬间全部归零**。

团队进一步扫描真实公寓建立 OmniGibson 1:1 数字孪生，并在真实双臂移动机器人 **Tiago**（采用 LiDAR 粒子滤波定位 + YOLOv3 检测）上复现 `CollectTrash` 做虚实对比：真机失败案例中约 **40%** 死于真实物理抓取滑脱或碰撞偏移；而在学习到的视觉策略失误里，**44%** 源于真实相机动态范围过曝截断及木纹桌面镜面反光未在仿真中完全对齐，导致策略选错动作原语。

## 失效边界与工程代价

1. **多物理场 + 光线追踪的算力与吞吐代价极高**：相比纯刚体光栅化平台（如 [Habitat 2.0](/papers/habitat-2/) 单卡数千 SPS 或 [Isaac Lab](/papers/isaac-lab/) 纯状态百万 SPS），OmniGibson 同时开启 PhysX 5 流体粒子、XPBD 柔体网格与 RTX 光追 PBR 渲染时，单卡吞吐通常降至数十 FPS 量级，单个大型 USD 场景占用数 GB 显存，普通单卡工作站几乎无法直接在全物理开启状态下跑上亿步在线 RL。
2. **辅助吸附抓取掩盖底层接触力学难题**：基线能跑出 40% 以上成功率高度依赖手指接触即刚性绑定的简化原语；对任意几何形状日用品、湿滑餐具及柔性织物做真实力闭合抓取仍是未解瓶颈。
3. **BDDL 仅约束终态语义，忽略过程安全与操作质量**：谓词 `inside(plate, sink)` 只核验结束时盘子是否在水槽包围盒内——哪怕机器人在搬运途中撞翻椅子、把水洒满走廊，或从半米高处把瓷盘重重砸进水槽，只要未触发额外禁止谓词都会被判为满分 $Q = 1$。
4. **粒子流体与真实连续介质存在物理失真**：PBD 离散球形水粒子在表面张力、薄层水膜附着及织物毛细渗透上的近似较粗糙，真机拧干抹布或擦拭油污时的力学响应与仿真仍有显著落差。

## 技术谱系与导读关联

- **直接前作与底层引擎**：BEHAVIOR-1K 继承了 BEHAVIOR-100 的 BDDL 谓词范式，并将底层仿真器从基于 PyBullet 的 iGibson 全面换代为基于 Omniverse / PhysX 5 的 OmniGibson；同一底层物理栈在高速强化学习侧的演进可对照 [Isaac Lab](/papers/isaac-lab/)。
- **横向仿真基准对比**：与追求极致刚体重排吞吐的 [Habitat 2.0](/papers/habitat-2/)、聚焦人机共处协作的 [Habitat 3.0](/papers/habitat-3/)、主打程序化户型无限扩增的 [ProcTHOR](/papers/procthor/) 以及专注跨拓扑铰接零件泛化的 [ManiSkill](/papers/maniskill/)（基于 [SAPIEN](/papers/sapien/)）相比，BEHAVIOR-1K 站在“多物理场保真度与真实人类家务覆盖面”的极值端，但牺牲了单卡采样速度。
- **下游评测与生成式扩展**：其资产构建难题直接催生了 [具身 3D 生成综述](/papers/embodied-3d-generation-survey/) 与厨房生成基准 [RoboCasa](/papers/robocasa/)；长程语言条件策略学习的轻量化对照可参考 [CALVIN](/papers/calvin/) 与 [OpenVLA](/papers/openvla/)。
- **导读衔接**：仿真器选型与虚实迁移主线见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；数据集全景与任务拆解见 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch22：任务指南](../guide/ch22-task-guide.md)。

## 原文信息

- **标题**：BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation
- **作者**：Chengshu Li, Ruohan Zhang, Josiah Wong, Cem Gokmen, Sanjana Srivastava, Roberto Martín-Martín, Chen Wang, Gabrael Levine, Michael Lingelbach, Jiankai Sun, Mona Anvari, Minjune Hwang, Manasi Sharma, Arman Aydin, Dhruva Bansal, Samuel Hunter, Kyu-Young Kim, Alan Lou, Caleb R. Matthews, Ivan Villa-Renteria, Jerry Huayang Tang, Claire Tang, Fei Xia, Silvio Savarese, Hyowon Gweon, Karen Liu, Jiajun Wu, Li Fei-Fei
- **发表会议**：CoRL 2024（Proceedings of the Conference on Robot Learning）
- **论文链接**：[arXiv:2403.09227](https://arxiv.org/abs/2403.09227)
- **项目主页**：[https://behavior.stanford.edu](https://behavior.stanford.edu)

```bibtex
@inproceedings{li2024behavior1k,
  title     = {BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation},
  author    = {Li, Chengshu and Zhang, Ruohan and Wong, Josiah and Gokmen, Cem and Srivastava, Sanjana and Mart{\'\i}n-Mart{\'\i}n, Roberto and Wang, Chen and Levine, Gabrael and others},
  booktitle = {Proceedings of the Conference on Robot Learning (CoRL)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2403.09227}
}
```
