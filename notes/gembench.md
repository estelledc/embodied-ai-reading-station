---
title: "Towards Generalizable Vision-Language Robotic Manipulation: A Benchmark and LLM-guided 3D Policy"
slug: gembench
topic: dataset-eval
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2410.01345"
venue: ICRA
year: 2025
era: frontier
num: 196
generated_at: 2026-07-15
---

# GEMBench：四级泛化诊断基准与 LLM/VLM 引导的三维点云操作策略 3D-LOTUS++

## 一句话总结（TL;DR）

论文基于 RLBench / CoppeliaSim 构建了分四级递增检验泛化能力的视觉语言操作基准 **GEMBench**（$16$ 个训练任务/$31$ 变体 $\to$ $44$ 个测试任务/$92$ 变体，覆盖新位姿 L1、新刚体 L2、新关节物体 L3 与长程复合任务 L4），并提出基于 Point Transformer v3 预测关键帧位姿的 **3D-LOTUS**（L1 达 $94.3\%$）及融合 LLM 任务拆解 + VLM 开放词表接地的 **3D-LOTUS++**（将端到端三维策略近乎归零的 L4 长程泛化推升至 $17.4\%$，四级总均分 $48.0\%$）。

---

## 场景与核心痛点

当前三维视觉语言操作策略（如 PerAct、RVT-2、3D Diffuser Actor）在标准 **RLBench-18Task** 多任务榜单上平均成功率已突破 $80\%$，但这一高分背后隐藏着严重的评估盲区：测试集与训练集共享完全相同的任务拓扑、相同的刚体/铰链资产，仅仅随机挪动了物体在桌面上的初始摆放位置。

当机器人走出同分布测试集时，“泛化失败”往往是三种截然不同的能力短板混杂在一起的结果：
1. **开放词表视觉接地失败（Object Grounding Gap）**：动作原语没变（仍是“拿起物体放进盒子”），但目标换成了训练期从未见过的新颜色、新几何形状或新语义类别的刚体（例如从“红方块”换成“黄色星形块”）。
2. **三维关节结构与部件可供性失配（Articulation & Affordance Gap）**：遇到全新铰链拓扑的抽屉、柜门或旋转阀门，或者把已学动作迁移到新部件组合上，模型不理解把手旋转轴向与开合轨迹约束。
3. **长程组合规划与状态记忆缺失（Compositional Planning Gap）**：单步原语（开抽屉、拿物品、放物品、关抽屉）在训练集里全都分开学过，但当用户下达一条要求按序串联 $3 \sim 6$ 步原语的全新复合指令时，端到端策略既不会拆解子目标，也无法追踪当前执行到了哪一步。

如果不把这几类变量正交剥离，仅凭一个笼统的“未见任务平均成功率”，研究者根本无法诊断模型到底卡在**认不出物体、拧不动新铰链，还是拆不开长指令**。GEMBench 与 3D-LOTUS/3D-LOTUS++ 正是为建立这套可归因的分级诊断标尺与模块化基线而生。

---

## 方法拆解

### 1. GEMBench 四级泛化评估架构（RLBench / CoppeliaSim）

物理仿真环境基于 [RLBench](/papers/rlbench/)（底层为 CoppeliaSim / PyRep 动力学引擎，控制 $7\text{-DoF}$ Franka Emika Panda 机械臂），配备多视角标定 RGB-D 相机（左肩、右肩、腕部、正面），利用已知相机内外参将多路深度图反投影并融合裁剪为工作区统一三维点云。

- **多原语紧凑训练集（$16$ Tasks / $31$ Variations）**：刻意只挑选 $16$ 个基础任务（每变体提供专家演示），但强制覆盖 **$7$ 大核心动作原语**——`press`（按压）、`pick`（抓取）、`push`（推移）、`screw`（旋拧灯泡/瓶盖）、`close`（关闭）、`open`（拉开/翻开）、`put`（放置），确保底层运动控制器见过除简单抓放之外的旋转与铰链交互运动学。
- **四级泛化测试集（$44$ Tasks / $92$ Variations，含 $23$ 个原 RLBench 任务与 $21$ 个新开发脚本任务）**：
  - **Level 1（Novel Placements，新空间摆放）**：任务与物体均在训练集出现过，仅在桌面工作区内随机化初始三维位置与朝向（对标传统 seen-task 鲁棒性评测）；
  - **Level 2（Novel Rigid Objects，新刚体外观与几何）**：动作原语不变，替换为未见过的颜色、三维形状或全新语义类别的刚体；
  - **Level 3（Novel Articulated Objects，新关节物体与动作-部件组合）**：替换为未见拓扑结构的带铰链/滑轨家具电器，或要求对熟悉关节部件执行新的开合距离/部件交互组合；
  - **Level 4（Novel Long-Horizon Tasks，新长程复合任务）**：训练期从未见过的多阶段组合任务，要求按逻辑顺序串联多个已学动作原语（每个测试变体在多个随机种子下评估，全集累计评估 $20 \times 5 \times 92 = 9,200$ 条测试 episode 量级）。

```
[多视角标定 RGB-D 相机] ──► 反投影裁剪为工作区三维点云 V = {(p_i, rgb_i)}_{i=1}^N
                                │
  ┌─────────────────────────────┴──────────────────────────────┐
  │ 路线 A: 端到端 3D-LOTUS (强于 L1 同任务几何执行, 极快收敛)    │
  │   语言指令 L ─► CLIP Text Encoder                           │
  │   点云 V     ─► Point Transformer v3 (U-Net) + Cross-Attn  │
  │                      ▼                                     │
  │             预测下一关键帧位姿 Keypose a_t:                  │
  │             平移 1cm 分类桶 + 旋转 5° 分类桶 + 夹爪 + 碰撞位 │
  │                      ▼                                     │
  │             IK + RRT-Connect 传统运动规划器执行关节轨迹       │
  └────────────────────────────────────────────────────────────┘
  ┌────────────────────────────────────────────────────────────┐
  │ 路线 B: 模块化 3D-LOTUS++ (专攻 L2 新物体 / L3 新关节 / L4 长程)│
  │   复杂指令 L ─► [1. LLM 任务规划器 (Llama-3 / GPT-4)]        │
  │                 拆解为原语序列 {(primitive_k, object_k)}     │
  │                      ▼                                     │
  │   多视角 RGB ─► [2. VLM 开放词表接地 (OWL-v2 + 深度反投影)]   │
  │                 定位未见目标 object_k 的三维局部包围盒/掩码    │
  │                      ▼                                     │
  │   去名词化的 (primitive_k + 目标局部三维位置)                 │
  │              ─► [3. 物体无关版 3D-LOTUS 运动控制器] + 规划器  │
  └────────────────────────────────────────────────────────────┘
```

### 2. 3D-LOTUS：基于 PTv3 与边际分类桶的高效关键帧三维策略

传统体素化三维策略（如 PerAct）将整个工作区划分为稠密三维体素网格 $\mathbb{R}^{100 \times 100 \times 100}$，在大量空气体素上空耗显存与三维卷积算力。**3D-LOTUS（Language-cOnditioned poinT cloUd tranSformer）** 直接在非空表面稀疏点云 $\mathcal{V} = \lbrace (\mathbf{p} _ i, \mathbf{f} _ i) \rbrace _ {i=1}^{N}$（$\mathbf{p} _ i \in \mathbb{R}^{3}$ 为三维坐标，$\mathbf{f} _ i$ 为颜色与机械臂当前状态特征）上建模：

1. **PTv3 分层几何骨干 + 点词交叉注意力**：采用空间填充曲线序列化加速的 **Point Transformer v3（PTv3）** U-Net 编解码器提取多尺度三维特征；在每级点自注意力层之后，以点特征为 Query、以 CLIP 文本编码器输出的词元序列 $\mathbf{L} \in \mathbb{R}^{M \times d}$ 为 Key/Value 执行交叉注意力（Cross-Attention），让每个三维表面点直接检索指令中的方位词与目标物体词。
2. **关键帧（Keypose）离散分类 + 采样运动规划**：沿用宏观关键帧范式（仅在夹爪速度趋零或开合状态跳变的拐点处做网络推理），预测第 $t$ 个关键帧目标动作 $\mathbf{a} _ t = (\mathbf{x} _ t, \mathbf{r} _ t, g _ t, c _ t)$：
   - **三维平移 $\mathbf{x} _ t \in \mathbb{R}^{3}$**：沿 $X, Y, Z$ 三轴按体素步长 $\Delta v = 1\text{ cm}$ 离散化为分类桶（辅以桶内连续偏移微调）；
   - **三维旋转 $\mathbf{r} _ t \in \mathbb{R}^{3}$**：将三轴欧拉角在 $[0^\circ, 360^\circ)$ 内按角度步长 $\Delta \theta = 5^\circ$ 离散化为每轴 $K _ r = 360 / 5 = 72$ 个分类桶；
   - **辅助控制位**：二值夹爪开合 $g _ t \in \lbrace 0, 1 \rbrace$ 与运动规划碰撞忽略标志 $c _ t \in \lbrace 0, 1 \rbrace$（当需要推门或接触抓取时置 $1$ 允许末端贴近物体表面，自由空间转移时置 $0$ 强制避障）。
   - 预测出的关键帧位姿交由 RLBench 内置的逆运动学（IK）与 **RRT-Connect** 运动规划器求解无碰撞关节轨迹驱动机械臂到位。

**最小空间维度与训练效率手算算例**：
考虑边长 $1.0\text{ m} \times 1.0\text{ m} \times 1.0\text{ m}$ 的桌面操作空间，要求空间定位分辨率达到 $\Delta v = 1\text{ cm}$、三轴旋转分辨率达到 $\Delta \theta = 5^\circ$：
- **稠密三维体素网格（PerAct 路线）**：仅空间平移热力图就必须维护 $100 \times 100 \times 100 = \mathbf{1,000,000}$ 个三维体素输出单元（超过 $95\%$ 为无物体的空白空气体素），导致多任务训练往往需要多张 A100 跑数天。
- **稀疏点云 + 三轴边际分类桶（3D-LOTUS 路线）**：PTv3 仅在真实表面采样点（通常 $N \approx 4,096$ 点）上计算注意力，平移三轴边际分类头仅需 $3 \times 100 = 300$ 个 logits，旋转三轴分类头仅需 $3 \times \frac{360}{5} = 216$ 个 logits，连同夹爪与碰撞位合计仅 **$300 + 216 + 2 = 518$ 维输出**——输出空间维度较百万级密集立体体素压缩约 **$1,930$ 倍**，使 3D-LOTUS 在单卡 GPU 上数小时即可训完整个多任务基准，推理与训练速度比 3D Diffuser Actor 快一个数量级。

### 3. 3D-LOTUS++：解耦语义规划、开放接地与几何控制

端到端 3D-LOTUS 在见过任务的变体（L1）上极强，但面对从未见过的新名词（L2）或从未串联过的多步长指令（L4）时依然束手无策。**3D-LOTUS++** 将“高层语义泛化”剥离给互联网预训练大模型，把 3D-LOTUS 改造为纯粹的“物体类别无关三维运动控制器”：

1. **LLM 高层子任务拆解（Task Planner）**：给定开放长程指令 $L$，调用大语言模型（如 Llama-3 或 GPT-4，配少量训练任务的上下文拆解示例）将其分解为有序原子步骤序列 $\lbrace (p _ k, o _ k) \rbrace _ {k=1}^{K}$，其中 $p _ k$ 属于已学的 $7$ 类动作原语，$o _ k$ 为待交互目标或容器的文本短语。
2. **VLM 零样本开放词表三维接地（Object Grounding）**：在执行第 $k$ 步时，用开放词表目标检测器 **OWL-v2** 在多视角 RGB 图像上零样本检索文本短语 $o _ k$ 的二维候选框，结合对应视角深度图（及分割掩码）反投影到三维空间并做多视角投票融合，提取出目标物体在点云中的三维局部区域掩码 $\mathbf{m} _ k \in \lbrace 0, 1 \rbrace^{N}$。
3. **去语义化的条件 3D-LOTUS 执行**：此时底层的条件化 3D-LOTUS **不再接收具体物体名词**（无需知道面前是“海绵”还是“星形积木”），只接收“动作原语 $p _ k$ + 点云中哪一团点被掩码 $\mathbf{m} _ k$ 标亮为操作对象”，直接依据局部三维几何轮廓预测抓取或推拉关键帧 $\mathbf{a} _ t$。

---

## 关键实验与消融

### 1. GEMBench 四级泛化主榜单对比（原文 Table III，成功率 %）

| 方法 | 输入表征与路线 | 四级总均分 Avg. $\uparrow$ | Level 1（新位姿） | Level 2（新刚体） | Level 3（新关节） | Level 4（长程组合） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Hiveformer** | 多视角 2D 图像 Transformer | $30.4$ | $60.3 \pm 1.5$ | $26.1 \pm 1.4$ | $35.1 \pm 1.7$ | $0.0 \pm 0.0$ |
| **PolarNet** | 3D 点云 Next-Best-Pose | $38.4$ | $77.7 \pm 0.9$ | $37.1 \pm 1.4$ | $38.5 \pm 1.7$ | $0.1 \pm 0.2$ |
| **3D Diffuser Actor** | 3D 点云扩散关键帧策略 | $44.0$ | $91.9 \pm 0.8$ | $43.4 \pm 2.8$ | $37.0 \pm 2.2$ | $0.0 \pm 0.0$ |
| **RVT-2** | 虚拟多视角重渲染两级粗细体素 | $44.0$ | $89.1 \pm 0.8$ | $51.0 \pm 2.3$ | $36.0 \pm 2.2$ | $0.0 \pm 0.0$ |
| **3D-LOTUS（本文端到端）** | PTv3 稀疏点云 + 点词交叉注意力 | $45.7$ | **$94.3 \pm 1.4$** | $49.9 \pm 2.2$ | $38.1 \pm 1.1$ | $0.3 \pm 0.3$ |
| **3D-LOTUS++（本文模块化）** | LLM 拆解 + OWL-v2 接地 + 3D-LOTUS | **$48.0$** | $68.7 \pm 0.6$ | **$64.5 \pm 0.9$** | **$41.5 \pm 1.8$** | **$17.4 \pm 0.4$** |

关键实验现象拆解：
- **所有端到端策略在 Level 4 集体归零**：哪怕是在 L1 高达 $89.1\% \sim 94.3\%$ 的 RVT-2、3D Diffuser Actor 与 3D-LOTUS，一旦进入未见多步组合的 L4，成功率全部崩塌至 **$0.0\% \sim 0.3\%$**！这直接揭穿了传统同任务变体评测的假象——高水平单任务三维几何拟合完全不会自动涌现出跨原语长程组合能力。
- **L1 与 L2–L4 的模块化权衡（$94.3\% \to 68.7\%$ vs $0.3\% \to 17.4\%$）**：3D-LOTUS++ 在 L2 新刚体上较 3D-LOTUS 暴涨 **+$14.6$ 个百分点**（$49.9\% \to 64.5\%$），在 L4 上实现从 $0.3\%$ 到 **$17.4\%$** 的破冰，但在 L1 同分布任务上反而比端到端 3D-LOTUS 低了 $25.6$ 个百分点（原因由下方 Oracle 消融精确锁定）。

### 2. 3D-LOTUS 内部组件消融与 3D-LOTUS++ 误差源归因（原文 Table IV & Table V）

| 消融组与模型配置 | 任务规划源 | 物体三维接地源 | Level 1 | Level 2 | Level 3 | Level 4 | 诊断结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 3D-LOTUS：连续回归 + AdaptiveNorm | — | 端到端隐式 | $83.3 \pm 0.7$ | $29.3 \pm 1.9$ | $34.5 \pm 1.0$ | $0.0 \pm 0.0$ | 连续回归难以表达多模态抓取点 |
| 3D-LOTUS：离散分箱 + AdaptiveNorm | — | 端到端隐式 | $90.8 \pm 0.7$ | $47.8 \pm 0.6$ | $37.9 \pm 1.5$ | $0.0 \pm 0.0$ | 离散分类桶让 L2 暴涨 $+18.5\%$ |
| **3D-LOTUS：离散分箱 + CrossAttn** | — | 端到端隐式 | **$94.3 \pm 1.4$** | $49.9 \pm 2.2$ | $38.1 \pm 1.1$ | $0.3 \pm 0.3$ | 逐点交叉注意力细粒度定位最优 |
| 3D-LOTUS++（Oracle 上界） | **真值 GT** | **真值 GT** | $92.6 \pm 0.7$ | **$80.1 \pm 0.5$** | **$47.8 \pm 1.4$** | **$31.5 \pm 1.1$** | 剥离规划与接地错误后的控制器真实上限 |
| 3D-LOTUS++（半真值诊断） | **真值 GT** | **VLM (OWL-v2)** | $71.0 \pm 1.7$ | $66.3 \pm 0.9$ | $46.0 \pm 1.5$ | $19.4 \pm 1.5$ | **VLM 接地误差直接吃掉 L1 达 $21.6\%$！** |
| **3D-LOTUS++（全自动流水线）** | **LLM** | **VLM (OWL-v2)** | $68.7 \pm 0.6$ | $64.5 \pm 0.9$ | $41.5 \pm 1.8$ | $17.4 \pm 0.4$ | LLM 拆解仅再掉 $2\% \sim 4.5\%$，主瓶颈在 VLM 与底层控制 |

此外，在真实机械臂桌面验证中，3D-LOTUS 在见过任务上取得平均 **$8.1 / 10$** 成功率，3D-LOTUS++ 在未见物体与长程组合任务上取得平均 **$7.9 / 10$** 成功率。

---

## 失效边界与工程代价

1. **VLM 零样本小部件接地噪声拖累熟任务表现**：Table V 清晰表明，把真值物体掩码换成 OWL-v2 检测后，L1 成功率直接从 $92.6\%$ 跌至 $71.0\%$。当场景中存在多个相似抽屉把手、细小按钮或严重自遮挡时，2D 检测框反投影到 3D 点云会把背景桌面或相邻部件一并框入，误导底层 3D-LOTUS 抓空。
2. **开环串联无闭环重规划（Open-Loop Task Chaining）**：3D-LOTUS++ 的 LLM 只在回合开头一次性吐出静态步骤表，执行中途缺乏 VLM 状态校验与失败重试回路；这也是为何即便给定满分 GT 规划与 GT 接地，L4 长程成功率仍止步于 $31.5\%$（任意中间一步夹爪微滑导致物体未落入容器，后续步骤仍机械照跑直至失败）。
3. **关键帧 + RRT-Connect 假设封死动态与柔性操作**：整个动作表示建立在“离散静态关键帧 + 刚体无碰撞几何规划”假设之上，无法表达抛掷、快速动态拦截、布料揉折、液体倾倒或需要持续接触力反馈的擦拭动作。
4. **多相机精确外参标定与高保真深度依赖**：融合三维点云要求多颗深度相机严格空间标定；在真实家庭遇到透明玻璃杯、镜面不锈钢厨具或阳光直射导致深度图成片空洞时，PTv3 的几何输入会严重畸变。

---

## 技术谱系与导读关联

- **三维关键帧操作演进链**：**C2FARM / PerAct**（稠密三维体素网格分类，显存开销巨大） $\to$ **RVT / RVT-2**（三维点云重投影回虚拟正交 2D 视图提速）与 **3D Diffuser Actor**（三维点云条件扩散） $\to$ **3D-LOTUS / 3D-LOTUS++**（直接用稀疏点云 PTv3 + 边际分类桶兼顾高速度与高精度，并接上 LLM/VLM 模块化泛化层）。
- **导读与同主题对照**：对应本站导读 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch10：具身任务规划](../guide/ch10-planning.md)：
  - 与同样考察语言长程操作的 [CALVIN](/papers/calvin/)（$30\text{ Hz}$ 高频连续低层控制、固定 $4$ 张桌面的玩耍数据）相比，GEMBench 采用高层关键帧控制，核心贡献在于把“空间位置 / 刚体新类别 / 关节新拓扑 / 长程原语组合”拆成了四级正交诊断卷；
  - 与同样使用三维点云但走高频动作块扩散路线的 [3D Diffusion Policy (DP3)](/papers/3d-diffusion-policy/)、以及用 VLM 生成三维价值场驱动运动规划的 [VoxPoser](/papers/voxposer/) 对照阅读，可完整把握三维具身操作在“端到端策略 vs 模块化规划”光谱上的权衡。

---

## 原文信息

- **标题**：Towards Generalizable Vision-Language Robotic Manipulation: A Benchmark and LLM-guided 3D Policy
- **作者**：Ricardo Garcia, Shizhe Chen, Cordelia Schmid
- **会议**：IEEE International Conference on Robotics and Automation (ICRA), 2025（Inria / École Normale Supérieure / PSL Research University）
- **链接**：[arXiv:2410.01345](https://arxiv.org/abs/2410.01345) · [项目主页](https://www.di.ens.fr/willow/research/gembench/) · [开源代码](https://github.com/vlc-robot/robot-3dlotus)

```bibtex
@inproceedings{garcia2025gembench,
  title     = {Towards Generalizable Vision-Language Robotic Manipulation: A Benchmark and LLM-guided 3D Policy},
  author    = {Garcia, Ricardo and Chen, Shizhe and Schmid, Cordelia},
  booktitle = {2025 IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025}
}
```
