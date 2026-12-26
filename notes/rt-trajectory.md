---
title: "RT-Trajectory: Robotic Task Generalization via Hindsight Trajectory Sketches"
slug: rt-trajectory
topic: vla
difficulty: 3
status: deep-read
来源: papers/rt-trajectory/paper.md
venue: ICLR
year: 2023
era: classic
num: 113
generated_at: 2026-06-25
---

# RT-Trajectory：基于事后轨迹草图的机器人新动作泛化策略

## 一句话总结（TL;DR）

**RT-Trajectory**（Gu et al., ICLR 2024）揭示了语言条件 VLA 的一条关键盲区——自然语言嵌入空间中的距离无法反映底层物理运动路径的几何相似性（例如“对折毛巾”与“把可乐移到薯片旁”文本语义天差地别，但末端抓起划弧线放下的三维轨迹高度同构）。作者在不改动 [RT-1](/papers/rt-1/) 骨干与 7.3 万条既有遥操数据的前提下，利用相机内外参**事后（Hindsight）将末端三维运动投影为黑底 RGB 2.5D 轨迹草图**（红通道编码时间进度、绿通道编码归一化高度、绿/蓝圆圈标记夹爪物理闭合/张开关键点），与历史 RGB 帧沿通道拼接为 6 通道输入。在 7 项训练期零出现的全新运动技能真机评测中，RT-Trajectory (2.5D) 将平均成功率从 [RT-1](/papers/rt-1/) 的 **16.7%**、[RT-2](/papers/rt-2/) 的 **11.1%** 与目标图策略 RT-1-Goal 的 **26%** 一举拉升至 **67%**。

---

## 场景与核心痛点

当机械臂训练集中只包含 8 类刚体基础操作（捡起、移近、立放、推倒、开关抽屉、存取容器，共 542 项任务、约 7.3 万条轨迹），测试时却要求它在同一工位完成**对折柔性毛巾（Fold Towel）**、**推转带轮办公椅（Swivel Chair）**或**从桌外低矮椅面上拾取物体（Pick from Chair）**，既有策略条件（Policy Conditioning）光谱的两端双双失效：

1. **语言条件对末态与路径高度欠定（Under-specified）**：自然语言指令 `"fold towel"` 在句向量或 VLM 词空间中与 `"move can near bag"` 正交，模型找不到可复用的运动近邻。即便换上 55B 参数、吃过十亿网页图文的 [RT-2](/papers/rt-2/)，面对这 7 项新动作任务平均成功率仅 **11.1%**（其中叠毛巾、推转椅、椅面拾取等 5 项全为 **0%**）。
2. **目标图像与完整演示视频严重过定（Over-specified）**：RT-1-Goal 给定一张任务完成后的目标 RGB 照片，但照片中 $>90\%$ 的像素是无关背景、阴影与桌面静态杂物，既淹没了“中间该走哪条弧线、何时闭合夹爪”的过程几何信息，又在新场景推理时面临“还没做完去哪拍真实目标完成照”的自举死结，实测成功率仅 **26%**。
3. **高层代码/路点直接交由逆运动学（IK）开环执行缺乏接触容错**：用 [Code as Policies](/papers/code-as-policies/) 或人手视频提取三维路点后直接让 IK 规划器死跟坐标，一旦目标物体发生几厘米朝向偏移或抽屉把手首次抓滑，开环控制器无法看画面微调或重试（人手视频转 IK 抓握成功率仅 **42%**，叠毛巾仅 **25%**）。

---

## 方法拆解

### 1. 事后轨迹草图（Hindsight 2.5D Sketch）编码与 6 通道网络数据流

RT-Trajectory 将策略条件锚定在“比语言具体、比整帧像素稀疏”的**相机平面几何轨迹层**。训练期零人工标注生成草图，并与 RT-1 视觉主干做零初始化通道拼接：

```text
【训练期免费事后标注 (Hindsight Labeling, 73K 条轨迹批处理)】
  本体正向运动学测得末端中心基座系 3D 轨迹 {p_1^ee, ..., p_T^ee} + 夹爪指令/实测位差 δ_t
    │  已知固定相机外参 [R|t] 与内参 K 针孔投影至图像像素平面 u_t = (u_t, v_t)
    ▼
  全黑画布 S ∈ [0, 1]^{300 × 300 × 3} 逐帧绘制连续折线 + 交互圆圈:
    · R 通道 (时间进度):  R_t = (t + 1) / T                    (起点暗 → 终点亮，点距反映运动速度)
    · G 通道 (2.5D 高度): G_t = (h_{t+1} - h_min)/(h_max - h_min) (纯 2D 版置 0；消解深度/高度投影歧义)
    · 关键交互圆圈标记:   检测到真实受力抓紧瞬间画绿色圆圈，检测到松开瞬间画蓝色圆圈
                                      │
                                      ▼  (推理期改由 4 种外部源提供 S: 鼠标手绘 / 人手视频 MediaPipe+Depth / LLM CaP / ViT-VQGAN)
【策略网络前向数据流 (拆除 RT-1 的 USE 与 FiLM，架构零新增推理开销)】
  最近 6 帧观测 RGB I_{t-5:t}: [6, 300, 300, 3]  ⊕  全程共享草图 S 广播拼接: [6, 300, 300, 3]
    │  沿通道维拼接为 6 通道输入张量: [6, 300, 300, 6]
    ▼
  改造首层卷积的 EfficientNet-B3 (原 RGB 3 通道加载 ImageNet 预训练权重；新增 Sketch 3 通道卷积核初始化为全 0!)
    │  输出每帧空间特征图 [6, 9, 9, 512] ──► 展平 [6, 81, 512]
    ▼
  TokenLearner 软注意力池化压缩: [6, 8, 512] ──► [48, 512] ──► 8 层因果 Transformer ──► 11 维 256-bin 离散动作词元 (3 Hz 闭环)
```

### 2. 核心几何投影、接触关键点判定与弗雷歇距离公式

**（1）针孔投影与 2.5D 时空颜色编码**

设固定底座与固定头部相机下，第 $t \in \lbrace 1, \dots, T \rbrace$ 帧夹爪中心在基座坐标系下的三维坐标为 $\mathbf{p} _ {t}^{\text{ee}} = [x _ {t}, y _ {t}, h _ {t}]^{\top}$，相机内参为 $\mathbf{K} \in \mathbb{R}^{3 \times 3}$，基座到相机外参为 $(\mathbf{R}, \mathbf{t}) \in SE(3)$。相机系坐标 $\mathbf{p} _ {t}^{c} = [X _ {t}^{c}, Y _ {t}^{c}, Z _ {t}^{c}]^{\top} = \mathbf{R}\mathbf{p} _ {t}^{\text{ee}} + \mathbf{t}$ 投影至二维像素坐标 $\mathbf{u} _ {t}$：

$$\mathbf{u} _ {t} = \left[ \frac{f _ {x} X _ {t}^{c}}{Z _ {t}^{c}} + c _ {x}, \; \frac{f _ {y} Y _ {t}^{c}}{Z _ {t}^{c}} + c _ {y} \right]^{\top}$$

在黑底画布 $\mathbf{S} \in [0, 1]^{H \times W \times 3}$ 上连接相邻像素线段 $\overline{\mathbf{u} _ {t} \mathbf{u} _ {t+1}}$，其归一化 RGB 颜色向量 $\mathbf{c} _ {t}$ 在 2.5D 模式下定义为（原文 Section 3.2）：

$$\mathbf{c} _ {t}^{\text{2.5D}} = \left[ \frac{t + 1}{T}, \; \frac{h _ {t+1} - h _ {\min}}{h _ {\max} - h _ {\min}}, \; 0 \right]^{\top}, \qquad h _ {\min} = \min _ {\tau} h _ {\tau}, \quad h _ {\max} = \max _ {\tau} h _ {\tau}$$

**（2）基于指令-实测位差的夹爪接触关键步检测**

若直接用遥操员按下闭合键的指令帧画标记，会因电机行程延迟而早于真实触物位置。记第 $t$ 帧夹爪闭合目标指令为 $\hat{g} _ {t}$，编码器实测开合位置为 $g _ {t}$，定义物理施力状态指示量 $s _ {t}^{\text{close}}$：

$$\delta _ {t} = \hat{g} _ {t} - g _ {t}, \qquad s _ {t}^{\text{close}} = \mathbb{I}\big(\delta _ {t} > 0 \;\land\; \hat{g} _ {t} > \epsilon\big)$$

当夹爪空行程闭合或完全闭合到位时 $\delta _ {t} \approx 0$；唯独夹住刚性/柔性物体受阻且电机持续施压时 $\delta _ {t} > 0$。据此精确捕捉状态跃迁帧：$s _ {t-1}^{\text{close}} = 0 \land s _ {t}^{\text{close}} = 1$ 记为抓紧关键步（在 $\mathbf{u} _ {t}$ 绘制绿色实心圆），$s _ {t-1}^{\text{close}} = 1 \land s _ {t}^{\text{close}} = 0$ 记为释放关键步（绘制蓝色实心圆）。

**（3）首层 6 通道零初始化与离散弗雷歇（Fréchet）轨迹距离**

将 EfficientNet-B3 首层卷积核拆为原 RGB 核 $\mathbf{W} _ {\text{rgb}}$（加载 ImageNet 预训练参数）与新增草图核 $\mathbf{W} _ {\text{sketch}}$（初始化为 $\mathbf{0}$）：

$$\mathbf{F} _ {1} = \mathbf{W} _ {\text{rgb}} \ast \mathbf{I} _ {t} + \mathbf{W} _ {\text{sketch}} \ast \mathbf{S}$$

训练第 $0$ 步 $\mathbf{W} _ {\text{sketch}} = \mathbf{0}$ 保证预训练视觉表征零扰动。此外，为严格检验新任务成功源于**几何插值/外推泛化**而非简单最近邻检索，原文 Section 4.5 引入保序最坏情况度量——**离散弗雷歇距离** $D _ {\text{DF}}$ 比较测试轨迹 $\tau = (\boldsymbol{\rho} _ {0}, \dots, \boldsymbol{\rho} _ {m})$ 与 7.3 万条训练轨迹 $\tau' = (\boldsymbol{\rho}' _ {0}, \dots, \boldsymbol{\rho}' _ {n})$：

$$D _ {\text{DF}}(\tau, \tau') = \max\Big( \lVert \boldsymbol{\rho} _ {0} - \boldsymbol{\rho}' _ {0} \rVert _ {2}, \; \min\big\lbrace D _ {\text{DF}}(\tau _ {1:}, \tau' _ {1:}), \, D _ {\text{DF}}(\tau, \tau' _ {1:}), \, D _ {\text{DF}}(\tau _ {1:}, \tau') \big\rbrace \Big)$$

### 3. 最小手算算例：2.5D 草图像素与颜色值逐步核算

设一段长 $T = 100$ 帧的桌面抓放轨迹，相机分辨率 $300 \times 300$，内参 $f _ {x} = f _ {y} = 250\text{ px}$，$c _ {x} = c _ {y} = 150\text{ px}$，整条轨迹夹爪基座高度极值 $h _ {\min} = 0.05\text{ m}$（贴近台面），$h _ {\max} = 0.35\text{ m}$（跨障最高点，跨度 $0.30\text{ m}$）：
- 考察第 $t = 49$ 帧向 $t + 1 = 50$ 帧过渡：设第 $50$ 帧末端在相机系下位于 $\mathbf{p} _ {50}^{c} = [0.12, -0.06, 0.60]^{\top}\text{ m}$，基座系高度 $h _ {50} = 0.20\text{ m}$。
- **像素落点**：$u _ {50} = 250 \times (0.12 / 0.60) + 150 = \mathbf{200\text{ px}}$，$v _ {50} = 250 \times (-0.06 / 0.60) + 150 = \mathbf{125\text{ px}}$。
- **2.5D 颜色赋值（8-bit 整数 $0 \sim 255$）**：
  - 红通道（时间过半）：$R _ {49} = \frac{49 + 1}{100} = 0.50 \implies \text{round}(0.50 \times 255) = \mathbf{128}$；
  - 绿通道（半空高度）：$G _ {49} = \frac{0.20 - 0.05}{0.35 - 0.05} = 0.50 \implies \text{round}(0.50 \times 255) = \mathbf{128}$；
  - 蓝通道：$B _ {49} = \mathbf{0}$。该线段以黄绿色 `[128, 128, 0]` 绘制在 `(200, 125)` 邻域；若纯 2D 模式则丢弃高度，颜色退化为暗红 `[128, 0, 0]`——此时“相机光轴方向前伸”与“垂直向上抬高”若投影在同一像素射线方向将彻底无法区分，直接解释了纯 2D 版在椅子拾取与转椅任务上为何归零。

---

## 关键实验与消融

### 1. 7 项全新运动技能真机泛化对比（核对自原文 Table 4，每任务约 64 次真机试验，单位：%）

所有模型共享完全相同的 7.3 万条训练示教（RT-2 额外拥有十亿级网页图文联合微调）。RT-1-Goal 与 RT-Trajectory 网络拓扑完全一致（均为 6 通道输入），唯一变量是后 3 个通道拼接的是“目标末帧照片”还是“轨迹草图”：

| 未见新任务（测试的泛化能力维度） | RT-1（语言） | RT-2（55B 语言） | RT-1-Goal（目标图） | **RT-Traj (2D)** | **RT-Traj (2.5D)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Place Fruit**（迁移至全新果盘容器） | 0% | 33% | 8% | **75%** | **75%** |
| **Upright and Move**（跨技能串联组合） | 17% | 0% | 0% | 33% | **50%** |
| **Move within Drawer**（凹陷抽屉内部挪移） | 33% | 0% | 17% | 67% | **100%** |
| **Restock Drawer**（抽屉精细补货定位） | 42% | 17% | 42% | **92%** | 67% |
| **Pick from Chair**（脱离台面的全新低高度工作区） | 0% | 0% | 17% | 0% | **38%** |
| **Fold Towel**（全新柔性体折叠运动拓扑） | 0% | 0% | 0% | **75%** | **75%** |
| **Swivel Chair**（欠驱动滑轮转椅推拉交互） | 17% | 0% | 50% | 0% | **70%** |
| **7 项新任务整体平均成功率** | **16.7%** | **11.1%** | **26%** | **50%** | **67%** |

**两处极具诊断价值的对照**：
- **纯控制变量消融（RT-1-Goal 26% vs RT-Trajectory 67%）**：网络参数与训练数据 100% 相同，仅将稠密末态像素换成稀疏黑底时空曲线，成功率暴涨 **+41 个百分点**；
- **2D vs 2.5D 高度消歧**：在桌面平面内的 `Fold Towel` 上两者持平（75%），但在离开桌面高度先验的 `Pick from Chair`（0% $\to$ **38%**）与需分辨前后推拉深度的 `Swivel Chair`（0% $\to$ **70%**）上，绿通道高度编码起到决定性救场作用。

### 2. 推理期自动化草图生成源对比与闭环重试涌现（核对自原文 Table 1 & Section 4.3–4.5）

| 推理期 Sketch 生成来源 | 测试任务 1 | 测试任务 2 | IK 规划器直接开环执行 | **RT-Trajectory (2D / 2.5D)** | 核心机制结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **第一人称人手演示视频**（MediaPipe 21 关键点 + 深度投影） | Pick | Fold Towel | 42% / 25% | **94% (100%)** / **75% (75%)** | 学习策略可根据实时视觉修正手-爪运动学偏差 |
| **LLM 代码生成三维路点**（GPT-4 [Code as Policies](/papers/code-as-policies/) 重投影） | Pick | Open Drawer | 83% / **71%** | **89% (89%)** / 60% (60%) | 视觉复杂抓取优于 IK；简单直线拉抽屉略逊直接 IK |

此外，原文 Figure 20 观察到未在训练集中显式标注的**闭环失败重试涌现（Emergent Retry）**：当机械爪首次抓抽屉把手打滑脱空时，因当前 RGB 画面与草图时间进度尚未对齐，策略会自动回撤改抓抽屉上沿完成拉开；Section 4.5 的离散弗雷歇距离分析进一步证实，新任务轨迹与 7.3 万条训练轨迹的 top-10 几何近邻在语义上属于完全不同的技能族（如借用 `move near` 的弧线完成 `fold towel`），且在 $z$ 轴接触高度上成功实现了分布外插值与外推。

---

## 失效边界与工程代价

1. **底座与相机严格静止硬前提（Stationary Manipulation Only）**：整条草图在 $t = 0$ 一次性投影到初始相机像素平面。一旦移动底盘在执行中途行驶或头部云台转动，实时相机外参 $[\mathbf{R} _ {t} \mid \mathbf{t} _ {t}] \neq [\mathbf{R} _ {0} \mid \mathbf{t} _ {0}]$，静态草图像素便与真实物理空间彻底错位，无法直接用于全身移动操作。
2. **推理期首次草图获取（Sketch Bootstrapping）瓶颈**：主实验 67% 采用的是人类手绘（且原文 Appendix B.2 披露需通过留出策略做视觉 Prompt 搜索挑选好曲线）；全自动图像生成模型（PaLM-E + ViT-VQGAN）吐出的草图目前噪声较大，尚未闭环达到手绘精度。
3. **相对高度归一化丢失绝对量纲与软约束风险**：绿通道 $G _ {t} \in [0, 1]$ 仅编码单条轨迹内部的相对极值比例，跨大幅高度差工作区（如桌面迁往地面，`Pick from Chair` 仅 38%）存在尺度歧义；同时草图仅作软条件引导而非硬避障约束，策略仍可能为抄近道擦碰沿途易碎障碍物。
4. **单末端单阶段表达上限**：单张草图仅追踪单个夹爪中心，既不支持双臂协同（两只手轨迹交叉重叠），也难以在单幅静态画布上无歧义地编码往返多次的超长程多阶段循环动作。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch11: 端到端 VLA (I)——RT-1 / RT-2](../guide/ch11-rt1-rt2.md) 在“策略输入条件（Conditioning）”维度上的正交深化，同时将 [Ch10: 高层规划](../guide/ch10-planning.md) 中的 [Code as Policies](/papers/code-as-policies/) 从直接控制器改造为上游几何草图生成器。
- **前后演化坐标**：
  - **同门三角对照**：共享 [RT-1](/papers/rt-1/) 底盘——[RT-2](/papers/rt-2/) 升级**模型主干**（换 55B VLM 解语义泛化），RT-Trajectory 升级**任务表征**（换 2.5D 轨迹草图解新动作泛化），两者精准切分了“语义泛化”与“运动学泛化”的正交边界；
  - **三维空间与视觉提示后续演进**：与三维价值图路线 [VoxPoser](/papers/voxposer/) 互为 2.5D/3D 呼应；其“把历史或规划轨迹画进视觉输入”的视觉提示思想直接启发了后续将 CoTracker 历史运动轨迹叠入 VLA 视觉流的 [TraceVLA](/papers/tracevla/)。

---

## 原文信息

- **arXiv**：[2311.01977](https://arxiv.org/abs/2311.01977)（ICLR 2024）
- **项目主页**：[rt-trajectory.github.io](https://rt-trajectory.github.io/)

```bibtex
@inproceedings{gu2024rttrajectory,
  title     = {RT-Trajectory: Robotic Task Generalization via Hindsight Trajectory Sketches},
  author    = {Gu, Jiayuan and Kirmani, Sean and Wohlhart, Paul and Lu, Yao and Gonzalez Arenas, Montserrat and Rao, Kanishka and Yu, Wenhao and Fu, Chuyuan and Gopalakrishnan, Keerthana and Xu, Zhuo and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
```
