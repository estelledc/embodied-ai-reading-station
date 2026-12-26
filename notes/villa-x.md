---
title: "villa-X: Enhancing Latent Action Modeling in Vision-Language-Action Models"
slug: villa-x
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2507.23682"
venue: arXiv
year: 2025
era: frontier
num: 193
generated_at: 2026-07-15
---

# villa-X：融合本体前向动力学与具身上下文的隐动作 VLA 预训练框架

## 一句话总结（TL;DR）

针对海量互联网人类与多机器人操作视频缺乏统一物理动作标签、而传统纯像素重建隐动作极易混入背景噪声且跨本体语义混淆的痛点，微软研究院与清华大学等团队（Chen 等人，arXiv:2507.23682，2025 年 7 月）提出增强型视觉-语言-隐动作（ViLLA）预训练框架 villa-X：

1. **物理接地的增强隐动作模型（LAM：本体 FDM + 具身上下文 + 32 码本 VQ）**：突破以往仅靠“逆动力学 + 像素前向重建”学习隐动作的局限，在训练期额外引入**机器人本体感知前向动力学模型（Proprioceptive FDM）**与**显式具身形态上下文（Embodiment Context）**，通过码本大小为 $32$ 的矢量量化（VQ）瓶颈将帧间转移压缩为真正编码机构运动因果而非光影背景抖动的离散隐动作词元。
2. **隐动作专家（Latent Action Expert）分层驱动跨本体灵巧控制**：将 VLM 主干、零样本生成跨本体运动草图的隐动作专家与机器人专属底层动作解码器协同联训；在 [LIBERO](/papers/libero/) 四大仿真套件上取得 **$90.1\%$ 平均成功率**（高出 7B [OpenVLA](/papers/openvla/) 达 **$+13.6$ 个百分点**），在 [SimplerEnv](/papers/simpler-env/) 的 Google Robot 与 WidowX 上分别达到 **$77.7\%$** 与 **$62.5\%$**，并成功迁移至 **6-DoF Realman 平行夹爪臂**与 **XArm + 12-DoF XHand 五指灵巧手**两套异构真机平台。

---

## 场景与核心痛点

限制具身 VLA 基座模型像语言大模型那样享受数据规模法则（Scaling Law）的最大枷锁是**带物理控制标签的轨迹极度昂贵且本体割裂**：平行二指夹爪输出 7 维末端增量，五指灵巧手输出十几至二十几维关节角，而互联网上数以亿计的人类双手做家务视频更是连一行电机指令都没有。学术界由此提出**隐动作（Latent Action）**路线——从相邻视频帧 $(\mathbf{I} _ t, \mathbf{I} _ {t+\Delta})$ 的视觉变化中无监督提取离散码本作为“通用伪动作标签”用于 VLA 预训练，但早期方案在落地控制时暴露出三大硬伤：

1. **纯像素重建（Visual-Only FDM）诱发的“背景捷径与控制失真”**：传统隐动作模型（如 [Genie](/papers/genie/) 或 LAPA 类架构）只要求解码器根据当前图像 $\mathbf{I} _ t$ 和隐动作词元 $\mathbf{z} _ t$ 重建未来画面 $\hat{\mathbf{I}} _ {t+\Delta}$。由于像素级重构损失按画面面积加权，大片背景阴影闪烁、相机轻微晃动或物体自身滑落占据了绝大部分梯度，而决定抓取成败的**手腕细微旋转与夹爪毫米级闭合**因像素占比极小反而被量化码本丢弃——学出的所谓“隐动作”只是视觉光流压缩码，并非可执行的物理控制量。
2. **缺失具身形态上下文（Embodiment Blindness）导致的跨身体码本模糊化**：同样是画面里“水杯被抓起倾斜倒水”的视觉帧间变化，平行二指夹爪靠的是末端刚性捏持加腕关节滚转，12-DoF 五指灵巧手靠的是拇指对掌锁死与四指包络屈曲，人手则伴随软组织形变。若不向隐动作编解码器告知“当前画面是谁的身体在动”，模型只能被迫在不同运动学流形之间学出模棱两可的折中编码。
3. **预训练隐动作与下游连续控制头脱节**：不少先前方法仅在预训练期让 VLM 预测离散隐动作词元，到了下游真机微调时直接把隐动作头扔掉、换上全新的物理动作头从零学起，浪费了隐动作在推理期作为“高层跨本体运动规划草图”持续引导底层高频控制的桥梁价值。

---

## 方法拆解

villa-X 构建了完整的两阶段 **ViLLA（Vision-Language-Latent-Action）** 体系：第一阶段训练物理接地的**增强隐动作模型（Enhanced LAM）**为任意无标签人类/机器人视频打上高质量隐动作标签；第二阶段联合训练搭载**隐动作专家（Latent Action Expert）**与**底层物理动作专家**的分层 VLA 策略：

```text
【阶段一：物理接地的增强隐动作模型 (Enhanced Latent Action Model, LAM)】
  视频帧对 (I_t, I_{t+Δ}) + 具身形态上下文词元 e_emb (标注人手 / Google Robot / WidowX / Realman / 12-DoF XHand)
        │
        ▼  [逆动力学编码器 IDM]  u_t = f_IDM(I_t, I_{t+Δ}, e_emb)
  [矢量量化瓶颈 VQ (码本大小 |C| = 32)] ──► 查表量化为离散隐动作词元序列 z_t ∈ C^M
        │
        ├─────────────────────────────────────────────────────────┐
        ▼ 分支 A：视觉前向动力学 (Visual FDM, 全量人类+机器人视频)  ▼ 分支 B：额外本体前向动力学 (Extra Proprio FDM, 仅机器人数据)
  输入 (I_t, z_t, e_emb) ──► 重建未来视觉帧/特征 Î_{t+Δ}           输入 (本体状态 q_t, z_t, e_emb) ──► 预测未来本体状态 q̂_{t+Δ} / 动作动力学
  (提取海量无标签视频中的通用物体状态变化)                         (强迫共享 32 码本对齐真实机械臂关节/夹爪运动因果，滤除背景光影噪声!)

【阶段二：ViLLA 预训练与跨本体协同控制架构 (VLM + Latent Action Expert + Robot Action Expert)】
  当前图像 I_t + 语言指令 l (+ e_emb) ──► [VLM 多模态主干]
                                               │
                                               ▼
                                  [隐动作专家 (Latent Action Expert)] ──► 零样本生成多步隐动作规划表征 ẑ_t ("跨本体动作草图")
                                               │ (作为显式中间运动条件注入底层控制器)
                                               ▼
                  结合实时本体感知 q_t ──► [机器人物理动作专家 (Robot Action Expert)] ──► 连续可执行动作块 Â_t ∈ R^{H × d_a}
```

### 1. 融合本体前向动力学与具身上下文的矢量量化 LAM

设跨源混合视频库由无动作标签视频集 $\mathcal{D} _ {\text{vid}}$（含人类操作与无标签机器人录像）及带本体状态记录的机器人轨迹集 $\mathcal{D} _ {\text{rob}}$ 组成。每条样本配有一个指示其身体形态的**具身上下文表征 $\mathbf{e} _ {\text{emb}}$**。给定间隔 $\Delta$ 帧的观测对 $(\mathbf{I} _ t, \mathbf{I} _ {t+\Delta})$，**逆动力学模型（IDM）** 提取连续运动潜向量 $\mathbf{u} _ t \in \mathbb{R}^{M \times d_z}$，并经大小为 $K = 32$ 的共享**矢量量化码本** $\mathcal{C} = \lbrace \mathbf{c} _ 1, \dots, \mathbf{c} _ {32} \rbrace$ 离散化为 $M$ 个隐动作词元 $\mathbf{z} _ t$：

$$\mathbf{u} _ {t} = f _ {\text{IDM}}\big(\mathbf{I} _ {t}, \mathbf{I} _ {t+\Delta}, \mathbf{e} _ {\text{emb}}\big), \qquad \mathbf{z} _ {t, m} = \arg\min _ {\mathbf{c} _ k \in \mathcal{C}} \big\Vert \mathbf{u} _ {t, m} - \mathbf{c} _ {k} \big\Vert _ {2}, \quad m \in \lbrace 1, \dots, M \rbrace$$

为了把这 $32$ 个码本原型牢牢锚定在物理可控制流形上，LAM 在常规**视觉前向动力学解码器** $f _ {\text{vis}}\big(\mathbf{I} _ t, \mathbf{z} _ t, \mathbf{e} _ {\text{emb}}\big) \mapsto \hat{\mathbf{I}} _ {t+\Delta}$ 旁，并联了一个仅在机器人轨迹（指示变量 $\mathbb{I} _ {\text{rob}} = 1$）上激活的**本体感知前向动力学解码器（Proprioceptive FDM）** $f _ {\text{prop}}\big(\mathbf{q} _ t, \mathbf{z} _ t, \mathbf{e} _ {\text{emb}}\big) \mapsto \hat{\mathbf{q}} _ {t+\Delta}$（关联本体关节/末端位姿与控制状态转移），联合最小化端到端训练目标（$\text{sg}[\cdot]$ 为直通梯度停止算子）：

$$\mathcal{L} _ {\text{LAM}} = \mathcal{L} _ {\text{vis}}\big(\hat{\mathbf{I}} _ {t+\Delta}, \mathbf{I} _ {t+\Delta}\big) + \mathbb{I} _ {\text{rob}} \cdot \lambda _ {\text{prop}} \, \mathcal{L} _ {\text{prop}}\big(\hat{\mathbf{q}} _ {t+\Delta}, \mathbf{q} _ {t+\Delta}\big) + \big\Vert \text{sg}[\mathbf{u} _ t] - \mathbf{z} _ t \big\Vert _ {2}^{2} + \beta \big\Vert \mathbf{u} _ t - \text{sg}[\mathbf{z} _ t] \big\Vert _ {2}^{2}$$

**两项机制的化学反应**：
- **$\lambda _ {\text{prop}} \mathcal{L} _ {\text{prop}}$ 的物理提纯作用**：如果 $\mathbf{z} _ t$ 只去编码背景窗帘晃动而漏掉了夹爪闭合，本体 FDM 就根本无法从 $(\mathbf{q} _ t, \mathbf{z} _ t)$ 预测出 $t+\Delta$ 时刻的真实夹爪状态 $\mathbf{q} _ {t+\Delta}$！由此产生的本体动力学惩罚梯度经 VQ 直通估计器直接倒逼 IDM 抑制背景干扰通道、聚焦机械臂/手部真实运动；而由于无标签人类视频与机器人数据**共享同一个 $K = 32$ 码本 $\mathcal{C}$**，人类手部动作特征也会自动吸附到已被机器人本体动力学锚定好的这 32 个运动基元上。
- **$\mathbf{e} _ {\text{emb}}$ 的跨身体解耦作用**：因为解码端显式已知当前身体类型 $\mathbf{e} _ {\text{emb}}$，共享码本 $\mathbf{z} _ t$ 只需专注于编码**与具体身体无关的抽象动作意图**（如“向目标俯冲并收拢抓握”），而把“二指平行合拢还是五指包络屈曲”的形态细节交给 $\mathbf{e} _ {\text{emb}}$ 去调制解码。

### 2. 隐动作专家（Latent Action Expert）与物理动作专家协同策略

完成 LAM 训练后，即可离线把大规模无动作标签视频与多本体机器人轨迹统一转化为带隐动作伪标签 $\mathbf{z} _ t^{\text{LAM}}$ 的预训练语料。在策略侧，villa-X 不再把隐动作当作一次性预训练丢弃头，而是构建显式的分层条件结构：
1. **隐动作专家（Latent Action Expert）**：接收 VLM 主干提取的视觉-语言上下文特征，预测未来时间窗的隐动作规划表征 $\hat{\mathbf{z}} _ t$（实验展示其甚至能在未见新本体上**零样本生成合理的隐动作计划**）；
2. **机器人物理动作专家（Robot Action Expert）**：同时以 VLM 多模态特征、当前机器人本体状态 $\mathbf{q} _ t$ 以及**隐动作专家输出的中间规划特征 $\hat{\mathbf{z}} _ t$** 为条件，生成高维连续可执行动作序列 $\hat{\mathbf{A}} _ t \in \mathbb{R}^{H \times d_a}$（无论是 7-DoF 平行夹爪臂还是 XArm + 12-DoF XHand 灵巧手）。

### 3. 最小数值手算算例：本体 FDM 如何拯救被背景光影劫持的 VQ 隐动作码本

用一组二维潜空间矢量量化手算，直观对比“纯像素重建 LAM”与“加了本体 FDM 的 villa-X”在面对背景光影扰动时的量化跳变：

设 IDM 提取的二维特征向量 $\mathbf{u} = [u _ {\text{grip}}, \, u _ {\text{bg}}]^{\top}$ 中，第一维 $u _ {\text{grip}}$ 代表夹爪闭合程度（画面中仅占十几个像素，但对应真实夹爪关节增量 $\Delta q _ {\text{grip}} = 1.0\text{ rad}$），第二维 $u _ {\text{bg}}$ 代表桌面大面积光影变化（画面中占上万像素，但对机器人关节增量为 $0$）。设当前 VQ 码本中有两个代表性原型：
- 原型 $\mathbf{c} _ 1 = [0.0, \, 1.5]^{\top}$：物理含义为“机械臂静止不动，仅背景阴影掠过”（本体 FDM 解码 $\Delta \hat{q} _ {\text{grip}}(\mathbf{c} _ 1) = 0.0\text{ rad}$）；
- 原型 $\mathbf{c} _ 2 = [0.8, \, 0.0]^{\top}$：物理含义为“夹爪执行关键闭合抓取，背景静止”（本体 FDM 解码 $\Delta \hat{q} _ {\text{grip}}(\mathbf{c} _ 2) = 0.8\text{ rad}$）。

现在来了一帧**夹爪正在闭合抓取、同时旁边有人走过投下阴影**的关键转移帧：
1. **纯像素重建 LAM 的量化灾难**：因像素损失高度敏感于大面积背景变化，未受本体约束的 IDM 原样保留大幅背景分量，输出 $\mathbf{u} _ t^{\text{vis}} = [0.7, \, 1.4]^{\top}$。计算其到两个码本原型的欧氏距离平方：
   - 到静止码 $\mathbf{c} _ 1$：$\lVert \mathbf{u} _ t^{\text{vis}} - \mathbf{c} _ 1 \rVert _ {2}^{2} = (0.7 - 0.0)^2 + (1.4 - 1.5)^2 = 0.49 + 0.01 = \mathbf{0.50}$；
   - 到抓取码 $\mathbf{c} _ 2$：$\lVert \mathbf{u} _ t^{\text{vis}} - \mathbf{c} _ 2 \rVert _ {2}^{2} = (0.7 - 0.8)^2 + (1.4 - 0.0)^2 = 0.01 + 1.96 = \mathbf{1.97}$。
   由于 $0.50 < 1.97$，VQ 查表无情地将这一关键抓取帧**错误量化为 $\mathbf{z} _ t = \mathbf{c} _ 1$（机械臂静止）**！预训练 VLM 学到这组伪标签后，到了抓取临界点便会原地发呆。
2. **引入 villa-X 本体 FDM（$\lambda _ {\text{prop}} \mathcal{L} _ {\text{prop}}$）后的特征重塑**：一旦误选 $\mathbf{c} _ 1$，本体 FDM 预测 $\Delta \hat{q} _ {\text{grip}} = 0.0$ 与真实本体传感器记录 $\Delta q _ {\text{grip}} = 0.8\text{ rad}$ 产生高达 $(0.8 - 0.0)^2 = 0.64$ 的直接动力学惩罚，直通梯度迫使 IDM 压制与关节运动无关的背景通道增益（例如将背景通道权重衰减至 $0.1\times$，使编码输出变为 $\mathbf{u} _ t^{\text{villa}} = [0.7, \, 0.14]^{\top}$）。重新查表核算距离平方：
   - 到静止码 $\mathbf{c} _ 1$：$(0.7 - 0.0)^2 + (0.14 - 1.5)^2 = 0.49 + 1.8496 = \mathbf{2.3396}$；
   - 到抓取码 $\mathbf{c} _ 2$：$(0.7 - 0.8)^2 + (0.14 - 0.0)^2 = 0.01 + 0.0196 = \mathbf{0.0296} \ll 2.3396$！
   量化结果稳稳翻转锁定到真实抓取动作码 $\mathbf{c} _ 2$。同时注意码本大小 $K = 32$ 意味着每个隐动作词元仅占 $\log _ 2 32 = \mathbf{5\text{ bits}}$ 信息容量——正是这道极窄的信息论瓶颈加上本体动力学监督，把冗余像素光流彻底挤出码本，只留下纯粹的操作运动原语。

---

## 关键实验与消融

villa-X 在两大主流闭环仿真基准（**[LIBERO](/papers/libero/)** 四套件与 **[SimplerEnv](/papers/simpler-env/)** 跨本体双平台）以及两套机械构型跨度极大的真机平台（**6-DoF Realman RM75 + 1-DoF Inspire 平行夹爪**、**XArm + 12-DoF XHand 五指灵巧手**）上与主流开源基座进行了全面实测对比。

### 1. LIBERO 四大仿真套件多任务成功率对比（原文核心仿真表，单位：%）

| 对比策略 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | **四套件总平均** |
| --- | :---: | :---: | :---: | :---: | :---: |
| [Diffusion Policy](/papers/diffusion-policy/) | — | — | — | — | $72.4\%$ |
| [Octo](/papers/octo/)-Base | $78.9\%$ | $85.7\%$ | $84.6\%$ | $51.1\%$ | $75.1\%$ |
| [OpenVLA](/papers/openvla/) (7B) | $84.7\%$ | $88.4\%$ | $79.2\%$ | $53.7\%$ | $76.5\%$ |
| **villa-X（本文）** | **$97.5\%$** | **$97.0\%$** | **$91.5\%$** | **$74.5\%$** | **$90.1\%$（$+13.6$）** |

### 2. SimplerEnv 跨机器人闭环评测与双真机灵巧迁移汇总

| 评测平台与任务套件 | 评估规模设置 | **villa-X 核心结果与消融发现** |
| --- | --- | --- |
| **SIMPLER — Google Robot** | 视觉匹配 4 大任务族（300 / 240 / 216 / 108 次 Rollout） | **平均成功率达 $77.7\%$**，全面领先 OpenVLA、Octo、RT-1-X、[SpatialVLA](/papers/spatialvla/)、GR00T 及去隐动作消融变体 |
| **SIMPLER — WidowX** | 4 项跨桌面操作任务（每任务 240 次 Rollout） | **平均成功率达 $62.5\%$**，证明同一隐动作预训练基座具备强跨臂迁移性 |
| **真机 — Realman RM75 夹爪臂** | 375 条遥操作轨迹微调，5 项任务（`Pick-in/out`, `Stack/Unstack`, `Push`） | 在常规布局与未见物体颜色/摆放泛化测试中均显著优于无隐动作基线与 GR00T |
| **真机 — XArm + 12-DoF XHand** | 4,000 条轨迹 / 13 类别，测 `Cube Stacking`, `Cup Upright`, `Water Pouring`, `Ball Flicking` | 成功驾驭 **12 自由度多指灵巧手**完成扶正水杯、倾倒液体与弹球等高动态精细手内控制 |

**消融硬证据**：原文通过对比去掉 `Extra Proprio FDM`、去掉 `Embodiment Context` 以及在微调阶段屏蔽 `Latent Action Expert` 的消融变体证实：① 加入本体 FDM 后，LAM 提取的隐动作在 LIBERO 下游动作回归上的 $L_1$ 预测误差显著下降；② 保留 `Latent Action Expert` 在推理期先生成隐动作规划草图再解码物理动作，比直接从 VLM 跳到底层动作专家具有更稳健的长程成功率（如 `LIBERO-Long` 达 **$74.5\%$** vs OpenVLA $53.7\%$）。

---

## 失效边界与工程代价

1. **剧烈晃动的第一人称野外视频（Moving-Camera Ego-Motion）混杂残余**：在无本体传感器记录（$\mathbb{I} _ {\text{rob}} = 0$）的人类第一人称移动拍摄视频（如头戴相机剧烈转头走动）中，全局相机光流远大于手部局部操作位移；若无显式相机位姿补偿，IDM 仍会将部分视角平移误编码进隐动作词元。
2. **纯运动学视觉变化无法编码不可见接触力与阻抗刚度**：32 码本隐动作只能刻画帧与帧之间的**几何位移变化**，看不见“擦拭桌面施加了 $5\text{ N}$ 还是 $20\text{ N}$ 正压力”或“轴孔过盈配合时的柔顺力矩”。高刚度富接触装配依然高度仰仗目标真机自身的带力位标签微调轨迹。
3. **三段式训练流水线与双专家串联推理开销**：工程复现需要先训增强 LAM、离线全量抽伪标签预训 ViLLA、再后训练微调具体本体，训练链路长于直接端到端 VLA；同时在线推理需串联经过 VLM 主干、隐动作专家与物理动作专家，单步推理延迟与显存占用高于单专家极简模型（如 [SmolVLA](/papers/smolvla/)）。
4. **短时域隐动作不等于高层符号任务规划器**：隐动作词元主要覆盖未来数帧（$t \to t+\Delta$）的短时域运动趋势草图；面对跨房间长时序逻辑推理与失败重规划，仍需依赖 VLM 自身的语言思维链或外部高层规划模块。

---

## 技术谱系与导读关联

- **教程主线锚点**：完美贯通 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（利用无标注视频突破 VLA 动作数据瓶颈）、[Ch15: 具身世界模型与动力学学习](../guide/ch15-world-models.md)（IDM 逆动力学 + FDM 前向动力学联合表征）、[Ch17: Sim-to-Real 与跨本体迁移](../guide/ch17-sim-to-real.md) 及 [Ch21: 具身数据集全景](../guide/ch21-datasets.md)。
- **“隐动作与跨本体通用动作中间层”谱系坐标**：
  - **[Genie](/papers/genie/)**：在二维游戏与通用视频上开创了无监督时空 VQ 隐动作（Latent Action Model）生成可交互世界模型的范式，但纯靠像素重建缺乏机器人本体动力学锚定；
  - **[Universal Actions](/papers/universal-actions/) & [X-VLA](/papers/x-vla/)**：分别从跨本体共享动作空间与软提示跨身体适配切入多形态泛化；**villa-X** 则把 **本体感知 FDM + 显式具身上下文 $\mathbf{e} _ {\text{emb}}$** 注入 VQ 隐动作学习，打通了从人类视频、平行夹爪一路迁移至 12-DoF XHand 多指灵巧手的预训练闭环；
  - **[VQ-BeT](/papers/vq-bet/) & [DuoCore-FS](/papers/fast-slow-vla/)**：均借力矢量量化（VQ / RVQ）码本离散化动作流形，区别在于后两者量化的是**已有真值物理动作标签**，而 **villa-X** 量化的是**连动作标签都没有的跨源视频帧间动力学**。

---

## 原文信息

```bibtex
@article{chen2025villax,
  title   = {villa-X: Enhancing Latent Action Modeling in Vision-Language-Action Models},
  author  = {Chen, Xiaoyu and Wei, Hangxing and Zhang, Pushi and Zhang, Chuheng and Wang, Kaixin and Guo, Yanjiang and Chen, Jianyu and Bian, Jiang},
  journal = {arXiv preprint arXiv:2507.23682},
  year    = {2025},
  url     = {https://arxiv.org/abs/2507.23682}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2507.23682](https://arxiv.org/abs/2507.23682)
- **PDF 链接**：[https://arxiv.org/pdf/2507.23682](https://arxiv.org/pdf/2507.23682)
- **Microsoft Research 官方项目主页**：[https://microsoft.github.io/villa-x/](https://microsoft.github.io/villa-x/)
