---
title: "Trace-Focused Diffusion Policy for Multi-Modal Action Disambiguation in Long-Horizon Robotic Manipulation"
slug: trace-focused-diffusion-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2602.07388"
venue: arXiv
year: 2026
era: frontier
num: 190
generated_at: 2026-07-15
---

# TF-DP：基于图像空间历史轨迹投影与聚焦场渲染的长程动作消歧扩散策略

## 核心贡献（TL;DR）

**TF-DP（Trace-Focused Diffusion Policy）**（Hu et al., `arXiv:2602.07388`）精准定义并解决了单一扩散策略在长程循环操作中的核心顽疾——**多模态动作阶段歧义（Multi-Modal Action Ambiguity, $\text{MA}^{2}$）**：当同一视觉画面在不同任务阶段重复出现但要求截然不同的下一步动作时，仅看瞬时观测的马尔可夫策略必然随机猜错。TF-DP 不借助外部 LLM 规划器，也不拼接高显存开销的历史动作序列，而是将机械臂末端执行器的**三维历史运动轨迹实时投影回二维全局相机平面生成轨迹图（Execution Trace）**，并进一步渲染出连续空间衰减的**轨迹聚焦场（Trace-Focused Field, TFF）**抑制背景视觉杂波。在三项典型 $\text{MA}^{2}$ 真机长程任务上，TF-DP 将平均成功率从原版 [Diffusion Policy](/papers/diffusion-policy/) 的 **11.11%** 大幅拉升至 **91.67%**（绝对提升 **+80.56%**），在强背景视觉干扰下从 **2.78%** 跃升至 **88.89%**（绝对提升 **+86.11%**），而单次推理耗时仅增加 **6.4%**（TFF 渲染仅需 **1.2 ms**）。

---

## 场景与核心痛点

原版 [Diffusion Policy](/papers/diffusion-policy/) 默认只回看最近 $T _ {o} = 2$ 帧观测（约 $0.2\text{ s}$），隐含了严格的**短时马尔可夫假设**：当前该做什么完全由眼前这一瞬间的画面决定。但在真实长程顺序操作中，这一假设频繁失效：

1. **长程非马尔可夫阶段歧义（$\text{MA}^{2}$）导致单策略死锁或乱序**：考虑两个典型真机场景——① **顺序敲击键盘**（按顺序敲击 `Space → 字母键 → Space → Delete`）：每当机械臂敲完前一个键抬手回到键盘正上方待命时，瞬时相机画面与关节角几乎一模一样，但第一次悬停后该去敲字母键，第二次悬停后必须去敲 `Delete`；② **多方块交替归位 / 多层抽屉依次取放**：第一个方块放完回到桌面中心后，眼前画面与刚起步阶段高度重合。无历史记忆的 Diffusion Policy 在该状态下会把“第一阶段动作”和“第二阶段动作”当成同一状态下的双峰分布随机掷硬币（真机实测平均成功率仅 **`11.11%`**，常陷入无限循环重复第一阶段）。
2. **粗暴拼接历史帧/历史动作（DP-HistAct）又重又笨**：直观补救办法是把过去几十乃至几百步的历史动作或历史图像 token 全部拼进条件编码器。论文实测 **DP-HistAct** 基线发现：一来序列长度随任务时长线性膨胀，导致**训练显存暴涨 +107%、推理耗时增加 +36%**；二来一维历史关节向量与二维卷积视觉特征缺乏空间几何对齐，网络根本学不会“过去走过的三维坐标对应当前画面里的哪块区域”，真机成功率反而跌至 **`8.33%`**，且背景一旦混入干扰杂物更是全军覆没。

---

## 方法拆解

TF-DP 的核心洞察极富几何美感：**与其用几百个时序 token 硬塞历史，不如把机械臂末端从任务开始到现在走过的三维空间路径，像“荧光笔迹”一样按相机标定矩阵直接画在当前全局相机画面上——画面像素维度 $H \times W$ 恒定不变（$O(1)$ 空间复杂度），既一目了然区分了执行阶段，又天然与视觉卷积骨干逐像素空间对齐**。

### 1. 在线轨迹累积、二维投影与聚焦场调制张量数据流

以挂载全局外部相机 $\mathbf{I} _ {\text{global}}^{t}$、侧视相机 $\mathbf{I} _ {\text{side}}^{t}$ 与腕部相机 $\mathbf{I} _ {\text{wrist}}^{t}$ 的单臂操作平台为例：

```text
机械臂关节编码器正运动学 FK ──► 当前时刻末端三维坐标 p_t^ee = (X_t, Y_t, Z_t)^T ∈ R^3
  │
  ▼ Step 1 [闭环历史轨迹增量累积]: H_t = H_{t-1} ∪ {p_t^ee} = {p_1^ee, p_2^ee, ..., p_t^ee}
历史三维点序列 H_t (从 episode 起点 τ=1 累积至当前步 t)
  │
  ▼ Step 2 [3D → 2D 针孔相机几何投影]: 利用基座到全局相机外参 [R_c|t_c] 与内参 K_c 映射像素坐标 u_τ = π(p_τ^ee)
  ├──► 显式二维执行轨迹图 I_trace^t: [H, W, 3] (按时间顺序绘制历史运动笔迹，编码阶段先后顺序!)
  │
  └──► Step 3 [轨迹聚焦场渲染 TFF (~1.2 ms)]: 以历史轨迹像素集为中心渲染连续高斯能量场 F_t ∈ [0, 1]^{H × W}
         │
         ▼ 逐像素空间调制原始全局图像: Ĩ_global^t = I_global^t ⊙ F_t (高亮历史交互作业区，压暗无关背景杂物!)
Step 4 [构造执行历史感知观测元组 Õ_t]:
  { 增强全局图 Ĩ_global^t, 显式轨迹图 I_trace^t, 侧视图 I_side^t, 腕部图 I_wrist^t, 当前末端位姿 p_t^ee }
         │
         ▼ 单一条件 Diffusion Policy 去噪网络 ε_θ(A_t^k, k, Õ_t) (整体推理耗时仅比原版 DP +6.4%!)
输出阶段消歧后的连续动作块 A_t^0: [T_p, D_a] ──► 执行并触发 t ← t+1 闭环刷新 H_{t+1}
```

### 2. 核心数学公式：三维轨迹图像投影与轨迹聚焦场（TFF）

**（1）末端历史轨迹增量维护与相机平面投影**

在每个闭环执行步 $t$，由机器人运动学正解实时读取末端执行器（End-Effector）在世界/基座坐标系下的三维位置 $\mathbf{p} _ {t}^{\text{ee}} \in \mathbb{R}^{3}$，按集合递推维护从回合起点以来的离散执行历史：

$$\mathcal{H} _ {t} = \mathcal{H} _ {t-1} \cup \lbrace \mathbf{p} _ {t}^{\text{ee}} \rbrace = \lbrace \mathbf{p} _ {\tau}^{\text{ee}} \mid 1 \le \tau \le t \rbrace$$

设全局外部相机的内参矩阵为 $\mathbf{K} _ {c} \in \mathbb{R}^{3 \times 3}$，世界系到全局相机系的外参变换为 $(\mathbf{R} _ {c}, \mathbf{t} _ {c}) \in SE(3)$。定义三维空间到二维图像像素平面的透视投影算子 $\pi: \mathbb{R}^{3} \to \mathbb{R}^{2}$，将每个历史三维点 $\mathbf{p} _ {\tau}^{\text{ee}}$ 映射为图像像素坐标 $\mathbf{u} _ {\tau} = (u _ {\tau}, v _ {\tau})^{\top}$：

$$z _ {\tau} \begin{bmatrix} u _ {\tau} \cr  v _ {\tau} \cr  1 \end{bmatrix} = \mathbf{K} _ {c} \left( \mathbf{R} _ {c} \mathbf{p} _ {\tau}^{\text{ee}} + \mathbf{t} _ {c} \right), \qquad \pi\left(\mathbf{p} _ {\tau}^{\text{ee}}\right) = \begin{bmatrix} u _ {\tau} \cr  v _ {\tau} \end{bmatrix}$$

将有序点列 $\lbrace \pi(\mathbf{p} _ {1}^{\text{ee}}), \dots, \pi(\mathbf{p} _ {t}^{\text{ee}}) \rbrace$ 光栅化渲染到与全局相机同尺寸的画布上，即得到显式轨迹图 $\mathbf{I} _ {\text{trace}}^{t} \in \mathbb{R}^{H \times W \times 3}$。即便两帧原始场景图 $\mathbf{I} _ {\text{global}}^{t _ {1}} = \mathbf{I} _ {\text{global}}^{t _ {2}}$ 完全重合，只要历史走过的路径不同，$\mathbf{I} _ {\text{trace}}^{t _ {1}} \neq \mathbf{I} _ {\text{trace}}^{t _ {2}}$ 就彻底打破了非马尔可夫观测歧义。

**（2）轨迹聚焦场（Trace-Focused Field, TFF）连续空间能量调制**

仅有细线状的 $\mathbf{I} _ {\text{trace}}^{t}$ 在干净桌面上已经能消解阶段歧义（成功率从 `11.11%` 升至 `72.22%`），但一旦桌面背景放入鲜艳的干扰杂物，卷积视觉编码器仍容易被未访问区域的背景纹理分心。为此，TF-DP 将离散投影轨迹点集扩展为覆盖全图的**二维连续空间能量场 $\mathcal{F} _ {t}(\mathbf{u}) \in (0, 1]$**（对任意图像像素坐标 $\mathbf{u} = (u, v)^{\top}$，以标准差 $\sigma$ 控制轨迹周围的聚焦辐射半径）：

$$\mathcal{F} _ {t}(\mathbf{u}) = \max _ {\mathbf{p} _ {\tau}^{\text{ee}} \in \mathcal{H} _ {t}} \exp\left( -\frac{\big\Vert \mathbf{u} - \pi(\mathbf{p} _ {\tau}^{\text{ee}}) \big\Vert _ {2}^{2}}{2\sigma^{2}} \right)$$

随后用该聚焦场对原始全局视角图像做空间注意力调制（或加底数混合保留微弱全局轮廓），生成抗干扰增强视图 $\tilde{\mathbf{I}} _ {\text{global}}^{t} = \mathbf{I} _ {\text{global}}^{t} \odot \mathcal{F} _ {t}$。最后，条件扩散去噪网络在增强多模态观测 $\tilde{\mathbf{O}} _ {t}$ 下优化噪声预测目标：

$$\mathcal{L} _ {\text{TF-DP}}(\theta) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\tilde{\mathbf{O}} _ {t}, \mathbf{A} _ {t}^{0})} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}, k, \tilde{\mathbf{O}} _ {t}\right) \Big\Vert _ {2}^{2}$$

### 3. 最小手算算例：同一悬停画面下的阶段消歧与背景杂波指数衰减

在 $224 \times 224$ 分辨率全局视图下取聚焦半径 $\sigma = 25\text{ px}$（即 $2\sigma^{2} = 1250\text{ px}^{2}$），考察“先把物块去右侧敲击/放置点 $(180, 112)$，退回中心待命点 $(112, 112)$，再去左侧点 $(44, 112)$”的两阶段循环：
1. **阶段消歧对比**：
   - 在**第一阶段起点 $t _ {1} = 10$**：机械臂刚从初始上方 $(112, 40)$ 移至中心 $(112, 112)$。此时右侧区域像素 $\mathbf{u} _ {\text{right}} = (180, 112)$ 离历史轨迹最近点 $(112, 112)$ 的距离为 $68\text{ px}$，聚焦场强度仅为 $\mathcal{F} _ {t _ {1}}(\mathbf{u} _ {\text{right}}) = \exp(-68^{2} / 1250) = \exp(-3.699) \approx \mathbf{0.025}$，轨迹图右侧空白，策略确定无疑地生成**向右动作**；
   - 在**第二阶段中继点 $t _ {2} = 65$**：机械臂已完成右侧操作并退回完全相同的中心位姿 $(112, 112)$！瞬时本体位姿与腕部图像跟 $t _ {1}$ 分毫不差，但由于 $\mathcal{H} _ {65}$ 包含刚走过的右侧顶点 $\pi(\mathbf{p} _ {40}^{\text{ee}}) = (180, 112)$，此处场强跳变为 $\mathcal{F} _ {t _ {2}}(\mathbf{u} _ {\text{right}}) = \exp(0 / 1250) = \mathbf{1.000}$，且 $\mathbf{I} _ {\text{trace}}^{65}$ 清晰印着中心至右侧的往返折线——策略立刻识别“右半场已完工”，100% 切换至**向左动作**。
2. **背景杂物抑制核算**：此时若实验员在桌面左下角 $\mathbf{u} _ {\text{clutter}} = (20, 205)$ 突然扔进一个色彩鲜艳的干扰玩具，该像素距离全程历史轨迹最近点 $(112, 112)$ 的欧氏距离为 $\sqrt{(20 - 112)^{2} + (205 - 112)^{2}} = \sqrt{8464 + 8649} \approx 130.8\text{ px}$。代入 TFF 公式得衰减系数：
   $$\mathcal{F} _ {t _ {2}}(\mathbf{u} _ {\text{clutter}}) = \exp\left(-\frac{17113}{1250}\right) = \exp(-13.69) \approx \mathbf{1.13 \times 10^{-6}}$$
   干扰玩具的高频彩色纹理在进入 ResNet 卷积核之前就被直接压制了百万倍，彻底免疫背景扰动！

---

## 关键实验与消融

由于现有公开仿真基准很少专门隔离测试“跨阶段视觉完全重影”的 $\text{MA}^{2}$ 陷阱，作者搭建了三项极具代表性的真机长程循环操作基准：**Task 1（Place Cube 多阶段方块往返放置）**、**Task 2（Press Keyboard 多键循环顺序敲击，如空格与删除键交替切换）** 以及 **Task 3（Pick & Place Cubes from Drawers 多抽屉顺序取放方块）**。

### 1. 标准长程 $\text{MA}^{2}$ 环境与背景视觉干扰下的真机成功率（核对自原文 Table 1 & Table 2）

| 评测条件 | 策略变体 | Task 1 (Place Cube) | Task 2 (Press Keyboard) | Task 3 (Drawers Pick & Place) | **三任务平均成功率** | 相对原版 DP 增益 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **标准 $\text{MA}^{2}$ 桌面**（Table 1） | **DP**（原版无长历史扩散策略） | 16.67% | 8.33% | 8.33% | 11.11% | 基线 |
| | **DP-HistAct**（直接拼接历史动作序列） | 8.33% | 16.67% | 0.00% | 8.33% | -2.78% |
| | **TF-DP (trace only)**（仅加二维轨迹图） | 75.00% | 75.00% | 66.67% | 72.22% | +61.11% |
| | **Full TF-DP（轨迹图 + TFF 聚焦场）** | **91.67%** | **100.00%** | **83.33%** | **91.67%** | **+80.56%** |
| **强背景视觉杂物干扰**（Table 2） | **DP**（原版扩散策略） | 0.00% | 0.00% | 8.33% | 2.78% | 基线 |
| | **TF-DP (trace only)**（仅加二维轨迹图） | 50.00% | 66.67% | 58.33% | 58.33% | +55.55% |
| | **Full TF-DP（轨迹图 + TFF 聚焦场）** | **91.67%** | **91.67%** | **83.33%** | **88.89%** | **+86.11%** |

实验数据链条严丝合缝（注：$91.67\\% - 11.11\\% = \mathbf{80.56\\%}$，$88.89\\% - 2.78\\% = \mathbf{86.11\\%}$，与论文摘要汇报的增益精确吻合到小数点后两位）：
1. **单靠二维轨迹投影就能把死锁任务救活**：从 DP 的 `11.11%` 到 `TF-DP (trace only)` 的 **`72.22%`**，直接证明“把三维运动历史画回二维图像空间”比一维动作拼接（DP-HistAct `8.33%`）有效一个数量级。
2. **TFF 聚焦场在杂乱干扰下立下决定性战功**：引入桌面背景视觉干扰后，仅靠细线轨迹的 `TF-DP (trace)` 从 `72.22%` 掉至 `58.33%`（掉了近 14 个百分点），而加上连续高斯聚焦场压制背景的 **Full TF-DP** 稳守 **`88.89%`**（反超 `trace-only` 达 **+30.56 个百分点**）。

### 2. 算力、显存与实时延迟开销对比

- **极轻量的常数级开销**：相比原版 Diffusion Policy，Full TF-DP 仅增加 **18% GPU 显存**（多一路轨迹图编码通道），每次动作块预测仅多花 `0.02 s`，其中 **TFF 高斯场渲染仅耗时 `1.2 ms`**，端到端总运行时间仅微增 **+6.4%**，且开销**不随任务步数增长而膨胀**。
- **对比 DP-HistAct 的代际优势**：DP-HistAct 拼接历史动作导致**训练显存暴增 +107%、推理耗时增加 +36%**，却仍因缺乏空间对齐而全线溃败。

---

## 失效边界与工程代价

1. **“末端走过 $\neq$ 任务做成”的接触状态盲区（Slip & Failure Blindness）**：执行轨迹 $\mathcal{H} _ {t}$ 只忠实记录了**机械臂夹爪在三维空间去过哪里**，并不记录**物体是否真的被抓牢或按键是否真的触发微动开关**！如果在第一阶段抓抽屉里的光滑方块时半路滑脱掉落，末端轨迹依然完美画出了“进抽屉 $\to$ 移到目标区”的笔迹，TF-DP 会误以为第一阶段已成功并强行切入第二阶段，缺乏基于力触觉或物体状态确认的闭环纠错能力。
2. **TFF 对“未访问远端新目标”的过度压暗副作用**：公式 $\tilde{\mathbf{I}} _ {\text{global}}^{t} = \mathbf{I} _ {\text{global}}^{t} \odot \mathcal{F} _ {t}$ 会把远离历史运动路径的区域大幅压暗。这对抑制背景杂物极有效，但如果长程任务的下一阶段需要机械臂**首次前往画面另一端从未踏足过的新区域寻找随机摆放的小目标**，过窄的 $\sigma$ 可能会把真正需要看的新目标连同背景杂物一起屏蔽掉。
3. **超长重复循环的“画布涂满饱和”效应**：若任务在同一狭窄工作区内往复循环数十次（如连续擦拭或分拣 30 个零件），无时间遗忘因子的累积集合 $\mathcal{H} _ {t}$ 会把整张画布涂满（全工作区 $\mathcal{F} _ {t}(\mathbf{u}) \to 1$），导致后期阶段笔迹互相覆盖难以分辨（工程改进需引入指数时间衰减窗或分段颜色编码）。
4. **严格依赖固定全局相机外参标定**：3D 到 2D 投影算子 $\pi(\cdot)$ 要求全局相机与机器人基座之间的外参 $[\mathbf{R} _ {c} \mid \mathbf{t} _ {c}]$ 固定且标定精准；相机支架一旦发生磕碰偏移，画在图上的轨迹就会与真实桌面物体错位，误导卷积空间对齐。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇补齐了 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 在**非马尔可夫长程历史记忆建模**上的关键短板（原版 DP $T _ {o} = 2$ 观测窗的直接扩展）。
- **与站内视觉轨迹/记忆策略的横向关联**：
  - **对比 [RT-Trajectory](/papers/rt-trajectory/) 与 [TraceVLA](/papers/tracevla/)**：RT-Trajectory 用高层模型在图上画**未来目标轨迹草图**指挥底层策略往哪走；TF-DP 与 TraceVLA 则是把**过去已执行的历史运动轨迹**画回图像给当前策略做阶段定位与状态消歧（一个画未来当指令，一个画过去当记忆）；
  - **对比 [SDP](/papers/primitive-skill-diffusion-policy/)**：SDP 靠高层语言指令 + 当前画面路由出当前短程技能，但如果两阶段画面相同且只给一句总指令，无历史输入的路由器同样会遭遇 $\text{MA}^{2}$ 歧义——将 TF-DP 的二维历史轨迹通道接入 SDP 式的分层扩散器，正是通向可靠长程操作系统的自然组合。

### 原文与开源链接

- **arXiv**：[2602.07388](https://arxiv.org/abs/2602.07388)
- **项目主页**：[ntumars.github.io/project/TFDP](https://ntumars.github.io/project/TFDP)

```bibtex
@article{hu2026tracefocused,
  title   = {Trace-Focused Diffusion Policy for Multi-Modal Action Disambiguation in Long-Horizon Robotic Manipulation},
  author  = {Hu, Yuxuan and Chen, Xiangyu and Zhou, Chuhao and Liu, Yuxi and Li, Gen and Jia, Jindou and Yang, Jianfei},
  journal = {arXiv preprint arXiv:2602.07388},
  year    = {2026}
}
```
