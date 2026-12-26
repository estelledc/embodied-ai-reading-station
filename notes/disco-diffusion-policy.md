---
title: "DISCO: Language-Guided Manipulation with Diffusion Policies and Constrained Inpainting"
slug: disco-diffusion-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2406.09767"
venue: arXiv
year: 2024
era: frontier
num: 187
generated_at: 2026-07-15
---

# DISCO：基于 VLM 语义关键帧与分布受限补全的零样本语言引导扩散策略

## 核心贡献（TL;DR）

**DISCO**（Hao et al., `arXiv:2406.09767`）提出了一套**零样本开放词汇（Zero-Shot Open-Vocabulary）**语言引导机器人操作框架，无需收集昂贵的语言标注遥操作轨迹，即可将现成视觉-语言大模型（GPT-4V / GPT-4o）的开放语义理解力嫁接给已训练好的无语言条件 [Diffusion Policy](/papers/diffusion-policy/)。系统先由 VLM 从多视角图像中推理子步骤并标定粗粒度三维动作关键帧（3D Action Keyframes），再在反向去噪采样中引入**受限轨迹补全优化（Constrained Inpainting Optimization）**：在最小化关键帧偏离距离 $\mathcal{D}^{\text{key}}$ 的同时，通过扩散模型自身的负对数似然先验项 $\mathcal{D}^{\text{dist}}$ 阻止轨迹滑出可行动作流形。在长程语言基准 **CALVIN（`ABC → D` 平均连续完成 `3.57` 个子任务）**、Franka Kitchen 开放指令泛化（最高 **94%** vs 朴素补全 **0%**）及真机杂乱场景零样本抓取（**30%** vs 朴素补全 **0%**）上均显著优于微调语言条件基线与标准扩散补全。

---

## 场景与核心痛点

真实家庭与工业辅助场景中，人类下达的自然语言指令往往包含训练集从未见过的开放物体名称、局部几何部位与空间避障约束，例如 *“避开中间的易拉罐，从右侧握住马克杯把手提起来”*。要把这类开放语言转化成安全可执行的电机控制轨迹，现有两条主流路线陷入两难：

1. **端到端语言条件扩散策略受困于标注数据稀缺**：直接在 $(\mathbf{O} _ {t}, l) \to \mathbf{A} _ {t}$ 配对数据上训练条件扩散网络，一旦测试指令换了句式、空间方位词或未见物体组合（Unseen Instructions），文本嵌入掉出训练分布，Franka Kitchen 上的成功率会从已见指令的 `96%–100%` 暴跌至 **`6%–24%`**。
2. **VLM 直接画轨迹缺乏动力学可行性，而标准扩散补全（Vanilla Inpainting）会被粗略关键帧拖入死区**：GPT-4o 等通用 VLM 能准确认出“易拉罐右侧”和“杯柄像素区域”，但不懂机械臂逆运动学奇异位形、碰撞包络与接触速度平滑性。如果借用图像补全（如 RePaint）里的标准扩散 Inpainting 机制——在每步反向去噪中**硬性将特定时刻的动作替换为 VLM 投射出的三维关键帧坐标**——只要 VLM 标点存在 $3\text{--}5\text{ cm}$ 的深度偏差（例如落入桌面内部或超出示范工作空间），强行贴合该分布外（Out-Of-Distribution, OOD）关键帧就会撕裂整段动作序列的物理平滑性，导致真机未见指令抓取成功率直接归零（**`0%`**）。

---

## 方法拆解

DISCO 的核心设计哲学是**承认 VLM 给出的空间关键点只是带误差的“粗略路标”，让底层 Diffusion Policy 学到的高密度运动先验（Learned Motion Prior）拥有一票否决权**。整套零样本推理由前端三级语义关键帧提取与后端流形受限补全采样串联而成。

### 1. 语义关键帧提取与受限扩散补全张量数据流

以多视角 RGB-D 桌面机械臂系统（预测视野 $T _ {p}$ 步、单步末端动作维度 $D _ {a}$：三维位置 + 姿态 + 夹爪开合）为例：

```text
开放语言指令 l ("avoid the can and pick up the mug") + 多视角图像观测 O_t (RGB-D + 相机标定参数)
  │
  ├─► Step 1 [任务语义拆解]: 现成 VLM (GPT-4o) 推理离散子阶段序列 {s_1, ..., s_M} (如 "右绕接近" → "抓握杯柄")
  │
  ├─► Step 2 [2D 关键点锚定]: VLM 在多视角图像上标定离散像素点 u_m = (u_m, v_m) (实测标离散点远比让 VLM 画连续路径可靠!)
  │
  └─► Step 3 [3D 动作关键帧映射]: 多视角深度三角化 / 外参反投影 + 夹爪状态对齐
        └──► 稀疏目标动作关键帧张量 τ^key: [T_p, D_a] + 二值时间掩码 M ∈ {0, 1}^{T_p × D_a} (仅关键帧步 M=1)
                                                    │
高斯白噪声轨迹 τ^N ~ N(0, I): [B, T_p, D_a]         │ (绝不直接做 M⊙τ^key 硬替换!)
  │                                                 ▼
  └──► 反向扩散去噪循环 i = N ... 1 (复用无语言预训练 Diffusion Policy 噪声网络 ε_θ(τ^i, i, O_t)):
         ├─ ① 标准反向去噪步: τ̂^{i-1} = DenoiseStep(τ^i, ε_θ(τ^i, i, O_t))
         └─ ② 受限补全梯度修正 (Eq. 10–14):
               同时下降【关键帧贴合误差 D^key】与【动作先验负对数似然惩罚 λ·D^dist】
               τ^{i-1} ← τ̂^{i-1} - γ_i · ∇_{τ} [ || M ⊙ (τ - τ^{key,i-1}) ||_2^2 + λ · D^dist(τ; ε_θ) ]
  ▼ i = 0
既贴合语言空间意图、又严格留在高似然可执行流形内的平滑动作序列 τ^0: [B, T_p, D_a]
```

### 2. 核心数学公式：从硬替换补全到负对数似然受限优化

设完整动作轨迹序列为 $\boldsymbol{\tau} \in \mathbb{R}^{T _ {p} \times D _ {a}}$，二值掩码矩阵 $\mathbf{M} \in \lbrace 0, 1 \rbrace^{T _ {p} \times D _ {a}}$ 标记由 VLM 指定关键帧的已知分量（已知处 $M _ {t, d} = 1$，其余待补全步 $M _ {t, d} = 0$）。

**（1）为什么朴素扩散补全（Vanilla Inpainting）遇到噪声关键帧必崩**

在标准扩散补全中，每当从噪声步 $i$ 去噪至 $i - 1$ 时，算法强制用前向加噪后的 VLM 关键帧 $\boldsymbol{\tau}^{\text{key}, i-1} = \sqrt{\bar{\alpha} _ {i-1}} \boldsymbol{\tau}^{\text{key}} + \sqrt{1 - \bar{\alpha} _ {i-1}} \boldsymbol{\epsilon}$ 覆盖掩码位：

$$\boldsymbol{\tau} _ {\text{vanilla}}^{i-1} = \mathbf{M} \odot \boldsymbol{\tau}^{\text{key}, i-1} + (\mathbf{1} - \mathbf{M}) \odot \hat{\boldsymbol{\tau}} _ {\theta}^{i-1}$$

当 $\boldsymbol{\tau}^{\text{key}}$ 落在训练示教分布支持集之外（$p _ {\text{data}}(\boldsymbol{\tau}^{\text{key}} \mid \mathbf{O} _ {t}) \approx 0$）时，被强行钉死的已知分量与无条件去噪网络预测的邻近步 $(\mathbf{1} - \mathbf{M}) \odot \hat{\boldsymbol{\tau}} _ {\theta}^{i-1}$ 之间产生剧烈的不连续跳变，去噪网络在未见过的 OOD 输入上输出失控梯度，整条轨迹彻底崩坏。

**（2）DISCO 受限补全目标函数与梯度更新（原文 Section IV, Eq. 10–14）**

DISCO 将关键帧引导改写为**带数据流形支持度约束的软优化问题**：寻找一条动作轨迹，使其在掩码位置尽可能靠近 VLM 关键帧（最小化关键帧距离 $\mathcal{D}^{\text{key}}$），但整条轨迹在扩散模型学到的示教分布下的**负对数似然距离 $\mathcal{D}^{\text{dist}}$** 不得越过分布外阈值 $\delta$：

$$\min _ {\boldsymbol{\tau}}   \mathcal{D}^{\text{key}}\left(\boldsymbol{\tau}, \boldsymbol{\tau}^{\text{key}}\right) \qquad \text{s.t.} \qquad \mathcal{D}^{\text{dist}}\left(\boldsymbol{\tau} \mid \mathbf{O} _ {t}\right) \le \delta$$

其中两项度量在扩散步 $i$ 上具体实例化为：
- **关键帧贴合项**：$\mathcal{D}^{\text{key}}(\boldsymbol{\tau}^{i}) = \big\Vert \mathbf{M} \odot \big(\hat{\boldsymbol{\tau}} _ {0}(\boldsymbol{\tau}^{i}) - \boldsymbol{\tau}^{\text{key}}\big) \big\Vert _ {2}^{2}$（或同尺度加噪关键帧残差 $\Vert \mathbf{M} \odot (\boldsymbol{\tau}^{i} - \boldsymbol{\tau}^{\text{key}, i}) \Vert _ {2}^{2}$），衡量生成轨迹在指定阶段与 VLM 空间语义锚点的欧氏距离；
- **分布支持度约束项（Negative Log-Likelihood Prior）**：由于扩散模型的噪声预测网络满足 $\boldsymbol{\epsilon} _ {\theta}(\boldsymbol{\tau}^{i}, i, \mathbf{O} _ {t}) \approx -\sqrt{1 - \bar{\alpha} _ {i}} \nabla _ {\boldsymbol{\tau}^{i}} \log p _ {i}(\boldsymbol{\tau}^{i} \mid \mathbf{O} _ {t})$，轨迹偏离高密度示范流形越远，去噪残差范数（对应负对数似然上界 $\mathcal{D}^{\text{dist}}(\boldsymbol{\tau}^{i})$）越大。引入拉格朗日乘子与步长权重 $\gamma _ {i} > 0$，在每个反向去噪步执行受限梯度投影修正：

$$\boldsymbol{\tau}^{i-1} \leftarrow \hat{\boldsymbol{\tau}} _ {\theta}^{i-1} - \gamma _ {i} \nabla _ {\boldsymbol{\tau}^{i}} \Big[ \mathcal{D}^{\text{key}}(\boldsymbol{\tau}^{i}) + \lambda   \mathcal{D}^{\text{dist}}(\boldsymbol{\tau}^{i}) \Big]$$

超参数 $\gamma _ {i}$ 控制语义服从度与运动先验安全性之间的平衡（原文消融分析 Eq. 14）：若 $\gamma _ {i}$ 过小（如 $10^{-5} \sim 10^{-3}$），轨迹完全退回无条件示范分布，动作流畅却无视语言指定方位；若 $\gamma _ {i}$ 过大，则退化为硬补全被 VLM 误差带偏；处于适中甜点区间时，轨迹会停在**可行流形边界内离 VLM 关键帧最近的投影点**上。

### 3. 最小手算算例：流形受限优化如何把“穿模关键帧”拉回安全抓取弧

用一个二维水平面绕障抓取算例直观验证受限补全的几何效果：
- 设桌面上水杯中心位于 $(0, 0.50)\text{ m}$，训练集中机械臂围绕杯身的安全可行抓取流形集中在半径 $R = 0.10\text{ m}$ 的圆弧周围，近似对应局部负对数似然势阱 $\mathcal{D}^{\text{dist}}(\mathbf{p}) = \Vert \mathbf{p} - \mathbf{p} _ {\text{manifold}} \Vert _ {2}^{2}$，其中右侧最近可行杯柄抓取点为 $\mathbf{p} _ {\text{manifold}} = (+0.10, 0.50)\text{ m}$；
- 用户发出未见指令 *“从最右侧勾住杯柄”*，VLM 因单像素标定与深度边缘跳变，投射出了一个向右偏出 $12\text{ cm}$、实际会撞上旁边金属架的 OOD 关键帧 $\mathbf{p}^{\text{key}} = (+0.22, 0.50)\text{ m}$。
- **对比两种补全方式**：
  1. **Vanilla Inpainting（硬替换）**：强行令末端目标 $\mathbf{p} = (+0.22, 0.50)\text{ m}$，机械臂抓空并直接撞击右侧支架（对应真机未见任务 `0%` 成功率）；
  2. **DISCO 受限优化**：最小化联合目标 $J(\mathbf{p}) = \Vert \mathbf{p} - (0.22, 0.50) \Vert _ {2}^{2} + \lambda \Vert \mathbf{p} - (0.10, 0.50) \Vert _ {2}^{2}$。对 $\mathbf{p}$ 求导令梯度为零 $\nabla _ {\mathbf{p}} J = 2(\mathbf{p} - \mathbf{p}^{\text{key}}) + 2\lambda(\mathbf{p} - \mathbf{p} _ {\text{manifold}}) = \mathbf{0}$，解得闭式平衡点（取先验保护权重 $\lambda = 3$）：
     $$\mathbf{p}^{\ast} = \frac{\mathbf{p}^{\text{key}} + \lambda \mathbf{p} _ {\text{manifold}}}{1 + \lambda} = \frac{(0.22, 0.50) + 3 \times (0.10, 0.50)}{4} = \mathbf{(+0.13, 0.50)\text{ m}}$$
  3. 修正后的目标点 $(+0.13, 0.50)\text{ m}$ **既保留了 VLM 选定的“右侧分支”拓扑意图**（而不会跳去左侧 $(-0.10, 0.50)$），**又把 $12\text{ cm}$ 的致命越界误差压缩到 $3\text{ cm}$ 的夹爪容差包络之内**，安全完成抓取。

---

## 关键实验与消融

论文在多套仿真环境（Language-Guided Block Pushing、Push-T、Franka Kitchen、**CALVIN**）以及真实机械臂杂乱桌面抓取平台上验证了零样本泛化与受限补全消融。

### 1. 跨基准已见/未见开放语言泛化与补全方式对比

| 评测基准与任务设定 | 语言微调基线 / 分类器 | Vanilla Inpainting (无先验约束) | **DISCO (受限补全，本文)** | 核心实验结论 |
| :--- | :---: | :---: | :---: | :--- |
| **CALVIN 长程零样本 (`ABC → D`)** | 低于 DISCO (RT-1 / RoboFlamingo / SuSIE) | — | **平均连续完成 `3.57` 子任务** | $3 \times 1000$ 次五连指令链评测刷新同设定零样本纪录 |
| **Franka Kitchen（已见指令 Seen）** | ~96%–100%（有监督上限） | ~82% | **~87%** | 零样本关键帧引导逼近全量语言有监督微调策略 |
| **Franka Kitchen（未见开放指令 Unseen）** | 6%–24%（文本分布外崩盘） | 0%–55%（遇偏差关键帧归零） | **最高达 94%** | 滑块/新方位推块从 `25%→70%`、`50%→85%` 大幅跃升 |
| **真机杂乱桌面抓取（已见指令 Seen）** | ~6%（目标分类器基线） | ~30% | **~40%** | 克服真实深度噪声与多物体遮挡 |
| **真机开放词汇抓取（零样本 Unseen）** | — | **0%**（OOD 关键帧致碰撞失败） | **25%–30%** | 在 *“lift the bottle / hand over the fork”* 上实现零样本突破 |

### 2. 关键组件消融发现

1. **VLM 输出“离散关键点（Keypoints）”显著优于输出“完整连续轨迹（Paths）”**：论文实测让 GPT-4V/4o 直接在图像上绘制多段折线路径时，空间拐点比例失调严重；退一步只让 VLM 点出接触部位与避障锚点的 2D 像素坐标，把中间插值交给 Diffusion Policy 的时序卷积先验，几何可行性大幅提升。
2. **$\mathcal{D}^{\text{dist}}$ 负对数似然约束是真机零样本存活的唯一保障**：在真机未见物体抓取与 Franka Kitchen 结构错位提示词测试中，不加分布约束的 Vanilla Inpainting 因强行追踪深度边缘飞点导致的 OOD 三维坐标，成功率跌至 **`0%`**，加入受限优化后稳定恢复。

---

## 失效边界与工程代价

1. **开放词汇（Open-Vocabulary）绝不等于开放动作技能（Open-Skill）**：DISCO 只能用新语言指令去**重组或引导底层 Diffusion Policy 在训练集中已经见过的运动原语**。如果底层策略只在“平推与顶抓”示范上训练过，哪怕 GPT-4o 完美标出了“拧开瓶盖”的关键点，扩散先验分布里没有旋转手腕的运动流形，系统也绝无可能凭空创造新技能。
2. **云端 VLM 推理高时延阻断高频反应式闭环**：每次调用 GPT-4o 做多视角任务拆解与图像打点需耗时 **$1\text{--}3\text{ s}$**，加上反向扩散步内对 $\mathcal{D}^{\text{dist}}$ 求导的额外计算开销，使该架构仅适用于准静态桌面规划；若目标物体在机械臂接近途中发生滑动滚动，无法以 $10\text{ Hz}$ 刷新语义关键点。
3. **多视角外参标定与边缘深度飞点脆弱性**：从 2D 图像关键点 $(u _ {m}, v _ {m})$ 反算 3D 动作关键帧严重依赖多相机外参标定与深度图质量；当 VLM 点在物体轮廓边缘几个像素处，深度图极易取到后方桌面背景深度（差出 $10\text{--}30\text{ cm}$），再加上其他传感器误差，致使真机复杂杂乱场景下的绝对零样本成功率仍仅在 **25%–30%** 量级，距离高可靠部署尚有明显差距。
4. **约束权重 $\gamma _ {i}$ 对任务几何尺度敏感**：避障绕行任务要求较强的关键帧牵引力，而精密插接任务要求极严的流形先验保护，跨任务固定单一 $\gamma _ {i}$ 难以处处最优。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 向**高层 VLM 语义规划接口**延伸的代表作，同时连接 [Ch10: 具身任务规划](../guide/ch10-planning.md)（如 [VoxPoser](/papers/voxposer/)、[RT-Trajectory](/papers/rt-trajectory/) 的视觉空间中间表征思想）。
- **与同族扩散条件增强方案的横向对比**：
  - **对比 [SDP](/papers/primitive-skill-diffusion-policy/)**：DISCO 用**连续三维几何关键帧**作高层 VLM 与底层扩散策略的桥梁（零样本免重训，但慢且受标定限制）；SDP 用 **8 个离散动作技能原语 + 轻量端到端路由器**作桥梁（需多任务联合训练，但仅需 4 步去噪、毫秒级实时切换且成功率达 96.9%）；
  - **对比 [$\pi _ {0}$](/papers/pi0/)**：$\pi _ {0}$ 通过 1 万小时真机数据把 3B VLM 与流匹配动作专家端到端训成一体；DISCO 则为算力与数据有限的实验室提供了一条无需万小时数据、低成本复用现成商业 VLM 驱动本地小扩散策略的轻量路径。

### 原文与开源链接

- **arXiv**：[2406.09767](https://arxiv.org/abs/2406.09767)
- **项目主页**：[disco2025.github.io](https://disco2025.github.io/)

```bibtex
@article{hao2024disco,
  title   = {DISCO: Language-Guided Manipulation with Diffusion Policies and Constrained Inpainting},
  author  = {Hao, Ce and Lin, Kelvin and Xue, Zhiwei and Luo, Siyuan and Soh, Harold},
  journal = {arXiv preprint arXiv:2406.09767},
  year    = {2024}
}
```
