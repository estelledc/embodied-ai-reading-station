---
title: "HiMoE-VLA: Hierarchical Mixture-of-Experts for Generalist Vision-Language-Action Policies"
slug: himoe-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2512.05693"
venue: arXiv
year: 2025
era: frontier
num: 170
generated_at: 2026-07-14
---

# HiMoE-VLA：用“边界隔离—中层融合”三明治分层专家破解跨本体负迁移

## 一句话总结（TL;DR）

复旦大学、微软亚洲研究院（MSRA）、西安交通大学与清华大学团队（Du 等人，arXiv:2512.05693，2025 年 12 月）针对大规模多源机器人数据（如 **2410 万帧** [Open X-Embodiment](/papers/open-x-embodiment/) + ALOHA 混合集）中“动作空间语义冲突、连杆运动学差异、相机机位变化”层层叠加导致稠密动作网络发生严重**负迁移（Negative Transfer）**的难题，提出 4B 规模的分层混合专家通用策略 **HiMoE-VLA**：
1. **“边界专业化—次层均衡—中心稠密共享”三明治动作架构**：将单/双臂异构控制统一映射为 **24 维状态/动作向量（8D 末端位姿 + 16D 关节角）**，在流匹配动作模块的**首尾进出口边界层部署动作空间专家（AS-MoE）**物理隔离关节角与笛卡尔末端语义，在**紧邻边界层部署异构平衡专家（HB-MoE）**消化相机视角与运动学差异，并在**正中间保留稠密共享 Transformer 层**强迫提取跨本体通用物理操作规律。
2. **双路由正则（AS-Reg 对比分化 + HB-Reg 负载均衡）**：配置 $N = 32$ 个专家、每次仅稀疏激活 Top-$k = 4$ 个，用对比学习路由损失驱动边界专家按动作空间精准分流、用均衡损失防止次层专家坍缩，在 [LIBERO](/papers/libero/) 斩获 **$97.8\\%$**、[CALVIN](/papers/calvin/) 达 **$3.94$**，并在真机单臂 **xArm7（$75.0\\%$）** 与双臂 **ALOHA（$63.7\\%$）** 上全面大幅超越 [$\pi_0$](/papers/pi0/)、[CogACT](/papers/cogact/) 与 [RDT-1B](/papers/rdt-1b/)。

---

## 场景与核心痛点

当把来自 22 种机器人本体的 [Open X-Embodiment](/papers/open-x-embodiment/)（逾 100 万条轨迹）与双臂 [ALOHA 2](/papers/aloha-2/) 数据合并到 2410 万帧规模训练一颗通用 VLA 时，机器人数据的异构性并不是单一维度的噪声，而是**由表及里的三层冲突叠加**：

1. **最表层的物理控制语义硬冲突（Action-Space Discrepancy）**：数据源 A 控制的是单臂笛卡尔末端位姿增量 $\Delta \mathbf{p} \in \mathbb{R}^{6}$（单位：米/弧度），数据源 B 控制的是双臂 14 个电机绝对关节角 $\mathbf{q} \in \mathbb{R}^{14}$。如果用全共享稠密网络直接混合回归，浅层与输出层的同一组权重既要做雅可比空间运动学映射又要做关节伺服插值，梯度方向直接正交甚至反向，引发严重负迁移。
2. **中间层的传感器视角与本体连杆差异（Observation & Kinematic Heterogeneity）**：即便同属末端位姿控制，xArm7 与 Franka 的臂展工作空间、相机安装高度、手腕广角遮挡与控制帧率（$5\text{ Hz}\sim 50\text{ Hz}$）依然各异。若完全交给为每台机器人写死的硬分叉头（Separate Heads），又会切断不同机器人在“绕开障碍物捏起杯柄”这一物理规律上的知识迁移，且面对新机器人时完全无法零样本组合复用。
3. **平坦单层 MoE（Flat Vanilla MoE）在动作网络中的路由坍缩与职责混乱**：如果在动作 Transformer 的每一层都无差别塞入普通稀疏 MoE，路由器要么坍缩到只激活少数两三个“万能大专家”（退化回稠密负迁移），要么从头到尾按数据集 ID 彻底分家（退化回互不通信的独立小模型，丧失跨本体正迁移）。

---

## 方法拆解

HiMoE-VLA（总规模 **4B**）在多模态 VLM 感知主干之外，构建了一套呈**对称三明治排布的分层混合专家流匹配动作模块（Hierarchical MoE Flow-Matching Action Module）**，让不同深度的网络层各司其职解耦异构性：

```text
【异构数据池：24.1M 帧 (OXE 多源单臂子集 + 1.6M 帧双臂 ALOHA)】
  1. 多视角图像 I_t + 语言指令 l ──► VLM 骨干 ──► 跨模态视觉语义记忆 H_VLM
  2. 异构状态/带噪动作 ──► 映射进统一 24D 固定语义向量 [ 8D EEF 槽位 | 16D 关节角槽位 ] (配有效维度掩码 m_act)
          │
          ▼ 【HiMoE 对称三明治流匹配动作模块 (每层 MoE 含 N=32 专家，每次仅稀疏激活 Top-k=4!)】
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ [入口边界层]  AS-MoE (Action-Space MoE) + AS-Reg 对比路由正则              │ ◄── 专职隔离 EEF vs Joint 物理空间语义!
  ├───────────────────────────────────────────────────────────────────────────┤
  │ [入口次外层]  HB-MoE (Heterogeneity-Balancing MoE) + HB-Reg 负载均衡正则   │ ◄── 消化残余相机机位/连杆臂展/频率差异!
  ├───────────────────────────────────────────────────────────────────────────┤
  │ [中心核心层]  Shared Dense Transformer Blocks (100% 参数跨本体全共享!)     │ ◄── 汇聚提炼通用三维空间操作运动流形!
  ├───────────────────────────────────────────────────────────────────────────┤
  │ [出口次外层]  HB-MoE (Heterogeneity-Balancing MoE) + HB-Reg 负载均衡正则   │ ◄── 按当前本体运动学展开轨迹细节!
  ├───────────────────────────────────────────────────────────────────────────┤
  │ [出口边界层]  AS-MoE (Action-Space MoE) + AS-Reg 对比路由正则              │ ◄── 精准投回目标机器人的有效控制空间!
  └───────────────────────────────────────────────────────────────────────────┘
          │
          ▼ 仅在当前本体激活维度掩码 m_act 上计算条件流匹配损失 L_flow ──► 输出 24D 动作块有效切片
```

### 1. 统一 24D 状态-动作语义槽位与三明治层级分工

为让单臂笛卡尔末端控制、单臂关节角控制与双臂关节角控制都能无缝流入同一套 MoE 矩阵，HiMoE-VLA 定义了**固定 24 维语义对齐向量** $\mathbf{a} \in \mathbb{R}^{24}$ 及其对应的二值有效维度掩码 $\mathbf{m} _ {\text{act}} \in \lbrace 0, 1 \rbrace^{24}$：
- **前 8 维（槽位 `0..7`，8D EEF Space）**：承载末端执行器三维位置、姿态旋转表示与夹爪状态（例如单臂末端控制数据集激活其中对应槽位，其余置零且掩码为 $0$）；
- **后 16 维（槽位 `8..23`，16D Joint Space）**：承载最多双臂（如 ALOHA 左臂 7 轴+夹爪共 8 维、右臂 7 轴+夹爪共 8 维，合计 16 维；或单臂 7 轴关节角激活前一半槽位）的原生电机关节空间控制量。

在此统一张量之上，动作模块的 $L$ 层 Transformer 按“**外分内合**”哲学对称排布三类层：
1. **首尾进出口层 —— Action-Space MoE（`AS-MoE`）**：直接贴近 24D 原始输入与最终速度场输出，负责把截然不同的物理坐标系（笛卡尔米制增量 vs 电机弧度角）拆进不同专家通道，彻底阻断输入输出端的梯度硬碰撞。
2. **次外过渡层 —— Heterogeneity-Balancing MoE（`HB-MoE`）**：位于 `AS-MoE` 与中心稠密层之间，提供充裕的稀疏容量缓冲不同机器人的动力学惯量、相机视角偏置与场景风格波动，完成“特殊本体特征 $\leftrightarrow$ 抽象动作意图”的双向过渡。
3. **正中心层 —— Shared Dense Transformer Blocks**：全部专家流在网络腰部汇入**无路由分支的 $100\\%$ 全共享稠密注意力/FFN 层**（并通过交叉注意力读取 $\mathbf{H} _ {\text{VLM}}$），强迫所有机器人的轨迹在此对齐为纯粹的物理操作几何表征，把原本的负迁移扭转为跨数据共训正增益。

### 2. 稀疏 Top-$k$ 路由与双路由正则公式（`AS-Reg` + `HB-Reg` + $\mathcal{L} _ {\text{flow}}$）

在任一 MoE 层中，包含 $N = 32$ 个专家前馈网络 $\lbrace E _ 1, \dots, E _ N \rbrace$。给定输入隐藏特征 $\mathbf{h} \in \mathbb{R}^{d}$，线性路由器计算归一化路由概率向量 $\mathbf{p}(\mathbf{h}) = \text{Softmax}(\mathbf{W} _ r \mathbf{h}) \in \Delta^{N-1}$，仅选取概率最高的 **Top-$k$（$k = 4$）** 个专家集 $\mathcal{T}(\mathbf{h})$ 加权求和输出：

$$\mathbf{y} = \sum _ {i \in \mathcal{T}(\mathbf{h})} \tilde{g} _ {i}(\mathbf{h}) \cdot E _ {i}(\mathbf{h}), \qquad \tilde{g} _ {i}(\mathbf{h}) = \frac{p _ {i}(\mathbf{h})}{\sum _ {j \in \mathcal{T}(\mathbf{h})} p _ {j}(\mathbf{h})}$$

若不加显式路由约束，`AS-MoE` 与 `HB-MoE` 并不会自动长出期望的层级分工。论文为此设计了两项互补的路由级正则化损失：
1. **边界动作空间对比正则（`AS-Reg`）**：在首尾 `AS-MoE` 层，设一个批次内样本 $u$ 的路由概率分布向量为 $\mathbf{p} _ u \in \mathbb{R}^{N}$，其所属物理动作空间类别标签为 $c _ u$（如单臂 EEF、单臂 Joint、双臂 Joint）。`AS-Reg` 采用**路由分布对比目标（InfoNCE 形式）**，拉近相同动作空间样本的专家激活模式，推开不同动作空间的路由重叠：

$$\mathcal{L} _ {\text{AS-Reg}} = -\frac{1}{\lvert \mathcal{B} \rvert} \sum _ {u \in \mathcal{B}} \log \frac{\sum _ {v \in \mathcal{P}(u)} \exp\big(\text{sim}(\mathbf{p} _ u, \mathbf{p} _ v) / \tau _ c\big)}{\sum _ {v \in \mathcal{P}(u)} \exp\big(\text{sim}(\mathbf{p} _ u, \mathbf{p} _ v) / \tau _ c\big) + \sum _ {w \in \mathcal{N}(u)} \exp\big(\text{sim}(\mathbf{p} _ u, \mathbf{p} _ w) / \tau _ c\big)}$$

其中 $\mathcal{P}(u) = \lbrace v \neq u \mid c _ v = c _ u \rbrace$ 为同动作空间正样本集，$\mathcal{N}(u) = \lbrace w \mid c _ w \neq c _ u \rbrace$ 为跨动作空间负样本集，$\text{sim}(\cdot, \cdot)$ 为余弦相似度。
2. **次层异构负载均衡正则（`HB-Reg`）**：在过渡层 `HB-MoE`，模型不再按动作空间硬拆，而是借鉴 DeepSeekMoE 思想引入负载均衡惩罚——统计当前批次内第 $i$ 个专家被选入 Top-$k$ 的实际离散频率 $f _ i$ 与平均路由软概率 $P _ i$，迫使 $N = 32$ 个专家均匀分摊多视角与多场景变异性、杜绝专家饿死或垄断：

$$\mathcal{L} _ {\text{HB-Reg}} = N \sum _ {i=1}^{N} f _ {i} \cdot P _ {i}, \qquad f _ {i} = \frac{1}{k \lvert \mathcal{B} \rvert} \sum _ {u \in \mathcal{B}} \mathbb{I}\big[i \in \mathcal{T}(\mathbf{h} _ u)\big], \quad P _ {i} = \frac{1}{\lvert \mathcal{B} \rvert} \sum _ {u \in \mathcal{B}} p _ {u, i}$$

3. **掩码条件流匹配总目标**：对 24D 带噪动作块 $\mathbf{A} ^ \tau = \tau \mathbf{A} ^ 1 + (1 - \tau)\mathbf{A} ^ 0$ 仅在有效激活维度 $\mathbf{m} _ {\text{act}}$ 上计算速度场误差，联合总损失为：

$$\mathcal{L} _ {\text{total}} = \mathbb{E}\Big\lVert \mathbf{m} _ {\text{act}} \odot \big(\mathbf{v} _ {\theta}(\mathbf{A} ^ {\tau}, \tau \mid \mathbf{H} _ {\text{VLM}}, \mathbf{s} _ t) - (\mathbf{A} ^ 1 - \mathbf{A} ^ 0)\big) \Big\rVert _ {2}^{2} + \lambda _ {\text{AS}} \mathcal{L} _ {\text{AS-Reg}} + \lambda _ {\text{HB}} \mathcal{L} _ {\text{HB-Reg}}$$

### 3. 最小数值算例（稀疏激活算力比与 `HB-Reg` 防坍缩数值验证）

用论文最优超参 $N = 32$ 专家、Top-$k = 4$ 走一遍激活成本与均衡损失手算：
1. **容量放大 $8\times$ 而单步 FFN 推理 FLOPs 恒定**：每个动作词元在经过任意 `AS-MoE` 或 `HB-MoE` 层时，仅激活 $k / N = 4 / 32 = \mathbf{12.5\\%}$ 的专家权重！这意味着相比同等单步推理计算开销的稠密动作专家，HiMoE-VLA 提供了 **$8$ 倍的异构运动学参数容量**来容纳 22 种机器人的特定非线性动力学，却不增加流匹配欧拉积分每一步的乘加运算量（MACs）。
2. **`HB-Reg` 均衡惩罚的极值对比（以简化 $N = 4$ 组专家为例）**：
   - **发生路由坍缩时**：若所有样本都挤向第 $1$ 组专家（$f = [1, 0, 0, 0]$，软概率 $P = [0.91, 0.03, 0.03, 0.03]$），则 $\mathcal{L} _ {\text{HB-Reg}} = 4 \times (1 \times 0.91 + 0 + 0 + 0) = \mathbf{3.64}$；
   - **达到理想均衡利用时**：四组专家平分负载（$f = [0.25, 0.25, 0.25, 0.25]$，$P = [0.25, 0.25, 0.25, 0.25]$），则 $\mathcal{L} _ {\text{HB-Reg}} = 4 \times 4 \times (0.25 \times 0.25) = \mathbf{1.00}$（全局理论最小值，任意 $N = 32$ 下均匀分布下界恒为 $1.00$）！两者高达 $3.64\times$ 的损失落差持续产生强梯度将过载专家上的流量推向闲置专家。

---

## 关键实验与消融

HiMoE-VLA 在 **2410 万帧**跨本体混合集（OXE 多源单臂子集 + $160$ 万帧公开双臂 ALOHA 数据）上完成预训练后，在两大仿真套件（[LIBERO](/papers/libero/)、[CALVIN](/papers/calvin/)）以及**两套物理形态完全不同的真机平台（单臂 xArm7 与双臂 ALOHA，含域内与分布外 OOD 泛化）**上进行了全面评测。

### 1. 跨仿真与真机单/双臂主实验对比（原文 Tables 1–5）

| 模型与参数体系 | **LIBERO 四套件平均 (%)** | **CALVIN 连续任务长度 (Avg. Len)** | **真机单臂 xArm7 综合 (%)** | **真机双臂 ALOHA 综合 (%)** | **真机 OOD 泛化 (单臂 / 双臂)** |
| --- | :---: | :---: | :---: | :---: | :---: |
| [RDT-1B](/papers/rdt-1b/) (1B 双臂稠密扩散) | — | — | — | $47.5\\%$ | — |
| [CogACT](/papers/cogact/) (7B 连续扩散动作头) | — | — | $61.5\\%$ | — | — |
| [$\pi_0$](/papers/pi0/) (3.3B 稠密流匹配动作专家) | $94.2\\%$ | $3.76$ | $62.5\\%$ | $54.2\\%$ | — |
| [OpenVLA-OFT](/papers/openvla-oft/) (7B 并行微调) | $97.1\\%$ | — | — | — | — |
| **HiMoE-VLA（4B · $N=32, k=4$ · 本文）** | **$97.8\\%$** | **$3.94$** | **$75.0\\%$** | **$63.7\\%$** | **$67.6\\% \ / \ 50.0\\%$** |

**核心实证亮点**：同一颗预训练模型在**单臂 7DoF `xArm7`** 上比 $\pi_0$ 高出 **$+12.5$ 个百分点**（$75.0\\%$ vs $62.5\\%$），同时在**双臂 14DoF `ALOHA`** 上比 $\pi_0$ 高出 **$+9.5$ 个百分点**、比双臂专用扩散基座 [RDT-1B](/papers/rdt-1b/) 高出 **$+16.2$ 个百分点**（$63.7\\%$ vs $47.5\\%$），并在未见干扰与新物体的真机 OOD 测试中依然稳守单臂 $67.6\\%$、双臂 $50.0\\%$（Table 5），证明跨动作空间共训确实转化为了双向正迁移。

### 2. 分层布局与专家超参消融（原文 Tables 8 & 9）

- **结构消融（Table 8）**：① 完全无 MoE 的稠密动作专家受困于异构梯度冲突，跨平台表现垫底；② 所有层均一放置同质平坦 MoE（无边界/中心三明治分工或去掉 `AS-Reg / HB-Reg`）会出现动作空间串扰或专家失衡，显著劣于 **“AS-MoE 边界 + HB-MoE 过渡 + 中心 Dense 共享”** 的完整三明治设计。
- **专家粒度消融（Table 9）**：对比不同 $(N, k)$ 组合，**细粒度多专家稀疏激活（$N = 32, k = 4$）** 取得了优于粗粒度少专家（如 $N = 8, k = 2$）的表达上限与泛化平衡。

---

## 失效边界与工程代价

1. **总驻留显存膨胀与端侧边缘板卡带宽瓶颈**：虽然单步推理只激活 $k / N = 12.5\\%$ 的专家计算量（FLOPs 省），但显卡显存中**必须常驻全部 $N = 32$ 个专家的完整参数矩阵**；且在批次较小的实时单机推理（Batch Size $= 1$）中，稀疏专家读取属于典型的**访存带宽受限（Memory-Bandwidth Bound）**算子，实际端到端延迟节省比例不如理论 FLOPs 比例高。
2. **24D 固定槽位对五指灵巧手与全身人形机器人的扩展上限**：当前 `8D EEF + 16D Joint` 的 24 维硬编码布局刚好装下双臂夹爪平台（如 ALOHA $14\text{D}$），但若要接入单手 $16\sim 22$ 自由度的多指灵巧手（参见 [DexVLA](/papers/dexvla/)）或 $30+$ 自由度双足人形全身控制（参见 [Green-VLA](/papers/green-vla/)），固定 24D 向量必须扩容重训首尾 `AS-MoE` 投影层。
3. **跨卡分布式训练的专家负载倾斜与 All-to-All 通信调优成本**：联合优化 $\mathcal{L} _ {\text{flow}}$、`AS-Reg` 与 `HB-Reg` 引入了多组超参权重平衡（$\lambda _ {\text{AS}}, \lambda _ {\text{HB}}$）及路由诊断复杂度，工程复现门槛显著高于 [X-VLA](/papers/x-vla/) 的极简软提示方案。

---

## 技术谱系与导读关联

- **教程主线锚点**：紧扣 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（通用 VLA 异构扩展架构）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（流匹配动作专家内部的稀疏化改造）及 [Ch21: 数据集与评测全景](../guide/ch21-datasets.md)（如何真正榨干 [Open X-Embodiment](/papers/open-x-embodiment/) 多源混杂红利）。
- **跨本体异构解耦双雄直接对照**：
  - [X-VLA](/papers/x-vla/)（0.9B）：走**极简输入条件化**路线——主干 $99.96\\%$ 全稠密共享，只靠入口 $0.04\\%$ 软提示向量告诉网络“我是哪台机器”，极致轻量但每个已知/新数据源须显式绑定专属 Prompt ID；
  - **HiMoE-VLA（4B · 本文）**：走**输入无关动态路由**路线——推理时无需人工喂入数据集 ID 标签，直接由特征驱动 `AS-MoE` 与 `HB-MoE` 自动识别控制空间与本体属性并路由至对应专家组合，在大规模（4B / 24.1M 帧）多平台联合策略上展现出更强的无标签自适应分流能力。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2512.05693](https://arxiv.org/abs/2512.05693)
- **PDF 链接**：[https://arxiv.org/pdf/2512.05693](https://arxiv.org/pdf/2512.05693)

```bibtex
@article{du2025himoevla,
  title   = {HiMoE-VLA: Hierarchical Mixture-of-Experts for Generalist Vision-Language-Action Policies},
  author  = {Zhiying Du and Bei Liu and Yaobo Liang and Yichao Shen and Haidong Cao and Xiangyu Zheng and Zhiyuan Feng and Zuxuan Wu and Jiaolong Yang and Yu-Gang Jiang},
  journal = {arXiv preprint arXiv:2512.05693},
  year    = {2025},
  url     = {https://arxiv.org/abs/2512.05693}
}
```
