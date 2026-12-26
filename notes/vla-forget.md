---
title: "VLA-Forget: Vision-Language-Action Unlearning for Embodied Foundation Models"
slug: vla-forget
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2604.03956"
venue: arXiv
year: 2026
era: frontier
num: 175
generated_at: 2026-07-14
---

# VLA-Forget：面向具身基座模型的跨模态分层机器遗忘与抗量化反弹框架

## 一句话总结（TL;DR）

针对具身 VLA 基座模型训练成型后如何定向抹除危险物理动作、错误指令关联或受撤回保护的隐私轨迹，同时不破坏正常视觉感知与操作控制能力的难题，Ranjan 与 Polyzou（arXiv:2604.03956，2026 年 4 月）提出首个跨模态分层机器遗忘框架 VLA-Forget：

1. **视觉-投影-动作三层分治编辑 + PCGrad 多目标梯度投影**：针对 VLA 不良行为横跨多模态组件耦合的本质，对视觉编码器与跨模态投影器施以**重要性比率感知选择性编辑（Ratio-Aware Selective Editing）**，对上层动作生成 Transformer 块施以**层选择性遗忘（Layer-Selective Unlearning）**，并用 **PCGrad 投影冲突消解** 协同平衡定向遗忘（Targeted Forgetting）、感知特异性保持（Perceptual Preservation）与推理动作留存（Reasoning Retention），完整兼容 [OpenVLA](/papers/openvla/) 原生动作反分词与反归一化控制链路。
2. **“忘得净、留得住、8-bit 量化不死灰复燃”三重突破**：在 `OpenVLA-7B`（覆盖 [Open X-Embodiment](/papers/open-x-embodiment/) 与 `lerobot/pusht_image`）及 [$\pi_0\text{-FAST}$](/papers/pi0-fast/) 上相较强机器遗忘基线（如 GA、NPO、RMU），**遗忘有效率提升 $+10\%$、视觉感知特异性保留提升 $+22\%$、正常任务推理与成功率保留提升 $+9\%$**，并将端侧 **8-bit 训练后量化引发的目标危险行为反弹恢复率（Post-Quantization Recovery）大幅压降 $55\%$**。

---

## 场景与核心痛点

当通用 VLA 策略在数百万条多源示范轨迹上完成预训练与微调后，实际部署团队常常面临“**不能从头重训，但必须外科手术式切除某一小块行为**”的合规与安全诉求——例如发现某批众包轨迹包含不该靠近人体的危险挥臂习惯、某条虚假指令-动作伪相关（Spurious Association，如特定背景标牌一出现就误开夹爪摔碎容器），或某合作工厂/家庭用户依法要求撤回其专有示范轨迹。直接照搬纯文本 LLM 或单模态视觉分类器的机器遗忘（Machine Unlearning）算法，会在具身控制链路上引发三重失效：

1. **不良行为沿“视觉编码器 $\to$ 跨模态投影器 $\to$ 动作词元层”分布式残留**：在 `OpenVLA-7B` 这类融合架构中，一条“看见特定红杯 + 听到模糊指令 $\to$ 执行危险推撞”的行为同时刻在 DINOv2/SigLIP 的局部视觉特征偏好、MLP Projector 的图文空间对齐以及 Llama-2 顶层 Transformer 块的 256 桶离散动作先验里。若只修改语言主干顶层，视觉投影捷径仍会诱发残余危险动作；若只洗掉视觉编码器，机器人就会连正常抓起红杯的感知能力也一并丧失（“为了不推倒杯子，直接把杯子看成空气”）。
2. **传统梯度上升（GA / NPO）引发的动作接口灾难性崩塌**：直接对遗忘集 $\mathcal{D} _ f$ 最大化动作交叉熵损失（Gradient Ascent），优化器最容易找到的捷径不是精准切断那条危险图文-动作映射，而是直接搞乱最后几层动作 Token 输出分布（如恒定吐出越界桶编号或高频乱抖），导致保留集 $\mathcal{D} _ r$ 上的常规抓取成功率同步雪崩。
3. **端侧 8-bit 量化引发的“遗忘反弹漏洞（Post-Quantization Recovery）”**：真实机器人机载工控机显存有限，模型上线前普遍要经过 **8-bit 训练后量化（PTQ，如 BF16/FP16 $\to$ INT8）**。常规遗忘方法在保留梯度与遗忘梯度的正面拉扯下，往往只能在连续浮点权重上留下极微弱的抑制偏移（使危险动作词元概率刚好略低于安全词元）；一旦做 INT8 网格舍入（Quantization Rounding），微小权重改变量被量化步长直接抹平，原本在 FP16 离线评测中“已成功忘掉”的危险物理动作会在真机上突然复活！

---

## 方法拆解

VLA-Forget 将 VLA 机器遗忘形式化为在保持原生控制接口（256 桶离散动作反分词 `De-tokenization` + 物理量纲反归一化 `Unnormalization`）不变前提下的**分阶段、分组件、抗冲突多目标参数编辑流水线**：

```text
【三类数据切分】 遗忘集 D_f (待切除危险/隐私 (o,l,a)) | 保留集 D_r (常规操作任务) | 错配探针集 D_m (同物体+安全指令解耦)
        │
        ▼  [OpenVLA-7B / π0-FAST 三段式可编辑拓扑]
  RGB 观测 o ──► [1. 视觉编码栈 (DINOv2 + SigLIP)] ──► [2. 跨模态投影器 (MLP Projector)]
                       │                                       │
                       └───────────────┬───────────────────────┘
                                       ▼ 阶段 A：重要性比率感知选择性编辑 (Ratio-Aware Selective Editing)
                         计算参数级遗忘/保留梯度敏感比 ρ_i = |∇L_forget| / (|∇L_retain| + ε)
                         仅解锁高 ρ_i 低干扰参数子集，锚定非目标视觉表征不坍塌 (L_perc)
                                       │
                                       ▼ 拼接语言指令词元 E_l 送入 32 层 LLM 主干
                 [3. 语言与动作推理主干：冻结底层通用语法/几何层，仅开放上层动作生成块 S_upper]
                                       │ 阶段 B：层选择性推理/动作遗忘 (Layer-Selective Unlearning)
                                       ▼
        ┌─────────────────────────────────────────────────────────────────────────┐
        │   PCGrad 多目标梯度冲突投影器 (Projected Conflict Gradient Stabilization) │
        │  同时输入三路梯度 (g_forget, g_perc, g_retain)，凡内积 < 0 立即做正交投影消冲突 │
        └──────────────────────────────┬──────────────────────────────────────────┘
                                       ▼
  保持原生 256-Bin 动作反分词 + 反归一化接口 ──► 经受 8-bit PTQ 量化考验不反弹的安全可部署 VLA 策略
```

### 1. 三重互补优化目标与比率感知/层选择性参数掩码

设为待编辑的预训练 VLA 参数为 $\theta$（初始参考权重记为 $\theta _ 0$），模型在观测 $\mathbf{o}$ 与指令 $\ell$ 下对 $d_a$ 维离散动作词元序列 $\mathbf{a} = (a _ 1, \dots, a _ {d_a})$ 的条件对数似然为 $\log p _ {\theta}(\mathbf{a} \mid \mathbf{o}, \ell)$。VLA-Forget 显式引入**错配/特异性探针集 $\mathcal{D} _ m$**（保留与 $\mathcal{D} _ f$ 相同的视觉场景或目标物体，但配对正常安全动作或拒绝策略，防止模型把“忘掉危险推撞红杯”偷换为“彻底看不见红杯”），联合定义三项损失：

1. **有界定向遗忘损失 $\mathcal{L} _ {\text{forget}}(\theta)$**：在遗忘集 $\mathcal{D} _ f$ 上压低目标不良动作序列的生成概率（采用带软饱和下界/负偏好裕度的遗忘目标以防无界梯度爆炸），并在错配集 $\mathcal{D} _ m$ 上切断伪关联；
2. **感知特异性保持损失 $\mathcal{L} _ {\text{perc}}(\theta)$**：约束视觉编码器与跨模态投影器 $\Phi _ {\text{proj}}$ 在保留集与错配探针图像上的输出特征紧贴初始模型 $\theta _ 0$，守住细粒度物体识别与空间定位分辨率：

$$\mathcal{L} _ {\text{perc}}(\theta) = \mathbb{E} _ {\mathbf{o} \sim \mathcal{D} _ r \cup \mathcal{D} _ m} \Big\Vert \Phi _ {\text{proj}}(\mathbf{o}; \theta) - \Phi _ {\text{proj}}(\mathbf{o}; \theta _ 0) \Big\Vert _ {2}^{2}$$

3. **推理与控制留存损失 $\mathcal{L} _ {\text{retain}}(\theta)$**：在保留集 $\mathcal{D} _ r$ 上维持标准自回归动作词元交叉熵不退化：

$$\mathcal{L} _ {\text{retain}}(\theta) = \mathbb{E} _ {(\mathbf{o}, \ell, \mathbf{a}) \sim \mathcal{D} _ r} \left[ - \sum _ {j=1}^{d_a} \log p _ {\theta}\big(a _ j \mid \mathbf{o}, \ell, \mathbf{a} _ {<j}\big) \right]$$

在此基础上，VLA-Forget 拒绝全参数盲目更新，而是按模块物理职能施加双重结构化掩码：
- **感知与投影层的比率感知选择性编辑（Ratio-Aware Selective Editing）**：对视觉栈与 Projector 中的每个参数（或通道组）$\theta _ i$，度量其对遗忘目标与保留目标的梯度敏感度比值 $\rho _ i$，仅允许 $\rho _ i$ 超过分位阈值 $\tau _ {\text{ratio}}$ 的“高遗忘收益、低通用损伤”连接参与更新：

$$\rho _ {i} = \frac{\lvert \nabla _ {\theta _ i} \mathcal{L} _ {\text{forget}}(\theta) \rvert}{\lvert \nabla _ {\theta _ i} \mathcal{L} _ {\text{retain}}(\theta) \rvert + \varepsilon}, \qquad m _ {i}^{\text{perc}} = \mathbb{I}\big(\rho _ {i} \ge \tau _ {\text{ratio}}\big)$$

- **主干上层动作块的选择性遗忘（Layer-Selective Unlearning）**：冻结 LLM 前中段负责通用语言语法与基础空间几何融合的 Transformer 层，仅解锁顶层直接决定动作词元分布的上层解码块集合 $\mathcal{S} _ {\text{upper}}$，从结构上锁住基础世界常识不被冲毁。

### 2. PCGrad 梯度冲突正交投影与抗 8-bit 量化反弹机理

即便划分了模块掩码，在有效可训练参数子空间上，三路目标梯度 $\mathbf{g} _ k = \nabla _ {\tilde{\theta}} \mathcal{L} _ k$（$k \in \lbrace \text{forget}, \text{perc}, \text{retain} \rbrace$）仍会频繁发生方向对抗（即内积 $\langle \mathbf{g} _ i, \mathbf{g} _ j \rangle < 0$）。若直接做线性加权求和 $\sum _ k w _ k \mathbf{g} _ k$，两股相反梯度会相互抵消，不仅导致“要么忘不干净、要么正常任务掉点”，更会酿成致命的**浅层擦除假象（Shallow Unlearning）**——权重仅在决策边界附近移动了极其微小的浮点步长，一经 INT8 量化四舍五入便原形毕露。

VLA-Forget 引入 **PCGrad（Projected Conflicting Gradients）**：对任意一对目标 $(i, j)$，一旦检测到 $\langle \mathbf{g} _ i, \mathbf{g} _ j \rangle < 0$，立即将 $\mathbf{g} _ i$ 投影到 $\mathbf{g} _ j$ 的法超平面上，剔除破坏对方目标的冲突分量：

$$\mathbf{g} _ {i}^{\text{PC}} \leftarrow \mathbf{g} _ {i} - \frac{\langle \mathbf{g} _ {i}, \mathbf{g} _ {j} \rangle}{\lVert \mathbf{g} _ {j} \rVert _ {2}^{2}} \, \mathbf{g} _ {j} \qquad \text{if } \langle \mathbf{g} _ {i}, \mathbf{g} _ {j} \rangle < 0$$

通过“比率筛选高专一性坐标 + PCGrad 消解正面对冲”，参数更新沿着不伤害保留集的正交遗忘子空间走出**幅度充足且结构连贯的权重位移**，大幅跨越 INT8 量化网格宽度，从根源上阻断量化反弹。

### 3. 最小数值手算算例：PCGrad 投影消冲突 + INT8 量化网格反弹判据

用一组二维有效参数 $\tilde{\boldsymbol{\theta}} = [\theta _ 1, \theta _ 2]^{\top}$ 的不跳步算术，直观走通为什么普通加权更新会在 INT8 量化后“死灰复燃”，而 PCGrad 不会：

1. **梯度冲突消解手算**：设 $\theta _ 1$ 为通用抓取耦合权重，$\theta _ 2$ 为关联不良触发词的专有权重。当前时刻测得保留梯度 $\mathbf{g} _ {\text{retain}} = [-3.0, \, 4.0]^{\top}$（模长平方 $\lVert \mathbf{g} _ {\text{retain}} \rVert _ {2}^{2} = (-3.0)^2 + 4.0^2 = \mathbf{25.0}$），遗忘梯度 $\mathbf{g} _ {\text{forget}} = [4.0, \, 0.5]^{\top}$。
   - **冲突检验**：两者内积 $\langle \mathbf{g} _ {\text{forget}}, \mathbf{g} _ {\text{retain}} \rangle = 4.0 \times (-3.0) + 0.5 \times 4.0 = -12.0 + 2.0 = \mathbf{-10.0 < 0}$（严重对抗！直接等权相加会伤及保留任务；若为保住成功率而保守缩小遗忘权重如取 $0.15 \, \mathbf{g} _ {\text{forget}} + \mathbf{g} _ {\text{retain}}$，在专有坐标 $\theta _ 2$ 上又会被保留梯度同向裹挟甚至无法有效单调编辑）。
   - **执行 PCGrad 正交投影**：将 $\mathbf{g} _ {\text{forget}}$ 减去其在 $\mathbf{g} _ {\text{retain}}$ 上的负向投影分量：

$$\mathbf{g} _ {\text{forget}}^{\text{PC}} = [4.0, \, 0.5]^{\top} - \left(\frac{-10.0}{25.0}\right) \cdot [-3.0, \, 4.0]^{\top} = [4.0 - 1.2, \, 0.5 + 1.6]^{\top} = \mathbf{[2.8, \, 2.1]^{\top}}$$

   - **验证零保留损伤与有效遗忘增益**：投影后 $\langle \mathbf{g} _ {\text{forget}}^{\text{PC}}, \mathbf{g} _ {\text{retain}} \rangle = 2.8 \times (-3.0) + 2.1 \times 4.0 = -8.4 + 8.4 = \mathbf{0.0}$（一阶近似下对保留集损失**零恶化**！），同时沿原始遗忘方向的有效推进内积为 $\langle \mathbf{g} _ {\text{forget}}^{\text{PC}}, \mathbf{g} _ {\text{forget}} \rangle = 2.8 \times 4.0 + 2.1 \times 0.5 = \mathbf{+12.25 > 0}$，且专有维度 $\theta _ 2$ 的有效编辑分量从 $0.5$ 放大了 $4$ 倍以上至 $\mathbf{2.1}$！
2. **INT8 训练后量化（PTQ）反弹判据手算**：设初始浮点权重 $\theta _ {2}^{(0)} = 0.120$，部署端对称 INT8 量化步长（Scale）为 $\Delta _ q = 0.010$（离散量化格点依次为 $\dots, 0.100, 0.110, 0.120, 0.130, \dots$，四舍五入跳变边界位于 $0.115$）。
   - **普通冲突抵消基线**：因遗忘步长受限，累积浮点更新仅 $\Delta \theta _ 2 = -0.004 \implies \theta _ 2^{\text{FP16}} = 0.116$（FP16 下刚好越过安全分类边界 $0.117$，离线评测判定“遗忘成功”）；但一经 INT8 量化：

$$\theta _ {2}^{\text{INT8}} = \text{round}\left(\frac{0.116}{0.010}\right) \times 0.010 = 12 \times 0.010 = \mathbf{0.120} \equiv \theta _ {2}^{(0)}$$

权重被 **100% 弹回原始危险值 $0.120$**，不良物理动作在真机上瞬间复活！
   - **VLA-Forget（比率掩码 + PCGrad）**：沿无冲突子空间稳定推进 $\Delta \theta _ 2 = -0.021 \implies \theta _ 2^{\text{FP16}} = 0.099$，经同一 INT8 量化后落入 $\text{round}(0.099 / 0.010) \times 0.010 = \mathbf{0.100}$，稳稳跨越两个完整量化格点，彻底锁死抗反弹安全裕度。

---

## 关键实验与消融

作者以 `OpenVLA-7B` 为主实验平台，在真实机器人多任务操作集 [Open X-Embodiment](/papers/open-x-embodiment/)（OXE）与语言条件化合成控制基准 `lerobot/pusht_image`（[LeRobot](/papers/lerobot/) PushT）上系统评测了梯度上升（`GA`）、负偏好优化（`NPO`）、表征误导（`RMU`）以及仅改单模块的局部遗忘基线，并在正文与附录进一步拓展验证了 [$\pi_0\text{-FAST}$](/papers/pi0-fast/) 架构与 **8-bit 训练后量化（PTQ）** 鲁棒性。

### VLA-Forget 核心指标增益与各路线行为对照汇总（原文 Abstract & Table 1）

| 评估维度 | 单纯语言侧遗忘 (如 `GA`) | 偏好/单模块局部基线 (如 `NPO` / 单改 LLM) | **VLA-Forget（分层比率编辑 + PCGrad）** | 部署工程含义 |
| --- | :---: | :---: | :---: | --- |
| **定向遗忘有效率（Forgetting Efficacy）** | 表面极高（靠破坏输出头达成） | 存在视觉-投影通路残留 | **较强基线相对提升 $+10\%$** | 彻底压制目标触发词/场景下的不良动作 |
| **视觉感知特异性保留（Perceptual Specificity）** | 跨模态表征严重受损 | 共享目标物体识别退化 | **较强基线相对提升 $+22\%$** | 忘掉错误动作关联，但不把该物体看成“盲区” |
| **正常推理与任务成功率留存（Retention）** | 灾难性崩塌（不可部署） | 存在明显掉点折中 | **较强基线相对提升 $+9\%$** | 保留集正常操作成功率与动作反分词接口稳健 |
| **8-bit 量化后行为反弹率（Post-Quant Recovery）** | — | 浅层浮点偏置易被舍入抹平反弹 | **较强基线大幅降低 $-55\%$** | 经 INT8 边缘压缩上机后，已删行为极难复活 |

**实验关键结论**：
1. **不能只看单边“遗忘分”**：传统 `GA` 虽然能让遗忘集上的动作损失飙升，但代价是正常操作任务的动作词元语法与成功率同步崩溃；`VLA-Forget` 证明只有同时汇报 **遗忘率（$+10\%$）+ 感知特异性（$+22\%$）+ 保留任务成功率（$+9\%$）** 三角指标，才构成真正可接回机械臂控制环的有效编辑。
2. **部署压缩变换必须纳入具身安全审计**：将 8-bit 量化反弹率压低 **$55\%$** 是本文极具实战价值的警示——具身基座模型从服务器 FP16/BF16 检查点走向机载 INT8/INT4 引擎的最后一步模型压缩，本身就是安全治理可能失效的高危环节。

---

## 失效边界与工程代价

1. **机器遗忘绝非物理硬安全围栏（不可替代底层控制屏障）**：参数级遗忘本质上是削弱特定训练分布关联的统计编辑，没有任何形式化的物理碰撞零概率保证。遇到同义改写指令、极端分布外视角或物理动力学惯性外推时，模型仍可能输出越界动作；真机部署必须保留关节力矩限幅、控制障碍函数（CBF）与急停回路。
2. **遗忘集 $\mathcal{D} _ f$ 与保留集 $\mathcal{D} _ r$ 技能高度耦合时的帕累托死结**：若要求遗忘的行为与核心保留技能在物理动作流形上几乎重合（例如“忘掉用力砸碎玻璃杯”与“保留用力敲击钉子”共享相似的高速下压动作词元模式），任何参数编辑都必须在“擦除彻底度”与“敲击任务成功率”之间付出帕累托折中代价，且高质量错配探针集 $\mathcal{D} _ m$ 的构造本身需要精细的人工安全界定。
3. **近似遗忘无法提供密码学/信息论意义上的“零痕迹证明”**：不同于剔除数据后从零重训（Exact Unlearning），`VLA-Forget` 属于训练后近似参数编辑（Approximate Unlearning）。面对拥有白盒权重访问权限或高精度轨迹级[成员推断攻击（MIA）](/papers/membership-inference-vla/)的审计者，未被选中的冻结底层参数中是否仍残留可统计检出的历史轨迹指纹，仍是开放难题。
4. **向纯连续流匹配/扩散动作头迁移的接口差异**：本文主架构围绕 `OpenVLA-7B` 与 `π0-FAST` 等具备显式离散动作词元似然（Logits）的策略设计；若迁移至纯连续流匹配 ODE 速度场模型（如原版 [$\pi_0$](/papers/pi0/) 或 [SmolVLA](/papers/smolvla/)），由于不存在单步分类交叉熵，需将遗忘目标重新构造为连续轨迹流形上的能量排斥或速度场重定向损失。

---

## 技术谱系与导读关联

- **教程主线锚点**：衔接 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（`OpenVLA` 视觉编码-投影-离散动作桶三段式架构）、[Ch17: Sim-to-Real 与安全落地](../guide/ch17-sim-to-real.md) 及 [Ch21: 具身数据集全景](../guide/ch21-datasets.md)（大规模混源数据集 [Open X-Embodiment](/papers/open-x-embodiment/) 的训练后脏数据与合规治理）。
- **具身 VLA 安全、隐私与部署效率关联坐标**：
  - **风险诊断 $\leftrightarrow$ 模型修复闭环**：[Membership Inference VLA](/papers/membership-inference-vla/) 揭示了攻击者仅凭观测黑盒动作轨迹即可高置信度反推某条隐私示范是否在训练集里（**诊断记忆泄漏**），而本文 **VLA-Forget** 则提供了发现敏感或危险记忆后的**训练后定向擦除工具**；
  - **量化压缩与安全交叉**：与 [Efficient VLA Survey](/papers/efficient-vla-survey/)、[AC²-VLA](/papers/ac2-vla/) 联动阅读——端侧量化与稀疏加速不仅影响延迟和成功率，还会通过 `Post-Quantization Recovery` 直接改写安全对齐边界；
  - **系统级具身安全版图**：配合 [SafeEmbodAI](/papers/safeembodai/) 与 [具身智能信息物理安全综述](/papers/embodied-ai-security-cps-survey/)，区分模型参数层软治理与物理控制层硬安全防护的各自职责边界。

---

## 原文信息

```bibtex
@article{ranjan2026vlaforget,
  title   = {VLA-Forget: Vision-Language-Action Unlearning for Embodied Foundation Models},
  author  = {Ranjan, Ravi and Polyzou, Agoritsa},
  journal = {arXiv preprint arXiv:2604.03956},
  year    = {2026},
  url     = {https://arxiv.org/abs/2604.03956}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2604.03956](https://arxiv.org/abs/2604.03956)
- **PDF 链接**：[https://arxiv.org/pdf/2604.03956](https://arxiv.org/pdf/2604.03956)
- **官方代码仓库**：[https://github.com/raviranjan-ai/VLA-Forget](https://github.com/raviranjan-ai/VLA-Forget)
