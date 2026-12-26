---
title: "InstructVLA: Vision-Language-Action Instruction Tuning from Understanding to Manipulation"
slug: instructvla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2507.17520"
venue: ICLR
year: 2026
era: frontier
num: 194
generated_at: 2026-07-15
---

# InstructVLA：用 MoE 指令微调与潜动作流匹配专家打通多模态推理与闭环操作

## 一句话总结（TL;DR）

上海人工智能实验室 InternRobotics 团队（Shuai Yang 等人，arXiv:2507.17520，ICLR 2026）针对现有视觉-语言-动作模型（VLA）在纯动作轨迹微调后**灾难性遗忘预训练 VLM 多模态推理能力**、而外接闭源大模型（如 GPT-4o）拆解指令又面临**物理失配与秒级延迟**的核心矛盾，提出 **InstructVLA** 与 **视觉-语言-动作指令微调（VLA-IT）** 范式：
1. **双分支解耦架构（MoE LoRA 主干 + $N = 64$ 潜动作查询 + DINOv2-FiLM 流匹配动作专家）**：以紧凑的 `Eagle2-2B` 为多模态底座，在骨干内部注入**语言 LoRA 与动作 LoRA 双专家及动态门控头（Scale Head）**，通过 $64$ 个可学习动作查询抽取高层潜动作意图（Latent Action），再交由融合细粒度 `DINOv2` 空间特征与条件流匹配（Flow Matching）的动作专家以 $10$ 步采样解码连续 $7\text{-DoF}$ 动作块。
2. **两阶段训练与 650K VLA-IT 数据集**：先冻结主干预训练潜动作与动作专家（Stage 1），再冻结动作专家、在通用 VLM 语料与 **650K 条自建具身推理指令样本（VLA-IT）** 上联合微调双专家路由（Stage 2）；不仅在 `MMMU` / `MMStar` 上完整保住甚至微增 VLM 推理分数，还在新建的 **80 任务复杂指令基准 `SimplerEnv-Instruct`** 上超越微调版 [OpenVLA](/papers/openvla/) 达 **$+96\%$**、超越外接 `GPT-4o` 的动作专家达 **$+29\%\text{--}31.7\%$**（相对提升）。

---

## 场景与核心痛点

当家庭或桌面机械臂从“抓起可乐罐”这类固定模板短语，走向真实人类下达的复杂条件指令——例如“*洗完碗后把篮子里的小勺挑出来放进左边托盘*”或含否定与文字识别的“*不要碰红色方块，把印有字母 L 的积木挪到字母 V 旁边*”时，现有三条主流技术路线各自撞上硬边界：

1. **纯动作监督微调（Action-Only Fine-Tuning）引发灾难性遗忘**：以 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)、[SpatialVLA](/papers/spatialvla/) 或 [CogACT](/papers/cogact/) 为代表的模型虽然以预训练 VLM 初始化，但后续训练只用单一的机器人末端轨迹误差反向传播。由于常见机械臂数据集（如 [Open X-Embodiment](/papers/open-x-embodiment/)）的文本标签高度单调重复，全参数或单适配器更新会迅速覆盖 VLM 原本掌握的 OCR 识字、否定逻辑与跨物体空间推理权重——机器人学会了平稳伸手，却听不懂稍微绕一点的人话。
2. **外挂闭源大模型（External System-2 + Action Policy）存在物理接地断层与通信延迟**：另一类做法让云端 `GPT-4o` 先看图把复杂指令改写成原子技能句子，再喂给底层控制策略。但外部大模型既不知道机械臂当前关节限位与夹爪碰撞体积，也无法感知执行中途物体的滑移微变，常输出底层策略根本没学过的非法子目标；同时每次重规划伴随数百毫秒至数秒的 API 往返阻塞，破坏高频闭环反应。
3. **训练语料缺乏“多模态场景理解 $\leftrightarrow$ 物理动作意图”的同分布监督**：互联网图文数据只有问答没有机器人动作，而机器人遥操作轨迹只有电机指令没有场景因果解释。强行把两类异构损失压在同一套共享线性层上会产生严重的**任务梯度干扰（Task Interference）**：语言生成偏好语义抽象特征，而连续控制极度依赖毫米级局部几何边缘。

---

## 方法拆解

InstructVLA（基于 **Eagle2-2B** 视觉-语言主干）通过“主干内分专家动态路由 + 潜动作语义缓冲层 + 细粒度视觉调制的流匹配动作专家 + 两阶段隔离训练”，将推理保留与高频精确控制装进同一套端到端权重中：

```text
【输入】 当前 RGB 观测图像 I_t + 复杂自然语言指令 l (含否定/OCR/场景条件) + [可选] 本体状态 s_t
   │
   ├──────────────────────────┐
   ▼ [1. Eagle2-2B 多模态主干 + MoE LoRA 动态适配]          ▼ [细粒度几何支路]
 视觉 Token + 指令 Token ──► 冻结线性层 W_0               DINOv2 ViT 编码器
   + Scale Head 动态门控: λ_lang·ΔW_lang + λ_act·ΔW_act      │ 输出高分辨率空间特征 F_DINO
   │                                                        │
   ├──► (语言模式 λ_lang 主导) 自回归生成文本问答 / 显式推理链 r_{1:M}
   │
   └──► (动作模式 λ_act 主导) N=64 个可学习动作查询 Q ∈ R^{64×D} 交叉注意读取主干隐状态
                │ 抽出任务级潜动作表征 C ∈ R^{64×D}
                ▼
         [2. FiLM 空间调制 + 条件流匹配动作专家 (Flow-Matching Action Expert)]
         用 C 生成通道缩放/偏置 (γ, β) ──► FiLM(F_DINO, C) 聚焦目标局部几何
         拼接带噪动作块 A^τ ∈ R^{H×7} 与流时间步 τ ∈ [0, 1] ──► Transformer 预测速度场 v_θ
                │ K=10 步欧拉积分 (s=0.999)
                ▼
【输出】 连续 7-DoF 末端动作块 Â_{t:t+H} ∈ R^{H×7} (Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper)
```

### 1. MoE LoRA 动态路由与 $N = 64$ 潜动作缓冲层

为了不让语言推理梯度与动作控制梯度在同一组参数里“抢地盘”，InstructVLA 冻结 `Eagle2-2B` 的原始主干矩阵 $\mathbf{W} _ {0} \in \mathbb{R}^{d _ {\text{out}} \times d _ {\text{in}}}$，并行挂载两组秩 $r = 128$ 的低秩专家适配器——**语言专家** $\Delta \mathbf{W} _ {\text{lang}} = \frac{\alpha}{r} \mathbf{B} _ {\text{lang}} \mathbf{A} _ {\text{lang}}$ 与**动作专家** $\Delta \mathbf{W} _ {\text{act}} = \frac{\alpha}{r} \mathbf{B} _ {\text{act}} \mathbf{A} _ {\text{act}}$，并由一个轻量级**尺度门控头（Scale Head）**根据当前层输入上下文隐状态 $\mathbf{x} \in \mathbb{R}^{d _ {\text{in}}}$ 动态预测专家门控系数 $\lambda _ {k}(\mathbf{x}) \in [0, 1]$：

$$\mathbf{h} = \mathbf{W} _ {0} \mathbf{x} + \sum _ {k \in \lbrace \text{lang}, \text{act} \rbrace} \lambda _ {k}(\mathbf{x}) \cdot \frac{\alpha}{r} \mathbf{B} _ {k} \mathbf{A} _ {k} \mathbf{x}$$

当模型处于多模态问答或输出思维链文本词元时，门控头自动抬高 $\lambda _ {\text{lang}}$；当序列进入动作预测阶段，系统拼接 **$N = 64$ 个可学习动作查询向量（Learnable Action Queries）** $\mathbf{Q} \in \mathbb{R}^{N \times D}$，此时 $\lambda _ {\text{act}}$ 主导前向计算，$\mathbf{Q}$ 通过注意力机制从 VLM 隐状态中汇聚出与当前物理子目标对齐的**潜动作表征（Latent Actions）** $\mathbf{C} \in \mathbb{R}^{64 \times D}$（原文对 $N \in \lbrace 16, 32, 64, 128 \rbrace$ 做过消融：$N = 16$ 表达复杂多阶段动作容量不足，$N = 128$ 带来冗余开销而收益饱和，$N = 64$ 是动作多样性与训练效率的最优折中点）。

### 2. DINOv2-FiLM 几何增强与条件流匹配动作专家

VLM 自身的视觉编码器（面向图文语义对齐训练）往往丢失抓取边缘的亚厘米级空间高频细节。因此 InstructVLA 的底层动作专家额外引入了擅长像素级几何对应关系的 **DINOv2 ViT** 提取空间特征图 $\mathbf{F} _ {\text{DINO}}$，并用上层传下来的潜动作 $\mathbf{C}$ 通过 **特征线性调制（FiLM, Feature-wise Linear Modulation）** 对视觉通道做仿射门控，强迫底层网络只盯住指令所指的目标物体区域：

$$\widetilde{\mathbf{F}} _ {\text{vis}} = \operatorname{FiLM}\big(\mathbf{F} _ {\text{DINO}}, \mathbf{C}\big) = \boldsymbol{\gamma}(\mathbf{C}) \odot \mathbf{F} _ {\text{DINO}} + \boldsymbol{\beta}(\mathbf{C})$$

随后，动作专家采用**条件流匹配（Conditional Flow Matching）**生成未来 $H$ 步连续 $7\text{-DoF}$ 机器人动作块 $\mathbf{A}^{1} = \mathbf{a} _ {t:t+H} \in \mathbb{R}^{H \times 7}$。采样高斯先验噪声 $\mathbf{A}^{0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与流时间步 $\tau \in [0, 1]$（上界截断系数 $s = 0.999$ 以保持数值稳定），构造线性插值轨迹 $\mathbf{A}^{\tau} = \tau \mathbf{A}^{1} + (1 - \tau) \mathbf{A}^{0}$，最小化预测速度场 $\mathbf{v} _ {\theta}$ 与直线目标速度 $(\mathbf{A}^{1} - \mathbf{A}^{0})$ 的均方误差：

$$\mathcal{L} _ {\text{FM}}(\theta) = \mathbb{E} _ {\tau, \mathbf{A}^{0}, \mathbf{A}^{1}} \Big\lVert \mathbf{v} _ {\theta}\big(\mathbf{A}^{\tau}, \tau \mid \widetilde{\mathbf{F}} _ {\text{vis}}, \mathbf{C}, \mathbf{s} _ {t}\big) - \big(\mathbf{A}^{1} - \mathbf{A}^{0}\big) \Big\rVert _ {2}^{2}$$

推理时从 $\hat{\mathbf{A}}^{0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，仅在轻量动作专家上执行 $K = 10$ 步显式欧拉积分（步长 $\Delta \tau = 0.1$）即可输出平滑连续控制量。

### 3. 两阶段隔离训练与 650K VLA-IT 联合优化账本

若从零同时更新所有模块，未收敛的动作噪声会直接冲垮 VLM 语义空间。InstructVLA 采用严格的两阶段解耦日程：
- **Stage 1（动作预训练 · 得到 `InstructVLA-Expert`）**：冻结 `Eagle2-2B` 基础权重，仅开启 **Action LoRA**、$N = 64$ 动作查询 $\mathbf{Q}$ 与底层 **流匹配动作专家**，在大规模异构机械臂操作轨迹上纯粹最小化 $\mathcal{L} _ {\text{FM}}$，先把“VLM 隐状态 $\to$ 潜动作 $\mathbf{C}$ $\to$ 物理动作块”的控制通路训扎实。
- **Stage 2（VLA-IT 指令微调 · 得到 `InstructVLA-Generalist`）**：**完全冻结 Stage 1 训好的底层流匹配动作专家**，新增 **Language LoRA** 与 **MoE Scale Head**，在三类混合语料——① 标准多模态 VLM 问答数据集、② 机器人操作数据、③ 论文专门构建的 **650K 样本 VLA-IT 数据集**（基于真实机器人场景合成具身图像描述、空间关系问答、否定/多步任务聚合与情境推理标注）上联合优化语言交叉熵与动作流匹配总目标（Stage 2 在 8 张 A100 GPU 上约 12 小时即可收敛）：

$$\mathcal{L} _ {\text{VLA-IT}} = \mathcal{L} _ {\text{LM}}\big(r _ {1:M} \mid \mathbf{I} _ {t}, \ell\big) + \eta \cdot \mathcal{L} _ {\text{FM}}(\theta)$$

#### 最小手算算例（LoRA 双专家参数开销、门控分流与推理耗时拆解）

以 `Eagle2-2B` 中一层典型隐藏维度 $d = 2048$ 的方形线性投影矩阵 $\mathbf{W} _ {0} \in \mathbb{R}^{2048 \times 2048}$ 为例，核对 MoE LoRA 的参数与前向路由行为：
1. **双专家参数占比**：全量矩阵含 $2048 \times 2048 = \mathbf{4{,}194{,}304}$ 个参数；挂载秩 $r = 128$ 的单个 LoRA 专家（$\mathbf{A} _ {k} \in \mathbb{R}^{128 \times 2048}, \mathbf{B} _ {k} \in \mathbb{R}^{2048 \times 128}$）参数量为 $2 \times 2048 \times 128 = \mathbf{524{,}288}$（仅占原层 $12.5\%$），语言 + 动作双专家合计占该投影层的 $25\%$，而原始 $4.19\text{M}$ 参数全程冻结锁定，从物理上杜绝了预训练知识被覆写。
2. **两模式门控切换数值轨迹**：当输入复杂指令“*把写着 L 的积木移到 V 旁边，不要动红块*”并启用推理期思维链（Inference-Time Textual Reasoning）时：
   - **前 $M = 18$ 个文本推理步**（模型先输出 `"Target is block 'L' at center-left; destination is beside block 'V'..."`）：Scale Head 激活语言通路（典型权重如 $\lambda _ {\text{lang}} = 0.92, \lambda _ {\text{act}} = 0.08$），利用 OCR 与空间常识消解否定歧义；
   - **随后并入 $N = 64$ 个动作查询一次并行前向**：Scale Head 切向动作通路（如 $\lambda _ {\text{lang}} = 0.11, \lambda _ {\text{act}} = 0.89$），一次性并行抽出 $\mathbf{C} \in \mathbb{R}^{64 \times 2048}$；
   - **10 步流匹配解码**：`Eagle2-2B` 与 `DINOv2` 特征均只算 **1 次**，后续 $\tau = 0, 0.1, \dots, 0.9$ 共 $10$ 步欧拉更新仅在窄小的动作专家内循环，既拿到显式符号推理增益，又避开了 [OpenVLA](/papers/openvla/) 逐维自回归解码大模型的缓慢串行瓶颈。

---

## 关键实验与消融

为填补传统桌面基准只考“拿起某物”原子短语的盲区，作者构建了包含 **80 个闭环控制任务**的扩展评测集 **`SimplerEnv-Instruct`**（基于 [SimplerEnv](/papers/simpler-env/) 的 Google Robot 与 WidowX 双本体，划分为 **Task / Instruction Aggregation 多步/组合指令**与 **Situated Reasoning 情境常识/OCR/否定推理**两大类），同时在原版 `SimplerEnv`、通用多模态基准（`MMMU`、`MMStar` 等）与真实 **Franka Research 3 (FR3)** 机械臂上完成系统验证。

### 1. 动作控制泛化与多模态推理保留核心对比（原文 Table 2 & Stage 消融汇总）

| 评测基准 / 能力维度 | 对比基线表现 | InstructVLA 表现与相对增益 | 机制归因 |
| --- | --- | --- | --- |
| **原版 [SimplerEnv](/papers/simpler-env/)（域内原子任务）** | [SpatialVLA](/papers/spatialvla/) / [OpenVLA](/papers/openvla/) / [CogACT](/papers/cogact/) | `InstructVLA-Expert` 较 [SpatialVLA](/papers/spatialvla/) 取得 **$+30.5\%\text{--}33.3\%$** 相对提升 | `DINOv2-FiLM` 细粒度几何调制 + $10$ 步流匹配连续动作块精度更高 |
| **`SimplerEnv-Instruct`（80 任务零样本复杂指令）** | 微调版 [OpenVLA](/papers/openvla/)；[CogACT](/papers/cogact/)（在情境推理上急剧退化） | `InstructVLA-Generalist` 较微调 [OpenVLA](/papers/openvla/) 相对提升 **$+96\%$** | 纯动作微调基线丢失复杂语言理解，650K VLA-IT 赋予强组合与否定泛化 |
| **对比外挂闭源 System-2（`Action Expert + GPT-4o`）** | 外部 `GPT-4o` 解析指令再喂给动作专家 | `InstructVLA-Generalist` 相对胜出 **$+29.0\%\text{--}31.7\%$** | 端到端潜动作 $\mathbf{C}$ 消除了 `GPT-4o` 文本拆解与底层技能空间的接口错配 |
| **通用多模态基准（`MMMU` / `MMStar`）** | Action-only 微调模型出现严重掉点遗忘 | Stage 2 保住甚至微增 VLM 能力（`MMMU` $\approx 43.8\text{--}44.2$，`MMStar` $\approx 56.2\text{--}56.7$） | 冻结 Stage 1 动作专家 + MoE LoRA 动态分流彻底隔离了跨任务梯度冲突 |

### 2. 关键消融结论

1. **拿掉 `DINOv2` 独立视觉支路的代价**：若底层动作专家不接 `DINOv2` 特征而仅靠 VLM 传下来的 $64$ 个潜动作词元盲解轨迹，精细抓取成功率大幅滑坡——证明高层 VLM 潜动作只能编码“去抓哪块区域、做什么动作”的语义意图，毫米级末端对准仍高度依赖高空间分辨率视觉特征。
2. **VLA-IT 语料多样性与推理期思维链扩展（Inference-Time Scaling）**：在 Stage 2 中混入具身问答（QA）与场景描述数据显著拉升了 `SimplerEnv-Instruct` 零样本表现；推理阶段允许模型在触发动作查询前先自回归生成一段简短的场景文本推理链，能在多干扰物与隐式常识任务上进一步换取更高的操作成功率。

---

## 失效边界与工程代价

1. **推理期显式文本思维链（CoT）带来的首帧控制延迟跳变**：当开启“先输出文本推理、再抽取潜动作”模式时，`Eagle2-2B` 必须先串行自回归解码十几个至数十个文本 Token 才能触发动作专家，使单次决策延迟从纯潜动作模式的上百毫秒拉长数倍；在传送带抓取或动态避障等强实时场景下，无法每步都跑完整文本思维链，只能退回阶段性触发或纯潜动作直出。
2. **双视觉编码器（Eagle2 内置 ViT + 独立 DINOv2）与两阶段流水线的显存/工程成本**：尽管语言底座仅 2B 规模，但推理时需同时驻留 VLM 视觉塔、2B 语言主干、双套 $r = 128$ LoRA 矩阵、`DINOv2` 编码器与流匹配动作专家，边缘板载显存与算力开销显著高于 [SmolVLA](/papers/smolvla/)（0.45B）等极简架构；同时 650K VLA-IT 合成标注若存在大模型幻觉偏差，也会在特定长尾常识上误导潜动作意图。
3. **语义听懂 $\neq$ 物理灵巧力控与安全拒止**：`SimplerEnv-Instruct` 与 FR3 真机验证仍集中在平行夹爪的刚体抓放、推拉抽屉与积木排列；对于需要高频力觉柔顺反馈的紧公差装配、柔性织物操控，或面对人类下达的物理危险指令（如“把装满开水的杯子倒向插座”）时的主动安全拒止，模型尚缺乏力控闭环与形式化安全护栏。

---

## 技术谱系与导读关联

- **教程主线锚点**：直接对应 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（破解 VLA 动作微调灾难性遗忘的代表性架构）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（潜动作条件化的 Flow Matching 连续动作专家）以及 [Ch10: 具身规划与推理](../guide/ch10-planning.md)（把外挂 LLM System-2 内化进统一端到端模型）。
- **前后代表工作坐标对比**：
  - 对比 [OpenVLA](/papers/openvla/) / [SpatialVLA](/papers/spatialvla/) / [CogACT](/papers/cogact/)：后三者聚焦把 VLM 训成强动作策略，但在复杂否定与情境推理指令上易遗忘或过拟合原子模板；InstructVLA 用 **MoE LoRA + 650K VLA-IT** 证明了“2B 小底座也能同时保住通用 VLM 智商与强操作控制”；
  - 对比 [$\pi_{0.5}$](/papers/pi05/) 与 [HiMoE-VLA](/papers/himoe-vla/)：同属“高层语义/子目标推理 + 底层流匹配动作专家”协同路线，InstructVLA 的独特贡献在于轻量级 LoRA 专家动态门控与专门检验指令推理闭环的 `SimplerEnv-Instruct` 80 任务基准；
  - 对比 [villa-X](/papers/villa-x/) / [Universal Actions](/papers/universal-actions/)：后两者从无标注视频中无监督提取帧间潜动作（Latent Action），而 InstructVLA 的潜动作是通过 $N = 64$ 可学习查询在 VLM 指令微调空间与 `DINOv2-FiLM` 物理控制头之间建立的语义缓冲接口。

---

## 原文信息

```bibtex
@inproceedings{yang2026instructvla,
  title     = {Vision-Language-Action Instruction Tuning: From Understanding to Manipulation},
  author    = {Yang, Shuai and Li, Hao and Wang, Bin and Chen, Yilun and Tian, Yang and Wang, Tai and Wang, Hanqing and Zhao, Feng and Liao, Yiyi and Pang, Jiangmiao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2507.17520}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2507.17520](https://arxiv.org/abs/2507.17520)
- **OpenReview 评审页**：[https://openreview.net/forum?id=tsxwloasw5](https://openreview.net/forum?id=tsxwloasw5)
- **官方开源代码与基准仓库**：[https://github.com/InternRobotics/InstructVLA](https://github.com/InternRobotics/InstructVLA)
