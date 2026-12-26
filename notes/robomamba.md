---
title: RoboMamba
slug: robomamba
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2406.04339'
venue: NeurIPS
year: 2024
era: frontier
num: 120
generated_at: 2026-07-01T00:00:00.000Z
---

# RoboMamba：用线性状态空间主干与 3.7M 轻量策略头兼顾具身推理与实时操作

## 一句话总结（TL;DR）

RoboMamba 将多模态具身大模型的主干从二次复杂度自注意力 Transformer 替换为线性复杂度的选择性状态空间模型 `Mamba-2.8B`，通过“视觉-语言与机器人任务规划联合预训练 + 冻结主干仅微调 **3.7M 参数（占比 0.1%）** 的连续三维位姿轻量策略头”，在关节物体操作与具身推理基准上超越 ManipLLM 等 Transformer 基线，同时将端到端推理提速 **3 倍**（长文本推理解码最快达 **7 倍**）。

- **线性递推主干消除 KV Cache 膨胀**：依靠 Mamba 的输入依赖选择性扫描（Selective Scan），处理高清视觉块与多轮高层规划文本时仅维护固定大小隐状态，避免 Transformer 随序列拉长而平方级暴涨的计算开销。
- **推理与操作知识内化于同一主干**：先用通用图文指令与机器人高层推理问答（如 `RoboVQA`、可供性分析）联合训练 Mamba 主干，使模型末端隐状态天然蕴含物体可操作部位与空间朝向先验。
- **0.1% 参数极速适配连续 6-DoF 动作**：下游动作微调阶段完全冻结 2.8B 多模态主干，仅用单卡约 20 分钟训练两个极简 MLP 分支直接回归 $\mathrm{SE}(3)$ 连续位姿与夹爪状态，避免小样本机器人演示冲垮通用视觉常识。

---

## 场景与核心痛点

将多模态大模型部署到真实 7 自由度机械臂闭环控制时，基于 Transformer 的第一代 VLA 与具身多模态模型（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)、[RoboFlamingo](/papers/roboflamingo/)、ManipLLM）面临三个硬性工程卡点（论文 Section 1 & Section 2）：

1. **自注意力 $\mathcal{O}(L^{2})$ 算力与 KV Cache 显存瓶颈**：一张 $224 \times 224$ 图像经 `ViT-L/14` 切分即占去 256 个视觉 token；一旦接入多视角相机、多帧历史或让模型在出动作前先生成一段高层子任务推理（Chain-of-Thought），总序列长度 $L$ 很容易突破 $1000\text{–}2000$。Transformer 每层都要计算 $L \times L$ 注意力矩阵并持续追加历史 KV Cache，导致单步延迟飙升至数百毫秒，难以支撑流畅的机载实时闭环反馈。
2. **高层语义推理与底层连续控制割裂**：传统小策略（如 [Diffusion Policy](/papers/diffusion-policy/)）能高频输出连续位姿，但缺乏开放场景的物理常识与长程子任务拆解能力；而自回归离散动作 VLA 把 7 维动作量化为词表 token 逐词解码，每步控制需串行跑 7 次数十亿参数主干前向，既损失连续位姿精度又拖慢控制频率。
3. **重参数动作微调成本高且易遗忘**：为了让多模态大模型学会控制机械臂，[RoboFlamingo](/papers/roboflamingo/) 需更新约 **1.8B** 参数的跨层交叉注意力与策略模块，ManipLLM 也需微调 **41.3M** 适配器参数。在仅数百条真机或铰接物体演示数据上更新数千万至十亿参数，不仅训练耗时数小时，还极易发生过拟合与视觉常识灾难性遗忘。

---

## 方法拆解

### 1. 端到端张量链路与模型组件（论文 Section 3.1, Figure 2）

RoboMamba 由视觉编码器、跨模态 MLP 投影桥、`Mamba-2.8B` 状态空间语言主干，以及并行的语言解码头与轻量 $\mathrm{SE}(3)$ 策略头组成。各模块输入输出张量尺寸与职责如下：

| 模块组件 | 具体规格与参数规模 | 输入张量形状 | 输出张量形状与物理含义 |
| :--- | :--- | :---: | :--- |
| **视觉编码器** | 冻结的 `CLIP ViT-Large/14`（约 304M） | RGB 图像 $\mathbf{I} \in \mathbb{R}^{3 \times 224 \times 224}$ | $16 \times 16$ 视觉块特征 $\mathbf{F} _ {v} \in \mathbb{R}^{256 \times 1024}$ |
| **跨模态投影器** | 2 层 MLP（GELU 激活） | $\mathbf{F} _ {v} \in \mathbb{R}^{256 \times 1024}$ | 对齐后的视觉嵌入 $\mathbf{E} _ {v} \in \mathbb{R}^{256 \times 2560}$ |
| **文本嵌入层** | 子词分词器 + Embedding | 自然语言指令文本（长度 $L _ {\text{txt}}$） | 文本词嵌入 $\mathbf{E} _ {l} \in \mathbb{R}^{L _ {\text{txt}} \times 2560}$ |
| **SSM 多模态主干** | `Mamba-2.8B`（64 层，$D = 2560, N = 16$） | 拼接序列 $\mathbf{X} \in \mathbb{R}^{(256 + L _ {\text{txt}}) \times 2560}$ | 逐位置上下文隐状态 $\mathbf{H} \in \mathbb{R}^{(256 + L _ {\text{txt}}) \times 2560}$ |
| **语言推理头** | 线性词表分类头 `LM Head` | 隐状态序列 $\mathbf{H}$ | 自回归输出场景问答、可供性与任务规划文本 |
| **轻量策略头** | **3.7M 参数**双分支 `Policy Head` | 序列末尾全局聚合态 $\mathbf{h} _ {\text{last}} \in \mathbb{R}^{2560}$ | 末端三维位移 $\hat{\mathbf{p}} \in \mathbb{R}^{3}$（米）、旋转 $\hat{\mathbf{R}} \in \mathrm{SO}(3)$、夹爪 $\hat{g} \in [0, 1]$ |

完整的数据流与三阶段训练解耦结构如下：

```text
RGB 观测图 I ∈ R^{3 × 224 × 224}
  └──► 冻结 CLIP ViT-L/14 (stride=14) ──► F_v ∈ R^{256 × 1024}
                                              │
                                       2-Layer MLP 投影桥
                                              ▼
                                       E_v ∈ R^{256 × 2560} ──┐
                                                              ├─► 序列拼接 X ∈ R^{(256 + L_txt) × 2560}
自然语言指令 l ("拉开最上面的抽屉")                             │
  └──► Tokenizer + Word Embedding ───► E_l ∈ R^{L_txt × 2560} ┘
                                                              │
                                                              ▼
                                     ┌──────────────────────────────────────────────┐
                                     │   Mamba-2.8B 主干 (64 层选择性状态空间块)     │
                                     │   每步仅更新定长状态 S_k ∈ R^{2D × 16}       │
                                     │   推理复杂度 O(L)，零 KV Cache 累积          │
                                     └──────────────────────┬───────────────────────┘
                                                            │
                           ┌────────────────────────────────┴────────────────────────────────┐
                           ▼ [高层语义与任务规划分支]                                        ▼ [Stage 2 仅训此 3.7M 模块]
                 LM Head 自回归文本生成                                              轻量 SE(3) Policy Head (双 MLP)
           ("先抓住顶部抽屉把手，沿水平向外拉")                                      ├─► Pose-MLP  ──► 3D 位置 p ∈ R^3 (单位: m)
                                                                                     └─► Rot/Grip  ──► 6D 连续旋转 r ∈ R^6 + 夹爪 g
```

### 2. 核心数学机制：选择性状态空间递推与 $\mathrm{SE}(3)$ 策略回归

#### （1）Mamba 选择性状态空间离散化与递推（论文 Section 3.1）

连续时间线性状态空间模型（SSM）通过隐状态向量 $\mathbf{s}(t) \in \mathbb{R}^{N}$ 将一维输入信号 $x(t) \in \mathbb{R}$ 映射为输出 $y(t) \in \mathbb{R}$。在 Mamba 块内部，特征通道先经扩展系数 $E = 2$ 投影至内部维度 $D _ {\text{in}} = 2D = 5120$，每个通道独立维护一个 $N = 16$ 维的状态向量。

传统线性时不变（LTI）SSM 的状态转移矩阵固定不变，无法根据当前读到的视觉块是“桌面空白背景”还是“抽屉门把手”动态决定记忆与遗忘。RoboMamba 采用 Mamba 的**选择性扫描机制（Selective Scan）**，令第 $k$ 个 token 处的离散化步长 $\boldsymbol{\Delta} _ {k}$、输入矩阵 $\mathbf{B} _ {k}$ 与输出矩阵 $\mathbf{C} _ {k}$ 直接成为当前输入特征 $\mathbf{x} _ {k} \in \mathbb{R}^{D _ {\text{in}}}$ 的函数：

$$\mathbf{B} _ {k} = \mathbf{W} _ {B} \mathbf{x} _ {k}, \qquad \mathbf{C} _ {k} = \mathbf{W} _ {C} \mathbf{x} _ {k}, \qquad \boldsymbol{\Delta} _ {k} = \operatorname{Softplus}\!\left(\mathbf{W} _ {\Delta} \mathbf{x} _ {k} + \mathbf{b} _ {\Delta}\right)$$

其中 $\mathbf{B} _ {k}, \mathbf{C} _ {k} \in \mathbb{R}^{N}$ 为当前 token 的写入与读取投影权重，$\boldsymbol{\Delta} _ {k} \in \mathbb{R} _ {>0}^{D _ {\text{in}}}$ 为控制记忆驻留时长的正步长门控。随后通过零阶保持（Zero-Order Hold, ZOH）将连续对角状态矩阵 $\mathbf{A} \in \mathbb{R}^{N \times N}$（通常初始化为负实数对角元以保证指数衰减稳定性）离散化为第 $k$ 步专属的转移系数：

$$\overline{\mathbf{A}} _ {k} = \exp\!\left(\boldsymbol{\Delta} _ {k} \mathbf{A}\right), \qquad \overline{\mathbf{B}} _ {k} = \left(\boldsymbol{\Delta} _ {k} \mathbf{A}\right)^{-1}\!\left(\exp(\boldsymbol{\Delta} _ {k} \mathbf{A}) - \mathbf{I}\right) \cdot \boldsymbol{\Delta} _ {k} \mathbf{B} _ {k}$$

离散化后，序列前向演变为严格线性的状态递推：

$$\mathbf{s} _ {k} = \overline{\mathbf{A}} _ {k} \mathbf{s} _ {k - 1} + \overline{\mathbf{B}} _ {k} \mathbf{x} _ {k}, \qquad \mathbf{y} _ {k} = \mathbf{C} _ {k}^{\top} \mathbf{s} _ {k}$$

物理直觉非常直接：当 $\boldsymbol{\Delta} _ {k} \to 0$ 时，$\overline{\mathbf{A}} _ {k} \to \mathbf{I}$ 且 $\overline{\mathbf{B}} _ {k} \to \mathbf{0}$，模型无视当前冗余背景视觉块、原封不动保留历史状态 $\mathbf{s} _ {k-1}$；当模型扫到目标把手或关键动词使 $\boldsymbol{\Delta} _ {k}$ 变大时，$\overline{\mathbf{A}} _ {k}$ 迅速衰减清空旧噪声，同时放大 $\overline{\mathbf{B}} _ {k}$ 将关键空间几何特征写入状态记忆。训练时利用硬件感知的并行关联扫描（Parallel Associative Scan）跑满 GPU 吞吐，推理时则退化为每步 $\mathcal{O}(1)$ 显存与算力的循环更新。

#### （2）三阶段训练与 $\mathrm{SE}(3)$ 连续位姿损失（论文 Section 3.2 & Section 3.3）

RoboMamba 通过三步解耦训练将通用感知、具身推理与精细动作串起来：

1. **Stage 1.1 跨模态预对齐**：冻结 `CLIP ViT-L/14` 与 `Mamba-2.8B`，仅在图文配对语料（558K 样本）上以自回归交叉熵训练 2 层 MLP 投影桥，打通视觉块到 SSM 词向量空间的映射。
2. **Stage 1.2 通用视觉与机器人推理联合微调（Co-Training）**：保持 `CLIP` 冻结，解冻 MLP 投影桥与整个 `Mamba-2.8B` 主干，混合通用视觉指令集（如 LLaVA-665K）与机器人专属推理数据（如 `RoboVQA` 长程子任务规划与操作可供性问答）进行自回归训练。这一步迫使 Mamba 末端隐状态编码“哪里能抓、该沿哪个轴发力”的物理语义。
3. **Stage 2 冻结主干的 0.1% 参数策略微调**：彻底冻结已具备具身推理能力的视觉编码器、投影桥与 `Mamba-2.8B`，仅在序列最后一个有效 token 的隐状态 $\mathbf{h} _ {\text{last}} \in \mathbb{R}^{2560}$ 后挂载总计 **3.7M 参数**的双 MLP 策略头，预测机械臂末端执行器的连续目标位姿。为避免欧拉角万向节死锁，旋转采用 6D 连续表示经 Gram-Schmidt 正交化还原为旋转矩阵 $\hat{\mathbf{R}} \in \mathrm{SO}(3)$，联合损失函数定义为：

$$\mathcal{L} _ {\text{policy}} = \lambda _ {p} \left\lVert \hat{\mathbf{p}} - \mathbf{p} \right\rVert _ {1} + \lambda _ {r} \arccos\!\left(\frac{\operatorname{Tr}(\hat{\mathbf{R}}^{\top}\mathbf{R}) - 1}{2}\right) + \lambda _ {g} \operatorname{BCE}\!\left(\hat{g}, g\right)$$

其中第一项为三维位置 $\mathbf{p} \in \mathbb{R}^{3}$ 的 $L _ {1}$ 误差，第二项为预测旋转矩阵 $\hat{\mathbf{R}}$ 与真值 $\mathbf{R}$ 之间的 $\mathrm{SO}(3)$ 测地线夹角距离（单位：弧度），第三项为夹爪开合状态 $g \in \lbrace 0, 1 \rbrace$ 的二元交叉熵。

### 3. 最小手算算例：选择性门控数值走通与 $\mathcal{O}(L)$ vs $\mathcal{O}(L^{2})$ 开销账本

1. **单通道选择性记忆/遗忘手算**：取单个状态维度 $A = -1.0$，上一时刻已记住“目标在画面左侧”的状态值 $s _ {k-1} = 1.0$，当前输入特征值 $x _ {k} = 2.0$，输入投影 $B _ {k} = 0.5$：
   - **扫到空白桌面 patch**：门控输出极小步长 $\Delta _ {k} = 0.01$。代入公式得 $\overline{A} _ {k} = e^{-0.01} \approx 0.9900$，$\overline{B} _ {k} \approx 0.01 \times 0.5 = 0.0050$。更新后状态 $s _ {k} = 0.9900 \times 1.0 + 0.0050 \times 2.0 = 1.0000$，旧记忆保真度达 $99\%$，背景干扰几乎零写入。
   - **扫到红色抽屉把手 patch**：门控激活大步长 $\Delta _ {k} = 2.0$。此时 $\overline{A} _ {k} = e^{-2.0} \approx 0.1353$，$\overline{B} _ {k} = (-2.0)^{-1}(0.1353 - 1.0) \times (2.0 \times 0.5) = 0.4323$。更新后状态 $s _ {k} = 0.1353 \times 1.0 + 0.4323 \times 2.0 = 0.9999$，其中高达 $86.5\%$ 的分量已被新捕获的把手特征接管。
2. **单帧 vs 多轮具身推理的算力与缓存账本**：对比单帧短指令（$L _ {1} = 300$，含 256 视觉 + 44 文本）与 4 视角/多步规划长上下文（$L _ {2} = 1200$，扩大 $4$ 倍）：
   - **同级 2.8B Transformer**：单层自注意力配对数从 $300^{2} = 9 \times 10^{4}$ 暴涨至 $1200^{2} = 1.44 \times 10^{6}$（算力膨胀 **$16$ 倍**），且 KV Cache 显存随 $L$ 同步翻 4 倍；
   - **`RoboMamba-2.8B`（64 层，$D _ {\text{in}} = 5120, N = 16$）**：序列拉长 4 倍时，状态扫描乘加次数严格只增长 **$4$ 倍**；而在自回归生成规划文本或连续多步交互时，全网只需驻留固定大小的状态张量 $64 \times 5120 \times 16 \times 2\text{ Bytes (FP16)} \approx \mathbf{10.49\text{ MB}}$，无论交互持续 300 步还是 10000 步，状态缓存恒为 10.49 MB 不变。

---

## 关键实验与消融

### 1. 通用多模态与机器人长程推理对比（论文 Table 1）

作者在通用视觉问答（`VQAv2`、`GQA`、`POPE`、`ScienceQA`）与真实机器人长程任务规划基准 `RoboVQA` 验证集上，将 RoboMamba 与同规模及更大规模的 Transformer MLLM 进行了速度和精度双维对比：

| 模型 | 主干架构与规模 | RoboVQA (BLEU-1 / BLEU-4) | 通用 VLM 综合表现 | 相对 Transformer 推理速度 |
| :--- | :--- | :---: | :--- | :---: |
| `LLaMA-AdapterV2`（ManipLLM 底座） | LLaMA-7B（Transformer） | 显著低于 RoboMamba | 7B 适配器基准 | $1.0\times$（基准） |
| `LLaVA-1.5` / `TinyLLaVA` | Vicuna-7B / 3B（Transformer） | 未针对具身规划对齐 | 同级开源 VLM 标杆 | 受限于 $\mathcal{O}(L^{2})$ 与 KV Cache |
| **RoboMamba（本文）** | **`Mamba-2.8B`（SSM）** | **BLEU-4 达 42.8** | 追平甚至优于同级 3B/7B VLM | **VLA 整体快 $3\times$，推理解码最快达 $7\times$** |

关键结论：在 `RoboVQA` 多步规划与可供性问答上，2.8B 的 RoboMamba 凭借联合指令训练取得 **42.8** 的 BLEU-4 高分，同时在自回归生成长段规划指令时比 7B `LLaMA-AdapterV2` 提速最高达 **7 倍**。

### 2. SAPIEN 仿真铰接物体操作与真机实验（论文 Table 2 & Section 4.3）

在基于 [SAPIEN](/papers/sapien/) 与 PartNet-Mobility 构建的 7-DoF Franka Panda 铰接物体操作评测（覆盖水龙头、抽屉、柜门、笔记本电脑等类别，按关节位移超过 $0.1\text{ m}$ 判定成功）及真机桌面任务中：

| 策略模型 | 动作微调可训练参数量 | 已见类别（Seen Categories）平均成功率 | 未见类别（Unseen Categories）泛化成功率 | 微调耗时与部署代价 |
| :--- | :---: | :---: | :---: | :--- |
| `UMPNet` / `FlowBot3D` | 全网从零训练（3D/流预测） | 低于大模型基线 | 跨类别语义泛化受限 | 依赖深度点云或逐步交互试探 |
| [RoboFlamingo](/papers/roboflamingo/) | **约 1.8B**（交叉注意力 + 策略头） | 中等 | 新物体类别掉分明显 | 微调显存与时间开销高 |
| `ManipLLM`（前代 SOTA） | **41.3M**（LLaMA-Adapter + 动作输出） | 前代最高基准 | 前代最高基准 | 7B Transformer 推理延迟高 |
| **RoboMamba（本文）** | **3.7M（仅占全网 0.1%）** | **较 ManipLLM 提升 +7.0%** | **较 ManipLLM 提升 +2.0%** | **单卡约 20 分钟完成微调，推理快 $3\times$** |

### 3. 核心消融结论（论文 Section 4.4）

1. **具身推理联合预训练（Co-Training）对底层操作的增益**：若跳过 Stage 1.2 中的机器人高层推理问答数据、仅用通用图文训主干再挂 3.7M 策略头，模型在未见铰接物体（Unseen Categories）上的抓取点与施力方向准确率显著下滑——证明高层“知道哪里是把手、往哪拉”的隐状态表征直接支撑了极简策略头的快速回归。
2. **冻结主干 vs 全量微调**：在小规模操作数据上只训 **3.7M** 策略头不仅比解冻主干快一个数量级，而且未见物体泛化成功率更高，验证了锁死预训练多模态表征能够有效阻止策略过拟合特定训练视角。

---

## 失效边界与工程代价

1. **确定性双 MLP 策略头无法建模多模态动作分布**：RoboMamba 的 3.7M 策略头用 $L _ {1}$ 与测地线损失做确定性单点回归。当同一视觉画面存在两条等价操作轨迹（例如从圆柱障碍物左侧或右侧绕行抓取、从把手左端或右端钩拉）时，单峰 MLP 会输出两条轨迹的算术平均值，导致机械臂直撞障碍物或抓空；这一点显著弱于 [TinyVLA](/papers/tinyvla/) 的扩散头或 [π0](/papers/pi0/) 的流匹配头。
2. **视觉编码端依然保留 $\mathcal{O}(N _ {p}^{2})$ Transformer 瓶颈**：虽然语言与跨模态主干换成了线性的 `Mamba-2.8B`，但前端依然使用标准的 `CLIP ViT-Large/14`。若为了看清毫米级装配缝隙将输入分辨率从 $224 \times 224$ 直接放大到 $672 \times 672$（patch 数从 256 增至 2304），ViT 内部的自注意力开销仍会按平方律暴涨。
3. **定长 SSM 隐状态的空间细节有损压缩**：Mamba 之所以省去 KV Cache，是因为把全部历史 token 压缩进了固定维度的状态矩阵 $\mathbf{s} _ {k}$。在需要先精细观察桌角十几个小零件的精确相对坐标、隔几十步推理后再回头取某一个零件的任务中，固定容量的递归状态不如全注意力 KV Cache 那样能无损精确回查任意单个历史图像 patch。
4. **边缘硬件算子生态受限**：Mamba 的高吞吐与低延迟高度依赖定制的 CUDA `selective_scan` 融合核函数；在尚未原生适配该算子的机器人机载国产 NPU 或嵌入式 DSP 上，若退回朴素循环实现，吞吐优势会被大幅侵蚀。

---

## 技术谱系与导读关联

- **前置基础**：主干直接继承自状态空间模型 Mamba（Gu & Dao, 2023），跨模态桥接与指令微调范式则沿袭了 [LLaVA](/papers/llava/) / [LLaVA-1.5](/papers/llava-1-5/) 与 [CLIP](/papers/clip/)。
- **高效可部署 VLA 三条技术路线横向对照**：
  - **换线性主干路线**：**RoboMamba** 直接拆掉 Transformer 自注意力，用 `Mamba-2.8B` + 3.7M 极简 MLP 头拿下 $\mathcal{O}(L)$ 复杂度；
  - **缩减底座 + 连续生成头路线**：[TinyVLA](/papers/tinyvla/)（0.4B–1.3B Pythia + 扩散动作头）与 [SmolVLA](/papers/smolvla/) 保留 Transformer 注意力，但大幅削减主干参数并改用并行动作块去噪/流匹配提速；
  - **7B 原生架构输出端改造路线**：[OpenVLA-OFT](/papers/openvla-oft/) 保留 [OpenVLA](/papers/openvla/) 7B 主干，通过并行解码 + 动作分块 + 连续 $L _ {1}$ 回归消除 7 步串行自回归延迟。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)** 中“VLA 轻量化与实时部署”分支，也可与 **[Ch13: Diffusion Policy 连续动作生成](../guide/ch13-diffusion-policy.md)** 对照阅读，思考“线性 SSM 主干 + 扩散/流匹配多峰动作头”的组合演进空间。

---

## 原文信息

- **论文标题**：RoboMamba: Efficient Vision-Language-Action Model for Robotic Reasoning and Manipulation
- **作者**：Jiaming Liu, Mengzhen Liu, Zhenyu Wang, Lily Lee, Kaichen Zhou, Pengju An, Senqiao Yang, Renrui Zhang, Yandong Guo, Shanghang Zhang（北京大学、智源研究院等）
- **发表会议**：Advances in Neural Information Processing Systems (NeurIPS), 2024
- **论文链接**：https://arxiv.org/abs/2406.04339

```bibtex
@inproceedings{liu2024robomamba,
  title     = {RoboMamba: Efficient Vision-Language-Action Model for Robotic Reasoning and Manipulation},
  author    = {Liu, Jiaming and Liu, Mengzhen and Wang, Zhenyu and Lee, Lily and Zhou, Kaichen and An, Pengju and Yang, Senqiao and Zhang, Renrui and Guo, Yandong and Zhang, Shanghang},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2406.04339}
}
```
