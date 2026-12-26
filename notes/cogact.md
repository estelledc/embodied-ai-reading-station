---
title: "CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation"
slug: cogact
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2411.19650"
venue: arXiv
year: 2024
era: frontier
num: 158
generated_at: 2026-07-14
---

# CogACT：解耦视觉语言认知与扩散动作生成的组件化 VLA 基础模型

## 一句话总结（TL;DR）

微软亚洲研究院与清华大学联合提出的 CogACT 将传统单体 VLA 的“视觉语言认知”与“连续轨迹生成”解耦组件化：利用约 7B 参数的 Prismatic VLM 单次前向提取单个 4096 维认知隐向量，条件驱动专门的 Diffusion Transformer（DiT）动作专家一次性去噪生成未来 16 步连续 7-DoF 动作块，并在部署端引入基于余弦相似度的自适应动作集成（AAE）；在 SIMPLER 仿真基准上以单步 181 ms 推理速度大幅超越同尺寸 OpenVLA 与闭源 55B RT-2-X，在 Realman 真机未见桌面泛化评测中将成功率从 OpenVLA 的 9.7% 拉升至 58.4%。

## 场景与核心痛点

面对散落着香蕉、柠檬、牛油果、碗杯及未知杂物的桌面，执行“把香蕉放进黄盘子”或“先拉开顶层抽屉再把苹果放进去”时，机械臂不仅要认出目标语义，还必须在靠近夹取、手腕旋转与避障下放的全过程中输出毫米级平滑连续轨迹。以 [RT-2](/papers/rt-2/) 和 [OpenVLA](/papers/openvla/) 为代表的自回归离散词元 VLA 在此类场景中暴露出三大本质冲突：

1. **离散词表交叉熵与连续物理动作流形的归纳偏置冲突**：OpenVLA 将连续 7-DoF 末端动作的每一维强行切成 256 个离散桶并占用词表生僻词元，用语言模型的分类交叉熵损失训练。在交叉熵眼里，真值为第 `128` 桶时，预测相邻的第 `129` 桶所受惩罚与预测天差地别的第 `0` 桶完全相等——模型丢失了连续欧氏空间的度量邻近性与平滑导数约束，导致真机夹爪逼近物体边缘时易出现微幅震颤、夹偏滑脱或擦碰邻近干扰物。
2. **逐维自回归串行解码的算力浪费与多步时序盲区**：为拼出**单个控制时刻**的 7-DoF 动作，7B 参数的 Llama-2 必须串行自回归解码 7 次；这不仅白白消耗大模型的重型算力，而且单步预测忽视了未来十余步动作之间强耦合的短期时间结构（“接近 → 减速对准 → 闭合夹爪 → 垂直抬升”）以及多峰绕障分布（左绕与右绕皆可行）。若简单在 VLM 后改接一个小 MLP 回归头，又会因确定性模态平均与序列建模能力不足而在多阶段操作上失败。
3. **固定权重时序集成在多峰分叉处引发轨迹相撞**：动作分块（Action Chunking）在滚动重规划时，相邻时刻预测的动作块存在时间重叠。传统方法（如 [ACT / ALOHA](/papers/act-aloha/) 的指数衰减时序集成）按固定时间衰减权重机械平均所有历史预测；一旦障碍物附近先后两次扩散采样分别落入“左绕”与“右绕”两个相反模态，机械求平均会把夹爪直接推向正中间的障碍物。

## 方法拆解

CogACT（**Cog**nition + **ACT**ion）将 VLA 拆分为“专职看图懂话的 VLM 认知底座”与“专职连续多峰序列去噪的 DiT 动作模块”，在 [Open X-Embodiment](/papers/open-x-embodiment/) 大规模跨机器人数据上端到端联合预训练，并在推理端配套**自适应动作集成（Adaptive Action Ensemble, AAE）**。

### 1. 张量级输入 → Prismatic-7B 认知提取 → DiT 动作专家 → AAE 集成输出链路

```text
当前单帧 RGB 图像 I_t [224, 224, 3]
   ├──► DINOv2 视觉编码器 (空间几何特征) ─┐
   └──► SigLIP 视觉编码器 (开放语义特征) ─┴─► 通道拼接 + 2层 MLP 投影 ──► 256 个视觉词元 [256, 4096]
                                                                               │
自然语言任务指令 ℓ ──► Llama Tokenizer ──► 文本词元 [L, 4096] + 末尾认知触发位 ─┼─► Llama-2-7B 主干 (~7B)
                                                                               │   (仅做 1 次单步前向传播!)
                                                                               ▼
                                                                  单一认知条件向量 c_t [1, 4096]
                                                                               │ 线性投影条件注入 + CFG (s=1.5)
                                                                               ▼
加噪未来动作块 A_t^{(i)} [16, 7] + 扩散步 i ──► DiT 动作专家 (Small 13M / Base 89M / Large 308M)
                                                (时间序列自注意力捕捉 16 步内平移-旋转-开合时序耦合)
                                                               │
                                                               ▼ 10 步 DDIM 快速去噪还原
                                                当前预测连续 7-DoF 动作块 Â_{t|t} [16, 7]
                                                (每步: [Δx, Δy, Δz, Δφ, Δθ, Δψ, g])
                                                               │
历史重叠预测 { â_{t | t-k} }_{k=1}^K ──────────────────────────┴─► 自适应动作集成 (AAE, 余弦相似度动态加权)
                                                                               │
                                                                               ▼
                                                               当前时刻平滑无冲突执行动作 a_t^{exec} [7]
```

各模块张量接口与架构权衡如下：

1. **单次前向的 VLM 认知底座（Prismatic-7B）**：沿用与 [OpenVLA](/papers/openvla/) 同源的 Prismatic-7B 视觉语言骨干——输入 $224 \times 224 \times 3$ 图像并行通过 **DINOv2** 与 **[SigLIP](/papers/siglip/)** 双编码器，特征沿通道拼接后经 MLP 映射为 $256$ 个 $4096$ 维视觉词元，与语言词元一同喂入 **Llama-2-7B**。核心差异在于：**CogACT 彻底砍掉了 7B 主干的 7 步自回归动作词元解码循环**，每次观测更新仅执行 **1 次前向传播（Prefill）**，直接取序列末尾位置的最后一层隐状态 $\mathbf{c} _ {t} \in \mathbb{R} ^ {4096}$ 作为浓缩任务目标与空间语义约束的“认知表征”。
2. **可扩展的 Diffusion Transformer（DiT）动作模块**：动作定义为未来 $N = 16$ 个时间步的末端执行器 7-DoF 控制块 $\mathbf{A} _ {t} = [\mathbf{a} _ {t}, \mathbf{a} _ {t+1}, \dots, \mathbf{a} _ {t+15}] \in \mathbb{R} ^ {16 \times 7}$，其中单步动作 $\mathbf{a} _ {\tau} = [\Delta x, \Delta y, \Delta z, \Delta \phi, \Delta \theta, \Delta \psi, g]$ 包含三维笛卡尔位移增量、三维欧拉角姿态旋转增量与二值/连续夹爪开合指令 $g$。论文系统构建了三档参数规模的 DiT 去噪网络以检验动作专家的 Scaling Law：
   - **CogACT-Small（DiT-Small）**：动作模块参数量约 **13M**；
   - **CogACT-Base（DiT-Base，主力默认模型）**：动作模块参数量约 **89M**；
   - **CogACT-Large（DiT-Large）**：动作模块参数量约 **308M**。
   训练期对 $\mathbf{A} _ {t}$ 施加高斯噪声并以 $\mathbf{c} _ {t}$ 为条件端到端联合微调 VLM 与 DiT（以随机概率将 $\mathbf{c} _ {t}$ 置空 $\varnothing$ 支持无分类器引导）；推理期利用 **DDIM（约 10 步）** 配合 **Classifier-Free Guidance（CFG，默认引导系数 $s = 1.5$）** 从标准高斯噪声快速还原连续轨迹块。
3. **自适应动作集成（Adaptive Action Ensemble, AAE）**：在闭环高频重规划模式下（每步或每隔数步重跑一次推理），针对当前执行时刻 $t$，缓存队列中存有当前最新预测 $\hat{\mathbf{a}} _ {t \mid t}$ 以及过去 $K$ 个历史时刻留下的重叠预测 $\hat{\mathbf{a}} _ {t \mid t-1}, \dots, \hat{\mathbf{a}} _ {t \mid t-K}$。AAE 不按死板的固定时间权重求平均，而是计算每个历史动作向量与最新动作向量 $\hat{\mathbf{a}} _ {t \mid t}$ 的**余弦相似度**——方向一致的历史预测获得高权重共同滤除高频噪声，方向背离的过期模态（如环境突变或采样到了另一条绕障分支）权重被自动压低。

### 2. 核心公式与推理时延 / AAE 避障手算算例

**（1）条件扩散去噪损失与推理期 CFG 引导公式**

给定认知向量 $\mathbf{c} _ {t} \in \mathbb{R} ^ {4096}$、扩散时间步 $i$ 与加噪动作序列 $\mathbf{A} _ {t} ^ {(i)} = \sqrt{\bar{\alpha} _ {i}} \, \mathbf{A} _ {t} + \sqrt{1 - \bar{\alpha} _ {i}} \, \boldsymbol{\epsilon} \in \mathbb{R} ^ {16 \times 7}$，端到端训练最小化噪声预测均方误差：

$$\mathcal{L} _ {\text{CogACT}}(\psi _ {\text{VLM}}, \theta _ {\text{DiT}}) = \mathbb{E} _ {\mathbf{A} _ {t}, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), i}\left[\left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{A} _ {t} ^ {(i)}, i, \mathbf{c} _ {t}\right) \right\rVert _ {2} ^ {2}\right]$$

推理采样每一步 DDIM 迭代中，利用引导尺度 $s$（如 $s = 1.5$）强化动作轨迹对当前视觉-语言认知条件的依从度：

$$\hat{\boldsymbol{\epsilon}} _ {\text{CFG}}\left(\mathbf{A} _ {t} ^ {(i)}, i, \mathbf{c} _ {t}\right) = \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{A} _ {t} ^ {(i)}, i, \varnothing\right) + s \cdot \left(\boldsymbol{\epsilon} _ {\theta}\left(\mathbf{A} _ {t} ^ {(i)}, i, \mathbf{c} _ {t}\right) - \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{A} _ {t} ^ {(i)}, i, \varnothing\right)\right)$$

**（2）自适应动作集成（AAE）余弦加权公式（原文 Equation 5）**

设当前时刻 $t$ 收集到的 $K + 1$ 个重叠预测为 $\lbrace \hat{\mathbf{a}} _ {t \mid t-k} \rbrace _ {k=0} ^ {K}$，记 $\langle \mathbf{u}, \mathbf{v} \rangle _ {\cos} = (\mathbf{u} \cdot \mathbf{v}) / (\lVert \mathbf{u} \rVert _ {2} \lVert \mathbf{v} \rVert _ {2})$ 为两动作向量间的余弦相似度，则第 $k$ 个历史预测的自适应权重 $w _ {k, \text{ad}}$（原文默认温度缩放系数 $\alpha = 0.1$，亦可叠加基础指数衰减因子）与最终下发动作 $\mathbf{a} _ {t} ^ {\text{exec}}$ 为：

$$w _ {k, \text{ad}} = \exp\left(\alpha \cdot \left\langle \hat{\mathbf{a}} _ {t \mid t}, \hat{\mathbf{a}} _ {t \mid t-k} \right\rangle _ {\cos}\right)$$

$$\mathbf{a} _ {t} ^ {\text{exec}} = \frac{\sum _ {k=0} ^ {K} w _ {k, \text{ad}} \cdot \hat{\mathbf{a}} _ {t \mid t-k}}{\sum _ {k=0} ^ {K} w _ {k, \text{ad}}}$$

**（3）最小手算算例：7B 单次前向 + 89M 10 步去噪时延账本与多峰分叉加权对比**

1. **为什么加了 10 步扩散反而比 OpenVLA 更快更省？**
   - 在单张 NVIDIA A6000 GPU（`bfloat16` 精度，显存占用约 **30 GB**）上，OpenVLA 为生成 1 步 7-DoF 动作，需让 **7,000M 参数**的 Llama-2 串行运行 7 次自回归解码步骤（仅输出 1 个时刻动作）；
   - **CogACT-Base** 只让 7,000M 参数的 VLM 运行 **1 次**前向提取 $\mathbf{c} _ {t}$，随后 10 步 DDIM 迭代全部在仅有 **89M 参数**（不到 7B 主干参数量的 $1.27\%$，序列长度仅 $N = 16$）的轻量 DiT-Base 内完成！单次完整推理（VLM + 10 步 DiT）实测总延迟仅为 **181 ms**：即使每步都重规划也可达 $1000 / 181 \approx 5.52\text{ Hz}$，若直接按块执行部分预测步（单次吐出 16 步动作），等效控制频率更可轻松扩展至 $20\text{--}40\text{ Hz}$ 以上。
2. **多峰避障分叉下的余弦相似度数值推演**：
   - 设夹爪正前方有一只水杯，当前时刻 $t$ 共有 $K+1 = 3$ 个重叠预测（仅考察三维平移增量 $(\Delta x, \Delta y, \Delta z)$，单位 $\text{m}$）：前两步历史预测选“向左绕杯” $\hat{\mathbf{a}} _ {t \mid t-2} = (0.03, +0.04, 0.00)$、$\hat{\mathbf{a}} _ {t \mid t-1} = (0.03, +0.04, 0.00)$（模长均为 $\sqrt{0.03 ^ {2} + 0.04 ^ {2}} = 0.05\text{ m}$），而当前帧最新预测切换为“向右绕杯” $\hat{\mathbf{a}} _ {t \mid t} = (0.03, -0.04, 0.00)$（模长亦为 $0.05\text{ m}$）。
   - 计算余弦相似度：自身相似度 $\langle \hat{\mathbf{a}} _ {t \mid t}, \hat{\mathbf{a}} _ {t \mid t} \rangle _ {\cos} = +1.00$；历史反模态与当前预测的内积为 $0.03 \times 0.03 + (-0.04) \times (+0.04) = 0.0009 - 0.0016 = -0.0007$，故余弦相似度为 $-0.0007 / (0.05 \times 0.05) = -0.28$。
   - 若采用无方向感知的等权平均，横向位移 $\Delta y = (+0.04 + 0.04 - 0.04) / 3 = +0.0133\text{ m}$（严重向中间水杯偏航）；在原文柔和滤波参数 $\alpha = 0.1$ 下，$w _ {0} = \exp(0.10) \approx 1.1052$ 高于反向历史项 $w _ {1} = w _ {2} = \exp(-0.028) \approx 0.9724$（相对权重高出 $13.7\%$），若结合时间衰减或在强分叉场景调高温度灵敏度（例如 $\alpha = 2.0$ 时 $w _ {0} = \exp(2.0) \approx 7.389$ vs $w _ {1} = \exp(-0.56) \approx 0.571$），则冲突旧模态被迅速压制，兼顾直线段抗抖平滑与分叉点果断转向。

## 关键实验与消融

### 1. SIMPLER 仿真基准：Google Robot 四任务评测（原文 Table 1）

在高度对齐真机物理与视觉分布的 [SIMPLER](/papers/simpler-env/) 仿真平台 Google Robot 套件上，涵盖精确视觉匹配（**Visual Matching, VM**）与跨背景/光照/桌面纹理变体聚合（**Variant Aggregation, VA**）两大设定，对比 [RT-1](/papers/rt-1/)、RT-1-X、闭源 55B **RT-2-X**、[Octo](/papers/octo/) 与同为 7B 底座的 [OpenVLA](/papers/openvla/)（成功率 %）：

| 评测设定 | 模型 | Pick Coke Can | Move Near | Open/Close Drawer | Open Top Drawer & Place Apple | 四任务平均 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Visual Matching (VM)** | RT-1 | 85.7 | 44.2 | 73.0 | 6.5 | 52.4 |
| **Visual Matching (VM)** | RT-1-X | 56.7 | 31.7 | 59.7 | 21.3 | 42.4 |
| **Visual Matching (VM)** | RT-2-X（55B 闭源） | 73.3 | 45.0 | 73.3 | 15.7 | 51.8 |
| **Visual Matching (VM)** | Octo | 65.0 | 36.7 | 64.0 | 1.5 | 41.8 |
| **Visual Matching (VM)** | OpenVLA（7B 离散头） | 71.7 | 41.7 | 65.7 | 6.5 | 46.4 |
| **Visual Matching (VM)** | **CogACT-Base（本文）** | **90.0** | **65.0** | **89.3** | **55.0** | **74.8** |
| **Variant Aggregation (VA)** | RT-1 | 70.0 | 35.8 | 66.7 | 5.0 | 44.4 |
| **Variant Aggregation (VA)** | RT-1-X | 45.0 | 23.3 | 55.0 | 14.2 | 34.4 |
| **Variant Aggregation (VA)** | RT-2-X（55B 闭源） | 60.0 | 38.3 | 66.7 | 10.0 | 43.8 |
| **Variant Aggregation (VA)** | Octo | 48.3 | 25.0 | 50.0 | 0.8 | 31.0 |
| **Variant Aggregation (VA)** | OpenVLA（7B 离散头） | 53.3 | 31.7 | 56.7 | 3.3 | 41.3 |
| **Variant Aggregation (VA)** | **CogACT-Base（本文）** | **75.0** | **53.3** | **83.3** | **33.3** | **61.3** |

最核心的证据出现在长程复合任务 **Open Top Drawer & Place Apple**：共享几乎相同 7B Prismatic 视觉语言底座的 OpenVLA 在 VM 下仅有 **6.5%**，而换上 89M DiT 连续动作专家与 AAE 后，CogACT 飙升至 **55.0%**（总平均分领先 OpenVLA 达 **+28.4 个百分点**，并反超参数量大 7 倍的 55B RT-2-X 达 **+23.0 个百分点** in VM / **+17.5 个百分点** in VA）。

### 2. SIMPLER WidowX 基准与 Realman / Franka 真机微调泛化（原文 Table 2, 3, 4, 6）

在 SIMPLER **WidowX** 机械臂四项精细抓放堆叠任务（Table 2，Visual Matching 成功率 %）上的完整对比如下：

| 模型 | Put Spoon on Towel | Put Carrot on Plate | Stack Green Block on Yellow Block | Put Eggplant in Yellow Basket | 四任务平均 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RT-1-X | 0.0 | 4.2 | 0.0 | 0.0 | 1.1 |
| Octo | 10.0 | 12.5 | 4.2 | 2.1 | 7.2 |
| OpenVLA（7B） | 20.8 | 33.3 | 12.5 | 16.7 | 20.8 |
| **CogACT-Base（本文）** | **62.5** | **66.7** | **37.5** | **38.3** | **51.3** |

在真实物理世界中，团队仅采集 **391 条真机演示**微调 **Realman** 机械臂（涵盖 `Pick` 香蕉/柠檬/牛油果、`Stack` 杯子/碗、`Place` 三大类任务，见原文 Table 3 & Table 4），并在 **Franka** 机械臂四项关节与容器操作（`Close Oven`、`Open Oven`、`Pick Bowl`、`Pick Brush`，见原文 Table 6）上交叉验证：

| 真机平台与评测设定 | 微调样本量 | OpenVLA (7B) | CogACT-Base（本文） | 绝对增益 |
| :--- | :---: | :---: | :---: | :---: |
| **Realman — Seen Tasks（已见桌面多任务平均，Table 3）** | 391 条演示 | 12.1% | **71.2%** | **+59.1%** |
| **Realman — Unseen Generalization（全新桌面+未见干扰物，Table 4）** | 零样本场景泛化 | 9.7% | **58.4%** | **+48.7%** |

真机差距比仿真更加悬殊（71.2% vs 12.1%）：真实夹爪存在摩擦非线性、控制延迟与相机噪点，OpenVLA 粗糙的 256 桶单步离散输出在堆叠杯碗与抓取圆滑柠檬时频繁滑脱，而 CogACT 的 16 步平滑扩散轨迹展现出极高的容错率。

### 3. 动作专家参数量 Scaling 与推理机制消融（原文 Table 7）

固定 7B VLM 认知底座不变，仅改变下游动作模块架构与容量，在 SIMPLER 全套评测（Google Robot VM/VA + WidowX）上的综合平均成功率单调增长：

| 动作模块架构 | 动作专家参数量 | SIMPLER 综合平均成功率 ↑ | 单步推理延迟（A6000 bf16） | 消融启示 |
| :--- | :---: | :---: | :---: | :--- |
| MLP Action Head | 同量级多层感知机 | 明显低于同尺寸 DiT | 极低 | 缺乏序列自注意力与多峰分布表达能力 |
| **CogACT-Small（DiT-Small）** | **~13M** | **58.5%** | < 180 ms | 仅加 13M 轻量扩散头即已大幅超越 OpenVLA |
| **CogACT-Base（DiT-Base）** | **~89M** | **62.5%** | **181 ms（~5.5 Hz）** | 精度与实时延迟的最佳甜点，作为真机主力 |
| **CogACT-Large（DiT-Large）** | **~308M** | **64.8%** | 略高于 Base | 动作专家遵循清晰 Scaling Law，WidowX 精细任务受益尤著 |

此外，将预测时域从单步 $N = 1$ 扩展至动作块 $N = 16$、开启 CFG（$s = 1.5$）以及用 **AAE 余弦自适应集成**替换传统 ACT 固定指数集成，均在消融中带来稳定正向收益。

## 失效边界与工程代价

1. **7B VLM 认知底座的显存与端侧算力门槛**：尽管 DiT-Base 仅 89M 参数，但每次重规划仍需走一遍 7B Prismatic VLM 前向，`bfloat16` 精度下显存占用高达 **约 30 GB**，单次推理耗时 **181 ms**。对于机载功耗受限的移动机器人或仅配 12–16 GB 显存的消费级边缘卡，无法像 [TinyVLA](/papers/tinyvla/) 或 [SmolVLA](/papers/smolvla/) 那样直接轻量化高频部署。
2. **单一 4096 维认知向量的空间信息瓶颈**：CogACT 将 DINOv2 + SigLIP 提取的 256 个空间视觉词元与全部文本指令通过 Llama-2 压缩进**唯一一个** $4096$ 维向量 $\mathbf{c} _ {t}$ 喂给 DiT。在单目标抓放与开抽屉任务中该带宽足够，但在面对十余个同类细小零件密集排列、多阶段超长程（需子步状态切换）或双臂高维精细协同时，单向量压缩会丢失局部像素级几何对应。
3. **绑定单臂 7-DoF 末端增量空间且缺本体反馈**：预训练与动作块张量硬编码为 `[16, 7]` 单臂夹爪增量控制，既未引入机器人当前关节角/力矩等本体感受输入，也未像 [RDT-1B](/papers/rdt-1b/)（128 维统一物理槽位）或 [DexVLA](/papers/dexvla/)（多头输出）那样原生支持双臂与多指灵巧手迁移。
4. **同步重规划阻塞**：与 [OpenHelix](/papers/openhelix/) 的快慢异步双线程不同，标准 CogACT 在每次生成新动作块时仍同步串行调用 VLM 与 DiT，在高速动态抛接或移动目标追踪场景下受制于 181 ms 感知-决策周期。

## 技术谱系与导读关联

- **直接对照基线**：CogACT 是对 [OpenVLA](/papers/openvla/)（同为 Prismatic-7B 底座 + OXE 预训练，仅把离散词元自回归头换成 DiT + AAE）最干净的控制变量升级，后续 [OpenVLA-OFT](/papers/openvla-oft/) 也从并行解码与连续动作头方向印证了同一演进趋势。
- **连续动作 VLA 横向坐标**：
  - 与 [Diffusion Policy](/papers/diffusion-policy/) 相比：CogACT 为纯扩散控制器补上了 7B 互联网级视觉语言认知底座；
  - 与 [DexVLA](/papers/dexvla/)、[RDT-1B](/papers/rdt-1b/) 相比：CogACT 验证了 13M → 89M → 308M 动作专家的扩展收益，DexVLA 与 RDT-1B 则进一步将其推至 1B–1.2B 并拓展到双臂与灵巧手；
  - 与 [π0](/papers/pi0/)、[EO-1](/papers/eo-1/) 及 [Universal Actions](/papers/universal-actions/) 相比：共同构成后 OpenVLA 时代“抛弃粗糙单步离散 bin、转向专业化连续动作生成模块或高表达力动作空间”的主流阵营。
- **站内导读跳转**：建议紧接 [Ch12：OpenVLA 与 VLA 组件化演进](../guide/ch12-openvla-vlas-mla.md) 与 [Ch13：扩散策略与流匹配](../guide/ch13-diffusion-policy.md) 对照阅读。

## 原文信息

- **论文标题**：CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation
- **研发机构**：Microsoft Research Asia（微软亚洲研究院）& 清华大学
- **arXiv 链接**：[https://arxiv.org/abs/2411.19650](https://arxiv.org/abs/2411.19650)
- **项目主页与开源权重**：[https://cogact.github.io/](https://cogact.github.io/)

```bibtex
@article{li2024cogact,
  title   = {CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation},
  author  = {Li, Qixiu and Liang, Yaobo and Wang, Zeyu and Luo, Lin and Chen, Xi and Liao, Mozheng and Wei, Fangyun and Deng, Yu and Xu, Sicheng and Zhang, Yizhong and Wang, Xiaofan and Bei, Bin and others},
  journal = {arXiv preprint arXiv:2411.19650},
  year    = {2024}
}
```
