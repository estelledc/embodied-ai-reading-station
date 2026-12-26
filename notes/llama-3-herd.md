---
title: The Llama 3 Herd of Models
slug: llama-3-herd
topic: vlm-foundation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2407.21783'
venue: arXiv
year: 2024
era: frontier
num: 139
generated_at: 2026-07-01T00:00:00.000Z
---

# The Llama 3 Herd of Models

## 核心贡献（TL;DR）

Meta 发布的 Llama 3 技术报告完整公开了旗舰级开源基础模型群（**8B / 70B / 405B**）从数据清洗、算力缩放律预测、万卡容错训练到多模态扩展的工业全栈配方：语言主干坚持稳健的**稠密 Transformer + 全系 8 头分组查询注意力（GQA，在 405B 上将 128K 上下文 KV Cache 显存压缩 16 倍）**，基于两阶段 **IsoFLOPs 缩放律**精确外推在 $3.8 \times 10^{25}\text{ FLOPs}$ 算力预算下以 **15.6T 词元训练 405B 参数**达到算力最优；并系统验证了**组合式多模态路线（Compositional Multimodality）**——保持语言主干权重完全冻结，每隔 4 层插入 GQA 交叉注意力层接入多层特征融合的 850M 图像编码器与 Perceiver 视频聚合器，在不损失哪怕 0.1% 纯文本能力的前提下，使 `Llama 3-V 405B` 在 MMMU（**64.5%**）与 DocVQA（**92.6%**）上全面超越 GPT-4V。

---

## 场景与核心痛点

无论是构建企业级代码与推理基座，还是为具身智能与多模态智能体挑选底层“语言中枢”，开源社区在 2024 年中之前长期受制于三大盲区：

1. **前沿规模与缩放律外推黑盒**：GPT-4、Claude 3.5 与 Gemini 1.5 的工程细节完全闭源，而早期 Llama 2 最大仅 70B（训练语料仅 1.8T token、上下文仅 4K）。在小算力（$\le 10^{22}\text{ FLOPs}$）上拟合的传统缩放律只能预测交叉熵损失（NLL），无法回答“砸下 1.6 万张 H100 跑几个月，下游 MMLU 和代码准确率到底能考多少分？参数量和 token 数该怎么配才不浪费算力？”。
2. **超长上下文（128K）下的 KV Cache 显存墙**：若在 405B 规模沿用传统多头注意力（MHA，128 个键值头），单条 128K 长序列推理仅缓存历史 Key/Value 就要吞掉超过 **1 TB 显存**，任何单机八卡服务器都无法承载。
3. **原生混训多模态的“模态争抢”与工程耦合**：把图像/视频 token 直接塞进千亿级 LLM 从头混训，不仅要承受每层极宽 FFN 对几千个视觉 token 重复计算的巨额开销，还会因图文语料困惑度（Perplexity）分布差异引发模态竞争，极易拉低主力文本与代码推理精度。

Llama 3 报告给出的核心工程答案是：**架构不赌花哨的稀疏 MoE，把稠密 Transformer + GQA 的数据规模（15.6T）、上下文（128K）与 DPO 后训练推到极致；多模态采取“冻结主干 + 旁路交叉注意力后挂”的解耦组合式架构，锁死纯文本上限。**

---

## 方法拆解

### 1. 8B / 70B / 405B 稠密架构与 GQA 显存节省公式（§3.2，Table 3）

Llama 3 全系采用标准稠密 Decoder-only Transformer（SwiGLU 激活、128,000 词表 `tiktoken` 分词器将英文压缩率从 Llama 2 的 3.17 提升至 **3.94 字符/token**、RoPE 旋转位置编码基频提升至 $\theta = 500{,}000$，并通过文档级注意力掩码阻断同序列内跨文档互看）：

| 超参数项 | Llama 3 8B | Llama 3 70B | Llama 3 405B | 物理与系统设计意图 |
| :--- | :---: | :---: | :---: | :--- |
| **Transformer 层数 $L$** | 32 | 80 | 126 | 随参数规模平滑加深 |
| **隐藏维度 $d _{\text{model}}$** | 4,096 | 8,192 | 16,384 | 每头维度恒定为 $d _{h} = d _{\text{model}} / n _{q} = 128$ |
| **FFN 中间维 $d _{\text{ffn}}$** | 14,336 | 28,672 | 53,248 | SwiGLU 门控前馈层 |
| **查询头数 $n _{q}$** | 32 | 64 | 128 | 保持多子空间细粒度查询能力 |
| **键值头数 $n _{kv}$（GQA）** | **8** | **8** | **8** | 分别对应 $4:1$、$8:1$、$16:1$ 键值头共享压缩 |
| **峰值学习率 / 上下文长度** | $3 \times 10^{-4}$ / 128K | $1.5 \times 10^{-4}$ / 128K | $8 \times 10^{-5}$ / 128K | 先以 8K 预训练，后分 6 步渐进扩窗至 128K（800B token） |

- **GQA（Grouped-Query Attention）KV Cache 显存公式**：在自回归解码时，设批大小为 $B$、上下文序列长度为 $S$、层数为 $L$、每头维度为 $d _{h} = 128$、每个数值占 $b$ 字节（BF16/FP16 下 $b = 2$），保存 Key 与 Value 两个张量的总显存开销及相对标准 MHA（$n _{kv} = n _{q}$）的节省比为：
  $$\text{Mem} _{\text{KV}} = 2 \cdot B \cdot S \cdot L \cdot n _{kv} \cdot d _{h} \cdot b, \qquad \frac{\text{Mem} _{\text{KV}}^{\text{GQA}}}{\text{Mem} _{\text{KV}}^{\text{MHA}}} = \frac{n _{kv}}{n _{q}}$$
- **最小算例（405B 与 8B 在 128K 满窗下的 KV Cache 手算）**：
  - 取单并发 $B = 1$、满上下文 $S = 128{,}000$、BF16 精度（$b = 2$ 字节）、$d _{h} = 128$：
  - 对 **Llama 3 405B**（$L = 126, n _{q} = 128$）：若用标准 MHA，仅一条请求的 KV Cache 就高达 $2 \times 1 \times 128{,}000 \times 126 \times 128 \times 128 \times 2 \approx 1.057 \times 10^{12}\text{ Bytes} \approx \mathbf{1{,}057.0\text{ GB}}$（约 984 GiB，直接撑爆整台 8×H100-80GB 节点的 640GB 总显存！）；改用 $n _{kv} = 8$ 的 GQA 后，显存直降 **$128 / 8 = 16$ 倍** 至 **$\approx 66.06\text{ GB}$**（约 61.5 GiB），使单节点八卡张量并行推理成为可能。
  - 对端侧常用的 **Llama 3 8B**（$L = 32, n _{q} = 32 \to n _{kv} = 8$）：128K 满窗 KV Cache 从 MHA 的 $67.1\text{ GB}$ 压减 **$4$ 倍**至 **$16.78\text{ GB}$**（在日常 8K 上下文下仅占 **$1.05\text{ GB}$**）。

### 2. Chinchilla 最优算力缩放律与两步下游准确率预测（§3.2.1，Figure 2–4）

团队在 $6 \times 10^{18}$ 至 $10^{22}\text{ FLOPs}$ 之间网格化训练了 40M–16B 的一系列模型，用二次抛物线拟合每条 IsoFLOPs 等算力曲线的验证集负对数似然（NLL）谷底，定位出各算力预算 $C$ 下的算力最优模型规模 $N^{\ast}(C)$ 与最优训练词元数 $D^{\ast}(C)$（注：原文 §3.2.1 记最优训练 token 数为 $N^{\star}(C) = A C^{\alpha}$，为避免与参数量混淆，此处按 Chinchilla 通用记号写为词元数 $D^{\ast}(C)$ 与参数量 $N^{\ast}(C)$，由稠密 Transformer 前反向近似关系 $C \approx 6 N D$ 联立）：

$$D^{\ast}(C) = A \, C^{\alpha} \quad (\text{拟合得 } \alpha = 0.53,\; A = 0.29), \qquad N^{\ast}(C) \approx \frac{C}{6 \, D^{\ast}(C)} = \frac{1}{6A} C^{1 - \alpha} \propto C^{0.47}$$

- **外推算例核验（$3.8 \times 10^{25}\text{ FLOPs}$ 旗舰预算）**：
  - 将旗舰预训练总算力预算 $C = 3.8 \times 10^{25}\text{ FLOPs}$（最多动用 16K 张 700W H100 GPU，通过 4D 并行达成 38%–43% MFU）代入原文拟合线（Figure 3 图注精确值 $\alpha = 0.537, A = 0.299$）：预测算力最优配置为 **$D^{\ast} = 16.55\text{T}$ 训练词元、$N^{\ast} = 402\text{B}$ 模型参数**（验算 $6 \times 4.02 \times 10^{11} \times 1.655 \times 10^{13} \approx 3.99 \times 10^{25}\text{ FLOPs}$，严丝合缝！）。因高算力下 IsoFLOPs 抛物线底部非常平坦，最终定型为 **405B 参数 + 15.6T 清洗后高质量文本 token**（至于 8B 和 70B 小模型，则刻意打破 Chinchilla 算力最优，直接超量喂满 15T+ token 以换取极致推理性价比）。
- **两步下游基准准确率预测**：(1) 先建立算力最优模型在目标基准（如 ARC Challenge）正确答案上的归一化 NLL 与 $\log C$ 的线性关系；(2) 再结合 Llama 2 历史大模型的“任务 NLL $\to$ 任务准确率”Sigmoid 映射曲线，跨越 **4 个数量级算力** 精准预测出了 405B 最终得分。后训练则放弃高方差 PPO，采用 **SFT + 拒绝采样（Rejection Sampling）+ DPO 直接偏好优化** 循环迭代 **6 轮**，并辅以顶层检查点权重平均（Model Averaging）。

### 3. 组合式多模态交叉注意力适配器设计（§7.2–§7.5，Figure 28）

为给 Llama 3 装上图像与视频眼睛，同时确保纯文本基准**零退化**并省去 FFN 处理海量图像 token 的冗余计算，Meta 采用了 Flamingo 派的**后挂交叉注意力架构**（论文 §7 实验版记为 `Llama 3-V`，亦即后续开源版 Llama 3.2 Vision 的技术原型）：

```
多比例切块图像 (最多 4 块 336×336, 退火期提更高分辨率; 平均每图 2,308 视觉 tokens)
        │
        ▼
[ViT-H/14 图像编码器] (630M 预训练 → 抽取第 4, 8, 16, 24, 31 层及末层多层特征拼成 7680 维
                        + 追加 8 层门控自注意力 = 共 40 层 / 850M 参数, 全程解冻微调 🔥)
        │  视觉特征序列 Z_img (以及视频 64 帧经 Perceiver 32→1 聚合得到的 2 帧等效时序特征)
        ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  Llama 3 语言主干 (8B / 70B / 405B) —— 自注意力与 FFN 全程冻结 ❄     │
  │   [Self-Attn + FFN] × 4 层 ──► 插入 1 层 [GQA Cross-Attention 🔥]     │
  │   (每隔 4 层插 1 层交叉注意力; 在 405B 上新增约 100B 可训适配器参数) │
  └──────────────────────────────────────────────────────────────────────┘
        │  SFT 时直接"热插拔 (Hot-swap)"替换为指令微调版 LLM 权重, 再跑视觉 DPO + 拒绝采样
        ▼
  100% 保留原版纯文本性能 + 获得前沿文档/图表/视频理解能力
```

三项极具工程参考价值的底层细节（原文 §7.2–§7.5）：
1. **多层特征融合补救对比编码器定位短板**：单纯末层对比学习 ViT 特征会丢失细粒度文字与空间位置；作者把 ViT-H/14 的**第 4、8、16、24、31 层与最后一层输出直接拼接为 $7680$ 维宽向量**，外加 8 层门控自注意力（扩至 850M 参数）并全程解冻视觉塔，大幅拉高了密集 OCR 表现。
2. **异构流水线均衡与 FP32 梯度累积防爆**：平均每条图文样本含 **2,308 个视觉 token** 而文本仅 **192 个 token**；团队将“4 层冻结自注意力 + 1 层可训交叉注意力”打包为一个均衡的流水线并行段，并发现 **BF16 梯度累积在多层交叉注意力反复注入视觉误差时会引发严重数值不稳**，必须强制改用 **FP32 梯度累积**。
3. **LLM 权重热插拔（Hot-Swapping）**：图像适配器先挂载在 Base 预训练 LLM 上吃 ~6B 图文对 + 500M 高清退火数据；进入多模态 SFT 时，**直接把底层冻结的 Base LLM 权重热替换为已经对齐好的 Instruct LLM 权重**，再训适配器并跑多模态 DPO（带 EMA 动态参考模型）与拒绝采样。

---

## 关键实验与消融

### 1. 纯语言基座三大档位核心成绩（原文 Table 2）

| 基准任务 | 考察维度 | Llama 3 8B | Llama 3 70B | **Llama 3 405B** | GPT-4 (0125) | GPT-4o | Claude 3.5 Sonnet |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMLU** (5-shot) | 通用学科知识 | 69.4 | 83.6 | **87.3** | 85.1 | 89.1 | **89.9** |
| **MMLU-Pro** (5-shot CoT) | 十选一深度推理 | 48.3 | 66.4 | **73.3** | 64.8 | 74.0 | **77.0** |
| **IFEval** | 严格格式指令遵循 | 80.4 | 87.5 | **88.6** | 84.3 | 85.6 | 88.0 |
| **HumanEval** (0-shot) | Python 代码生成 | 72.6 | 80.5 | **89.0** | 86.6 | 90.2 | **92.0** |
| **GSM8K** (8-shot CoT) | 数学应用题 | 84.5 | 95.1 | **96.8** | 94.2 | 96.1 | 96.4 |
| **MATH** (0-shot CoT) | 竞赛级数学推导 | 51.9 | 68.0 | **73.8** | 64.5 | **76.6** | 71.1 |

### 2. 多模态视觉与视频适配器评测结果（原文 Table 29 & Table 30）

| 多模态基准 | 考察维度 | Llama 3-V 8B | Llama 3-V 70B | **Llama 3-V 405B** | GPT-4V | GPT-4o | Gemini 1.5 Pro | Claude 3.5 Sonnet |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMMU** (val, CoT) | 大学跨学科图文推理 | 49.6 | 60.6 | **64.5** | 56.4 | **69.1** | 62.2 | 68.3 |
| **VQAv2** (test-dev) | 自然图像通用问答 | 78.0 | 79.1 | **80.2** | 77.2 | — | **80.2** | — |
| **AI2 Diagram** (test) | 科学流程图解析 | 84.4 | 93.0 | **94.1** | 78.2 | 94.2 | 94.4 | **94.7** |
| **ChartQA** (test, CoT) | 统计图表逻辑计算 | 78.7 | 83.2 | **85.8** | 78.4 | 85.7 | 87.2 | **90.8** |
| **TextVQA** (val) | 街景自然文字识别 | 78.2 | 83.4 | **84.8** | 78.0 | — | 78.7 | — |
| **DocVQA** (test) | 高清扫描文档问答 | 84.4 | 92.2 | **92.6** | 88.4 | 92.8 | 93.1 | **95.2** |
| **PerceptionTest / ActNet-QA** | 视频时序感知与问答 | 53.8 / 52.7 | **60.8 / 56.3** | — | — | — / **61.9** | — / 57.5 | — |

- **核心证据解读**：由于底层语言模型完全冻结，`Llama 3-V` 在纯文本 MMLU、HumanEval、MATH 上**逐位继承了 Table 2 的全部分数**，彻底消灭了 [DeepSeek-VL](/papers/deepseek-vl/) 等全自回归联合微调必须小心翼翼调配 70:30 文本比例去防的“跷跷板风险”；同时仅靠 1/4 层频插入的交叉注意力与多层 ViT 特征，8B 小模型在 MMMU（49.6）和 DocVQA（84.4）上就已非常能打，405B 则在全部 6 项图像基准上击败 GPT-4V。

---

## 失效边界与工程代价

1. **交叉注意力适配器的参数膨胀（+25% 额外权重）**：为了在完全冻结 LLM 自注意力的前提下维持足够的跨模态带宽（这也印证了 [Idefics2](/papers/idefics-2/)“冻结骨干时交叉注意力须靠更大参数量取胜”的消融结论），每隔 4 层插入一层 GQA 交叉注意力给 405B 模型额外增加了 **约 100B 参数**（总参数膨胀至 ~505B；对应后续开源的 8B/70B 视觉版也膨胀为 11B/90B）。在相同参数预算下，正如 [Pixtral 12B](/papers/pixtral-12b/) 后来实证的那样，12B 原生全自回归模型甚至可以在多项多模态推理上反超组合式的 90B 模型。
2. **单向视觉注入对具身动作闭环的耦合局限**：在 `Llama 3-V` 中，文本 token 可以通过交叉注意力单向读取图像 token，但不同时间步的图像 token 之间（或本体关节状态与视觉 patch 之间）无法借用千亿级 LLM 主干深层自注意力做双向精细几何交互。在需要输出连续 7-DoF 机械臂轨迹的 VLA 任务中，下游社区通常仍倾向于拿 Llama 3 8B 纯语言基座按 [LLaVA](/papers/llava/) / [OpenVLA](/papers/openvla/) 式的全自回归 + LoRA 方案做端到端联合微调。
3. **稠密大模型推理成本与万卡训练不可复现**：6B 图文对预训练与 16K H100 集群（54 天内历经 419 次意外硬件中断，约 78% 来自 GPU/HBM3 故障，见原文 Table 5）属于超算级重工业工程；且 70B/405B 稠密激活对移动机器人板载算力完全超纲，具身端侧实际只能落地 8B（及量化版）档位。

---

## 技术谱系与导读关联

- **教程主线位置**：一方面属于 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 中 [Flamingo](/papers/flamingo/) 门控交叉注意力流派在百亿/四千亿工业尺度上的最强实现；另一方面作为 2024–2025 年最重要的开源语言基座，直接支撑 **[Ch12: OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)** 的底座演进（Llama 2 $\to$ Llama 3）。
- **横向路线碰撞**：
  - **组合式冻结 LLM + 交叉注意力**：[Flamingo](/papers/flamingo/) $\rightarrow$ [AnyMAL](/papers/anymal/) / [RoboFlamingo](/papers/roboflamingo/) $\rightarrow$ **Llama 3-V**（零语言遗忘，但适配器重达 +25% 参数）；
  - **全自回归拼接 + 解冻/LoRA 微调 LLM**：[LLaVA-1.5](/papers/llava-1-5/) $\rightarrow$ [Idefics2](/papers/idefics-2/) / [LLaVA-OneVision](/papers/llava-onevision/) / [InternVL 2.5](/papers/internvl-2-5/) / [Pixtral 12B](/papers/pixtral-12b/)（参数紧凑、深层双向融合，但必须精心混入纯文本防遗忘）。

---

## 原文信息

- **论文标题**：The Llama 3 Herd of Models
- **作者**：Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri 等（Llama Team, AI @ Meta，数百位核心贡献者）
- **发表年份**：2024（Meta 92 页完整技术报告，arXiv:2407.21783）
- **论文与资源**：[arXiv:2407.21783](https://arxiv.org/abs/2407.21783) ｜ [Meta Llama 官方主页](https://llama.meta.com) ｜ [GitHub](https://github.com/meta-llama/llama3)

```bibtex
@article{grattafiori2024llama3,
  title   = {The Llama 3 Herd of Models},
  author  = {Grattafiori, Aaron and Dubey, Abhimanyu and Jauhri, Abhinav and Pandey, Abhinav and Kadian, Abhishek and Al-Dahle, Ahmad and Letman, Aiesha and Mathur, Akhil and Schelten, Alan and Vaughan, Alex and others},
  journal = {arXiv preprint arXiv:2407.21783},
  year    = {2024}
}
```
