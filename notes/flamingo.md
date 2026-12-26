---
title: "Flamingo: a Visual Language Model for Few-Shot Learning"
slug: flamingo
topic: vlm-foundation
difficulty: "\u2B50\u2B50\u2B50\u2B50"
status: deep-read
来源: papers/flamingo/paper.md
venue: NeurIPS
year: 2022
era: founder
num: 125
generated_at: 2026-06-25
---

# Flamingo: a Visual Language Model for Few-Shot Learning

## 核心贡献（TL;DR）

Flamingo 首次把 GPT-3 式的**上下文少样本学习（In-Context Few-Shot Learning）**成功带入图像与视频多模态领域：全程冻结预训练好的视觉编码器（`NFNet-F6`）与 700 亿参数大语言模型（`Chinchilla-70B`），仅通过两处新增的可训练桥接模块消化互联网原生**图文交错网页序列（M3W）**，使得模型无需微调任何权重，仅凭提示词里给出的 4–32 个“图/视频 → 问答”示范就能适应全新视觉任务。

- **Perceiver Resampler 时空特征定长重采样**：将任意分辨率图像或任意帧数视频（1 FPS 抽帧）的可变数量时空特征网格，统一压缩为每张图/每段视频恒定的 **64 个视觉 token**，彻底消除多图/视频少样本提示导致的视觉序列爆炸。
- **零初始化 $\tanh$ 门控交叉注意力插层（GATED XATTN-DENSE）+ 单图局部掩码**：在冻结 LLM 层间插入以 $\tanh(\alpha)$（初始化 $\alpha = 0$）门控的交叉注意力层，确保训练第 0 步精确等价于原版纯文本 LLM；配合“每个文本 token 仅直接交叉关注紧邻前一张图”的掩码机制，实现**训练每序列最多放 5 张图，推理零退化外推至 32 张示范图**。
- **刷穿 16 项多模态少样本榜单**：单一 `Flamingo-80B` 模型在全部 16 个图像/视频基准上刷新少样本 SOTA，并在其中 **6 个基准上仅凭 32 个示范即击败了使用数万至数十万标注数据全量微调的专用 SOTA 模型**。

---

## 场景与核心痛点

2020 年 GPT-3 证明大语言模型只需在上下文（Prompt）里读几个文本问答示范，就能零梯度更新解决新任务；但直到 2022 年初，视觉-语言模型在新任务落地时仍困在“微调泥潭”里：

1. **对比双塔（[CLIP](/papers/clip/) / ALIGN）与全量微调模型的双重死角**：CLIP 类模型虽能零样本分类，但没有语言生成解码器，答不了开放式视觉问答（VQA）、写不了配文与推理链；而 SimVLM、VisualBERT 等生成式模型一旦遇到低资源新场景（如罕见工业故障看图问答、盲人辅助拍照问答 VizWiz），不做几千上万样本的有监督微调就几乎无法输出符合任务格式的答案。
2. **多图/视频少样本提示引发的视觉 Token 维度灾难**：要在上下文里摆出 32 组“图像/视频 + 示范回答”，输入必须是形如 `[图1] 问1 答1 [图2] 问2 答2 ... [新图] 问?` 的长交错序列。如果像简单拼接法（论文对比基线 `GRAFTING`）那样把每张图的视觉网格直接串进 LLM 自注意力：一段 22 秒视频（1 FPS 抽 22 帧，每帧 $14 \times 14 = 196$ 个空间特征）单条示范就有 $4312$ 个 token，32-shot 直接冲上 **13 万个视觉 token**，二次方自注意力显存当场崩溃。
3. **直接微调大语言模型引发灾难性遗忘**：若为了适应视觉输入而放开更新百亿参数 LLM，规模与多样性远逊于纯文本语料的图文数据会迅速冲毁 LLM 昂贵的语言推理先验（论文 Table 4 消融实测：放开微调 LLM 会使综合少样本得分暴跌 **8.0 分**）。

---

## 方法拆解

### 1. 端到端桥接架构与张量形状变换

Flamingo 选用经双塔对比预训练并冻结的卷积网络 `NFNet-F6` 作为视觉编码器，选用冻结的 `Chinchilla` 系列（1.4B / 7B / 70B，分别对应 `Flamingo-3B / 9B / 80B`）作为语言主干。全网只有 **Perceiver Resampler** 与插入 LM 层间的 **GATED XATTN-DENSE** 块参与梯度更新（以 `Flamingo-80B` 为例，每隔 7 层 Chinchilla 层插入 1 个门控交叉注意力块，可训练桥接参数约 **10.2B**，占 80B 总参数的约 $12.8\\%$）：

```text
交错输入序列: "<BOS> [图1/视频1] 示范问答1 <EOC> <image> [图2] 示范问答2 <EOC> <image> [测试图] 提问:"
 │
 ├── [视觉支路：逐个图像/视频独立压缩]
 │     单图 (T=1) 或 1 FPS 视频 (T 帧): I ∈ R^{T × 3 × 320 × 320}
 │       └── 冻结 NFNet-F6 编码器 ──► 2D 空间网格序列 X_f ∈ R^{T × S × d_v} (S 为单帧空间格点数)
 │             └── 线性投影至 d + 广播相加可学习时间位置编码 E_time ∈ R^{T × 1 × d}
 │                   └── 展平时空维: X_flat ∈ R^{(T·S) × d}
 │                         └── Perceiver Resampler (6 层, R = 64 个可学习潜查询 X ∈ R^{64 × d})
 │                               ──► 每幅图/每段视频恒定输出 64 个视觉 token: V_n ∈ R^{64 × d}
 │
 └── [语言支路：冻结 Chinchilla LM + 穿插门控交叉注意力层]
       文本 token 序列 Y ∈ R^{L × d_LM} (附带紧邻前序图像索引映射 φ: {1..L} → {0, 1, ..., N})
         │  (每过 k 层冻结 LM 块之前，先经过一层可训练 GATED XATTN-DENSE):
         ├── 1. 门控交叉注意力 (单图掩码: 位置 ℓ 的文本查询 y_ℓ 仅允许 attend 第 φ(ℓ) 张图的 64 个视觉 token!)
         │       Y' = Y + tanh(α_xattn) · MaskedCrossAttn(Q = Y, KV = [V_1; ...; V_N], mask = φ)
         ├── 2. 门控前馈层:
         │       Y'' = Y' + tanh(α_ffw) · FFW(Y')     [初始化 α_xattn = 0, α_ffw = 0]
         └── 3. 冻结原版 LM 自注意力 + 冻结 LM FFW (因果掩码传递跨全部历史图文示范的语义!)
               ──► 自回归预测下一个文本 token p(y_ℓ | y_{<ℓ}, x_{≤ℓ})
```

### 2. Perceiver Resampler：时空展平与自拼接键值重采样（Section 2.1）

![Flamingo 的 Perceiver Resampler 官方伪代码：为每帧特征加上时间位置编码并展平后，用 R=64 个可学习潜查询对拼接后的 [x_f, x] 做交叉注意力重采样](../papers/flamingo/images/img_034.jpg)

如上方论文 Figure 3 伪代码所示，Perceiver Resampler 并非普通的单向交叉注意力，它有两个经常被忽略的原版实现细节：

1. **显式时间位置注入解决视频帧无序性**：对含有 $T$ 帧的视频特征 $\mathbf{X} _ {f} \in \mathbb{R}^{T \times S \times d}$（静态单图对应 $T = 1$），先为每一帧加上对应的可学习时间位置嵌入 $\mathbf{e} ^{\text{time}} _ {t} \in \mathbb{R}^{1 \times d}$，再展平为一维特征流 $\tilde{\mathbf{X}} _ {f} \in \mathbb{R}^{(T \cdot S) \times d}$，使下游潜查询能够分辨动作的先后时序。
2. **键值拼接 `[X_f, X]` 融合跨注意力与潜查询自交互**：设 $R = 64$ 个可学习潜查询在第 $i$ 层的状态为 $\mathbf{X} ^{(i)} \in \mathbb{R}^{64 \times d}$。每一层更新时，Query 仅取 $\mathbf{X} ^{(i)}$，而 **Key 和 Value 取展平视觉特征与当前潜查询自身的拼接** $[\tilde{\mathbf{X}} _ {f} \,;\, \mathbf{X} ^{(i)}] \in \mathbb{R}^{(T \cdot S + 64) \times d}$：

   $$\mathbf{X} ^{(i + \frac{1}{2})} = \mathbf{X} ^{(i)} + \text{Attn} _ {i}\Big( \mathbf{Q} = \mathbf{X} ^{(i)}, \; \mathbf{K}\mathbf{V} = \big[ \tilde{\mathbf{X}} _ {f} \,;\, \mathbf{X} ^{(i)} \big] \Big), \qquad \mathbf{X} ^{(i+1)} = \mathbf{X} ^{(i + \frac{1}{2})} + \text{FFW} _ {i}\big( \mathbf{X} ^{(i + \frac{1}{2})} \big)$$

这样无须单独堆叠一层潜查询 Self-Attention，就在同一次注意力算子中既从海量时空网格 $\tilde{\mathbf{X}} _ {f}$ 抽取了视觉线索，又完成了 64 个查询槽位之间的信息分工协调（论文 Table 4 消融证实，同等参数量下 Perceiver Resampler 比普通 MLP 投影高 **+4.1 分**，比标准 Transformer 重采样高 **+4.0 分**）。

### 3. 零初始化 $\tanh$ 门控与单图交叉注意力掩码（Section 2.2–2.3）

![Flamingo 处理多图交错网页序列的掩码交叉注意力机制：文本流插入 <image> 与 <EOC> 标记，索引函数 φ 控制每个文本 token 在交叉注意力中仅直接观察紧邻的前一张图](../papers/flamingo/images/img_038.jpg)

#### （1）保证“第 0 步精确无损”的 $\tanh(\alpha)$ 门控公式

设进入第 $l$ 个桥接位置的文本隐藏状态为 $\mathbf{Y} \in \mathbb{R}^{L \times d _ {\text{LM}}}$，收集该序列内全部 $N$ 张图像的压缩特征为 $\mathbf{X} _ {\text{vis}} \in \mathbb{R}^{(64N) \times d}$。每个插入块引入两个**初始化为 $0$ 的可学习标量门控参数** $\alpha _ {\text{xattn}} = 0$ 与 $\alpha _ {\text{ffw}} = 0$：

$$\tilde{\mathbf{Y}} = \mathbf{Y} + \tanh(\alpha _ {\text{xattn}}) \cdot \text{MaskedXAttn}(\mathbf{Y}, \mathbf{X} _ {\text{vis}})$$

$$\hat{\mathbf{Y}} = \tilde{\mathbf{Y}} + \tanh(\alpha _ {\text{ffw}}) \cdot \text{FFW}(\tilde{\mathbf{Y}}), \qquad \mathbf{Y} _ {\text{out}} = \text{FrozenLMLayer}(\hat{\mathbf{Y}})$$

因为 $\tanh(0) = 0$，在训练启动瞬间 $\hat{\mathbf{Y}} \equiv \mathbf{Y}$，随机初始化的交叉注意力权重产生的噪声被 $100\\%$ 物理截断，整网前向输出与原版 70B Chinchilla 逐位一致；而由于 $\left.\frac{\mathrm{d}\tanh(\alpha)}{\mathrm{d}\alpha}\right| _ {\alpha=0} = 1 \neq 0$，反向传播梯度能顺畅流过门控，按各层实际需求渐进“拧开”视觉注入音量（若改用 Sigmoid 门控，$\sigma(0) = 0.5$ 会在第 0 步立刻把未训练的随机噪声注入 70B 主干导致激活分布失稳；论文实测去掉 $\tanh$ 门控不仅综合掉 **3.8–4.2 分**，在大模型上还会频繁训崩）。

#### （2）单图掩码（Per-Image/Video Attention Masking）实现“训 5 推 32”长度外推

如上方 Figure 5 所示，网页与少样本序列中的每张图片位置被替换为 `<image>` 占位符，段落结尾标记为 `<EOC>`。为每个文本位置 $\ell \in \lbrace 1, \dots, L \rbrace$ 定义前序紧邻图像索引函数 $\phi(\ell) \in \lbrace 0, 1, \dots, N \rbrace$（开头尚未出现图片时 $\phi(\ell) = 0$，不关注任何视觉 token；跨过第 $n$ 个 `<image>` 后 $\phi(\ell) = n$）。

在 `MaskedXAttn` 中，第 $\ell$ 个文本 token 对第 $n$ 张图的 64 个视觉 token 的注意力掩码规定为：**仅当 $n = \phi(\ell)$ 时放行，对所有更早的图 $n < \phi(\ell)$ 与未来的图 $n > \phi(\ell)$ 一律置为 $-\infty$**！于是整条交错序列的条件生成似然写为：

$$p(\mathbf{y} \mid \mathbf{x}) = \prod _ {\ell=1}^{L} p\Big( y _ {\ell} \;\Big|\; y _ {<\ell}, \, \mathbf{x} _ {\le \phi(\ell)} \Big)$$

为什么每个文本词**只直接看最近 1 张图**，却依然能利用前面 31 个示范图的规律？因为第 $1, 2, \dots, n-1$ 张图的信息已经被紧跟它们之后的示范文本 token 读取并编码进了语言隐藏态；当冻结 Chinchilla 执行**全序列因果自注意力（Self-Attention over $y _ {<\ell}$）**时，当前提问位置会顺着前文示范问答的隐藏态间接汇总全部历史图例的推理映射模式！

#### 最小可跟算例：32-Shot 视频少样本提示下的交叉注意力计算量对比

假设我们要对一个视频动作问答任务做 **32-shot 上下文推理**：提示词包含 32 段示范视频 + 1 段待测视频（共 $N = 33$ 段视频），每段视频长 8 秒（1 FPS 抽 $T = 8$ 帧，每帧特征网格 $S = 14 \times 14 = 196$ 个空间点），提示词总文本长度 $L = 1024$：

1. **朴素全拼接无压缩（无 Perceiver、无单图掩码）**：总视觉 token 数为 $33 \times 8 \times 196 = \mathbf{51,744}$ 个；每个文本 token 做交叉注意力需要与 $51,744$ 个视觉键值算内积，单层交叉注意力内积次数高达 $1024 \times 51744 \approx \mathbf{5.30 \times 10^{7}}$ 次。
2. **仅加 Perceiver Resampler（压成 64 token，但允许每个词看前面所有视频）**：总视觉 token 降至 $33 \times 64 = 2112$ 个；但处于第 33 段视频处的文本 token 要同时 attend 前面 33 段视频共 $2112$ 个视觉 key——**训练时最多只见过 $N=5$（320 个 key），推理突增到 $2112$ 个 key 会引发注意力熵发散与分布偏移**（论文实测放开看所有前序图后效果反而变差）。
3. **Flamingo（Perceiver 64 token + 单图掩码 $\phi(\ell)$）**：无论序列里塞了 5 段还是 **33 段**视频，**任何一个文本位置 $\ell$ 在交叉注意力里看到的视觉 key 数量严格恒等于 $\mathbf{64}$**（开头 $\phi=0$ 处为 $0$）！单层交叉注意力有效内积上限恒为 $1024 \times 64 = \mathbf{65,536}$ 次——相比朴素方案**计算量暴降 $808\times$**，且单步交叉注意力的输入分布与 5-shot 训练期 $100\\%$ 同分布。

### 4. 四源异构数据加权梯度累加（Section 2.4）

Flamingo 同时在四个数据集 $m \in \lbrace 1, \dots, 4 \rbrace$ 上训练：**M3W**（从 4300 万 HTML 网页 DOM 树抽取的原生图文交错文档，单序列采 $L=256$ token、最多 $N=5$ 张图）、**ALIGN**（18 亿短图文对）、**LTIP**（3.12 亿高质量长描述图文对）与 **VTP**（2700 万条平均 22 秒的视频配文对）。

训练时严禁“这一步跑 M3W、下一步跑 ALIGN”的交替轮询（Round-Robin，消融实测会因异构梯度来回覆盖狂掉 **7.8 分**），而是**在每一个优化 step 内分别从四个数据集各采一个 mini-batch，按固定权重 $\lambda _ m$ 对四个数据集的梯度做加权累加后统一更新一次参数**：

$$\mathbf{g} _ {\text{step}} = \sum _ {m=1}^{4} \lambda _ m \, \nabla _ {\theta} \mathcal{L} _ {m}(\theta)$$

---

## 关键实验与消融

![Flamingo-80B 在 16 个多模态基准上的 32-shot 少样本表现全面超越此前零样本/少样本 SOTA，并在其中 6 个基准上超过全量微调专用模型](../papers/flamingo/images/img_032.jpg)

### 1. 模型规模与 Shot 数双重缩放规律（论文 Section 3.1, Table 1 & Table 2）

| 模型规模（冻结 LM 主干） | COCO Caption CIDEr (0 / 4 / 32-shot) | VQAv2 test-dev (0 / 4 / 32-shot) | OK-VQA (0 / 4 / 32-shot) | VizWiz (0 / 4 / 32-shot) | MSVDQA 视频问答 (0 / 4 / 32-shot) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Flamingo-3B** (Chinchilla-1.4B) | 73.0 / 85.0 / 99.0 | 49.2% / 53.2% / 57.1% | 41.2% / 43.3% / 45.9% | 28.9% / 34.0% / 44.0% | 27.5% / 33.0% / 42.6% |
| **Flamingo-9B** (Chinchilla-7B) | 79.4 / 93.1 / 106.3 | 51.8% / 56.3% / 60.4% | 44.7% / 49.3% / 51.0% | 28.8% / 34.9% / 44.0% | 30.2% / 37.2% / 47.2% |
| **Flamingo-80B** (Chinchilla-70B) | **84.3 / 103.2 / 113.8** | **56.3% / 63.1% / 67.6%** | **50.6% / 57.4% / 57.8%** | **31.6% / 39.6% / 49.8%** | **35.6% / 41.7% / 52.3%** |

此外，在 16 个评测基准中的 6 个（如 `OK-VQA` 32-shot 57.8% 超越此前微调 SOTA 54.4%、`VizWiz`、`hateful memes`、`VATEX` 等）上，**不改权重的 32-shot Flamingo-80B 直接击败了在全量训练集上微调的专用模型**；若放开对单任务做微调（Table 3），`Flamingo-80B` 进一步在 `VQAv2`（**82.0%**）等 5 个榜单刷新全量微调 SOTA。

### 2. 决定成败的架构与数据消融（论文 Section 3.3, Table 4，3B 规模 5 个开发集 4-shot 均分）

| 消融实验组 | 5 开发集 4-shot 综合得分 | 相对基线变化 $\Delta$ | 核心工程启示 |
| :--- | :---: | :---: | :--- |
| **Flamingo 完整基线配方** | **70.7** | — | 全部组件协同最优 |
| **去掉 M3W 图文交错网页语料** | **53.4** | **$-17.3$** | **上下文少样本能力的命脉来自交错数据结构，单靠图文对学不会** |
| 去掉传统图文对（ALIGN + LTIP） | 60.9 | $-9.8$ | 单图配文对提供基础细粒度概念对齐补充 |
| 多数据集混合改用轮询（Round-Robin） | 62.9 | $-7.8$ | 跨源梯度必须在同一 step 累加，否则互相冲刷 |
| **解冻微调预训练 LM 主干** | **62.7** | **$-8.0$** | **放开更新 LLM 触发严重灾难性遗忘**（从零训 LM 更跌至 57.8） |
| 去掉 $\tanh(0)$ 门控（`VANILLA XATTN`） | 66.9 | $-3.8$ | 无零门控破坏 LM 初始分布，大模型极易发散 |
| 视觉 token 直接拼进文本流（`GRAFTING`） | 63.1 | $-7.6$ | 冻结 LM 无法在不改权重下直接消化混入自注意力的外源特征 |
| Perceiver 换为普通 MLP / 普通 Transformer | 66.6 / 66.7 | $-4.1$ / $-4.0$ | 可学习潜查询重采样优于简单线性池化 |
| 交叉注意力每 4 层插 1 次（对比每层都插） | 68.8 | $-1.9$ | **训练提速 +66% 仅损 1.9 分**（支撑 80B 每 7 层插 1 次的折中） |

---

## 失效边界与工程代价

1. **侵入式改写 LLM 内部层带来沉重的工程移植与推理壁垒**：Flamingo 必须在 LLM 内部每隔几层切开插入交叉注意力与门控 FFN。这意味着：(a) 无法直接套用社区针对标准 Decoder-only Transformer 极致优化的推理引擎（如标准 FlashDecoding / vLLM PagedAttention 管线必须专门适配双路 KV-Cache）；(b) 一旦底座语言模型从 Chinchilla 升级为 Llama-3 或 Qwen2，所有高达百亿参数的内部桥接层全部作废必须重训。这也是为何开源社区后来整体倒向了只在输入端拼接视觉 token 的非侵入式架构（[BLIP-2](/papers/blip-2/)、[LLaVA](/papers/llava/)、[Qwen-VL](/papers/qwen-vl/)）。
2. **1 FPS 视频抽帧与 64-Token 重采样无法捕捉高频物理接触动力学**：在机器人精细操作（如插拔连接器、动态接球、滑动纠偏）中，关键的接触力突变与滑移发生在 $20\text{–}100\text{ ms}$ 内；Flamingo 每秒仅抽 1 帧并压进 64 个全局语义查询，既丢失了高频运动速度场，也缺乏像素级精确坐标。
3. **32-Shot 上下文推理延迟昂贵且对提示顺序敏感**：虽然单图掩码省掉了交叉注意力开销，但 32 个示范的长文本提示本身仍要占用上千个 LLM 自注意力上下文槽位，对具身闭环实时控制而言单步延迟过高；因此后续具身工作 **[RoboFlamingo](/papers/roboflamingo/)** 在复用 OpenFlamingo 视觉-语言主干时，放弃了在线塞 32-shot 提示词的做法，改为在末端外接显式跨帧 LSTM / MLP 策略头直接回归连续机械臂动作。

---

## 技术谱系与导读关联

- **上游渊源**：把 GPT-3 / Chinchilla 的上下文少样本范式、ALIGN / [CLIP](/papers/clip/) 的对比预训练视觉塔，以及 DeepMind 自家 Perceiver IO 的潜查询定长重采样融为一炉。
- **下游三路分叉**：
  - **更轻量的非侵入信息瓶颈桥**：[BLIP-2](/papers/blip-2/) 针对 Flamingo 10.2B 可训参数过重的问题，将桥接移出 LLM 内部，用两阶段预训练的 32-Query Q-Former 以 $1/54$ 可训参数在零样本 VQAv2 上反超 Flamingo-80B；
  - **开源多图交错语料与模型复现**：由于 Flamingo 与 M3W 完全闭源，社区先后构建了 OpenFlamingo、OBELICS（[Idefics2](/papers/idefics-2/)）以及 [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/)（M4-Instruct），把“多图/视频交错预训练解锁上下文学习”这条路线彻底开源化；
  - **具身机器人 VLA 演进**：**[RoboFlamingo](/papers/roboflamingo/)** 直接在开源 OpenFlamingo 上嫁接时序动作策略头，在 CALVIN 长程语言条件操作基准上证明了交错多模态预训练主干向机器人控制迁移的巨大潜力。
- **导读位置**：对应本站导读 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](../guide/ch09-blip2-llava.md)**，是理解“冻结 LLM 接视觉桥”与“多图交错上下文学习”的奠基文献。

---

## 原文信息

- **论文标题**：Flamingo: a Visual Language Model for Few-Shot Learning
- **作者**：Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, ..., Oriol Vinyals, Andrew Zisserman, Karen Simonyan（DeepMind）
- **发表会议**：NeurIPS 2022（Oral / Outstanding Paper 候选代表作）
- **论文链接**：[arXiv:2204.14198](https://arxiv.org/abs/2204.14198) · 本地全文快照 `papers/flamingo/paper.md`

```bibtex
@inproceedings{alayrac2022flamingo,
  title     = {Flamingo: a Visual Language Model for Few-Shot Learning},
  author    = {Alayrac, Jean-Baptiste and Donahue, Jeff and Luc, Pauline and Miech, Antoine and Barr, Iain and Hasson, Yana and Lenc, Karel and Mensch, Arthur and Millican, Katie and Reynolds, Malcolm and Ring, Roman and Rutherford, Eliza and Cabi, Serkan and Han, Tengda and Gong, Zhitao and Samangooei, Sina and Monteiro, Marianne and Menick, Jacob and Borgeaud, Sebastian and Brock, Andrew and Nematzadeh, Aida and Sharifzadeh, Sahand and Bi{\'n}kowski, Miko{\l}aj and Barreira, Ricardo and Vinyals, Oriol and Zisserman, Andrew and Simonyan, Karen},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  pages     = {23716--23736},
  year      = {2022}
}
```
