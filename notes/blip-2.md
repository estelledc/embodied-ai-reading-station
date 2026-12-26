---
title: >-
  BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders
  and Large Language Models
slug: blip-2
topic: vlm-foundation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2301.12597'
venue: ICML
year: 2023
era: classic
num: 126
generated_at: 2026-06-25T00:00:00.000Z
---

# BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models

## 核心贡献（TL;DR）

BLIP-2 提出了一种**两端全冻结、仅训中间轻量信息瓶颈桥**的模块化多模态预训练范式：全程冻住现成的预训练视觉编码器（如 CLIP / [EVA-CLIP](/papers/eva-clip/)）与现成的大语言模型（OPT / FlanT5），仅在两者之间插入一个 **1.88 亿参数**的 **Q-Former（Querying Transformer）**，分两阶段打通跨模态对齐与指令生成。

- **32 个可学习 Query 构成紧致视觉信息瓶颈**：无论输入图像切出多少个 patch（如 `ViT-g/14` 的 $257 \times 1408$），Q-Former 强制用 32 个 768 维查询向量通过交叉注意力提炼与语言最相关的视觉摘要（特征体积压缩 **$14.7\times$**），大幅减轻下游冻结 LLM 的上下文负担。
- **两阶段解耦解决“冻结 LLM 对齐难”**：实验证明单靠生成损失（像 Frozen / [Flamingo](/papers/flamingo/) 那样）无法让小规模软提示有效对齐冻结 LLM（Figure 5）；必须先在第一阶段用 **ITC + ITG + ITM 三任务联合训练**迫使 Query 提纯语言友好的视觉特征，第二阶段仅加一层全连接层（FC）即可作为软视觉提示（Soft Visual Prompts）无缝驱动冻结 LLM。
- **54 倍可训练参数节省反超巨无霸**：单台 16×A100（40G）机器不到 9 天即可训完最大版本 `BLIP-2 (ViT-g + FlanT5-XXL)`，在零样本 VQAv2 上达到 **65.0%**，以 **1/54 的可训练参数量**高出 800 亿参数 `Flamingo-80B`（56.3%）达 **8.7 个百分点**。

---

## 场景与核心痛点

2022–2023 年初，视觉与自然语言两个社区各自产出了极强的单模态基座（视觉侧有 [CLIP](/papers/clip/)、[EVA-CLIP](/papers/eva-clip/)，语言侧有 OPT、FlanT5、Chinchilla），但如何把“看得懂图的视觉塔”和“会推理说话的大语言模型”拼成多模态大模型（VLM），既有路线都撞上了高昂代价：

1. **端到端联合预训练（如 SimVLM、CoCa、BEiT-3、[BLIP](/papers/blip/)）算力不可持续且容易遗忘**：动辄百亿参数从头或全参微调，不仅单次训练烧掉数百张加速卡数周时间，而且一旦微调已经训好的大语言模型，相对小得多的图文语料会迅速冲掉 LLM 原有的世界知识与指令遵循能力（灾难性遗忘）。
2. **冻结 LLM 但只靠生成损失硬对齐（如 Frozen、[Flamingo](/papers/flamingo/)）效率低下或侵入结构**：由于冻结的 LLM 在预训练期从未见过任何图像向量，仅靠末端自回归文本生成损失（LM loss）很难反向教会前端如何筛选有效视觉特征。为了弥补对齐信号不足，Flamingo 被迫在 LLM **内部每隔几层侵入式插入门控交叉注意力层**，在 80B 模型上仍需训练高达 **102 亿（10.2B）** 参数并喂入十亿级图文网页数据，换任何一款新 LLM 都得拆开重改内部网络层。

BLIP-2 要解决的核心工程问题是：**能否既不动视觉塔一分一毫、也不改 LLM 内部任何一层结构，只靠输入端几十个连续软提示 token，就把任意现成视觉塔和任意现成 LLM 低成本拼出 SOTA 效果？**

---

## 方法拆解

![BLIP-2 两阶段预训练总览：第一阶段连接冻结图像编码器做视觉-语言表征学习，第二阶段连接冻结大语言模型做视觉到语言的零样本指令生成](../papers/blip-2/images/img_000.jpg)

### 1. Q-Former 内部结构与信息瓶颈张量流（Section 3.1）

Q-Former 由两个**共享同一组自注意力层（Self-Attention）**、但拥有各自独立前馈层（FFN）的 Transformer 子模块组成，整体从 `BERT-base`（12 层，隐藏维 $d _ q = 768$）初始化，加上随机初始化的交叉注意力层（**每隔一个 Transformer 块插入一层**，共 6 层 Cross-Attention），总参数量为 **188M**：

- **左路（Image Transformer）**：输入不是图像像素，而是 **$K = 32$ 个可学习的查询嵌入（Learnable Queries）** $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$（作为模型参数随梯度更新）。它们在自注意力层中彼此通信，并通过交叉注意力层去读取冻结视觉编码器倒数第二层输出的图像块特征 $\mathbf{V} \in \mathbb{R}^{N _ v \times d _ v}$（例如 `CLIP ViT-L/14@224px` 为 $257 \times 1024$；`EVA-CLIP ViT-g/14@224px` 为 $257 \times 1408$）。
- **右路（Text Transformer）**：输入分词后的文本序列 $\mathbf{T} \in \mathbb{R}^{L \times 768}$，没有交叉注意力层，**只能通过与左路共享的自注意力层和那 32 个 Query 交互**。

完整两阶段前向数据流如下：

```text
输入 RGB 图像 I ∈ R^{3 × 224 × 224}
 └── 冻结视觉塔 (EVA-CLIP ViT-g/14, 取倒数第 2 层输出)
       ──► 视觉网格特征 V ∈ R^{257 × 1408}  (共 361,856 个浮点数)
             │ (作为 K, V 注入 Q-Former 的 6 个交叉注意力层)
             ▼
32 个可学习查询 Q ∈ R^{32 × 768} ──► Q-Former (12 层 BERT-base 初始化, 188M 可训练参数)
                                     ├── [阶段 1: 联合文本右路 T ∈ R^{L × 768} 切换 3 种掩码训 ITC + ITG + ITM]
                                     └── 输出提纯后的视觉查询表征 Z ∈ R^{32 × 768}  (仅 24,576 个浮点数, 压缩 14.7×!)
                                           │
                                           ▼ [阶段 2: 接入冻结 LLM (此时仅视觉侧子模块+FC参与前向, 约 103M~108M 可训参数)]
                                     全连接线性投影 W_proj ∈ R^{768 × d_LLM} + b_proj
                                           ──► 32 个软视觉提示 Z_soft ∈ R^{32 × d_LLM} (OPT-6.7B: d_LLM=4096; FlanT5-XXL: 4096)
                                                 │
                                                 ▼ 前置拼接到指令文本嵌入 E_txt ∈ R^{L_p × d_LLM} 之前
                                           冻结大语言模型 [Z_soft ; E_txt] ∈ R^{(32 + L_p) × d_LLM} ──► 自回归输出回答文本
```

### 2. 第一阶段：三种自注意力掩码驱动表征提纯（Section 3.2, Figure 2）

![Q-Former 架构与第一阶段三项目标函数（左）及控制 32 个 Query 与文本 Token 交互权限的三种自注意力掩码矩阵（右）](../papers/blip-2/images/img_001.jpg)

第一阶段（250k 步，还用 `BLIP-large` 配合 `CLIP ViT-L/14` 排序筛选在 1.29 亿张图上准备了 CapFilt 合成配文）不接大语言模型，只把 Q-Former 接在冻结视觉塔后面。因为文本右路没有任何直接看图像特征 $\mathbf{V}$ 的通道，**一切视觉信息都必须先被 32 个 Query 抽取到 $\mathbf{Z} = [\mathbf{z} _ {1}, \dots, \mathbf{z} _ {32}]^{\top} \in \mathbb{R}^{32 \times 768}$ 中，再经共享自注意力层递给文本**。

记拼接序列 $[\mathbf{Q}; \mathbf{T}]$ 长度为 $32 + L$，共享自注意力层通过切换加性掩码矩阵 $\mathbf{M} \in \lbrace 0, -\infty \rbrace^{(32+L) \times (32+L)}$（$0$ 表示可见，$-\infty$ 表示屏蔽）在同一套参数上同时优化三项损失：

1. **图文对比学习（ITC，采用单模态掩码 Uni-modal Mask）**：禁止 Query 与 Text 在自注意力中互看（$\mathbf{M} _ {Q \to T} = -\infty, \mathbf{M} _ {T \to Q} = -\infty$），严防信息走私。设文本首部 `[CLS]` 输出向量为 $\mathbf{t} \in \mathbb{R}^{768}$；由于视觉侧有 32 个查询输出 $\lbrace \mathbf{z} _ {k} \rbrace _ {k=1}^{32}$，BLIP-2 计算每个 $\mathbf{z} _ {k}$ 与 $\mathbf{t}$ 的余弦相似度并**取 32 个查询中的最高分**作为整对图文相似度（由于视觉塔冻结省下大量显存，单卡可装更大 batch，直接用批内负样本算对称 InfoNCE，无需 BLIP-1 的动量队列）：

   $$s _ {\text{ITC}}(I, T) = \max _ {1 \le k \le 32} \left( \frac{\mathbf{z} _ {k}^{\top} \mathbf{t}}{\lVert \mathbf{z} _ {k} \rVert _ {2} \, \lVert \mathbf{t} \rVert _ {2}} \right)$$

2. **图像条件文本生成（ITG，采用多模态因果掩码 Multimodal Causal Mask）**：文本首符换为 `[DEC]` 逐词预测整句配文。掩码设计极考究：**Query 只能互看、绝不能偷看任何文本 token（$\mathbf{M} _ {Q \to Q} = 0, \mathbf{M} _ {Q \to T} = -\infty$）**；而**每个文本 token $T _ \ell$ 可以看全部 32 个 Query 以及自身之前的历史词 $T _ {\le \ell}$（$\mathbf{M} _ {T \to Q} = 0$，文本内部为下三角因果掩码）**。一旦允许 Query 看见文本，Query 就会退化为直接复读文本词而不去图像 $\mathbf{V}$ 里提特征；单向封锁逼迫 32 个 Query 必须把生成整句配文所需的全部视觉细节压缩进 $\mathbf{Z}$。

3. **细粒度图文匹配（ITM，采用全双向掩码 Bi-directional Mask）**：所有 $32 + L$ 个位置全互见（$\mathbf{M} = \mathbf{0}$），使每个输出 $\mathbf{z} _ {k}$ 都深度融合图文细微差异。将 32 个 $\mathbf{z} _ {k}$ 分别送入二分类线性头 $\phi: \mathbb{R}^{768} \to \mathbb{R}^{2}$ 并**对 32 个查询的 logits 取算术平均**预测匹配分数（同样配合批内难负例挖掘）：

   $$\mathbf{s} _ {\text{ITM}}(I, T) = \frac{1}{32} \sum _ {k=1}^{32} \phi(\mathbf{z} _ {k})$$

### 3. 第二阶段：软视觉提示桥接两类冻结 LLM（Section 3.3, Figure 3）

![BLIP-2 第二阶段生成式预训练：Q-Former 输出的 32 个查询向量经单层全连接层投影为软视觉提示，分别接入冻结的 Decoder-only LLM（上，如 OPT）与 Encoder-Decoder LLM（下，如 FlanT5）](../papers/blip-2/images/img_002.jpg)

第二阶段（80k 步）丢掉 Q-Former 的文本侧分支，只保留图像侧子模块（含 32 个 Query）并在末端接一层全连接线性映射 $\tilde{\mathbf{Z}} = \mathbf{Z} \mathbf{W} _ {\text{proj}} + \mathbf{1} \mathbf{b} _ {\text{proj}}^{\top} \in \mathbb{R}^{32 \times d _ {\text{LLM}}}$，同时适配两类主流冻结 LLM：

- **Decoder-only LLM（如 `OPT-2.7B / 6.7B`）**：将 $\tilde{\mathbf{Z}}$ 直接拼在文本嵌入序列最前端作为软视觉前缀，用标准语言模型损失训练 Q-Former 与线性层：
  $$\mathcal{L} _ {\text{Dec}} = -\sum _ {\ell=1}^{L} \log P _ {\text{LLM}}\big( w _ {\ell} \mid \tilde{\mathbf{Z}}, w _ {<\ell} \big)$$
- **Encoder-Decoder LLM（如 `FlanT5-XL / XXL`）**：把一条配文切分为前缀 $w _ {\text{pre}}$ 与后缀 $w _ {\text{suf}}$，将 $[\tilde{\mathbf{Z}}; \mathbf{E}(w _ {\text{pre}})]$ 喂入冻结的 LLM Encoder，由冻结的 LLM Decoder 自回归预测后缀（Prefix LM loss）：
  $$\mathcal{L} _ {\text{PrefixLM}} = -\sum _ {\ell=1}^{|w _ {\text{suf}}|} \log P _ {\text{LLM-Dec}}\Big( w _ {\text{suf},\ell} \;\Big|\; w _ {\text{suf},<\ell}, \, \text{LLM-Enc}\big([\tilde{\mathbf{Z}}; \mathbf{E}(w _ {\text{pre}})]\big) \Big)$$

#### 最小可跟算例：信息瓶颈压缩比与三种自注意力掩码的张量分块核对

1. **特征与 LLM KV-Cache 压缩账本**：`EVA-CLIP ViT-g/14` 输入 $224 \times 224$ 时，倒数第二层输出张量为 $257 \times 1408 = \mathbf{361,856}$ 个元素；经 Q-Former 提炼为 $\mathbf{Z} \in \mathbb{R}^{32 \times 768}$，仅含 $\mathbf{24,576}$ 个元素（**特征体积压缩 $14.72\times$**）。更重要的是，送入百亿参数 `FlanT5-XXL`（4096 维）时，视觉前缀长度从直接投影全部 patch 的 $257$ 个 token（若升至 $336^2$ 则为 $576$ 个 token）骤降至恒定的 **$32$ 个 token**，视觉前缀占用的 LLM 注意力计算与 KV-Cache 缩小 **$8\times\text{–}18\times$**，且完全独立于输入图像分辨率！
2. **$(32+L) \times (32+L)$ 掩码分块速查（取文本长 $L = 3$：`[DEC], "cat", "sits"`）**：将 $35 \times 35$ 掩码矩阵划分为左上 $\mathbf{M} _ {Q\to Q} \in \mathbb{R}^{32\times 32}$、右上 $\mathbf{M} _ {Q\to T} \in \mathbb{R}^{32\times 3}$、左下 $\mathbf{M} _ {T\to Q} \in \mathbb{R}^{3\times 32}$、右下 $\mathbf{M} _ {T\to T} \in \mathbb{R}^{3\times 3}$ 四块：
   - **ITC**：左上全 $0$，右上全 $-\infty$，左下全 $-\infty$，右下全 $0$（两路彻底物理隔离）；
   - **ITM**：四块全部为 $0$（$35 \times 35$ 全互联精判）；
   - **ITG**：左上全 $0$，**右上全 $-\infty$（封死 Query 偷看答案）**，**左下全 $0$（允许每个词读取全部 32 个视觉 Query）**，右下为下三角矩阵 $\begin{pmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{pmatrix}$。三套任务零参数冗余地复用同一个自注意力算子。

---

## 关键实验与消融

预训练语料与 [BLIP](/papers/blip/) 129M 设定一致（COCO + VG + CC3M + CC12M + SBU + LAION400M 的 115M 子集）；冻结视觉与语言主干全程转为 FP16（FlanT5 用 BF16），单台 **16×A100 (40GB)** 服务器训最大配置 `ViT-g + FlanT5-XXL` 第一阶段不到 6 天、第二阶段不到 3 天。

### 1. 零样本视觉问答与多任务总榜（论文 Table 1, 2, 3, 5）

| 模型 | 预训练可训参数 | 总参数量 | VQAv2 0-shot (test-dev) | OK-VQA 0-shot | GQA 0-shot | NoCaps 0-shot CIDEr | Flickr30K 0-shot TR@1 / IR@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BLIP (端到端前作) | 583M | 583M | — | — | — | 113.2 | 96.7% / 86.7% |
| SimVLM-huge | 1.4B | 1.4B | — | — | — | 112.2 | — |
| BEiT-3 | 1.9B | 1.9B | — | — | — | — | 94.9% / 81.5% |
| Flamingo-9B | 1.8B | 9.3B | 51.8% | 44.7% | — | — | — |
| Flamingo-80B | **10.2B** | **80.0B** | 56.3% | **50.6%** | — | — | — |
| BLIP-2 (ViT-L + OPT-2.7B) | 104M (S2) | 3.1B | 49.7% | 30.2% | 33.9% | — | — |
| BLIP-2 (ViT-g + OPT-6.7B) | 108M (S2) | 7.8B | 52.6% | 36.4% | 36.4% | 121.0 | — |
| BLIP-2 (ViT-L + FlanT5-XL) | 103M (S2) | 3.4B | 62.3% | 39.4% | 44.4% | — | 96.9% / 88.6% (S1 微调) |
| **BLIP-2 (ViT-g + FlanT5-XXL)** | **108M (S2) / 188M (S1)** | **12.1B** | **65.0%** | 45.9% | **44.7%** | **121.6** (XL) | **97.6% / 89.7%** (S1 微调) |

注：第一阶段完整 Q-Former 含文本头共 **188M** 可训练参数；第二阶段接冻结 LLM 时未使用的文本侧独立层不参与更新，实际更新参数仅 **103M–108M**（对比 `Flamingo-80B` 的 10.2B 少了 **$54\times\text{–}94\times$**）。

### 2. 三条核心实验洞察（论文 Figure 5, Table 2 & Table 6）

1. **去掉第一阶段表征学习会直接引发对齐崩盘（Figure 5）**：如果跳过第一阶段，直接随机/BERT 初始化 Q-Former 接在冻结 `OPT-6.7B` 前只靠生成损失训第二阶段（退化为无内部插层的软提示版 Flamingo），零样本 VQAv2 精度不仅全程停留在 30% 以下，而且在 40k 步后因灾难性失配骤跌至接近 **0%–15%**；即便是抗干扰更强的 `FlanT5-XL`，去掉第一阶段后零样本 VQAv2 也暴跌超过 **15 个百分点**。这铁证了**“先用高密度对比+匹配+生成信号把 32 个 Query 训成语言对齐瓶颈”是撬动冻结 LLM 的必要前提**。
2. **单模态组件越强，BLIP-2 自动水涨船高（Table 2）**：固定 LLM 把视觉塔从 `CLIP ViT-L` 换成更强的 `EVA-CLIP ViT-g`，或者固定视觉塔把未指令微调的 `OPT` 换成指令微调过的 `FlanT5`、把 `XL` 换成 `XXL`，所有 VQA 分数全部单调上升（唯独重度依赖开放世界百科知识的 `OK-VQA` 上，11B 的 FlanT5-XXL 略逊于 70B Chinchilla 驱动的 Flamingo-80B）。此外在有监督微调 VQAv2（Table 4）时，把问题文本同时喂入 Q-Former 右路引导 32 个 Query 定向抽取与问题相关的区域，开放生成准确率进一步推高至 **82.19%**（`ViT-g + OPT-6.7B`）。
3. **生成目标反哺纯检索对齐（Table 6）**：在第一阶段模型微调 COCO 检索时，`ITC + ITM + ITG`（I→T R@1 **85.4%** / T→I R@1 **68.3%**）明显优于去掉生成项的 `ITC + ITM`（84.5% / 67.2%），证明强迫 Query 支持完整句子生成能压榨出更全面的视觉语义。

---

## 失效边界与工程代价

1. **缺乏上下文少样本（In-Context Few-Shot）学习能力（论文 Section 5 明确报告）**：与 [Flamingo](/papers/flamingo/) 最大的能力反差在于——给 BLIP-2 的输入提示里塞入多组 `[示范图, 示范问答]`，它的 VQA 准确率**完全不会提升**。根源不在架构而在预训练数据结构：BLIP-2 全程在单图单文对 `(image, caption)` 上训练，冻结的 LLM 从未学过在同一条序列内跨多组 `32 个软视觉提示` 归纳任务映射规律（后续多模态模型必须引入类似 M3W / OBELICS / M4-Instruct 的多图交错语料才能解锁多图上下文学习）。
2. **32-Query 无位置重采样抹平了精细二维空间坐标**：Q-Former 用 32 个全局可学习 Query 去交叉注意力池化 $256+$ 个图像块，虽然高效过滤了背景冗余，但也**打乱并丢弃了原始二维像素网格的精确空间拓扑**。在需要精确输出物体边界框（Grounding）、读取密集排版小字（DocVQA/OCR）或具身机械臂预测像素级抓取接触点（Grasp Affordance Point）时，32 个无空间锚点的瓶颈 token 严重力不从心——这也解释了为何后续两个方向同时分叉：[LLaVA](/papers/llava/) / [LLaVA-1.5](/papers/llava-1-5/) 干脆放弃重采样瓶颈，用 2 层 MLP 保留全部 576 个空间 patch 并配合 LoRA/全量微调 LLM；而坚持用交叉注意力压缩的 [Qwen-VL](/papers/qwen-vl/) 则把 Query 扩充到 **256 个**，并在 Query-Key 对中显式注入 **2D 绝对位置编码**才救回定位与 OCR 精度。

---

## 技术谱系与导读关联

- **直接承袭与横向对标**：继承了同团队 [BLIP](/papers/blip/) 的三任务掩码共享机制与 CapFilt 合成语料，复用了 [EVA-CLIP](/papers/eva-clip/) `ViT-g/14` 冻结视觉塔；与侵入 LLM 内部插交叉注意力的 [Flamingo](/papers/flamingo/)、以及后来“极简 MLP 投影保留全量 patch + 视觉指令微调 LLM”的 [LLaVA](/papers/llava/) 共同构成现代多模态大模型**视觉-语言桥接器（Connector）的三大原型范式**。
- **下游具身与对话衍生**：InstructBLIP 与早期 MiniGPT-4 直接加载了 BLIP-2 预训练好的 Q-Former 做视觉对话指令微调；在具身智能架构中，“用少量 Learnable Queries 把多视角/高维视觉特征压成定长 token 再喂给策略主干”的信息瓶颈思想，被 TokenLearner（RT-1 / [RT-2](/papers/rt-2/) 体系）、Perceiver 风格多视角压缩器等广泛借鉴，用于在受限机载算力下控制动作推理延迟。
- **导读位置**：对应本站导读 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](../guide/ch09-blip2-llava.md)** 的开篇核心论文，上承 **[Ch08 CLIP](../guide/ch08-clip.md)**，下启 **[Ch10 大模型高层具身规划](../guide/ch10-planning.md)** 与 **[Ch11–Ch12 VLA 动作模型](../guide/ch11-rt1-rt2.md)**。

---

## 原文信息

- **论文标题**：BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- **作者**：Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi（Salesforce Research）
- **发表会议**：ICML 2023
- **论文与代码**：[arXiv:2301.12597](https://arxiv.org/abs/2301.12597) · [github.com/salesforce/LAVIS/tree/main/projects/blip2](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)

```bibtex
@inproceedings{li2023blip2,
  title     = {{BLIP-2}: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models},
  author    = {Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
  booktitle = {International Conference on Machine Learning (ICML)},
  pages     = {19730--19742},
  year      = {2023},
  organization = {PMLR}
}
```
