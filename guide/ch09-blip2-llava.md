# Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力

> Part 3: 核心主线精读
> 前置章节：[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](ch08-clip.md)
> 后续章节：[Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue](ch10-planning.md)

---

[Ch08](ch08-clip.md) 中的 CLIP 把整张图和整句话分别压成单个单位向量算余弦相似度。这种**双塔判别式架构**只能做“连线选择题”——你给它 10 个候选标签，它能挑出分数最高的那一个；但它**没有自回归解码器**，无法回答“桌上有几个杯子、哪个被挡住了？”，更不可能按步骤规划操作或直接自回归输出一串 7 自由度机械臂动作 token。

与此同时，大语言模型（LLM）具备极强的上下文推理与序列生成能力，但它的输入层只认识离散词表里的文本嵌入向量。**如何以可承受的算力，把预训练视觉编码器（ViT）的二维图像块特征嫁接到预训练 LLM 的序列输入空间？** 2022—2023 年间，Flamingo、BLIP-2 与 LLaVA 给出了三种截然不同的桥接架构，而这场路线竞争的结果，直接确立了后续 RT-2、OpenVLA 等视觉-语言-动作（VLA）模型的标准骨架。

---

## 1. 跨模态桥接的三种架构路线

设预训练 ViT（如 CLIP ViT-L/14）处理一张图像后输出 $N_v$ 个维度为 $d_v$ 的视觉 patch 特征 $\mathbf{Z} _ v \in \mathbb{R}^{N_v \times d_v}$，而目标 LLM 的词嵌入维度为 $d_{\text{LLM}}$（通常 $d_v \neq d_{\text{LLM}}$，且分布空间完全不对齐）。围绕**“改不改 LLM 内部结构、压不压缩视觉 token 数、冻不冻结 LLM 权重”**三个工程旋钮，演化出三代方案：

| 模型（发表时间） | 视觉编码器 | 跨模态桥接器 | 送入 LLM 的视觉方式与长度 | LLM 训练状态 | 可训练参数 / 总参数 |
| --- | --- | --- | --- | --- | --- |
| **Flamingo** (NeurIPS 2022) | NFNet-F6（冻结） | Perceiver Resampler + 每层门控交叉注意力 | 压缩为 **64** 个潜向量，通过交叉注意力注入 LLM 每一层 | **冻结**（Chinchilla 70B） | 10.2B / 80B |
| **BLIP-2** (ICML 2023) | CLIP ViT-L/14 或 EVA ViT-g/14（冻结） | **Q-Former**（12 层，32 个可学习 Query）+ 单层 FC | 压缩为 **32** 个软提示 token，拼接在文本序列最前端 | **冻结**（OPT / FlanT5） | **188M** / ~12B |
| **LLaVA** (NeurIPS 2023) | CLIP ViT-L/14@224（冻结） | **单层线性投影** $\mathbf{W} \in \mathbb{R}^{1024 \times d_{\text{LLM}}}$ | 保留全部 **256** 个 patch token，拼接在文本序列前端 | Stage 1 冻结，**Stage 2 全量微调** | Stage 1 ~4–5M；Stage 2 ~7B/13B |
| **LLaVA-1.5** (CVPR 2024) | CLIP ViT-L/14@336（冻结） | **2 层 MLP（含 GELU）** | 保留全部 **576** 个 patch token，拼接在文本序列前端 | Stage 1 冻结，**Stage 2 全量微调** | Stage 1 ~21–33M；Stage 2 ~7B/13B |

### 先行者 Flamingo 的关键技巧：零初始化门控交叉注意力

Flamingo（Alayrac et al., 2022）率先验证了“冻结巨型预训练 LLM，不重训语言主干”的可行性。它先用 Perceiver Resampler（64 个可学习 Query 对空间展平的视觉特征做交叉注意力）把任意分辨率图像或视频帧定长压缩为 64 个视觉向量，再在冻结 LLM 的每个自注意力层前插入一层**门控交叉注意力（Gated XATTN-DENSE）**：

$$\mathbf{y} = \mathbf{x} + \tanh(\alpha_{\text{xattn}}) \cdot \text{CrossAttn}(\mathbf{x}, \mathbf{V} _ {\text{resampler}})$$

其中门控标量 $\alpha_{\text{xattn}}$ **初始化为 $0$**。因为 $\tanh(0) = 0$，训练第 0 步时新插入的所有视觉支路输出严格为零，整张网络退化为原封不动的预训练 LLM，彻底避免了随机初始化的跨模态层在训练初期用噪声梯度冲垮深层激活。Flamingo-80B 在 16 个多模态基准上仅凭 32-shot 上下文示例便刷新 SOTA（其中 6 个超越全量微调模型），但 **10.2B 可训练参数、侵入式修改 LLM 每一层结构（破坏标准推理框架兼容性）以及完全闭源**，促使学术界寻找不侵入 LLM 内部的前缀桥接方案。

---

## 2. BLIP-2：Q-Former 的 32-Query 信息瓶颈与三套掩码机制

BLIP-2（Li et al., ICML 2023）提出了一个极端克制的问题：**如果把前端 ViT 和后端 LLM 两座大山同时彻底锁死（Frozen），不改 LLM 内部任何一层，能不能只靠前端拼接一段轻量的“视觉软提示（Soft Visual Prompts）”就把模态鸿沟填平？**

难点在于：冻结的 LLM 从未在预训练中见过图像特征，像 Flamingo 那样只靠单一的“看图续写文本”生成损失（Language Modeling Loss），不足以驱使桥接器在冻结 LLM 面前学好细粒度图文对齐。为此，BLIP-2 设计了 **Q-Former（Querying Transformer）** 与**两阶段引导预训练**（以下架构细节与数字核对自 BLIP-2 原文 Section 3.1–3.4 及 Table 1–2）。

### 2.1 Q-Former 内部结构与维度压缩

Q-Former 用 $\text{BERT} _ {\text{base}}$（12 层，隐藏维 $d_q = 768$，12 头）初始化，总参数量仅 **188M**。它内部包含两个**共享全部自注意力层（Self-Attention）**、但各自拥有独立前馈层（FFN）的子模块：

1. **图像 Transformer 分支**：输入是 **32 个可学习查询向量** $\mathbf{Q} \in \mathbb{R}^{32 \times 768}$（作为模型参数随机初始化）。这 32 个 Query 除了在每层通过 Self-Attention 彼此交互外，还**每隔一个 Transformer 块（every other block，共 6 层）**插入一层随机初始化的 **Cross-Attention**，去读取冻结 ViT 倒数第二层的全部图像特征（如 CLIP ViT-L/14 的 `[257, 1024]` 或 EVA-CLIP ViT-g/14 的 `[257, 1408]`）。
2. **文本 Transformer 分支**：接收输入文本 token 序列（长度 $M$，嵌入维度 $768$），既可当编码器也可当自回归解码器，**不设 Cross-Attention**——文本分支完全看不见底层 ViT，它获取视觉信息的唯一途径，是在共享的 Self-Attention 层里向那 32 个 Query“调阅摘要”。

```text
冻结 ViT 倒数第二层特征 V: [B, 257, 1408] (以 ViT-g/14 为例)
                   │ (作为 Key, Value)
                   ▼
32 个可学习 Queries Q_0: [B, 32, 768] ──► [ Self-Attn (与 Text 共享, 受掩码 M 控制) ]
                                                    │
                                                    ▼ (每隔 1 层插入, 共 6 层)
                                         [ Cross-Attn (Q 查 V) ] ──► [ FFN_img ] ──► Z: [B, 32, 768]
                                                    ▲
文本序列 T_0: [B, M, 768] ─────────────► [ Self-Attn (同一套权重) ] ───────────────► [ FFN_txt ]
```

**信息瓶颈算账**：ViT-g/14 输出 $257 \times 1408 = 361,856$ 个浮点数，其中夹杂大量背景纹理、高频光照噪声；Q-Former 强制将其挤压进 $\mathbf{Z} \in \mathbb{R}^{32 \times 768}$（仅 $24,576$ 个浮点数，**压缩比约 $14.7 : 1$**），迫使 32 个 Query 丢弃与语言无关的像素冗余，只浓缩出高频语义摘要。

### 2.2 Stage 1：共享权重的三套自注意力掩码与预训练损失

Stage 1 先不接大语言模型，只把 Q-Former 接在冻结 ViT 后面，在 129M 图文对（COCO、VG、CC3M、CC12M、SBU + 115M LAION-400M 经 CapFilt 清洗）上联合训练 250k 步。在共享的自注意力层中，输入序列是拼接起来的 $[\mathbf{Q}; \mathbf{T}] \in \mathbb{R}^{(32+M) \times 768}$。BLIP-2 通过切换**三套 $(32+M) \times (32+M)$ 自注意力可见性掩码**（`1` 表示允许关注，`0` 表示在 Softmax 前加 $-\infty$ 屏蔽），在同一次前向循环里同时优化三个互补损失（原文 Figure 2）：

```text
自注意力序列排布: 前 32 位为 Queries (Q_1..Q_32)，后 M 位为 Text ([CLS]/[DEC], w_1..w_{M-1})

(1) ITC 单模态掩码 (Uni-modal)       (2) ITM 双向全开掩码 (Bi-directional)   (3) ITG 多模态因果掩码 (Multimodal Causal)
       Queries   Text                       Queries   Text                         Queries    Text
Queries [ 1      0 ]                 Queries [ 1      1 ]                   Queries [ 1       0    ]
Text    [ 0      1 ]                 Text    [ 1      1 ]                   Text    [ 1    下三角 1 ]
(Q 与 T 彻底隔离，防抄答案)           (Q 与 T 全双向融合做细粒度比对)         (Q 禁看 T；T_i 可看全部 Q 及 T_{≤i})
```

三个训练目标的精确数学定义如下：

1. **图文对比损失 $\mathcal{L} _ {\text{ITC}}$（Image-Text Contrastive，配单模态掩码）**
   Query 与 Text 彼此完全屏蔽，各自独立编码。设第 $i$ 张图产出的 32 个查询向量经投影归一化后为 $\lbrace \mathbf{z} _ {i,1}, \dots, \mathbf{z} _ {i,32} \rbrace$，第 $j$ 句文本的 `[CLS]` 输出向量为 $\mathbf{t} _ j$。因为一张图有 32 个局部查询向量而文本只有 1 个全局向量，BLIP-2 取 **32 个 Query 中与文本余弦相似度的最大值**作为整对图文相似度：

   $$s_{\text{ITC}}(i, j) = \max_{k \in \lbrace 1,\dots,32 \rbrace} \left(\mathbf{z} _ {i,k}^{\top} \mathbf{t} _ {j}\right)$$

   随后在批次内代入对称 InfoNCE 损失（同 [Ch08](ch08-clip.md) 公式）：

   $$\mathcal{L} _ {\text{ITC}} = -\frac{1}{2B} \sum_{i=1}^{B} \left( \log \frac{\exp(s_{\text{ITC}}(i,i)/\tau)}{\sum_{j=1}^{B}\exp(s_{\text{ITC}}(i,j)/\tau)} + \log \frac{\exp(s_{\text{ITC}}(i,i)/\tau)}{\sum_{j=1}^{B}\exp(s_{\text{ITC}}(j,i)/\tau)} \right)$$

   若不屏蔽 `Query ↔ Text`，Query 只要直接把文本特征复制过来就能让相似度拿满分，完全不用看图——单模态掩码堵死了这条作弊捷径。

2. **图文匹配损失 $\mathcal{L} _ {\text{ITM}}$（Image-Text Matching，配双向全开掩码）**
   打开全部双向注意力，让 32 个 Query 与每个词做深层细粒度交叉比对（例如核对“穿红衣服的人在左边还是右边”）。取最后一层输出的 32 个多模态查询向量 $\lbrace \tilde{\mathbf{z}} _ 1, \dots, \tilde{\mathbf{z}} _ {32} \rbrace$，**分别送入一个二分类线性头 $\mathbf{W} _ {\text{itm}} \in \mathbb{R}^{768 \times 2}$ 得到 32 个匹配 logit，再对这 32 个 logit 求算术平均**作为最终匹配得分 $\bar{\mathbf{u}} = \frac{1}{32}\sum_{k=1}^{32} \mathbf{W} _ {\text{itm}}^{\top}\tilde{\mathbf{z}} _ k \in \mathbb{R}^2$，用二元交叉熵训练（$y \in \lbrace 0, 1 \rbrace$）：

   $$\mathcal{L} _ {\text{ITM}} = -\mathbb{E} _ {(I, T, y)} \Big[ y \log \text{softmax}(\bar{\mathbf{u}}) _ 1 + (1 - y) \log \text{softmax}(\bar{\mathbf{u}}) _ 0 \Big]$$

   训练时采用**批次内困难负样本挖掘（Hard Negative Mining）**：按 $\mathcal{L} _ {\text{ITC}}$ 算出的相似度矩阵以更高概率抽样那些“表面余弦相似度很高、但实际不配对”的错位图文对喂给 ITM，逼迫模型抠局部差异。

3. **图像条件文本生成损失 $\mathcal{L} _ {\text{ITG}}$（Image-grounded Text Generation，配多模态因果掩码）**
   把文本句首标记换成解码起始符 `[DEC]`，预测后续词序列 $(w_1, \dots, w_M)$。掩码严格禁止 Query 偷看任何文本 token（`Query → Text = 0`），而每个文本位置 $m$ 可以看到**全部 32 个 Query** 以及前缀词 $w_{< m}$。因为文本分支没有连向 ViT 的 Cross-Attention，生成整句话所需的全部视觉信息**必须且只能**由那 32 个 Query 提前搬运过来：

   $$\mathcal{L} _ {\text{ITG}} = -\sum_{m=1}^{M} \log p\big(w_m \mid \mathbf{Z}, w_{< m}\big)$$

Stage 1 总损失即为三者之和：$\mathcal{L} _ {\text{Stage1}} = \mathcal{L} _ {\text{ITC}} + \mathcal{L} _ {\text{ITM}} + \mathcal{L} _ {\text{ITG}}$。

### 2.3 Stage 2：线性映射为软视觉提示，驱动冻结 LLM

Stage 1 结束后，Q-Former 输出的 $\mathbf{Z} \in \mathbb{R}^{32 \times 768}$ 已经浓缩了与语言高度对齐的视觉语义。Stage 2 接入冻结的大语言模型（原文实验了两类架构），仅用一个全连接线性层 $\mathbf{W} _ {\text{FC}} \in \mathbb{R}^{768 \times d_{\text{LLM}}}$ 把维度对齐到 LLM 词向量空间（如 OPT-2.7B 的 $d_{\text{LLM}} = 2560$）：

$$\mathbf{H} _ {v} = \mathbf{Z} \mathbf{W} _ {\text{FC}} \in \mathbb{R}^{32 \times d_{\text{LLM}}}$$

将 $\mathbf{H} _ v$ 直接前置拼接到文本词嵌入之前，在 80k 步预训练中微调 **Q-Former + $\mathbf{W} _ {\text{FC}}$**（ViT 与 LLM 全程冻结）：
- **自回归解码器 LLM（如 OPT 系列）**：给定 `[H_v; 文本嵌入]`，最大化整段描述的标准自回归语言建模似然 $\mathcal{L} _ {\text{LM}} = -\sum_{m=1}^{M} \log p_{\text{LLM}}(w_m \mid \mathbf{H} _ v, w_{< m})$；
- **编码器-解码器 LLM（如 FlanT5 系列）**：采用前缀语言建模（Prefix LM），把文本切分为前缀 $w_{\text{pre}}$ 与后缀 $w_{\text{suf}}$，`[H_v; w_pre]` 喂入 FlanT5 Encoder，由 FlanT5 Decoder 自回归预测 $w_{\text{suf}}$。

**实证战果（原文 Table 1）**：BLIP-2（ViT-g + FlanT5-XXL）仅训练 **188M** 参数（16 张 A100-40G 不到 9 天），在零样本 VQAv2 上拿到 **65.0%**，以 **$54\times$ 更少的可训练参数**击败了闭源巨无霸 Flamingo-80B（10.2B 可训练参数，**56.3%**，绝对领先 $+8.7\%$）。

---

## 3. LLaVA 与 LLaVA-1.5：极简投影 + 视觉指令微调

BLIP-2 很精巧，但很快暴露出三个限制它走向通用对话助手与机器人 VLA 的天花板：
1. **32-token 强瓶颈丢失空间几何**：把 256 或 576 个网格块强压成 32 个无显式二维坐标绑定的全局查询向量，细小物体、密集文字和精确相对位置大量丢失；
2. **冻结 LLM 无法适应全新输出分布**：在多轮遵循复杂指令、特别是**要求 LLM 输出预训练从未见过的机器人离散动作 token**（见 [Ch11](ch11-rt1-rt2.md)/[Ch12](ch12-openvla-vlas-mla.md)）时，锁死 LLM 权重意味着模型根本学不会新的输出语法；
3. **上下文学习欠缺**：BLIP-2 原文 Section 5 明确坦承，由于每条预训练样本只含单对图文且 LLM 冻结，BLIP-2 几乎不具备多图上下文少样本学习能力。

2023 年 4 月，**LLaVA**（*Visual Instruction Tuning*，Liu et al., NeurIPS 2023）彻底推翻了“复杂桥接 + 冻结 LLM”的教条，证明了**“极简线性/MLP 投影保留全量空间 patch + 解冻 LLM 做高质量指令微调”**才是上限更高的主干路线（以下公式、维度与实验表核对自 `papers/llava/paper.md` Section 3–5 及 Table 2, 4, 5, 7, 8）。

### 3.1 完整张量维度变换：从 $224 \times 224$ 像素到自回归序列

以 LLaVA（搭配 **Vicuna-7B**，$d_{\text{LLM}} = 4096$；若搭配 **Vicuna-13B**，则 $d_{\text{LLM}} = 5120$）为例，一张 RGB 图像进入网络后的精确张量形状流转如下：

1. **网格切块与倒数第二层特征提取**：
   输入图像 $\mathbf{X} _ v \in \mathbb{R}^{B \times 3 \times 224 \times 224}$ 送入冻结的 **CLIP ViT-L/14**。因为 patch 边长为 $14$ 像素，空间网格数为：

   $$N_v = \left(\frac{224}{14}\right) \times \left(\frac{224}{14}\right) = 16 \times 16 = 256 \text{ 个视觉 patch}$$

   （注意：$256$ 直接来自 $224/14=16$ 的整除平方，没有任何 padding。）LLaVA **丢弃全局 `[CLS]` token，且取最后一层之前的倒数第二层（before the last Transformer layer）网格特征** $\mathbf{Z} _ v = g(\mathbf{X} _ v) \in \mathbb{R}^{B \times 256 \times 1024}$。原文 Table 8 消融证明：用倒数第二层比用最后一层在 ScienceQA 上高出 $+0.96\%$（$90.92\%$ vs $89.96\%$），原因是 CLIP 最后一层为了迁就全局图文对比过度抽象化，而倒数第二层保留了更丰富的**局部空间细节**。

2. **线性投影对齐词嵌入维度（原文 Eq. 1）**：
   仅用一个可训练矩阵 $\mathbf{W} \in \mathbb{R}^{1024 \times 4096}$（参数量 $1024 \times 4096 = 4,194,304 \approx \mathbf{4.2\text{M}}$；13B 版为 $1024 \times 5120 \approx \mathbf{5.2\text{M}}$）做逐 token 矩阵乘法：

   $$\mathbf{H} _ {v} = \mathbf{Z} _ {v} \mathbf{W} \in \mathbb{R}^{B \times 256 \times 4096}$$

3. **与多轮指令文本序列拼接**：
   将系统提示 $\mathbf{X} _ {\text{sys}}$、投影后的 256 个视觉 token $\mathbf{H} _ v$，以及 $T$ 轮对话中的用户提问 $\mathbf{X} _ {q}^{(t)}$ 与助手回答 $\mathbf{X} _ {a}^{(t)}$（每轮末尾附停止符 `<STOP> = ###`）在序列维拼接为一条长度为 $L$ 的统一嵌入流 $\mathbf{E} \in \mathbb{R}^{B \times L \times 4096}$（首轮随机排列 `[\mathbf{X}_q^{(1)}, \mathbf{H}_v]` 或 `[\mathbf{H}_v, \mathbf{X}_q^{(1)}]`，原文 Eq. 2）。

### 3.2 只算 Assistant 响应区间的掩码自回归交叉熵（原文 Eq. 3 & Table 2）

拼接后的整条序列送入因果自回归 LLM $f_{\phi}$。关键工程细节在于：**损失函数绝不能对整条序列求交叉熵，而只对助手回答区间 $\mathbf{X} _ a$（含每轮结尾的 `<STOP>` token）计算负对数似然**！

设整条序列的目标 token 为 $(x_1, x_2, \dots, x_L)$，定义指示掩码 $m_i = \mathbb{I}(x_i \in \mathbf{X} _ a) \in \lbrace 0, 1 \rbrace$，训练损失为：

$$\mathcal{L} _ {\text{LLaVA}}(\theta) = -\frac{1}{\sum_{i=1}^{L} m_i} \sum_{i=1}^{L} m_i \log p_{\theta}\big(x_i \mid \mathbf{H} _ {v}, \mathbf{X} _ {\text{instruct}, < i}, \mathbf{X} _ {a, < i}\big)$$

- **Stage 1（特征对齐预训练）**：在 CC3M 过滤出的 **595K** 图文对上训练 1 个 epoch（8×A100，batch 128，$\text{lr}=2\times 10^{-3}$，约 4 小时）。冻结 ViT 与 LLM，**只更新 $\theta = \lbrace \mathbf{W} \rbrace$**，相当于为冻结 LLM 训练一个兼容的“视觉词嵌入表”。原文 Table 8 证明，若跳过 Stage 1 直接从随机 $\mathbf{W}$ 微调全模型，ScienceQA 准确率会暴跌 **$-5.11\%$**（$90.92\% \to 85.81\%$）——未对齐的随机矩阵会把噪声梯度倒灌进 LLM 冲毁预训练权重。
- **Stage 2（端到端视觉指令微调）**：在 GPT-4 基于 COCO 人工标注框与多条描述合成的 **158K** 多模态指令数据（58K 多轮对话 + 23K 详细描述 + 77K 复杂推理）上训练 3 个 epoch（8×A100，batch 32，$\text{lr}=2\times 10^{-5}$，约 10 小时）。继续冻结 ViT，**同时更新 $\theta = \lbrace \mathbf{W}, \phi \rbrace$**。

#### 最小序列掩码与显存/FLOPs 算例

看一条单轮样本的真实 token 索引与 PyTorch `labels` 掩码（PyTorch `CrossEntropyLoss` 默认忽略 `label == -100` 的位置）：

```text
位置索引 i :  0..19       20..275        276..287                  288..296
序列内容   : [X_sys(20)] [H_v(256视觉)] [User: "红杯在哪?" (12)]  [Assistant: "在键盘左侧 ###" (9)]
输入嵌入   :  词嵌入表     Z_v @ W        词嵌入表                   词嵌入表
监督标签 y :  -100 (×20)  -100 (×256)    -100 (×12)                [token_288, ..., token_stop] (仅这 9 个计入 Loss!)
```

为什么必须把前 288 个位置的标签全部设为 `-100`？
1. 视觉位置 `20..275` 是连续特征向量，根本没有离散词表 ID 可供预测；
2. 用户提问与系统提示是推理时的已知条件，若强迫模型去预测用户的提问句式，梯度会被模板废话稀释，甚至学会复读问题而非看图作答。

同时对比 **BLIP-2（32 视觉 token）** 与 **LLaVA / LLaVA-1.5（256 / 576 视觉 token）** 在 LLM Prefill 阶段的计算代价：假设用户文本固定为 $24$ 个 token，则单次前向序列总长 $L$ 分别为：
- **BLIP-2**：$L = 32 + 24 = 56$；
- **LLaVA (@224px)**：$L = 256 + 24 = 280$（序列长 $5\times$，自注意力 $\mathcal{O}(L^2)$ 矩阵项数从 $56^2=3,136$ 增至 $280^2=78,400$，膨胀 **$25\times$**）；
- **LLaVA-1.5 (@336px)**：升级为 **CLIP ViT-L/14@336px**（$(336/14)^2 = 24 \times 24 = \mathbf{576}$ 个视觉 token）+ **2 层 GELU MLP**（$1024 \to 4096 \to 4096$，约 21M 参数）+ **665K 混合学术 VQA/OCR/对话数据**。此时 $L = 576 + 24 = 600$，自注意力矩阵项数 $600^2 = 360,000$（相对 BLIP-2 膨胀 **$115\times$**），KV Cache 显存占用同样线性增长 $10.7\times$。

### 3.3 原论文实验对决

在 LLaVA-Bench (In-the-Wild) 野生复杂场景评测（原文 Table 5，以 GPT-4 为裁判打相对分）与 ScienceQA（原文 Table 7）上：
- **开放多模态对话与复杂推理**：LLaVA 总分 **67.3%**（其中复杂推理单项高达 **81.7%**），大幅超越冻结 LLM 的 **BLIP-2（总分 38.1%，复杂推理 52.5%）** 与 **OpenFlamingo（19.1%）**；而在 LLaVA-Bench (COCO) 消融（Table 4）中，去掉 Stage 2 指令微调会使总分从 **85.1%** 崩塌至 **21.5%**。
- **ScienceQA 多模态科学问答**：LLaVA 单独达到 **90.92%**，与纯文本 GPT-4 做仲裁集成达到 **92.53%** SOTA。
- **LLaVA-1.5** 进一步补齐了初代 LLaVA 分辨率低（看不清小字 OCR）和缺少短答 VQA 格式约束的短板，以约 1 天 8×A100 的极低训练成本横扫 12 个主流 VLM 榜单开源第一。

---

## 4. 通向具身 VLA 的架构取舍与失效边界

读懂了 BLIP-2 与 LLaVA 的分歧，就能直接看清后续 [Ch11](ch11-rt1-rt2.md) 与 [Ch12](ch12-openvla-vlas-mla.md) 中机器人大模型的架构选型逻辑：

### 4.1 为什么主流端到端 VLA（OpenVLA、$\pi_0$）全面倒向 LLaVA 路线？

1. **输出动作必须解冻主干**：机器人的末端位姿增量 $(\Delta x, \Delta y, \Delta z, \Delta r, \Delta p, \Delta y, g)$ 不在任何语言模型的预训练语料里。无论是把动作量化成 256 个离散词表 token（OpenVLA），还是接动作专家流匹配头（$\pi_0$），都要求梯度穿透整个 Transformer 主干重新建立“视觉空间位置 → 物理控制量”的映射，BLIP-2 锁死 LLM 的前提在此不成立。
2. **机器人抓取经不起 32-token 全局瓶颈的空间损耗**：机械臂夹爪宽度往往只有 $8\text{ cm}$，抓取成败取决于目标边缘几个 patch 的局部几何。LLaVA 保留 $16\times 16=256$ 个按光栅顺序排列的原始二维网格 patch，让自注意力层能直接读取每个空间格点的局部特征。

### 4.2 真实失效边界与工程代价

把 LLaVA 式 VLM 直接用于机器人感知与控制时，必须正视三大硬伤：

1. **视觉 Token 膨胀拖垮闭环控制频率**：如上节算例所示，单视角 256–576 个视觉 token（若双视角第三人称 + 腕部相机则翻倍至 512–1152 个 token，若再叠历史多帧直接破千）让 7B LLM 的 Prefill 时延高达数十至上百毫秒，导致自回归 VLA 的闭环控制频率通常卡在 **$3\text{--}5\text{ Hz}$**，难以应对高速动态接物或高频力控接触。这也迫使具身领域在特定多帧场景重新引入类似 TokenLearner（RT-1，压至 8 token）或双系统快慢解耦架构。
2. **二维投影缺乏真实物理尺度与三维深度**：单张 RGB 图的 256 个 CLIP patch 不携带绝对度量深度（Metric Depth）。大杯子放得远和小杯子放得近在 2D 画面上投影几乎一致，VLM 极易产生空间距离幻觉——这推动了后续引入深度点云与触觉的 [Ch12](ch12-openvla-vlas-mla.md) MLA 与 [Ch13](ch13-diffusion-policy.md) 3D Diffusion Policy。
3. **语言先验压倒视觉事实（多模态幻觉）**：当 LLM 参数量（7B–13B）远大于视觉编码器（0.3B）时，解码器常顺着高频语言统计惯性“脑补”画面中不存在的物体（例如看到厨房灶台就回答“锅铲在架子上”，哪怕架子是空的）。在机器人上，一次物体存在性幻觉就会触发空抓或碰撞。

在让 VLM 亲自下场直接输出电机动作之前，研究者最先走通的是一条更稳妥的模块化路径：**不改动底层控制器，只把 LLM/VLM 当作高层任务规划器，输出技能序列或 Python 控制代码**。下一章我们精读这条路线上的三篇代表作：SayCan、Code-as-Policies 与 Inner Monologue。

---

> 前置章节：[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](ch08-clip.md)
> 后续章节：[Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue](ch10-planning.md)
> [返回目录](README.md)

<!-- papers: clip, blip-2, llava, llava-1-5, flamingo, siglip, internvl, qwen-vl, llava-onevision, llava-next-interleave, openvla -->
