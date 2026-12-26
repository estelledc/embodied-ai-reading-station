---
title: 'FILIP: Fine-grained Interactive Language-Image Pre-Training'
slug: filip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2111.07783'
venue: ICLR
year: 2022
era: classic
num: 130
generated_at: 2026-07-01T00:00:00.000Z
---

# FILIP: Fine-grained Interactive Language-Image Pre-Training

## 核心贡献（TL;DR）

FILIP 针对 [CLIP](/papers/clip/)“整张图压成一个全局向量、整句话压成一个全局向量”导致局部细节与空间定位丢失的问题，借鉴文本检索 ColBERT 的思想，提出了**跨模态延迟交互（Cross-modal Late Interaction）**：保留双塔各自独立编码、特征可离线预存的高效结构，仅将最后一步的全局点积替换为**图像块（patch）与文本词（word token）之间的逐 token 最大相似度均值**。

- **兼顾细粒度对齐与双塔检索速度**：不引入笨重的早期跨模态交叉注意力层，视觉与文本编码器依然完全解耦，却迫使模型在预训练阶段建立“哪个局部图像 patch 对应哪个具体单词”的显式语义对齐。
- **两项跨模态适配修正与三项通信瘦身**：剔除文本填充符（padding token）并把求和聚合改为按有效长度求平均，消除长短句尺度失衡；配合 256 维低维投影、FP16 通信与 Top-25% 高响应 token 筛选，让大规模 token 级对比学习可在百卡集群上收敛。
- **更少数据全面反超 CLIP 与 ALIGN**：在约 3.4 亿图文对（少于 CLIP 的 4 亿与 ALIGN 的 18 亿）上训练，`FILIP-large` 在 ImageNet 零样本分类达 **77.1%**（12 数据集平均高出同规模 CLIP **+3.0%**），在 MS-COCO 零样本图搜文 R@1 达 **61.3%**（超 ALIGN **+2.7%**）。

---

## 场景与核心痛点

跨模态图文预训练在架构设计上长期面临“**局部细粒度 vs 推理可扩展性**”的尖锐权衡：

1. **全局双塔对比（如 [CLIP](/papers/clip/)、ALIGN）检索极快但丢局部细节**：图像编码器把 $n _ 1$ 个空间块池化为单个全局向量 $\mathbf{u} \in \mathbb{R}^{d}$，文本编码器取 `[EOS]` 得到单个全局向量 $\mathbf{v} \in \mathbb{R}^{d}$。这种压缩把背景、主体和次要局部特征混为一谈——当需要靠机翼发动机布局区分近似飞机型号（FGVC Aircraft）、靠花瓣纹理区分花卉（Flowers102），或者定位描述句中某个名词落在画面哪个角落时，全局池化信息严重不足。
2. **早期融合单塔/交叉注意力（如 UNITER、ViLT、ALBEF 精排头）有细节但推理算不动**：把图像 patch 与文本 token 拼在一起送入深层自注意力或交叉注意力层，虽然能建立精细对应，但图像特征与文本特征在网络内部深度耦合，**无法离线预存单侧特征**。面对百万张候选图库做一次文本检索，单塔模型必须在线跑一百万次完整的跨模态 Transformer 前向传播，延迟高出双塔内积数个数量级；而早期依赖 Faster R-CNN 预提候选框（ROI）的方案更受限于固定检测类别表，彻底丧失开放词表零样本能力。

FILIP 的核心追问是：**能否完全不动双塔独立编码的骨架，只在最后计算相似度的那一步引入 patch-to-word 交互，从而同时拿到细粒度局部对齐和离线特征索引能力？**

---

## 方法拆解

### 1. 双塔编码与跨模态延迟交互数据流

设输入图像为 $x _ i \in \mathbb{R}^{3 \times 224 \times 224}$，配对文本为 $y _ j$。双塔各自独立前向，但**不再丢弃非 `[CLS]` / `[EOS]` 的中间空间与词序列特征**：

```text
图像 x_i (3 × 224 × 224)
 └── ViT 视觉塔 (FILIP-base: ViT-B/32 → n_1 = 1+7×7 = 50 token;
                 FILIP-large: ViT-L/14 → n_1 = 1+16×16 = 257 token)
       └── 逐 token 线性投影至 d = 256 维 + L2 归一化
             ──► 视觉 token 序列 F_i = {f_{i,1}, ..., f_{i,n_1}} ∈ R^{n_1 × 256}

文本 y_j (BPE 词表 49408, 最大长度 77, 其中非补白有效 token 数为 n_2^{(j)})
 └── 12 层 Transformer 文本塔
       └── 剔除所有 [PAD] 位置 + 逐 token 线性投影至 d = 256 维 + L2 归一化
             ──► 有效文本 token 序列 G_j = {g_{j,1}, ..., g_{j,n_2^{(j)}}} ∈ R^{n_2^{(j)} × 256}

跨模态延迟交互 (Late Interaction: 仅发生在编码完成后的余弦相似度矩阵 M^{(i,j)} = F_i G_j^T ∈ R^{n_1 × n_2^{(j)}})
 ├── 图→文相似度 s^{I2T}(x_i, y_j): 每行取最大值 (每个图像 patch 找最匹配的一个词)，再对 n_1 个 patch 求均值
 └── 文→图相似度 s^{T2I}(x_i, y_j): 每列取最大值 (每个有效词找最匹配的一个图像 patch)，再对 n_2^{(j)} 个词求均值
```

### 2. 逐 Token 最大相似度（Token-wise Maximum Similarity）公式

对第 $i$ 张图像的 $n _ 1$ 个归一化视觉 token $\lbrace \mathbf{f} _ {i,k} \rbrace _ {k=1}^{n _ 1}$（满足 $\lVert \mathbf{f} _ {i,k} \rVert _ {2} = 1$）与第 $j$ 段文本剔除补白后的 $n _ 2^{(j)}$ 个归一化词 token $\lbrace \mathbf{g} _ {j,r} \rbrace _ {r=1}^{n _ 2^{(j)}}$（满足 $\lVert \mathbf{g} _ {j,r} \rVert _ {2} = 1$），首先明确**两个方向的细粒度相似度不再对称**（论文 Section 3.1）：

- **图像到文本（Image-to-Text）细粒度相似度**：对第 $k$ 个图像块，在整句所有有效单词里挑出余弦相似度最高的那一个词 $m^{\text{I2T}} _ {k} = \arg\max _ {1 \le r \le n _ 2^{(j)}} \mathbf{f} _ {i,k}^{\top} \mathbf{g} _ {j,r}$，然后对全图 $n _ 1$ 个块取算术平均：

  $$s^{\text{I2T}}(x _ i, y _ j) = \frac{1}{n _ 1} \sum _ {k=1}^{n _ 1} \max _ {1 \le r \le n _ 2^{(j)}} \left( \mathbf{f} _ {i,k}^{\top} \mathbf{g} _ {j,r} \right)$$

- **文本到图像（Text-to-Image）细粒度相似度**：对第 $r$ 个有效单词，在全图 $n _ 1$ 个空间块里挑出最匹配的那一块区域 $m^{\text{T2I}} _ {r} = \arg\max _ {1 \le k \le n _ 1} \mathbf{f} _ {i,k}^{\top} \mathbf{g} _ {j,r}$，然后对全部 $n _ 2^{(j)}$ 个有效单词取算术平均：

  $$s^{\text{T2I}}(x _ i, y _ j) = \frac{1}{n _ 2^{(j)}} \sum _ {r=1}^{n _ 2^{(j)}} \max _ {1 \le k \le n _ 1} \left( \mathbf{f} _ {i,k}^{\top} \mathbf{g} _ {j,r} \right)$$

一般来说 $s^{\text{I2T}}(x _ i, y _ j) \neq s^{\text{T2I}}(x _ i, y _ j)$。将这两个方向性相似度分别代入批大小为 $B$、可学习温度为 $\tau$ 的双向对比交叉熵损失，得到总预训练目标：

$$\mathcal{L} ^{\text{I2T}} _ {i} = -\log \frac{\exp\big(s^{\text{I2T}}(x _ i, y _ i) / \tau\big)}{\sum _ {j=1}^{B} \exp\big(s^{\text{I2T}}(x _ i, y _ j) / \tau\big)}, \qquad \mathcal{L} ^{\text{T2I}} _ {i} = -\log \frac{\exp\big(s^{\text{T2I}}(x _ i, y _ i) / \tau\big)}{\sum _ {j=1}^{B} \exp\big(s^{\text{T2I}}(x _ j, y _ i) / \tau\big)}$$

$$\mathcal{L} _ {\text{FILIP}} = \frac{1}{2B} \sum _ {i=1}^{B} \left( \mathcal{L} ^{\text{I2T}} _ {i} + \mathcal{L} ^{\text{T2I}} _ {i} \right)$$

这里对比原版文本检索 ColBERT 有两处不可或缺的跨模态修正：
1. **严格剔除 `[PAD]` 补白 token**：纯文本检索中常用 `[PAD]` 做查询扩充（query augmentation），但在图文对比里，若保留补白位，大量背景图像块会学会与无语义的 `[PAD]` 建立虚假高内积，污染实体词与前景区域的对齐。
2. **用均值（$\frac{1}{n _ 2^{(j)}} \sum$）替代求和（$\sum$）**：不同配文的有效长度 $n _ 2^{(j)}$ 从 4 个词到 60 个词不等；若直接求和，长句天然在对比分母中获得数倍的 logit 尺度偏移，导致带温度 $\tau$ 的 Softmax 梯度失稳。

#### 最小可跟算例：为什么取 $\max$ 而不是所有块-词对取平均？为什么必须删 `[PAD]`？

假设一张简化图像切成 $n _ 1 = 3$ 个块：`[块1: 背景草地, 块2: 左下橘猫, 块3: 右上飞盘]`；配对短句含 $n _ 2 = 2$ 个有效词 `["橘猫", "飞盘"]` 外加 1 个补齐长度的 `"[PAD]"`。设归一化点积表为：

| 图像块 \ 文本 Token | `"橘猫"` ($r=1$) | `"飞盘"` ($r=2$) | `"[PAD]"`（若未剔除） |
| :--- | :---: | :---: | :---: |
| **块 1（背景草地）** | $0.10$ | $0.08$ | $0.45$（虚假背景吸附） |
| **块 2（左下橘猫）** | **$0.92$** | $0.14$ | $0.10$ |
| **块 3（右上飞盘）** | $0.12$ | **$0.88$** | $0.10$ |

我们逐一核对三种聚合行为：
1. **FILIP 正确做法（剔除 `[PAD]` + 逐行/逐列取 $\max$ 再平均）**：
   - 图→文：三个图像块各自的最佳匹配词得分为 $\max(0.10, 0.08) = 0.10$、$\max(0.92, 0.14) = 0.92$、$\max(0.12, 0.88) = 0.88$，平均得 $s^{\text{I2T}} = \frac{0.10 + 0.92 + 0.88}{3} \approx \mathbf{0.633}$；
   - 文→图：两个有效词各自锁定对应前景块 $\max(0.10, 0.92, 0.12) = 0.92$、$\max(0.08, 0.14, 0.88) = 0.88$，完全不受草地背景拖累，平均得 $s^{\text{T2I}} = \frac{0.92 + 0.88}{2} = \mathbf{0.900}$。
2. **若对全部 $3 \times 2 = 6$ 对求全平均**：得分为 $\frac{0.10 + 0.08 + 0.92 + 0.14 + 0.12 + 0.88}{6} \approx \mathbf{0.373}$——因为“橘猫块”本来就不该跟“飞盘”这个词相似，非对应的交叉项把真实匹配信号稀释了一半以上。
3. **若忘记剔除 `[PAD]`**：块 1（草地）在行方向取 $\max(0.10, 0.08, 0.45) = 0.45$，反向传播会继续奖励“所有背景块都去对齐 `[PAD]`”的捷径，同时在文→图方向把 `0.45` 混入分母拉低 $s^{\text{T2I}} = \frac{0.92 + 0.88 + 0.45}{3} = 0.750$。

### 3. 大批量分布式训练瘦身三招与 Token 级提示集成（Section 3.2–3.3）

保存全部 token 特征做跨节点 `all-gather` 会使通信量比全局 CLIP 暴增 $n _ 1$ 倍（`ViT-L/14` 下 $n _ 1 = 257$）。作者用三项工程手段将通信与显存压回可训区间：
1. **投影维度压至 $d = 256$**（而非 CLIP 的 512 或 768）；
2. **跨节点通信前将特征张量由 FP32 转为 FP16**；
3. **Top-25% Token 稀疏通信**：跨机器同步特征前，每张图（或每句文本）仅挑选与本机配对样本最大相似度得分排在前 **25%** 的高信息量 token（例如 $257 \times 25\\% \approx 64$ 个前景块）参与跨节点负样本对比，将跨机带宽与显存立砍 $75\\%$。

此外，在零样本分类做多模板集成（Prompt Ensembling）时，由于每个模板展开的 token 序列长度不同，不能像 CLIP 那样把多个模板压成一个平均权重向量，FILIP 改为**对同一类别的 $M$ 个模板分别算 token 级最大相似度后再对相似度分数求平均**，并发现追加指代后缀（如 `"A photo of a {label}. I like it."`）能让指代词 `"it"` 也辅助对齐目标物体区域。

---

## 关键实验与消融

FILIP 构建了经图文尺寸、语言与重复度过滤的 **FILIP300M**（3 亿对），合并公开的 CC3M、CC12M 与 YFCC100M 清洗子集共约 **3.4 亿对**图文（规模小于 CLIP 的 4 亿对与 ALIGN 的 18 亿对）。`FILIP-base`（ViT-B/32）在 128 卡上训约 9 天，`FILIP-large`（ViT-L/14）在 192 卡上训约 24 天。

### 1. 12 个下游数据集零样本图像分类对比（论文 Table 1）

| 模型 | 视觉主干 | 预训练数据量 | ImageNet 0-shot | Flowers102（细粒度花卉） | 12 数据集平均 Top-1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| CLIP-ViT-B/32 | ViT-B/32 | 400M | 63.2% | 66.7% | 65.3% |
| **FILIP-base** | **ViT-B/32** | **~340M** | **68.8%** (+5.6%) | — | **70.9%** (**+5.6%**) |
| CLIP-ViT-L/14 | ViT-L/14 | 400M | 75.3% | 78.7% | 75.3% |
| **FILIP-large** | **ViT-L/14** | **~340M** | **77.1%** (+1.8%) | **90.1%** (+11.4%) | **78.3%** (**+3.0%**) |

收益分布极有说服力：在区分猫和卡车这类粗粒度任务上全局特征已够用；但在**必须靠局部细节分辨近似类别的细粒度任务**上——如 `Flowers102`（+11.4 个百分点）以及 `FGVC Aircraft`（飞机型号识别，两个规模的 FILIP 平均比同级 CLIP 提升约 30% 量级）——patch-to-word 对齐展现出压倒性优势。

### 2. 零样本与微调图文检索（论文 Table 2 及跨篇基准核对）

| 模型 | 预训练数据 | Flickr30K 0-shot I→T / T→I R@1 | MS-COCO 0-shot I→T / T→I R@1 | MS-COCO 微调 I→T / T→I R@1 |
| :--- | :---: | :---: | :---: | :---: |
| CLIP (ViT-L/14) | 400M | 88.0% / 68.7% | 58.4% / 37.8% | — |
| ALIGN (EfficientNet-L2) | 1800M | 88.6% / **75.7%** | 58.6% / 45.6% | 77.0% / 59.9% |
| **FILIP-large (ViT-L/14)** | **~340M** | **89.8%** / 75.0% | **61.3%** / **45.9%** | **78.9%** / **61.2%** |

在零样本 MS-COCO 5K 测试集上，`FILIP-large` 仅用不到 $1/5$ 的数据量就在图搜文 R@1 上超过 18 亿数据训练的 ALIGN **2.7 个百分点**。同时论文可视化了词 token 与 $16 \times 16$ 视觉网格之间的相似度热力图：无需任何边界框监督，查询词自动高亮锁定在目标物体的局部像素块上，涌现出零样本空间定位能力。

---

## 失效边界与工程代价

1. **向量库离线存储与在线匹配开销暴涨百倍**：虽然 FILIP 保住了双塔“无须在线重跑骨干网络”的特性，但离线索引的不再是每张图 $1$ 个向量，而是**全部 $n _ 1$ 个空间 token 向量**。算一笔硬账：`CLIP ViT-L/14`（768 维 FP16）每张图仅存 $1 \times 768 \times 2\text{ B} = \mathbf{1.5\text{ KB}}$；而 `FILIP-large`（257 个 token $\times$ 256 维 FP16）每张图需存 $257 \times 256 \times 2\text{ B} \approx \mathbf{131.6\text{ KB}}$（体积膨胀 **$87\times$**，一亿张图索引从 150 GB 涨到 13 TB），且每次在线打分要算 $257 \times n _ 2$ 矩阵乘法与 $\max$ 规约，无法直接套用标准单向量内积近似最近邻（ANN）索引（需借用 ColBERT 风格的倒排多向量量化索引如 PLAID）。
2. **“词袋级局部匹配”仍缺乏句法关系与空间拓扑推理**：逐 token 最大相似度只检查“句子里的每个词能否在图里找到某一块像它的 patch”，并不约束**块与块之间的几何方位是否符合句子的主谓宾语序**。对于具身操作指令 `"把红碗放进蓝盘子里"` 与反例画面 `"蓝碗在红盘子里"`，`"红"`、`"蓝"`、`"碗"`、`"盘子"` 四个词都能在画面里找到高相似度的局部 patch，导致 $s^{\text{T2I}}$ 依然给出虚高匹配分。要真正解开属性绑定与关系推理，仍需后续引入深层交叉注意力或 LLM 解码器。
3. **判别式双塔无法直接生成坐标或动作序列**：FILIP 的零样本定位只是 $16 \times 16$ 粗网格上的热力响应（对应原图 $14 \times 14$ 像素大块），无法直接回归精确边界框或输出多步自然语言规划，也不能像生成式模型那样直接续写机器人动作 token。

---

## 技术谱系与导读关联

- **思想源头与直接基线**：将纯文本信息检索中 ColBERT（Khattab & Zaharia, SIGIR 2020）的 Late Interaction 机制成功改造并扩展到 [CLIP](/papers/clip/) 规模的跨模态图文对比预训练。
- **平行演进对比**：
  - 在 CLIP 改良谱系中，[SigLIP](/papers/siglip/) 优化全局对比损失的分布式与小批量效率，[EVA-CLIP](/papers/eva-clip/) 优化初始化与训练吞吐，[Long-CLIP](/papers/long-clip/) 突破 77 token 短文本限制，而 FILIP 专攻**对齐空间粒度**。
  - 在桥接多模态大模型时，[BLIP-2](/papers/blip-2/) 的 Q-Former 在第一阶段计算 ITC 对比损失时（32 个视觉 Query 向量分别与文本 `[CLS]` 算余弦相似度后**取最大值**，见 BLIP-2 Section 3.2），直接复用了与 FILIP 一脉相承的“多向量取最大相似度”思想！
- **具身与开放词表感知辐射**：FILIP 证明了自然语言对比信号足以涌现局部 patch-word 对应，这一思路直接启发了开放词表语义分割（GroupViT、OpenSeg）、开放词表目标检测（RegionCLIP、GLIP）以及机器人工作空间中的零样本语义显著性图构建。
- **导读位置**：对应本站导读 **[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](../guide/ch08-clip.md)** 的细粒度对齐支线，并为理解 **[Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 中为何视觉桥接模块要保留多个局部视觉 token（而非只喂一个 `[CLS]`）提供了直接实验依据。

---

## 原文信息

- **论文标题**：FILIP: Fine-grained Interactive Language-Image Pre-Training
- **作者**：Lewei Yao, Runhui Huang, Lu Hou, Guansong Lu, Minzhe Niu, Hang Xu, Xiaodan Liang, Zhenguo Li, Xin Jiang, Chunjing Xu（华为诺亚方舟实验室 & 中山大学 & 香港科技大学）
- **发表会议**：ICLR 2022
- **论文链接**：[arXiv:2111.07783](https://arxiv.org/abs/2111.07783)

```bibtex
@inproceedings{yao2022filip,
  title     = {{FILIP}: Fine-grained Interactive Language-Image Pre-Training},
  author    = {Yao, Lewei and Huang, Runhui and Hou, Lu and Lu, Guansong and Niu, Minzhe and Xu, Hang and Liang, Xiaodan and Li, Zhenguo and Jiang, Xin and Xu, Chunjing},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  url       = {https://arxiv.org/abs/2111.07783}
}
```
