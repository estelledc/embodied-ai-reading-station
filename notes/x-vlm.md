---
title: 'X-VLM: Multi-Grained Vision Language Pre-Training'
slug: x-vlm
topic: multimodal
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2111.08276'
venue: ICML
year: 2022
era: classic
num: 70
generated_at: 2026-07-01T00:00:00.000Z
---

# X-VLM: Multi-Grained Vision Language Pre-Training

## 一句话总结（TL;DR）

X-VLM 在不依赖任何外部目标检测器（如 Faster R-CNN）的前提下，利用单一视觉 Transformer 提取的补丁（patch）序列按标注框动态聚出**整图、区域、物体**多粒度视觉概念，并在统一跨模态融合器上联合优化**边界框回归（$\text{GIoU} + \ell _ {1}$）、图文对比（ITC）、图文匹配（ITM）与掩码语言建模（MLM）**四项损失，解决了粗粒度双塔模型不懂局部指代、检测器模型推理笨重且类别封闭的两难。

---

## 场景与核心痛点

在桌面机器人抓取或开放场景视觉问答中，语言指令往往指向画面局部的细粒度空间关系，例如“拿起笔记本电脑左边那个带柄的红色马克杯”。视觉-语言预训练模型（VLP）不仅要看懂整张图在干什么，还必须把短语（`带柄的红色马克杯`、`笔记本电脑左边`）精确锚定到像素坐标框上。

在 X-VLM 之前，主流视觉-语言架构卡在两条路线的结构性缺陷里：

1. **外挂目标检测器路线（ViLBERT / UNITER / VinVL）**：先用预训练并冻结的 Faster R-CNN 从图像中抽出 $36\text{–}100$ 个候选区域特征，再送入跨模态 Transformer。这条路有三个硬伤：第一，Faster R-CNN 受限于 Visual Genome 的 $1600$ 个封闭类别词表，遇到未见过的工业零件或异形日用品直接漏检；第二，视觉主干与跨模态模块割裂，梯度传不回像素特征层；第三，推理时跑一遍 Faster R-CNN 就要耗掉数十至上百毫秒，拖垮实时系统。
2. **无检测器整图对齐路线（[CLIP](/papers/clip/) / ViLT / ALBEF）**：直接把整张图切成 $16 \times 16$ 补丁喂给 ViT，用整图 `[CLS]` 向量和整句文本 `[CLS]` 向量做对比学习或融合。虽然甩掉了检测器、能吃十亿级网页图文对，但**全程没有任何监督信号告诉模型“哪几个补丁对应句子里的哪个名词短语”**。一旦下游评测切到指代消解与视觉定位（Visual Grounding，如 RefCOCO+）或涉及局部属性计数的 VQA，整图池化特征就会丢失空间方位。

核心矛盾非常清晰：**既要在推理阶段彻底扔掉外部检测器、保持纯 ViT 端到端前向，又要把“物体-单词”“区域-短语”“整图-整句”三级空间对齐直接刻进同一个视觉编码器的补丁表征里**。

---

## 方法拆解

### 1. 多粒度视觉概念动态切片与统一架构

X-VLM 沿用前作 ALBEF 的“视觉编码器 + 文本编码器 + 跨模态融合编码器”三模块骨架，但彻底重写了视觉特征的组织方式：训练数据不再只是 $(I, T)$ 整图配对，而是把一张图拆成多粒度视觉概念集合 $(I, \lbrace (\mathbf{b} _ {0}, T _ {0}), (\mathbf{b} _ {1}, T _ {1}), \dots, (\mathbf{b} _ {K}, T _ {K}) \rbrace)$，其中 $\mathbf{b} _ {0} = (0.5, 0.5, 1.0, 1.0)$ 代表整张图像，其余 $\mathbf{b} _ {k} = (c _ {x}, c _ {y}, w, h) \in [0, 1] ^ {4}$ 为数据集自带的物体框（如 COCO、Objects365）或区域框（如 Visual Genome 的区域短语框）。

- **输入张量**：RGB 图像 $I \in \mathbb{R} ^ {H \times W \times 3}$（预训练分辨率 $224 \times 224$，微调分辨率 $384 \times 384$）；对应不同粒度的文本描述 $T _ {k}$（单词标签、区域描述短语或整图长句，序列长度 $L _ {k}$）。
- **视觉补丁提取**：视觉主干（论文默认采用 Swin-B，12 层，特征维 $d _ {v} = 1024$，也可换 ViT-B $d _ {v} = 768$）将整图一次性编码为网格补丁特征序列 $V(I) = \lbrace \mathbf{v} _ {\text{cls}}, \mathbf{v} _ {1}, \dots, \mathbf{v} _ {N} \rbrace$（在 $224 \times 224$ 输入、下采样步长 $32$ 或补丁粒度 $16$ 下，$N = 49$ 或 $196$）。
- **框内补丁子集聚合（无需重复过视觉主干）**：对于图中的任意区域或物体框 $\mathbf{b} _ {k}$，X-VLM **不裁剪原图重跑编码器**，而是直接从已算好的全图补丁网格 $\lbrace \mathbf{v} _ {1}, \dots, \mathbf{v} _ {N} \rbrace$ 中抽出空间上与 $\mathbf{b} _ {k}$ 重叠的 $N _ {k}$ 个补丁（$N _ {k} \le N$），取其平均值初始化该概念的专属汇总词元 $\mathbf{v} _ {\text{cls}} ^ {(k)} = \frac{1}{N _ {k}} \sum _ {i \in \mathcal{S}(\mathbf{b} _ {k})} \mathbf{v} _ {i}$，拼成概念特征序列 $V(\mathbf{b} _ {k}) = \lbrace \mathbf{v} _ {\text{cls}} ^ {(k)}, \lbrace \mathbf{v} _ {i} \rbrace _ {i \in \mathcal{S}(\mathbf{b} _ {k})} \rbrace \in \mathbb{R} ^ {(N _ {k} + 1) \times d}$。
- **文本编码与跨模态交叉注意力**：文本编码器取 BERT-base 前 $6$ 层（隐藏维 $d = 768$），将 $T _ {k}$ 编码为 $\lbrace \mathbf{t} _ {\text{cls}} ^ {(k)}, \mathbf{t} _ {1} ^ {(k)}, \dots, \mathbf{t} _ {L _ {k}} ^ {(k)} \rbrace \in \mathbb{R} ^ {(L _ {k} + 1) \times 768}$；跨模态融合编码器取 BERT-base 后 $6$ 层，在每层自注意力后插入交叉注意力（Text 为 Query，视觉概念序列 $V(\mathbf{b} _ {k})$ 或全图序列 $V(I)$ 为 Key/Value），输出融合表征 $\lbrace \mathbf{x} _ {\text{cls}} ^ {(k)}, \mathbf{x} _ {1} ^ {(k)}, \dots, \mathbf{x} _ {L _ {k}} ^ {(k)} \rbrace \in \mathbb{R} ^ {(L _ {k} + 1) \times 768}$。

```text
RGB 图像 I [224×224×3]
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ 共享视觉主干 Swin-B / ViT-B（仅前向计算 1 次）              │
│ 输出全图 patch 网格特征 {v_1, ..., v_N} ∈ R^{N × d_v}     │
└──────┬─────────────────────────┬─────────────────────────┘
       │ 全部 N 个 patch          │ 按框 b_k 索引重叠子集 S(b_k)
       ▼                         ▼
  整图序列 V(I)             区域/物体序列 V(b_k) ∈ R^{(N_k+1)×d}
  (配整句 Caption T_0)       (配区域短语 / 物体词 T_k)
       │                         │
       ├───────────┬─────────────┤  ◄── BERT 前 6 层编码文本 T_k → {t_cls, t_1..L}
       ▼           ▼             ▼
  [多粒度 ITC]  [跨模态融合器：BERT 后 6 层 Cross-Attention]
 (双塔余弦对比)     │             │                  │
                   ▼             ▼                  ▼
             [多粒度 ITM]   [多粒度 MLM]     [BBox 回归头 MLP]
            (难负样本二分类) (25% 掩码预测)  (全图 V(I)+T_k → b_hat)
```

### 2. 四项多粒度联合损失与数学形式

同一套编码器参数在所有粒度概念 $k \in \lbrace 0, 1, \dots, K \rbrace$ 上共享四类监督信号：

**（1）边界框定位回归损失（$\mathcal{L} _ {\text{bbox}}$）——把文本短语钉回全图坐标**

注意这里的关键接口切换：做框预测时，跨模态融合器吃进去的是**全图视觉序列 $V(I)$** 与**局部概念文本 $T _ {k}$**（$k \ge 1$），因为如果喂 $V(\mathbf{b} _ {k})$ 就相当于提前泄题了。融合器输出的全局交互词元 $\mathbf{x} _ {\text{cls}} ^ {(k)} \in \mathbb{R} ^ {768}$ 经过三层 MLP 与 Sigmoid 激活，回归归一化框坐标 $\hat{\mathbf{b}} _ {k} = \sigma(\text{MLP}(\mathbf{x} _ {\text{cls}} ^ {(k)})) = (\hat{c} _ {x}, \hat{c} _ {y}, \hat{w}, \hat{h}) \in [0, 1] ^ {4}$。损失由 $\ell _ {1}$ 坐标误差与广义交并比（GIoU）损失相加组成：

$$\mathcal{L} _ {\text{bbox}} ^ {(k)} = \mathcal{L} _ {\text{GIoU}}(\mathbf{b} _ {k}, \hat{\mathbf{b}} _ {k}) + \lVert \mathbf{b} _ {k} - \hat{\mathbf{b}} _ {k} \rVert _ {1}$$

设真实框矩形区域为 $A$，预测框矩形区域为 $B$，$C$ 为同时包住 $A$ 与 $B$ 的最小外接轴对齐矩形，则 GIoU 与对应损失定义为：

$$\text{GIoU}(A, B) = \frac{\lvert A \cap B \rvert}{\lvert A \cup B \rvert} - \frac{\lvert C \setminus (A \cup B) \rvert}{\lvert C \rvert}, \quad \mathcal{L} _ {\text{GIoU}}(A, B) = 1 - \text{GIoU}(A, B)$$

**（2）多粒度图文对比损失（$\mathcal{L} _ {\text{itc}}$）**

不管当前样本是整图、区域还是单个物体，都把其视觉汇总向量 $\mathbf{v} _ {\text{cls}} ^ {(k)}$ 与文本汇总向量 $\mathbf{t} _ {\text{cls}} ^ {(k)}$ 通过线性层 $g _ {v}, g _ {t}$ 投射到 $256$ 维对比空间并做 $\ell _ {2}$ 归一化，得到单位向量 $\mathbf{z} _ {v} = g _ {v}(\mathbf{v} _ {\text{cls}} ^ {(k)})$ 与 $\mathbf{z} _ {t} = g _ {t}(\mathbf{t} _ {\text{cls}} ^ {(k)})$。在容量为 $M$ 的批次/动量队列上计算可学习温度 $\tau$ 缩放的对称交叉熵：

$$\mathcal{L} _ {\text{itc}} ^ {(k)} = - \frac{1}{2} \left( \log \frac{\exp(\mathbf{z} _ {v} ^ {\top} \mathbf{z} _ {t} / \tau)}{\sum _ {j = 1} ^ {M} \exp(\mathbf{z} _ {v} ^ {\top} \mathbf{z} _ {t, j} / \tau)} + \log \frac{\exp(\mathbf{z} _ {t} ^ {\top} \mathbf{z} _ {v} / \tau)}{\sum _ {j = 1} ^ {M} \exp(\mathbf{z} _ {t} ^ {\top} \mathbf{z} _ {v, j} / \tau)} \right)$$

**（3）难负样本图文匹配（$\mathcal{L} _ {\text{itm}}$）与掩码语言建模（$\mathcal{L} _ {\text{mlm}}$）**

ITM 利用当前 batch 内 $\mathcal{L} _ {\text{itc}}$ 算出的余弦相似度分布按概率采样高相似度的错配负样本（如把“穿红衣的人”区域配给“穿蓝衣的人”短语），送入跨模态融合器后用二分类头预测匹配概率 $p ^ {\text{itm}}(V, T)$，优化二元交叉熵 $\mathcal{L} _ {\text{itm}}$。MLM 则以 $25\%$ 的比例随机遮盖概念文本 $T _ {k}$ 中的子词（高于 BERT 原版的 $15\%$，防止短区域短语仅靠语言共现猜词），迫使融合器必须读取对应框内补丁 $V(\mathbf{b} _ {k})$ 才能还原被遮词元 $\mathcal{L} _ {\text{mlm}}$。

单张图像包含 $1$ 个整图概念与 $K$ 个局部框概念时的总训练目标为：

$$\mathcal{L} _ {\text{total}} = \frac{1}{K + 1} \sum _ {k = 0} ^ {K} \left( \mathbb{I}[k \ge 1] \cdot \mathcal{L} _ {\text{bbox}} ^ {(k)} + \mathcal{L} _ {\text{itc}} ^ {(k)} + \mathcal{L} _ {\text{itm}} ^ {(k)} + \mathcal{L} _ {\text{mlm}} ^ {(k)} \right)$$

### 3. 最小手算算例：为什么非重叠框必须靠 GIoU 才能拉回正轨

假设桌面上真实“红杯子”在归一化图像坐标系 $[0, 1] ^ {2}$ 中的左上-右下角点为 $A = [0.1, 0.1, 0.3, 0.3]$，即中心宽高的四元组为 $\mathbf{b} = (0.2, 0.2, 0.2, 0.2)$，面积 $\lvert A \rvert = 0.2 \times 0.2 = 0.04$。

训练初期，MLP 回归头把框猜到了右下角 $B = [0.6, 0.6, 0.8, 0.8]$，对应 $\hat{\mathbf{b}} = (0.7, 0.7, 0.2, 0.2)$，面积 $\lvert B \rvert = 0.04$：

1. **普通 IoU 完全失灵**：两框毫无交集，$\lvert A \cap B \rvert = 0$，并集 $\lvert A \cup B \rvert = 0.04 + 0.04 - 0 = 0.08$，因此 $\text{IoU} = 0$。即便预测框往目标靠近到 $[0.4, 0.4, 0.6, 0.6]$，$\text{IoU}$ 依然恒等于 $0$，单靠 $1 - \text{IoU}$ 梯度严格为零。
2. **计算最小外接矩形 $C$ 与 GIoU**：包住 $A$ 和 $B$ 的最小矩形为 $C = [\min(0.1, 0.6), \min(0.1, 0.6), \max(0.3, 0.8), \max(0.3, 0.8)] = [0.1, 0.1, 0.8, 0.8]$，面积 $\lvert C \rvert = 0.7 \times 0.7 = 0.49$。空隙面积 $\lvert C \setminus (A \cup B) \rvert = 0.49 - 0.08 = 0.41$。代入公式：
   $$\text{GIoU}(A, B) = 0 - \frac{0.41}{0.49} \approx -0.8367, \quad \mathcal{L} _ {\text{GIoU}} = 1 - (-0.8367) = 1.8367$$
3. **叠加 $\ell _ {1}$ 坐标项**：
   $$\lVert \mathbf{b} - \hat{\mathbf{b}} \rVert _ {1} = \lvert 0.2 - 0.7 \rvert + \lvert 0.2 - 0.7 \rvert + \lvert 0.2 - 0.2 \rvert + \lvert 0.2 - 0.2 \rvert = 0.5 + 0.5 + 0 + 0 = 1.0$$
   总定位损失 $\mathcal{L} _ {\text{bbox}} = 1.8367 + 1.0 = 2.8367$。若下一步预测框向左上平移到 $B ^ {\prime} = [0.4, 0.4, 0.6, 0.6]$（仍未重叠），外接框缩小为 $[0.1, 0.1, 0.6, 0.6]$（$\lvert C ^ {\prime} \rvert = 0.25$），$\mathcal{L} _ {\text{GIoU}}$ 立刻降至 $1 + \frac{0.25 - 0.08}{0.25} = 1.6800$，$\ell _ {1}$ 降至 $0.6$，总损失从 $2.8367$ 陡降到 $2.2800$，持续给出指向目标框的平滑梯度。

### 4. 异构数据混合与推理零检测器流向

预训练分 **4M 规模**（COCO $0.11\text{M}$ + Visual Genome $0.10\text{M}$ 带框数据，混合 CC3M $2.9\text{M}$ + SBU $0.86\text{M}$ 纯整图数据，合计约 $4\text{M}$ 唯一图像）与 **16M 规模**（额外并入 Objects365、OpenImages 带框数据与 CC12M 网页图文对）。每个训练 step 混合采样带框批次与纯整图批次；到了下游推理时，**没有任何外部检测器参与**：

```text
【下游零检测器推理分支】
  ├─ 图文检索 (COCO/Flickr30K)：先用双塔 g_v(v_cls)·g_t(t_cls) 全库粗筛 Top-k，再过 6 层融合器跑 ITM 重排
  ├─ 视觉定位 (RefCOCO+)     ：整图 V(I) + 指代短语 T ──► 6 层融合器 ──► MLP 直接吐出 4 维框坐标 (cx,cy,w,h)
  └─ 视觉问答 (VQA v2)       ：整图 V(I) + 问题 T ──► 6 层融合器 ──► 6 层自回归文本解码器生成开放式答案
```

---

## 关键实验与消融

所有实验指标均引自 ICML 2022 原论文（arXiv:2111.08276）Table 2 与 Table 3。

### 1. 细粒度视觉定位与视觉推理（Table 3）

RefCOCO+ 严格禁止使用绝对位置词（如“最左边”），纯靠外观属性区分同类物体，以预测框与真值框 $\text{IoU} \ge 0.5$（Acc@0.5）计为命中：

| 模型 | 预训练图像数 | 推理需外部检测器 | VQA v2 (test-dev / test-std) | RefCOCO+ (val / testA / testB) |
| :--- | :---: | :---: | :---: | :---: |
| UNITER-Large | 4M | 是 (Faster R-CNN) | 73.82 / 74.02 | 75.90 / 81.45 / 66.70 |
| VinVL-Large | 5.7M | 是 (ResNeXt-152 C4) | 76.52 / 76.60 | — / — / — |
| MDETR (专用定位模型) | 0.2M (精标框) | 否 (DETR 解码器) | 70.60 / 70.63 | 79.52 / 84.09 / 70.62 |
| ALBEF (纯整图对齐前作) | 14M | 否 | 75.84 / 76.04 | 58.46 / 65.89 / 46.25 (弱监督 Grad-CAM) |
| **X-VLM (Base)** | **4M** | **否** | **78.22 / 78.37** | **80.40 / 85.70 / 71.60** |
| **X-VLM (Base)** | **16M** | **否** | **78.84 / 78.96** | **81.20 / 85.80 / 71.50** |

**数据解读**：
- 同样不用外部检测器、仅在 **4M** 图像上预训练的 X-VLM，在 VQA v2 test-std 上拿到 **78.37%**，反而比用了 **14M** 图像的纯整图前作 ALBEF 高出 **+2.33 个百分点**，也击败了挂载重型 ResNeXt 检测器的 VinVL-Large（76.60%）。
- 在最吃局部对齐的 RefCOCO+ 上，X-VLM（4M）在 `testA`（多人物区分）达到 **85.70%**，不仅甩开 UNITER **+4.25 个百分点**，甚至超过了专门为端到端短语定位设计的 MDETR（84.09%）。

### 2. 跨模态图文检索（Table 2，微调后 R@1）

验证引入细粒度框监督后，是否会牺牲整图全局检索能力（TR 为以图搜文，IR 为以文搜图）：

| 模型 | 预训练规模 | MSCOCO (5K Test) TR R@1 | MSCOCO (5K Test) IR R@1 | Flickr30K (1K Test) TR R@1 | Flickr30K (1K Test) IR R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| VinVL-Large | 5.7M | 75.4 | 58.8 | — | — |
| ALBEF | 4M | 73.1 | 56.8 | 94.3 | 82.8 |
| ALBEF | 14M | 77.6 | 60.7 | 95.9 | 85.6 |
| **X-VLM** | **4M** | **80.4** | **63.1** | **96.8** | **86.1** |
| **X-VLM** | **16M** | **81.2** | **63.4** | **97.1** | **86.9** |

同样在 4M 数据量级下，X-VLM 的 MSCOCO 以图搜文 R@1 从 ALBEF 的 **73.1% 暴涨至 80.4%（+7.3 个百分点）**，以文搜图从 **56.8% 涨至 63.1%（+6.3 个百分点）**，甚至用 4M 数据反超了 ALBEF 的 14M 版本（77.6% / 60.7%）。论文消融表明，去掉区域/物体多粒度对比或去掉 $\mathcal{L} _ {\text{bbox}}$ 都会导致定位与 VQA 同步滑坡：局部概念对齐强迫视觉主干的每个 patch 保留清晰的物体边界与属性，回过头让整图汇总表征也更抗背景干扰。

---

## 失效边界与工程代价

1. **强依赖人工边界框标注，数据扩展撞天花板**：X-VLM 推理虽然不要检测器，但预训练阶段极度依赖 Visual Genome、COCO、Objects365 的人工框标注。网页级图文对（如 LAION-5B）可以低成本扩到 $50$ 亿条，而人工画框 + 区域短语数据停留在百万张量级。从 4M 扩到 16M 时，RefCOCO+ `testA` 仅从 $85.7\%$ 微涨到 $85.8\%$，边际收益明显受限于细粒度标注池的枯竭。
2. **轴对齐矩形网格切片的背景污染**：从特征图上按矩形框 $\mathbf{b} _ {k}$ 抽取重叠补丁时，补丁分辨率很粗（$224 \times 224$ 下单个补丁覆盖 $16 \times 16$ 甚至 $32 \times 32$ 像素）。遇到斜放的细长工具（如机械臂桌面斜置的螺丝刀、筷子）或严重互相遮挡的堆叠物体，矩形框内会有 $40\%$ 以上面积是背景桌面或其他物体的补丁，均值池化 $\mathbf{v} _ {\text{cls}} ^ {(k)}$ 会把邻近干扰物的特征混入正样本。
3. **单框回归头不支持多实例联合输出与复杂长程推理**：$\mathcal{L} _ {\text{bbox}}$ 的 MLP 头对每条输入文本只吐出单一四元组 $(\hat{c} _ {x}, \hat{c} _ {y}, \hat{w}, \hat{h})$，遇到“框出桌上所有没盖盖子的药瓶”这类一对多集合指代任务无法直接输出变长框集；同时其文本侧只是 6 层 BERT 融合器（参数量百兆级），缺乏大语言模型的世界知识与多步空间链式推理能力。
4. **跨模态重排与多概念训练显存开销**：预训练时单张图若抽 $K = 5$ 个局部概念，跨模态融合编码器对该图的前向/反向次数就是纯整图模型的 $K + 1 = 6$ 倍；检索推理若对 Top-$k$ 候选跑 6 层 Cross-Attention ITM 重排，延迟远高于纯双塔内积检索。

---

## 技术谱系与导读关联

- **前置路线**：[CLIP](/papers/clip/) 与 [SigLIP](/papers/siglip/) 奠定了纯双塔整图-整文对比学习的规模化基线；[FILIP](/papers/filip/) 尝试用补丁与词元的最大相似度做细粒度后期交互；ALBEF 与 [BLIP](/papers/blip/) 确立了“双塔对比 + 跨模态融合 + 难负样本 ITM”的统一骨架，X-VLM 正是在 ALBEF 骨架上补齐显式多粒度框监督的关键一环。
- **后续演进**：一条线往开放词表检测与密集视觉基础模型走，演化出 GLIP、Grounding DINO 与统一多任务视觉底座 [Florence-2](/papers/florence-2/)；另一条线则把多粒度对齐好的视觉编码器通过投影桥接进十亿/百亿级大语言模型，走向 [BLIP-2](/papers/blip-2/)、[LLaVA](/papers/llava/) 以及具身操作模型 [OpenVLA](/papers/openvla/)（机器人抓取前必须看清目标物体局部坐标而非仅识别整图场景）。
- **导读定位**：对应导读 [Ch08: VLM 地基（CLIP）](../guide/ch08-clip.md) 与 [Ch18: 多模态生态](../guide/ch18-multimodal.md)，展示视觉表征如何从“全局语义卡片”进化为可供具身系统指认物体的“空间局部锚点”。

---

## 原文信息

- **论文标题**：Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts
- **作者**：Yan Zeng, Xinsong Zhang, Hang Li（ByteDance AI Lab）
- **发表会议**：ICML 2022（arXiv:2111.08276）
- **链接**：https://arxiv.org/abs/2111.08276

```bibtex
@inproceedings{zeng2022xvlm,
  title     = {Multi-Grained Vision Language Pre-Training: Aligning Texts with Visual Concepts},
  author    = {Zeng, Yan and Zhang, Xinsong and Li, Hang},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  pages     = {25994--26009},
  year      = {2022},
  url       = {https://arxiv.org/abs/2111.08276}
}
```
