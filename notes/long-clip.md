---
title: "Long-CLIP: Unlocking the Long-Text Capability of CLIP"
slug: long-clip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.15378"
venue: ECCV
year: 2024
era: frontier
num: 142
generated_at: 2026-07-01
---

# Long-CLIP: Unlocking the Long-Text Capability of CLIP

## 核心贡献（TL;DR）

原版 [CLIP](/papers/clip/) 的文本编码器不仅把最大输入长度硬编码在 **77 个 token**，而且由于预训练网页短标题的分布限制，其**真实有效上下文长度甚至不足 20 个 token**。Long-CLIP 仅用约 100 万对长图文数据（ShareGPT4V）做轻量微调，通过两项微创机制把有效文本窗口扩展至 **248 个 token**，同时保持与原版 CLIP 嵌入空间对齐，支持零代码即插即用替换：

- **保留知识的位置编码拉伸（KPS, Knowledge-Preserved Stretching）**：冻结保护训练最充分的前 20 个绝对位置向量不动，仅对第 21–77 个尾部位置向量做 $4\times$ 线性插值扩展至 248 位，避免均匀插值冲毁原版核心语义结构。
- **主成分匹配（PCM, Primary Component Matching）**：在“完整图像特征 ↔ 长描述细粒度对齐”之外，对批次图像特征做奇异值分解（SVD/PCA）提取代表全局主体的主成分分量，重构后强制与短摘要特征对齐，防止长文本微调遗忘粗粒度短词检索与零样本分类能力。
- **长短检索双涨**：在自建长文本检索基准 `Urban-1k` 上，文搜图 R@1 较原版 CLIP 暴涨 **+25.9%（ViT-B/16）** 与 **+33.3%（ViT-L/14）**；在传统短文本 `COCO` 与 `Flickr30K` 上非但不退化，反而平均提升约 **6%–11%**。

---

## 场景与核心痛点

当下游任务从识别单个名词（`"a cat"`）走向精细的密集场景检索、文生图长提示词（Stable Diffusion / SDXL）或具身机器人的多约束场景描述（`"厨房岛台左侧不锈钢水槽旁、把手朝向右侧的带蓝盖玻璃杯"`）时，[CLIP](/papers/clip/) 暴露出两个致命瓶颈：

1. **77 Token 硬截断与“20 Token 实际失忆区”**：CLIP 文本塔采用长度为 77 的**可学习绝对位置编码（Learnable Absolute Positional Embedding）**，超出 77 个子词的部分在分词阶段被直接截断丢弃。更严峻的是，论文通过渐进截断消融实验发现：因为 WIT 预训练语料绝大多数是 5–15 词的简短网页 alt-text，第 20 位之后的位置向量在预训练中极少得到有效梯度更新——**即便输入 70 个 token，模型末尾 `[EOS]` 汇聚出的特征几乎完全由前 20 个 token 主导，后半句的空间与属性细节形同透明**。
2. **粗暴微调引发灾难性遗忘与空间漂移**：
   - **均匀插值位置编码（Naive Interpolation）必崩**：如果直接把 $1\text{–}77$ 号位置向量按统一比例线性拉伸到 $1\text{–}248$，原本紧密配合的 $1\text{–}20$ 号高频骨干位置被强行拆散稀释，模型尚未微调就会在 ImageNet 零样本分类上大幅掉点。
   - **只喂长文本微调会破坏主干语义空间**：长描述同时包含主体（如“城市十字路口的公交车”）与大量边缘细节（“路灯杆上的贴纸、远处树叶反光”）。直接用长文本拉拽图像特征，会让视觉编码器过度放大细碎局部方差、淹没核心主体方向，导致传统短文本检索（COCO）和下游依赖原版 CLIP 潜空间的生成/策略模型失效。

---

## 方法拆解

### 1. 整体微调架构与双粒度数据流

Long-CLIP 不改动视觉塔与文本塔的 Transformer 主体结构，仅替换文本端位置编码表并在约 **100 万条 ShareGPT4V 数据**上做双粒度对比微调（每张图像 $I _ i$ 同时配有 GPT-4V 生成的百词级详细长描述 $T^{\text{long}} _ {i}$ 以及概括核心主体的短摘要句 $T^{\text{short}} _ {i}$）：

```text
[文本侧：KPS 分段位置编码 (77 → 248)]
  原始位置表 P^{old} ∈ R^{77 × d_t}:
   ├── 前 20 位 P^{old}_{1..20} ───────► 原样复制保留 (0 失真护住短句核心语法) ──┐
   └── 后 57 位 P^{old}_{21..77} ──────► 4× 线性插值拉伸为 228 位 (21..248) ───┴─► P^{new} ∈ R^{248 × d_t}

[双粒度对比训练流水线 (Batch Size = B)]
  输入图像 I ∈ R^{B × 3 × 224 × 224} ──► 视觉塔 ──► 细粒度图像特征矩阵 F_img ∈ R^{B × d}
                                                      │
   ┌──────────────────────────────────────────────────┴──────────────────────────────────────┐
   ▼ [主线：细粒度全信息匹配 L_fine]                                                          ▼ [副线：PCM 主成分匹配 L_coarse]
  长描述 T^{long} (≤ 248 token)                                           批内中心化 + SVD 主成分提取 (保留前 k 个奇异方向):
   └── 文本塔(P^{new}) ──► F_long ∈ R^{B × d}                               F_img ──► PCA 投影重构 ──► F_img^{prim} ∈ R^{B × d}
         │                                                                                                  │
         ▼                                                                                                  ▼
  对称 InfoNCE(F_img, F_long)                                             短摘要 T^{short} ──► F_short ──► 对称 InfoNCE(F_img^{prim}, F_short)
```

### 2. 核心机制一：保留知识的位置编码拉伸（KPS）

设原版 CLIP 训练好的 77 个绝对位置嵌入向量为 $\mathbf{P} ^{\text{old}} = [\mathbf{p} _ {1}, \mathbf{p} _ {2}, \dots, \mathbf{p} _ {77}]^{\top} \in \mathbb{R}^{77 \times d _ t}$。KPS 以实测有效长度边界 $K _ 0 = 20$ 为分水岭，设定尾部拉伸倍率 $\lambda = 4$，构造长度 $L _ {\text{new}} = 20 + (77 - 20) \times 4 = \mathbf{248}$ 的新位置编码矩阵 $\mathbf{P} ^{\text{new}} \in \mathbb{R}^{248 \times d _ t}$：

1. **前段完全保留（$1 \le pos \le 20$）**：
   $$\mathbf{p} ^{\text{new}} _ {pos} = \mathbf{p} _ {pos}$$
2. **后段 $4\times$ 线性插值（$21 \le pos \le 248$）**：将新位置 $pos$ 连续映射回原表尾部区间 $[20, 77]$ 上的浮点坐标 $s(pos) = 20 + \frac{pos - 20}{4}$（在实现中对最后一个边界位置做截断钳制 $s \le 77$）。记下取整索引 $i = \lfloor s(pos) \rfloor$、上取整索引 $j = \min(\lceil s(pos) \rceil, 77)$、插值小数权重 $\alpha = s(pos) - i \in [0, 1)$，则：
   $$\mathbf{p} ^{\text{new}} _ {pos} = (1 - \alpha) \, \mathbf{p} _ {i} + \alpha \, \mathbf{p} _ {j}$$

例如对于刚跨过分界线的连续 4 个新位置：
- $pos = 21 \implies s = 20.25 \implies \mathbf{p} ^{\text{new}} _ {21} = 0.75 \, \mathbf{p} _ {20} + 0.25 \, \mathbf{p} _ {21}$；
- $pos = 22 \implies s = 20.50 \implies \mathbf{p} ^{\text{new}} _ {22} = 0.50 \, \mathbf{p} _ {20} + 0.50 \, \mathbf{p} _ {21}$；
- $pos = 23 \implies s = 20.75 \implies \mathbf{p} ^{\text{new}} _ {23} = 0.25 \, \mathbf{p} _ {20} + 0.75 \, \mathbf{p} _ {21}$；
- $pos = 24 \implies s = 21.00 \implies \mathbf{p} ^{\text{new}} _ {24} = \mathbf{p} _ {21}$。

这一设计保证了任何长度 $\le 20$ 的传统短提示词（如 `"a photo of a {label}."`）进入 Long-CLIP 时，每一个 token 拿到的位置向量与原版 CLIP **逐位完全相等**，从根源上消除了初始化阶段的知识损毁。

### 3. 核心机制二：基于 SVD 的主成分匹配（PCM）

如果仅用长描述特征 $\mathbf{F} _ {\text{long}} \in \mathbb{R}^{B \times d}$ 与图像特征 $\mathbf{F} _ {\text{img}} \in \mathbb{R}^{B \times d}$ 计算对比损失 $\mathcal{L} _ {\text{fine}} = \mathcal{L} _ {\text{InfoNCE}}(\mathbf{F} _ {\text{img}}, \mathbf{F} _ {\text{long}})$，图像特征会被迫编码大量细枝末节（背景纹理、次要摆件），当推理时遇到只有三五个词的短查询句时，这些次要分量就会变成干扰余弦相似度的噪声。

为此，PCM 在每个训练批次内对图像特征矩阵 $\mathbf{F} _ {\text{img}} \in \mathbb{R}^{B \times d}$ 做无额外参数的主成分重构：

1. **批内均值中心化**：计算批均值 $\boldsymbol{\mu} = \frac{1}{B} \sum _ {i=1}^{B} \mathbf{f} ^{\text{img}} _ {i} \in \mathbb{R}^{d}$，令中心化矩阵 $\bar{\mathbf{F}} = \mathbf{F} _ {\text{img}} - \mathbf{1} \boldsymbol{\mu}^{\top} \in \mathbb{R}^{B \times d}$。
2. **奇异值分解与前 $k$ 主方向投影**：对协方差/中心化矩阵做奇异值分解 $\bar{\mathbf{F}} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^{\top}$，其中右奇异矩阵 $\mathbf{V} = [\mathbf{v} _ {1}, \dots, \mathbf{v} _ {d}] \in \mathbb{R}^{d \times d}$ 的列按奇异值 $\sigma _ 1 \ge \sigma _ 2 \ge \dots \ge \sigma _ d$ 降序排列。取代表最大语义方差的前 $k$ 个主成分基向量 $\mathbf{V} _ {k} = [\mathbf{v} _ {1}, \dots, \mathbf{v} _ {k}] \in \mathbb{R}^{d \times k}$（$k \ll d$），将细粒度图像特征投影回低秩主子空间并加回均值（再做 $\ell _ 2$ 归一化）：
   $$\tilde{\mathbf{F}} ^{\text{prim}} _ {\text{img}} = \bar{\mathbf{F}} \, \mathbf{V} _ {k} \mathbf{V} _ {k}^{\top} + \mathbf{1} \boldsymbol{\mu}^{\top}$$
3. **双粒度联合对比损失**：令重构后的图像主成分特征 $\mathbf{F} ^{\text{prim}} _ {\text{img}}$（行归一化后）与短摘要文本特征 $\mathbf{F} _ {\text{short}}$ 对齐，总损失为细粒度主线与粗粒度副线的加权和：
   $$\mathcal{L} _ {\text{Long-CLIP}} = \mathcal{L} _ {\text{InfoNCE}}(\mathbf{F} _ {\text{img}}, \mathbf{F} _ {\text{long}}) + \beta \, \mathcal{L} _ {\text{InfoNCE}}(\mathbf{F} ^{\text{prim}} _ {\text{img}}, \mathbf{F} _ {\text{short}})$$

#### 最小可跟算例：主成分投影如何剥离长描述引入的次要背景方差？

设特征维度简化为 $d = 3$（第 1 维编码核心物体类别，第 2、3 维编码次要背景细节），批均值为 $\boldsymbol{\mu} = [0, 0, 0]^{\top}$，SVD 求得第 1 主轴为 $\mathbf{v} _ {1} = [1, 0, 0]^{\top}$（取 $k = 1$）：
- 某张“窗台毛衣橘猫 + 咖啡杯 + 绿植阴影”图像的完整特征为 $\mathbf{f} ^{\text{img}} = [0.80, 0.48, 0.36]^{\top}$（已单位化：$0.80^2 + 0.48^2 + 0.36^2 = 0.64 + 0.2304 + 0.1296 = 1.0$）；
- 长描述特征包含全部细节 $\mathbf{f} ^{\text{long}} = [0.78, 0.50, 0.376]^{\top}$，与完整图特征余弦相似度高达 $0.80\times 0.78 + 0.48\times 0.50 + 0.36\times 0.376 \approx \mathbf{0.999}$；
- 但当用户只输入短查询 `"一只橘猫"` 时，短文本特征集中在主干维度 $\mathbf{f} ^{\text{short}} = [0.99, 0.10, 0.10]^{\top}$。若直接拿完整图特征 $\mathbf{f} ^{\text{img}}$ 跟它算点积，次要维度拖累余弦相似度跌至 $0.80\times 0.99 + 0.48\times 0.10 + 0.36\times 0.10 = \mathbf{0.876}$；
- 经 PCM 投影 $\mathbf{V} _ {1}\mathbf{V} _ {1}^{\top} \mathbf{f} ^{\text{img}} = [0.80, 0, 0]^{\top}$，单位化后主成分特征 $\mathbf{f} ^{\text{prim}} = [1, 0, 0]^{\top}$，与短文本 $\mathbf{f} ^{\text{short}}$ 的余弦相似度立即恢复为 $\mathbf{0.990}$。训练中两条支路共同约束，既逼完整向量装下后两维的细节，又把第一主轴牢牢钉在原版 CLIP 的粗粒度语义方向上。

---

## 关键实验与消融

Long-CLIP 基于 OpenAI `CLIP ViT-B/16` 与 `CLIP ViT-L/14` 微调，训练集为约 100 万对 ShareGPT4V 长短双文本图像数据；评测覆盖长文本图文检索（`ShareGPT4V-1k` 验证集与作者新建的平均每条约 107 词的密集城市场景基准 `Urban-200` / `Urban-1k`）、传统短文本检索（`COCO2017`、`Flickr30K`）以及零样本分类（`ImageNet-1K`）。

### 1. 长文本与短文本跨模态检索全表对比（论文 Table 1, Table 2 & Supp. Section 6）

| 主干与模型 | ShareGPT4V (长文本) I→T / T→I R@1 | Urban-1k (长文本) I→T / T→I R@1 | COCO2017 (短文本) I→T / T→I R@1 | Flickr30K (30k 全集) I→T / T→I R@1 |
| :--- | :---: | :---: | :---: | :---: |
| CLIP (ViT-B/16) | 78.2% / 79.6% | 68.1% / 53.6% | 56.1% / 35.4% | 48.5% / 28.0% |
| **Long-CLIP (ViT-B/16)** | **94.6% / 93.3%** | **78.9% / 79.5%** | **62.8% / 46.3%** | **53.4% / 41.2%** |
| *绝对增益 $\Delta$ (B/16)* | *+16.4% / +13.7%* | *+10.8% / **+25.9%*** | *+6.7% / **+10.9%*** | *+4.9% / **+13.2%*** |
| CLIP (ViT-L/14) | 81.8% / 84.0% | 68.7% / 52.8% | 59.9% / 38.9% | — |
| **Long-CLIP (ViT-L/14)** | **95.8% / 95.6%** | **82.7% / 86.1%** | **64.4% / 47.0%** | — |
| *绝对增益 $\Delta$ (L/14)* | *+14.0% / +11.6%* | *+14.0% / **+33.3%*** | *+4.5% / **+8.1%*** | — |

注：在主文 Table 1 的 `Urban-200` 子集上，`ViT-B/16` 同样从原版 CLIP 的 `46.5% / 46.0%` 跃升至 `71.0% / 67.5%`。

### 2. 零样本分类保持度与消融结论（论文 Table 3 & Ablation）

1. **护住零样本分类与即插即用生态**：在 `ImageNet-1K` 零样本分类（Table 3）中，直接做全段均匀位置插值并拿长文本粗暴微调会导致分类精度严重滑坡，而加入 KPS + PCM 后的 `Long-CLIP (ViT-B/16)` 保持在 **66.8%**（贴近原版 CLIP 的 68.4%）。因为潜空间未发生旋转漂移，把 Stable Diffusion / SDXL 中的原版 CLIP 文本编码器直接热替换为 Long-CLIP（无需重训扩散 U-Net），即可直接渲染包含多个细节约束的百词级长 Prompt。
2. **KPS 与 PCM 缺一不可**：消融表明，把 KPS 换回“1–77 全段均匀插值”会同时拉低短文本检索与零样本分类；而去掉 PCM 副线只保留 $\mathcal{L} _ {\text{fine}}$，虽然长文本检索仍能涨，但 COCO / Flickr30K 短句检索和 ImageNet 分类会出现显著遗忘回落。

---

## 失效边界与工程代价

1. **“主成分 = 关注目标”假设在机器人杂乱小目标场景中会失效**：PCM 假设图像特征矩阵前 $k$ 个最大方差主方向对应人类关心的核心语义，这在“单主体摄影图”中成立；但在具身操作常见的**密集杂乱桌面（Cluttered Tabletop）**或驾驶全景图中，占据最大特征方差的往往是大面积餐桌、柜体或道路背景，而机器人真正要抓取的“3 毫米垫片”或“远处红绿灯”恰恰落在被 SVD 截掉的**次要奇异分量**里。
2. **248 Token 上限仍不足以承载长程历史与多步规划指令**：$4\times$ 插值把极限推到 248 个子词，能覆盖单幅画面的详细空间描述，但无法输入具身智能体跨数十步的交互日志、代码化策略规约（如 [Code as Policies](/papers/code-as-policies/)）或多文档手册；继续把 $\lambda$ 放大到 $16\times$ 以上会导致尾部相邻位置向量几乎线性共线、丧失位置区分度。
3. **视觉端分辨率与空间词袋瓶颈未动**：Long-CLIP 只给文本端动了手术，视觉端依然是 $224 \times 224$（或 $336 \times 336$）的全局池化向量，看不清高分辨率小字（OCR）的问题丝毫未解；此外 ShareGPT4V 的合成长描述带有多模态大模型的固有幻觉与句式偏置，微调时也会一并继承。

---

## 技术谱系与导读关联

- **上游基础与同族拼图**：直接建立在 [CLIP](/papers/clip/) 权重之上，与改逐对损失的 [SigLIP](/papers/siglip/)、改训练初始化与优化器的 [EVA-CLIP](/papers/eva-clip/)、改 patch-word 细粒度相似度的 [FILIP](/papers/filip/) 共同补齐了 CLIP 双塔体系在“损失、算力、空间粒度、文本长度”四个维度的短板。
- **与长上下文生成式 VLM 的分工**：当任务需要处理上千 token 指令、多图交错历史或直接输出边界框/动作序列时，社区转向了以原生大语言模型为底座的 [Flamingo](/papers/flamingo/)、[Qwen-VL](/papers/qwen-vl/)、[LLaVA-OneVision](/papers/llava-onevision/)；而 Long-CLIP 的独特生态位在于**以毫秒级双塔检索开销和零下游重训成本，救活一切绑定在 CLIP 潜空间上的现有系统**（如开放词表三维场景查询 OpenScene、文生图扩散条件编码器与机器人视觉记忆库检索）。
- **导读位置**：对应本站导读 **[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](../guide/ch08-clip.md)**，解释了为什么双塔对齐模型处理不了复杂长指令，以及为何后续具身推理必须迈向 **[Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 的 LLM 生成式融合架构。

---

## 原文信息

- **论文标题**：Long-CLIP: Unlocking the Long-Text Capability of CLIP
- **作者**：Beichen Zhang, Pan Zhang, Xiaoyi Dong, Yuhang Zang, Jiaqi Wang（上海人工智能实验室 & 上海交通大学）
- **发表会议**：ECCV 2024
- **论文与代码**：[arXiv:2403.15378](https://arxiv.org/abs/2403.15378) · [github.com/beichenzbc/Long-CLIP](https://github.com/beichenzbc/Long-CLIP)

```bibtex
@inproceedings{zhang2024longclip,
  title     = {Long-CLIP: Unlocking the Long-Text Capability of CLIP},
  author    = {Zhang, Beichen and Zhang, Pan and Dong, Xiaoyi and Zang, Yuhang and Wang, Jiaqi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2403.15378}
}
```
