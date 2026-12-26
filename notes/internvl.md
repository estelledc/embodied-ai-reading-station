---
title: >-
  InternVL: Scaling up Vision Foundation Models and Aligning for Generic
  Visual-Linguistic Tasks
slug: internvl
topic: vlm-foundation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2312.14238'
venue: CVPR
year: 2024
era: classic
num: 132
generated_at: 2026-07-01T00:00:00.000Z
---

# InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks

## 核心贡献（TL;DR）

针对开源多模态模型长期存在“百亿千亿级语言模型配十亿级以下弱视觉塔”的严重容量失衡与表征错配，InternVL（初代，CVPR 2024）从头将纯视觉 Transformer 扩展至 **60 亿参数（InternViT-6B，实际 5.9B）**，并构建了基于多语言 LLaMA 初始化的 **80 亿参数语言中间件 QLLaMA**；通过**“49.8 亿噪声图文对比预训练 $\to$ 10.3 亿精筛图文生成预训练 $\to$ 400 万指令监督微调”三阶段渐进对齐策略**，在纯公开数据上训出了首个能正面抗衡 Google 私有 ViT-22B 的开源视觉基础底座——在 ADE20K 语义分割线性探测上大幅领先 ViT-22B **+12.6 mIoU**（47.2 vs 34.6），并在 32 个涵盖纯视觉感知、零样本跨语种检索与多模态对话（MME **1586.4**、POPE **87.6**）的通用基准上刷新开源纪录。

---

## 场景与核心痛点

在具身感知、自动驾驶场景解析与通用视觉对话中，下游任务往往同时要求模型具备**像素级细粒度几何语义（如分割出路面坑洼与机械臂待抓零件边界）**和**开放词汇高层推理（如多轮语言交互）**。

在 InternVL（2023 年 12 月）出现之前，主流视觉大模型（VLLM）普遍采取“拿现成 CLIP 视觉编码器 + 随机初始化轻量胶水层 + 大语言模型”的捷径，暴露出三大结构性缺陷（原文 §1）：

1. **参数规模严重跛脚（Scale Disparity）**：语言模型早已跨入 70B 乃至上千亿参数，而开源社区广泛复用的视觉塔（如 CLIP ViT-L 仅 0.3B、[EVA-CLIP](/papers/eva-clip/) 或 OpenCLIP-G 约 1B–1.8B）停留在十亿级以下，Google 的 ViT-22B（基于私有 JFT-3B 训练）又完全闭源。弱小的视觉前端在特征提取第一站就丢掉了高频细节，导致后端大 LLM 容量闲置。
2. **特征空间表征异构（Representation Inconsistency）**：传统视觉塔要么在纯视觉分类（ImageNet）上训练，要么与双向编码器 BERT / 小型 CLIP 文本塔对齐，其输出分布与单向自回归解码器 LLM（如 LLaMA 系）的词向量空间存在显著鸿沟。
3. **随机轻量连接器难以消化互联网异构数据**：仅靠 188M 的 Q-Former（[BLIP-2](/papers/blip-2/)）或几千万参数的 MLP（[LLaVA-1.5](/papers/llava-1-5/)）难以承担深层跨模态重组；而想从头训练 6B 级视觉大模型必须吞下数十亿互联网图文对——这些网页数据充斥噪声与残缺短语，若直接拿来做生成式训练极易训崩或学出一嘴垃圾话（原文 §1 明确指出低质网页数据不适合直接做生成监督）。

InternVL 的解法是：**先把视觉塔拉升至与 7B LLM 等量齐观的 6B 规模，再用 LLaMA 权重初始化 8B 级重型中间件 QLLaMA，通过“海量脏数据先跑对比学习打底、精筛干净数据再跑生成学习精修”的分阶段课程实现渐进对齐。**

---

## 方法拆解

### 1. InternViT-6B 架构搜索与 QLLaMA 语言中间件（§3.1–§3.2，Table 1 & Table 11）

1. **视觉骨干 InternViT-6B**：采用标准无花哨改动的 Vanilla ViT 架构（patch 大小 $14 \times 14$）。团队在 LAION-en 1 亿子集上对深度 $\lbrace 32, 48, 64, 80 \rbrace$、头维度与 MLP 倍率做了系统吞吐量与稳定性搜索（原文 Table 11），发现同为 ~6B 参数时各变体精度差距仅 0.4%，但过深（64/80 层）会拖慢单卡吞吐且降低数值稳定性，最终选定 **Variant 3** 作为定型配置（原文 Table 1）：
   - **隐藏宽度 $D = 3200$**，**层数 $\text{Depth} = 48$**，**FFN 维度 $12{,}800$（$4\times$）**，**注意力头数 $25$（每头 $128$ 维）**，总参数量 **5,903M（约 5.9B）**。
   - 输入任意图像 $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$，输出稠密空间特征图 $\mathbf{F} \in \mathbb{R}^{(H/14) \times (W/14) \times 3200}$（例如 $224 \times 224$ 输入产出 $16 \times 16 = 256$ 个 patch 向量；$336 \times 336$ 输入产出 $24 \times 24 = 576$ 个 patch 向量）。
2. **8B 语言中间件 QLLaMA**：为了消除 CLIP 文本塔与 LLM 的表征代沟，QLLaMA 直接加载**多语言增强版 LLaMA-7B** 预训练权重作为底座，并在其层间随机初始化插入 **96 个可学习查询向量（Learnable Queries）$\mathbf{Q} \in \mathbb{R}^{96 \times d}$** 与**跨模态交叉注意力层（Cross-Attention，共约 1B 新增参数）**，整体构成 **8B 参数**的中间件——参数规模是 BLIP-2 Q-Former（188M）的 **$42$ 倍**（原文 §3.2）。

### 2. 三阶段对比 + 生成渐进对齐公式与参数冻结日程（§3.3，Figure 3，Table 2 & Table 20）

```
【Stage 1: 互联网级噪声图文对比预训练】(4.98B 清洗后图文对 | 13B/13B 全参数可训)
  图像 I ──► [InternViT-6B 🔥] ──► 视觉全局特征 I_f ┐
                                                    ├──► 对称交叉熵对比损失 L_Stage1
  文本 T ──► [多语言 LLaMA-7B 🔥] ─► [EOS] 特征 T_f ┘
  (前段 196×196 随机掩码 50% 图像 token 提速; 最后 0.5B 样本切回 224×224 无掩码精调)

【Stage 2: 精筛细粒度图文生成预训练】(滤除低质字幕剩 1.03B 对 | 仅训新增 1B / 总 14B)
  图像 I ──► [InternViT-6B ❄冻结] ──(Cross-Attn 🔥 + 96 Queries 🔥)──► [QLLaMA 主干 ❄冻结]
                                                                              │
                                             联合优化三项损失: L_ITC + L_ITM + L_ITG

【Stage 3: 监督指令微调 SFT → InternVL-Chat】(约 4M 高质量多任务指令集, Table 3)
  接法 (c) 直连模式: [InternViT-6B] ──► [MLP] ──► [Vicuna-7B/13B] (对齐 LLaVA-1.5 公平对比)
  接法 (d) 全栈模式: [InternViT-6B + QLLaMA (96 Queries)] ──► [MLP] ──► [Vicuna-7B/13B]
```

三个阶段的数学目标与数据过滤比率严格递进：

1. **Stage 1（视觉-语言对比预训练）**：汇总 LAION-en、LAION-multi、LAION-COCO、COYO、Wukong 等公开源共 60.3 亿原始图文对，滤除极低质样本后保留 **49.8 亿对（82.6%，Table 2）**。随机初始化的 InternViT-6B（5.9B）与预训练多语言 LLaMA-7B（7B）**全部 13B 参数放开训练**（640 张 A100，全局 batch size $B = 164\text{K}$，跑 175K 步）。设一个批次内第 $i$ 张图的注意力池化全局向量为 $\mathbf{I} _{f}^{(i)}$，第 $j$ 条文本经 LLaMA 编码在 `[EOS]` 位置的归一化表征为 $\mathbf{T} _{f}^{(j)}$，相似度记为 $s _{i,j} = \text{sim}(\mathbf{I} _{f}^{(i)}, \mathbf{T} _{f}^{(j)})$，最小化 CLIP 式双向对称交叉熵损失：
   $$\mathcal{L} _{\text{Stage1}} = -\frac{1}{2B} \sum _{i=1}^{B} \left( \log \frac{\exp(s _{i,i} / \tau)}{\sum _{j=1}^{B} \exp(s _{i,j} / \tau)} + \log \frac{\exp(s _{i,i} / \tau)}{\sum _{j=1}^{B} \exp(s _{j,i} / \tau)} \right)$$
   此阶段强制让 6B 视觉塔从第一天起就对着**自回归 LLaMA 的语义空间**塑形。
2. **Stage 2（视觉-语言生成预训练）**：进一步剔除网页噪声短字幕（LAION-en 仅留 4.0%，重点保留高质合成字幕 LAION-COCO 5.5 亿等），将语料浓缩至 **10.3 亿对（占原始总量 17.0%）**。QLLaMA 继承 Stage 1 训好的 LLaMA-7B 权重；此时**冻结 InternViT-6B 与继承的 LLaMA-7B 权重（共 13B），仅训练新插入的 96 个可学习查询与交叉注意力层（1B 可训 / 14B 总参，峰值学习率 $5 \times 10^{-5}$）**。沿用 BLIP-2 的三合一复合损失（图像-文本对比 $\mathcal{L} _{\text{ITC}}$ + 图文二分类匹配 $\mathcal{L} _{\text{ITM}}$ + 以 96 个视觉 query 为前缀的自回归文本生成 $\mathcal{L} _{\text{ITG}}$）：
   $$\mathcal{L} _{\text{Stage2}} = \mathcal{L} _{\text{ITC}} + \mathcal{L} _{\text{ITM}} + \mathcal{L} _{\text{ITG}}$$
3. **Stage 3（监督指令微调 SFT）与“瑞士军刀”四种推理姿态（Figure 4）**：在约 **400 万条（4M）** 公开指令集训练集切分（Caption 588K、VQA 1.1M、OCR 294K、RefCOCO 视觉定位 607K、多轮对话 1.4M，见原文 Table 3）上通过 MLP 接入外部解码器（如 Vicuna-7B/13B），使同一份预训练底座支持四种即插即用模式：
   - **纯视觉骨干**：单取 `InternViT-6B` 接线性头或 UperNet 做分类/语义分割；
   - **对比检索模式（`InternVL-C` vs `InternVL-G`）**：`InternVL-C` 直接对 InternViT 特征做注意力池化提 $\mathbf{I} _{f}$，`InternVL-G` 则对 QLLaMA 的 96 个 query 输出做注意力池化提 $\mathbf{I} _{f}$，两者均与 QLLaMA `[EOS]` 文本特征 $\mathbf{T} _{f}$ 算余弦相似度；
   - **多模态对话（`InternVL-Chat`）**：既可跳过 QLLaMA 用 `InternViT-6B + MLP + Vicuna`（$336\text{px} \to 576$ token，与 LLaVA-1.5 严格对齐），也可串联 `InternViT-6B + QLLaMA + MLP + Vicuna`（哪怕冻结后端 LLM 仅训 64M/90M 胶水参数也能正常对话）。

- **最小算例（三阶段可训参数与序列压缩对比）**：
  - 在 `InternVL-Chat (w/ QLLaMA)` 模式下（$224 \times 224$ 输入）：图像先被 InternViT-6B 切为 $16 \times 16 = 256$ 个 $3200$ 维 patch 向量（张量体积 $256 \times 3200$），经 QLLaMA 交叉注意力层重组浓缩为 **$96$ 个已对齐 LLaMA 语义的查询 token**，视觉序列缩短 $256 / 96 \approx 2.67\times$；若冻结 Vicuna-13B 只做轻量适配，可训参数仅 **90M**（占 `5.9B + 8B + 13B ≈ 27B` 总参数的 **0.33%**）；若在 $336 \times 336$ 分辨率下连同 Vicuna-13B 一并微调（13B 可训参数），则全面释放上限。

---

## 关键实验与消融

### 1. 纯视觉感知：公开数据击败 Google 私有 ViT-22B（原文 Table 4 & Table 5b）

| 评测任务与指标 | OpenCLIP-G (1.8B) | EVA-01-CLIP-g (1.1B) | ViT-22B (21.7B, 私有 JFT-3B) | **InternViT-6B (5.9B, 纯公开数据)** | 关键结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **ImageNet-1K 线性探测** (Top-1) | 86.2 | 86.5 | **89.5** | **88.2** | 公开数据最高线性分类精度 |
| **ImageNet 6 变体平均** (域泛化) | 78.5 | 79.1 | — | **82.5** | 抗分布漂移显著优于 1B–2B 级 CLIP |
| **ADE20K 分割（冻结骨干+线性头）** | 39.3 | — | 34.6 | **47.2 (+12.6)** | **以 1/3.7 参数碾压 ViT-22B 像素级感知** |
| **ADE20K 分割（全参+UperNet）** | — | — | 55.3 | **58.9 (+3.6)** | 稠密预测上限全面领先 |

- 这一组实验打破了“对比学习大模型像素级定位不如监督模型”的刻板印象：冻结骨干只训 0.5M 线性分割头时，InternViT-6B 拿到 **47.2 mIoU**，比参数量大 3.7 倍的分类模型 ViT-22B（34.6 mIoU）整整高出 **12.6 个百分点**。

### 2. 跨语种零样本检索、图注与多模态对话消融（原文 Table 7, 9, 10, 12）

- **Stage 2 生成训练对检索的反向增益（Table 7 & Table 10）**：在英文 Flickr30K + COCO 共 12 项零样本检索指标均分上，`InternVL-C` 已达 **86.6%**（超 EVA-02-CLIP-E+ 的 85.1%），叠加 Stage 2 QLLaMA 重编码后的 `InternVL-G` 进一步跃升至 **88.8%**（中文检索均分同步从 89.0% 升至 **90.9%**），并在零样本 COCO 图注上取得 **128.2 CIDEr**。
- **QLLaMA vs 简单 MLP 受控消融（Table 12，固定 IViT-6B + 冻结 Vicuna-7B + 665K 数据，仅训 MLP 接头）**：直接用 MLP 桥接时 MME 为 **1022.3**、GQA 为 **45.8**；插入 QLLaMA 中间件后，**仅训 MLP 就让 MME 暴涨 +205.2 分至 1227.5**，GQA 涨至 **57.4（+11.6）**，直接证明了 QLLaMA 已将视觉特征预先对齐到了 LLaMA 家族同构子空间。
- **与 LLaVA-1.5 的同配方公平对决与全栈上限（Table 9，$336\text{px}$ 分辨率）**：

| 模型配置 | 视觉塔 + 连接器 | PT / SFT 数据 | 可训参数 | VQAv2 | GQA | VizWiz | TextVQA | MME | POPE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LLaVA-1.5-13B | CLIP-L$_{336}$ + MLP | 558K / 665K | 13B | 80.0 | 63.3 | 53.6 | 61.3 | 1531.3 | 85.9 |
| **InternVL-Chat-13B (无 QLLaMA)** | **IViT-6B + MLP** | **558K / 665K** | 13B | 80.2 | 63.9 | 54.6 | 58.7 | **1546.9** | **87.1** |
| **InternVL-Chat-13B (含 QLLaMA)** | **IViT-6B + QLLaMA** | **1.0B / 4.0M** | 13B | **81.2** | **66.6** | **58.5** | **61.5** | **1586.4** | **87.6** |

---

## 失效边界与工程代价

1. **“6B 视觉塔 + 8B QLLaMA + 13B LLM”三体串联的恐怖推理与显存开销**：这是初代 InternVL 最沉重的工程包袱——全栈模式总参数高达 **27B**（FP16 仅权重就占 ~54 GB 显存）。即便单看 `InternViT-6B`（原文 Table 11），处理一张 $224 \times 224$ 小图的前向计算量就高达 **1,536 GFLOPs**，在单张 A100（开启 FlashAttention + BF16，batch=1）上吞吐量仅 **28.0 张/秒**（单帧纯视觉编码延迟 ~36 ms）。这导致它在算力受限的移动机器人上根本跑不动——**也正因如此，同一团队在后续 InternVL 1.5 / [InternVL 2.5](/papers/internvl-2-5/) 中果断砍掉了臃肿的 8B QLLaMA 中间件，回归 `InternViT-6B + 2 层 MLP + LLM` 直连架构，并专门蒸馏出轻量级 `InternViT-300M` 供端侧部署**！
2. **固定低分辨率（$224\text{px} / 336\text{px}$）压制细小文字识别**：注意看上面 Table 9 的公平对比行——在同样 665K 数据与 $336\text{px}$ 下，6B 视觉塔虽然赢了 MME 和 POPE，但在考小字阅读的 **TextVQA 上反而以 58.7 略逊于 CLIP-L$_{336}$ 的 61.3**。这说明如果不突破 $336 \times 336$ 分辨率天花板，光把 ViT 参数堆大 20 倍也救不了模糊的像素细节（后续由动态 $448 \times 448$ 高清分块解决）。
3. **预训练复现门槛极高**：Stage 1 在 640 张 A100 上跑了 49.8 亿图文对（175K 步），普通高校与机器人实验室完全无法从头复现预训练，只能作为下游使用者调用其开源视觉权重。

---

## 技术谱系与导读关联

- **教程主线位置**：横跨 **[Ch08: VLM 地基 (I)——CLIP](../guide/ch08-clip.md)** 与 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)**，是开源社区将对比学习视觉基座推向 6B 旗舰尺度并打通生成式对话的分水岭。
- **前后演进脉络**：
  - **上游继承**：对比目标承接 [CLIP](/papers/clip/) 与 [EVA-CLIP](/papers/eva-clip/)，Stage 2 三项复合损失（ITC + ITM + ITG）直接借鉴 [BLIP-2](/papers/blip-2/)，Stage 3 直连模式对齐 [LLaVA-1.5](/papers/llava-1-5/)。
  - **同门自我革命**：初代 InternVL（证实在视觉塔扩至 6B 的巨大价值，但暴露出 8B QLLaMA 太重且 $336\text{px}$ 分辨率不足）$\rightarrow$ **[InternVL 2.5](/papers/internvl-2-5/)**（砍掉 QLLaMA 回归 2 层 MLP + 动态 $448\times 448$ 切块 + Pixel Unshuffle $4\times$ 压缩 + $\sqrt{l}$ 损失重加权，一举冲破 MMMU 70 分大关）。
  - **具身智能意义**：`InternViT-6B` 极强的稠密像素分割能力（ADE20K 47.2 mIoU）及其蒸馏版 `InternViT-300M`，为后续具身三维感知（**[Ch18](../guide/ch18-multimodal.md)**）与国产开源 VLA 策略提供了兼顾开放词汇语义与精细边界定位的视觉主干。

---

## 原文信息

- **论文标题**：InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- **作者**：Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, Bin Li, Ping Luo, Tong Lu, Yu Qiao, Jifeng Dai（OpenGVLab 上海人工智能实验室、南京大学、香港大学、清华大学、中国科学技术大学等）
- **发表会议**：CVPR 2024
- **论文与代码**：[arXiv:2312.14238](https://arxiv.org/abs/2312.14238) ｜ [GitHub](https://github.com/OpenGVLab/InternVL)

```bibtex
@inproceedings{chen2024internvl,
  title     = {InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks},
  author    = {Chen, Zhe and Wu, Jiannan and Wang, Wenhai and Su, Weijie and Chen, Guo and Xing, Sen and Zhong, Muyan and Zhang, Qinglong and Zhu, Xizhou and Lu, Lewei and Li, Bin and Luo, Ping and Lu, Tong and Qiao, Yu and Dai, Jifeng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}
```
