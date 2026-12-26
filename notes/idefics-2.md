---
title: What matters when building vision-language models?
slug: idefics-2
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2405.02246'
venue: NeurIPS
year: 2024
era: frontier
num: 137
generated_at: 2026-07-01T00:00:00.000Z
---

# Idefics2: What matters when building vision-language models?

## 核心贡献（TL;DR）

针对多模态大模型社区长期缺乏严格单变量对照实验的问题，HuggingFace 团队在固定算力与数据控制变量下系统消融了 VLM 架构、连接器池化与训练稳定性，给出三条里程碑式结论：(1) **架构优劣随骨干是否冻结而反转**——冻结骨干时交叉注意力（Flamingo 式）更强，但借助 **LoRA 放开骨干联合训练**后，全自回归拼接（LLaVA 式）反超且参数更省；(2) **NaViT 原生宽高比可变分辨率（最高 $980 \times 980$）+ Perceiver Resampler 学习式池化**可将每张图的视觉 token 从数百上千个极致压缩至 **64 个**（开启 $4+1$ 切图时为 **320 个**），不仅推理提速数倍，平均准确率反而提升 **+8.5 分**；(3) 汇总全部准则并开源 50 个数据集构成的 **The Cauldron** 指令集，训出的 **Idefics2-8B** 以不到对手 $1/9 \sim 1/45$ 的视觉 token 数全面击败 LLaVA-NeXT-13B（2,880 token）与 MM1-Chat-7B（720 token）。

---

## 场景与核心痛点

当研究者想要搭建一个既能吃多页图文交错文档（或机器人连续多帧观测）、又能跑在单张消费级显卡上的视觉语言模型时，立刻会面临一连串互相打架的设计抉择：

1. **交叉注意力 vs 全自回归拼接悬而未决**：[Flamingo](/papers/flamingo/)（以及初代 IDEFICS-1）冻结语言主干，在层间插入门控交叉注意力（Gated Cross-Attention）；[LLaVA](/papers/llava/) 则用简单 MLP 把图像块当成词元拼进输入序列并微调语言主干。此前两派各自换用不同的视觉塔、不同的 LLM 与不同的私有数据报分，谁也没在严格同条件下比过优劣。
2. **全自回归模型放开双骨干极易训练崩溃**：社区不少早期实验声称“解冻视觉编码器会导致 VLM 性能暴跌”，原因不明，迫使大量工作死锁视觉塔，限制了细粒度 OCR 与非正方形画面的适配。
3. **单图视觉 Token 膨胀挤占多图上下文**：主流模型默认“视觉 token 越多越清晰”——[DeepSeek-VL](/papers/deepseek-vl/) 每图占 576 token，LLaVA-NeXT 高达 **2,880 token**。一旦输入变成网页图文交错长文档（如 [OBELICS](/papers/obelics/) 中一篇含 5～10 张插图的文章）或机器人过去 10 步的相机序列，几万个视觉 token 会瞬间把显存与吞吐量拖垮。

Idefics2 的定位非常清晰：**先做一套一次只改一个变量的“消融裁判实验”，找出真正决定 VLM 上限与效率的关键旋钮，再照方抓药训出全开源的 8B 标杆模型。**

---

## 方法拆解

### 1. NaViT 原生宽高比动态分块与二维位置插值（§3.2–§4.1）

传统 ViT 强制把所有输入图像裁剪或拉伸成固定正方形（如 $224 \times 224$ 或 $384 \times 384$），遇到细长票据或宽屏网页截图就会引发严重的文字几何畸变。Idefics2 借鉴 **NaViT（Patch n' Pack）** 策略改造 **SigLIP-SO400M/14**（隐藏维 $d _{v} = 1152$，patch 大小 $P = 14$）：

- **输入与动态网格切分**：给定任意原始尺寸 $H _{0} \times W _{0}$ 的图像，保持原始宽高比不变，在不超过最大像素预算（预训练阶段二及微调阶段上限为 $980 \times 980$ 像素，下限 $378 \times 378$）的前提下将高宽缩放对齐至 $14$ 的整数倍 $H \times W$，切分为可变数量的二维 patch 网格：
  $$R = \frac{H}{14}, \quad C = \frac{W}{14}, \qquad N _{\text{patch}} = R \times C \in [729,\; 4{,}900]$$
- **二维连续位置编码插值**：SigLIP 预训练位置编码定义在固定的二维归一化网格上。面对任意长宽比 $(R, C)$，Idefics2 按各自轴向的归一化连续坐标 $(u _{r}, v _{c}) = \big(\frac{r}{R}, \frac{c}{C}\big) \in [0, 1]^{2}$ 对预训练二维位置编码做双线性插值，再配合视觉塔上的 **LoRA** 轻量微调，使编码器无损适应长条图、宽屏图与高清扫描件。

### 2. MLP + Perceiver Resampler 学习式池化压至 64 Token（§3.1–§3.2）

如果把最多 $4{,}900$ 个原始视觉 patch 直接送进 **Mistral-7B-v0.1**（隐藏维 $d = 4096$），单张图就要消耗近 5K 上下文。Idefics2 设计了“**两层 MLP 升维 + 6 层 Perceiver Resampler 交叉注意力池化**”连接器：

```
原始图像 I (保持原生宽高比, 最高 980×980 等效面积)
        │
        ▼ 按 14×14 无畸变切块 + 2D 插值位置编码
[SigLIP-SO400M + LoRA]
        │ 可变长度特征 Z_v ∈ R^(N_patch × 1152), 例如 N_patch = 729 ~ 4900
        ▼
[2-Layer MLP 模态投影] (1152 → 4096)
        │ Z̃_v ∈ R^(N_patch × 4096)
        ▼
[Perceiver Resampler] (L_p = 6 层, M = 64 个可学习潜查询向量 Q_0 ∈ R^(64×4096))
  每层用 Q_(l-1) 作 Query, 拼接 [Z̃_v ; Q_(l-1)] 作 Key/Value 做交叉注意力浓缩
        │
        ▼ 恒定长度输出!
  单图模式: H_v ∈ R^(64 × 4096)          ──► 仅 64 个视觉 tokens!
  切图模式 (4 子图 + 1 全局图): 5 × 64   ──► 共 320 个视觉 tokens!
        │  与文本词嵌入直接拼接 (全自回归架构)
        ▼
[Mistral-7B-v0.1 + LoRA / DoRA] ──► 自回归生成文本回答
```

其核心数学变换分为两步：

1. **模态维度对齐**：先用带激活函数的 MLP 将 $N _{\text{patch}}$ 个视觉向量投射到语言模型的隐藏维度 $d = 4096$：
   $$\tilde{\mathbf{Z}} _{v} = \text{MLP}(\mathbf{Z} _{v}) \in \mathbb{R}^{N _{\text{patch}} \times d}$$
2. **Perceiver 潜查询交叉注意力浓缩**：引入固定 $M = 64$ 个可学习潜查询向量 $\mathbf{Q} _{0} \in \mathbb{R}^{64 \times d}$，在 $L _{p} = 6$ 层 Transformer 块中迭代提纯视觉信息——每一层以当前潜状态 $\mathbf{Q} _{\ell-1}$ 作为 Query，以**视觉特征与当前潜状态的拼接矩阵**作为 Key 和 Value（原文采用 Perceiver Resampler 标准拼接设计，兼顾跨模态提取与潜查询间自交互）：
   $$\mathbf{K} _{\ell} = \mathbf{V} _{\ell} = \text{Concat}\big(\tilde{\mathbf{Z}} _{v},\; \mathbf{Q} _{\ell-1}\big) \in \mathbb{R}^{(N _{\text{patch}} + 64) \times d}$$
   $$\hat{\mathbf{Q}} _{\ell} = \mathbf{Q} _{\ell-1} + \text{MHA}\big(\text{LN}(\mathbf{Q} _{\ell-1}),\; \text{LN}(\mathbf{K} _{\ell}),\; \text{LN}(\mathbf{V} _{\ell})\big), \qquad \mathbf{Q} _{\ell} = \hat{\mathbf{Q}} _{\ell} + \text{FFN}\big(\text{LN}(\hat{\mathbf{Q}} _{\ell})\big)$$
   最终无论原图切出 729 个还是 4,900 个 patch，输出恒为 $\mathbf{H} _{v} = \mathbf{Q} _{6} \in \mathbb{R}^{64 \times 4096}$。

- **推理时算力旋钮——高分辨率切图（Image Splitting）**：在指令微调阶段对 50% 样本开启 $2 \times 2$ 切分——将原图切为 $4$ 张高清局部子图，连同 $1$ 张缩放后的全局原图共 $5$ 幅视图分别独立过编码器与 Perceiver。
- **最小算例（压缩倍率与多图上下文容量账本）**：
  - **单图默认档**：一张 $980 \times 980$ 高清图在 ViT 内部精细提取 $70 \times 70 = 4{,}900$ 个局部 patch 特征，经 Perceiver 浓缩为 **$64$ 个 token**，**序列压缩比高达 $4900 / 64 = 76.56\times$**；在 8K 上下文窗口内可一次性塞入 **超过 100 张图片** 做多图少样本上下文学习（In-Context Learning）！
  - **高清 OCR 切图档**：$4$ 张局部子图 + $1$ 张全局图 $= (4 + 1) \times 64 = 320$ 个视觉 token。即便开启高清切图，送入 LLM 的 token 数也仅为 LLaVA-NeXT-13B（2,880 token）的 **$1/9$**、仅为 [DeepSeek-VL](/papers/deepseek-vl/)（576 token）的 **55.6%**，且同一份模型权重可在推理时自由切换 64 或 320 token 模式。

### 3. LoRA / DoRA 稳住全自回归训练与三阶段数据配方（§3.1, §4）

论文发现直接全参数解冻“SigLIP + Mistral-7B”全自回归结构会导致梯度剧烈震荡发散（调小学习率或分步解冻均无法根治）。作者在视觉塔与语言主干的所有线性层权重 $\mathbf{W} _{0} \in \mathbb{R}^{d _{\text{out}} \times d _{\text{in}}}$ 上挂载低秩更新（预训练用 **LoRA**，指令微调升级为分解幅度与方向的 **DoRA**）：

$$\mathbf{W}' = \mathbf{W} _{0} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}, \qquad \mathbf{A} \in \mathbb{R}^{r \times d _{\text{in}}},\; \mathbf{B} \in \mathbb{R}^{d _{\text{out}} \times r} \quad (r \ll \min(d _{\text{in}}, d _{\text{out}}))$$

训练全程分三步走：(1) **预训练阶段一**（低分辨率上限 $384\text{px}$，大 batch size 2048 快速学图文交错文档 [OBELICS](/papers/obelics/) [3.5 亿图 / 115B 文本 token] 与 LAION-COCO 合成长描述）；(2) **预训练阶段二**（分辨率上限拉满至 $980\text{px}$，混入 19M OCR-IDL 与 18M PDFA 文档页专攻密集小字）；(3) **指令微调（The Cauldron）**：汇编并清洗 **50 个公开视觉-语言数据集**（涵盖通用 VQA、图表、表格、文档、数学几何、两图找不同、网页截图转 HTML 代码）共数百万问答对，配合 DoRA 与 NEFTune 噪声正则微调（推理时 LoRA/DoRA 权重直接合并回 $\mathbf{W} _{0}$，**零额外推理延迟**）。

---

## 关键实验与消融

### 1. 三组决定架构走向的受控单变量消融（原文 §3，4 基准零样本均分）

| 实验组 | 对比变量 | 设置 A | 设置 B | 平均分变化与硬核结论 |
| :--- | :--- | :--- | :--- | :--- |
| **消融 1：升级大脑 vs 升级眼睛** | LLM 升级 vs ViT 升级 | LLaMA-1-7B $\to$ Mistral-7B (**62.5 $\to$ 67.6**) | CLIP-ViT-H $\to$ SigLIP-SO400M (+3.3) | **语言主干增益（+5.1）> 视觉编码器增益（+3.3）**；且盲目换 11 倍大的 EVA-CLIP-5B 并无额外提升 |
| **消融 2：架构 $\times$ 冻结策略反转** | 冻结骨干 vs LoRA 放开骨干 | **冻结骨干**：交叉注意力 **66.7** > 全自回归(含Perceiver) **60.3** > 无Perceiver **51.8** | **LoRA 解冻骨干**：**全自回归 69.5** > 交叉注意力 **67.3** | 解冻后全自回归暴涨 **+9.2～+12.9 分**一举反超交叉注意力（后者仅 +0.6 且多出 1.3B 参数与 10% 推理开销） |
| **消融 3：Perceiver 视觉 Token 压缩** | 每图保留 token 数 $M$ | 不池化直接投影（**729 tokens**）：基线 | Perceiver 压至 **64 tokens**（**+8.5 分**，达 71.7）vs **128 tokens**（71.2） | **少而精胜过多而杂**：64 个潜查询浓缩特征不仅省算力，准确率反而大涨 8.5 分；翻倍到 128 token 无增益 |
| **消融 4：文档阅读协同条件** | 分辨率 $\times$ PDF OCR 数据 | 无 PDF 数据：$384\text{px}$ DocVQA **22.6** $\to$ $768\text{px}$ **42.9** | $768\text{px}$ + 加入 PDF OCR 预训练数据：**49.9** | 光提分辨率不够，必须同步喂入海量 PDF OCR 数据才能解锁细粒度读字能力 |

### 2. Idefics2-8B 与同代高 Token 开源旗舰正面对比（原文 Table 1）

| 模型 | 总参数量 | 每图视觉 Token 数 | MMMU (大学多学科) | MathVista (视觉数学) | TextVQA (自然场景读字) | MMBench (综合评测) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LLaVA-NeXT-13B | 13B | 2,880 | 36.2 | 35.3 | 67.1 | 70.0 |
| DeepSeek-VL-7B | 7B | 576 | 36.6 | 36.1 | 64.4 | 73.2 |
| MM1-Chat-7B | 7B | 720 | 37.0 | 35.9 | 72.8 | 72.3 |
| **Idefics2-8B（单图不切分）** | **8B** | **64** | **43.5** | **51.6** | 70.4 | **76.8** |
| **Idefics2-8B（开启 4+1 切图）** | **8B** | **320** | 43.0 | 51.4 | **73.0** | 76.7 |

- **效率与推理双杀**：仅用 **64 个视觉 token**（不到 LLaVA-NeXT-13B 的 **$1/45$**），Idefics2-8B 就在 MathVista 上领先同代 7B–13B 模型 **+15.5 分以上**（51.6 vs 36.1），在 MMMU 上领先 **+6.5 分**（43.5 vs 37.0）；开启 320 token 切图旋钮后，读字任务 TextVQA 进一步从 $70.4$ 推高至 **$73.0$**（微调完在 DocVQA 上亦达 ~74% 量级）。

---

## 失效边界与工程代价

1. **64-Token 全局瓶颈对机器人精细空间坐标回归的致命损伤**：这是把 Idefics2 迁移到具身操作（VLA）时最核心的架构警示！Perceiver Resampler 用 64 个全局潜查询对全图数千个 patch 做全局交叉注意力汇聚，虽极度擅长提炼语义与文字摘要，却**打乱了二维网格与物理像素坐标之间的一一局部对应关系**。斯坦福/伯克利团队在同期 **[OpenVLA](/papers/openvla/)**（及 Prismatic VLMs）中做过专门对照：在机械臂末端 6-DoF 精密抓取任务上，**带 Perceiver / Q-Former 瓶颈池化的 VLM 显著弱于保留完整二维 patch 网格的 LLaVA 式直接 MLP 投影**（为此 HuggingFace 自己在下一代 Idefics3 中也放弃了 Perceiver 64-token 瓶颈，改用无损空间重排的 Pixel Shuffle！）。
2. **切图模式下视觉编码器前端算力放大 5 倍**：开启 320 token 切图虽然让 LLM 端依然轻量，但前端 400M 的 SigLIP-SO400M 必须对 4 张高分辨率子图 + 1 张全局图重复跑 5 次视觉编码，在端侧 GPU 上视觉前端会反过来成为吞吐瓶颈。
3. **短答案刷榜格式与人类对话体验冲突**：The Cauldron 中包含大量单个词或单个数字的标准学术 VQA 数据，导致 `Idefics2-instruct` 默认回复极其惜字如金（甚至影响人类主观对话偏好），团队不得不额外用 ShareGPT4V 与 LLaVA-Conv 再微调出一个专门陪聊的 `Idefics2-chatty` 分支——暴露出字面匹配评测指标与自然交互之间的固有张力。
4. **6,000 步小规模消融的外推局限**：论文诚实指出，前期架构消融受预算所限仅跑 6,000 步并在 4 个基准上测均分；在万亿级 token 原生多模态训练或极密表格排版定位任务上，“超过 64 个视觉 token 无益”的结论并不总是成立。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)**，为 Ch09 讨论的“Flamingo 交叉注意力 vs BLIP-2 重采样 vs LLaVA 全自回归拼接”三大路线之争提供了迄今最严谨的单变量实验判决书。
- **前后演进脉络**：
  - **上游组件与数据**：视觉端基于 **[Ch08](../guide/ch08-clip.md)** 的 [SigLIP](/papers/siglip/)，预训练图文交错网页语料直接来自同团队构建的 [OBELICS](/papers/obelics/)；其发布的 **The Cauldron** 指令集随后被 [LLaVA-OneVision](/papers/llava-onevision/) 等众多开源旗舰直接吸纳。
  - **横向路线碰撞**：与完全不池化/双线性池化的 [LLaVA-OneVision](/papers/llava-onevision/)、原生可变分辨率不池化的 [Pixtral 12B](/papers/pixtral-12b/)、以及用 Pixel Unshuffle 做 $4\times$ 局部无损折叠的 [InternVL 2.5](/papers/internvl-2-5/) 形成鲜明对照。
  - **具身智能交叉印证**：阅读 **[Ch12: OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)** 与 [RoboFlamingo](/papers/roboflamingo/) 时，可将本篇的 Perceiver 64-token 压缩与 OpenVLA 的无池化空间网格并排对比——看清“语义问答最优压缩”与“物理动作空间保真”之间的分界线。

---

## 原文信息

- **论文标题**：What matters when building vision-language models?
- **作者**：Hugo Laurençon, Léo Tronchon, Matthieu Cord, Victor Sanh（Hugging Face, Sorbonne Université）
- **发表会议**：NeurIPS 2024
- **论文与资源**：[arXiv:2405.02246](https://arxiv.org/abs/2405.02246) ｜ [Idefics2-8B 模型权重](https://huggingface.co/HuggingFaceM4/idefics2-8b) ｜ [The Cauldron 数据集](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron)

```bibtex
@inproceedings{laurencon2024idefics2,
  title     = {What matters when building vision-language models?},
  author    = {Lauren{\c{c}}on, Hugo and Tronchon, L{\'e}o and Cord, Matthieu and Sanh, Victor},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}
```
