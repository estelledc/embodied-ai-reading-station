---
title: "DeepSeek-VL: Towards Real-World Vision-Language Understanding"
slug: deepseek-vl
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.05525"
venue: arXiv
year: 2024
era: classic
num: 128
generated_at: 2026-07-01
---

# DeepSeek-VL: Towards Real-World Vision-Language Understanding

## 核心贡献（TL;DR）

针对单塔 CLIP/SigLIP 视觉编码器分辨率低、丢失像素级几何边缘，以及多模态微调极易冲垮语言基座推理能力两大顽疾，DeepSeek-VL（1.3B / 7B）提出了两项核心工程设计：(1) **SAM-B + SigLIP-L 混合双流视觉编码器**，将 $1024 \times 1024$ 高清细节特征与 $384 \times 384$ 全局语义特征在空间网格上一一对齐并沿通道拼接为固定 **576 个双流融合视觉 token**；(2) **从纯文本暖启动渐进过渡至 70% 多模态 : 30% 纯文本的三阶段训练法**，结合基于真实用户场景分类法（Use-Case Taxonomy）构建的发票、图表、PDF 与 UI 截图语料，在同尺寸开源模型中刷新 OCR 与综合感知上限（7B 版 MMBench **73.2**、POPE **88.1**、OCRBench **456**），同时让纯文本推理指标实现零退化乃至微幅反超。

---

## 场景与核心痛点

当视觉语言模型从干净的 COCO 自然照片走向真实办公桌面与机器人作业现场时，面对的往往是密密麻麻的购物小票、跨栏 PDF 折线图、App 控制面板截图或贴满细小警示标签的工业机柜。

2024 年初的主流开源 VLM（如 [LLaVA-1.5](/papers/llava-1-5/)、InstructBLIP）在这些真实场景中普遍暴露出三重短板：

1. **单一对比学习视觉塔存在“高清细节盲区”**：以 [CLIP](/papers/clip/) 和 [SigLIP](/papers/siglip/) 为代表的视觉编码器输入分辨率固定在 $224 \times 224$ 或 $384 \times 384$，且预训练目标只要求全局图文语义匹配——这不仅导致密集小字与细线条在缩放中糊成一团，还会产生著名的“CLIP 盲对（CLIP-blind pairs）”现象（两张空间几何构图截然不同、但包含相似语义元素的图像被编码成几乎重合的向量）。
2. **高分辨率直接入模引发 Token 爆炸**：若直接拿 $1024 \times 1024$ 图像按 $16 \times 16$ 切块送入 LLM，单张图就会产生 $64 \times 64 = 4{,}096$ 个视觉 token，单轮推理显存与延迟令 1.3B/7B 轻量部署失去意义。
3. **“学看图变哑巴”的多模态—语言跷跷板**：若在联合训练阶段喂入 100% 图文数据，由于大多数图文描述句式单一、逻辑深度远浅于纯文本代码与数学语料，语言主干的原有推理能力（MMLU、HellaSwag 等）会发生断崖式下跌。

DeepSeek-VL 的破局思路是：**视觉端用“微距分割编码器（SAM-B）+ 广角语义编码器（SigLIP-L）”双塔并行并在特征层空间对齐压缩至 576 token；训练端用“纯文本领跑、渐进混入多模态”的配比护城河锁住语言智商。**

---

## 方法拆解

### 1. SAM-B + SigLIP-L 混合视觉编码器与 $1024 \times 1024 \to 576$ 变换公式（§3.1）

DeepSeek-VL 将同一张原始输入图像同时送入两条分辨率与预训练归纳偏置完全互补的视觉支路，最终在 $24 \times 24 = 576$ 的空间网格上完成逐位置通道拼接：

```
                     原始输入图像 I
            ┌──────────────┴──────────────┐
            ▼ (缩放到 384×384×3)           ▼ (高清缩放到 1024×1024×3)
   ┌────────────────────┐        ┌────────────────────────┐
   │  SigLIP-L (patch16)│        │ SAM-B ViTDet (patch16) │
   │  全局高层语义支路   │        │ 像素级边缘与局部细节支路 │
   └────────┬───────────┘        └───────────┬────────────┘
            │ 24×24×1024                     │ 64×64×256
            │                                ▼ 双线性插值放大网格
            │                           96×96×256
            │                                │
            │                                ▼ 两层 stride=2 卷积降采样
            │                           24×24×1024
            ▼ 展平                           ▼ 展平
     Z_sem ∈ R^(576×1024)             Z_det ∈ R^(576×1024)
            └──────────────┬─────────────────┘
                           ▼ 逐空间位置沿通道维拼接 (Channel Concat)
                    Z_hybrid ∈ R^(576×2048)
                           │
                           ▼ 混合两层 MLP 适配器 (分路 LN + GELU 投影)
                     H_v ∈ R^(576×d_LLM)
                           │  与文本嵌入拼接
                           ▼
             [DeepSeek-LLM 1.3B (d=2048) / 7B (d=4096)]
```

各步张量维度变换与数学形式如下：

1. **低分辨率全局语义支路（SigLIP-L）**：图像缩放至 $\mathbf{I} _{\text{LR}} \in \mathbb{R}^{384 \times 384 \times 3}$，经 patch 大小为 $16 \times 16$ 的 SigLIP-L 提取 $(384 / 16) \times (384 / 16) = 24 \times 24$ 特征图，展平得到语义特征矩阵：
   $$\mathbf{Z} _{\text{sem}} = \text{Flatten}\big(g _{\text{SigLIP}}(\mathbf{I} _{\text{LR}})\big) \in \mathbb{R}^{576 \times 1024}$$
2. **高分辨率局部细节支路（SAM-B）**：图像保持高分辨率 $\mathbf{I} _{\text{HR}} \in \mathbb{R}^{1024 \times 1024 \times 3}$，送入基于 ViTDet 架构预训练的分割编码器 **SAM-B**（patch 大小 $16 \times 16$），首先输出高密度的局部特征图：
   $$\mathbf{F} _{\text{SAM}} = g _{\text{SAM}}(\mathbf{I} _{\text{HR}}) \in \mathbb{R}^{64 \times 64 \times 256} \quad \left(\frac{1024}{16} = 64\right)$$
   由于 $64$ 不是目标网格尺寸 $24$ 的整数倍，论文先通过二维双线性插值将特征图上采样至 $96 \times 96 \times 256$，再连续通过**两层步长 $\text{stride} = 2$ 的二维卷积层**（通道数依次扩展 $256 \to 512 \to 1024$），精确压缩到 $96 / 2 / 2 = 24$ 的空间分辨率：
   $$\hat{\mathbf{F}} _{\text{SAM}} = \text{Conv2d} _{s=2}^{(2)}\Big(\text{Conv2d} _{s=2}^{(1)}\big(\text{Interp} _{96\times 96}(\mathbf{F} _{\text{SAM}})\big)\Big) \in \mathbb{R}^{24 \times 24 \times 1024}$$
   展平后得到与语义支路空间位置严格一一对应的细节特征 $\mathbf{Z} _{\text{det}} = \text{Flatten}(\hat{\mathbf{F}} _{\text{SAM}}) \in \mathbb{R}^{576 \times 1024}$。
3. **双流通道融合与混合 MLP 适配器（Hybrid VL Adaptor）**：将两路特征沿特征通道维拼接为 2048 维向量，为了平衡两套预训练模型特征范数的巨大差异，先对高低分辨率两半通道分别做独立投影/归一化，再合流通过带 GELU 激活的两层 MLP 映射至 DeepSeek-LLM 的词向量维度 $d _{\text{LLM}}$（1.3B 模型 $d _{\text{LLM}} = 2048$，7B 模型 $d _{\text{LLM}} = 4096$）：
   $$\mathbf{Z} _{\text{hybrid}} = \text{Concat}\big(\mathbf{Z} _{\text{sem}},\; \mathbf{Z} _{\text{det}}\big) \in \mathbb{R}^{576 \times 2048}, \qquad \mathbf{H} _{v} = \mathbf{W} _{2}\,\text{GELU}\big(\mathbf{W} _{1}\mathbf{Z} _{\text{hybrid}} + \mathbf{b} _{1}\big) + \mathbf{b} _{2} \in \mathbb{R}^{576 \times d _{\text{LLM}}}$$
4. **最小算例（空间压缩比与信息保真账本）**：
   - 若把 SAM-B 产出的 $64 \times 64 = 4{,}096$ 个高清 patch 直接投影进 LLM，视觉序列长度是 [LLaVA-1.5](/papers/llava-1-5/)（576 token）的 **$7.11$ 倍**，自注意力计算开销暴增 **$50.6$ 倍**。
   - 经 `64×64 → 插值 96×96 → 两级 stride-2 卷积 → 24×24` 变换后，**每一个输出的 $1024$ 维细节 token 实际上聚合了原图 $(1024 / 24) \times (1024 / 24) \approx 42.7 \times 42.7$ 像素区域内的高频笔画与边缘信息**，而送入 LLM 的总视觉 token 数被严格锁死在 **576 个**——用和 LLaVA-1.5 完全相同的 LLM 序列长度，白赚了 $1024 \times 1024$ 分辨率的微观文字与边界感知力。

### 2. 三阶段训练与多模态暖启动护语言机制（§3.2–§3.3）

DeepSeek-VL 基于自家预训练的 **DeepSeek-LLM-1.3B**（约 500B 文本 token 预训练）与 **DeepSeek-LLM-7B**（约 2T 文本 token 预训练）构建，通过三阶段课程与模态配比暖启动破解“多模态伤语言”难题：

| 阶段 | 训练数据配方 | SigLIP-L ($384^2$) | SAM-B ($1024^2$) | 混合 MLP 适配器 | DeepSeek-LLM | 关键机制说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 1：VL 适配器预热** | 约 1.25M ShareGPT4V 图文对 + 约 2.5M 文档/图表/OCR 渲染图 | 冻结 | 冻结 | **可训练** | 冻结 | 先让卷积下采样层与双路 MLP 在不扰动 LLM 的前提下对齐词嵌入空间 |
| **Stage 2：联合视觉-语言预训练** | 大规模图文交错文档、PDF、表格、网页代码 + 纯文本预训练语料 | 冻结 | 冻结 | **可训练** | **可训练** | **模态比例暖启动**：从 **100% 纯文本**起步，平滑拉升并稳定在 **70% 多模态 : 30% 纯文本 token**（对 1.3B 小模型额外混入少量指令数据稳住收敛） |
| **Stage 3：监督指令微调（SFT）** | 基于真实用户场景分类法（Use-Case Taxonomy）收集的多模态指令 + DeepSeek 纯文本 SFT 数据 | **解冻微调** | **保持冻结** | **可训练** | **可训练** | 仅对助手回答与结束符算交叉熵损失；SAM-B 因 $1024^2$ 高分辨率特征图激活显存过大而保持冻结 |

- **真实世界场景分类法（Use-Case Taxonomy）**：不同于只按学术公开集拼盘的做法，团队整理了真实用户在 GPT-4V / Gemini 上的高频提问截图，归纳出识别、转换（截图转代码/Markdown）、图表分析、常识推理、UI 导航等完整场景树，既按此比例配平 Stage 3 训练语料，又单独划出人工精标的真实场景测试集避免过拟合刷榜。

---

## 关键实验与消融

### 1. 同尺寸开源多模态基准与端侧小模型表现（原文 Table 2–Table 4）

| 模型 | 参数规模 | 视觉 Token 数 | MMBench (EN) | MMBench-CN | SeedBench | POPE (抗幻觉) | MathVista | MMMU | OCRBench (满分1000) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LLaVA-1.5-7B | 7B | 576 | 64.3 | 58.3 | 66.1 | 85.9 | 25.5 | 35.3 | 318 |
| LLaVA-1.5-13B | 13B | 576 | 67.7 | 63.6 | 68.2 | 85.9 | 27.6 | 36.4 | 337 |
| Qwen-VL-Chat | 7B | 256 | 60.6 | 56.7 | 58.2 | — | — | 35.9 | 488 |
| CogVLM-17B | 17B | 1225 | 65.8 | 55.9 | 68.8 | 87.9 | 34.5 | 32.1 | **590** |
| **DeepSeek-VL-1.3B** | **1.3B** | **576** | **64.6** | 62.9 | 66.0 | **87.6** | **34.8** | **32.2** | **409** |
| **DeepSeek-VL-7B** | **7B** | **576** | **73.2** | **72.8** | **70.4** | **88.1** | **36.1** | **36.6** | **456** |

- **核心数字解读**：
  1. **混合双塔显著抬升 OCR 与抗幻觉能力**：在保持 **576 个视觉 token** 与 LLaVA-1.5 完全相同的前提下，DeepSeek-VL-7B 将 OCRBench 从 LLaVA-1.5-13B 的 337 大幅拉升至 **456（+119 分）**，MMBench 领先 13B 对手 **5.5 分**（73.2 vs 67.7），POPE 幻觉抑制达 **88.1**。
  2. **1.3B 极轻量档越级挑战 7B**：仅 13 亿参数的 `DeepSeek-VL-1.3B` 在 MMBench（64.6 vs 64.3）、MathVista（34.8 vs 25.5）和 OCRBench（409 vs 318）上直接反超了 `LLaVA-1.5-7B`，非常适合板载显存受限的边缘机器人终端。

### 2. 模态配比暖启动与混合编码器消融（原文 §4.3）

- **单塔 vs 混合双塔消融**：仅用 SigLIP-L（$384^2$）时全局语义尚可但密集文档/OCR 与细粒度视觉定位显著掉分；单独用 SAM-B（$1024^2$）则因缺乏开放词汇语义预训练而在常识 VQA 上崩溃；两者在 $24 \times 24$ 网格通道融合后实现了无短板互补。
- **“多模态 : 纯文本”配比跷跷板实验**：
  - 若 Stage 2 采用 `100% 多模态 : 0% 纯文本`，纯语言基准（MMLU、HellaSwag、GSM8K、AGIEval）迅速大幅滑坡；
  - 采用**纯文本暖启动 $\to$ 70% 多模态 : 30% 纯文本**稳态训练后，DeepSeek-VL-7B 在 **HellaSwag 上取得 68.4**（与纯语言基座 DeepSeek-7B 的 **68.5** 几乎分毫不差），且在 **MMLU 与 AGIEval 上反而微幅超过纯文本基座**——证明结构化图表、逻辑文档与纯文本按 7:3 协同训练不仅能护住语言能力，还能反哺通用逻辑推理。

---

## 失效边界与工程代价

1. **双视觉塔的前向计算与显存不对称开销**：虽然送入 LLM 的视觉 token 被压到了 576 个，但前端必须同时跑完一个 $384 \times 384$ 的 SigLIP-L 和一个 **$1024 \times 1024$（4,096 个 patch 全注意力）的 SAM-B**。高分辨率分支巨大的中间激活显存甚至迫使团队在 Stage 3（7B 版动用 64 节点 $\times$ 8 张 A100 训练约 5 天）中全程冻结 SAM-B；在边缘端（如 Jetson Orin）部署 1.3B 模型时，前端视觉双塔的耗时占比会显著高于单塔方案。
2. **固定正方形缩放对极端长宽比画面的几何扭曲**：不同于动态分块（[InternVL 2.5](/papers/internvl-2-5/)）或原生可变长宽比（[Pixtral 12B](/papers/pixtral-12b/)），DeepSeek-VL 仍将原图统一放缩/填充到正方形 $1024 \times 1024$ 再压成 $24 \times 24$ 网格。遇到手机超长滚动截屏或自动驾驶超宽环视拼接图时，有效短边像素密度仍会被严重稀释（这也是同团队后续 DeepSeek-VL2 改用动态分块 + MoE 的直接原因）。
3. **高阶跨学科推理受限于 7B 基座容量**：7B 版在大学多学科推理 MMMU（36.6%）与视觉数学 MathVista（36.1%）上虽领先同代 7B 模型，但距离 70B+ 旗舰（如 [LLaVA-OneVision](/papers/llava-onevision/)-72B 或 [InternVL 2.5](/papers/internvl-2-5/)-78B）仍有 20～35 个百分点的容量鸿沟。
4. **面向具身操作的缺失环节**：模型本质是静态单图/多图理解器，未内置多帧历史状态记忆（对比 [RoboFlamingo](/papers/roboflamingo/) 的显式 LSTM 头），也没有三维深度标定与连续动作回归头；但“SigLIP 语义塔 + 高几何精度视觉塔沿通道拼接”这一设计范式，与同期机器人模型 **[OpenVLA](/papers/openvla/)（SigLIP + DINOv2 双塔通道拼接）** 在工程原理上高度殊途同归。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)**，展示了如何把 LLaVA 的全自回归投影架构改造为抗真实场景噪声、兼顾高清局部细节且不伤语言能力的实用基座。
- **双塔视觉前端与具身 VLA 的直接映射**：向上溯源至 **[Ch08: CLIP](../guide/ch08-clip.md)** 与 [SigLIP](/papers/siglip/)，向下直接呼应 **[Ch12: OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)**——[OpenVLA](/papers/openvla/) 通过消融发现“SigLIP（管语义指代）+ DINOv2（管空间几何定位）”通道拼接能显著提升机械臂抓取精度，而 DeepSeek-VL 用“SigLIP-L + SAM-B”在真实办公与局部定位场景独立验证了完全相同的**双视觉归纳偏置互补律**。
- **横向高分辨率路线对照**：固定 token 双塔融合（本篇，576 token）vs Perceiver 池化重采样（[Idefics2](/papers/idefics-2/)，64/320 token）vs 动态分块 + Pixel Unshuffle（[InternVL 2.5](/papers/internvl-2-5/)，$256 \times N$ token）vs 原生 2D-RoPE 可变网格（[Pixtral 12B](/papers/pixtral-12b/)）。

---

## 原文信息

- **论文标题**：DeepSeek-VL: Towards Real-World Vision-Language Understanding
- **作者**：Haoyu Lu, Wen Liu, Bo Zhang, Bingxuan Wang, Kai Dong, Bo Liu, Jingxiang Sun, Tongzheng Ren, Zhuoshu Li, Hao Yang, Yaofeng Sun, Chengqi Deng, Hanwei Xu, Zhenda Xie, Chong Ruan（DeepSeek-AI）
- **发表年份**：2024（arXiv 技术报告）
- **论文与代码**：[arXiv:2403.05525](https://arxiv.org/abs/2403.05525) ｜ [GitHub](https://github.com/deepseek-ai/DeepSeek-VL)

```bibtex
@article{lu2024deepseekvl,
  title   = {DeepSeek-VL: Towards Real-World Vision-Language Understanding},
  author  = {Lu, Haoyu and Liu, Wen and Zhang, Bo and Wang, Bingxuan and Dong, Kai and Liu, Bo and Sun, Jingxiang and Ren, Tongzheng and Li, Zhuoshu and Yang, Hao and others},
  journal = {arXiv preprint arXiv:2403.05525},
  year    = {2024}
}
```
