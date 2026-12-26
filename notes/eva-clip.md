---
title: "EVA-CLIP: Improved Training Techniques for CLIP at Scale"
slug: eva-clip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2303.15389"
venue: arXiv
year: 2023
era: classic
num: 129
generated_at: 2026-07-01
---

# EVA-CLIP: Improved Training Techniques for CLIP at Scale

## 核心贡献（TL;DR）

EVA-CLIP 在完全不改动 [CLIP](/papers/clip/) 双塔架构与对称 InfoNCE 对比损失的前提下，系统组合了**掩码图像建模（MIM）视觉预训练热启动、LAMB 大批量自适应优化器、FLIP 随机 50% 图像块丢弃加速**与 FlashAttention/DeepSpeed 工程栈，把十亿至五十亿参数级 CLIP 的训练样本量与算力开销压缩至同级 OpenCLIP 的 $1/4\text{–}1/7$，同时刷新开源零样本精度上限。

- **MIM 预训练权重打破从零对齐瓶颈**：视觉塔直接加载以“重建掩码区域 CLIP 特征”为目标预训练的 EVA-01 / EVA-02 权重，跳过“从零学习低中层视觉几何”的漫长阶段。
- **速度与大批量稳定性兼得**：50% 随机 patch 掩码 + FlashAttention 将单轮训练耗时与单卡显存双双砍半（Table 5）；LAMB 按层自适应信任比缩放稳住了 $32\text{k}\text{–}64\text{k}+$ 超大批次下的深层 ViT 梯度。
- **全尺寸开源视觉底座家族**：`EVA-02-CLIP-B/16` 仅用 8B 训练样本和 64 张 A100 即达 **74.7%** ImageNet 零样本精度（反超 34B 样本、344 张 A100 训练的 OpenCLIP-B/16+ 达 $+4.5\\%$）；430M 参数的 `EVA-02-CLIP-L/14+` 达 **80.4%**；5.0B 参数旗舰 `EVA-02-CLIP-E/14+` 仅用 9B 样本拿到 **82.0%**。

---

## 场景与核心痛点

OpenAI 开源 [CLIP](/papers/clip/) 权重却未公开 4 亿 WIT 数据后，开源社区依托 LAION-400M / LAION-2B 发起 OpenCLIP 复现与扩增。然而当视觉主干从 `ViT-B`（86M）向 `ViT-H`（632M）、`ViT-G`（1.8B）乃至 4B+ 规模推进时，直接“随机初始化 + 暴力堆样本”撞上了三堵工程高墙：

1. **样本与卡时消耗失控**：随机初始化的视觉塔必须从含噪网页 alt-text 的微弱对比信号中，同时学会“像素边缘如何组成物体”（视觉表征）与“物体对应什么词汇”（跨模态对齐）。OpenCLIP 训一个 `ViT-B/16+` 或 `ViT-H/14` 往往需要喂入 **32B–39B（320 亿–390 亿）** 曝光样本，动用数百张 A100 连续跑数周，边际收益急剧衰减。
2. **超大 Batch + 十亿参数下的训练崩溃**：对比学习依赖 $32\text{k}\text{–}64\text{k}+$ 的全局大批量提供足量负样本；但在深层大模型上，标准 AdamW 优化器面对局部层的梯度尖峰缺少按层步长约束，极易出现激活爆炸与 Loss NaN，不得不频繁回滚检查点或被迫压低学习率。
3. **高分辨率 ViT 自注意力算力开销重**：一张 $224 \times 224$ 图像按 $14 \times 14$ 切块产生 $256$ 个 patch token，数十亿次前向传播的自注意力矩阵计算与中间激活占满了显存与带宽。

EVA-CLIP 的切入点非常纯粹：严格固定双塔结构与 InfoNCE 损失作为控制变量，把**初始化表征、优化器动力学、训练期 token 稀疏化**三项正交技术拧成一套可复现的规模化训练配方。

---

## 方法拆解

### 1. 整体训练流水线与张量变换

EVA-CLIP 涵盖两代模型家族：`EVA-01-CLIP`（标准 ViT 视觉塔，含 1.1B 参数的 `g/14`）与 `EVA-02-CLIP`（升级为引入二维旋转位置编码 2D-RoPE、SwiGLU 前馈层与 Sub-LN 归一化的原生现代化 ViT，覆盖 `B/16`、`L/14`、`E/14` 与 `336px` 的 `+` 系列）。完整两阶段流水线如下：

```text
[前置阶段：EVA 掩码图像建模 (MIM) 预训练]
  无标签图像 I ∈ R^{3 × 224 × 224} ──► 切分 N_p = 256 个 patch (14×14)
   ├── 完整图像 ──► 冻结教师 CLIP 视觉塔 ──► 目标特征 z_p^{CLIP} ∈ R^{d_t}
   └── 随机掩码 ~40% patch (集合 M) ──► 学生 EVA ViT ──► 预测被遮位置特征 z_hat_p
         └── 最大化掩码位置余弦相似度 L_MIM ──► 产出懂几何与语义先验的 EVA 视觉权重

[主阶段：EVA-CLIP 大规模对比预训练 (Merged-2B: LAION-2B + COYO-700M 清洗集)]
  批次 |B| = 32k ~ 64k+ 图文对:
   ├── 图像 I ∈ R^{|B| × 3 × 224 × 224} ──► Patch Embed ──► X_patch ∈ R^{|B| × 256 × d_v}
   │     └── FLIP 随机丢弃 50% patch ──► X_keep ∈ R^{|B| × 128 × d_v} (+ [CLS] 共 129 token)
   │           └── EVA 初始化 ViT (FlashAttention + ZeRO) ──► 投影+归一化 u_i ∈ R^{d_e}
   └── 文本 T ∈ Z^{|B| × 77} ──► CLIP/OpenCLIP 文本塔 ──► 投影+归一化 v_j ∈ R^{d_e}
         └── 对称 InfoNCE 损失 L_CLIP ──► LAMB 优化器按层信任比更新双塔参数

[收尾精调与推理阶段]
  关闭随机掩码 (保留 100% patch: 224px 为 256 token; "+" 版升至 336px 为 24×24 = 576 token)
   └── 短程无掩码精调消除训练-推理分布差 ──► 推理时完整输入全部 patch
```

### 2. 三项核心机制与数学公式

#### （1）EVA 掩码特征重建热启动（MIM Initialization）

不同于 MAE 直接回归归一化像素值（偏向高频纹理），EVA 预训练时遮住图像块下标子集 $\mathcal{M} \subset \lbrace 1, \dots, N _ p \rbrace$，训练学生 ViT 在被遮位置输出的特征 $\hat{\mathbf{z}} _ {p}$ 去对齐冻结教师 CLIP 视觉塔提取的语义特征 $\mathbf{z} _ {p}^{\text{CLIP}}$：

$$\mathcal{L} _ {\text{MIM}} = -\frac{1}{|\mathcal{M}|} \sum _ {p \in \mathcal{M}} \frac{\hat{\mathbf{z}} _ {p}^{\top} \mathbf{z} _ {p}^{\text{CLIP}}}{\lVert \hat{\mathbf{z}} _ {p} \rVert _ {2} \, \lVert \mathbf{z} _ {p}^{\text{CLIP}} \rVert _ {2}}$$

用该权重初始化 EVA-CLIP 的视觉塔，相当于在接触海量噪声网页文本之前，视觉编码器不仅掌握了多尺度局部几何结构（MIM 归纳偏置），而且其输出空间已经预先对齐到了跨模态语义流形附近，因此只需数分之一的数据量即可快速收敛。

#### （2）FLIP 随机 50% Patch 掩码与双塔对称对比损失

对比训练阶段沿用标准对称 InfoNCE 损失（与 [CLIP](/papers/clip/) 完全一致，温度标量 $\tau$ 可学习）：

$$\mathcal{L} _ {\text{CLIP}} = -\frac{1}{2|B|} \sum _ {i=1}^{|B|} \left( \log \frac{\exp\big(\exp(\tau)\,\mathbf{u} _ {i}^{\top} \mathbf{v} _ {i}\big)}{\sum _ {j=1}^{|B|} \exp\big(\exp(\tau)\,\mathbf{u} _ {i}^{\top} \mathbf{v} _ {j}\big)} + \log \frac{\exp\big(\exp(\tau)\,\mathbf{u} _ {i}^{\top} \mathbf{v} _ {i}\big)}{\sum _ {j=1}^{|B|} \exp\big(\exp(\tau)\,\mathbf{u} _ {j}^{\top} \mathbf{v} _ {i}\big)} \right)$$

区别在于视觉前向时对每张图的 $N _ p$ 个 patch 独立采样保留掩码（掩码率 $\rho = 0.5$），仅将未遮挡的 $N _ {\text{keep}} = (1 - \rho) N _ p$ 个块拼上 `[CLS]` 送入 ViT：
- Transformer 线性层与 FFN 的计算量与序列长度成正比，直接下降约 **$50\\%$**；
- 自注意力分数矩阵 $\mathbf{Q}\mathbf{K}^{\top}$ 的元素个数从 $(N _ p + 1)^2$ 降至 $(N _ {\text{keep}} + 1)^2$，下降约 **$75\\%$**；
- 省下的单卡显存可进一步反哺扩大本地批次大小，而在训练末尾追加极少量步数的 $\rho = 0$ 全图微调即可抹平掩码与完整图推理之间的表征偏移。

#### （3）LAMB 优化器的按层信任比缩放（Layer-wise Adaptive Moments）

针对大批量（$|B| = 32\text{k}\text{–}64\text{k}+$）下 AdamW 易发散的问题，EVA-CLIP 改用 **LAMB 优化器**。对网络第 $l$ 层的权重张量 $\mathbf{w} ^{(l)} _ {t}$，先按常规一阶/二阶偏差校正动量 $\hat{\mathbf{m}} ^{(l)} _ {t}, \hat{\mathbf{v}} ^{(l)} _ {t}$ 与权重衰减系数 $\lambda$ 计算未缩放更新方向 $\mathbf{r} ^{(l)} _ {t}$，再乘以该层的**信任比（Trust Ratio）** $\phi _ l$：

$$\mathbf{r} ^{(l)} _ {t} = \frac{\hat{\mathbf{m}} ^{(l)} _ {t}}{\sqrt{\hat{\mathbf{v}} ^{(l)} _ {t}} + \epsilon} + \lambda \mathbf{w} ^{(l)} _ {t}, \qquad \phi _ {l} = \frac{\lVert \mathbf{w} ^{(l)} _ {t} \rVert _ {2}}{\lVert \mathbf{r} ^{(l)} _ {t} \rVert _ {2}}, \qquad \mathbf{w} ^{(l)} _ {t+1} = \mathbf{w} ^{(l)} _ {t} - \eta _ {t} \, \phi _ {l} \, \mathbf{r} ^{(l)} _ {t}$$

#### 最小可跟算例：算清 FLIP 加速比与 LAMB 如何拦住大批量梯度爆炸

1. **序列张量开销核算（以 `ViT-L/14@224px` 为例）**：输入 $224 \times 224$ 切出 $N _ p = 16 \times 16 = 256$ 个 patch，加 `[CLS]` 共 $257$ 个 token。开启 $\rho = 0.5$ 随机丢块后仅保留 $128 + 1 = 129$ 个 token：
   - 单头注意力交互数从 $257^2 = 66049$ 降至 $129^2 = 16641$（仅为原来的 **$25.2\\%$**）；
   - 配合 FlashAttention 在 SRAM 分块计算不落盘 $N \times N$ 注意力矩阵，论文 Table 5 实测在 `EVA-CLIP-B`（$|B|=32\text{k}$）上每处理 4000 万样本的耗时从 **约 132 分钟压缩至约 55 分钟**（提速 $2.4\times$），单卡显存占用从 **约 33 GB 降至约 16 GB**。
2. **LAMB 信任比拦截梯度尖峰核算**：假设在大批量学习率 $\eta _ t = 0.003$ 下，深层某注意力投影层当前权重范数 $\lVert \mathbf{w} ^{(l)} _ {t} \rVert _ {2} = 12.0$，某一步遇到脏图文对引发异常梯度，使得归一化更新项范数暴涨至 $\lVert \mathbf{r} ^{(l)} _ {t} \rVert _ {2} = 60.0$：
   - 若用 **AdamW**：参数一步改变量范数为 $\eta _ t \lVert \mathbf{r} ^{(l)} _ {t} \rVert _ {2} = 0.003 \times 60.0 = 0.18$，单步相对权重漂移达 $1.5\\%$，多层叠加极易引起激活值雪崩；
   - 改用 **LAMB**：自动算出信任比 $\phi _ l = \frac{12.0}{60.0} = 0.20$，实际更新步长范数被精准钳制为 $\lVert \Delta \mathbf{w} ^{(l)} _ {t} \rVert _ {2} = \eta _ t \, \phi _ l \, \lVert \mathbf{r} ^{(l)} _ {t} \rVert _ {2} = \eta _ t \lVert \mathbf{w} ^{(l)} _ {t} \rVert _ {2} = 0.003 \times 12.0 = \mathbf{0.036}$，即**无论局部更新方向怎么剧烈抖动，每一层单步的相对权重变化率 $\lVert \Delta \mathbf{w} ^{(l)} \rVert _ {2} / \lVert \mathbf{w} ^{(l)} \rVert _ {2}$ 严格恒等于学习率 $\eta _ t = 0.3\\%$**。

---

## 关键实验与消融

预训练语料主要由公开的 LAION-2B 与 COYO-700M 清洗合并为 **Merged-2B**（约 20 亿图文对），评测核心为零样本分类（ImageNet-1K 与 6 个自然分布偏移集）及零样本图文检索（MS-COCO / Flickr30K）。

### 1. 同规模与跨规模模型横向对比（论文 Table 1–3 及公开基线对照）

| 模型 | 总参数量 | 视觉分辨率 / Patch 数 | 累计训练曝光样本 | ImageNet-1K 0-shot | ObjectNet 0-shot | COCO I→T / T→I R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OpenAI CLIP-B/16 | 149M | $224^2$ (196) | 13B (WIT) | 68.3% | 55.3% | 52.4% / 33.1% |
| OpenCLIP-B/16+ | ~200M | $240^2$ (225) | **34B** (344×A100) | 70.2% | 56.0% | 59.4% / 42.3% |
| **EVA-02-CLIP-B/16** | **149M** | **$224^2$ (196)** | **8B** (64×A100) | **74.7%** | **62.3%** | **58.7% / 42.2%** |
| OpenAI CLIP-L/14@336 | 428M | $336^2$ (576) | 13B (WIT) | 76.2% | 70.9% | 57.9% / 37.1% |
| **EVA-01-CLIP-g/14** | **~1.1B** | **$224^2$ (256)** | **11B** | **78.5%–79.3%** | — | 下游 BLIP-2 默认视觉塔 |
| **EVA-02-CLIP-L/14** | **428M** | **$224^2$ (256)** | **4B–6B** | **79.8%** | **75.3%** | **63.7% / 47.5%** |
| **EVA-02-CLIP-L/14+** | **430M** | **$336^2$ (576)** | **6B** | **80.4%** | **78.4%** | **64.1% / 47.9%** |
| OpenCLIP-G/14 | ~2.5B | $224^2$ (256) | **39B** | 80.1% | 73.0% | 67.3% / 51.4% |
| **EVA-02-CLIP-E/14+** | **5.0B** (视觉 4.4B) | **$224^2$ (256)** | **9B** | **82.0%** | **79.6%** | **68.8% / 51.1%** |

实验揭示了三条硬核规律：
1. **MIM 强起点彻底改写了样本效率曲线**：430M 参数的 `EVA-02-CLIP-L/14+` 仅看过 60 亿样本就拿到 **80.4%**，直接击败了参数大 $6\times$、看过多 $6.5\times$ 样本（390 亿）且从零训练的 `OpenCLIP-G/14`（80.1%）。
2. **分布外（OOD）极强抗退化**：`EVA-02-CLIP-L/14+` 在 ImageNet-V2、ImageNet-A、ImageNet-R、ImageNet-Sketch、ObjectNet 等 6 个分布外变体上的平均精度高达约 **79.6%**，源域与分布外均值的落差 $\Delta$ 仅约 **0.8 个百分点**，证明 EVA 的 MIM 几何先验 + 对比对齐学到了高度稳健的物体结构特征而非数据集背景偏置。
3. **训练技巧消融各自独立生效（Table 5）**：在 `EVA-CLIP-B`（1.6B 样本、$|B|=32\text{k}$）控制变量消融中，去掉 EVA MIM 初始化会导致收敛速度与终态精度大幅滑坡；在超大批量与大模型上将 LAMB 退回 AdamW 极易出现梯度不稳定甚至崩溃；而叠加 FLIP 50% 掩码 + FlashAttention 在把每 40M 样本训练时间从 ~132 分钟砍到 ~55 分钟、显存砍半的同时，通过末端全图精调完全保住了下游零样本准确率。

---

## 失效边界与工程代价

1. **前置预训练成本转移而非凭空消失**：EVA-CLIP 在对比学习阶段“省样本、省卡时”的前提，是手头已经有一个高质量的大规模 MIM 预训练模型（EVA-01 或 EVA-02），而 EVA 本身又依赖一个现成的教师 CLIP 提供掩码重建目标（即“先有初版 CLIP → 训大规模 MIM EVA → 再热启动训更强的 EVA-CLIP”的自举链条）。从零构建全新模态（如毫米波雷达、触觉阵列）时，缺乏现成教师模型就无法直接套用这一省钱捷径。
2. **旗舰级超大视觉塔（4.4B）难以部署于高频闭环机器人**：`EVA-02-CLIP-E/14+` 虽然刷新了 82.0% 榜单，但其视觉编码器单塔就高达 44 亿参数。在具身机器人机载显卡上，单帧前向延迟与显存占用远超实时闭环动作控制（通常要求 $10\text{–}50\text{ Hz}$，即全链路 $<20\text{–}100\text{ ms}$）的预算。因此工业与开源实践中，1.1B 的 `EVA-01-CLIP-g/14` 主要被 [BLIP-2](/papers/blip-2/)、InstructBLIP、MiniGPT-4 等低频对话/高层规划 VLM 采用，而需要高频实时推理的 VLA 策略后来普遍转向更轻巧的 300M–400M 级 `ViT-L` 或 [SigLIP](/papers/siglip/)`-SO400M`（后者用 400M 参数配 384px 高分辨率反超了 5B EVA-CLIP-E 的 82.0%，达到 83.2%）。
3. **未突破全局 InfoNCE 的空间组合与细粒度定位盲区**：由于未改变“全局向量余弦对比”的目标函数，EVA-CLIP 同样继承了原版 [CLIP](/papers/clip/) 对多物体空间拓扑关系、精确计数及密集文字区域不敏感的短板；若直接只抽其 `[CLS]` 向量喂给下游动作头，仍会丢失精细操作所需的像素级坐标信息。

---

## 技术谱系与导读关联

- **上游技术来源**：融合了 [CLIP](/papers/clip/) / OpenCLIP 的双塔对比框架、同团队 EVA（Fang et al., 2022/2023）的掩码 CLIP 特征重建 MIM 预训练、FLIP（Li et al., 2023）的训练期随机丢块加速，以及 You et al.（2020）的 LAMB 大批量优化器。
- **平行竞争路线**：与改逐对二分类损失的 [SigLIP](/papers/siglip/)、改 patch-word 延迟细粒度交互的 [FILIP](/papers/filip/)、扩充长文本位置编码的 [Long-CLIP](/papers/long-clip/) 并列为 CLIP 基座四大经典改良方向；后续 [InternVL](/papers/internvl/) 自训 6B 视觉塔 `InternViT-6B` 亦延续了大规模视觉基础模型向语言对齐的思路。
- **下游直接应用**：`EVA-CLIP-g/14` 是 [BLIP-2](/papers/blip-2/)（Section 3.4 明确采用的冻结 `ViT-g/14` 主干）、InstructBLIP 与早期 MiniGPT-4 的标准视觉编码器，支撑起第一代开源多模态对话与机器人高层视觉规划系统。
- **导读位置**：对应本站导读 **[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](../guide/ch08-clip.md)**，向下直接支撑 **[Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 中冻结视觉塔桥接大语言模型的设计。

---

## 原文信息

- **论文标题**：EVA-CLIP: Improved Training Techniques for CLIP at Scale
- **作者**：Quan Sun, Yuxin Fang, Ledell Wu, Xinlong Wang, Yue Cao（北京智源人工智能研究院 BAAI）
- **发表年份**：2023（arXiv 技术报告）
- **论文与代码**：[arXiv:2303.15389](https://arxiv.org/abs/2303.15389) · [github.com/baaivision/EVA](https://github.com/baaivision/EVA)

```bibtex
@article{sun2023evaclip,
  title   = {EVA-CLIP: Improved Training Techniques for CLIP at Scale},
  author  = {Sun, Quan and Fang, Yuxin and Wu, Ledell and Wang, Xinlong and Cao, Yue},
  journal = {arXiv preprint arXiv:2303.15389},
  year    = {2023}
}
```
