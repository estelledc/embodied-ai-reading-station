# Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字

> Part 3: 核心主线精读
> 前置章节：[Ch07: 从论文到机器人——理解学术论文的结构与读法](ch07-how-to-read-papers.md)
> 后续章节：[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](ch09-blip2-llava.md)

---

在具身智能系统里，让机器人听懂“把红色的马克杯拿起来”，第一步是打通**摄像头像素**与**自然语言符号**之间的语义鸿沟。2021 年 OpenAI 发表的 **CLIP**（*Learning Transferable Visual Models From Natural Language Supervision*，Radford et al., ICML 2021）是这条技术路线的起点：无论是高层规划系统（[Ch10](ch10-planning.md) SayCan 的视觉场景检索）、生成式多模态大模型（[Ch09](ch09-blip2-llava.md) BLIP-2 与 LLaVA 的冻结视觉编码器），还是端到端视觉-语言-动作模型（[Ch12](ch12-openvla-vlas-mla.md) OpenVLA 采用的 CLIP 改进版 SigLIP），全都直接建立在 CLIP 的双塔对比表征之上。

本章直接拆解 CLIP 的核心技术机制：它解决了传统闭集视觉的什么死结、双塔张量流与对称 InfoNCE 损失怎么算、温度系数 $\tau$ 如何塑造梯度，以及 CLIP 为什么在机器人空间操作中会出现“左右不分”的结构性失效。

---

## 1. 真实痛点：闭集分类器为什么上不了机器人？

2021 年以前的主流视觉主干（如在 ImageNet-1K 上有监督训练的 ResNet）采用**固定类别表分类**范式：给定输入图像 $x \in \mathbb{R}^{H \times W \times 3}$，骨干网络提取特征 $\mathbf{h} \in \mathbb{R}^{d}$，最后乘一个形状写死的分类权重矩阵 $\mathbf{W} \in \mathbb{R}^{K \times d}$（ImageNet-1K 中 $K=1000$），输出 $K$ 维概率分布。

把这套范式搬到真实家庭或工厂机器人上，立刻撞上两堵墙：

1. **闭集词表锁死（Closed-set Vocabulary）**：分类头 $\mathbf{W}$ 的每一行只是一个无语义的编号（如第 504 行代表 `coffee_mug`）。一旦用户下达带属性或长尾物体的指令——“拿那个带裂纹的黄色陶瓷杯”或“避开地上的充电线”——只要该组合不在预定义的 $K$ 个类别槽里，模型连输出它的通道都没有。
2. **迁移与重标成本不可承受**：每增加一批新零件或新家居物品，都需要重新采集上千张标注图、替换分类头并重新微调。

互联网上天然存在数以亿计的“网页图片 + 周边文本（alt-text、标题、图注）”配对数据。自然语言天然具备组合开放性，但早期尝试用网页图文训练视觉主干的工作（如 VirTex 用 Transformer 逐词自回归预测图注）撞上了严重的**算力效率瓶颈**。

CLIP 原文 Section 2.3（Figure 2）展示了一组决定技术路线的对照实验：在同等训练样本量下衡量零样本 ImageNet 识别率爬升速度：
- **逐词自回归预测图注（Transformer Language Model）**：基准速度 $1\times$。网页文本噪声极大，同一张图可以有上百种合法写法，强迫模型逐词猜对精确句法消耗了大量无效算力。
- **词袋多标签预测（Bag-of-Words Prediction）**：去掉词序约束、只预测哪些词出现，训练效率提升 **$3\times$**。
- **图文对比学习（CLIP Contrastive Objective）**：彻底放弃“由图生文”，改成判别“一个批次里哪张图和哪句文本是原配”，训练效率在词袋基础上**再提升 $4\times$**（相对逐词生成累计提速 **$12\times$**）。

把高维生成退化为批次内配对检索，是 CLIP 能在 4 亿图文对（WIT-400M）上跑通大规模预训练的关键工程折中。

---

## 2. 双塔架构与张量维度流

CLIP 由两个彼此独立、中途零交互的编码器组成：**图像编码器** $f_{\theta}$ 与**文本编码器** $g_{\phi}$。两者只在末端通过线性投影进入同一个 $d_e$ 维单位超球面计算内积。

```text
图像批次 X_img: [N, 3, 224, 224]               文本批次 X_txt: [N, L] (L ≤ 77, BPE token IDs)
        │                                              │
        ▼ 切 14×14 patch → 256 个 patch + 1 个 [CLS]     ▼ 词嵌入 + 位置编码 + [SOS]/[EOS]
┌───────────────────────────┐                  ┌───────────────────────────┐
│ Image Encoder f_θ         │                  │ Text Encoder g_φ          │
│ (如 ViT-L/14: 24层, d=1024)│                  │ (12层因果 Transformer)     │
└─────────────┬─────────────┘                  └─────────────┬─────────────┘
              │ 取 [CLS] 输出 + LayerNorm                     │ 取 [EOS] 位置输出 + LayerNorm
              ▼                                              ▼
     I_f: [N, d_i] (ViT-L 为 [N, 1024])             T_f: [N, d_t] (Base 为 [N, 512], Large 为 [N, 768])
              │                                              │
              ▼ 线性投影 W_i ∈ R^{d_i × d_e} (无激活函数)       ▼ 线性投影 W_t ∈ R^{d_t × d_e}
     I_proj: [N, d_e]                               T_proj: [N, d_e] (ViT-B 为 512, ViT-L 为 768)
              │                                              │
              ▼ L2 归一化: u / ||u||_2                        ▼ L2 归一化: v / ||v||_2
     I: [N, d_e] (||I_i||_2 = 1)                    T: [N, d_e] (||T_j||_2 = 1)
              │                                              │
              └──────────────────────┬───────────────────────┘
                                     ▼ 矩阵乘法 + 温度缩放 exp(t) = 1/τ
                        Logits = (I @ T^T) / τ : [N, N]
```

### 2.1 图像编码器的两类设计（Section 2.4）

CLIP 对比了 5 个改良版 ResNet（RN50、RN101，以及按 EfficientNet 复合缩放宽度/深度/分辨率的 RN50x4、RN50x16、RN50x64）与 3 个 Vision Transformer（ViT-B/32、ViT-B/16、ViT-L/14）：

- **ResNet 的三处改动**：用三层 $3\times 3$ 卷积替代开头的 $7\times 7$ 卷积（ResNet-D）；下采样前加抗锯齿模糊池化（Rect-2 Blur Pooling）抑制平移抖动；最重要的是**用单层多头注意力池化（Attention Pooling）替代全局平均池化（GAP）**——以特征图空间均值作为 Query、展平的特征图像素作为 Key/Value，聚合出全局向量。
- **ViT 的张量切分细节**：以综合性能最强的 **ViT-L/14** 为例，输入 $224 \times 224 \times 3$ 图像，按 $14 \times 14$ 像素切块，得到 $(224/14)^2 = 16 \times 16 = 256$ 个图像块（patch），每块展平为 $14 \times 14 \times 3 = 588$ 维后投影至 $d_i = 1024$ 维，拼接 1 个可学习的 `[CLS]` token 组成 `[257, 1024]` 序列（注意 CLIP 在进入第 1 层 Transformer 前额外加了一层 LayerNorm）。在 32 个 epoch 预训练完成后，作者又在 $336 \times 336$ 分辨率上额外微调了 1 个 epoch（此时 patch 网格变为 $(336/14)^2 = 24 \times 24 = 576$ 个 token），得到论文默认主模型 **ViT-L/14@336px**。

### 2.2 文本编码器与线性投影头

- **因果掩码文本编码器**：采用 12 层 GPT-2 风格因果自注意力 Transformer，BPE 词表大小 $49,152$，上下文窗口在开源实现中固定为 $L = 77$（含句首 `[SOS]` 与句尾 `[EOS]`，原文 Section 2.4 记有效上限 76）。因为采用单向因果掩码，句尾 `[EOS]` 位置天然汇总了整句信息，取最高层 `[EOS]` 激活经 LayerNorm 后作为句子特征 $\mathbf{T} _ f$。
- **无非线性激活的线性投影**：不同于 SimCLR 常用的两层 MLP 投影头，CLIP 直接使用单层线性矩阵 $\mathbf{W} _ i \in \mathbb{R}^{d_i \times d_e}$ 和 $\mathbf{W} _ t \in \mathbb{R}^{d_t \times d_e}$（原文汇报线性与非线性投影在 4 亿图文规模下效率无显著差异）。

---

## 3. 核心数学：余弦相似度、对称 InfoNCE 与温度缩放算例

### 3.1 L2 归一化与余弦相似度矩阵

设一个训练批次包含 $N$ 个真实配对 $\lbrace (x_i^{\text{img}}, x_i^{\text{txt}}) \rbrace_{i=1}^{N}$（CLIP 训练时 $N = 32,768$）。经编码与线性投影得到未归一化特征 $\tilde{\mathbf{I}} _ i = \mathbf{W} _ i^{\top} f_{\theta}(x_i^{\text{img}}) \in \mathbb{R}^{d_e}$ 与 $\tilde{\mathbf{T}} _ j = \mathbf{W} _ t^{\top} g_{\phi}(x_j^{\text{txt}}) \in \mathbb{R}^{d_e}$，先做 L2 归一化将其投射到单位球面上：

$$\mathbf{I} _ {i} = \frac{\tilde{\mathbf{I}} _ {i}}{\Vert \tilde{\mathbf{I}} _ {i}\Vert _ {2}}, \qquad \mathbf{T} _ {j} = \frac{\tilde{\mathbf{T}} _ {j}}{\Vert \tilde{\mathbf{T}} _ {j}\Vert _ {2}}$$

由此，$N$ 张图与 $N$ 句文本两两组合形成 $N \times N$ 的**余弦相似度矩阵** $\mathbf{S} \in [-1, 1]^{N \times N}$：

$$S_{ij} = \frac{\tilde{\mathbf{I}} _ {i} \cdot \tilde{\mathbf{T}} _ {j}}{\Vert \tilde{\mathbf{I}} _ {i}\Vert _ {2} \Vert \tilde{\mathbf{T}} _ {j}\Vert _ {2}} = \mathbf{I} _ {i}^{\top} \mathbf{T} _ {j} = \cos\theta_{ij}$$

其中：
- **对角线元素 $S_{ii}$（共 $N$ 个）**：同一网页采出的真实图文正样本对，目标是推向 $1$（夹角 $\theta_{ii} \to 0^{\circ}$）；
- **非对角线元素 $S_{ij} (i \neq j)$（共 $N^2 - N$ 个）**：批次内错位拼接的负样本对，目标是压小。

为什么要强制做 L2 归一化？如果不限制向量模长 $\Vert \tilde{\mathbf{I}} _ i\Vert _ 2$，网络可以通过无限放大权重范数把正样本内积 $\tilde{\mathbf{I}} _ i^{\top}\tilde{\mathbf{T}} _ i$ 刷大，而不必真正对齐方向，最终引发梯度爆炸与表征坍缩。

### 3.2 可学习温度系数 $\tau$ 与对称交叉熵（InfoNCE）

余弦相似度的值域被严格卡在 $[-1, 1]$。如果直接把 $S_{ij}$ 送入 Softmax，即使模型完全分对了正负样本（例如正样本 $S_{ii}=1$，负样本 $S_{ij}=-1$），在 $N=32,768$ 时正样本分到的概率也只有：

$$p_{ii} = \frac{e^{1}}{e^{1} + 32767 \cdot e^{-1}} \approx \frac{2.718}{2.718 + 12054.3} \approx 0.000225$$

模型永远处于高熵“惩罚”中，根本无法收敛！为此，CLIP 引入**可学习温度参数** $\tau > 0$（原文以对数尺度参数化标量 $t = \log(1/\tau)$ 直接参与梯度更新，初始设 $\tau_0 = 0.07$ 即 $1/\tau_0 \approx 14.29$，并将 $1/\tau = e^t$ 截断在 $\le 100$ 即 $\tau \ge 0.01$ 以防训练后期数值失稳）。缩放后的 logit 为 $S_{ij} / \tau$。

CLIP 在矩阵的行方向（**以图搜文** $i \to t$）和列方向（**以文搜图** $t \to i$）同时构造 $N$ 分类交叉熵（即对称 InfoNCE 损失）：

$$\mathcal{L} _ {i \to t} = -\frac{1}{N} \sum_{i=1}^{N} \log \frac{\exp(S_{ii} / \tau)}{\sum_{j=1}^{N} \exp(S_{ij} / \tau)}, \qquad \mathcal{L} _ {t \to i} = -\frac{1}{N} \sum_{j=1}^{N} \log \frac{\exp(S_{jj} / \tau)}{\sum_{i=1}^{N} \exp(S_{ij} / \tau)}$$

$$\mathcal{L} _ {\text{CLIP}} = \frac{1}{2}\left(\mathcal{L} _ {i \to t} + \mathcal{L} _ {t \to i}\right)$$

信息论上，InfoNCE 给出了视觉表征 $V$ 与语言表征 $L$ 互信息的下界：$I(V; L) \ge \log N - \mathcal{L} _ {\text{InfoNCE}}$。批次 $N$ 越大，$\log N$ 天花板越高、负样本覆盖越密（$N=32,768$ 时每张图面对 $32,767$ 个干扰项），迫使编码器必须抓住细粒度语义才能把正样本排到第一。

对应原文 Figure 3 的核心实现仅需数行张量运算：

```python
import torch
import torch.nn.functional as F

def clip_loss(img_feat: torch.Tensor, txt_feat: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """
    img_feat: [N, d_i], txt_feat: [N, d_t] (投影后的特征 [N, d_e])
    logit_scale: 可学习标量 t = log(1 / tau)，初始值 log(1 / 0.07) ≈ 2.659
    """
    I = F.normalize(img_feat, p=2, dim=-1)                  # [N, d_e]
    T = F.normalize(txt_feat, p=2, dim=-1)                  # [N, d_e]
    scale = logit_scale.exp().clamp(max=100.0)              # 1/tau <= 100
    logits_per_image = scale * (I @ T.t())                  # [N, N]
    labels = torch.arange(I.size(0), device=I.device)       # [0, 1, ..., N-1]
    loss_i2t = F.cross_entropy(logits_per_image, labels)
    loss_t2i = F.cross_entropy(logits_per_image.t(), labels)
    return 0.5 * (loss_i2t + loss_t2i)
```

### 3.3 最小数值算例：$2 \times 2$ 批次手算温度缩放与梯度放大

取一个 $N=2$ 的极小批次（图 1：“桌面上的红马克杯”，图 2：“桌面上的蓝保温杯”），设某次前向传播算出的余弦相似度矩阵为：

$$\mathbf{S} = \begin{bmatrix} S_{11} & S_{12} \cr S_{21} & S_{22} \end{bmatrix} = \begin{bmatrix} 0.80 & 0.30 \cr 0.20 & 0.75 \end{bmatrix}$$

注意模型其实已经算得不错了（正样本 $0.80, 0.75$ 明显高于负样本 $0.30, 0.20$）。并对第 1 行（图 1 选文本）求关于正样本相似度 $S_{11}$ 与困难负样本 $S_{12}$ 的偏导数。由交叉熵求导法则，对第 1 行损失 $\ell_1 = -\log p_{11}$：

$$\frac{\partial \ell_{1}}{\partial S_{11}} = \frac{1}{\tau}(p_{11} - 1), \qquad \frac{\partial \ell_{1}}{\partial S_{12}} = \frac{1}{\tau} p_{12}$$

我们对比**无温度缩放（$\tau = 1.0$）**与**CLIP 初始温度（$\tau = 0.07$，即乘 $14.29$）**两种情形：

1. **当 $\tau = 1.0$ 时**：
   - 第 1 行 logits：$[0.80, 0.30]$，指数后 $[e^{0.80}, e^{0.30}] \approx [2.226, 1.350]$；
   - Softmax 概率：$p_{11} = \frac{2.226}{2.226 + 1.350} \approx \mathbf{0.622}$，$p_{12} \approx \mathbf{0.378}$；
   - 第 1 行损失：$\ell_1 = -\ln(0.622) \approx 0.475$；
   - 梯度：$\frac{\partial \ell_1}{\partial S_{11}} = 1.0 \times (0.622 - 1) = \mathbf{-0.378}$，$\frac{\partial \ell_1}{\partial S_{12}} = \mathbf{+0.378}$。

2. **当 $\tau = 0.07$ 时**：
   - 第 1 行 logits：$[0.80/0.07, 0.30/0.07] \approx [11.43, 4.29]$，差值从 $0.50$ 被拉大到 $7.14$；
   - Softmax 概率：$p_{11} = \frac{e^{11.43}}{e^{11.43} + e^{4.29}} = \frac{1}{1 + e^{-7.14}} \approx \mathbf{0.9992}$，$p_{12} \approx \mathbf{0.0008}$；
   - 第 1 行损失：$\ell_1 = -\ln(0.9992) \approx \mathbf{0.0008}$；
   - 梯度：$\frac{\partial \ell_1}{\partial S_{11}} = 14.29 \times (-0.0008) \approx \mathbf{-0.011}$。

再看如果此时出现一个**极易混淆的困难负样本**（例如图 2 换成“橙红色茶杯”，导致 $S_{12}$ 升至 $0.78$，仅比正样本 $S_{11}=0.80$ 低 $0.02$）：
- 在 $\tau = 1.0$ 下：$p_{12} = \frac{1}{1 + e^{0.02}} \approx 0.495$，推开负样本的梯度只有 $\frac{\partial \ell_1}{\partial S_{12}} = \mathbf{+0.495}$；
- 在 $\tau = 0.07$ 下：$p_{12} = \frac{1}{1 + e^{0.02 / 0.07}} = \frac{1}{1 + e^{0.286}} \approx 0.429$，推开该困难负样本的梯度高达 $\frac{\partial \ell_1}{\partial S_{12}} = 14.29 \times 0.429 \approx \mathbf{+6.13}$（放大超过 **$12\times$**）！

**物理结论一目了然**：小温度 $\tau$ 对已经拉开的简单负样本（$0.80$ vs $0.30$）迅速把梯度降到接近 $0$，不再浪费更新预算；而对紧贴正样本边界的**困难负样本**（$0.80$ vs $0.78$），通过 $1/\tau$ 倍率施加强烈排斥梯度。如果 $\tau$ 过小（例如 $<0.01$），数据集中难免存在的“伪负样本”（同一批次里恰好抽到两张真红杯子）会产生高达近百倍的错误排斥梯度把模型训崩——这就是 CLIP 必须给 $1/\tau$ 设上限 $100$ 的工程原因。

---

## 4. 零样本推理、工程代价与原论文关键实证

### 4.1 文本编码器作为动态分类头生成器

训练完成后，CLIP 做零样本（Zero-Shot）分类不需要任何下游训练样本。给定任意 $K$ 个候选类别名 $\lbrace c_1, \dots, c_K \rbrace$：
1. 套入自然语言提示模板（如 `"A photo of a {label}."`，原文在 ImageNet 上集成 80 个上下文模板求平均向量并重归一化，比单类名直接提分 $+3.5\%$~ $+5\%$，见原文 Section 3.1.4）；
2. 用文本编码器离线算出 $K$ 个单位文本向量并堆叠成矩阵 $\mathbf{W} _ {\text{ZS}} = [\mathbf{T} _ 1, \dots, \mathbf{T} _ K]^{\top} \in \mathbb{R}^{K \times d_e}$；
3. 新图像到达时，仅执行一次图像前向得到 $\mathbf{I} \in \mathbb{R}^{d_e}$，分类预测即为 $\hat{k} = \arg\max_{k} (\mathbf{W} _ {\text{ZS}} \mathbf{I}) _ k$。

矩阵 $\mathbf{W} _ {\text{ZS}}$ 在数学形式上与传统线性分类头完全等价，区别只在于它的权重不是在固定标签集上梯度下降学出来的，而是由文本编码器根据语言描述即时生成的。因为 $\mathbf{W} _ {\text{ZS}}$ 可提前缓存，真机部署时单帧仅需跑一次图像编码器（ViT-B/32 在单张现代 GPU 上约 $2\text{--}4\text{ ms}$，ViT-L/14@336px 约 $10\text{--}15\text{ ms}$）。

### 4.2 关键实验证据：零样本泛化 vs 有监督微调的分布偏移陷阱

核对 CLIP 原文 Table 1、Section 3.2（Linear Probe）与 Appendix Table 16（自然分布偏移鲁棒性），有两组数据对后续具身 VLA 训练极具警示意义：

| 评测基准 | 分布特征 | ImageNet 有监督基线 / Linear Probe CLIP | Zero-Shot CLIP (ViT-L/14@336px) | 原文出处与技术含义 |
| --- | --- | --- | --- | --- |
| **ImageNet-1K (val)** | 标准互联网摄影分布 | **85.4%** (Linear Probe CLIP) / 76.1% (ResNet-50) | **76.2%** | Table 1 & Table 16：零样本追平 128 万人工精标的 ResNet-50（远超 Visual N-Grams 的 11.5%） |
| **ImageNet-V2** | 按原流程重采的新测试集 | **75.9%** (Linear Probe CLIP) | **70.1%** | Table 16：同分布微调在近分布测试集上仍有收益 |
| **ImageNet-R (Rendition)** | 卡通、素描、雕塑、刺绣等风格变化 | 84.2% (Linear Probe CLIP) | **88.9%** | Table 16 & Fig. 14：在 ImageNet 上拟合有监督线性头后，分布外准确率**反而倒退 $4.7\%$** |
| **ObjectNet** | 家庭真实杂乱背景、非常规视角与姿态 | 66.2% (Linear Probe CLIP) | **72.3%** | Table 16：ObjectNet 最接近家用机器人的真实相机视角，有监督拟合反而掉点 $6.1\%$ |
| **ImageNet-Sketch** | 黑白手绘草图 | 57.4% (Linear Probe CLIP) | **60.2%** | Table 16：有监督拟合掉点 $2.8\%$ |
| **ImageNet-A** | 自然对抗困难样本 | 75.3% (Linear Probe CLIP) | **77.2%** | Table 16：有监督拟合掉点 $1.9\%$ |
| **MNIST** | $28\times 28$ 黑底白字手写数字 | >92%（原始像素逻辑回归） | **88%** | Section 6：互联网图文几乎不含 MNIST 样式的手写数字图，真 OOD 下不如极简线性分类器 |

这组对照直接揭示了两个工程事实：
1. **窄分布微调会破坏开放世界鲁棒性**（Figure 14）：在单一数据集（ImageNet）上做有监督适配虽然把同分布指标从 $76.2\%$ 刷到了 $85.4\%$，却让分类器过度拟合了该数据集的背景与拍摄偏置，导致在 ObjectNet（非常规视角家居物体）上大跌 $6.1\%$。这正是后来 VLA 模型（如 RT-2 协同微调、OpenVLA 冻结/微调权衡）反复面对的“实验室桌面过拟合 vs 开放场景灾难性遗忘”难题。
2. **大数据不能消灭真正的分布外盲区**（Section 6）：MNIST 仅 $88\%$ 的反例证明，靠堆互联网图文数据把一切变成“分布内”只是奢望——机器人腕部相机的近距微距遮挡视角、工业零件与深度/触觉信号在网页图文里几乎不存在，必须靠机器人专属数据微调或多编码器互补。

### 4.3 训练工程账本

要把 $N=32,768$ 的全局对比跑在 4 亿图文对（32 epochs，累计过图 128 亿张）上，CLIP 动用了四项底层显存与通信手术（Section 2.5）：FP16 混合精度 + 随机舍入半精度文本权重、激活重计算（Gradient Checkpointing）、FP16 Adam 矩统计量，以及**分片相似度收集（Sharded All-Gather）**——每张 GPU 只算本地子批次与全局收集嵌入的子矩阵块。即便如此，ViT-L/14 仍消耗了 **256 张 V100 训练 12 天**，RN50x64 消耗了 **592 张 V100 训练 18 天**。

---

## 5. 失效边界：为什么单靠 CLIP 做不好机器人操作？

把 CLIP 直接拿给机械臂指路时，会暴露三个由**双塔全局对比目标**先天决定的致命短板：

### 5.1 “词袋倾向”与空间关系失明（左右不分、属性串位）

假设桌上有两个物体，指令是：**“把左边的红杯子放进右边的蓝碗里”**。如果画面变成“左边的蓝杯子和右边的红碗”，或者问 CLIP `"a red cup to the left of a blue bowl"` 与 `"a blue cup to the left of a red bowl"` 哪个更匹配，CLIP 的余弦相似度经常难分高下（在 Winoground 等组合推理基准上接近随机猜测）。

**根源在损失函数与池化结构**：
1. 在 WIT-400M 的 `32,768` 选 `1` 任务里，其他 `32,767` 个负样本大概率在讲“海滩上的狗”“股票走势图”或“意大利面”。模型只要认出图里有 `{红, 蓝, 杯子, 碗}` 这组无序词袋概念，就能以 $>99.9\%$ 的概率拿到极低 InfoNCE 损失，根本没有动力学压力去精细编码“谁在左、谁修饰谁、有几个物体（CLEVR 计数极差）”。
2. 双塔末端把整张 `[256, 1024]` 的空间网格强行压成了**单个** `512/768` 维全局向量（`[CLS]` 池化），精细的二维像素坐标在全局压缩中大量丢失。

### 5.2 缺乏稠密几何与深度感知

机器人抓取需要毫米到厘米级的三维末端位姿 $(x, y, z, \text{roll}, \text{pitch}, \text{yaw})$。CLIP 原文 Section 3.2/6 指出，CLIP 在 KITTI 车距估计等三维几何任务上表现极差——语义对比鼓励“不管是正面特写还是远景侧拍，只要是马克杯都映射到同一个向量点”（即**视角与尺度不变性**），但这恰恰与机器人控制需要的**位姿敏感性（Equivariance / Pose Sensitivity）**背道而驰！

### 5.3 从 CLIP 走向 SigLIP + DINOv2：现代 VLA 的视觉底座配方

针对上述训练通信瓶颈与空间几何盲区，2023—2024 年的具身模型对 CLIP 做了两项关键升级：

1. **SigLIP（Zhai et al., ICCV 2023）：把全局 Softmax 改成逐对 Sigmoid**
   CLIP 的 Softmax 分母 $\sum_{j=1}^N \exp(S_{ij}/\tau)$ 强迫所有 GPU 每步通过 `All-Gather` 同步全量 $N$ 个特征，且批次缩小时性能骤降。SigLIP 将 $N \times N$ 矩阵彻底解耦为 $N^2$ 道**独立的二元逻辑回归判断题**（标签 $z_{ij} = +1$ 若 $i=j$，否则 $z_{ij} = -1$）：

   $$\mathcal{L} _ {\text{SigLIP}} = \frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{N} \log\Big(1 + \exp\big(-z_{ij} (t \cdot \mathbf{I} _ {i}^{\top} \mathbf{T} _ {j} + b)\big)\Big)$$

   其中 $t = \exp(t')$ 为温度缩放，**可学习偏置 $b$ 初始化为 $-10$**（因为 $N^2$ 个配对里绝大多数是负样本，初始负偏置使默认预测概率靠近 $0$，避免首步被海量负样本梯度淹没）。去掉全局分母后，单卡显存从 $\mathcal{O}(N^2)$ 降至环形分块计算的 $\mathcal{O}(1)$，在中小 Batch（$4\text{k}\text{--}16\text{k}$）下反而显著优于 CLIP。

2. **SigLIP（语义“是什么”）+ DINOv2（几何“在哪里”）双流融合**
   为了补齐 CLIP/SigLIP 丢失的空间边缘与局部对应关系，[Ch11](ch11-rt1-rt2.md)/[Ch12](ch12-openvla-vlas-mla.md) 中的 **OpenVLA** 等开源 VLA 不再只用单一图文对比编码器，而是把图像同时送入 **SigLIP**（提供开放词表语义特征）与自监督密集蒸馏训练的 **DINOv2**（保留高精度像素级空间几何与局部部件对应），并且**丢弃末层全局 `[CLS]` 池化，直接保留全部二维 patch 网格特征沿通道维拼接**送入大语言模型。

至于如何把这几百个视觉 patch 特征喂给大语言模型、让模型从“只能打匹配分”进化成“能看图推理对话、乃至直接吐出动作指令”，正是下一章 **BLIP-2 与 LLaVA** 要解决的问题。

---

> 前置章节：[Ch07: 从论文到机器人——理解学术论文的结构与读法](ch07-how-to-read-papers.md)
> 后续章节：[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](ch09-blip2-llava.md)
> [返回目录](README.md)
<!-- papers: clip, siglip, eva-clip, blip, llava, blip-2, flamingo -->
