---
title: "Conformer"
slug: conformer
topic: auditory
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2005.08100"
venue: Interspeech
year: 2020
era: classic
num: 17
generated_at: 2026-07-01
---

# Conformer：融合局部深度卷积与全局自注意力的语音识别骨干架构

## 一句话总结（TL;DR）

Google 提出的 **Conformer** 将马卡龙（Macaron-Net）双半步前馈网络、带相对位置编码的多头自注意力（MHSA）以及带门控线性单元（GLU）的一维深度可分离卷积模块按**串行残差顺序**融合成统一的声学编码块：自注意力先建立全句尺度的长程声学与语境依赖，紧随其后的卷积模块（最优核宽 32）精修几十毫秒尺度的音素局部频谱过渡。配合极简的单层 LSTM RNN-T 解码器，仅 **30.7M** 参数的 Conformer(M) 在 LibriSpeech 上超越 **139M** 参数的纯 Transformer Transducer，而 **118.8M** 的 Conformer(L) 结合外接语言模型将 test-clean / test-other 词错误率（WER）刷新至 **1.9% / 3.9%**。

---

## 场景与核心痛点

自动语音识别（ASR）要把连续的声波映射成准确的文字序列，声学编码器必须同时跨过两个时间尺度的门槛：

1. **几十毫秒的局部精细声学边界**：辅音爆破音（如 `/p/`、`/t/`、`/k/`）的起始瞬态、元音共振峰的滑移斜率，全部浓缩在相邻 $20\text{–}80\text{ ms}$ 的几帧频谱变化里，要求算子具备平移不变的局部高频特征提取能力。
2. **跨秒级的整句动态语境消歧**：连续语流中同音或近音短语（如英文 *"recognize speech"* 与 *"wreck a nice beach"*）在局部声学上高度相似，必须把相距数百帧的前后上下文直接关联起来才能消歧。

在 Conformer 之前，三类主流声学编码器各自卡在结构偏科上：

- **循环神经网络（LSTM / BLSTM）**：沿时间轴串行递推，无法并行利用 GPU 算力，且跨越数百帧后远端声学信息衰减严重。
- **纯 Transformer（如 Transformer Transducer）**：自注意力对所有帧一视同仁做全局点积，缺乏“相邻帧优先耦合”的局部归纳偏置。想靠纯注意力硬学出精细局部频谱边缘，必须堆到 **139M** 以上的庞大参数量且极易过拟合。
- **纯卷积网络（Jasper / QuartzNet / ContextNet）**：局部感受野固定，要覆盖秒级跨度只能暴力加深层数；ContextNet 虽在残差块内加入 Squeeze-and-Excitation（SE）全局平均池化，但那只是把整句压成一个静态通道权重向量，做不到帧与帧之间按内容动态检索的全局交互。此外，早期将注意力与卷积做成**并行双分支拼接**（如 Lite Transformer）的尝试，在语音信号上特征融合深度不足，收益明显受限。

Conformer 要解决的核心架构问题是：**如何在单个编码块内以参数最高效的方式串行交织全局注意力与局部卷积，让每一层同时具备无界全局视野与精细局部归纳偏置。**

---

## 方法拆解

### 1. 完整信号处理链路与张量维度变化

以采样率 $16\text{ kHz}$ 的单声道语音（设时长 $4\text{ s}$，即 $64,000$ 个采样点）为例，从波形到文字输出的数据流如下：

```
输入语音波形 x ∈ R^{64000} (16 kHz, 4 秒)
 │
 ▼ [声学特征前端] 25 ms 窗长 (400 点), 10 ms 帧移 (160 点) → 80 维 Log-Mel Filterbank
特征矩阵 X ∈ R^{400 × 80} (帧率 100 Hz, 每帧 10 ms) + SpecAugment 时频掩码
 │
 ▼ [2D 卷积下采样层] 两层 stride=2 的 Conv2D → 时间与频率降采样 4× + 线性投影
编码器输入 H^{(0)} ∈ R^{100 × d} (帧率降至 25 Hz, 每帧对应 40 ms; S/M/L 的 d = 144/256/512)
 │
 ▼ ┌────────────────────── Conformer Block × N 层 (S/M 为 16 层, L 为 17 层) ─────────────────────┐
   │  x_i ──► [+ 1/2 · FFN_1] ──► [+ MHSA (相对位置编码)] ──► [+ Conv 模块 (核宽 32)]            │
   │                                                              │                              │
   │      y_i ◄── LayerNorm ◄────────── [+ 1/2 · FFN_2] ◄─────────┘                              │
   │                                                                                             │
   │  其中 Conv 模块内部：                                                                        │
   │  LayerNorm → Pointwise Conv(d→2d) → GLU 门控 → 1D Depthwise Conv(K=32)                      │
   │            → BatchNorm → Swish → Pointwise Conv(d→d) → Dropout                              │
   └─────────────────────────────────────────────────────────────────────────────────────────────┘
 │
 ▼ 编码表示 H^{(N)} ∈ R^{100 × d}
[RNN-T 解码框架] 单层 LSTM 预测网络 (320 或 640 维) + Joint Network (+ 可选 3 层 LSTM 外接 LM 浅融合)
 │
 ▼ 输出子词 / 文本序列
```

- **前端与 $4\times$ 二维卷积下采样**：原始波形以 $25\text{ ms}$ 窗长、$10\text{ ms}$ 帧移提取 80 通道对数梅尔滤波器组特征 $\mathbf{X} \in \mathbb{R} ^ {T \times 80}$，先施加 SpecAugment（频率掩码宽度上限 $F = 27$，10 个时间掩码且最大时间掩码比例 $p _ S = 0.05$）。随后经过两层步长均为 $2$ 的 2D 卷积下采样，将时间序列长度压缩为 $L = T / 4$（帧间隔从 $10\text{ ms}$ 变为 **$40\text{ ms}$**），直接把后续自注意力 $O(L ^ 2)$ 的计算与显存开销砍掉 **$16$ 倍**。

### 2. Conformer 块四步马卡龙残差方程

受常微分方程数值积分启发的 Macaron-Net 启发，Conformer 把传统 Transformer 单一的整步前馈层拆成前后两片权重为 $\frac{1}{2}$ 的半步前馈层，将多头自注意力（MHSA）与卷积模块（Conv）严丝合缝地夹在中间。设第 $i$ 块输入特征序列为 $\mathbf{x} _ i \in \mathbb{R} ^ {L \times d}$，四步变换严格定义为：

$$\tilde{\mathbf{x}} _ i = \mathbf{x} _ i + \frac{1}{2} \operatorname{FFN} _ 1(\mathbf{x} _ i)$$

$$\mathbf{x}' _ i = \tilde{\mathbf{x}} _ i + \operatorname{MHSA}(\tilde{\mathbf{x}} _ i)$$

$$\mathbf{x}'' _ i = \mathbf{x}' _ i + \operatorname{Conv}(\mathbf{x}' _ i)$$

$$\mathbf{y} _ i = \operatorname{LayerNorm}\left(\mathbf{x}'' _ i + \frac{1}{2} \operatorname{FFN} _ 2(\mathbf{x}'' _ i)\right)$$

每个子模块均采用 **Pre-Norm** 结构（先过 `LayerNorm` 再做算子变换，末尾加 Dropout 残差回加）：

1. **半步前馈模块（FFN）**：`LayerNorm` → 线性扩展至 $4d$ → `Swish` 激活（$z \cdot \sigma(z)$）→ Dropout → 线性投回 $d$ → Dropout。两片半步 FFN 与单片整步 FFN 隐维相同时，在前后分别对“进入注意力的特征”和“卷积精修后的特征”做非线性通道混合，特征表达力显著优于单后置 FFN。
2. **带相对位置编码的多头自注意力（MHSA）**：直接沿用 Transformer-XL 的相对正弦位置编码。对于第 $t$ 帧查询与第 $s$ 帧键，注意力未归一化打分拆解为“内容–内容交互”与“内容–相对距离交互”两项：

$$e _ {t, s} = \mathbf{q} _ t ^ {\top} \mathbf{W} _ {k, E} \mathbf{x} _ s + \mathbf{q} _ t ^ {\top} \mathbf{W} _ {k, R} \mathbf{r} _ {t - s} + \mathbf{u} ^ {\top} \mathbf{W} _ {k, E} \mathbf{x} _ s + \mathbf{v} ^ {\top} \mathbf{W} _ {k, R} \mathbf{r} _ {t - s}$$

   其中 $\mathbf{r} _ {t - s}$ 仅依赖两帧之间的相对时间间隔 $t - s$，$\mathbf{u}, \mathbf{v} \in \mathbb{R} ^ {d _ h}$ 为可学习全局偏置。语音句子短则 1 秒、长则几十秒，相对位置编码消除了绝对帧号外推时的退化。
3. **门控一维深度可分离卷积模块（Conv，全篇最大增益源）**：为什么卷积必须放在 MHSA **之后**？因为 MHSA 先把全句上下文汇聚到每一帧的隐向量上，紧接着卷积模块在“已知全句语境”的特征图上做局部锐化：
   - 第一步经 `LayerNorm` 与 $1 \times 1$ 逐点卷积将通道从 $d$ 扩至 $2d$，拆成两半 $\mathbf{a}, \mathbf{b} \in \mathbb{R} ^ {L \times d}$ 做 **GLU 门控激活** $\mathbf{g} = \mathbf{a} \odot \sigma(\mathbf{b})$，动态滤除无关频段或背景噪声帧；
   - 第二步过核宽 $K = 32$ 的 **1D 深度卷积（Depthwise Conv）**，每个通道独立在相邻 32 帧上滑动聚合，随后接 `BatchNorm`、`Swish` 激活与第二层 $1 \times 1$ 逐点卷积（$d \to d$）实现跨通道融合。

### 3. 感受野与参数效率算例（S / M / L 三档配置）

核对一笔具体的算力与参数账，就能看清为什么 Conformer 能以小博大：

- **单层局部时间跨度**：下采样后每帧代表 $40\text{ ms}$，核宽 $K = 32$ 的一维深度卷积在**仅仅一层内**就覆盖了 $32 \times 40\text{ ms} = 1.28\text{ s}$ 的连续局部声学窗口——刚好完整囊括一个多音节词的协同发音过渡，既不会像 $K = 3$（$120\text{ ms}$）那样视野过窄，也不会像 $K = 65$（$2.6\text{ s}$）那样越界抢夺自注意力的全局职责并引发过拟合。
- **深度可分离卷积的参数节省**：在 Conformer(L)（$d = 512, K = 32$）中，若用标准 1D 卷积，单层卷积核需 $K \cdot d ^ 2 = 32 \times 512 \times 512 = 8,388,608$（约 **8.39M**）参数；改用 1D 深度卷积后，空间滤波权重仅需 $K \cdot d = 32 \times 512 = 16,384$（**缩小 512 倍**），加上前后两层逐点卷积（$2 d ^ 2 + d ^ 2 = 3 \times 512 ^ 2 = 786,432$），整个卷积模块仅约 **0.80M** 参数！
- **家族缩放旋钮与极简解码器**：论文固定 $K = 32$ 与单层 LSTM RNN-T 解码器，仅调节层数、编码宽度与注意力头数构建三档模型：

| 模型档位 | 参数总量 | 编码层数 $N$ | 编码维 $d$ | 注意力头数 $H$ | 卷积核 $K$ | 单层 LSTM 解码维 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Conformer(S)** | 10.3M | 16 | 144 | 4 | 32 | 320 |
| **Conformer(M)** | 30.7M | 16 | 256 | 4 | 32 | 640 |
| **Conformer(L)** | 118.8M | 17 | 512 | 8 | 32 | 640 |

由于编码器已将全局语境与局部声学特征提取充分，解码侧仅需一层轻量 LSTM 配合 RNN-T 损失即可高质量出字；推理时可选用浅融合（Shallow Fusion）叠加外接 3 层 LSTM 语言模型（宽 4096，词级困惑度 63.9）：$\log P _ {\text{total}}(\mathbf{y} \mid \mathbf{x}) = \log P _ {\text{RNN-T}}(\mathbf{y} \mid \mathbf{x}) + \lambda \log P _ {\text{LM}}(\mathbf{y})$。

---

## 关键实验与消融

全部实验在 **LibriSpeech**（970 小时标注有声书语音 + 800M 词外接语言模型语料）上评测，优化采用 Adam（$\beta _ 1 = 0.9, \beta _ 2 = 0.98$）、10k 步预热 Transformer 学习率调度，配合 Dropout $0.1$、$L _ 2$ 权重衰减 $10 ^ {-6}$ 与权重变分噪声（Variational Noise）抑制深层过拟合。

### 1. 主榜单对比：30.7M 反超 139M 纯 Transformer（论文 Table 2）

| 模型架构 | 参数量 | 无外接 LM WER (%)<br>(test-clean / test-other) | 加外接 LM WER (%)<br>(test-clean / test-other) |
| :--- | :---: | :---: | :---: |
| QuartzNet 15×5（纯 1D 可分离 CNN） | 18.9M | 3.9 / 11.3 | 2.7 / 8.3 |
| Transformer Transducer（纯自注意力） | 139.0M | 2.4 / 5.6 | 2.0 / 4.6 |
| ContextNet(S)（CNN + SE 全局池化） | 10.8M | 2.9 / 7.0 | 2.3 / 5.5 |
| ContextNet(M) | 31.4M | 2.4 / 5.4 | 2.0 / 4.5 |
| ContextNet(L) | 112.7M | 2.1 / 4.6 | 1.9 / 4.1 |
| **Conformer(S)** | **10.3M** | **2.7 / 6.3** | **2.1 / 5.0** |
| **Conformer(M)** | **30.7M** | **2.3 / 5.0** | **2.0 / 4.3** |
| **Conformer(L)** | **118.8M** | **2.1 / 4.3** | **1.9 / 3.9** |

核心证据非常清晰：**30.7M** 的 Conformer(M) 在无 LM 和有 LM 两种设定下全面击败参数量是它 **4.5 倍（139M）** 的 Transformer Transducer（test-other 无 LM 从 `5.6%` 压到 `5.0%`）；小尺寸 10.3M 档在噪声口音更重的 `test-other` 上也比同体量 ContextNet(S) 降低 `0.7` 个百分点词错误率。

### 2. 逐项剥离消融与排列顺序对比（论文 Table 3 & Table 4）

将 Conformer(L)（无外接 LM）逐块退化回普通 Transformer Transducer，并在开发集对比卷积与注意力的拓扑组合：

| 消融分组 | 模型结构变体 | dev-clean / dev-other (%) | test-other WER (%) ↓ |
| :--- | :--- | :---: | :---: |
| **部件剥离消融** | **完整 Conformer(L)** | — | **4.3** |
| | 将 Swish 激活全部替换为 ReLU | — | 4.5 |
| | **直接移除卷积模块（w/o Conv Block）** | — | **4.9**（单步恶化最大：`+0.6`） |
| | 移除卷积模块 + 双半步 Macaron 改单片 FFN | — | 5.0 |
| | 再移除相对位置编码（退化为纯 Transformer） | — | 5.6 |
| **拓扑顺序消融** | **串行：卷积放在自注意力之后（本文默认）** | **1.9 / 4.4** | — |
| | 串行：卷积放在自注意力之前 | 1.9 / 4.5 | — |
| | 串行：深度卷积替换为带权共享的 Lightweight Conv | 2.0 / 4.8 | — |
| | 并行：自注意力与卷积双分支并列输出拼接 | 2.0 / 4.9 | — |

卷积核宽扫描 $\lbrace 3, 7, 17, 32, 65 \rbrace$ 在无 LM `dev-other` 上呈典型的 U 型曲线，在 $K = 32$ 达到谷底（$K = 65$ 反而回升变差）。消融闭环证明：**卷积模块贡献了从纯 Transformer 到 Conformer 一半以上的收益**，且“先全局注意力、后局部深度卷积”的串行交织明显优于并行双分支（`4.4%` vs `4.9%`）。

---

## 失效边界与工程代价

1. **流式识别中的 BatchNorm 与非因果泄漏隐患（部署头号陷阱）**：原版 Conformer 拥有全句双向 MHSA、左右对称的 $K = 32$ 深度卷积以及跨时间与样本统计均值的 **BatchNorm**。在具身机器人“边听人说话边实时动作”的低延迟流式 ASR 部署中，小 batch 或逐帧增量推理会导致 BatchNorm 统计量严重偏移甚至跨帧泄漏未来能量。工业界落地流式 Conformer（如 FastConformer / Emformer / U2++）必须将深度卷积改为**因果左填充卷积**、将注意力改为**分块受限注意力（Chunked Attention）**，并把 `BatchNorm` 替换为 `LayerNorm` 或 `GroupNorm`。
2. **超长连续录音的平方复杂度瓶颈**：即使经过 $4\times$ 下采样，1 分钟音频仍有 $1500$ 帧，10 分钟会议录音达 $15,000$ 帧，全序列 MHSA 的 $O(L ^ 2)$ 显存与延迟无法直接吞吐长音频，必须外挂 VAD 切片或滑窗缓存。
3. **纯声学监督对强分布外噪声与罕见词的脆弱性**：970 小时有声书监督训练出的编码器缺乏开放世界常识，面对家庭服务机器人常见的电视背景人声干扰、远场强混响或未见专有名词时，无外接 LM 的同音词误判明显增多——这也引出了后续两条演进路线：一条是用自监督预训练喂饱 Conformer（如 `w2v-BERT` / USM），另一条是用 68 万小时网页弱监督直接端到端训出 [Whisper](/papers/whisper/)。

---

## 技术谱系与导读关联

- **上游思想来源**：自注意力骨架源自 Transformer，相对正弦位置编码源自 `Transformer-XL`，双半步前馈夹心源自 `Macaron-Net`，局部深度可分离卷积吸收了 `QuartzNet` 与 `ContextNet` 的轻量化卷积路线。
- **下游深远辐射**：Conformer 迅速取代 BLSTM 与纯 Transformer 成为语音社区的默认声学骨干——[AudioLM](/papers/audiolm/)、[MusicLM](/papers/musiclm/) 与 [SeamlessM4T](/papers/seamless-m4t/) 底层的自监督编码器 `w2v-BERT` / `w2v-BERT 2.0` 以及 Google USM / [AudioPaLM](/papers/audiopalm/) 编码端全部以 Conformer 为核心计算块；其“局部卷积 + 全局注意力串行融合”范式还反向启发了计算机视觉中的 CoAtNet。
- **与本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** 语音识别与声学表征基石部分。把本篇的**“架构归纳偏置极致化（Conformer 30.7M 小参数高精度）”**与 [Whisper](/papers/whisper/) 的**“68 万小时弱监督数据规模极致化（标准 Transformer 零样本抗噪）”**对照阅读，可以完整看清现代机器人语音感知前端在“算子效率”与“数据泛化”两端的演进逻辑。

---

## 原文信息

```bibtex
@inproceedings{gulati2020conformer,
  title     = {Conformer: Convolution-augmented Transformer for Speech Recognition},
  author    = {Gulati, Anmol and Qin, James and Chiu, Chung-Cheng and Parmar, Niki and Zhang, Yu and Yu, Jiahui and Han, Wei and Wang, Shibo and Zhang, Zhengdong and Wu, Yonghui and Pang, Ruoming},
  booktitle = {Proc. Interspeech 2020},
  pages     = {5036--5040},
  year      = {2020}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2005.08100](https://arxiv.org/abs/2005.08100)
- **评测基准**：LibriSpeech（970 小时英文标注有声书语音）
