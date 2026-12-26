---
title: Stable Audio
slug: stable-audio
topic: auditory
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2402.04825'
venue: ICML
year: 2024
era: frontier
num: 24
generated_at: 2026-07-01T00:00:00.000Z
---

# Stable Audio：基于时长条件与连续 VAE 潜空间的快速全频带立体声扩散生成

## 一句话总结（TL;DR）

Stability AI 提出的 **Stable Audio**（ICML 2024 *Fast Timing-Conditioned Latent Audio Diffusion*）针对既往音频扩散模型只能生成 10 秒残缺切片、而自回归 Token 模型生成分钟级高采样率音频极慢的双重瓶颈，训练了一个时间下采样率达 **$1024\times$** 的全卷积连续音频变分自编码器（VAE），将 **44.1 kHz 双声道立体声**压缩为 **43.07 Hz、64 维**的紧凑连续潜序列，并在 **907M 参数的 1D 潜空间扩散主干**（初代采用含交叉注意力的 1D U-Net，后续在 Stable Audio Open / 2.0 中平滑升级为 1D Diffusion Transformer `DiT`）中联合注入 `CLAP` 文本特征与**精确到秒的时间窗口条件（`seconds_start` 与 `seconds_total`）**。在单张 A100 GPU 上仅需 **8 秒**（100 步 DPM-Solver++）即可一次性渲染长达 **95 秒**的 44.1 kHz 立体声完整乐曲（具备前奏、展开与精确收尾），比自回归 `MusicGen-large-stereo`（295 秒）快 **36.9 倍**，并将 MusicCaps 95 秒长音频的 $\text{FD} _ {\text{openl3}}$ 分布失真从 216.07 大幅压低至 **108.69**。

---

## 场景与核心痛点

在影视配乐、游戏交互环境音生成或具身机器人多模态拟真声效合成中，用户不仅需要通过文字指定声音内容（如 *"128 BPM 工业科技舞曲鼓点，带金属混响"*），更要求**达到 CD 级 44.1 kHz 立体声保真度、支持一分半钟以上的完整时长，且音频必须精确在指定秒数（例如 47.0 秒）内自然起承转合收尾**，而不是播到第 47 秒被生硬一刀切断。

在 Stable Audio 之前，两条主流音频生成范式全部卡死在“长度—保真度—速度—结构完整性”的不可能三角上：

1. **原始波形高带宽墙**：44.1 kHz 双声道立体声每秒包含 $44100 \times 2 = 88,200$ 个浮点采样点，一段 $95.1\text{ s}$ 的音乐多达 **$8.39 \times 10 ^ 6$ 个数值**，直接在时域波形上跑注意力或去噪在显存上完全不可行。
2. **离散 Codec Token 自回归路线（[AudioLM](/papers/audiolm/) / [MusicLM](/papers/musiclm/) / MusicGen）的串行龟速**：将音频经 [SoundStream](/papers/soundstream/) 或 [EnCodec](/papers/encodec/) 离散化为 $50\text{–}75\text{ Hz} \times 4\text{–}12$ 层 RVQ 整数后自回归接龙，虽然连贯，但每生成 1 秒立体声都要串行执行数百次 Transformer 前向。实测 `MusicGen-large-stereo`（且采样率仅 32 kHz）在 A100 上生成一段 95 秒音乐耗时高达 **295 秒**，无法支撑快速交互创作。
3. **初代梅尔谱潜空间扩散（AudioLDM / AudioLDM 2 / Riffusion）的“10 秒随机腰斩病”**：这些方法把单声道 16 kHz 音频转成二维梅尔频谱图，套用图像 Stable Diffusion 的 2D U-Net + HiFi-GAN 声码器，训练时只能从长音乐里**随机盲裁固定 10 秒切片**。由于模型根本不知道当前这 10 秒处于全曲的开头、高潮还是结尾，也不具备立体声相位还原能力，生成出来的声音永远是“无头无尾的中间半截”，强行拉长则原地循环崩坏。

Stable Audio 的核心洞察非常干脆：**第一，彻底抛弃有损相位的梅尔谱声码器与离散 RVQ 码本，专门训一个 $1024\times$ 极高时间压缩比的 44.1 kHz 立体声连续高斯 VAE；第二，在随机裁剪训练时把“当前切片起始秒数 `seconds_start` 与原曲总秒数 `seconds_total`”显式喂给扩散网络**，让模型学会在任意指定时长内自主安排前奏、高潮与静音收尾。

---

## 方法拆解

### 1. 端到端潜空间扩散架构与张量压缩账本

设目标画布上限为 $T = 4,194,304$ 个立体声采样点（采样率 $f _ s = 44,100\text{ Hz}$ 下精确对应 $4194304 / 44100 \approx \mathbf{95.11\text{ 秒}}$）。从原始立体声波形到时间条件潜空间去噪的完整数据流如下：

```
训练原始波形 x ∈ R^{2 × 4194304} (44.1 kHz 立体声, 95.11s 满画布; 若原曲仅 47s 则后 48.11s 补静音)
 │
 ▼ [全卷积连续音频 VAE 编码器 E] (ResNet 1D 卷积块 + Snake 周期激活, 总步长下采样 M = 1024×)
连续高斯潜表示 z_0 ∈ R^{64 × 4096} (通道 C_z = 64, 潜帧率 f_z = 44100 / 1024 ≈ 43.07 Hz, 长度 L_z = 4096)
 │
 ▼ 正向连续加噪 z_σ = α_σ · z_0 + σ · ε
 ┌──────────────────────── 1D 潜空间去噪主干 (论文 907M 1D U-Net / 后续演进为 1D DiT) ───────────────────────┐
 │  输入带噪潜序列 z_σ ∈ R^{64 × 4096}                                                                       │
 │   ▲ 注入三路条件信号：                                                                                    │
 │   ├─ 1. 扩散噪声步 σ ──► 正弦时间步嵌入 → 加性调制 ResNet/Transformer 层                                  │
 │   ├─ 2. 文本提示 Prompt ──► LAION-CLAP 文本塔倒数第二层词级序列 E_text ∈ R^{L_tok × 768} ─┐               │
 │   └─ 3. 时长锚点 (seconds_start, seconds_total) ──► 正弦傅里叶位置嵌入 τ_start, τ_total ──┴─► 交叉注意力! │
 │                                                                                                           │
 │  (ICML 24 原版采用 4 层级对称 1D U-Net, 通道 [1024, 1024, 1024, 1280], 内嵌自注意力与交叉注意力块)        │
 └───────────────────────────────────────────────────────────────────────────────────────────────────────────┘
 │  (推理期：从纯高斯噪声出发，DPM-Solver++ 采样 100 步 + CFG w=7.0，单卡 A100 耗时 ~8s)
 ▼
去噪潜序列 ẑ_0 ∈ R^{64 × 4096} ──► [全卷积 VAE 解码器 D (上采样 1024×)] ──► x̂ ∈ R^{2 × 4194304}
 │
 ▼ 按用户指定的 seconds_total (如 47.0s) 直接裁掉尾部生成的静音段 ──► 精确 47.0 秒完整起承转合立体声!
```

### 2. 三大核心技术机制与数学推导

#### （1）$1024\times$ 连续音频 VAE 与 Snake 周期归纳偏置

音频 VAE 采用纯一维全卷积对称编码器-解码器（约 133M 参数，借鉴 Descript Audio Codec `DAC` 与 [EnCodec](/papers/encodec/) 的高保真压缩经验），包含 5 级带步长下采样残差块（总乘积下采样率 $M = 1024$），并在全部非线性层使用对周期性谐波具有强外推归纳偏置的 **Snake 激活函数**：

$$\operatorname{Snake} _ a(x) = x + \frac{1}{a} \sin ^ 2(a x)$$

其中频率参数 $a$ 可按通道学习，使解码器在 $1024\times$ 极端上采样时仍能合成干净的高频泛音相位而不产生棋盘格金属音。编码器在瓶颈处输出均值与方差参数以重参数化采样 $C _ z = 64$ 维连续潜向量，**刻意不做离散 RVQ 量化**——既避开了离散码本截断造成的高频量化底噪，又直接契合连续高斯扩散理论。训练损失结合了基于人耳感知 A 计权的多分辨率 STFT 频谱重建损失、基于多尺度复数 STFT 判别器的对抗与特征匹配损失，以及极弱的 KL 散度正则项（权重 $10 ^ {-4}$，仅约束潜空间方差不爆炸而不牺牲重建保真度）。

**维度压缩算例**：对于 95.11 秒 44.1 kHz 立体声，原始张量含 $2 \times 4,194,304 = 8,388,608$ 个浮点数；经过 $M = 1024$ 下采样后，帧率降至：

$$f _ z = \frac{44100}{1024} \approx 43.066\text{ Hz}\quad(\text{每帧跨度约 } 23.22\text{ ms})$$

潜张量形状收缩为 $64 \times 4096$（仅 $262,144$ 个浮点数）——**总数据维度压缩了 $32$ 倍，而决定自注意力平方开销 $O(L ^ 2)$ 的时间序列长度更是惊人地压缩了 $1024$ 倍（从四百多万步压到仅 $4096$ 帧）**！这正是单卡 8 秒一次并行去噪 95 秒音频的物理前提。

#### （2）`seconds_start` 与 `seconds_total` 时长条件几何

模型画布固定为 $L _ z = 4096$ 帧（$95.11\text{ s}$），如何精确生成任意长度（如 12 秒音效或 47 秒配乐，甚至拼接出更长乐曲）？论文设计了一对物理含义极清晰的秒级标量条件 $(t _ {\text{start}}, t _ {\text{total}})$：
- **情况 A（原音频短于 95.1 秒，如一段 47 秒的完整曲目）**：训练时从 $t _ {\text{start}} = 0$ 截取，把第 47 秒到 95.11 秒尾部补满零静音，向网络传入 `seconds_start = 0, seconds_total = 47`。网络由此学会：当看到 `total = 47` 时，必须在第 0–47 秒内走完“前奏→主干→尾奏自然衰减收尾”，并在第 47 秒准时进入静音！推理时同样传入 `(0, 47)`，生成后把 47 秒后的静音一裁，就是首尾严丝合缝的 47 秒完整作品。
- **情况 B（原音频长于 95.1 秒，如一首 210 秒的交响乐，随机从第 60 秒截到 155.1 秒）**：传入 `seconds_start = 60, seconds_total = 210`。模型立刻知道“这只是 210 秒长曲的中间腹地”，不会在开头强加前奏、也不会在第 95 秒强行收尾，从而支持推理期的滑窗续写（Outpainting）。

两个标量经正弦傅里叶特征映射与多层感知机编码为时间嵌入向量 $\boldsymbol{\tau}(t _ {\text{start}}), \boldsymbol{\tau}(t _ {\text{total}}) \in \mathbb{R} ^ {768}$；与此同时，文本提示经冻结的 `LAION-CLAP` 文本编码器提取**倒数第二层的词级 Token 序列特征** $\mathbf{E} _ {\text{text}} \in \mathbb{R} ^ {L _ {\text{tok}} \times 768}$（保留每个修饰词的细粒度特征而非压成单一池化向量），与两个时长嵌入沿序列维拼接成联合条件矩阵 $\mathbf{C} = [\mathbf{E} _ {\text{text}}; \boldsymbol{\tau}(t _ {\text{start}}); \boldsymbol{\tau}(t _ {\text{total}})]$，通过交叉注意力（Cross-Attention）逐层引导去噪（同时将时长嵌入也叠加到扩散噪声步嵌入上）。

#### （3）v-Prediction 连续时间扩散目标与主干演进（1D U-Net → DiT）

在连续噪声调度 $\sigma \in [\sigma _ {\min}, \sigma _ {\max}]$ 下，设干净潜变量为 $\mathbf{z} _ 0$、标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，加噪样本为 $\mathbf{z} _ {\sigma} = \alpha _ {\sigma} \mathbf{z} _ 0 + \sigma \boldsymbol{\epsilon}$（满足 $\alpha _ {\sigma} ^ 2 + \sigma ^ 2 = 1$）。网络采用在高信噪比与低信噪比两端梯度更均衡的 **v-prediction（速度预测）** 参数化目标：

$$\mathbf{v} _ {\sigma} = \alpha _ {\sigma} \boldsymbol{\epsilon} - \sigma \mathbf{z} _ 0$$

$$\mathcal{L} _ {\text{diff}}(\theta) = \mathbb{E} _ {\mathbf{z} _ 0, \boldsymbol{\epsilon}, \sigma} \left\lVert \hat{\mathbf{v}} _ {\theta}\left(\mathbf{z} _ {\sigma}, \sigma, \mathbf{C}\right) - \mathbf{v} _ {\sigma} \right\rVert _ 2 ^ 2$$

训练时以 $0.1$ 概率随机丢弃条件做无分类器引导（Classifier-Free Guidance，推理取引导强度 $w = 7.0$）：

$$\hat{\mathbf{v}} _ {\text{CFG}} = \hat{\mathbf{v}} _ {\theta}(\mathbf{z} _ {\sigma}, \sigma, \varnothing) + w \cdot \left(\hat{\mathbf{v}} _ {\theta}(\mathbf{z} _ {\sigma}, \sigma, \mathbf{C}) - \hat{\mathbf{v}} _ {\theta}(\mathbf{z} _ {\sigma}, \sigma, \varnothing)\right)$$

**关于去噪主干架构的一手核实说明**：在 ICML 2024 原论文（arXiv:2402.04825，即初代 Stable Audio 1.0）中，去噪网络 $\hat{\mathbf{v}} _ {\theta}$ 是一个 **907M 参数的 4 层级对称 1D U-Net**（源自 Moûsai 架构升级，通道配置为 `[1024, 1024, 1024, 1280]`，在深层残差块间密集穿插 1D 自注意力与交叉注意力层）；而在紧随其后的开源版 **Stable Audio Open** 与 **Stable Audio 2.0** 中，团队原封不动保留了这套“$44.1\text{ kHz}$ 连续 VAE + `CLAP/T5` 文本 + `(seconds_start, seconds_total)` 时长条件 + v-objective”核心配方，仅将中间的 1D U-Net 主干替换为带旋转位置编码（RoPE）的 **1D Diffusion Transformer（DiT）**，从而进一步将生成画布扩展至 3 分钟以上。

---

## 关键实验与消融

为彻底规避未经授权抓取网络音乐的版权争议，模型完全在商业授权音频库 **AudioSparx**（共 **806,284 条**立体声音频、总计约 **19,500 小时**音乐与音效，配结构化元数据拼接文本提示）上从头训练。评测指标采用基于 OpenL3 立体声嵌入的分布距离 **$\text{FD} _ {\text{openl3}}$**（支持 44.1 kHz 双声道全频带评估，**越低音质与立体声场越真实**）、基于 PaSST 分类器的语义散度 **$\text{KL} _ {\text{passt}}$**（**越低越准**）、音文对齐分 **$\text{CLAP} _ {\text{score}}$**（**越高越贴合提示**）以及单张 A100 GPU 推理耗时。

### 1. 95 秒全长高采样率生成正面对比（论文 Table 1 底部核心榜单，MusicCaps）

| 生成模型 | 输出采样率 / 声道 | 单次生成时长 | $\text{FD} _ {\text{openl3}}$ ↓ | $\text{KL} _ {\text{passt}}$ ↓ | $\text{CLAP} _ {\text{score}}$ ↑ | 单卡 A100 推理耗时 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MusicGen-large（自回归 EnCodec Token） | 32 kHz / 单声道 | 95 sec | 197.12 | 0.85 | 0.36 | 242 sec |
| MusicGen-large-stereo（双通道延迟自回归） | 32 kHz / 立体声 | 95 sec | 216.07 | 1.04 | 0.32 | 295 sec |
| **Stable Audio（100 步 DPM-Solver++）** | **44.1 kHz / 立体声** | **95 sec** | **108.69** | **0.80** | **0.46** | **8 sec**（快 **36.9×**） |

这组对照直接奠定了潜空间扩散在长时高保真音频生成中的速度与音质优势：
1. **36.9 倍推理加速与全频带立体声碾压**：自回归 `MusicGen-large-stereo` 为了拼出 95 秒 32 kHz 立体声，必须在多码本序列上串行蹦将近五分钟（`295 s`，慢于实时 3 倍）；Stable Audio 用 100 步二阶 ODE 求解器 `DPM-Solver++` 在 4096 帧潜空间上整段并行去噪，**8 秒即出 95 秒 44.1 kHz 立体声（实时因子的近 12 倍快）**，且全频带立体声 $\text{FD} _ {\text{openl3}}$ 直接腰斩（`216.07 -> 108.69`）。
2. **时长可控性与结构完整性验证**：在给定从 5 秒到 90 秒的不同 `seconds_total` 测试中，输出音频的非静音有效能量包络与目标秒数高度吻合；主观盲听与定性频谱分析确认，当指定短时长（如 15 秒）时模型会自动压缩铺垫并在第 14–15 秒做出乐句收束，彻底消除了无时长条件扩散模型的“半截腰斩感”。
3. **数据集领域分布消融（MusicCaps vs AudioCaps）**：在 10 秒标准基准对比中，Stable Audio 在音乐基准 `MusicCaps` 上全面领先 `AudioLDM 2` 与 `MusicGen`；而在偏重日常零散环境声（如狗叫、马桶冲水、汽车鸣笛）的 `AudioCaps` 上，虽然保持强竞争力，但因 `AudioSparx` 商业曲库超过 90% 为配乐与专业合成音效、日常粗糙生活噪音占比较低，其 `KL` 指标略受训练分布偏置制约（这一观察也直接促使后续 `Stable Audio Open` 专门在 Freesound 开源音效库上重训以强化环境音效）。

---

## 失效边界与工程代价

1. **非流式整段去噪带来的首包响应延迟（实时交互红线）**：虽然“8 秒生成 95 秒音频”的平均吞吐率极高，但扩散模型必须把全部 $4096$ 帧潜变量**同时去噪完 100 步**才能送进 VAE 解码出第一毫秒的声音——首包等待延迟（Time-to-First-Audio）固定在数秒级。对于具身机器人需要根据物理碰撞瞬间（$< 30\text{ ms}$）实时流式发出交互反馈音或边想边说的流式对话场景，未经一致性蒸馏（Consistency Distillation）或分块因果扩散改造的标准潜空间扩散无法直接套用。
2. **固定潜空间画布上限与细粒度时间轴编排缺失**：原版画布硬上限为 $L _ z = 4096$ 帧（$95.1\text{ s}$），超出 95 秒必须靠滑窗重绘拼接，跨窗衔接处偶发调性或节拍滑移；同时，`seconds_start / seconds_total` 只能约束“整段起止总长”，无法在单条文本 Prompt 里精确编排时间轴事件（例如无法强制控制 *"第 12.5 秒玻璃碎裂，第 25.0 秒警笛由远及近"*）。
3. **人声歌词合成空白与 VAE 极端高频瞬态瓶颈**：由于授权训练集以纯器乐和环境音效为主且 `CLAP` 文本塔不含音素级对齐能力，模型无法生成吐字清晰的人声演唱；此外 $1024\times$ 极高倍率压缩虽保住了宏观听感，但在极端高频密集瞬态（如密集交响铜管齐奏或机器人高频机械冲击声）上仍存在轻微的相位涂抹。

---

## 技术谱系与导读关联

- **两大上游源流合流**：生成框架直接移植自图像领域的 `Stable Diffusion（LDM）` 与两阶段音频扩散先驱 `Moûsai`；底层 $44.1\text{ kHz}$ 连续压缩 VAE 则直接吸收了 [SoundStream](/papers/soundstream/)、[EnCodec](/papers/encodec/) 与 `DAC` 的多尺度频谱对抗重构损失与 Snake 周期激活设计，只是刻意去掉了离散 RVQ 层保留连续高斯瓶颈；跨模态文本对齐则源自音频版 [CLIP](/papers/clip/)——`LAION-CLAP`。
- **与自回归 Token 阵营的正面对照**：将本篇与 [AudioLM](/papers/audiolm/)、[MusicLM](/papers/musiclm/) 对照阅读，恰好代表了现代生成式 AI 在听觉领域的两条主干道——**“离散 RVQ Token + 自回归 Transformer（擅长局部因果流式与语音语义耦合，但长序列串行极慢）”** vs **“连续高压缩 VAE + 时长条件潜空间扩散（擅长全局结构规划、44.1 kHz 立体声高保真与数十倍并行加速）”**。
- **与本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** 听觉生成前沿与连续潜空间建模。对于具身智能研究而言，Stable Audio 不仅提供了高逼真度的物理环境声学仿真器（为机器人合成任意指定时长的环境干扰音做域随机化训练），其“高倍率一维连续 VAE + 显式起止时长条件扩散”的数学结构，也与机器人长时程连续轨迹扩散策略（Diffusion Policy）高度相通。

---

## 原文信息

```bibtex
@inproceedings{evans2024stableaudio,
  title     = {Fast Timing-Conditioned Latent Audio Diffusion},
  author    = {Evans, Zach and Carr, CJ and Taylor, Josiah and Hawley, Scott H. and Pons, Jordi},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  volume    = {235},
  pages     = {12649--12665},
  year      = {2024},
  publisher = {PMLR},
  url       = {https://arxiv.org/abs/2402.04825}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2402.04825](https://arxiv.org/abs/2402.04825)
- **后续开源实现参考（stable-audio-tools）**：[https://github.com/Stability-AI/stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools)
