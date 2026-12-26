---
title: EnCodec
slug: encodec
topic: auditory
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2210.13438'
venue: TMLR
year: 2023
era: classic
num: 19
generated_at: 2026-07-01T00:00:00.000Z
---

# EnCodec：基于单频谱判别器与梯度损失平衡器的高保真神经音频编解码器

## 一句话总结（TL;DR）

Meta 提出的 **EnCodec** 构建了支持 **1.5–24 kbps** 多码率一体化的实时神经音频编解码器：通过总下采样率为 $320\times$ 的一维因果卷积与双层 LSTM 编码器将 **24 kHz 单声道**（或 48 kHz 立体声）波形压缩为 **75 Hz**（或 150 Hz）连续隐向量，再经最多 32 层残差向量量化（RVQ）离散化为整数 Token 矩阵。论文通过**单一多尺度复数 STFT 判别器（MS-STFT）**简化对抗管线，首创**基于梯度范数移动平均解耦的损失平衡器（Loss Balancer）**根治多目标 GAN 训练发散，并引入轻量因果 Transformer 算术熵编码额外无损削减 **25%–40%** 码率。其 24 kHz 流式版本初始延迟仅 **13.3 ms**（单核 CPU 达 10 倍实时），在 3 kbps 音乐上的主观 MUSHRA 音质超越 12 kbps Opus 与 6 kbps Lyra-v2，同时成为 MusicGen、AudioGen、VALL-E 等音频生成大模型的标准离散声学分词底座。

---

## 场景与核心痛点

音频编解码既要在极窄带宽下无伪影地传输语音与音乐，又要充当音频生成大模型的“离散分词器（Audio Tokenizer）”。在 EnCodec 之前，传统信号处理方案与初代神经编解码器各自卡在工程与训练瓶颈上：

1. **传统信号处理编解码器（Opus / EVS / MP3）的低码率崩塌与连续流壁垒**：Opus 与 EVS 依靠线性预测编码（LPC）和修正离散余弦变换（MDCT）配合手工心理声学掩蔽规则，在 $12\text{–}24\text{ kbps}$ 表现优异；但一旦压到 **$\le 3\text{ kbps}$**（尤其是多声部音乐或含复杂环境背景音的语音），高频泛音被一刀切掉，声音严重发闷并伴随金属水下伪影。同时，它们输出的是变长打包比特流，无法提供固定时间步对齐的离散词表 ID 给自回归 Transformer 建模。
2. **初代神经编解码器（[SoundStream](/papers/soundstream/)）的多判别器冗余与对抗梯度打架**：SoundStream 奠定了“全卷积编解码 + 残差向量量化（RVQ）+ 对抗损失”的路线，但它同时堆叠了多尺度波形判别器（MSD）与单尺度频谱判别器，训练开销大；更棘手的是，时域 $L _ 1$ 损失、多尺度频谱损失、GAN 对抗损失与特征匹配损失回传到解码器输出端的**梯度范数相差几个数量级且随判别器强弱剧烈震荡**——手工微调权重系数稍有失衡，训练就会瞬间发散崩溃（SI-SNR 跌至负数）。

EnCodec 的目标是在一套开源架构里同时打通四件事：**单 CPU 核可跑的低延迟流式编解码（13.3 ms）、单模型覆盖 1.5–24 kbps 全码率高保真重建、对超参不敏感的防崩训练配方、以及可直接喂给下游生成模型的紧凑离散 Token 与无损熵压缩。**

---

## 方法拆解

### 1. 信号链路、流式/非流式双模式与张量维度

EnCodec 提供 **24 kHz 单声道**（主攻低延迟实时通信与通用音频 Token 化）与 **48 kHz 立体声**（主攻高保真音乐压缩，压缩比高达 $256\times$）两套配置。以 24 kHz 单声道输入 $\mathbf{x} \in \mathbb{R} ^ {1 \times T}$（设 1 秒片段 $T = 24,000$）为例，完整架构如下：

```
输入波形 x ∈ R^{1 × 24000} (24 kHz 单声道, 1 秒; 流式模式全部采用因果左填充)
 │
 ▼ [SEANet 1D 卷积 + LSTM 编码器 E]
   首层 1D Conv (核宽 7, C = 32)
   → 4 个残差下采样块, 步长依次为 (2, 4, 5, 8), 通道每次翻倍 (32→64→128→256→512)
   → 2 层单向 LSTM (捕获秒级时序上下文) → 尾层 1D Conv 投影至 D = 128 维
 │  (总时间下采样倍率 M = 2 × 4 × 5 × 8 = 320, 每帧对应 320 个采样点 = 13.33 ms)
 ▼
连续潜在序列 Z ∈ R^{128 × 75} (帧率 f_z = 24000 / 320 = 75 Hz)
 │
 ▼ [残差向量量化器 RVQ] 最多 N_q = 32 层码本, 每层 N = 1024 项 (10 bits/码)
   训练时随机采样激活层数 n_q ∈ {2, 4, 8, 16, 32} (结构化 Quantizer Dropout)
 │
 ├──► 离散整数 Token 矩阵 K ∈ {0..1023}^{n_q × 75} (可直接作为 AudioGen/MusicGen/VALL-E 词表)
 │       └─► [可选：5 层因果 Transformer 语言模型 + 区间算术编码] ──► 码率再降 25%–40%
 │
 ▼ 码本查表累加量化特征 Z_q ∈ R^{128 × 75}
[镜像转置卷积 + LSTM 解码器 G] 步长逆序 (8, 5, 4, 2) 上采样 320× ──► 重建波形 x̂ ∈ R^{1 × 24000}
 │
 ▼ (仅训练期激活)
[单一多尺度复数频谱判别器 MS-STFT] 5 个窗长 {2048, 1024, 512, 256, 128} + [梯度损失平衡器]
```

- **流式（Streamable）vs 非流式（Non-streamable）**：
  - **24 kHz 流式版**：将全部卷积层改为因果左填充（Causal Padding）配权重归一化（WeightNorm），每攒够 $M = 320$ 个采样点就立刻吐出 1 帧潜向量并解码，**理论与实测初始延迟仅 $320 / 24000 = 13.3\text{ ms}$**。
  - **48 kHz 立体声非流式版**：采用对称填充，将输入切成带 $10\text{ ms}$ 重叠的 $1\text{ s}$ 块逐块做能量归一化后编解码（帧率 $48000 / 320 = 150\text{ Hz}$，最多 $16$ 层码本），以 $1\text{ s}$ 块延迟换取更高立体声信噪比。

### 2. 多码率残差向量量化（RVQ）与码率算例

设第 $t$ 帧编码器连续输出为 $\mathbf{z} _ t \in \mathbb{R} ^ {D}$。RVQ 通过 $N _ q$ 个独立码本 $\lbrace \mathcal{E} ^ {(q)} \rbrace _ {q=1} ^ {N _ q}$（每个含 $N = 1024$ 个 $D$ 维向量）逐级量化上一级留下的残差。令初始残差 $\mathbf{r} _ t ^ {(1)} = \mathbf{z} _ t$，第 $q$ 层迭代为：

$$k _ t ^ {(q)} = \arg\min _ {k \in \lbrace 0, \dots, N-1 \rbrace} \left\lVert \mathbf{r} _ t ^ {(q)} - \mathbf{e} _ k ^ {(q)} \right\rVert _ 2 ^ 2, \quad \mathbf{r} _ t ^ {(q+1)} = \mathbf{r} _ t ^ {(q)} - \mathbf{e} _ {k _ t ^ {(q)}} ^ {(q)}$$

训练时随机抽取激活层数 $n _ q$，前 $n _ q$ 层码本向量求和得到解码器输入 $\hat{\mathbf{z}} _ t = \sum _ {q=1} ^ {n _ q} \mathbf{e} _ {k _ t ^ {(q)}} ^ {(q)}$。码本中心通过衰减率 $0.99$ 的指数移动平均（EMA）更新，长期未命中的“死码”直接用当前 batch 特征重置；前向不可导的 $\arg\min$ 采用直通估计器（Straight-Through Estimator）传梯度，并加承诺损失逼近已选码本：

$$\mathcal{L} _ w = \sum _ {q=1} ^ {n _ q} \left\lVert \mathbf{r} _ t ^ {(q)} - \operatorname{sg}\left(\mathbf{e} _ {k _ t ^ {(q)}} ^ {(q)}\right) \right\rVert _ 2 ^ 2$$

其中 $\operatorname{sg}(\cdot)$ 表示停止梯度算子。

**码率与压缩比手算核对**：在 24 kHz 模式下，帧率 $f _ z = 75\text{ Hz}$，每层码本 $\log _ 2 1024 = 10\text{ bits}$，因此每开启 1 层码本精确对应 $75 \times 10 = 750\text{ bps} = 0.75\text{ kbps}$：
- 开启 $n _ q = 2$ 层：$2 \times 0.75 = \mathbf{1.5\text{ kbps}}$（每秒 $150$ 个整数 Token）；
- 开启 $n _ q = 4$ 层：$\mathbf{3.0\text{ kbps}}$（每秒 $300$ 个 Token）；
- 开启 $n _ q = 8$ 层：$\mathbf{6.0\text{ kbps}}$（每秒 $600$ 个 Token，对比 $24\text{ kHz} \times 16\text{ bit} = 384\text{ kbps}$ 未压缩 PCM，**压缩率 $64\times$**）；
- 开启 $n _ q = 16 / 32$ 层：分别对应 **12.0 / 24.0 kbps**，**同一个模型无需重训即可在推理时按带宽即时切档**。

### 3. 单 MS-STFT 判别器与梯度损失平衡器（Loss Balancer）

EnCodec 砍掉了复杂的波形多周期/多尺度判别器组合，只保留一个**多尺度复数 STFT 判别器（MS-STFT）**：对波形分别以 5 种窗长 $W _ m \in \lbrace 2048, 1024, 512, 256, 128 \rbrace$ 计算短时傅里叶变换，将实部与虚部沿通道拼接后喂入 2D 膨胀卷积网络判别真伪。总训练损失由四类目标构成：
- 时域波形损失 $\mathcal{L} _ t = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert _ 1$；
- 多尺度梅尔频谱损失 $\mathcal{L} _ f$（窗长 $2 ^ 5$ 至 $2 ^ {11}$ 共 7 个尺度、64 维梅尔谱的 $L _ 1 + L _ 2$ 距离之和）；
- Hinge 对抗生成损失 $\mathcal{L} _ g$ 与判别器中间层特征匹配损失 $\mathcal{L} _ {\text{feat}}$；
- RVQ 承诺损失 $\mathcal{L} _ w$（直接作用在编码器瓶颈端，不经过 $\hat{\mathbf{x}}$）。

如果直接按传统加权 $\sum _ i \lambda _ i \mathcal{L} _ i$ 对解码器输出 $\hat{\mathbf{x}}$ 求导，只要判别器在某一步变强，$\lVert \partial \mathcal{L} _ g / \partial \hat{\mathbf{x}} \rVert _ 2$ 暴涨几十倍，频谱重建就会立刻被冲垮。EnCodec 设计的**损失平衡器**直接拦截回传到 $\hat{\mathbf{x}}$ 的各项原始梯度 $\mathbf{g} _ i = \frac{\partial \mathcal{L} _ i}{\partial \hat{\mathbf{x}}}$，维护其二范数的指数移动平均 $\langle \lVert \mathbf{g} _ i \rVert _ 2 \rangle _ {\beta}$（$\beta = 0.999$），按用户指定的**物理占比权重** $w _ i$ 重新归一化合成回传梯度 $\tilde{\mathbf{g}}$：

$$\tilde{\mathbf{g}} = R \cdot \sum _ {i \in \lbrace t, f, g, \text{feat} \rbrace} \frac{w _ i}{\sum _ {j} w _ j} \cdot \frac{\mathbf{g} _ i}{\langle \lVert \mathbf{g} _ i \rVert _ 2 \rangle _ {\beta}}$$

（论文取参考范数 $R = 1$，权重配置 $w _ t = 0.1, w _ f = 1, w _ g = 3, w _ {\text{feat}} = 3$）。这个公式的工程妙处在于：**把所有损失自身的量纲与判别器波动全部除掉**，$w _ g / \sum w _ j = 3 / 7.1 \approx 42.3\\%$ 直接代表对抗损失永远只贡献总回传梯度能量的 $42.3\\%$，从根源上锁死了梯度爆炸。

### 4. 轻量因果 Transformer 熵编码

由于相邻时间步的离散 Token 存在高度可预测的相关性（例如静音或持续乐音），论文在冻结的 RVQ 之上训练了一个 **5 层因果 Transformer**（8 头、隐维 200、FFN 800、因果感受野 $3.5\text{ s}$）：给定历史帧的量化向量和 $\hat{\mathbf{z}} _ {<t}$，一次前向并行输出第 $t$ 帧全部 $n _ q$ 个码本上的分类概率分布 $\hat{p} _ q(k _ t ^ {(q)} \mid \hat{\mathbf{z}} _ {<t})$。将该分布量化到 $10 ^ {-6}$ 浮点精度（总区间宽度 $2 ^ {24}$，消除跨平台 CPU 浮点舍入导致的算术解码错位），驱动区间算术编码器（Range Coder），把高频出现的 Token 压成不足 $10\text{ bits}$ 的短码流，实现**完全无损于解码波形的二次压缩**。

---

## 关键实验与消融

模型在语音（DNS Challenge 4 + Common Voice）、通用声音（AudioSet + FSD50K）和音乐（Jamendo）混合语料（配动态多源混音与混响增强）上，使用 8 张 A100 训练 300 epochs。主观评测采用严格的 **MUSHRA** 盲听标准（0–100 分，越高越好）。

### 1. 极低码率跨类别 MUSHRA 主观对比（论文 Table 1 & Table 2）

| 编解码模型 | 标称码率 | +Transformer 熵编码后 | 干净语音 ↑ | 带噪语音 ↑ | 音乐 Set-1 ↑ | 音乐 Set-2 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 隐藏原声参考（Reference） | — | — | 95.5 | 93.9 | 93.2 | 97.1 |
| Opus（传统通信工业标准） | 6.0 kbps | — | 30.1 | 19.1 | 20.6 | 17.9 |
| Opus | 12.0 kbps | — | 76.5 | 61.9 | 77.8 | 65.4 |
| Lyra-v2（基于 SoundStream） | 3.0 kbps | — | 53.1 | 52.0 | 69.3 | 42.3 |
| Lyra-v2 | 6.0 kbps | — | 66.2 | 59.9 | 75.7 | 48.6 |
| **EnCodec (24 kHz 流式)** | **3.0 kbps** | **1.9 kbps**（再降 37%） | **67.0** | **62.5** | **89.6** | **87.8** |
| **EnCodec (24 kHz 流式)** | **6.0 kbps** | **4.1 kbps**（再降 32%） | **83.1** | **69.4** | **92.9** | **91.3** |
| **EnCodec (24 kHz 流式)** | **12.0 kbps** | **8.9 kbps**（再降 26%） | **90.6** | **80.1** | **91.8** | **92.9** |

同时在 **48 kHz 立体声音乐**评测中，**EnCodec 6 kbps（压缩比 $256\times$）** 取得 **82.9** MUSHRA 分，正面追平 **MP3 64 kbps（压缩比 $24\times$，82.7 分）** 与 **Opus 24 kbps（82.9 分）**，即用不到传统 MP3 **十分之一**的体积还原出同等主观听感。

### 2. 判别器精简、损失平衡器防崩与实时性消融（论文 Table 3、Table 4 & Table A.4）

- **判别器消融（6 kbps 流式）**：SoundStream 原配的 `MSD + Mono-STFT` 组合仅得 `SI-SNR 5.99 dB / ViSQOL 4.22 / MUSHRA 62.91`；换成**单一 `MS-STFT` 判别器**直接跃升至 **`6.67 dB / 4.35 / 77.5`**（若再额外叠加上 HiFi-GAN 的多周期波形判别器 MPD，MUSHRA 微涨至 `79.0` 但训练速度大幅拖慢，单 `MS-STFT` 性价比最高）。
- **损失平衡器极端抗崩测试（Table A.4）**：当把对抗权重设为 $\lambda _ g = 1 / 4 / 100$ 时，**不用平衡器**的 SI-SNR 依次跌落为 `6.16 -> 1.72 -> -35.83 dB`（彻底发散成白噪声）；**启用损失平衡器**后则稳如磐石地保持在 **`10.32 -> 9.93 -> 8.41 dB`**。
- **单核 CPU（MacBook Pro 2019，6 kbps）实时因子 RTF（$>1$ 代表快于实时）**：
  - **24 kHz 流式版**：初始延迟 **13 ms**，编码 RTF **9.8×**，解码 RTF **10.4×**；开启 Transformer 熵编码后整体 RTF 仍达 **1.6×**（快过实时）。
  - **48 kHz 立体声非流式版**：分块初始延迟 **1 s**，纯编解码 RTF 为 **6.8× / 5.1×**，但开启熵编码后降至 **0.68×**（慢于实时）。

---

## 失效边界与工程代价

1. **算术熵编码在弱网丢包与极低延迟场景下的代价**：开启 Transformer 熵编码虽然白省 $25\\%\text{–}40\\%$ 带宽，但有两个硬代价：第一，区间算术编码不能逐帧无损冲刷，解码第 $t$ 帧需等第 $t+1$ 帧部分比特到达，**额外增加约 13.3 ms 延迟**，且 48 kHz 立体声下 CPU 吞吐跌破实时（`RTF = 0.68`）；第二，因果 Transformer 依赖历史帧完整状态，UDP 实时语音一旦**丢包一帧，后续算术解码状态就会雪崩失步**（必须定期重置状态帧牺牲压缩率）。此外在高码率（12–24 kbps，$16\text{–}32$ 层码本）下，小 Transformer 无力同时捕获高层细碎残差的联合分布，压缩收益从 `40%` 递减至 `26%` 以下。
2. **纯声学 RVQ Token 缺乏高层语义对齐**：与 `SoundStream` 一样，EnCodec 的第一层码本优先编码能量包络、基频与房间混响而非语义音素。直接拿 EnCodec Token 训单阶段语言模型极易出现长程句法跑偏，因此下游模型要么像 [AudioLM](/papers/audiolm/) 那样额外配一套自监督语义 Token，要么像 MusicGen 那样设计特殊的延迟交错解码模式（Delay Pattern）并强依赖文本交叉注意力引导。
3. **具身机器人接触声学与超宽带传感器的分布偏移**：EnCodec 针对人耳听觉曲线（梅尔谱损失）与语音/音乐语料优化。若具身操作机器人用它压缩腕部麦克风采集的高频金属刮擦、螺丝滑牙或玻璃裂纹瞬态冲击声（很多关键故障特征分布在 $10\text{–}20\text{ kHz}$ 极短脉冲上），低码率（$\le 6\text{ kbps}$）梅尔谱与 GAN 先验会把这些机械异常脉冲“平滑美化”成类似打击乐的正常声音，导致故障检测漏报。

---

## 技术谱系与导读关联

- **直接前驱**：离散化机制源自 `VQ-VAE`，网络骨架与 RVQ 直接继承自 [SoundStream](/papers/soundstream/)，通过单 `MS-STFT` 判别器、梯度损失平衡器与神经熵编码完成了工业级开源升级（后续 Descript Audio Codec `DAC` 又在此基础上改进了周期激活函数 Snake 与低维投影码本防止码本坍缩）。
- **下游音频生成生态**：EnCodec 开源后迅速成为音频生成领域的“标准 BPE 词表”——Meta 的 `AudioGen`（文生音效）、`MusicGen`（单阶段延迟模式文生音乐）与微软的 `VALL-E`（3 秒零样本语音克隆）全部直接生成 EnCodec 的 RVQ 整数矩阵；而 [Stable Audio](/papers/stable-audio/) 虽然改用连续 VAE 潜空间跑扩散，其自编码器的多尺度 STFT + 对抗训练配方同样直接继承自 SoundStream / EnCodec 体系。
- **与本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** §20.3 神经音频离散化底座。阅读时可与 [SoundStream](/papers/soundstream/) 对照损失平衡工程，往上看 [AudioLM](/papers/audiolm/) 与 [MusicLM](/papers/musiclm/) 如何在 RVQ 码流上构建分层生成，横向对比走连续梅尔谱判别路线的 [Whisper](/papers/whisper/) 以及将连续动作轨迹离散化的具身策略 [π0-FAST](/papers/pi0-fast/)。

---

## 原文信息

```bibtex
@article{defossez2023encodec,
  title   = {High Fidelity Neural Audio Compression},
  author  = {D{\'e}fossez, Alexandre and Copet, Jade and Synnaeve, Gabriel and Adi, Yossi},
  journal = {Transactions on Machine Learning Research (TMLR)},
  year    = {2023},
  url     = {https://arxiv.org/abs/2210.13438}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2210.13438](https://arxiv.org/abs/2210.13438)
- **官方开源代码与权重**：[https://github.com/facebookresearch/encodec](https://github.com/facebookresearch/encodec)
