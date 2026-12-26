---
title: "AudioLM"
slug: audiolm
topic: auditory
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2209.03143"
venue: TASLP
year: 2023
era: classic
num: 16
generated_at: 2026-07-01
---

# AudioLM：语义 Token 与声学 Token 分层级联的自回归音频生成

## 一句话总结（TL;DR）

Google 提出的 **AudioLM** 将连续音频波形映射为互补的两套离散词表——由自监督模型 `w2v-BERT XL` 中间层聚类的 **25 Hz 语义 Token（250 bps）** 负责音素、句法与秒级长程结构，由神经编解码器 `SoundStream` 12 层残差向量量化（RVQ）生成的 **50 Hz 声学 Token（6000 bps）** 负责说话人音色、房间混响与高频波形细节——并用三个独立的 **0.3B Decoder-only Transformer** 按“语义 → 粗声学（前 4 层）→ 细声学（后 8 层）”分阶段自回归续写。在不依赖任何文本转写或符号乐谱的前提下，模型仅凭未见说话人的 **3 秒**语音前缀即可续写出语义连贯、音色一致的 7 秒语音，人类听众辨别真伪准确率仅为 **51.2%**（与 50% 随机猜测无统计显著差异，$p = 0.23$）。

---

## 场景与核心痛点

给机器一段 3 秒的半截录音（可能是带口音的日常说话，也可能是带踏板混响的钢琴演奏），要求它在**完全没有文本转写与 MIDI 乐谱**的条件下，接着往后续写 7 秒，同时满足两条硬指标：

1. **长程内容连贯**：语音续写要符合词汇边界与语法逻辑，不能在 1 秒后退化成无意义的音节胡言乱语（babbling）；音乐续写要保持和声走向与节拍稳定。
2. **声学身份与环境一致**：续写部分必须延续前 3 秒的同一说话人嗓音、语速韵律乃至录音房间的底噪与混响，不能中途变声或劣化成电子伪影。

在 AudioLM 之前，音频生成路线卡在一个尖锐的“语义–音质”二难困境上：

- **原始波形自回归（WaveNet / SampleRNN）**：在 $16\text{ kHz}$ 采样率下，10 秒音频包含 $160,000$ 个采样点。直接在采样点上做因果卷积或循环预测，有效感受野仅有几十毫秒；一旦抽走外部文本/音素条件，模型立刻丧失词级以上结构，只能吐出类似婴儿喃喃自语的局部音节碎片。
- **ASR → 文本 LM → TTS 级联管线**：先把语音转成字、续写文字再合成语音。这条路把笑声、呼吸、停顿犹豫、说话人真实环境混响以及非语音声源（钢琴、环境音）全部丢在文本瓶颈之外。
- **单一自监督离散单元（GSLM / Textless NLP）**：对 HuBERT 等自监督特征做 k-means 聚类后训练语言模型，能学到词汇与句法，但聚类丢弃了音色与相位细节，重建 `ViSQOL` 极低，只能用单说话人干净声码器勉强还原。
- **单一神经编解码器 Token（SoundStream + Perceiver AR）**：高码率 RVQ 声学码能以 `ViSQOL = 3.9` 高保真还原任意说话人与环境音，但帧内混杂了大量与语义无关的相位和底噪细节，音素可分性差（ABX 错误率高达 $17.8\\%\text{–}26.6\\%$），直接在其上训练自回归模型极难捕获长程句法。

AudioLM 的切入点非常直接：既然自监督语义 Token 和编解码声学 Token 的优缺点严格互补，就不必强求一套词表包办一切，而是把音频生成拆成**“先用低码率语义 Token 规划全段内容骨架，再分粗细两级条件生成高码率声学 Token 渲染波形”**的级联语言模型。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：AudioLM 混合离散化前端双分支结构](../papers/audiolm/images/img_000.jpg)

*上图说明：论文 Figure 1 混合分词（Hybrid Tokenization）数据流。同一段原始音频波形并行送入两条冻结的预训练通路：左侧 `SoundStream` 编码器经残差向量量化（RVQ）输出高频声学 Token（负责高保真波形重建）；右侧 `w2v-BERT` 提取中间层连续激活并经 k-means 聚类输出低频语义 Token（负责长程语音/音乐结构）。*

![Figure 2：AudioLM 三阶段分层自回归建模流水线](../papers/audiolm/images/img_001.jpg)

*上图说明：论文 Figure 2 三阶段分层语言模型。阶段 1 自回归生成语义 Token 序列；阶段 2 以完整语义序列为条件前缀，自回归生成 RVQ 前 $Q'$ 层粗声学 Token；阶段 3 丢弃语义序列，仅以粗声学 Token 为条件生成第 $Q'+1$ 至 $Q$ 层细声学 Token，最终拼合全部 $Q$ 层送入 `SoundStream` 解码器还原波形。*

![Figure 3：w2v-BERT 不同网络层的 ABX 音素判别错误率对比](../papers/audiolm/images/img_002.jpg)

*上图说明：论文 Figure 3（左）`w2v-BERT XL` 层间特征消融。横轴为网络层深度，纵轴为说话人内（Within）与跨说话人（Across）ABX 音素判别错误率（越低越好）；中间层（第 7 层）在剥离浅层局部声学干扰与避免深层掩码预测过拟合之间取得最优平衡，跨说话人 ABX 错误率压至谷底。*
<!-- paper-figures:end -->

### 1. 信号前端与双路混合分词器（冻结预训练）

设输入为采样率 $f _ s = 16,000\text{ Hz}$ 的单声道波形 $\mathbf{x} \in \mathbb{R} ^ {T}$（时长 $d$ 秒对应 $T = 16000 \cdot d$ 个采样点）。在训练语言模型期间，两条分词器权重与聚类中心全程冻结，把连续信号压缩比拉到 $320\times\text{–}640\times$：

```
输入波形 x ∈ R^T (16 kHz 单声道, 例如 10s → T = 160,000)
 │
 ├──► [语义通路] w2v-BERT XL (0.6B Conformer, 取 MLM 第 7 层 1024 维激活)
 │       └─► 逐维零均值单位方差归一化 + k-means (K = 1024, 下采样 640×)
 │       └─► 语义序列 z = (z_1, ..., z_{T_S}) ∈ {1..1024}^{T_S}, 帧率 25 Hz (250 bps)
 │
 └──► [声学通路] SoundStream 1D 卷积编码器 (步长 2×4×5×8 = 下采样 320× → 50 Hz)
         └─► Q = 12 层残差向量量化 RVQ (每层码本 N = 1024)
         └─► 声学矩阵 Y ∈ {1..1024}^{T_A × 12}, 帧率 50 Hz, 总码率 6000 bps
                 │
                 ▼ (切分为粗 4 层 + 细 8 层，分三阶段由 3 个 0.3B Transformer 建模)
      [Stage 1: 语义 AR]  p(z_t | z_{<t})                       (30s 裁剪，去连续重复 Token)
                 │
                 ▼
      [Stage 2: 粗声学 AR] p(y_t^{(q)} | z_{1:T_S}, y_{<t}^{(1:4)}, y_t^{(<q)}), q ∈ {1..4}  (10s 裁剪, 2000 bps)
                 │
                 ▼
      [Stage 3: 细声学 AR] p(y_t^{(q)} | y_{1:T_c}^{(1:4)}, y_{<t}^{(5:12)}, y_t^{(5:q-1)}), q ∈ {5..12} (3s 分块, 补至 6000 bps)
                 │
                 ▼
      SoundStream 转置卷积解码器 ──► 重建/续写波形 x̂ ∈ R^T (16 kHz)
```

- **语义分词器（Semantic Tokenizer）**：`w2v-BERT XL`（0.6B 参数 Conformer 骨干）先通过卷积前端做下采样，再提取掩码语言建模（MLM）模块**第 7 层**的 $1024$ 维隐表示（Figure 3 验证该层在 ABX 音素区分度与零资源词汇语法评测上最优）。对激活向量每个维度做零均值、单位方差归一化后，用 $K = 1024$ 簇 k-means 量化为离散索引 $z _ t \in \lbrace 1, \dots, 1024 \rbrace$。时间步步长为 $40\text{ ms}$（$640$ 个采样点），帧率 $f _ S = 25\text{ Hz}$，对应码率为：

$$R _ S = f _ S \cdot \log _ 2 K = 25 \times \log _ 2 1024 = 250\text{ bps}$$

  在阶段 1 训练前，算法会像 GSLM 一样**合并相邻重复的语义 Token**（例如静音段或长元音连续输出同一个簇 ID 时只保留一个），防止自回归模型把容量浪费在“数静音帧数”上，而将序列长度和注意力集中在音素与词的转移结构上（阶段 2 作为条件时也会同步使用去重后的语义序列）。

- **声学分词器（Acoustic Tokenizer）**：`SoundStream` 1D 卷积编码器通过四级下采样块（步长依次为 $2, 4, 5, 8$，乘积为 $320$）将 $16\text{ kHz}$ 波形压成帧率 $f _ A = 16000 / 320 = 50\text{ Hz}$（每帧 $20\text{ ms}$）的连续特征序列，随后做 $Q = 12$ 层残差向量量化（RVQ），每层码本大小 $N = 1024$（$10\text{ bits}$）。每个时间步产生 12 个由粗到细的层次离散码 $y _ t ^ {(1)}, \dots, y _ t ^ {(12)}$，总码率为：

$$R _ A = f _ A \cdot Q \cdot \log _ 2 N = 50 \times 12 \times 10 = 6000\text{ bps}$$

### 2. 三阶段分层自回归分解与条件独立假设

如果把 10 秒音频的语义 Token 与 12 层声学 Token 直接拉平喂给单个 Transformer，仅声学部分就有 $50 \times 12 \times 10 = 6000$ 个 Token，自注意力复杂度 $O(L ^ 2)$ 高达 $3.6 \times 10 ^ 7$ 对交互。AudioLM 利用两条物理条件独立假设将联合分布 $p(\mathbf{z}, \mathbf{Y})$ 拆成三个同构但权重独立的 Decoder-only Transformer（每个均为 12 层、16 头、隐维 1024、FFN 维 4096、T5 相对位置编码，约 **0.3B 参数**）：

1. **阶段 1（语义建模，Semantic Modeling）**：假设未来的语义走向给定历史语义时近似独立于历史声学细节，即 $p(z _ t \mid \mathbf{z} _ {<t}, \mathbf{Y} _ {<t}) \approx p(z _ t \mid \mathbf{z} _ {<t})$：

$$p(\mathbf{z}) = \prod _ {t=1} ^ {T' _ S} p(z _ t \mid z _ 1, \dots, z _ {t-1})$$

   训练时随机裁剪 **30 秒**音频（去重前 $750$ 个 Token，去重后约 $300\text{–}500$ 个 Token），以极低注意力开销锁定长达半分钟的语义与句法连贯性。

2. **阶段 2（粗声学建模，Coarse Acoustic Modeling）**：将 RVQ 前 $Q' = 4$ 层定义为粗声学码（码率 $50 \times 4 \times 10 = 2000\text{ bps}$，足以确定说话人音色、基频包络与房间混响）。将整段语义序列 $\mathbf{z}$ 拼在最前面，后面接按行优先（时间步在外、RVQ 层号在内）展平的前 4 层声学码：

$$p\left(\mathbf{Y} ^ {(1:Q')} \mid \mathbf{z}\right) = \prod _ {t=1} ^ {T _ A} \prod _ {q=1} ^ {Q'} p\left(y _ t ^ {(q)} \mid \mathbf{z}, \mathbf{Y} _ {<t} ^ {(1:Q')}, y _ t ^ {(<q)}\right)$$

   为了防止不同 RVQ 层共享 $1\dots 1024$ 索引造成词表歧义（第 1 层的 42 号码代表基频轮廓，第 4 层的 42 号码代表中频残差），展平时引入层偏置映射：

$$\tilde{y} _ t ^ {(q)} = y _ t ^ {(q)} + (q - 1) \cdot N$$

   从而将 $Q'$ 层映射到互不重叠的 $Q' \cdot N = 4096$ 个词表槽位（另拼上语义词表 1024 个槽位）。训练时随机裁剪 **10 秒**窗口。

3. **阶段 3（细声学建模，Fine Acoustic Modeling）**：假设给定全部前 $Q' = 4$ 层粗声学码后，后 $Q - Q' = 8$ 层高频声学残差（齿音、气声、高频泛音）与语义 Token $\mathbf{z}$ 条件独立，且只依赖短时局部上下文。因此直接**丢弃语义前缀 $\mathbf{z}$**，将粗声学序列切成不重叠的 **3 秒局部块**（$T _ c = 150$ 帧）独立建模：

$$p\left(\mathbf{Y} _ {1:T _ c} ^ {(Q'+1:Q)} \mid \mathbf{Y} _ {1:T _ c} ^ {(1:Q')}\right) = \prod _ {t=1} ^ {T _ c} \prod _ {q=Q'+1} ^ {Q} p\left(y _ t ^ {(q)} \mid \mathbf{Y} _ {1:T _ c} ^ {(1:Q')}, \mathbf{Y} _ {<t} ^ {(Q'+1:Q)}, y _ t ^ {(Q'+1:q-1)}\right)$$

### 3. 序列长度与注意力开销算例

以一段 **10 秒**的语音续写（3 秒前缀 + 7 秒生成，$160,000$ 采样点）核对计算账本：

- **单阶段暴力展平 RVQ**：序列长度 $L _ {\text{flat}} = 50 \times 12 \times 10 = 6000$，注意力矩阵元素数 $6000 ^ 2 = 3.6 \times 10 ^ 7$，且若扩展到 30 秒则暴涨至 $3.24 \times 10 ^ 8$。
- **AudioLM 三阶段拆分**：
  - 阶段 1：10 秒最多 $250$ 个语义 Token（去重后约 $150$ 个），注意力矩阵仅 $\sim 2.25 \times 10 ^ 4$；
  - 阶段 2：10 秒对应 $\sim 150$ 个语义 Token + $50 \times 4 \times 10 = 2000$ 个粗声学 Token，总长 $L _ 2 \approx 2150$，注意力矩阵 $4.62 \times 10 ^ 6$；
  - 阶段 3：切成 3 秒小块并行跑，每块为 $150 \times 4 = 600$ 个粗声学条件 Token + $150 \times 8 = 1200$ 个细声学目标 Token，单块长度 $L _ 3 = 1800$，且**总音频拉长到几分钟时阶段 3 的单块窗口永远固定在 1800 不膨胀**。

推理续写时，将 3 秒未见说话人录音编码出前缀 $(\mathbf{z} _ {\le t _ S}, \mathbf{Y} _ {\le t _ A} ^ {(1:4)})$：阶段 1 采样温度 $0.6$ 续写后续语义 $\hat{\mathbf{z}} _ {> t _ S}$；阶段 2 固定完整语义 $[\mathbf{z} _ {\le t _ S}, \hat{\mathbf{z}} _ {> t _ S}]$ 与前 3 秒粗声学前缀 $\mathbf{Y} _ {\le t _ A} ^ {(1:4)}$（锁死说话人声纹与环境混响），以温度 $0.8$ 生成后 7 秒粗声学码；阶段 3 以温度 $0.6$ 补齐细声学码，最后经 `SoundStream` 解码器还原为 10 秒连续波形。

---

## 关键实验与消融

语音主实验在 **Libri-Light unlab-60k**（6 万小时含噪多说话人无标注英文有声书，远比 GSLM 依赖的 6k 小时干净子集嘈杂）上训练，三阶段各在 16 张 TPUv4 上以 batch size 256 训练 100 万步；钢琴续写实验在 4 万小时无乐谱钢琴录音上训练（采用 3 层码本大小 $2 ^ {14}$ 的 SoundStream，省去阶段 3）。

### 1. 混合分词必要性消融（论文 Table I）

| 分词方案 | 码率 | ABX 说话人内 / 跨说话人错误率 (%) ↓ | ViSQOL 重建音质 ↑ |
| :--- | :---: | :---: | :---: |
| Semantic（`w2v-BERT` L7, $K=1024$） | 250 bps | **6.7 / 7.6** | 1.1 |
| Semantic（扩大码率对齐 6000 bps） | 6000 bps | 5.6 / 6.2 | 1.4 |
| Acoustic（`SoundStream` 前 4 层粗码） | 2000 bps | 22.4 / 28.7 | 3.3 |
| Acoustic（`SoundStream` 全 12 层） | 6000 bps | 17.8 / 26.6 | **3.9** |

这张表直接钉死了双路分词的物理依据：哪怕强行把 `w2v-BERT` 语义码率扩充 24 倍到 `6000 bps`，其重建音质 `ViSQOL` 也只有 `1.4`（几乎无法听清音色）；反过来，`6000 bps` 的 `SoundStream` 音质高达 `3.9`，但跨说话人音素区分错误率 `26.6%` 比 `250 bps` 的语义码（`7.6%`）差了三倍半。去掉阶段 1 直接在声学码上续写，4 秒后内容即退化为无意义音节拼接。

### 2. 内容锁定与音色解耦验证（论文 Table II & Table III）

用 Conformer ASR 转写评估“真实语义 Token → 阶段 2/3 重新采样声学 Token”（Table II），并用说话人分类器测试音色归属（Table III）：

| 评估设定 | ASR CER (%) ↓ | ASR WER (%) ↓ | 说话人分类准确率 (%) |
| :--- | :---: | :---: | :---: |
| 原始真实语音 | 0.8 | 2.5 | — |
| SoundStream 12 层直接编解码重建 | 0.9 | 2.6 | 100.0 |
| GSLM（unit-to-speech 单说话人） | 2.9 | 6.0 | — |
| AudioLM（固定 GT 语义，无前缀随机重采样声学） | 3.4 | **6.6** | **3.2** |
| **AudioLM（给 3 秒语音前缀，续写后 7 秒）** | — | — | **92.6** |

两组对照把两条通路的职责拆得一清二楚：固定真实语义 Token 随机重采样声学码时，ASR 词错误率仅 **6.6%**（说明“说了什么词”完全锁在 `250 bps` 语义 Token 里），而原说话人分类准确率骤降到 **3.2%**（接近随机猜测，说明语义 Token 几乎洗净了说话人声纹）；一旦同时给 3 秒语义 + 粗声学前缀，后 7 秒续写保持同一说话人的准确率立刻跃升至 **92.6%**。

### 3. 无文本词汇句法探测、主观盲测与钢琴泛化（论文 Table IV & §IV-G/H/I）

- **ZeroSpeech 2021 语言学探测（Table IV）**：在纯音频训练无任何文字监督下，AudioLM 在词汇真伪判别 `sWUGGY`（全集 / 词表内）上达到 **71.5% / 83.7%**（大幅领先因果 GSLM 的 `— / 68.7%`），在语法正误判别 `sBLIMP` 上达到 **64.7%**（GSLM 为 `57.1%`），证明阶段 1 自回归确实在语音空间内学出了词汇与句法约束。
- **主观真伪盲测与反伪造检测（§IV-G / IV-H）**：给人类评审员听 100 条“前 3 秒真人 + 后 7 秒模型续写或真人原声”的 10 秒片段，人类判断后 7 秒真伪的准确率仅为 **51.2%**（$p = 0.23$，无法区分真假）；但作者同步训练的 1 秒切片卷积二分类检测器能以 **98.6%** 准确率识破 `SoundStream` 解码器留下的微观频谱指纹。
- **钢琴音乐续写（§IV-I）**：在 Maestro 4 秒钢琴前缀续写人工盲测中，**83.3%** 的听众偏好带语义阶段的完整 AudioLM 而非纯声学 Token LM，证明“慢变结构 Token + 快变渲染 Token”同样适用于非语音音乐信号。

---

## 失效边界与工程代价

1. **三阶段串行自回归推理高延迟**：每生成 1 秒语音，阶段 1 需自回归走约 15–25 步，阶段 2 需串行自回归走 $50 \times 4 = 200$ 步，阶段 3 还需走 $50 \times 8 = 400$ 步（共约 **625 次串行 Transformer 前向**）。总模型体量达 $0.6\text{B (w2v-BERT)} + \text{SoundStream} + 3 \times 0.3\text{B} \approx 1.5\text{B}$ 参数，无法满足具身机器人端侧 `<100 ms` 的实时流式语音交互闭环（这一瓶颈直接催生了后续用 MaskGIT 并行解码声学码的 SoundStorm）。
2. **缺乏外部文本/指令控制接口**：原版 AudioLM 是纯音频无条件/前缀续写模型，不能直接输入文本让机器人“按指定台词说话”（需像 VALL-E 或 [AudioPaLM](/papers/audiopalm/) 那样引入音素或文本前缀条件）。
3. **长尾口音漂移与专有名词拼读错误**：Table II 中 `6.6%` 的重采样 WER 主要集中在罕见专有名词与句尾位置；且当 3 秒提示来自训练集覆盖不足的强方言或强非平稳机械噪声环境时，后 7 秒续写会出现口音向美式标准音漂移或背景噪声突变。
4. **具身机器人听觉世界模型的鲁棒性边界**：虽然“语义慢 Token + 声学快 Token”启发了机器人动作离散化架构，但 `w2v-BERT` 是在人类朗读语音上预训练的，若直接拿去编码机器人抓取碰撞声、电机啸叫或流体倾倒声，其第 7 层 k-means 簇无法对齐物理接触事件，必须替换为通用音频自监督编码器与宽带编解码器（如 [EnCodec](/papers/encodec/)）。

---

## 技术谱系与导读关联

- **直接上游基石**：[SoundStream](/papers/soundstream/) 提供了 50 Hz × 12 层 RVQ 高保真神经声学词表；`w2v-BERT` 与 GSLM 奠定了语音自监督离散表征与无文本语言建模（Textless NLP）路线。
- **同代与下游演进**：[EnCodec](/papers/encodec/) 用单 MS-STFT 判别器与梯度损失平衡器强化了开源 RVQ 声学底座；[MusicLM](/papers/musiclm/) 在 AudioLM 三阶段骨架最前端插入 `MuLan` 跨模态音频-文本嵌入，无需海量配对文本即可实现分钟级文生音乐；[AudioPaLM](/papers/audiopalm/) 将语义/声学离散 Token 直接并入 PaLM-2 词表统一语音识别、翻译与合成；[Stable Audio](/papers/stable-audio/) 则代表了与之平行的“连续 VAE 潜空间 + 时长条件扩散”非自回归生成路线。
- **与具身智能及本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** §20.3（音频离散化）与 §20.5（音频生成语言模型）。在具身系统里，[Whisper](/papers/whisper/) 解决“听懂指令（语音→文本）”的判别感知侧，AudioLM 确立了“在离散 Token 空间做分层长程规划与高频波形渲染”的生成侧母版——这套“低频高层语义规划 + 高频底层细节渲染”的双尺度分词范式，也与具身动作生成中 [π0-FAST](/papers/pi0-fast/) 的高频动作离散化一脉相承。

---

## 原文信息

```bibtex
@article{borsos2023audiolm,
  title   = {AudioLM: a Language Modeling Approach to Audio Generation},
  author  = {Borsos, Zal{\'a}n and Marinier, Rapha{\"e}l and Vincent, Damien and Kharitonov, Eugene and Pietquin, Olivier and Sharifi, Matt and Roblek, Dominik and Teboul, Olivier and Grangier, David and Tagliasacchi, Marco and Zeghidour, Neil},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing (TASLP)},
  volume  = {31},
  pages   = {2523--2533},
  year    = {2023}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2209.03143](https://arxiv.org/abs/2209.03143)
- **官方音频对比样例**：[https://google-research.github.io/seanet/audiolm/examples](https://google-research.github.io/seanet/audiolm/examples)
