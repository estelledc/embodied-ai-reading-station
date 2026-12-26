---
title: "AudioPaLM"
slug: audiopalm
topic: multimodal
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2306.12925"
venue: arXiv
year: 2023
era: classic
num: 67
generated_at: 2026-07-01
---

# AudioPaLM: A Large Language Model That Can Speak and Listen

## 一句话总结（TL;DR）

AudioPaLM 将连续语音经 USM-v2 离散化为 **$25\text{ Hz}$、码本大小 $1024$** 的语义音频词元，直接追加进预训练文本大模型 **PaLM-2（8B）** 的词嵌入矩阵组成联合词表，再用 **SoundStorm + [SoundStream](/papers/soundstream/)** 并行还原波形（配合 $3$ 秒参考音频保留说话人原音色），用单一 Decoder-only 自回归模型打通语音识别（ASR）、语音翻译（AST）、文字转语音（TTS）与跨语言保音色语音到语音翻译（S2ST）。

---

## 场景与核心痛点

在家庭陪护机器人、跨语言现场交互或头戴式具身助理中，最自然的人机接口是“直接听人说话、直接开口回应”，甚至要求系统在把中文口语实时翻译成法语语音时**完整保留说话人原本的嗓音与急促语气**。

在 AudioPaLM 之前，语音与大语言模型的结合卡在四条割裂路线上：

1. **传统三级级联管线（`ASR → MT → TTS`）**：先把语音转成纯文本，翻译后再合成语音。致命伤有两点：一是**文本瓶颈抹杀了全部副语言信息**（说话人声纹、情绪重音、停顿韵律在第一步转成字时就永久归零）；二是**误差单向放大与延迟叠加**，ASR 听错一个专有名词，下游翻译和语音合成全盘跑偏。
2. **连续频谱端到端翻译（Translatotron 2）**：跳过文字直接在梅尔频谱间映射，虽然能保住部分声学特征，但完全借用不到万亿级纯文本预训练语料积累的跨语言翻译知识与世界常识，低资源语言翻译质量极差。
3. **音频编码器 + 纯文本解码器（[Whisper](/papers/whisper/) / USM）**：编码器吃频谱、解码器只认文本 BPE 词表。它们“有耳朵没嘴巴”，模型架构原生吐不出任何音频信号。
4. **纯离散语音语言模型（[AudioLM](/papers/audiolm/)）**：把语音拆成语义词元与声学词元做自回归续写，能生成逼真语音，但没有与文本大模型的 SentencePiece 词表合流，既做不了跨模态翻译也无法零样本迁移文本能力。

破局的核心问题非常直接：**既然自回归 Transformer 主干只认整数 ID 序列，能不能把连续声波压成低帧率离散整数，直接扩充进 PaLM-2 的同一张词嵌入表，让一个模型既继承万亿文本的翻译大脑、又能原生吞吐语音词元？**

---

## 方法拆解

### 1. 三级离散化与联合词表 Decoder-only 架构

AudioPaLM 不在 Transformer 主干内部添加任何模态专用交叉注意力层或适配器，整个系统由“**前端语义音频分词器 → 扩表后的 PaLM-2 自回归解码器 → 后端并行声学解码器**”三段严密咬合而成。

```text
输入语音 x(t) [16kHz] ──► [USM-v2 编码器 + ASR辅助矢量量化] ──► 语义音频词元 (25Hz, ID ∈ {t..t+1023})
输入文本 / 任务标签   ──► [SentencePiece 分词器]           ──► 文本 BPE 词元 (ID ∈ {0..t-1})
                                                                     │
                                  按指令模板拼接为单一整数序列 [任务前缀, 输入词元, 目标词元]
                                                                     ▼
                                     ┌───────────────────────────────────────────────────────┐
                                     │ PaLM-2 (8B) Decoder-only Transformer (全参数微调)     │
                                     │ 词嵌入矩阵 E_joint ∈ R^{(t + 1024) × 4096} (输入输出共享)│
                                     └───────────┬───────────────────────────────┬───────────┘
                                    预测文本 ID  │                               │ 预测音频 ID (25Hz)
                                                 ▼                               ▼
                                     SentencePiece 反分词            SoundStorm 并行声学生成 (配 3s 音色提示)
                                                 │                               │
                                                 ▼                               ▼
                                            文本输出/译文            SoundStream 12层 RVQ 卷积解码 ──► 保音色语音波形
```

各核心环节的精确张量变换与参数规格如下：

**（1）前端语音离散化（$16\text{ kHz}$ 波形 $\to 25\text{ Hz}$ 语义词元）**

输入采样率 $f _ {s} = 16,000\text{ Hz}$ 的一维单声道波形 $x \in \mathbb{R} ^ {T _ {s}}$。论文对比了三代语义分词器：多语言 **w2v-BERT**、**USM-v1**（$2\text{B}$ 参数多语言 Universal Speech Model 中间层特征 + k-means 聚类，注意去掉特征层归一化以避免多语言坍缩），以及最终胜出的 **USM-v2**——在 USM 中间层插入矢量量化器（Vector Quantizer）并联合**辅助 ASR 交叉熵损失**微调码本，确保离散码字最大化保留跨语言音素与词汇判别力。
- **时间下采样与码本规模**：每 $40\text{ ms}$（即 $640$ 个波形采样点）输出 $1$ 个离散整数索引，帧率恒为 $f _ {\text{tok}} = 25\text{ Hz}$，码本大小固定为 $a = 1024$。

**（2）PaLM-2 词嵌入矩阵外科手术式扩表**

设基座文本大模型（PaLM 8B 或 PaLM-2 8B，隐藏维 $m = 4096$）原有的 SentencePiece 文本词表大小为 $t$（PaLM-2 为 $t = 256,000$），原词嵌入矩阵为 $E _ {\text{text}} \in \mathbb{R} ^ {t \times m}$，且输出层 Softmax 分类矩阵与输入嵌入权重绑定（$E ^ {\prime} = E ^ {\top}$）。AudioPaLM 仅对词嵌入矩阵追加 $a = 1024$ 行随机初始化的音频词元向量 $E _ {\text{audio}} \in \mathbb{R} ^ {1024 \times m}$：

$$E _ {\text{joint}} = \begin{bmatrix} E _ {\text{text}} \\ E _ {\text{audio}} \end{bmatrix} \in \mathbb{R} ^ {(t + a) \times m}$$

其余所有 Transformer 自注意力层与 FFN 层结构零改动。给定总长度为 $L$ 的图文/语音混合词元序列 $y _ {1:L}$（其中前缀提示长度为 $L _ {p}$，$y _ {i} \in \lbrace 0, 1, \dots, t + a - 1 \rbrace$），模型对前缀段做损失掩码（Loss Masking），仅在目标输出段最大化标准自回归条件概率（Adafactor 优化器，学习率 $5 \times 10 ^ {-5}$，**全参数解冻微调**）：

$$\mathcal{L} _ {\text{AR}} = - \sum _ {i = L _ {p} + 1} ^ {L} \log \frac{\exp \left( \mathbf{h} _ {i - 1} ^ {\top} \mathbf{e} _ {y _ {i}} \right)}{\sum _ {v = 0} ^ {t + a - 1} \exp \left( \mathbf{h} _ {i - 1} ^ {\top} \mathbf{e} _ {v} \right)}$$

其中 $\mathbf{h} _ {i - 1} \in \mathbb{R} ^ {4096}$ 为第 $i - 1$ 步解码器末层隐藏态，$\mathbf{e} _ {v} \in \mathbb{R} ^ {4096}$ 为 $E _ {\text{joint}}$ 的第 $v$ 行。

**（3）自然语言任务标签与单次解码“组合思维链”**

不用新增特殊任务控制符，直接用普通文本词元写明任务与语种，如 `[ASR French]`、`[TTS English]`、`[S2ST English French]`（低资源语种直接蹭到了 PaLM-2 对语种名称词的预训练先验）。更妙的是**组合任务（Composite Tasks）**：发指令 `[ASR AST S2ST English French]` 时，模型在**同一次自回归上下文**里依次吐出：

```text
[ASR AST S2ST English French] [源英语音频词元 1..N_s]
   ──► 先吐出：英语识别文本 (ASR)
   ──► 再吐出：法语翻译文本 (AST)
   ──► 最后吐出：法语目标音频词元 1..N_t (S2ST)
       (▲ 注意：生成法语音频词元时，全局自注意力可同时回看源英语音频的语速韵律与前两步文本！)
```

这彻底区别于传统级联：中间步骤提供类似思维链（Chain-of-Thought）的语义跳板，同时因果注意力并未切断源音频词元，副语言韵律得以跨步直传。

**（4）后端声学还原与 $3$ 秒跨语言音色克隆**

$25\text{ Hz}$ 语义词元只管“说什么内容”，不管高频音色细节。为了还原出保留说话人原嗓音的波形，后端截取源说话人一段 **$3\text{ s}$ 语音切片**作为声音提示（Voice Prompt，不足 $3\text{ s}$ 则循环拼接），提取其语义词元与 **[SoundStream](/papers/soundstream/)** 12 层残差矢量量化（RVQ）声学词元作为前缀条件，交给非自回归并行生成器 **SoundStorm**。SoundStorm 通过置信度掩码迭代并行预测目标语音的全部 12 层 SoundStream 声学词元（比 [AudioLM](/papers/audiolm/) 自回归 Stage 2+3 **提速两个数量级**，且长句音色不漂移），最后经 SoundStream 卷积解码器输出高保真波形。

### 2. 最小手算账本：信息压缩比与一次组合 S2ST 的序列长度

为什么不能直接把 SoundStream 声学词元塞进 PaLM-2，而必须经过 $25\text{ Hz}$ USM-v2 语义词元中转？算一笔比特率与上下文长度账就一目了然：

1. **比特率与序列长度压缩 $24$ 倍**：
   - 原始 $16\text{ kHz}$、$16\text{-bit}$ PCM 语音码率为 $16000 \times 16 = 256,000\text{ bps}$（$256\text{ kbps}$）。
   - SoundStream 声学编解码器假设以 $50\text{ Hz}$ 帧率输出 $Q = 12$ 层 RVQ 码本（每层码本 $1024 = 2 ^ {10}$），每秒产生 $50 \times 12 = 600$ 个离散词元，码率为 $600 \times 10 = 6,000\text{ bps}$。若直接把一段 $10\text{ s}$ 源语音 + $10\text{ s}$ 目标语音展平喂给 LLM，单轮音频就要吃掉 $20 \times 600 = 12,000$ 个上下文槽位，自注意力 $O(L ^ {2})$ 显存直接爆炸！
   - USM-v2 语义词元帧率 $25\text{ Hz}$、单层码本 $1024$（$10\text{ bits}$），码率仅为：
     $$R _ {\text{sem}} = 25\text{ tokens/s} \times \log _ {2}(1024)\text{ bits/token} = 250\text{ bps}$$
     比原始 PCM 压缩 **$1024$ 倍**，比展平的 SoundStream 声学序列缩短 **$24$ 倍**！
2. **一次 $10\text{ s}$ 组合翻译的精确词元账单**：
   设用户说一段 $10\text{ s}$ 正常语速英语（约 $25$ 个单词，合 $35$ 个 SentencePiece 文本词元）：
   - 任务标签 `[ASR AST S2ST English French]`：约 $8$ 个文本词元；
   - 输入英语语音：$10\text{ s} \times 25\text{ Hz} = 250$ 个音频词元（平均每个文本词元对应 $250 / 35 \approx 7.14$ 个音频词元，与论文报告的 $6\text{–}8 : 1$ 完全吻合）；
   - 中间 ASR 英语文本 + AST 法语译文：$35 + 40 = 75$ 个文本词元；
   - 输出法语语音（约 $11\text{ s}$）：$11 \times 25 = 275$ 个音频词元。
   整条端到端“听—识—译—说”总序列长度仅为 $L = 8 + 250 + 75 + 275 = 608$ 个 token，8B 模型单次自回归解码轻松容纳；随后 SoundStorm 在几十毫秒内把 $275$ 个语义词元并行刷成 $11 \times 600 = 6600$ 个声学词元还原波形。

---

## 关键实验与消融

所有实验指标引自 Google Research 原论文（arXiv:2306.12925）。

### 1. 语音翻译、语音到语音翻译与零样本跨语种迁移

| 模型 | 参数量 | CoVoST2 AST (BLEU ↑) | CVSS-C S2ST (BLEU ↑) | VoxPopuli ASR (WER ↓) | FLEURS 零样本未见翻译对 AST (BLEU ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Whisper Large-v2 | 1.5B | 29.1 | *不支持生音* | 13.6% | 19.6 (非零样本，训过该语种 AST) |
| mSLAM-CTC / MAESTRO | 2B / 0.6B | 25.2 / 25.2 | *不支持生音* | 9.1% / **8.1%** | — |
| USM-M | 2B | 30.7 | *不支持生音* | — | — |
| Translatotron 2 | — | — | — (CVSS-T 音质 MOS 3.96) | — | — |
| AudioPaLM (PaLM-1 底座, AST) | 8B | 35.4 | — | 11.1% | 10.0 |
| AudioPaLM (PaLM-1 底座, S2ST) | 8B | 36.2 | **32.5** (MOS **4.44**, 音色一致 **0.81**) | 16.0% | — |
| **AudioPaLM-2 (PaLM-2 底座, AST)** | **8B** | **37.8** (级联自路由 **39.0**) | — | 9.8% | **20.7** (纯零样本反超有监督 Whisper) |

**数据解读**：
- **翻译全面碾压**：AudioPaLM-2 8B 在 CoVoST2 21 语种语音转英译文上拿到 **37.8 BLEU**，甩开 Whisper Large-v2 足足 **+8.7 BLEU**。
- **文本底座知识直接白嫖成零样本语音翻译**：在 FLEURS 上针对**训练时只见过单语 ASR、从未见过任何翻译配对**的语种，底座从 PaLM 换成多语更强的 PaLM-2 后，零样本语音翻译直接从 **10.0 暴涨 107% 至 20.7 BLEU**，甚至打赢了训练时吃过这些语种语音翻译数据的 Whisper（19.6）。
- **跨语言原嗓音保留**：在 CVSS-T 上，AudioPaLM 生成译文语音的主观自然度 MOS 达 **4.44**（甚至高于数据集自带合成真值的 3.88），客观声纹余弦相似度达 **0.81**（远超 Translatotron 2 的 0.44）。

### 2. 决定系统上限的六项消融（CoVoST2 / CVSS）

| 消融变量 | 对照设置 | 指标跳变 | 关键结论 |
| :--- | :--- | :---: | :--- |
| **文本预训练初始化** | 8B 随机初始化从头训 $\to$ 加载 PaLM 预训练权重 | AST BLEU 6.9 $\to$ **18.4** (**$\times 2.67$**) | 哪怕音频行随机初始化，注意力层也能迅速复用文本语言学回路 |
| **音频分词器代数** | w2v-BERT $\to$ USM-v1 $\to$ USM-v2 (带 ASR 辅助量化) | AST BLEU 15.2 $\to$ 18.5 $\to$ **26.9** | **分词器质量锁死模型天花板**（+11.7 BLEU），丢掉的音素大模型救不回 |
| **组合任务思维链** | 直接端到端出结果 $\to$ 先吐 ASR 再吐 AST/S2ST | AST BLEU 26.9 $\to$ **30.5** (+3.6) | 单次自回归展开中间文本跳板显著降低跨模态跨语种一步映射难度 |
| **后端声学解码器** | AudioLM Stage 2+3 $\to$ SoundStorm 并行解码 | S2ST BLEU 31.2 $\to$ **32.5** | 并行生成不仅快 $100$ 倍，音色与咬字清晰度也更稳 |
| **底座参数规模缩放** | 128M $\to$ 1B $\to$ 8B | AST BLEU 18.3 $\to$ **31.6** $\to$ **37.8** | 仅 1B 规模（31.6）即超越 1.5B Whisper（29.1）达 +2.5 BLEU |
| **多任务混训干扰** | 仅训 AST+ASR $\to$ 混入 S2ST 音频生成目标 | VoxPopuli WER 11.1% $\to$ **16.0%** | 迫使解码器建模音频输出分布会抢占识别容量（通用与专精的硬权衡） |

---

## 失效边界与工程代价

1. **$25\text{ Hz}$ 语义词元瓶颈吞掉环境声与细微情绪**：USM-v2 用辅助 ASR 损失训练量化码本，好处是文字识别极准，代价是码本主动滤除了背景环境音（敲门声、警报声、水流声）、音乐旋律以及细微的哭腔/笑声。一旦具身机器人需要靠环境非语音声响判断物理异常，这套纯语义码本就会失聪。
2. **必须全参数解冻微调，无法零损保住纯文本能力**：论文实验明确指出，不同于 [FROMAGe](/papers/fromage/) 或 [AnyMAL](/papers/anymal/) 可以冻结 LLM 主干，AudioPaLM 想让原文本注意力层学会自回归生成音频词元分布，**必须全参数微调 8B 模型**。这不仅抬高了多机 TPU 训练门槛，还会造成原 PaLM-2 纯文本数学/代码推理基准不同程度的退化。
3. **S2ST 容量税与语音词元序列膨胀**：混入输出音频词元的 S2ST 任务后，VoxPopuli 语音识别词错率从 $11.1\%$ 恶化到 $16.0\%$；同时语音词元密度约为文本的 $7$ 倍，一段 $2$ 分钟长对话就会塞满 $3000+$ 个音频词元，首包响应延迟（尤其走 `[ASR AST S2ST]` 组合解码时需等前两段文本吐完才开始吐第一个语音词元）难以满足百毫秒级全双工实时打断交互。
4. **$3$ 秒音色克隆的滥用与深度伪造风险**：任意截取说话人 $3$ 秒语音即可驱动模型用其原嗓音流利说出其他语种的话，在开放部署时必须强制叠加音频数字水印与声纹授权校验。

---

## 技术谱系与导读关联

- **上游拼图**：融合了 PaLM / PaLM-2 的自回归语言底座、[Conformer](/papers/conformer/) 与 USM 的声学编码器、[AudioLM](/papers/audiolm/) 的“语义词元 + 声学词元”双层解耦范式，以及 [SoundStream](/papers/soundstream/) / SoundStorm 的神经音频编解码管线。
- **同族与具身延伸**：
  - 在多模态语音线上，与 Meta 的 [SeamlessM4T](/papers/seamless-m4t/) 及后来的原生全双工模型（GPT-4o、Moshi）一脉相承；
  - 在**具身机器人控制（VLA）**线上，AudioPaLM“**把连续物理信号矢量量化成离散整数 ID，扩充原 LLM 词表末尾全参微调**”的做法，与 [RT-2](/papers/rt-2/) 和 [OpenVLA](/papers/openvla/) 把连续机械臂末端位姿离散成 $256$ 个动作词元塞进 VLM 词表的数学本质**完全同构**；而若为了省去全参微调与离散量化损失、只让机器人听懂语音并提取声纹做动作，则演化出用 Whisper 连续特征帧堆叠直通 LLaVA 的 [VLAS](/papers/vlas/)。
- **导读定位**：对应导读 [Ch20: 听觉与语音多模态](../guide/ch20-auditory.md) 与 [Ch18: 多模态生态](../guide/ch18-multimodal.md)，是将“万物皆离散 Token”路线在连续时序信号上跑通的标杆之作。

---

## 原文信息

- **论文标题**：AudioPaLM: A Large Language Model That Can Speak and Listen
- **作者**：Paul K. Rubenstein, Chulayuth Asawaroengchai, Duc Dung Nguyen, Ankur Bapna, Zalán Borsos, Félix de Chaumont Quitry, Peter Chen, Dalia El Badawy, Wei Han, Eugene Kharitonov 等（Google Research）
- **发表年份**：2023（arXiv:2306.12925）
- **音频演示页**：https://google-research.github.io/seanet/audiopalm/examples

```bibtex
@article{rubenstein2023audiopalm,
  title   = {{AudioPaLM}: A Large Language Model That Can Speak and Listen},
  author  = {Rubenstein, Paul K. and Asawaroengchai, Chulayuth and Nguyen, Duc Dung and Bapna, Ankur and Borsos, Zal{\'a}n and de Chaumont Quitry, F{\'e}lix and Chen, Peter and El Badawy, Dalia and Han, Wei and Kharitonov, Eugene and others},
  journal = {arXiv preprint arXiv:2306.12925},
  year    = {2023},
  url     = {https://arxiv.org/abs/2306.12925}
}
```
