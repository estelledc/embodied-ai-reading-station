---
title: "MusicLM"
slug: musiclm
topic: auditory
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2301.11325"
venue: arXiv
year: 2023
era: classic
num: 21
generated_at: 2026-07-01
---

# MusicLM：借跨模态联合嵌入绕开配对数据荒的分层自回归文生音乐

## 一句话总结（TL;DR）

Google 提出的 **MusicLM** 将文字生成高保真长时音乐建模为跨模态条件引导的三层离散 Token 自回归接龙：依托预训练音乐-文本对比学习模型 `MuLan` 的共享球面嵌入空间，**生成模型在训练期完全不需要任何文本标注**，仅从 **28 万小时**纯音乐波形中提取 `MuLan` 音频量化 Token（1 Hz × 12 层 RVQ）作为高层语义条件，级联自回归生成 `w2v-BERT` 语义结构 Token（25 Hz）与 `SoundStream` 声学波形 Token（24 kHz 采样，50 Hz × 12 层 RVQ，6 kbps）；**推理期无缝切换为 `MuLan` 文本量化 Token**，即可生成长达 **5 分钟**调性与配器连贯的 24 kHz 音乐（并可扩展哼唱/口哨旋律联合控制）。在同步发布的 5,521 条专家标注评测集 **MusicCaps** 上，MusicLM 将 $\text{FAD} _ {\text{VGG}}$ 降至 **4.0**，大幅超越 Riffusion（13.4）与商业系统 Mubert（9.6）。

---

## 场景与核心痛点

输入一句复杂的自然语言音乐描述——例如 *"一段缓慢的复古街机配乐，由失真电吉他主奏舒缓旋律，背后铺垫合成器弦乐与稳定鼓点"*——要求系统直接合成数分钟连续演进的真实音频波形。这项任务比“文字生成静态图片”或“纯语音续写”多出两道硬坎：

1. **高质量“音乐–细粒度文本”配对语料极度稀缺**：互联网上有数十亿张带说明文字的图片，但极少有人会给每段 30 秒音乐精确写下配器、和声色彩、节奏型与情绪演变说明；音乐标签往往只有粗糙的流派名（如 *Jazz*、*Rock*）或与听感毫无关系的歌名。受困于配对数据规模，早期系统要么像 `Riffusion` 那样把短时频谱图当灰度图片跑微调图像扩散（只能出 5 秒循环碎片，相位与频段衔接生硬），要么像商业工具 `Mubert` 那样靠标签检索人工预制 Loop 拼接（无法响应细粒度乐器与旋律指令）。
2. **分钟级乐曲结构与 24 kHz 多声部音质的尺度跨度**：24 kHz 单声道音乐 1 分钟包含 $1.44 \times 10 ^ 6$ 个采样点，5 分钟高达 $7.2 \times 10 ^ 6$ 个采样点。前作 [AudioLM](/papers/audiolm/) 虽然用“语义 Token + 声学 Token”跑通了无乐谱钢琴续写，但它**没有文本条件接口**，且语音所用的 $16\text{ kHz}$ 窄带编解码器高频截止在 $8\text{ kHz}$，装不下镲片泛音与多声部合成器高频纹理。

MusicLM 的核心破局点在于把 **AudioLM 的分层离散自回归骨架**与 **MuLan 的跨模态共享空间**嫁接在一起：**用“音频自己算出的 MuLan 向量”在 28 万小时无标注音乐上训透生成主干，到了推理时再“偷梁换柱”塞入文字算出的 MuLan 向量**，一举打穿配对数据墙与分钟级连贯性瓶颈。

---

## 方法拆解

### 1. 三套冻结离散分词器与频率分工

MusicLM 在训练自回归生成网络前，先独立预训练并冻结三套工作在不同时间尺度的表示模块（统一处理 $f _ s = 24,000\text{ Hz}$ 音乐音频 $\mathbf{x} \in \mathbb{R} ^ {T}$）：

```
【训练期：纯无标注音乐 280,000 小时】               【推理期：用户自然语言 Prompt (+ 可选哼唱旋律)】
   原始音乐波形 x (24 kHz)                               文本描述 c_text ("舒缓小提琴 + 失真吉他...")
        │                                                       │
        ├──► MuLan 音频塔 (10s 窗, 1s 步长 + 高斯噪声)           └──► MuLan 文本塔
        │         └─► 时间平均或 1 Hz 序列 → 12 层 RVQ                   └─► 同一 128 维球面 → 共享 12 层 RVQ
        │         └─► 音频条件码 M_A (12 个 Token 或 12 tok/s)            └─► 文本条件码 M_T (与 M_A 同分布!)
        │                                                                      │
        ├──► w2v-BERT 中间层 + k-means (K=1024) ──► 语义 Token S (25 Hz)       │ (无缝替换 M_A 作为推理前缀)
        └──► 24kHz SoundStream (stride 480, 12×RVQ) ─► 声学 Token A (50 Hz)    │
                                                                               ▼
   ┌─────────────────────────── 分层 Decoder-only Transformer (每阶段 430M 参数) ──────────────────────────┐
   │  Stage 1 (语义结构建模, 30s 窗):  [M (+ 可选旋律码 R)] ──自回归──► 预测语义序列 Ŝ (750 tok / 30s)      │
   │  Stage 2 (粗声学建模, 前 4 层):   [M, Ŝ]               ──自回归──► 预测粗声学码 Â^{(1:4)} (2000 bps)  │
   │  Stage 3 (细声学建模, 后 8 层):   [Â^{(1:4)}]          ──分块AR──► 预测细声学码 Â^{(5:12)} (补至 6kbps)│
   └───────────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                       │
                                                       ▼
                                    24 kHz SoundStream 解码器 ──► 高保真音乐波形 (滑窗续写可达 5 分钟)
```

三类 Token 的物理尺度与码率账本如下：

| 离散序列符号 | 底层预训练模型 | 时间帧率 | 量化规格 | 等效码率 | 掌控的音乐信息层级 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **跨模态条件码 $\mathbf{M}$** | `MuLan`（音频塔 / 文本塔） | 整段平均或 **1 Hz** | 12 层 RVQ（码本 1024） | 整段 120 bits 或 120 bps | 流派、配器组合、情绪氛围、整体速度 |
| **旋律轮廓码 $\mathbf{R}$（可选）** | 联合对比旋律编码器 | 低频帧级序列 | RVQ 离散化 | 低码率前缀 | 主旋律音高走向（剥离人声/口哨音色） |
| **语义结构码 $\mathbf{S}$** | `w2v-BERT`（音乐重训 MLM 中间层） | **25 Hz**（每帧 40 ms） | k-means（$K = 1024$） | **250 bps** | 和声演进、乐句呼吸、节拍律动、长程连贯 |
| **声学波形码 $\mathbf{A}$** | `SoundStream`（24 kHz 卷积下采样 $480\times$） | **50 Hz**（每帧 20 ms） | 12 层 RVQ（粗 4 + 细 8） | **6000 bps** | 乐器音色质感、高频泛音、立体声场混响细节 |

### 2. MuLan 音频代训、模态间隙弥合与分层生成公式

#### （1）无文本配对训练的核心机制（Audio-Only Training via MuLan）

`MuLan` 采用双塔对比学习（音乐版 [CLIP](/papers/clip/)），将 10 秒音乐音频切片 $\mathbf{x} _ {\text{win}}$ 与自然语言文本 $\mathbf{c}$ 映射到同一个 $L _ 2$ 归一化的 $d _ m = 128$ 维超球面：$f _ {\text{aud}}(\mathbf{x} _ {\text{win}}), f _ {\text{txt}}(\mathbf{c}) \in \mathbb{S} ^ {127}$，使配对音文的余弦相似度最大化。

在训练 MusicLM 时，给定一段 30 秒无标签音乐 $\mathbf{x}$：
1. 以 $10\text{ s}$ 窗口、**$1\text{ s}$ 步长（1 Hz）**滑窗提取 `MuLan` 音频嵌入序列 $\lbrace \mathbf{e} _ u \rbrace$，取全段均值 $\bar{\mathbf{e}} = \operatorname{Norm}\left(\frac{1}{U}\sum _ u \mathbf{e} _ u\right)$（若做分段变奏的 **Story Mode**，则直接保留 1 Hz 逐秒嵌入序列而不求平均）；
2. **注入高斯噪声弥合模态鸿沟**：尽管 `MuLan` 对齐了音文空间，真实音频向量 $\bar{\mathbf{e}} _ {\text{aud}}$ 与真实文本向量 $\mathbf{e} _ {\text{txt}}$ 之间仍存在微小分布偏移（Modality Gap）。训练时在送入 12 层 RVQ 量化器前，主动向音频向量叠加各向同性高斯微扰并重新归一化，再用 12 层 RVQ（每层码本 1024）离散化为 **12 个条件 Token** $\mathbf{M} _ A = (m _ 1, \dots, m _ {12})$；
3. **两级条件自回归建模**：阶段 1 与阶段 2 均采用 **24 层、16 头、隐维 1024、FFN 4096（单阶段约 430M 参数）** 的 Decoder-only Transformer，最大化以下条件对数似然：

$$p\left(\mathbf{S}, \mathbf{A} ^ {(1:4)} \mid \mathbf{M} _ A\right) = \left[\prod _ {t=1} ^ {T _ S} p\left(s _ t \mid \mathbf{M} _ A, \mathbf{S} _ {<t}\right)\right] \cdot \left[\prod _ {t=1} ^ {T _ A} \prod _ {q=1} ^ {4} p\left(a _ t ^ {(q)} \mid \mathbf{M} _ A, \mathbf{S}, \mathbf{A} _ {<t} ^ {(1:4)}, a _ t ^ {(<q)}\right)\right]$$

阶段 3 与 [AudioLM](/papers/audiolm/) 一致，在局部短窗口上仅由前 4 层粗声学码 $\mathbf{A} ^ {(1:4)}$ 补全后 8 层细声学码 $\mathbf{A} ^ {(5:12)}$（省去 $\mathbf{M} _ A$ 与 $\mathbf{S}$ 以压缩序列长度）。

#### （2）旋律条件扩展（哼唱/口哨 → 目标乐器重奏）

要实现“用户哼一段跑调旋律 + 文字指定用大提琴独奏”，关键是提取一段音频的旋律时**绝对不能混入哼唱者的人声音色**。作者为此构建了大量“同旋律、不同合成器/乐器音色”的配对音频 $(\mathbf{x} ^ {(1)}, \mathbf{x} ^ {(2)})$，用对比损失训练专用旋律编码器，使其嵌入只保留基频音高轨迹而对音色完全不变；量化为离散旋律 Token $\mathbf{R}$ 后与 $\mathbf{M}$ 并列拼在阶段 1 最前端：$[\mathbf{M}, \mathbf{R}] \to \mathbf{S} \to \mathbf{A}$。

### 3. 30 秒生成窗口与 5 分钟滑窗续写算例

核对一段 **30 秒** 24 kHz 音乐（$720,000$ 个采样点）在推理期的具体 Token 吞吐账本：
- 文本输入经 `MuLan` 文本塔 + 12 层 RVQ 产出固定 **$12$ 个**条件 Token $\mathbf{M} _ T$；
- **阶段 1（语义生成）**：前缀 $12$ 个 Token，自回归预测 $30 \times 25 = 750$ 个语义 Token $\hat{\mathbf{S}}$（总长 $762$，单次注意力矩阵仅 $5.8 \times 10 ^ 5$）；
- **阶段 2（粗声学生成）**：在切分的秒级窗口（如 6–10 秒）上，条件为 $12$ 个 $\mathbf{M} _ T$ + 对应窗口语义 Token，自回归生成 $50 \times 4 = 200\text{ tok/s}$ 的粗声学码；
- **长至 5 分钟（300 秒）连续生成**：利用自回归前缀滑窗机制——比如每次以**前 15 秒已生成的语义/粗声学 Token 为历史前缀 + 当前段的 `MuLan` 文本条件 $\mathbf{M} _ T$** 往后续写新 15 秒。不仅能一口气铺满 **5 分钟**不散架，甚至可以在第 60 秒、第 120 秒动态更换 `MuLan` 文本提示（Story Mode），让乐曲平滑地从“安静爵士钢琴”过渡到“交响管弦高潮”。

---

## 关键实验与消融

生成主干在 **500 万条音乐切片、总计 280,000 小时**（24 kHz）内部无文本标注音乐库上训练。为解决整个领域缺乏公开专业评测集的痛点，论文同步开源了 **MusicCaps** 基准——从 AudioSet 中精选 **5,521 条** 10 秒音乐片段，由专业音乐家手写多句英文描述（涵盖流派、乐器、节拍、和声与情绪）。

评测涵盖四大客观指标与人工盲听成对胜场（Human Pairwise Wins）：
- **音频保真度 $\text{FAD} _ {\text{VGG}}$ / $\text{FAD} _ {\text{Trill}}$**（Fréchet Audio Distance，生成分布与真实音乐特征分布的距离，**越低越真实**）；
- **声学标签一致性 KLD**（用 LEAF 音频分类器测生成音乐与参考音乐在多标签概率分布上的 KL 散度，**越低越贴合场景**）；
- **文本语义对齐度 MCC**（MuLan Cycle Consistency，生成音频重新过 `MuLan` 音频塔与输入文本嵌入的余弦相似度，**越高越听话**）；
- **人工盲测胜场 Wins**（每模型 1,200 次双盲成对比较中，听众判定更契合文本且音质更好的获胜次数）。

### 1. MusicCaps 主实验榜单（论文 Table 1）

| 生成系统 | 技术路线 | $\text{FAD} _ {\text{Trill}}$ ↓ | $\text{FAD} _ {\text{VGG}}$ ↓ | KLD ↓ | MCC（音文一致性）↑ | 人工双盲胜场 Wins ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Riffusion | 频谱图微调 Stable Diffusion | 0.76 | 13.4 | 1.19 | 0.34 | 158 |
| Mubert | 商业级人工预制音轨算法拼接 | 0.45 | 9.6 | 1.58 | 0.32 | 97 |
| **MusicLM（无语义阶段消融）** | 直接 $\mathbf{M} \to \mathbf{A}$ 跳过 `w2v-BERT` | 0.44 | 3.8 | 1.05 | 0.49 | — |
| **MusicLM（完整三阶段）** | `MuLan` + `w2v-BERT` + `SoundStream` | **0.44** | **4.0** | **1.01** | **0.51** | **312** |
| MusicCaps 真实原曲参考 | 人类真实录音上限 | — | — | — | — | 472 |

实验矩阵清晰印证了三条核心规律：
1. **保真度与文本遵循度的双重碾压**：`Mubert` 靠真人制作采样拼接，虽然 $\text{FAD} _ {\text{Trill}} = 0.45$ 音质干净，但根本听不懂细粒度文本（`KLD` 高达 `1.58`、人工胜场仅 `97`）；`Riffusion` 稍懂一点文本，但频谱图转音频的相位伪影让 $\text{FAD} _ {\text{VGG}}$ 恶化至 `13.4`；**MusicLM** 同时把 $\text{FAD} _ {\text{VGG}}$ 压到 **`4.0`**、把 `MCC` 拉到 **`0.51`**，人工胜场是 Mubert 的 **3.2 倍**。
2. **语义中间层（`w2v-BERT`）不可或缺**：表格倒数第二行去掉阶段 1 语义 Token 后，虽然 `SoundStream` 渲染出的瞬时音质没掉（$\text{FAD} _ {\text{VGG}} = 3.8$），但文本契合度（`KLD 1.01 -> 1.05`，`MCC 0.51 -> 0.49`）以及长时乐句连贯性明显退化，长片段会出现节拍断裂与旋律原地打转。
3. **训练集记忆化与抄袭审计（论文 §6）**：作者将训练集里的 `MuLan` 条件喂给模型续写语义 Token 并统计 $N$-gram 重合率，发现严格精确匹配率 **低于 0.2%**，近似序列重叠也极低，证明 12 层 RVQ 条件传递的是高层风格而非死记硬背原曲波形。

---

## 失效边界与工程代价

1. **人声歌词沦为“伪外语胡唱”**：由于整个流水线只有 `MuLan` 全局语义和 `w2v-BERT` 无文本声学聚类，完全没有字符或音素（Phoneme）对齐模块。一旦提示词要求 *"合唱团演唱"* 或 *"流行男声"*，MusicLM 能合成逼真的人声共振峰与呼吸感，但吐出的歌词全是听似英语却毫无词汇意义的音节（这一缺陷直到引入显式歌词音素通道的商业模型如 Suno / Udio 才被攻克）。
2. **秒级节拍与小节级结构失控**：`MuLan` 音频塔以 **10 秒滑窗**提取特征，天然抹平了秒内瞬态结构。你可以控制整体流派，甚至用 1 Hz Story Mode 每隔十几秒切换情绪，但无法下达 *"精确维持 128 BPM 并在第 8 小节第 4 拍加入军鼓滚奏"* 或 *"整曲精确在 47.0 秒处渐弱收尾"* 的时间指令（这正是 [Stable Audio](/papers/stable-audio/) 引入 `seconds_start / seconds_total` 显式时长条件要解决的痛点）。
3. **三阶段串行自回归极高延迟与闭源门槛**：生成 1 秒 24 kHz 单声道音乐需要串联两个 430M Transformer 与细声学 Transformer 跑超过 **600 步自回归解码**，生成 1 分钟音乐耗时以分钟计，且采样率仅 24 kHz 单声道（无 44.1 kHz 立体声场）；Google 因版权合规顾虑仅开源了 `MusicCaps` 评测集而未公开模型权重（后续 Meta 开源的 `MusicGen` 通过单阶段码本延迟交错模式砍掉了语义级联，大幅简化了工程栈）。

---

## 技术谱系与导读关联

- **直接组合基石**：生成骨架直接继承自 [AudioLM](/papers/audiolm/)（`w2v-BERT` 25 Hz 语义码 + [SoundStream](/papers/soundstream/) 50 Hz 12 层 RVQ 声学码），跨模态免配对条件机制来自 `MuLan`（音频版 [CLIP](/papers/clip/)，与视觉生成中 `DALL·E 2 / unCLIP` 用 CLIP 图像向量训生成、用文本向量做推理的技巧高度同构）。
- **同代与后续路线分水岭**：MusicLM 之后，音频生成分化为两大阵营——一条是以 Meta `MusicGen`（基于 [EnCodec](/papers/encodec/) 单阶段延迟并行预测）和 Google `SoundStorm` 为代表的**加速离散 Token 路线**；另一条是以 [Stable Audio](/papers/stable-audio/) 为代表的**连续 VAE 潜空间 + 时长条件扩散路线**（一次性并行去噪生成 44.1 kHz 立体声，推理快一个数量级以上）。
- **与本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** §20.5.5 文本条件音频生成与跨模态对齐。在具身智能方法论上，MusicLM 演示的**“利用预训练跨模态对齐空间（如 CLIP / MuLan / CLAP），在海量无文字标注的单模态原始传感器轨迹上自监督训练生成主干，推理时零样本接入语言指令”**，正是解决机器人“互联网视频/动作多、精细语言标注少”数据荒的标准工程模板。

---

## 原文信息

```bibtex
@article{agostinelli2023musiclm,
  title   = {MusicLM: Generating Music From Text},
  author  = {Agostinelli, Andrea and Denk, Timo I. and Borsos, Zal{\'a}n and Engel, Jesse and Verzetti, Mauro and Caillon, Antoine and Huang, Qingqing and Jansen, Aren and Roberts, Adam and Tagliasacchi, Marco and Sharifi, Matt and Zeghidour, Neil and Frank, Christian},
  journal = {arXiv preprint arXiv:2301.11325},
  year    = {2023},
  url     = {https://arxiv.org/abs/2301.11325}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2301.11325](https://arxiv.org/abs/2301.11325)
- **官方音频样例与 MusicCaps 数据集说明**：[https://google-research.github.io/seanet/musiclm/examples/](https://google-research.github.io/seanet/musiclm/examples/)
