---
title: Universal Source Separation with Weakly Labelled Data
slug: uss-weakly-labelled
topic: auditory
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2305.07447'
venue: TASLP
year: 2024
era: frontier
num: 25
generated_at: 2026-07-01T00:00:00.000Z
---

# 弱标注通用声源分离（USS）：靠 200 万条无纯净轨视频混音训出 527 类按需抠音器

## 一句话总结（TL;DR）

Qiuqiang Kong 等人提出的**弱标注通用声源分离（Universal Source Separation, USS）**彻底打破了传统源分离必须依赖消声室纯净单源录音（Isolated Clean Stems）的死结：仅利用拥有约 **200 万条 10 秒视频混音、只带片段级粗标签而无时间戳与纯净分轨**的 YouTube 弱标注数据集 `AudioSet`，先借助预训练声音事件检测器（SED）定位高纯度局部**锚点片段（Anchor Segment Mining）**充当“伪干净源”动态合成训练混音对，再通过特征线性调制（FiLM）将目标查询向量注入同时预测幅度掩码与相位残差的频域 **ResUNet**。单一通用模型首次支持按需分离全部 **527 类日常声音**（AudioSet 全类别平均 **5.57 dB SDRi**，DCASE 2018 达 **10.57 dB SDRi**），并在零领域纯净分轨训练的条件下，直接泛化至音乐分离 MUSDB18（**8.12 dB SDRi**）、Slakh2100（**7.28 dB SDRi**）与语音增强 Voicebank-DEMAND（**9.00 dB SSNR**）。

---

## 场景与核心痛点

真实物理世界（例如家庭服务机器人在厨房运作时，麦克风同时灌入水龙头哗哗声、高压锅泄气嘶鸣、主人说话声、门铃声与机器人自身舵机运转声）是一锅高度混叠的宽带声学浓汤。通用声源分离（USS）的目标是构建一个“声音版 SAM（Segment Anything）”：给同一张神经网络一段任意嘈杂录音和一个目标提示（Query，如指定“高压锅嘶鸣”类别或塞入一段 2 秒参考录音），把目标声源单独剥离成干净波形。

在本文之前，声源分离长期被困在狭小的实验室专用盒子里：

1. **纯净分轨监督的数据死胡同**：无论是双人语音分离（[Conv-TasNet](/papers/conv-tasnet/)、[DPRNN](/papers/dprnn/) 依赖的 `WSJ0-2mix`）还是四轨音乐分离（`Demucs` 依赖的 150 首录音棚分轨 `MUSDB18`），训练都要求手握严格对齐的 $\text{混音 } \mathbf{x} = \mathbf{s} _ 1 + \mathbf{s} _ 2$ 与**绝对纯净的单独声源 $\mathbf{s} _ 1, \mathbf{s} _ 2$**。但现实世界里根本不可能把 500 多种自然声源（雷声、玻璃碎裂、婴儿啼哭、电钻、猫叫、警笛）逐一搬进消声室录制上万条纯净单轨——数据采集成本直接锁死了类别上限。
2. **盲分离排列不变训练（uPIT / MixIT）无法按语义点名且类别失控**：uPIT 只能盲拆固定 $C$ 个人声通道，不知道哪一轨是什么声音；无监督混音之混音训练（MixIT）面对野外多声源共现录音（如海浪声总是伴随海鸥叫）极易把伴随背景音连锅端，无法按用户指定的细粒度类别抠取单一事件。
3. **大规模弱标注语料（AudioSet）“既脏又没时间边界”**：YouTube 规模的 `AudioSet` 虽然覆盖 **527 类日常声音、约 200 万条 10 秒音频**，但它是典型的**弱标注（Weakly Labelled）**——标签只告诉你 *"这 10 秒视频里出现过狗叫"*，既不告诉你狗叫发生在第几秒（可能仅在第 $3.2\text{–}4.5\text{ s}$，其余 8 秒全是音乐和人声），更没有剥离好的纯净狗叫轨道。如果盲目从这 10 秒里随机截一段当干净目标去训分离器，超过一半的训练目标里其实根本没有狗叫！

USS 的破局点在于设计了一条**“用弱监督检测器从脏数据里淘金造伪源”**的自举管线：**先利用弱标注训出的帧级声音事件检测器（SED）在 10 秒片段里精准圈出目标类别概率最高、干扰最小的 2 秒“锚点窗口”充当伪干净源，再人工两两混合配合条件查询训练频域相位感知分离网**，用 200 万条数据的统计广度抵消单条伪源的残余底噪。

---

## 方法拆解

### 1. 弱标注转伪源、条件混音训练与推理全链路

整个系统统一工作在 **$f _ s = 32,000\text{ Hz}$ 宽带采样率**（有效频带直达 $16\text{ kHz}$，比传统 $8\text{ kHz}$ 电话语音分离多保留一倍以上的高频环境瞬态特征）。完整三阶段数据流如下：

```
【第一步：基于 SED 的锚点片段挖掘 (Anchor Segment Mining)】
   AudioSet 10 秒弱标注混音 (32 kHz, 320,000 点, 仅知片段含标签 k="狗叫")
    └─► 冻结预训练帧级声音事件检测器 SED (PANNs / AT-soft, 100 Hz 帧率输出 527 类逐帧概率 p_{t,c})
         └─► 滑动 Δ = 2.0s 窗口 (64,000 点)，定位目标类 k 响应峰值段 ──► 截出“伪干净锚点源” s_A ∈ R^{64000}
   同理从另一条含标签 k'≠k 的音频挖出伪干净干扰锚点 s_B ∈ R^{64000} ──► 动态相加合成混音 x = s_A + s_B

【第二步：FiLM 查询驱动的复数频谱分离网络 (ResUNet)】
   合成混音 x ∈ R^{64000} ──STFT (窗长 2048, 跳步 320=10ms)──► 复数频谱 X = |X|·e^{j∠X} ∈ C^{201 × 1025}
                                                                    │ (输入幅度谱 |X|)
   目标查询向量 e_q ∈ R^{527} (类别嵌入 / AT-soft 软标签 / 小样本参考音频均值原型)
    │                                                               ▼
    └──► 经 MLP 映射出各层通道仿射系数 (γ_c, β_c) ──FiLM 逐层调制──► [编码-解码对称 ResUNet (含残差卷积块)]
                                                                    │
                         ┌──────────────────────────────────────────┴──────────────────────────────────────┐
                         ▼                                                                                 ▼
              幅度掩码预测 M ∈ [0, ∞)^{201 × 1025}                                    单位复数相位残差预测 (cos ΔΦ, sin ΔΦ)
                         └──────────────────────┬──────────────────────────────────────────────────────────┘
                                                ▼ 极坐标复合重构复数谱：Ŝ_A = (M ⊙ |X|) · e^{j(∠X + ΔΦ)}
                                           逆变换 iSTFT ──► 预测分离波形 ŝ_A ∈ R^{64000}
                                                │
                                                ▼ 时域波形 L_1 回归损失：L = || s_A - ŝ_A ||_1
```

### 2. 三大关键模块数学细节与算例

#### （1）SED 锚点片段挖掘准则（Anchor Segment Mining）

设一条 10 秒 `AudioSet` 音频带有弱标签集合 $\mathcal{Y} \subset \lbrace 1, \dots, 527 \rbrace$。预训练声音事件检测器（如在 AudioSet 上用片段级二元交叉熵训练的 `PANNs` 帧级池化网络）输出每个 $10\text{ ms}$ 时间帧 $t \in \lbrace 1, \dots, 1000 \rbrace$ 在第 $k$ 类上的激活概率 $p _ {t, k} \in [0, 1]$。

为了给目标类 $k \in \mathcal{Y}$ 挑出一段时长为 $\Delta = 2.0\text{ s}$（$L _ w = 200$ 帧，$64,000$ 采样点）的最高纯度伪干净锚点，算法在 $10\text{ s}$ 内搜索起始帧 $\tau ^ {\ast}$，使窗口内目标类平均概率最大化（对于瞬态短促声源如枪声、敲门声，这能精准卡住发声那 2 秒而避开前后 8 秒的无关背景人声）：

$$\tau ^ {\ast} = \arg\max _ {\tau \in \lbrace 1, \dots, T - L _ w \rbrace} \frac{1}{L _ w} \sum _ {t=\tau} ^ {\tau + L _ w - 1} p _ {t, k}$$

截取出锚点波形 $\mathbf{s} _ A$ 后，再从另一条不含标签 $k$ 的音频中同理挖出另一类锚点 $\mathbf{s} _ B$，经随机能量增益缩放后叠加为 $\mathbf{x} = \mathbf{s} _ A + \mathbf{s} _ B$。为什么伪源 $\mathbf{s} _ A$ 里偶尔残留一点底噪不会把模型教坏？因为只要残留干扰声与查询标签 $k$ 在数百万次随机配对中**统计不相关**，在 $L _ 1$ 期望风险最小化下，网络对与 $k$ 无关的随机伴随噪声只能预测零均值抑制，而与 $k$ 强相关的真实声源结构则被持续强化保留。

#### （2）幅度掩码 + 相位残差联合复数重构与 FiLM 调制

对 $32\text{ kHz}$ 的 $2\text{ s}$ 混音 $\mathbf{x}$ 做短时傅里叶变换（Hann 窗长 $2048$，帧移 $320$ 点即 $10\text{ ms}$，频率点数 $F = 1025$，时间帧数 $T _ f = 201$），得到混音复数频谱 $\mathbf{X} = |\mathbf{X}| e ^ {j \angle \mathbf{X}}$。

- **FiLM 条件注入**：无论是 527 维类别查询向量（论文发现用预训练音频标签分类器在锚点 $\mathbf{s} _ A$ 上输出的 **527 维软概率向量 `AT-soft`** 作为训练查询，比死板的 One-hot 向量泛化更好，因为软概率天然编码了声学相似类之间的平滑亲缘关系），还是小样本参考音频嵌入 $\mathbf{e} _ q$，都在 `ResUNet` 的每个二维卷积残差块后通过特征线性调制逐通道染色：

$$\operatorname{FiLM}\left(\mathbf{H} ^ {(l, c)}, \mathbf{e} _ q\right) = \gamma _ c ^ {(l)}(\mathbf{e} _ q) \cdot \mathbf{H} ^ {(l, c)} + \beta _ c ^ {(l)}(\mathbf{e} _ q)$$

- **突破相位天花板的解耦复数谱估计**：传统频域 U-Net 只输出实数幅度掩码 $\mathbf{M}$ 并直接套用带噪混音相位 $\angle \mathbf{X}$，在强干扰重叠频点会产生严重相位失真；而直接回归复数谱实部虚部又极难收敛。本文 `ResUNet` 输出层同时预测非负有界幅度掩码 $\mathbf{M} \in \mathbb{R} _ {+} ^ {T _ f \times F}$ 以及归一化后的余弦/正弦相位旋转残差 $(\hat{\mathbf{R}}, \hat{\mathbf{I}})$（满足 $\cos \Delta\boldsymbol{\Phi} = \hat{\mathbf{R}} / \sqrt{\hat{\mathbf{R}} ^ 2 + \hat{\mathbf{I}} ^ 2}$），按极坐标合成干净复数频谱并逆变换回时域直接算波形 $L _ 1$ 损失：

$$\hat{\mathbf{S}} _ A = \left(\mathbf{M} \odot |\mathbf{X}|\right) \odot \exp\left(j \left(\angle \mathbf{X} + \Delta\boldsymbol{\Phi}\right)\right), \quad \mathcal{L} = \left\lVert \mathbf{s} _ A - \operatorname{iSTFT}\left(\hat{\mathbf{S}} _ A\right) \right\rVert _ 1$$

#### （3）层级本体聚合与小样本（Few-Shot）开放新类扩展

推理时同一张 `ResUNet` 拥有三种灵活调用姿势：
1. **527 细类点名分离**：直接喂入第 $k$ 类的原型查询嵌入（在训练集该类锚点上统计的平均 `AT-soft` 嵌入）；
2. **AudioSet 树状层级超类聚合**：利用 AudioSet 本体有向无环图（Ontology DAG），若用户想抠出宏观大类（例如“把所有乐器声留住”或“把所有机动车噪音抠走”），只需对该超类下属的激活叶子子类分别分离或聚合掩码求和，在 `MUSDB18` 四轨音乐分离（人声、鼓、贝斯、其他乐器）上无需微调即可直接对齐本体子类完成零样本分离；
3. **Few-Shot 现场注册新声源**：面对 527 类之外的专属声音（例如工厂某台特定机械臂异常磨损的吱呀声），只需录 $M = 1\text{–}5$ 段该声音的样本，过冻结特征编码器取均值 $\mathbf{e} _ {\text{new}} = \frac{1}{M}\sum _ {m=1} ^ {M} f _ {\text{AT}}(\mathbf{r} _ m)$ 塞入 FiLM，即可零微调现场抠音。

---

## 关键实验与消融

主模型**仅在弱标注 `AudioSet` 均衡/全量训练集（约 190 万–200 万条无纯净轨视频切片）上训练一次**，随后在**完全不接触下游数据集纯净训练轨（Zero-Shot 跨域评测）**的严苛条件下，横扫五大不同类型的声学分离与增强基准。主评测指标为**信号失真比提升量 SDRi（dB，越高越好）**与语音增强常用的**分段信噪比 SSNR（dB）**。

### 1. 单一弱标注通用模型跨五大基准零样本成绩单（论文核心结果表）

| 评测基准 | 任务类型与覆盖声源范围 | 训练是否见过该集纯净轨 | USS 通用模型核心指标 ↑ | 实验意义解读 |
| :--- | :--- | :---: | :---: | :--- |
| **AudioSet Eval** | 通用日常声音（全部 **527 类**宏平均） | 否（仅弱标签训练） | **5.57 dB SDRi** | 首次在 500+ 开放类别上建立通用源分离基线 |
| **DCASE 2018 Task 2** | 41 类常见室内外声音事件（如撕纸、敲击、笑声） | 否（零样本跨域） | **10.57 dB SDRi** | 高信噪比独立事件上达 >10 dB 显著剥离增益 |
| **MUSDB18** | 专业四轨音乐分离（人声 / 鼓 / 贝斯 / 其他） | 否（零录音棚分轨） | **8.12 dB SDRi** | 仅靠 YouTube 脏数据逼近早期专用有监督音乐分离器 |
| **Slakh2100** | 多乐器复杂合奏分离（钢琴、吉他、弦乐、铜管等） | 否（零样本跨域） | **7.28 dB SDRi** | 验证细粒度器乐子类在层级本体下的可分性 |
| **Voicebank-DEMAND** | 带真实环境噪的语音增强（人声 vs 多样背景噪） | 否（零干净语音对） | **9.00 dB SSNR** | 追平甚至超越多款专在配对干净语音集上训练的增强网 |

### 2. 锚点挖掘与查询表征关键消融

1. **SED 锚点挖掘是整套弱监督成立的命门**：消融对比显示，如果去掉第一步的 SED 锚点定位、改为直接从 10 秒弱标注片段中**随机裁剪 2 秒**当伪源，AudioSet 527 类平均 SDRi 会大幅跳水超过 **2 dB**（在枪声、狗叫、门铃等占空比极低的短促事件类上几乎彻底失效），直接证明“先用帧级 SED 提纯伪源”是跨越弱标注噪声的关键跳板。
2. **`AT-soft` 软嵌入查询显著优于硬 One-hot 查询**：用预训练音频标签模型提取的 527 维连续软概率分布驱动 FiLM，不仅在 527 类内部提升了长尾稀有类的特征共享，更是解锁跨数据集 Few-Shot 参考音频查询的桥梁（硬 One-hot 无法编码未见新类的音频样本）。

---

## 失效边界与工程代价

1. **强共现伴随声源导致的“伪源底噪天花板”（较专用有监督 SOTA 低 1–3 dB）**：在 YouTube 野生视频里，某些声音几乎永远绑定出现——例如 *“歌唱（Singing）”* 95% 以上时间都垫着背景伴奏乐器，*“冲浪水声”* 总是混着风噪。SED 锚点挖掘只能挑出歌声最响的 2 秒，却扣不掉同时发声的伴奏吉他；这导致模型学到的“伪干净人声”偶尔会漏进一丝伴奏残影，在 `MUSDB18` 上（`8.12 dB`）与吃纯净录音棚分轨长大的专用霸主 `HTDemucs`（`~9–10+ dB`）之间仍留有 1–2 dB 的纯净度差距。
2. **同类多实例混叠完全不可分（鸡尾酒会同质盲区）**：USS 的查询粒度是**语义类别级（Class-level）**而非个体实例级（Instance-level）。当场景里是“人声 + 吸尘器噪声”时，查询 *Speech* 能把吸尘器滤得干干净净；但如果场景里是**两个人同时说话**或**两只狗同时叫**，查询 *Speech* 会把两个人的声音原封不动一起抠出来——要区分“主人说话”与“电视里播音员说话”，必须在具身前端叠加目标说话人声纹或麦克风阵列空间方位条件（如 [Proactive Hearing](/papers/proactive-hearing/) 或 [NeuralAids](/papers/neuralaids/)）。
3. **非因果二维 U-Net 块延迟与离散 527 类词表限制**：`ResUNet` 在 $2\text{ s}$ 时频图上做多层二维上下采样，属于非因果块处理架构，直接上车实时流式听觉会产生百毫秒级窗口等待；此外查询空间被固定在 AudioSet 527 类本体内，尚不能直接输入任意自由句法文本（如 *"抠出远处微弱的金属摩擦声"*）——这一边界随后被同一作者团队续作 **AudioSep**（把 `AT-soft` 查询直接升级为 `CLAP` 开放词汇文本编码器）顺理成章地打通。

---

## 技术谱系与导读关联

- **上游双脉交汇**：数据与检测侧直接建立在 `AudioSet` 与作者本人的音频预训练基石 `PANNs`（Kong et al., TASLP 2020）之上；分离网络侧继承了时域分离经典 [Conv-TasNet](/papers/conv-tasnet/)、[DPRNN](/papers/dprnn/) 的端到端波形损失思想，并采用了作者在音乐分离中验证成熟的相位残差解耦频域 `ResUNet`。
- **同代与下游通用听觉演进**：USS 开启了音频源分离从“小数据窄类精标”迈向“百万级野生弱标注基础模型”的范式转移；紧随其后的 `CLIPSep` 与 `AudioSep` 将其 FiLM 条件接口接上 [CLIP](/papers/clip/) / `CLAP` 跨模态语言塔，实现了自然语言自由提示抠音。
- **与本导读的衔接**：对应导读 **[Ch20：听觉智能](../guide/ch20-auditory.md)** 环境声学感知与通用源分离前端。在具身机器人的听觉链路中，[Conv-TasNet](/papers/conv-tasnet/) 与 [DPRNN](/papers/dprnn/) 解决多人纯净语音盲分离，[Proactive Hearing](/papers/proactive-hearing/) 解决锁定近处特定说话人，而本篇 **USS** 则赋予机器人在嘈杂物理世界中**按需剥离非语音物理事件声（如水流满溢声、零件掉落撞击声、异常报警声）或滤除家电强噪声后再喂给后端 [Whisper](/papers/whisper/) / [SeamlessM4T](/papers/seamless-m4t/)** 的通用声学滤镜能力。

---

## 原文信息

```bibtex
@article{kong2024uss,
  title   = {Universal Source Separation with Weakly Labelled Data},
  author  = {Kong, Qiuqiang and Chen, Ke and Liu, Haohe and Du, Xingjian and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo and Plumbley, Mark D.},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing (TASLP)},
  volume  = {32},
  pages   = {4362--4374},
  year    = {2024},
  url     = {https://arxiv.org/abs/2305.07447}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2305.07447](https://arxiv.org/abs/2305.07447)
- **官方开源代码与预训练模型**：[https://github.com/bytedance/uss](https://github.com/bytedance/uss)
