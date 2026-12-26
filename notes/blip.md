---
title: "BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation"
slug: blip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/blip/paper.md
venue: ICML
year: 2022
era: classic
num: 127
generated_at: 2026-06-25
---

# BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation

## 核心贡献（TL;DR）

BLIP 同时从**模型架构**与**网页脏数据治理**两头破局：一方面设计了统一理解与生成的 **MED（多模态编码器-解码器混合体）**，通过“除自注意力层外全共享参数”让同一套权重兼任单模态检索、跨模态精排与自回归文本生成；另一方面提出 **CapFilt（Captioning and Filtering）自举清洗引擎**，用预训练模型自身派生出解耦的“配文生成器”与“噪声过滤器”，把上亿张嘈杂网图重写并提纯后再从头训练新模型。

- **一套权重三种身份（MED）**：视觉 ViT 每步仅前向 1 次，文本端切换双向/因果掩码与交叉注意力开关跑 3 次，同时优化 **ITC（全局对比）+ ITM（难负例图文匹配）+ LM（自回归生成）**，总参数从不共享的 361M 降至 **252M** 且精度反升（论文 Table 3）。
- **模型自产自校的数据自举（CapFilt）**：验证了合成配文时**核采样（Nucleus Sampling, $p=0.9$）的多样性显著优于束搜索（Beam Search）的确定性安全套话**（Table 2），且 Captioner 与 Filter 必须独立微调以打破确认偏见（Table 4）。
- **跨检索、描述、问答全线领先**：仅用 14M/129M 数据即超越依赖 1.8B 数据的 SimVLM 与 ALIGN；零样本迁移至 MSRVTT 视频检索达到 **43.3% R@1**，大幅超越当时所有有监督微调视频模型（+12.4%）。

---

## 场景与核心痛点

2021–2022 年的视觉-语言预训练（VLP）在走向通用底座时卡在两处结构性断层：

1. **架构偏科——“能快搜的不会写，能写字的搜不动”**：
   - 以 [CLIP](/papers/clip/) 和 ALIGN 为代表的双塔编码器没有交叉注意力与因果解码器，只能做余弦相似度检索与闭集分类，无法直接完成图像描述（Image Captioning）或开放式视觉问答（Open-ended VQA）。
   - 以 SimVLM 为代表的单一 Encoder-Decoder 架构虽能自回归生成文本，但图像与文本从底层就绑定在一起，做跨模态检索时无法离线预存单侧向量，每次查询都得对全库候选跑 $N \times M$ 次跨模态前向传播，在线部署成本不可接受。
2. **网络爬取图文对存在严重语义噪声**：百万级人工精标数据集（COCO + Visual Genome 共约 21 万张图）远远喂不饱大模型，各团队被迫转向千万至十亿级网页 `图像 + alt-text`（CC3M、CC12M、LAION）。然而大量网页配文只是拍摄日期、商品名、无关心情（例如山水照配文 `"taken near my friend's house"`）。此前主流做法要么靠粗糙的启发式字符串过滤，要么像 ALIGN 那样硬堆 18 亿对赌“大数据平均掉噪声”，始终没有把预训练模型自身的图文理解与生成能力反过来用于改造训练语料。

---

## 方法拆解

### 1. MED 统一架构：参数共享边界与单步三路前向

![BLIP 的 MED（多模态编码器-解码器混合体）架构：图像过一次 ViT，文本网络共享除自注意力外的参数，切换三种模式联合优化 ITC、ITM 与 LM 损失](../papers/blip/images/img_002.jpg)

MED 由一个视觉 Transformer（`ViT-B/16` 86M 或 `ViT-L/16` 307M，从 ImageNet 预训练初始化）和一个 12 层文本 Transformer（从 `BERT-base` 110M 初始化，隐藏维 $d = 768$）组成。

设输入图像 $I \in \mathbb{R}^{3 \times 224 \times 224}$ 切成 $14 \times 14 = 196$ 个 $16 \times 16$ 像素块，拼上 `[CLS]` 后过一次 ViT 得到视觉序列 $\mathbf{V} = [\mathbf{v} _ {\text{cls}}, \mathbf{v} _ {1}, \dots, \mathbf{v} _ {196}] \in \mathbb{R}^{197 \times d _ v}$（微调阶段分辨率升至 $384 \times 384$，视觉序列变为 $24 \times 24 + 1 = 577$ 个 token）。在同一个训练 step 内，昂贵的 ViT **只跑 1 次前向**，轻量文本网络通过切换组件与注意力掩码跑 **3 次前向**：

| 文本工作模式 | 首部起始符 | Self-Attention 类型 | Cross-Attention（读 $\mathbf{V}$） | 对应损失与职责 |
| :--- | :---: | :---: | :---: | :--- |
| **1. Unimodal Encoder** | `[CLS]` | 双向 SA（与模式 2 共享） | **跳过不用** | **ITC**：纯文本独立编码，保住双塔高速离线检索 |
| **2. Image-grounded Text Encoder** | `[Encode]` | 双向 SA（与模式 1 共享） | **启用**（$\mathbf{Q}$ 为文本，$\mathbf{K},\mathbf{V}$ 为图像块） | **ITM**：逐层跨模态融合，二分类精判图文是否真匹配 |
| **3. Image-grounded Text Decoder** | `[Decode]` | **独立因果 SA**（下三角掩码） | **启用**（与模式 2 共享 CA 参数） | **LM**：只看上文与图像块，自回归逐词生成配文 |

**为什么“除 Self-Attention 外全部共享”是最优切分？**
词嵌入层（把词映射为向量）、Cross-Attention 层（从视觉序列 $\mathbf{V}$ 按需抽取图像区域特征）以及 FFN 层（逐位置非线性特征变换）在“理解”与“生成”中功能完全同构，共享它们既能省掉近 1.1 亿参数（总参从完全不共享的 **361M** 降至 **252M**），又能让生成梯度与判别梯度互哺；唯独 Self-Attention 在编码器中要求每个词双向看全句上下文，而在解码器中必须严格屏蔽未来词（Causal Mask），强行共享同一组 $\mathbf{W} _ {Q}, \mathbf{W} _ {K}, \mathbf{W} _ {V}$ 会引发严重的注意力分布冲突（论文 Table 3 实测全共享降至 224M 时各项指标全线下滑）。

### 2. 三大预训练目标函数：$\mathcal{L} _ {\text{ITC}} + \mathcal{L} _ {\text{ITM}} + \mathcal{L} _ {\text{LM}}$

#### （1）带软标签动量蒸馏的图文对比损失 $\mathcal{L} _ {\text{ITC}}$

沿用同团队前作 ALBEF：设单模态图像 `[CLS]` 投影归一化向量为 $\mathbf{u} _ {i} \in \mathbb{R}^{256}$，单模态文本 `[CLS]` 投影归一化向量为 $\mathbf{t} _ {j} \in \mathbb{R}^{256}$；同时维护一套按指数移动平均（EMA）更新的动量编码器产生特征 $\mathbf{u}' _ {k}, \mathbf{t}' _ {k}$。批内图像 $I _ i$ 对候选文本的预测分布为：

$$p^{\text{i2t}} _ {m}(I _ i) = \frac{\exp(\mathbf{u} _ {i}^{\top} \mathbf{t}' _ {m} / \tau)}{\sum _ {k=1}^{M} \exp(\mathbf{u} _ {i}^{\top} \mathbf{t}' _ {k} / \tau)}$$

由于网页批次中非对角线样本也可能语义相关（例如两张不同猫图配文都是 `"a cute cat"`），直接用 one-hot 硬标签 $\mathbf{y} ^{\text{i2t}}(I _ i)$ 会错误惩罚伪负例。BLIP 用动量编码器自身的输出分布构造软目标 $\mathbf{q} ^{\text{i2t}}(I _ i)$，与硬标签按权重 $(1 - \alpha)$ 和 $\alpha$ 混合求交叉熵 $H(\cdot, \cdot)$（文→图方向对称定义）：

$$\mathcal{L} _ {\text{ITC}} = \frac{1}{2} \mathbb{E} _ {(I, T) \sim \mathcal{D}} \Big[ (1 - \alpha) \big( H(\mathbf{y} ^{\text{i2t}}, \mathbf{p} ^{\text{i2t}}) + H(\mathbf{y} ^{\text{t2i}}, \mathbf{p} ^{\text{t2i}}) \big) + \alpha \big( \text{KL}(\mathbf{q} ^{\text{i2t}} \parallel \mathbf{p} ^{\text{i2t}}) + \text{KL}(\mathbf{q} ^{\text{t2i}} \parallel \mathbf{p} ^{\text{t2i}}) \big) \Big]$$

#### （2）基于批内难负例挖掘的图文匹配损失 $\mathcal{L} _ {\text{ITM}}$

将图像块序列 $\mathbf{V}$ 与文本序列送入模式 2（Image-grounded Text Encoder），取首部 `[Encode]` 位置经 12 层交叉注意力融合后的隐藏向量 $\mathbf{h} _ {\text{enc}}(I, T) \in \mathbb{R}^{768}$，过一个二分类线性头 $\text{FC} _ {\text{itm}}$ 输出匹配概率 $p^{\text{itm}}(I, T) \in [0, 1]$。

为了不把算力浪费在一眼就能看穿的简单负样本上，对每张图 $I _ i$，**直接按刚才 ITC 算出的非对角线对比相似度分布 $p^{\text{i2t}} _ {j \neq i}(I _ i)$ 按概率采样一条最容易混淆的难负例文本 $T^{\text{neg}} _ {i}$**（同理为文本 $T _ i$ 采样最像的难负例图像 $I^{\text{neg}} _ {i}$），在三元组集上最小化二元交叉熵：

$$\mathcal{L} _ {\text{ITM}} = \mathbb{E} _ {(I, T) \sim \mathcal{D} _ {\text{pos} \cup \text{hard-neg}}} \Big[ -y _ {\text{itm}} \log p^{\text{itm}}(I, T) - (1 - y _ {\text{itm}}) \log \big(1 - p^{\text{itm}}(I, T)\big) \Big], \quad y _ {\text{itm}} \in \lbrace 0, 1 \rbrace$$

#### （3）带标签平滑的自回归语言建模损失 $\mathcal{L} _ {\text{LM}}$

区别于早期 VLP 常用的掩码完形填空（MLM），模式 3 直接训练以图像 $\mathbf{V}$ 为条件的自回归生成能力（配 $\epsilon = 0.1$ 的标签平滑）：

$$\mathcal{L} _ {\text{LM}} = -\sum _ {\ell=1}^{L} \log P _ {\theta}\big( w _ {\ell} \mid w _ {<\ell}, \mathbf{V} \big)$$

单步联合优化总目标即为三项直接相加：$\mathcal{L} _ {\text{BLIP}} = \mathcal{L} _ {\text{ITC}} + \mathcal{L} _ {\text{ITM}} + \mathcal{L} _ {\text{LM}}$。

### 3. CapFilt 数据自举流水线与下游任务重组

![BLIP 的 CapFilt 自举数据清洗流水线：从预训练 MED 分别微调出解耦的 Captioner（生成合成描述 T_s）与 Filter（滤除原始网图文本 T_w 和合成文本 T_s 中的失配噪声）](../papers/blip/images/img_009.jpg)

给定少量人工精标图文集 $\lbrace (I _ h, T _ h) \rbrace$（COCO + VG）和海量嘈杂网图集 $\lbrace (I _ w, T _ w) \rbrace$，CapFilt 分四步闭环执行：

1. **各自独立微调两个专家分身（严禁共享权重）**：从第一轮混合预训练好的 MED 出发，把 `Image-grounded Text Decoder` 在人工集 COCO 上用 $\mathcal{L} _ {\text{LM}}$ 单独微调为 **Captioner**；把 `Image-grounded Text Encoder` 在 COCO 上用 $\mathcal{L} _ {\text{ITC}} + \mathcal{L} _ {\text{ITM}}$ 单独微调为 **Filter**。
2. **核采样（Nucleus Sampling）重写网图描述**：Captioner 对每张网图 $I _ w$ 按累计概率阈值 $p = 0.9$ 的核采样生成 1 条合成描述 $T _ s$。
3. **双路对称质检过滤**：Filter 的 ITM 二分类头同时审查原始网图对 $(I _ w, T _ w)$ 和合成对 $(I _ w, T _ s)$，凡是被判为“不匹配”（$p^{\text{itm}} < 0.5$）的图文对一律剔除。
4. **合并干净语料并从头重训（Train from Scratch）**：将保留下来的干净网页对、干净合成对与未经删减的人工精标对合并为新数据集 $\mathcal{D}'$，**随机初始化（视觉塔回退至 ImageNet 初始权重、文本塔回退至 BERT 初始权重）从头预训练全新的 MED**。

#### 最小可跟算例：核采样 vs 束搜索 + 14M 数据集自举前后的真实账本

- **核采样（$p=0.9$）为何信息增益更高？** 假设面对一张“停在生锈铁栏杆上的小黄鸟”网图，解码器在预测名词修饰位时的下一词概率分布为：$\lbrace \text{"bird"}: 0.45, \text{"animal"}: 0.25, \text{"sparrow"}: 0.14, \text{"finch"}: 0.08, \text{"plane"}: 0.08 \rbrace$。
  - **Beam Search（确定性贪心）** 永远挑最大概率的高频安全词，生成千篇一律的 `"a bird on a fence"`（虽然错误率仅 19%，但与网页常见短词高度同质，信息熵低）；
  - **Nucleus Sampling（$p = 0.9$）** 按概率降序累加：$0.45 + 0.25 + 0.14 = 0.84 < 0.9$，再纳入 `"finch"` 达 $0.92 \ge 0.9$，把尾部的荒谬错词 `"plane"` 截掉后，在前 4 个词中按归一化概率采样，有机会产出 `"a small yellow finch perched on a rusty fence"` 等丰富细粒度句式。即便偶尔采歪（总噪声率升至 25%），下游解耦的 Filter 也会把翻车样本兜底筛除！
- **14M 设定下的自举样本量核算**：
  - 清洗前：人工金标（COCO + VG）约 **1.34M 条文本**（全保留）+ 网页图（CC3M + CC12M + SBU）约 **12.8M–13.8M 张图 / 原始文本 $T _ w$**；
  - 清洗后：Captioner 为每张网图新增 1 条 $T _ s$；解耦 Filter 在原始 $T _ w$ 与合成 $T _ s$ 中各筛掉约 $25\\%$ 的失配噪声（若让 Captioner 与 Filter 共享参数，由于确认偏见，Filter 只舍得筛掉 **8%** 的脏句子，见 Table 4），最终合并得到约 **21M–22M 条高信噪比图文对**，每张网图平均拥有约 $1.5$ 条互补的高质量描述。

预训练完成后，MED 可零摩擦重组适配各类下游任务：
- **检索**：先用单模态编码器算余弦内积离线粗筛 Top-$k$（COCO 取 $k=256$，Flickr30K 取 $k=128$），再仅对这 $k$ 个候选跑 ITM 交叉注意力精排，兼顾毫秒级延迟与单塔级精度；
- **开放式 VQA 与双图推理 NLVR²**：VQA 不再做成 3128 分类头，而是重排为 `图像 → Question Encoder → Answer Decoder` 直接自回归生成答案文本；NLVR² 则在每个文本块内并联两条共享初始化的 Cross-Attention 分别读取两幅图（前 6 层均值池化，后 6 层拼接投影）。

![BLIP 在下游 VQA 任务上的重排结构：图像经 ViT 注入 Question Encoder 编码多模态问题表征，再送入 Answer Decoder 开放式自回归生成答案](../papers/blip/images/img_013.jpg)

![BLIP 在双图推理任务 NLVR2 上的扩展结构：每个 Transformer 块内并列两条共享初始化的 Cross-Attention 支路分别读取两张输入图并通过 Merge 层融合](../papers/blip/images/img_014.jpg)

---

## 关键实验与消融

预训练在 32 张 GPU（2×16 卡节点）上运行 20 个 epoch，预训练分辨率 $224 \times 224$，下游微调分辨率 $384 \times 384$。

### 1. CapFilt 核心设计四组控制变量消融（论文 Table 1, 2, 3, 4, 13，14M 数据 + ViT-B/16）

| 消融维度与实验设定 | COCO 检索 TR@1 / IR@1 (微调) | COCO Caption CIDEr (微调) | VQAv2 test-dev | 关键机制结论 |
| :--- | :---: | :---: | :---: | :--- |
| 无 CapFilt（原始 14M 脏数据直训） | 78.4% / 60.7% | 127.8 | 77.04% | 基线对照 |
| 仅用 Captioner（不筛除噪声） | 79.7% / 62.0% | 128.9 | 77.34% | 合成新描述补充细粒度语义 |
| 仅用 Filter（不生成新描述） | 79.1% / 61.5% | 128.2 | 77.24% | 剔除脏 alt-text 减少梯度误导 |
| **Captioner + Filter（Nucleus $p=0.9$，解耦）** | **80.6% / 63.1%** | **129.7** | **77.54%** | **增多样性与降噪正向叠加** |
| 改用 `ViT-L` 大教师做 CapFilt 喂给 `ViT-B` | **81.4% / 63.8%** | **130.9** | **77.63%** | 强清洗器可向小模型蒸馏数据质量 |
| 解码换为 Beam Search（过滤率 19% vs 25%） | 79.6% / 61.9% | 128.6 | 77.32% | 确定性高频套话不如多样性核采样（Table 2） |
| Captioner 与 Filter 共享参数（过滤率跌至 8%） | 79.8% / 62.2% | 128.5 | 77.28% | 同源确认偏见放过自家幻觉（Table 4） |
| 架构全共享（含 SA，224M） vs 全不共享（361M） | 77.3% vs 78.3% (TR@1) | 126.5 vs 127.7 | — | **仅拆开 SA（252M，TR@1 78.4%）兼顾省参与精度（Table 3）** |

此外，Table 12 验证了简单把原始文本复制两遍凑齐相同训练步数毫无增益（证明提升确由清洗质量而非训练更久带来）；Table 13 证实拿清洗后的 $\mathcal{D}'$ **在旧模型上继续微调反而不如从头重训**，因为旧模型早期在脏数据上形成的次优局部极小值难以被后续干净数据彻底抹除。

### 2. 全量主榜单与零样本视频迁移（论文 Table 5, 7, 8, 10）

| 模型 | 预训练图像数 | COCO TR@1 / IR@1 | COCO Caption CIDEr | NoCaps val CIDEr | VQAv2 test-dev | MSRVTT 零样本视频检索 R@1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ALBEF (前作) | 14M | 77.6% / 60.7% | — | — | 75.84% | — |
| SimVLM-base / huge | **1.8B** | — | 143.3 (huge) | 112.2 (huge) | 80.03% (huge) | — |
| **BLIP (ViT-B/16)** | **14M** | **80.6% / 63.1%** | **129.7** | **105.1** | **77.54%** | — |
| **BLIP (ViT-B/16, CapFilt-L)** | **129M** | **81.9% / 64.3%** | **133.3** | **109.6** | **78.24%** | — |
| **BLIP (ViT-L/16)** | **129M** | **82.4% / 65.1%** | **136.7** | **113.2** | **78.25%** | **43.3%**（超微调 SOTA +12.4%） |

---

## 失效边界与工程代价

1. **110M 文本底座缺乏世界知识与复杂指令推理能力**：BLIP 的文本端仅是 `BERT-base` 规模（~110M 参数），既没有千亿 token 纯文本预训练积累的物理常识，也不具备零样本上下文少样本学习（In-Context Learning）与多步逻辑规划能力。面对具身任务 `"桌上的饮料洒了，我该去拿图里的哪样工具？"`，BLIP 只能描述画面有什么，做不出因果工具推理——这直接推动同团队半年后推出冻结十亿/百亿级大语言模型的 [BLIP-2](/papers/blip-2/)。
2. **帧拼接式视频理解完全缺失时序先后与运动动力学建模**：BLIP 在 MSRVTT 上拿 43.3% 零样本 R@1 的做法极其粗暴——均匀抽 $n=8$（检索）或 $n=16$（视频问答）帧过 ViT，把 $16 \times 577 = 9232$ 个空间 patch 直接拼成一条超长无序集合喂入 Cross-Attention，**既无帧间时间位置编码，也无时序运动注意力**。在机械臂操作或自动驾驶中，这种无序帧集合完全分不清**“把抽屉拉开”与“把抽屉推上”**（两段视频包含完全相同的静态帧集合，仅时间顺序相反），且 $9232$ 个视觉 key 会造成严重的交叉注意力显存开销。
3. **CapFilt 受限于种子精标集的领域先验**：Captioner 与 Filter 的审美上限完全由微调它们的 COCO 数据集（日常消费级自然照片、常见 80 类生活物体、20 词以内简短句式）决定。直接迁移到机器人腕部近景深度相机、工业零件瑕疵、手术内窥镜或密集排版文档（OCR）时，未经该领域人工种子微调的 Captioner 会退化为输出笼统泛化词，Filter 也容易误杀包含专业术语的真实有效标注。

---

## 技术谱系与导读关联

- **承上（直接演进链）**：`[CLIP](clip.md)（双塔 ITC 对比）` $\to$ `ALBEF（同团队 2021：ITC 先对齐 + Cross-Attention ITM 融合 + 动量软标签蒸馏）` $\to$ **`BLIP（补齐因果 LM 解码支路组成 MED + CapFilt 数据自举闭环）`**。
- **启下（两条重大分支）**：
  - **架构线**：演化为 [BLIP-2](/papers/blip-2/)——保留完全相同的 `ITC + ITM + ITG(LM)` 三任务掩码切换机制，但将其浓缩进 188M 的轻量桥接器 **Q-Former**，一头接冻结 [EVA-CLIP](/papers/eva-clip/)，另一头接冻结百亿级 LLM，彻底补上语言推理短板。
  - **数据合成引擎线**：CapFilt 开启了多模态“用强模型重标清洗网页脏数据（Recaptioning）”的工业范式——不仅 BLIP-2 直接用 `BLIP-large` 给 1.15 亿张 LAION 图合成配文，后续 LLaVA-NeXT / ShareGPT4V / [Florence-2](/papers/florence-2/)（FLD-5B 自动标注迭代引擎）全都沿用了这一数据自举思想。
- **导读位置**：对应本站导读 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](../guide/ch09-blip2-llava.md)** 的前奏枢纽，完成了从 **[Ch08 CLIP](../guide/ch08-clip.md)** 纯判别检索向生成式视觉语言模型的过渡。

---

## 原文信息

- **论文标题**：BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- **作者**：Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi（Salesforce Research）
- **发表会议**：ICML 2022
- **论文与代码**：[arXiv:2201.12086](https://arxiv.org/abs/2201.12086) · [github.com/salesforce/BLIP](https://github.com/salesforce/BLIP) · 本地全文快照 `papers/blip/paper.md`

```bibtex
@inproceedings{li2022blip,
  title     = {{BLIP}: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation},
  author    = {Li, Junnan and Li, Dongxu and Xiong, Caiming and Hoi, Steven},
  booktitle = {International Conference on Machine Learning (ICML)},
  pages     = {12888--12900},
  year      = {2022},
  organization = {PMLR}
}
```
