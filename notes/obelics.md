---
title: "OBELICS"
slug: obelics
topic: multimodal
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2306.16527"
venue: NeurIPS
year: 2023
era: classic
num: 134
generated_at: 2026-07-01
---

# OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents

## 一句话总结（TL;DR）

HuggingFace 提出的 **OBELICS** 从 Common Crawl 的 $25$ 个历史快照（$412$ 亿原始网页）中通过 **HTML DOM 树原生阅读顺序保留、节点/段落/文档三级质量清洗、创作者 Opt-out 合规剔除与四级去重**，构建并开源了包含 **1.41 亿篇交错图文网页、3.53 亿张图像（84.3% 唯一率）与 1150 亿文本词元**的预训练语料；在其上训练的开源模型 **IDEFICS-80B** 在 4-shot VQAv2（**63.6%–63.8%**）与 COCO 字幕（**106.5–110.3 CIDEr**）上正面追平闭源标杆 [Flamingo](/papers/flamingo/)-80B。

---

## 场景与核心痛点

当机器人阅读一份带配图的宜家组装说明书、或视觉语言模型（VLM）接收连续几轮“示例图 1 + 回答 1 → 示例图 2 + 回答 2 → 测试图 3”做少样本上下文学习（In-Context Learning）时，模型依赖的不是单张图和一句话的孤立对应，而是**跨越多个段落与多张图片之间的指代消解、因果时序与版面叙事顺序**。

在 OBELICS 开源之前，社区在多模态预训练语料上卡在严重的“结构失真与闭源垄断”里：

1. **孤立图文对语料撕碎了页面上下文（LAION-5B / COYO）**：爬虫直接把网页里的 `<img>` 标签和它的 `alt` 属性文本抠出来配成短对，把整篇网页正文全部扔掉。`alt` 文本往往只是几个破碎的 SEO 关键词（见下方原论文图 1 左侧，两张不同比赛画面的 `alt` 全是同一句 `"Tottenham vs Chelsea Live Streaming"`），不仅语法残缺，更彻底抹杀了多图之间的对比与长文背景推理监督。
2. **最强交错网页语料完全闭源（[Flamingo](/papers/flamingo/) M3W / KOSMOS-1）**：DeepMind 的 Flamingo 靠 $4300$ 万篇交错图文网页（M3W，$1.85$ 亿张图）拿下了惊人的少样本多图推理能力，但采集清洗规则与数据全盘闭源，学术界与开源界无从复现。
3. **事后硬贴图的伪交错语料破坏原生顺序且广告泛滥（MMC4）**：开源先驱 MMC4 从纯文本语料 C4 出发，事后用 CLIP 相似度做二分图匹配把网页图片“硬贴”回段落旁边。这种做法既丢失了网页作者排版的真实阅读顺序，又未限制单页图片上限，导致全库 $5.85$ 亿张图里**仅有 $60.6\%$ 是唯一图像**（近四成是反复出现的网站图标、通栏广告和轮播垃圾图）。

![OBELICS 原论文标题页方尖碑题头徽标](../papers/obelics/images/img_000.jpg)

![OBELICS 与 IDEFICS 项目开源吉祥物徽标（致敬法国漫画 Obélix 与小狗 Idéfix）](../papers/obelics/images/img_001.jpg)

![Figure 1：孤立图文对（左）与 OBELICS 交错多模态文档（右）的本质差异——孤立 alt 文本把两张图都标成无营养的直播标题，而保留 DOM 原生顺序的多模态文档完整记录了开球时间、54 场历史交锋战绩与近 5 场胜负上下文](../papers/obelics/images/img_002.jpg)

---

## 方法拆解

### 1. 从 412 亿原始网页到 1.41 亿篇交错文档的六级清洗漏斗

OBELICS 的核心工程贡献是一套全参数公开、可审计的**原生 DOM 树保序抽取与多粒度级联过滤管线**，覆盖 Common Crawl 自 2020 年 2 月至 2023 年 2 月的 **25 个快照（dumps）**。

```text
Common Crawl 25 个快照原始提取 [412 亿篇网页]
   │
   ├─► Step 1 文本前置卫生：FastText 英语筛除(-63.6%) + MinHash 文档去重 + Gopher 重复率 + LR 质量分类器
   │          ▼ (提前砍掉 97.3% 垃圾页，避免白白耗费带宽去下载必删网页上的数十亿张废图！)
   │   [11 亿篇高质量英文 HTML]
   │
   ├─► Step 2 DOM 树外科瘦身：剔除 <script>/<style>/<nav>/<aside> 广告导航子树，解包小图标外层标签 (<10% 原体积)
   │
   ├─► Step 3 深度优先保序序列化 + 异步下图：36 亿图片 URL ──► 成功下载 20 亿张 (55% 成功率)
   │          ▼ 生成原生线性序列 D = [text_1, img_1, text_2, img_2, ...]
   │
   ├─► Step 4 三粒度级联过滤：节点级(分辨率/长宽比/logo URL) + 段落级(5-gram KenLM 困惑度) + 文档级(1 ≤ 图数 ≤ 30)
   │          ▼
   │   [3.65 亿篇文档 / 14 亿张图]
   │
   └─► Step 5 伦理合规与四级去重：Spawning API 创作者拒训剔除 + NSFW 整页剔除 + URL>10次高频图剔除 + 同域段落去重(-15%)
              ▼
       OBELICS 终版开源集：[1.41 亿篇文档 | 3.53 亿张图 (2.98 亿唯一, 84.3%) | 1150 亿文本 Token]
```

每一步的关键机制与阈值设计如下（据原论文 §3.1–§3.5）：

1. **文本卫生前置（Step 1）**：在触碰任何图片链接之前，先用 FastText 语言分类器滤除全部非英语网页（直接砍掉 $63.6\%$），再用 **MinHash + LSH** 做近似重复网页去重、沿用 MassiveText/Gopher 启发式规则剔除刷词页面，最后训练一个以 Wikipedia / OpenWebText 为正例、Common Crawl 随机页为负例的逻辑回归质量打分器，把 $412$ 亿原始网页压到 $11$ 亿篇。前置过滤省下了数十亿次无效 HTTP 图片请求。
2. **HTML DOM 树保序简化（Step 2 & Step 3）**：浏览器将 HTML 解析为 DOM 树，**深度优先遍历（DFS）的叶子访问顺序严格等于人类从上往下阅读“正文段—配图—正文段”的视觉顺序**。管线不转纯文本，而是人工逐标签审计数百个网页后定制树剪枝规则：整棵删掉 `<script>`、`<style>`、`<nav>`、侧边栏与分享按钮模板；将连续 `<br>` 折叠为段落分隔符；保留 `<p>`、标题、列表与正文 `<img>`，把 HTML 文件体积压缩到不足原大小的 **$1 / 10$**。随后按 DFS 顺序吐出交错槽位 `[text_1, img_1, text_2, ...]`，并发起异步下载（$36$ 亿个 `<img>` 链接成功拉回约 $20$ 亿张有效图片，其余 $45\%$ 因 404 死链或防盗链跳过）。
3. **节点—段落—文档三级级联过滤（Step 4）**：
   - **图像节点级**：剔除边长过小（网页装饰像素点/表情图标）、极端细长横幅长宽比（通栏 Banner 广告）以及 URL 命中 `logo`、`icon`、`avatar` 黑名单子串的节点。
   - **文本段落级**：计算停用词占比、标点异常率、常见词比例，并用 Wikipedia 语料训练的 **5-gram KenLM 语言模型**给每个自然段算困惑度（Perplexity），精准切掉乱码表、价格堆砌与 SEO 关键词垃圾段（只删坏段落而不误杀整篇好文章），使留存文本困惑度分布贴合高质量语料 The Pile。
   - **整篇文档级**：丢弃没有任何图片存活的纯文本页，并**硬性规定单文档图片上限 $\le 30$ 张**。这一刀直接砍掉了相册垃圾站与商品刷屏页，使最终语料每篇文档中位数为 **1 张主图 + 677 个文本 token**。
4. **合规清洗与四级精细去重（Step 5）**：接入 **Spawning API** 批量剔除创作者已登记拒绝 AI 训练（Opt-out）的图像；运行视觉 NSFW 分类器，一旦检出单张色情图即整篇文档连坐删除（人工抽检 250 页 NSFW 残留为 $0\%$）。去重分四层执行：（a）全库出现 **$> 10$ 次** 的图片 URL 强制抹除（彻底清剿跨页复读的按钮图标与外链广告，同时保留 $\le 10$ 次的合理新闻配图在不同报道上下文中的多样性）；（b）同 URL 历史簇只留最新快照；（c）文档内图片集合完全一致的镜像站只留一份；（d）**同一域名（Domain）内部**做精确重复段落剔除，直接洗掉了约 **$15\%$** 的网站固定页脚与订阅免责声明。

### 2. 验证模型 IDEFICS 架构与数学度量

为了在严格控制模型架构一致的前提下检验 OBELICS 是否真能替代闭源 M3W，团队按 [Flamingo](/papers/flamingo/) 同构配方搭建了开源模型 **IDEFICS（9B 与 80B）**：

- **冻结双底座**：语言主干采用冻结的 **LLaMA-7B / LLaMA-65B**（隐藏维 $d _ {\text{LLM}} = 4096$ 或 $8192$），视觉主干采用冻结的 **OpenCLIP ViT-H/14**（输出空间补丁序列 $V \in \mathbb{R} ^ {256 \times 1280}$）。
- **可训跨模态桥接（总计新增至 9B / 80B 规模）**：首先用 **Perceiver Resampler** 将每张图的 $256$ 个补丁通过 $K = 64$ 个可学习潜查询（Latent Queries，$\mathbf{Q} _ {\text{lat}} \in \mathbb{R} ^ {64 \times d}$）压缩为定长视觉前缀 $\mathbf{Z} _ {m} \in \mathbb{R} ^ {64 \times d}$；随后在冻结 LLaMA 每隔若干层之间插入**门控交叉注意力层（Gated Cross-Attention Dense）**，并限定当前位置的文本隐藏态 $\mathbf{h} _ {t}$ **只能交叉关注文档中紧邻其前方的那张图片特征** $\mathbf{Z} _ {\phi(t)}$（通过掩码防止后图提前泄密）：

$$\mathbf{h} _ {t} ^ {\prime} = \mathbf{h} _ {t} + \tanh(\alpha _ {\text{xattn}}) \cdot \text{CrossAttn}\left( Q = \mathbf{h} _ {t}, \; K, V = \mathbf{Z} _ {\phi(t)} \right)$$

其中可学习门控标量 $\alpha _ {\text{xattn}}$ 初始化为 $0$（$\tanh(0) = 0$），保证训练第 0 步时模型输出与原版 LLaMA 逐字完全一致，随后平滑长出视觉条件分支。段落级 KenLM 5-gram 过滤困惑度与交错文档自回归交叉熵损失分别为：

$$\text{PPL}(w _ {1:M}) = \exp \left( - \frac{1}{M} \sum _ {i = 1} ^ {M} \log p _ {\text{KenLM}}(w _ {i} \mid w _ {i - 4 : i - 1}) \right), \quad \mathcal{L} _ {\text{IDEFICS}} = - \sum _ {t = 1} ^ {T} \log p _ {\theta}\left( x _ {t} \mid x _ {< t}, \lbrace \mathbf{Z} _ {m} \rbrace _ {m \le \phi(t)} \right)$$

```text
交错文档序列：[段落1 tokens] ──► (图像1) ──► [段落2 tokens] ──► (图像2) ──► [段落3 tokens]
                   │               │              │               │              │
                   │        OpenCLIP ViT-H        │        OpenCLIP ViT-H        │
                   │               ▼              │               ▼              │
                   │     Perceiver Resampler      │     Perceiver Resampler      │
                   │         Z_1 [64×d]           │         Z_2 [64×d]           │
                   ▼               │              ▼               │              ▼
             [冻结 LLaMA 层] ──► (无图掩码) ──► [门控XATTN只看Z_1] ──────────► [门控XATTN只看Z_2]
```

### 3. 最小手算算例：为什么固定 Token 预算下交错网页能“少吃 10 倍图片”却更强

原论文 Figure 7 展示了一个极其反直觉的消融现象：**控制训练扫过的总文本 Token 预算完全相同时，OBELICS 路线接触到的图片张数比 LAION 图文对路线少了整整一个数量级（约 $1 / 10$），但在多任务 4-shot VQA 综合得分上却全程碾压纯 LAION**。我们用论文公布的真实统计中位数手算一个训练序列（设上下文打包窗口长度 $C = 2048$ 个文本 token）：

1. **打包 LAION 孤立图文对**：网页 `alt` 标题平均长度约 $L _ {\text{pair}} \approx 16$ 个 token。填满一个 $2048$ 长度的训练窗口需要塞入：
   $$N _ {\text{img}} ^ {\text{LAION}} = \frac{2048}{16} = 128 \text{ 张图片}$$
   视觉编码器 OpenCLIP ViT-H 必须对 $128$ 张图做前向提取（算力极重），但每张图只给模型提供了 $16$ 个词的浅层名词标签监督，跨图之间全靠 `<eos>` 硬切开，毫无逻辑关联——训到后期模型甚至过拟合了短标题句式，导致 VQAv2 分数在训练中后段不升反降！
2. **装入 OBELICS 原生交错文档**：OBELICS 单篇文档中位数为 $677$ 个文本 token 配 $1\text{–}2.5$ 张图（全库均值 $\frac{353\text{M}}{141\text{M}} \approx 2.50$ 张图/篇，平均每张图伴随 $\frac{115\text{B}}{353\text{M}} \approx 325.8$ 个文本 token）。填满同样 $2048$ 个文本 token 窗口，仅包含约 $3$ 篇文档、合计：
   $$N _ {\text{img}} ^ {\text{OBELICS}} = \frac{2048}{325.8} \approx 6.3 \text{ 张图片（不到 LAION 的 } \frac{1}{20} \text{，混入多图页后约 } \frac{1}{10}\text{）}$$
   每张图不仅省下了 $90\%+$ 的 ViT 视觉编码开销，而且紧跟着数百词的完整事件叙述、跨段指代与多图对比，直接把冻结 LLaMA 原本擅长长文因果推理的回路激活并嫁接到了视觉特征上。当把 **OBELICS + LAION 按比例混合**训练时（$16.6\text{B}$ token 处），9B 模型综合 4-shot 得分冲上 **~0.59**（纯 LAION 仅在 **~0.48** 震荡）。

---

## 关键实验与消融

所有实验数据核对自 NeurIPS 2023 原论文（arXiv:2306.16527）§4 统计表、Figure 7 与评测主表（Table 1 / OpenReview Table 2）。

### 1. 网页级交错图文数据集横向对比

| 数据集 | 开源状态 | 文档总数 | 图像总数 | 唯一图像占比 | 文本 Token 总数 | 图文顺序抽取机制 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| M3W (Flamingo) | 闭源 ✗ | 43M | 185M | 未公开 | 未公开 | 闭源 DOM 网页抽取 |
| KOSMOS-1 Web | 闭源 ✗ | 71M | — | 未公开 | — | 闭源网页抽取 |
| MMC4 | 开源 ✓ | 103M | 585M | 60.6% | 43B | 纯文本 C4 + 事后 CLIP 二分图贴图 |
| **OBELICS** | **开源 ✓** | **141M** | **353M** (298M unique) | **84.3%** | **115B** | **原生简化 DOM 深度优先顺序 + ≤30 图封顶** |

在 **同架构 9B 模型、同为约 32M 训练图像** 的严格受控对比下，使用 OBELICS 混训的模型在 4-shot COCO 字幕上拿到 **83.1 CIDEr**（大幅击败基于 MMC4 训练的 OpenFlamingo-9B 的 **74.3 CIDEr**，**+8.8 点**），在 4-shot VQAv2 上拿到 **52.3%**（击败 OpenFlamingo-9B 的 **44.0%**，**+8.3 个百分点**），直接证实原生 DOM 顺序与高频垃圾图清洗的决定性收益。

### 2. IDEFICS-80B 与闭源 Flamingo-80B 少样本上下文评测对比

| 模型 | 评测基准与指标 | 0-shot | 4-shot | 8-shot | 16-shot / 32-shot |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Flamingo-80B (闭源 M3W) | VQAv2 (test-dev Acc %) | 56.3 | 63.1 | **65.6** | **66.8 / 67.6** |
| **IDEFICS-80B (开源 OBELICS 混训)** | VQAv2 (test-dev Acc %) | **60.0** | **63.6** (初版表 63.8) | 64.8 (初版表 64.7) | 65.4 / 65.9 |
| Flamingo-80B (闭源 M3W) | COCO Caption (test CIDEr) | 84.3 | 103.2 | 108.8 | 110.5 / 113.8 |
| **IDEFICS-80B (开源 OBELICS 混训)** | COCO Caption (test CIDEr) | **91.8** | **110.3** (初版表 106.5) | **114.3** (初版表 112.0) | **116.6 / 116.6** |
| Flamingo-80B (闭源 M3W) | OKVQA (val Acc %) | **50.6** | **57.4** | **57.5** | **57.8 / 57.8** |
| **IDEFICS-80B (开源 OBELICS 混训)** | OKVQA (val Acc %) | 45.2 | 52.4 (初版表 54.1) | 55.1 (初版表 56.3) | 56.8 / **57.8** |
| Flamingo-80B / **IDEFICS-80B** | TextVQA (4-shot) / HatefulMemes (4-shot AUC) | — | **36.5** vs 34.6 / **68.6** vs 59.1 | **37.3** vs 35.4 / **70.0** vs 59.5 | — |

*注：arXiv v1 Table 1 与 NeurIPS 终版 Table 2 因 80B checkpoint 续训完成度存在微幅更新，无论哪一版均证明开源语料在 0/4/8-shot VQAv2 与 COCO 上已完全追平甚至反超闭源 Flamingo-80B（且 Flamingo-80B 额外使用了多模板 Prompt Ensembling）。*

---

## 失效边界与工程代价

1. **纯英语硬筛选导致多语言视觉接地空白**：Step 1 用 FastText 砍掉了全部非英文网页（占原始集 $63.6\%$），导致中文、日文、阿拉伯文等本土场景招牌、文化实体与多语图文推理在 OBELICS 中完全缺席。
2. **$45\%$ 历史图片链接腐烂（Link Rot）造成图文断档**：由于 Common Crawl 快照横跨 2020–2023 年，$36$ 亿个 `<img>` URL 中有 $16$ 亿个在抓取时已 404 失效或被服务器拒绝。这些原网页里写着“正如下图所示……”但图没下下来的槽位只能跳过或退化留 `alt`，在部分文档中留下了轻微的指代悬空（人工质检 250 页仍有约 $7\%$ 的垃圾/非英漏网页与 $10\%$ 的弱相关配图）。
3. **新闻站点偏置、人脸隐私与密集 OCR 短板**：高频域名统计显示新闻媒体占比极高，人工抽检中 **46% 的文档包含清晰人脸**、3% 含版权水印（后续在欧美隐私合规地区二次分发需额外做人脸模糊）；同时自然网页正文很少逐字抄写图片里的标语梗图文字，导致在需要精确 OCR + 讽刺分类的 HatefulMemes 上（4-shot AUC 59.1 vs Flamingo 68.6）明显吃亏，工程训练时**必须与 LAION 类高密度图文对及 OCR 数据按比例混训**。
4. **Flamingo 式交叉注意力架构开销过重**：虽然 OBELICS 数据本身极具价值，但论文配套的 IDEFICS-80B 沿用了 Flamingo 门控交叉注意力层，可训参数庞大且在单图指令微调时代不如直接拼接视觉词元的解码器架构简洁——这也是后续团队在 [Idefics2](/papers/idefics-2/) 中保留 OBELICS 语料、但果断砍掉门控交叉注意力改走自回归早期融合的原因。

---

## 技术谱系与导读关联

- **直接对标与上游灵感**：将 [Flamingo](/papers/flamingo/) 闭源的 M3W 彻底透明化、开源化，并把大语言模型语料清洗（MassiveText / Gopher / The Pile 的 MinHash + KenLM 困惑度管线）系统移植到多模态 DOM 树抽取中，正面修正了同期 MMC4 靠 [CLIP](/papers/clip/) 事后贴图的顺序失真。
- **下游模型与具身生态辐射**：
  - 直接哺育了开源多模态基座演进线：IDEFICS $\to$ **[Idefics2](/papers/idefics-2/)** $\to$ SmolVLM，以及多图/视频交错理解模型 **[LLaVA-NeXT-Interleave](/papers/llava-next-interleave/)**；
  - 在具身智能侧，[OpenVLA](/papers/openvla/) 背后的 Prismatic VLM 选型研究曾系统评估过 IDEFICS 路线，而机器人从**带连续插图的网页维修手册、多步烹饪图文教程**以及多帧历史观测对比中学习长程任务规划，底层依赖的正是 OBELICS 所保留的“跨段多图保序上下文”能力。
- **导读定位**：对应导读 [Ch18: 多模态生态](../guide/ch18-multimodal.md) 与 [Ch21: 数据集与评测生态](../guide/ch21-datasets.md)，与 [ImageBind](/papers/imagebind/)（表示层绑定）、[AnyMAL](/papers/anymal/)（大模型指令对齐）共同构成多模态基础模型的“数据—表示—推理”三块拼图。

---

## 原文信息

- **论文标题**：OBELICS: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents
- **作者**：Hugo Laurençon, Lucile Saulnier, Léo Tronchon, Stas Bekman, Amanpreet Singh, Anton Lozhkov, Thomas Wang, Siddharth Karamcheti, Alexander M. Rush, Douwe Kiela, Matthieu Cord, Victor Sanh（HuggingFace 等）
- **发表会议**：NeurIPS 2023 Datasets and Benchmarks Track（arXiv:2306.16527）
- **数据集与代码**：https://huggingface.co/datasets/HuggingFaceM4/OBELICS ｜ https://github.com/huggingface/OBELISC

```bibtex
@inproceedings{laurenccon2023obelics,
  title     = {{OBELICS}: An Open Web-Scale Filtered Dataset of Interleaved Image-Text Documents},
  author    = {Lauren{\c{c}}on, Hugo and Saulnier, Lucile and Tronchon, L{\'e}o and Bekman, Stas and Singh, Amanpreet and Lozhkov, Anton and Wang, Thomas and Karamcheti, Siddharth and Rush, Alexander M. and Kiela, Douwe and Cord, Matthieu and Sanh, Victor},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track},
  year      = {2023},
  url       = {https://arxiv.org/abs/2306.16527}
}
```
