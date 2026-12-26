---
title: "Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks"
slug: florence-2
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2311.06242"
venue: CVPR
year: 2024
era: classic
num: 131
generated_at: 2026-07-01
---

# Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks

## 核心贡献（TL;DR）

Florence-2 证明了**无需为检测、分割、定位、OCR 与图说分别设计专用输出头，也无需堆叠百亿参数大语言模型**：只需通过 `DaViT` 视觉主干 + 标准 `Encoder-Decoder` 序列到序列架构 + 词表中扩充的 **1000 个坐标量化标记（`<loc_0>`–`<loc_999>`）**，配合在 **1.26 亿张图上构建的 54 亿（5.4B）多粒度标注数据集 FLD-5B**，一个仅 **0.23B / 0.77B 参数**的轻量模型就能用同一个自回归交叉熵损失统一吃下整图级、区域级和像素级视觉任务。

- **零任务专属头的纯序列接口**：无论是图像描述、目标检测框、旋转文字四点框（OCR）还是指代分割多边形掩码，全部统一表示为“任务指令文本 → 文本与 `<loc_k>` 坐标混合序列”，彻底砍掉匈牙利匹配、GIoU 框回归与逐像素掩码分类头。
- **FLD-5B 自动标注与迭代精炼数据引擎**：在 **126M（1.26 亿）张图像**上用专家模型团生成、过滤并经多轮迭代重标，沉淀出 **5.4B（54 亿）条**横跨语义文本（5 亿+）、区域框-文本对（13 亿+）与短语-区域/像素多边形（36 亿+）的稠密监督信号。
- **亚十亿小模型越级击败百亿多模态巨无霸**：仅 **0.23B** 参数的 `Florence-2-base` 在零样本 COCO Caption 上达到 **133.0 CIDEr**（以 **$1/347$ 的参数量**高出 800 亿参数 [Flamingo](/papers/flamingo/)-80B 的 84.3 达 **+48.7 分**），并在零样本 COCO 目标检测（`Large` 0.77B 达 **37.5 mAP**）与 Flickr30K / RefCOCO 视觉定位上全面超越 1.6B 参数的 Kosmos-2，成为具身机器人最常用的高速开放感知前端之一。

---

## 场景与核心痛点

在实际部署机器人视觉前端或复杂图像分析管线时，工程团队长期受困于**“专科模型碎片化”与“百亿 VLM 太笨重且定位糙”**的两难夹击：

1. **传统专科视觉模型（Specialists）接口割裂、显存叠加**：做场景描述要用 [BLIP](/papers/blip/)，框出未知物体要用 Grounding-DINO / DETR（带边界框 L1/GIoU 回归头与二分图匹配），抠出抓取掩码要再挂一个 SAM / Mask R-CNN（带像素级卷积解码头），读仪表盘文字还要跑一套独立 OCR 管线。一套机载系统同时驻留四五个异构模型，不仅显存和工程维护不堪重负，各模块之间也无法共享跨粒度的空间语义表征。
2. **早期百亿级多模态大模型（如 [Flamingo](/papers/flamingo/)、[BLIP-2](/papers/blip-2/)）偏科语义问答、缺乏密集空间输出**：它们能流畅回答整图级问题，却输出不了精确的密集检测框与实例分割轮廓；而早期尝试序列化的 Pix2Seq、OFA、Unified-IO 或 Kosmos-2 要么覆盖的密集任务不全，要么受限于数百万级公开人工标注集的规模天花板，在零样本开放场景下的检测与分割泛化能力远未达到实用水位。

Florence-2 给出了一条极度克制且工程友好的破局路线：**用大规模多粒度自动标注数据（FLD-5B）的广度，换掉模型参数的臃肿（压至 0.23B / 0.77B），并用 1000-bin 离散位置 token 把从粗到细的所有视觉感知彻底压进同一个 Seq2Seq 语言生成口**。

---

## 方法拆解

### 1. DaViT 视觉主干 + Seq2Seq 多模态架构与张量流

Florence-2 放弃了动辄 7B–70B 的 Decoder-only 大语言模型，选用紧凑的**分层双注意力视觉主干 DaViT（Dual Attention Vision Transformer）**搭配标准的 **Transformer Encoder-Decoder**（BART 风格双向编码 + 因果自回归解码），发布两档轻量规格：
- **`Florence-2-base`（约 0.23B = 2.3 亿参数）**：轻量 DaViT 视觉编码器 + 6 层多模态 Encoder + 6 层自回归 Decoder（隐藏维 $D = 768$）；
- **`Florence-2-large`（约 0.77B = 7.7 亿参数）**：更大容量的 DaViT 主干 + 12 层多模态 Encoder + 12 层自回归 Decoder（隐藏维 $D = 1024$）。

完整前向张量变换如下（以标准高分辨率输入 $H \times W = 768 \times 768$ 为例）：

```text
输入 RGB 图像 I ∈ R^{3 × 768 × 768}
 └── DaViT 分层双注意力编码器 (交替执行 Spatial Window Attention 与 Channel Group Attention, 总下采样率 32)
       ──► 二维特征图展平为视觉 token 序列 V ∈ R^{576 × D_v}  (24 × 24 = 576 个空间特征向量)
             └── 线性投影 W_v + LayerNorm ──► 对齐维度的视觉嵌入 V_tilde ∈ R^{576 × D}
                                                       │
任务提示文本 (如 "<OD>", "<MORE_DETAILED_CAPTION>", "<REFERRING_EXPRESSION_SEGMENTATION> the red mug")
 └── 分词 + 词嵌入层 ──────────────────────► 提示嵌入 T_prompt ∈ R^{L_p × D}
                                                       │
                                                       ▼ 序列维直接拼接 [V_tilde ; T_prompt] ∈ R^{(576 + L_p) × D}
                                      多模态 Transformer Encoder (Base 6 层 / Large 12 层, 双向全局交互)
                                                       │
                                                       ▼ 跨注意力注入
                                      自回归 Transformer Decoder (Base 6 层 / Large 12 层)
                                                       │  (共享同一个扩展词表: V_text ∪ {<loc_0> .. <loc_999>})
                                                       ├── 整图任务 (<CAPTION>) ──► "A red ceramic mug next to a laptop."
                                                       ├── 区域检测 (<OD>)      ──► "mug<loc_250><loc_250><loc_400><loc_624>laptop..."
                                                       ├── 倾斜文字 (<OCR_WITH_REGION>) ──► "EXIT<loc_x1><loc_y1>...<loc_x4><loc_y4>"
                                                       └── 像素分割 (<..._SEGMENTATION>) ──► "<loc_x1><loc_y1>...<loc_xM><loc_yM>" (多边形顶点序列)
```

为什么视觉端选 **DaViT** 而不是标准单尺度 ViT？因为密集检测、OCR 与多边形分割高度依赖高分辨率输入（如 $768 \times 768$）：标准全局 ViT 在细粒度块下的空间自注意力呈 $O(N^2)$ 暴涨；而 DaViT 通过交替堆叠**局部空间窗口注意力**（低开销提取精细局部边缘）与**跨空间全局通道组注意力**（在通道维以线性复杂度聚合整图全局上下文），在亚十亿参数预算内兼顾了高分辨率局部几何与全局语义。

### 2. `<loc_0>`–`<loc_999>` 千格坐标量化与全任务统一损失

为了彻底消灭边界框回归头与像素掩码解码头，Florence-2 在标准文本分词器词表 $\mathcal{V} _ {\text{text}}$ 末尾直接追加了 **$B = 1000$ 个专用的离散位置标记** $\mathcal{V} _ {\text{loc}}$（即 `<loc_0>`, `<loc_1>`, …, `<loc_999>`），将图像水平方向 $[0, W]$ 与垂直方向 $[0, H]$ 各自均匀划分为 1000 个离散栅格（bins）：

$$\text{量化编码：}\quad k _ x = \operatorname{round}\left( \frac{999 \cdot x}{W} \right), \qquad k _ y = \operatorname{round}\left( \frac{999 \cdot y}{H} \right), \qquad k _ x, k _ y \in \lbrace 0, 1, \dots, 999 \rbrace$$

$$\text{反量化还原：}\quad \hat{x} = \frac{k _ x}{999} \cdot W, \qquad \hat{y} = \frac{k _ y}{999} \cdot H$$

凭借这 1000 个坐标标记，三类不同维度的空间结构全部被拉平为一维 token 序列：
1. **轴对齐边界框（Bounding Box，用于 `<OD>`、`<CAPTION_TO_PHRASE_GROUNDING>`、`<DENSE_REGION_CAPTION>`）**：用左上角与右下角 4 个坐标标记 `<loc_kx1><loc_ky1><loc_kx2><loc_ky2>` 紧跟类别或区域短语表示；
2. **任意朝向四边形框（Quad Box，用于倾斜场景文字识别 `<OCR_WITH_REGION>`）**：按顺时针依次输出包围文字行的 4 个顶点共 **8 个** `<loc_k>` 标记；
3. **像素级分割掩码（Polygon Mask，用于 `<REFERRING_EXPRESSION_SEGMENTATION>` 与 `<REGION_TO_SEGMENTATION>`）**：将二值实例掩码的外轮廓拟合为有序多边形顶点链 $(x _ 1, y _ 1), \dots, (x _ M, y _ M)$，直接序列化为 **$2M$ 个**连续的 `<loc_k>` 标记。

由此，全网涉及的十余种粗细粒度任务**不需要任何任务权重调参，100% 统一用标准自回归交叉熵损失训练**：

$$\mathcal{L} _ {\text{Florence-2}}(\theta) = -\sum _ {i=1}^{|y|} \log P _ {\theta}\Big( y _ i \;\Big|\; y _ {<i}, \, \tilde{\mathbf{V}}, \, \mathbf{T} _ {\text{prompt}} \Big), \qquad y _ i \in \mathcal{V} _ {\text{text}} \cup \mathcal{V} _ {\text{loc}}$$

#### 最小可跟算例：1000-Bin 坐标量化亚像素误差与多边形分割 Token 长度核算

假设机器人头部相机采集了一帧 $W \times H = 1280 \times 720$ 的工作台画面，其中一个待抓取红色马克杯的真实像素框为 $(x _ 1, y _ 1, x _ 2, y _ 2) = (321, 180, 512, 450)$：
1. **量化与反量化误差手算**：
   - $k _ {x1} = \operatorname{round}(999 \times 321 / 1280) = \operatorname{round}(250.53) = 251 \implies$ 反量化 $\hat{x} _ {1} = \frac{251}{999} \times 1280 \approx \mathbf{321.60\text{ px}}$（误差仅 $0.60\text{ px}$）；
   - $k _ {y1} = \operatorname{round}(999 \times 180 / 720) = \operatorname{round}(249.75) = 250 \implies$ 反量化 $\hat{y} _ {1} = \frac{250}{999} \times 720 \approx \mathbf{180.18\text{ px}}$（误差仅 $0.18\text{ px}$）；
   - 沿水平轴的最大理论半格量化误差仅为 $\Delta x _ {\max} = \frac{W}{2 \times 999} = \frac{1280}{1998} \approx \mathbf{0.64\text{ 像素}}$（垂直轴仅 $\mathbf{0.36\text{ 像素}}$）——即 1000 档离散化在 720p 高清图上已经达到了**亚像素级（Sub-pixel）几何精度**，对应的训练目标串仅为极短的 `red mug<loc_251><loc_250><loc_400><loc_625>`（仅占 4 个位置 token）。
2. **检测框 vs 精细分割多边形的序列开销对比**：
   - 检测 10 个桌面物体只需生成约 $10 \times (2 + 4) = \mathbf{60}$ 个输出 token，0.23B 解码器数十毫秒即可吐完；
   - 但若改用多边形顶点表达复杂凹轮廓分割掩码，单个曲率丰富的工具轮廓往往需要 $M = 32\text{–}64$ 个顶点（即 **$64\text{–}128$ 个 `<loc_k>` token**）；若同屏分割 15 个物体，自回归序列长度立刻膨胀至 **$1000\text{–}1900$ 步**，这也是下文失效边界中密集分割延迟飙升的数学根源。

### 3. FLD-5B 三阶段自动数据引擎（126M 图像 / 54 亿标注）

小容量通用模型能打赢专科模型的核心壁垒，在于微软构建的 **FLD-5B（Florence Language-Vision Dataset-5B）** 数据引擎：
1. **多专家初始合成（Synthetic Annotation by Specialists）**：搜集 **1.26 亿（126M）** 张多样化图像，不靠昂贵人工手标，而是针对不同任务组建现成最强专科模型流水线（开放词表检测器、SAM 分割器、商用级 OCR 引擎、图说大模型与句法名词短语解析器）并行生成初版伪标签。
2. **置信度过滤与跨模态一致性清洗（Filtering & Enhancement）**：用非极大值抑制（NMS）去重重叠框，剔除过高/过低置信度噪声，并用大模型工具补全简略配文、对齐名词短语与候选框之间的指代一致性。
3. **自举迭代精炼闭环（Iterative Model Refinement）**：拿清洗过的初版数据先训一版中间态 Florence-2 多任务模型，再用它反过来对 1.26 亿张图上漏标、残缺的区域做重标与迭代精修（思路继承并放大了 [BLIP](/papers/blip/) CapFilt 与 SAM 数据引擎）。

最终落盘的 **54 亿（5.4B）条标注**形成严密的金字塔覆盖：**5 亿+ 整图文本描述**（简短/详细/超详细三级粒度）+ **13 亿+ 区域级框-文本标注** + **36 亿+ 细粒度文本-短语-边界框/像素分割多边形关联标注**。

---

## 关键实验与消融

Florence-2 分两套设定评测：**纯预训练零样本（Zero-Shot Generalist，未经下游基准训练集微调，直接考 FLD-5B 预训练泛化力）**与**公开多任务混合微调（Fine-Tuned Generalist，产出 `-ft` 通用权重）**。

### 1. 零样本多任务综合评测：越级对比 80B Flamingo 与 Kosmos-2（论文零样本主表）

| 模型 | 参数量 | COCO Cap. test CIDEr | NoCaps val CIDEr | TextCaps val CIDEr | COCO Det. val2017 mAP | Flickr30K Grounding R@1 | RefCOCO val / test-A / test-B | RefCOCO RES 分割 mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flamingo-80B | 80.0B | 84.3 | — | — | — | — | — | — |
| Kosmos-2 | 1.6B | — | — | — | — | 78.7% | 52.3% / 57.4% / 47.3% | — |
| **Florence-2-base** | **0.23B** | **133.0** | **118.7** | **70.1** | **34.7** | **83.6%** | **53.9% / 58.4% / 49.7%** | **34.6%** |
| **Florence-2-large** | **0.77B** | **135.6** | **120.8** | **72.8** | **37.5** | **84.4%** | **56.3% / 61.6% / 51.4%** | **35.8%** |

同时在更难的指代定位零样本基准上，`Florence-2-large`（0.77B）在 `RefCOCO+ val` 达到 **53.6%**（vs Kosmos-2 的 45.5%，**+8.1%**），在 `RefCOCOg val` 达到 **68.0%**（vs Kosmos-2 的 60.6%，**+7.4%**）。一个不到 8 亿参数的模型在从未见过 COCO 训练标注的纯零样本条件下直接跑出 **37.5 mAP** 目标检测精度与 **135.6 CIDEr** 图说水平，彻底验证了“54 亿跨粒度稠密监督 > 单纯堆大语言主干参数”。

### 2. 多任务通用微调版（`-ft`）表现与多粒度协同结论

在合并公开学术数据集做统一多任务微调后（仍保持**同一套通用权重无专属头**）：
- **图说与富文本视觉问答**：`Florence-2-base-ft`（0.23B）/ `Florence-2-large-ft`（0.77B）在 `COCO Caption Karpathy test` 上推进至 **140.0 / 143.3 CIDEr**，在 `NoCaps val` 达到 **116.7 / 124.9 CIDEr**，在未外挂任何外部 OCR 引擎的情况下于 `TextVQA test-dev` 拿到 **63.6% / 73.5%** 准确率（大幅超越 13B `BLIP-2` 的 42.4% 与 13B `InstructBLIP` 的 50.7%，甚至反超 9.6B [Qwen-VL](/papers/qwen-vl/) 的 63.8%）。
- **跨粒度正迁移消融**：论文消融表明，仅训整图级描述任务时模型容易产生背景幻觉且漏看局部小物体；联合加入区域级框对齐与像素级分割任务后，不仅解锁了密集预测，还反过来显著推高了整图 Caption 与 OCR-VQA 的准确率——不同空间粒度的监督信号在共享的 DaViT 与 Encoder-Decoder 表征上形成了强正迁移。

---

## 失效边界与工程代价

1. **密集多边形分割的自回归解码延迟瓶颈**：如前文算例所示，把像素掩码转化为几十个 `<loc_k>` 顶点逐个自回归生成，对单目标指代分割很轻巧，但面对全图全景分割、镂空环形物体（单条外轮廓多边形难以无损表达内部孔洞拓扑）或几十个密集小目标时，输出序列长达上千步，不仅推理耗时飙升十倍以上，还偶发坐标奇偶配对错位；工程上若需高质量掩码，往往采取**“Florence-2 快速吐出 `<OD>` / Grounding 边界框（~20–30 ms）→ 把框作为 Prompt 喂给并行掩码解码器 SAM”**的黄金组合。
2. **模型容量刻意精简，不承担复杂常识推理与多轮长对话**：0.23B / 0.77B 的 BART 式文本解码器没有经过数万亿纯文本语料的世界知识与代码逻辑预训练。让它做“看图识物、定位、读仪表文字”快准狠，但若让它根据画面做多步反事实物理推理、编写机器人控制脚本或展开复杂多轮对话，就会明显受限于语言模型容量（须交给下游 7B+ LLM 或 VLA 大脑）。
3. **局限于单帧二维像素平面，无原生三维深度与跨帧跟踪状态**：`<loc_k>` 仅编码单张静态图像的 2D 归一化像素位置，不包含相机内参标定下的真实米制三维坐标（3D Bounding Box / 6-DoF 姿态），也不具备视频跨帧目标身份保持（Tracking ID）与动作动力学预测能力；此外 FLD-5B 继承自自动标注教师模型的系统性标注盲区（如罕见工业透明器皿、镜面反射）也会成为零样本泛化的上限。

---

## 技术谱系与导读关联

- **演进脉络**：从微软早期纯双塔对比预训练的 Florence-v1（2021），吸收 Pix2Seq（坐标离散化为序列 token）、OFA / Unified-IO（Seq2Seq 多任务统一）以及 SAM（十亿级数据引擎迭代精标）的三方精华，进化为轻量级全能视觉感知基座。
- **与对话式 VLM 的互补定位**：与同处 **[Ch09](../guide/ch09-blip2-llava.md)** 谱系的 [BLIP-2](/papers/blip-2/)、[LLaVA](/papers/llava/)、[Qwen-VL](/papers/qwen-vl/) 对照阅读最能看清两条路线分工——Qwen-VL / LLaVA 以 7B+ LLM 为中心，擅长自由对话与复杂推理，但视觉前端重（9B+ 参数）；Florence-2 则是**极致轻量的结构化视觉感知瑞士军刀**（0.23B 单卡消费级甚至机载边缘 GPU 即可高帧率常驻）。
- **具身智能落地用法**：在机器人操作与导航系统中，Florence-2 被广泛用作零样本**开放词表目标检测与指代定位前端**（输入高层规划器拆解出的目标短语如 `"the silver door handle"`，几十毫秒返回精确 2D 框 `<loc>`，再结合深度图反投影为三维抓取航点，或初始化低层扩散策略的感兴趣裁剪区 ROI）；同时其“把连续空间量均匀量化为 1000 个离散词表 token 用交叉熵自回归预测”的做法，与 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/) 把机器人连续动作量化为 256 个离散动作 bin 的底层机制完全同源。
- **导读位置**：对应本站导读 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 中统一视觉接口（Generalist Vision Foundation Model）代表分支。

---

## 原文信息

- **论文标题**：Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- **作者**：Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan（Microsoft Azure AI）
- **发表会议**：CVPR 2024
- **论文与模型**：[arXiv:2311.06242](https://arxiv.org/abs/2311.06242) · HuggingFace `microsoft/Florence-2-base` / `microsoft/Florence-2-large`

```bibtex
@inproceedings{xiao2024florence2,
  title     = {{Florence-2}: Advancing a Unified Representation for a Variety of Vision Tasks},
  author    = {Xiao, Bin and Wu, Haiping and Xu, Weijian and Dai, Xiyang and Hu, Houdong and Lu, Yumao and Zeng, Michael and Liu, Ce and Yuan, Lu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {4818--4829},
  year      = {2024}
}
```
