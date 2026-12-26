---
title: "LLaVA: Visual Instruction Tuning"
slug: llava
difficulty: ⭐⭐
status: deep-read
task: required
来源: papers/llava/paper.md
generated_at: 2026-05-30
era: founder
num: 1
topic: vlm-foundation
year: 2023
venue: NeurIPS
---

> 📌 **系列定位**：本篇是 **LLaVA 初代**（NeurIPS 2023，Visual Instruction Tuning），确立了“预训练视觉编码器 + 轻量投影层 + 大语言模型指令微调”这一开源多模态与具身 VLA 母版架构（同步收录于本站 [英文汇报 Deck](/deck/)）。后续学术基准增强版见 [LLaVA-1.5](/papers/llava-1-5/)，多图/视频/3D 扩展见 [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/) 与 [LLaVA-OneVision](/papers/llava-onevision/)。

# LLaVA: Visual Instruction Tuning

## 核心贡献（TL;DR）

LLaVA 首次将纯文本大模型的**指令微调（Instruction Tuning）**引入多模态领域：利用纯文本 GPT-4 读取图像的符号化标注（人工描述 + 物体边界框坐标），合成了 **158K 条多模态指令遵循数据**（涵盖多轮对话、详细描述与复杂推理）；架构上仅用**单层线性投影矩阵**将冻结的 CLIP ViT-L/14 视觉特征直接映射进 Vicuna 词嵌入空间，经两阶段训练后在 LLaVA-Bench (In-the-Wild) 上取得相对 GPT-4 **67.3%** 的综合得分（同期 BLIP-2 仅 38.1%、OpenFlamingo 仅 19.1%），并在 ScienceQA 上达到 **90.92%**（与 GPT-4 仲裁集成达 **92.53%**）。

---

## 场景与核心痛点

在具身智能与日常视觉交互中，用户需要的不是“给照片配一句固定图注”，而是对着摄像头画面下达任意开放指令——例如拍下杂乱桌面问“如果我要擦洒掉的咖啡，应该先拿画面里的哪样东西？”，或者让机械臂判断“左边抽屉关上之前需要先移开哪个障碍物”。

在 LLaVA（2023 年 4 月）之前，开源多模态路线卡在三个具体瓶颈上：

1. **分类/检测/图注模型接口僵死**：以 [CLIP](/papers/clip/)、[BLIP-2](/papers/blip-2/) 和 [Flamingo](/papers/flamingo/)（开源复现版 OpenFlamingo）为代表的模型在数亿网页图文对（Image-Text Pairs）上预训练，本质学的是“看图续写一句简短描述”。一旦用户提出偏离图注分布的推理问题（例如“这张在出租车顶熨衣服的照片哪里反常？”），BLIP-2 只会机械输出 `a man is sitting on the back of a yellow cab`，无法按人类意图作答（原文 §1，Table 3）。
2. **外挂工具链（LangChain / Visual ChatGPT）存在严重信息瓶颈**：另一类方案不训端到端模型，而是用检测器和图注器把画面转成几句文字，再喂给纯文本 ChatGPT 推理（原文 §2）。一旦前端视觉工具漏检了关键属性（如物体朝向、材质、遮挡关系），后端语言模型再强也无法挽回。
3. **高质量多模态指令数据极度匮乏**：纯文本社区靠 Alpaca、Vicuna 证明了机器合成指令数据的威力，但多模态领域只有海量粗糙的 `图像 → 单句描述` 配对，缺少“图像 + 多样化用户提问 + 逻辑严密回答”的训练三元组，人工众包标注成本高且格式难以统一（原文 §3）。

LLaVA 的破局点非常直接：**不花算力堆砌复杂的跨模态连接器，而是用符号化视觉上下文驱动纯文本 GPT-4 批量合成多模态指令数据，再用极简线性层打通 CLIP 与 Vicuna 的端到端自回归微调。**

---

## 方法拆解

LLaVA 的核心方法由三部分组成：基于符号化表征的 GPT-4 视觉指令合成流水线、单层线性投影三段式架构、以及两阶段自回归指令训练。

```
【数据合成管线（离线，纯文本 GPT-4）】
COCO 图像 X_v ──► 5 条人工 Captions + 物体框 [(类别, x1, y1, x2, y2), ...]
                         │  连同少量人工 Seed 示例拼成纯文本 Prompt
                         ▼
                  纯文本 GPT-4 ──► LLaVA-Instruct-158K
                                   ├─ 多轮对话 Conversation (58K)
                                   ├─ 详细描述 Detailed Description (23K)
                                   └─ 复杂推理 Complex Reasoning (77K)

【模型前向计算图（在线推理与训练）】
输入图像 X_v (224×224×3)                  用户指令文本 X_q
        │                                        │
        ▼                                        ▼
[CLIP ViT-L/14] (冻结, 倒数第二层网格特征)    [Vicuna Tokenizer & Embedding]
        │ Z_v ∈ R^(256×1024)                     │ H_q ∈ R^(N_q×d_LLM)
        ▼                                        │
[线性投影矩阵 W] (1024 → d_LLM)                  │
        │ H_v ∈ R^(256×d_LLM)                    │
        └──────────────┬─────────────────────────┘
                       ▼  按序列拼接 [H_v ; H_q]
             [Vicuna-7B / 13B Decoder] (d_LLM = 4096 或 5120)
                       │  仅在绿色回答 token 上计算交叉熵损失
                       ▼
                 自回归输出回答 X_a
```

### 1. 符号化图像编码与 158K 指令数据合成（§3，Table 1）

朴素做法是把现成图文对 $(\mathbf{X} _{v}, \mathbf{X} _{c})$ 套进固定模板 `Human: 请描述这张图 <image> Assistant: X_c`，但这样造出的数据既无多轮交互也无深度推理。当时多模态 GPT-4 尚未开放 API，作者利用纯文本 GPT-4 构造了一条“盲看图出题”管线：

- **输入**：来自 COCO 数据集的图像，提取两类人工标注作为图像的**符号化代理（Symbolic Representations）**：
  1. **多视角文本描述（Captions）**：从不同角度概括画面场景的约 5 句话；
  2. **空间边界框（Bounding Boxes）**：画面内每个物体的类别名称与归一化矩形坐标 $[x _{1}, y _{1}, x _{2}, y _{2}] \in [0, 1]^{4}$（左上角与右下角相对坐标），显式编码物体的空间位置与尺度。
- **处理**：手工编写少量种子示范（Seed Examples）做上下文学习（In-Context Learning），要求纯文本 GPT-4 假装自己亲眼看到了图像，围绕上述描述与框坐标生成三类指令样本（原文 §3）：
  - **多轮对话（Conversation，58K）**：涵盖物体类别、计数、动作状态与相对空间位置的一问一答（只保留有确定答案的问题）；
  - **详细描述（Detailed Description，23K）**：从预置问题池随机抽一条描述类指令，生成全面细致的段落级画面描写；
  - **复杂推理（Complex Reasoning，77K）**：不直接问“图里有什么”，而是要求结合画面线索做多步因果或常识推演（如“画面里的人接下来面临什么安全风险？”）。
- **输出**：共 **158K** 条高质量图文指令样本（基于约 80K 张唯一 COCO 图像）。作者早期对比发现，用 GPT-4 生成的数据在空间推理质量上稳定优于 ChatGPT（原文 §3 末段）。

### 2. 三段式极简架构与张量维度变换（§4.1，Figure 1）

![LLaVA 网络架构原图（原文 Figure 1）：视觉编码器输出经线性投影矩阵 W 映射为视觉 token H_v，与语言指令 token H_q 拼接后送入大语言模型](../papers/llava/images/img_031.jpg)

LLaVA 不引入门控交叉注意力或 Q-Former 重采样器，而是把视觉块直接投影成与词向量同维的“伪词元”：

1. **视觉特征提取**：输入 RGB 图像 $\mathbf{X} _{v} \in \mathbb{R}^{224 \times 224 \times 3}$，送入预训练且全程冻结的 **CLIP ViT-L/14** 视觉编码器 $g(\cdot)$。图像按 $14 \times 14$ 像素切分为 $(224 / 14) \times (224 / 14) = 16 \times 16 = 256$ 个图像块（去掉 `[CLS]` 全局 token，保留网格特征）。消融实验（Table 8）表明取 **最后一个 Transformer 层之前（倒数第二层）** 的网格特征比最后一层高 0.96%，因为最后一层过度偏向全局对比语义，而倒数第二层保留了更丰富的局部空间细节：
   $$\mathbf{Z} _{v} = g(\mathbf{X} _{v}) \in \mathbb{R}^{256 \times 1024}$$
2. **单层线性投影（Eq. 1）**：用单个可训练权重矩阵 $\mathbf{W} \in \mathbb{R}^{1024 \times d _{\text{LLM}}}$ 将每个 1024 维视觉特征线性变换到语言模型 **Vicuna** $f _{\phi}(\cdot)$ 的词嵌入维度 $d _{\text{LLM}}$（7B 模型 $d _{\text{LLM}} = 4096$，13B 模型 $d _{\text{LLM}} = 5120$）：
   $$\mathbf{H} _{v} = \mathbf{Z} _{v} \mathbf{W} \in \mathbb{R}^{256 \times d _{\text{LLM}}}$$
3. **最小算例（投影层参数量与序列长度账本）**：
   - 以 **LLaVA-7B**（$d _{\text{LLM}} = 4096$）为例，投影矩阵参数量仅为 $1024 \times 4096 = 4{,}194{,}304 \approx 4.19\text{M}$，占整网约 70 亿参数的 **0.06%**；在 **LLaVA-13B**（$d _{\text{LLM}} = 5120$）上为 $1024 \times 5120 = 5{,}242{,}880 \approx 5.24\text{M}$（约占 **0.04%**）。相比之下，[BLIP-2](/papers/blip-2/) 的 Q-Former 高达 **188M** 参数（是 LLaVA 投影层的 35～45 倍），但只向 LLM 输出 32 个压缩 token；LLaVA 用极简连接器保留了全部 **256 个空间网格 token**，把跨模态推理重任直接交给百亿参数的 LLM 自注意力层。

### 3. 多轮对话序列构造与两阶段训练（§4.2，Eq. 2–3，Table 2）

对一张图像生成的 $T$ 轮问答 $(\mathbf{X} _{q}^{1}, \mathbf{X} _{a}^{1}, \dots, \mathbf{X} _{q}^{T}, \mathbf{X} _{a}^{T})$，第 $t$ 轮输入指令 $\mathbf{X} _{\text{instruct}}^{t}$ 按式 (2) 组织（第一轮以等概率随机排列 `[问题, 图像]` 或 `[图像, 问题]`，避免模型死记视觉 token 的固定绝对位置；后续轮次只追加文本问题 $\mathbf{X} _{q}^{t}$）：

$$\mathbf{X} _{\text{instruct}}^{t} = \begin{cases} \text{RandomPermute}\big(\lbrace \mathbf{X} _{q}^{1}, \mathbf{X} _{v} \rbrace\big), & t = 1 \cr \mathbf{X} _{q}^{t}, & t > 1 \end{cases}$$

将整段多轮交互排成长度为 $L$ 的回答目标序列 $\mathbf{X} _{a}$，模型按标准因果语言建模目标最大化目标回答的对数似然（原文 Eq. 3）：

$$p(\mathbf{X} _{a} \mid \mathbf{X} _{v}, \mathbf{X} _{\text{instruct}}) = \prod _{i=1}^{L} p _{\theta}\big(x _{i} \mid \mathbf{X} _{v},\; \mathbf{X} _{\text{instruct}, <i},\; \mathbf{X} _{a, <i}\big)$$

注意损失掩码（Loss Masking，原文 Table 2）：**自回归交叉熵损失仅在助手生成的回答 token 与结束符 `###`（`<STOP>`）上计算**，系统提示词、视觉 token $\mathbf{H} _{v}$ 与人类提问 token 全部屏蔽梯度。训练拆为严格递进的两个阶段（8 张 A100 GPU）：

| 阶段 | 数据集与规模 | 冻结模块 | 可训练参数 $\theta$ | 超参数与耗时（8×A100） | 核心物理作用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1：特征对齐预训练** | CC-595K（从 CC3M 过滤的图文对） | CLIP ViT-L/14 + Vicuna LLM | 仅线性层 $\lbrace \mathbf{W} \rbrace$（4.2M～5.2M） | 1 epoch, lr $2 \times 10^{-3}$, bs 128（约 4 小时） | 为冻结的 LLM 训练一个兼容的“视觉分词器”，防止随机初始化的投影梯度冲毁 LLM 原有语言权重 |
| **Stage 2：端到端指令微调** | LLaVA-Instruct-158K（三类均匀采样）或 ScienceQA | 仅 CLIP ViT-L/14 | 线性层 + LLM $\lbrace \mathbf{W}, \phi \rbrace$（7B / 13B） | 3 epochs, lr $2 \times 10^{-5}$, bs 32（约 10 小时） | 学习率降低 100 倍，让 LLM 自注意力层学会结合 256 个视觉网格 token 执行多步指令与对话推理 |

---

## 关键实验与消融

LLaVA 设计了由纯文本 GPT-4（输入真实人工详细标注作为裁判参考上限 100%）按有用性、相关性、准确性与细节度打 1–10 分的相对评测基准 **LLaVA-Bench**，并在客观多选题库 **ScienceQA** 上交叉验证。

### 1. 指令数据配方的决定性作用（Table 4，LLaVA-Bench COCO，30 图 90 题）

| 训练数据变体 | 对话（Conv） | 详细描述（Detail） | 复杂推理（Complex） | 总分（All） |
| :--- | :---: | :---: | :---: | :---: |
| **Full data（58K + 23K + 77K = 158K）** | **83.1** | **75.3** | **96.5** | **85.1** |
| Detail + Complex（去掉多轮对话） | 81.5 (-1.6) | 73.3 (-2.0) | 90.8 (-5.7) | 81.9 (-3.2) |
| Conv + 5% Detail + 10% Complex | 81.0 (-2.1) | 68.4 (-7.1) | 91.5 (-5.0) | 80.5 (-4.4) |
| 仅 Conversation（58K） | 76.5 (-6.6) | 59.8 (-16.2) | 84.9 (-12.4) | 73.8 (-11.3) |
| **No Instruction Tuning（仅 Stage 1）** | **22.0 (-61.1)** | **24.0 (-51.3)** | **18.5 (-78.0)** | **21.5 (-63.6)** |

- **核心结论**：架构一行不改，仅去掉 Stage 2 的 158K 指令微调数据，总分从 **85.1 暴跌至 21.5（-63.6 分）**；在多轮对话数据基础上混入详细描述与复杂推理，不仅让推理分冲到 96.5，还反哺对话子项提升了 **+6.6 分**（$76.5 \to 83.1$）。

### 2. 野外开放场景对比与客观题库 ScienceQA（Table 5, Table 7, Table 8）

| 模型 / 消融设置 | LLaVA-Bench (Wild) 对话 | Wild 详细描述 | Wild 复杂推理 | Wild 总分 | ScienceQA 准确率 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenFlamingo | 19.3 | 19.0 | 19.1 | 19.1 | — |
| BLIP-2 | 54.6 | 29.1 | 32.9 | 38.1 | — |
| MM-CoT Large（当时专用 SOTA） | — | — | — | — | 91.68 |
| **LLaVA-13B（单独模型）** | **57.3** | **52.5** | **81.7** | **67.3** | **90.92** |
| **LLaVA-13B + GPT-4（不一致时仲裁）** | — | — | — | — | **92.53** |
| 消融：改用 CLIP 最后一层特征 | — | — | — | — | 89.96 (-0.96) |
| 消融：跳过 Stage 1 直接从头训 | — | — | — | — | 85.81 (-5.11) |
| 消融：基座从 13B 缩至 7B | — | — | — | — | 89.84 (-1.08) |

![炸鸡块拼成“太空地球”的视觉反差幽默案例（原文经典定性样本）：LLaVA 能识破文字配文与炸鸡块真实材质之间的反差](../papers/llava/images/img_000.jpg)

- **横向压制与消融启示**：在包含梗图、油画与复杂街景的 In-the-Wild（24 图 60 题）上，LLaVA 复杂推理子项达 **81.7%**，是 BLIP-2（32.9%）的 **2.48 倍**。在 ScienceQA 消融中，**跳过 Stage 1 预训练会掉 5.11 个百分点**（证明未对齐的随机投影矩阵直接回传梯度会污染 LLM 预训练知识），而模型参数减半（13B $\to$ 7B）仅掉 **1.08%**，说明早期 VLM 的主要瓶颈在指令对齐质量而非 LLM 参数规模。同时需注意两处客观审视点：(1) LLaVA-Bench 由出题同源的纯文本 GPT-4 评判，存在风格偏好偏差；(2) ScienceQA 的 92.53% 依赖与 GPT-4 联合仲裁，单模型真实成绩为 90.92%（略低于专用模型 MM-CoT Large 的 91.68%）。

---

## 失效边界与工程代价

把初代 LLaVA 直接放进真实视觉识别或具身机器人系统，会立刻撞上四道硬边界（原文 §5.1 Limitations，Table 6）：

![一兰拉面细粒度识别案例（原文 Table 6 左）：224×224 低分辨率输入与跨语种长尾知识限制了招牌与配菜细节读取](../papers/llava/images/img_034.jpg)

1. **“图像块词袋（Bag of Patches）”属性绑定失效**：原文 Table 6 右侧的冰箱测试中，冰箱里分别放着**一盒鲜草莓**和**原味/蓝莓酸奶**，询问“冰箱里有草莓味酸奶吗？”，LLaVA 错误回答 `Yes`。原因是单层线性投影把 256 个 patch 摊平送入自注意力后，缺乏实例级空间边界约束，模型看到“草莓”特征与“酸奶”特征共现就错误拼合属性——迁移到机器人抓取（如“拿红色盒子旁边的白杯子，不要拿红杯子”），极易触发目标混淆。
2. **$224 \times 224$ 固定低分辨率与短答退化**：每张图仅分配 $16 \times 16$ 个 patch（在高清画面上单个 patch 覆盖数十像素），仪表盘读数、药品标签与远处小物体严重糊化；且 158K 训练数据全为长篇聊天风格，直接测传统学术短答 VQA 会因输出冗长而掉分（后续由 [LLaVA-1.5](/papers/llava-1-5/) 升级至 $336\text{px}$ + MLP + 学术混合数据修复）。
3. **缺乏三维几何标定与动作闭环控制频率不足**：CLIP 特征只编码 2D 语义，不含相机内外参、真实尺度深度（Metric Depth）与接触动力学先验；且 256 个视觉 token 加上 7B/13B 自回归解码在单张 A100 上单轮生成耗时约 0.5–1 秒，无法直接满足机械臂 10–50 Hz 的底层实时伺服控制。
4. **教师天花板与商用许可约束**：合成数据完全依赖纯文本 GPT-4 对 COCO 人工标注的二次发挥（框和描述没写到的视觉纹理细节永远不会出现在考题里），且受 OpenAI 服务条款限制，该批合成数据训练的权重仅限学术研究，不可直接用于与 OpenAI 竞争的商业闭源产品。

---

## 技术谱系与导读关联

- **教程主线位置**：本篇是 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 的核心主角。上承 **[Ch08: CLIP](../guide/ch08-clip.md)** 的对比学习视觉编码器，横向与 [Flamingo](/papers/flamingo/)（门控交叉注意力）及 [BLIP-2](/papers/blip-2/)（Q-Former 瓶颈压缩）构成 2022–2023 年三大跨模态桥接范式对比。
- **同族演进链**：[LLaVA](/papers/llava/)（224px + 线性层 + 158K GPT-4 指令）$\rightarrow$ [LLaVA-1.5](/papers/llava-1-5/)（336px + 2 层 MLP + 665K 混合数据）$\rightarrow$ [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/)（M4 图文交错统一多图/视频/多视角 3D）$\rightarrow$ [LLaVA-OneVision](/papers/llava-onevision/)（SigLIP + Qwen-2 + Higher AnyRes 跨场景任务迁移）。
- **具身 VLA 下游辐射**：**[Ch12: OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)** 中的主流开源机器人基础模型直接复用了 LLaVA 的“视觉编码器 $\to$ 轻量 MLP 投影 $\to$ LLM 自回归解码”骨架——[OpenVLA](/papers/openvla/) 将 CLIP 替换为 SigLIP + DINOv2 双塔并把输出词表末端映射为 7-DoF 离散动作 token，[VLAS](/papers/vlas/) 则在 LLaVA 架构上并入语音指令支路。

---

## 原文信息

- **论文标题**：Visual Instruction Tuning
- **作者**：Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee（University of Wisconsin–Madison, Microsoft Research, Columbia University）
- **发表会议**：NeurIPS 2023
- **论文与代码**：[arXiv:2304.08485](https://arxiv.org/abs/2304.08485) ｜ [项目主页](https://llava-vl.github.io) ｜ [GitHub](https://github.com/haotian-liu/LLaVA) ｜ 本地全文：`papers/llava/paper.md`

```bibtex
@inproceedings{liu2023visual,
  title     = {Visual Instruction Tuning},
  author    = {Liu, Haotian and Li, Chunyuan and Wu, Qingyang and Lee, Yong Jae},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023}
}
```
