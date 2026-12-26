---
title: "Improved Baselines with Visual Instruction Tuning"
slug: llava-1-5
topic: vlm-foundation
difficulty: ⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2310.03744"
venue: CVPR
year: 2024
era: classic
num: 133
generated_at: 2026-06-25
---

> 📌 **系列定位**：本篇是 **LLaVA-1.5**（CVPR 2024，arXiv 2023-10），在不改动“视觉塔 + 投影层 + LLM”极简主干的前提下，将初代 [LLaVA](/papers/llava/) 从开放聊天原型升级为横扫 11 项学术多模态基准的开源事实标准基线，并成为下游 [OpenVLA](/papers/openvla/) 等机器人 VLA 模型的直接架构模板。

# LLaVA-1.5: Improved Baselines with Visual Instruction Tuning

## 核心贡献（TL;DR）

针对初代 [LLaVA](/papers/llava/) 在学术短答 VQA 与细粒度文字识别上的严重偏科，LLaVA-1.5 通过四项受控工程改进——将单层线性投影升级为**两层 MLP（GELU 激活）**、视觉输入提升至 **CLIP ViT-L/14@336px（576 个视觉 token）**、引入带**输出格式提示词（Response Format Prompt）的 665K 学术与对话混合指令集**、并将语言基座升级至 **Vicuna-v1.5（7B/13B）**——仅用 **122 万条全公开训练样本**和 **8 张 A100 约 1 天算力（约 500 美元）**，就在 11/12 个主流多模态基准上击败使用上亿至十亿样本训练的 InstructBLIP 与 Qwen-VL-Chat。

---

## 场景与核心痛点

在把多模态大模型用作通用感知助手或机器人高层视觉大脑时，模型必须同时满足两类截然不同的输出需求：**开放交互时需要详尽的多步解释**，而**结构化感知查询（如读取仪表数字、判断开关状态、回答空间方位）时必须给出精确简短的字面答案**。

2023 年中期的开源多模态模型陷入了“聊天派”与“刷榜派”的割裂：

1. **初代 LLaVA 会聊天但考砸学术 VQA**：[LLaVA](/papers/llava/) 仅在 158K 条 GPT-4 生成的长对话数据上微调，问它 `What color is the pot?`，它会输出一整段话而不给出标准短词 `brown`，被精确匹配评测器判错；同时 $224 \times 224$ 的输入分辨率让画面中的标签小字和密集物体糊成一团。
2. **Q-Former / 重型桥接路线数据与工程开销高昂**：InstructBLIP（基于 [BLIP-2](/papers/blip-2/)）与 [Qwen-VL](/papers/qwen-vl/) 分别耗费 **1.29 亿** 和 **14 亿** 图文样本训练数百兆参数的重采样连接器（Q-Former 或单层交叉注意力池化），虽在学术 VQA 上刷出高分，但复现门槛极高，且过度压缩视觉 token（如压到 32 或 256 个）容易丢失精细空间排布，在复杂多轮对话（MM-Vet、LLaVA-Bench）上反而落后。

![LLaVA-1.5 在 12 个多模态基准上的雷达图对比（原文 Figure 1 左）：红线 LLaVA-1.5 在通用 VQA、OCR 与开放对话上全面包络 BLIP-2、InstructBLIP 与 Qwen-VL-Chat](../papers/llava-1-5/images/img_000.jpg)

![训练样本规模对数对比（原文 Figure 1 右）：LLaVA-1.5 仅用 0.56M 预训练 + 0.67M 指令微调样本，比 Qwen-VL-Chat（1400M+50M）和 InstructBLIP（129M+1.2M）少两到三个数量级](../papers/llava-1-5/images/img_001.jpg)

LLaVA-1.5 要回答的核心工程问题是：**不依赖上亿私有预训练数据、不发明复杂的跨模态重采样器，单靠极简全自回归拼接架构能否同时打赢结构化短答 VQA 与开放式视觉推理？**

---

## 方法拆解

LLaVA-1.5 完整保留了初代的三段式自回归流水线，对连接器非线性容量、空间分辨率与多源指令格式做了精确改造。

![LLaVA-1.5 网络结构图（原文 Figure 2）：CLIP ViT-L/336px 提取高分辨率网格特征，经两层 MLP 投影为视觉 token，与用户文本嵌入拼接后送入 Vicuna v1.5 13B](../papers/llava-1-5/images/img_002.jpg)

```
输入图像 X_v (336×336×3)                       用户问题 + 格式提示词 X_q
        │                                                │
        ▼                                                ▼
[CLIP ViT-L/14@336px] (全程冻结)               [Vicuna-v1.5 Tokenizer]
  切分 24×24 = 576 个 14×14 patch                        │
        │ Z_v ∈ R^(576×1024)                             │
        ▼                                                │
[两层 MLP 连接器] (W_1 → GELU → W_2)                     │
        │ H_v ∈ R^(576×d_LLM)                            │ H_q ∈ R^(N_q×d_LLM)
        └──────────────────────┬─────────────────────────┘
                               ▼ 序列拼接: 576 + N_q 个同维嵌入向量
                  [Vicuna-v1.5-7B (d=4096) / 13B (d=5120)]
                    Stage 1 冻结；Stage 2 全参数微调 (lr=2e-5)
                               │
                               ▼
                   按指令要求输出短词 / 选项 / 详尽推理
```

### 1. 高分辨率视觉编码与两层 MLP 连接器（§3.1–§3.2）

- **分辨率从 $224\text{px}$ 升级至 $336\text{px}$**：视觉骨干切换为 OpenAI 官方支持最高原生分辨率的 **CLIP ViT-L/14@336px**。输入图像 $\mathbf{X} _{v} \in \mathbb{R}^{336 \times 336 \times 3}$（对非正方形原图先按长边缩放并用均值像素填充为正方形 $336 \times 336$），按 $14 \times 14$ 切块后得到视觉网格特征：
  $$N _{v} = \left(\frac{336}{14}\right) \times \left(\frac{336}{14}\right) = 24 \times 24 = 576, \qquad \mathbf{Z} _{v} \in \mathbb{R}^{576 \times 1024}$$
  无需修改 ViT 位置编码插值，视觉 token 密度直接达到初代 256 个 token 的 **$2.25$ 倍**。
- **两层非线性 MLP 投影**：单层线性矩阵只能对 1024 维 CLIP 特征做仿射旋转与缩放，表达能力受限。LLaVA-1.5 将连接器替换为带 GELU 激活的两层感知机，对每个 patch 特征 $\mathbf{z} _{i} \in \mathbb{R}^{1024}$（$i = 1, \dots, 576$）做逐位置映射：
  $$\mathbf{h} _{i} = \mathbf{W} _{2} \,\text{GELU}\big(\mathbf{W} _{1} \mathbf{z} _{i} + \mathbf{b} _{1}\big) + \mathbf{b} _{2} \in \mathbb{R}^{d _{\text{LLM}}}$$
  其中 $\mathbf{W} _{1} \in \mathbb{R}^{d _{\text{LLM}} \times 1024}$，$\mathbf{W} _{2} \in \mathbb{R}^{d _{\text{LLM}} \times d _{\text{LLM}}}$，全部 576 个输出拼成 $\mathbf{H} _{v} = [\mathbf{h} _{1}, \dots, \mathbf{h} _{576}]^{\top} \in \mathbb{R}^{576 \times d _{\text{LLM}}}$。
- **最小算例（MLP 参数开销 vs 自注意力算力账本）**：
  - 在 **7B 档**（$d _{\text{LLM}} = 4096$）中，MLP 参数量为 $1024 \times 4096 + 4096 \times 4096 \approx 4.19\text{M} + 16.78\text{M} \approx 21.0\text{M}$；在 **13B 档**（$d _{\text{LLM}} = 5120$）中为 $1024 \times 5120 + 5120 \times 5120 \approx 5.24\text{M} + 26.21\text{M} \approx 31.5\text{M}$——仍比 BLIP-2 的 Q-Former（188M）轻 **6～9 倍**。
  - 算力代价转移到了 LLM 预填充（Prefill）阶段：假设用户文本长度 $N _{q} = 64$，总输入序列从初代的 $256 + 64 = 320$ 增长至 $576 + 64 = 640$（整整翻倍），Transformer 自注意力层的二次方计算开销 $(640 / 320)^{2} = 4.0\times$ 增长。正是这 576 个未经有损瓶颈压缩的空间 token，让 7B/13B 语言模型得以直接读取细粒度局部信息。

### 2. 输出格式提示词与 665K 混合指令配方（§3.1–§3.2）

如果直接把 VQAv2 这类简短词汇答案（如单字 `yes` 或 `red`）无提示混入训练，LLM 的生成风格会被整体“教短”，导致日常开放对话质量崩塌（论文消融证实不加格式提示混入 VQAv2 会让 MME 掉分）。LLaVA-1.5 用**显式格式约束提示词（Response Format Prompting）**彻底解耦了“任务内容理解”与“回答长度控制”：

- **短答 VQA（VQAv2 / GQA / OKVQA / OCR-VQA）**：在问题末尾附加 `Answer the question using a single word or phrase.`；
- **多选题（A-OKVQA / ScienceQA）**：附加 `Answer with the option's letter from the given choices directly.`；
- **区域定位（RefCOCO / Visual Genome）**：输入输出直接采用归一化边界框浮点文本 `[x_1, y_1, x_2, y_2]`，无需额外检测头即可赋予模型细粒度空间指代能力；
- **防遗忘纯文本混训**：在 Stage 2 的 **665K 混合指令集**（LLaVA-158K 对话 + VQAv2 83K + GQA 72K + OKVQA 9K + A-OKVQA 66K + OCR-VQA 80K + TextCaps 22K + RefCOCO/VG 区域定位约 134K）中额外掺入 **40K ShareGPT 纯文本多轮对话**，配合低学习率压制多模态微调对语言基座的灾难性遗忘。

### 3. 两阶段训练配置对比（§3.2）

1. **Stage 1（特征对齐预训练）**：在 LCS-558K（CC3M 过滤图文对）上冻结 CLIP 与 Vicuna-v1.5，仅训两层 MLP，学习率 $1 \times 10^{-3}$，batch size 256，1 epoch（8×A100 约 5.5 小时）。
2. **Stage 2（端到端视觉指令微调）**：继续冻结 CLIP，联合解冻两层 MLP 与 Vicuna-v1.5（上下文窗口扩至 4096），在 665K 混合集上训练 1 epoch，学习率降至 $2 \times 10^{-5}$，batch size 128（7B 约 10 小时，13B 约 20 小时，全程云算力成本约 500 美元）。

---

## 关键实验与消融

### 1. 阶梯式组件消融（原文 Table 2）

论文从初代 LLaVA 出发逐项叠加改动，清晰量化了每一处工程决策的真实收益：

- **加入输出格式提示词（Format Prompt）+ 学术 VQA 数据**：仅明确指令输出格式并引入 VQAv2/GQA/A-OKVQA/OCR-VQA，就让 MME 感知分从初代基线的 **1197.0 跃升至 1323.8（+126.8 分）**，且未损害 LLaVA-Bench 开放长对话表现；
- **单层线性投影 $\to$ 两层 MLP + ShareGPT 文本混训**：非线性映射进一步强化了跨模态特征对齐，多基准平均提升 2～5 个百分点；
- **分辨率 $224\text{px} \to 336\text{px}$（576 token）**：这是细粒度任务的最大推手——文字密集的 TextVQA 与综合感知 MME 大幅跳涨，证明“把眼睛分辨率提上去”比调连接器层数更直接；
- **语言基座 7B $\to$ 13B（Vicuna-v1.5）**：在推理密集的 MM-Vet（$30.5 \to 35.4$）与 MMBench（$64.3 \to 67.7$）上稳定增益 1.5～5 分。

### 2. 与同期开源旗舰模型的主表横向对比（原文 Table 1 / Table 5）

| 模型 | LLM 规模 | 预训练 / 指令样本量 | 视觉 token 数 | VQAv2 | GQA | TextVQA | ScienceQA-IMG | POPE (幻觉) | MME (感知) | MMBench | MM-Vet |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BLIP-2 | Vicuna-13B | 129M / — | 32 | 65.0 | 41.0 | 42.5 | 61.0 | 85.3 | 1293.8 | — | 22.4 |
| InstructBLIP | Vicuna-13B | 129M / 1.2M | 32 | — | 49.5 | 50.7 | 63.1 | 78.9 | 1212.8 | 36.0 | 25.6 |
| Qwen-VL-Chat | Qwen-7B | 1.4B / 50M | 256 | 78.2 | 57.5 | **61.5** | 68.2 | — | 1487.5 | 60.6 | — |
| **LLaVA-1.5-7B** | Vicuna-1.5-7B | **0.56M / 0.67M** | 576 | 78.5 | 62.0 | 58.2 | 66.8 | **85.9** | 1510.7 | 64.3 | 30.5 |
| **LLaVA-1.5-13B** | Vicuna-1.5-13B | **0.56M / 0.67M** | 576 | **80.0** | **63.3** | 61.3 | **71.6** | **85.9** | **1531.3** | **67.7** | **35.4** |

- **数据效率与架构胜负手**：LLaVA-1.5-7B/13B 的总训练样本量不到 Qwen-VL 的 **1/1000**、不到 InstructBLIP 的 **1/100**，却在 GQA（63.3 vs 49.5）、MMBench（67.7 vs 60.6）和 MM-Vet（35.4 vs 25.6）上大幅领先；同时在 POPE 物体幻觉基准上从 InstructBLIP 的 78.9 回升至 **85.9**（论文指出过长的合成细节描述数据会诱发幻觉，而混入边界框与短答事实数据有效抑制了无中生有）。此外，论文发现仅在单图上训练的 LLaVA-1.5 甚至涌现出初步的零样本多语言指令理解能力（MMBench-CN 达 63.6）。

---

## 失效边界与工程代价

1. **576 个视觉 token 的实时推理延迟**：不压缩视觉 token 换来了空间细节，但也让 LLM 每次前向预填充必须吞下 576 个视觉向量（单张 A100 上首 token 延迟约 0.5–0.8 秒）。在具身机器人闭环动作控制（通常要求 10–30 Hz，单步预算 < 33–100 ms）中开销过重，因此下游 [OpenVLA](/papers/openvla/) 等模型在继承该架构时往往需严格限制输入分辨率（如 $224 \times 224 \to 256$ token）或引入并行解码（[OpenVLA-OFT](/papers/openvla-oft/)）。
2. **$336 \times 336$ 方形填充对宽幅/高清画面的失真**：遇到自动驾驶宽屏相机（16:9 / 3:1）、A4 文档扫描件或密集小字屏幕截图时，强制缩放到 $336 \times 336$ 不仅浪费大量上下填充黑边 token，有效像素仍不足以辨认毫米级纹理或小字号文本——这直接催生了后续动态分块（AnyRes / [InternVL 2.5](/papers/internvl-2-5/)）与原生可变分辨率编码器（[Idefics2](/papers/idefics-2/) / [Pixtral 12B](/papers/pixtral-12b/)）。
3. **单图输入硬限制与长程时序缺失**：Stage 2 训练序列中每条样本最多只含 1 张图，若同时喂入多张图（如机械臂“第三人称全局相机 + 腕部特写相机”或历史连续帧），模型因未见过跨图位置关系而性能骤降（后续由 [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/) 补齐）。
4. **二维归一化框缺乏真实三维物理尺度**：虽然混入 RefCOCO 赋予了 2D 框定位能力，但模型完全不知道深度与刚体遮挡物理约束，且在 POPE 上仍有约 14% 的假阳性幻觉率；训练集中包含 GPT-4 合成子集与学术非商用数据集，商业闭源落地需替换合规数据源。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)**，是“极简 MLP 投影 + 全参数/LoRA 微调 LLM”终结 2023 年跨模态连接器复杂度之争的决定性文献。
- **横向方法论印证**：后续 [Idefics2](/papers/idefics-2/) 的严格单变量消融进一步从实验上解释了 LLaVA-1.5 为何胜出——当放开骨干网络微调时，全自回归拼接架构显著优于 Flamingo 式的交叉注意力，区别仅在于是否引入可学习池化压缩 token 数。
- **下游演进与具身衔接**：
  - **高分辨率与多模态统一线**：LLaVA-1.5 $\rightarrow$ [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/) / [LLaVA-OneVision](/papers/llava-onevision/) / [DeepSeek-VL](/papers/deepseek-vl/) / [InternVL 2.5](/papers/internvl-2-5/)；
  - **具身 VLA 动作控制线**：直接连接 **[Ch11: RT-1 与 RT-2](../guide/ch11-rt1-rt2.md)** 与 **[Ch12: OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)**——[OpenVLA](/papers/openvla/)（Prismatic-7B 基座）正是验证了 LLaVA-1.5 的两层 MLP 无损空间投影方案在机器人精细抓取上显著优于 Q-Former 类重采样架构。

---

## 原文信息

- **论文标题**：Improved Baselines with Visual Instruction Tuning
- **作者**：Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee（University of Wisconsin–Madison, Microsoft Research）
- **发表会议**：CVPR 2024（arXiv 初版 2023 年 10 月）
- **论文与代码**：[arXiv:2310.03744](https://arxiv.org/abs/2310.03744) ｜ [项目主页](https://llava-vl.github.io) ｜ [GitHub](https://github.com/haotian-liu/LLaVA)

```bibtex
@inproceedings{liu2024improved,
  title     = {Improved Baselines with Visual Instruction Tuning},
  author    = {Liu, Haotian and Li, Chunyuan and Li, Yuheng and Lee, Yong Jae},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
}
```
