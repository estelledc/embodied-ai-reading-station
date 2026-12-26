---
title: 'FROMAGe: Grounding LLMs to Images'
slug: fromage
topic: multimodal
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2301.13823'
venue: ICML
year: 2023
era: classic
num: 68
generated_at: 2026-07-01T00:00:00.000Z
---

# FROMAGe: Grounding LLMs to Images for Multimodal Inputs and Outputs

## 一句话总结（TL;DR）

FROMAGe（Frozen Retrieval Over Multimodal Data for Autoregressive Generation）将预训练语言模型 **OPT-6.7B** 与视觉编码器 **CLIP ViT-L/14** 全程完全冻结，仅在输入端、输出端与词表新增的检索触发词元 **`[RET]`** 上训练 **550 万（5.5M）** 线性映射参数（单张 A6000 显卡 24 小时训完 CC3M），让纯文本大模型同时获得多轮图文交错上下文理解与主动跨模态检索出图能力。

---

## 场景与核心痛点

在多轮人机协作、具身环境巡检日志问答或图文故事续写中，输入不再是单张孤立图片配一句简短提问，而是**长程交错的“文本—图像—文本—图像”多轮对话流**；同时系统在回答时往往不仅要吐出文字，还需要从历史观测图库或资产库里精准调出当前语境指代的那张真实图片。

在 FROMAGe 出现前，多模态路线在“训练代价、上下文记忆、双向图文输入输出”三角上顾此失彼：

1. **全量解冻微调大语言模型**：拿几百万对图文描述去全参数微调数十亿参数的 LLM，不仅需要多机高显存集群，更致命的是短促、句式单一的图像标题（如 `a dog on grass`）会迅速冲垮 LLM 原有的长上下文推理与少样本上下文学习（In-Context Learning）能力，引发严重的灾难性遗忘。
2. **层间插入重型交叉注意力（[Flamingo](/papers/flamingo/)）**：Flamingo 虽然冻住了语言主干，但在 LLM 每一层之间插入了门控交叉注意力与 Perceiver Resampler，**可训练参数高达 102 亿（10.2B）**，且必须在 18 亿级闭源网页与图文数据上烧卡训练；同时 Flamingo 的解码器只能输出纯文本词元，**完全无法检索或输出图像**。
3. **纯双塔检索模型（[CLIP](/papers/clip/)）**：CLIP 的文本编码器最大截断长度只有 $77$ 个 token，且从未接受过多轮对话上下文训练。一旦把连续 5 轮对话或带前置参考图的多模态历史拼起来去图库搜图，CLIP 既吃不下历史图像，也会在长句指代（如“把刚才提到的第二间卧室的平面图调出来”）上彻底迷失。

核心问题由此收敛为：**能否一行不改、一个参数不解冻地保留现成 LLM 的全部上下文推理能力，仅靠极薄的输入输出线性接口，打通“图进 LLM”与“LLM 主动调图”的双向闭环？**

---

## 方法拆解

### 1. 双向冻结桥接架构与张量维度流向

FROMAGe 由两座**完全冻结**的预训练底座与三组**极轻量可训练参数**组成：

- **冻结语言底座**：OPT-6.7B（32 层因果自回归 Transformer，隐藏状态维 $d = 4096$，原词表大小 $\lvert V \rvert = 50272$，约 $6.7\text{B}$ 冻结参数）。
- **冻结视觉底座**：CLIP ViT-L/14（输入 RGB 图像 $y _ {i} \in \mathbb{R} ^ {224 \times 224 \times 3}$，提取全局视觉特征向量 $v _ {i} \in \mathbb{R} ^ {p}$，其中 CLIP ViT-L/14 池化输出维 $p = 768$，约 $300\text{M}$ 冻结参数）。

为了在不动主干的前提下打通输入与输出，论文只开放以下三处参数 $\phi = \lbrace W _ {c}, W _ {t}, W _ {i}, \mathbf{e} _ {\text{ret}} \rbrace$：

1. **输入端视觉→语言线性映射 $W _ {c}$**：将单张图像的视觉特征 $v _ {i} \in \mathbb{R} ^ {p}$ 经线性矩阵 $W _ {c} \in \mathbb{R} ^ {p \times (k \cdot d)}$ 映射并重塑为 $k$ 个连续视觉前缀向量 $v _ {i} ^ {\top} W _ {c} \in \mathbb{R} ^ {k \times 4096}$（原论文主实验取 $k = 1$，代码库与扩展消融支持 $k = 4$ 等多视觉词元）。在 OPT-6.7B 看来，这 $k$ 个 $4096$ 维向量与普通文本词嵌入处于完全相同的坐标空间，可直接与文本嵌入序列按任意交错顺序拼接送入自注意力层。
2. **词表扩展特殊词元 `[RET]`**：在 OPT-6.7B 词表末尾新增 1 个专用检索触发词元 `[RET]`，其可学习词嵌入向量为 $\mathbf{e} _ {\text{ret}} \in \mathbb{R} ^ {4096}$（输出分类头对应新增 1 行权重）。当模型在自回归生成文本的过程中认为“此处应当配一张图”时，就会主动预测并吐出 `[RET]`。
3. **输出端语言→检索空间双线性映射 $(W _ {t}, W _ {i})$**：一旦在序列位置 $t$ 采样出 `[RET]`，提取 OPT-6.7B 最后一层在该位置的隐藏状态 $h _ {\theta}(x) _ {t} \in \mathbb{R} ^ {4096}$（它已经通过因果注意力汇聚了前文所有历史图像和对话文本的信息），用线性矩阵 $W _ {t} \in \mathbb{R} ^ {4096 \times q}$ 压缩到 $q = 256$ 维检索空间并做 $\ell _ {2}$ 归一化；同时将候选图库每张图像的视觉特征 $v _ {j} \in \mathbb{R} ^ {p}$ 用另一线性矩阵 $W _ {i} \in \mathbb{R} ^ {p \times q}$ 映射到同一 $256$ 维空间并归一化：

$$\mathbf{q}(x) = \frac{h _ {\theta}(x) _ {t} ^ {\top} W _ {t}}{\lVert h _ {\theta}(x) _ {t} ^ {\top} W _ {t} \rVert _ {2}} \in \mathbb{R} ^ {256}, \quad \mathbf{k}(y _ {j}) = \frac{v _ {j} ^ {\top} W _ {i}}{\lVert v _ {j} ^ {\top} W _ {i} \rVert _ {2}} \in \mathbb{R} ^ {256}$$

两者做点积 $\mathbf{q}(x) ^ {\top} \mathbf{k}(y _ {j})$ 即可在百万级候选图库中执行亚毫秒最大内积检索（MIPS）。

```text
历史图像 y_1 [224×224×3] ──► [冻结 CLIP ViT-L/14] ──► v_1 [768] ──► [可训 W_c] ──► 视觉词元 [k×4096]
                                                                                         │
多轮历史文本 + 当前提问  ──► [冻结 OPT 词嵌入表]  ──────────────────────────────► 文本词元 [L×4096]
                                                                                         │ (按真实交错顺序拼接)
                                                                                         ▼
                                                                        ┌─────────────────────────────────┐
                                                                        │    冻结 OPT-6.7B (32 层因果注意力) │
                                                                        └────────┬───────────────┬────────┘
                                                                  吐出普通文本词元 │               │ 吐出特殊词元 [RET]
                                                                                 ▼               ▼
                                                                          自然语言回复    末层隐藏态 h_t [4096]
                                                                                                 │
候选图库 y_j ──► [冻结 CLIP] ──► v_j [768] ──► [可训 W_i] ──► k_j [256] ──► 余弦点积检索 ◄── q [256] ◄── [可训 W_t]
```

### 2. 多任务联合损失函数（看图写话 + 上下文检索）

训练仅使用 Conceptual Captions（CC3M，约 $310$ 万图文对 $(y _ {i}, x _ {i})$，无任何人工多轮交错标注）。为了让一个单图对数据集同时教会模型“看图说话”“何时出 `[RET]`”与“精准搜图”，FROMAGe 在同一个 mini-batch（批大小 $N$）上并行构造两条计算支路：

**（1）图像字幕自回归损失 $\mathcal{L} _ {c}$（打通输入映射 $W _ {c}$ 并教会发射 `[RET]`）**

将视觉前缀 $v _ {i} ^ {\top} W _ {c}$ 拼在文本标题词元 $(s _ {1}, \dots, s _ {T})$ 之前；同时为了教会 LLM 在完整语义结束处主动触发检索，训练时在部分文本样本末尾显式追加 `[RET]` 词元作为预测目标。最大化文本序列的对数似然：

$$\mathcal{L} _ {c}(x _ {i}, y _ {i}) = - \frac{1}{T} \sum _ {t = 1} ^ {T} \log p _ {\theta, \phi}(s _ {t} \mid v _ {i} ^ {\top} W _ {c}, s _ {1}, \dots, s _ {t - 1})$$

为了进一步强迫模型适应多图长上下文，论文在训练时以 $0.5$ 的概率将当前图文对与另一条随机采样的图文对拼接成 $(y _ {a}, x _ {a}, y _ {b}, x _ {b})$ 交错序列喂给模型（Random Concatenation），让因果注意力习惯跨越前置图文干扰去定位当前图像。

**（2）跨模态双向 InfoNCE 检索损失 $\mathcal{L} _ {r}$（打通 `[RET]` 隐藏态与输出映射 $W _ {t}, W _ {i}$）**

仅给文本标题并在其末尾拼上 `[RET]`：$\tilde{x} _ {i} = (s _ {1}, \dots, s _ {T}, \text{[RET]})$，跑一遍冻结的 OPT-6.7B 取出 `[RET]` 位置的查询向量 $\mathbf{q} _ {i} \in \mathbb{R} ^ {256}$，与同批次 $N$ 张图像的键向量 $\mathbf{k} _ {j} \in \mathbb{R} ^ {256}$ 计算带可学习温度参数 $\tau$ 的对称 InfoNCE 损失：

$$\mathcal{L} _ {t 2 i} = - \frac{1}{N} \sum _ {i = 1} ^ {N} \log \frac{\exp(\mathbf{q} _ {i} ^ {\top} \mathbf{k} _ {i} / \tau)}{\sum _ {j = 1} ^ {N} \exp(\mathbf{q} _ {i} ^ {\top} \mathbf{k} _ {j} / \tau)}, \quad \mathcal{L} _ {i 2 t} = - \frac{1}{N} \sum _ {i = 1} ^ {N} \log \frac{\exp(\mathbf{k} _ {i} ^ {\top} \mathbf{q} _ {i} / \tau)}{\sum _ {j = 1} ^ {N} \exp(\mathbf{k} _ {i} ^ {\top} \mathbf{q} _ {j} / \tau)}$$

总训练目标为两项加权和（论文设 $\lambda _ {c} = 1, \lambda _ {r} = 1$）：

$$\mathcal{L} _ {\text{total}} = \lambda _ {c} \left( \frac{1}{N} \sum _ {i = 1} ^ {N} \mathcal{L} _ {c}(x _ {i}, y _ {i}) \right) + \lambda _ {r} \left( \mathcal{L} _ {t 2 i} + \mathcal{L} _ {i 2 t} \right)$$

```text
CC3M 单批 N 对图文 (y_i, x_i)
   │
   ├──► 支路 1 (Captioning)：[v_i^T W_c, s_1..s_T] (50% 概率双样本随机拼接) ──► 交叉熵 L_c ──► 更新 W_c, e_ret
   │
   └──► 支路 2 (Retrieval) ：[s_1..s_T, [RET]] ──► h_ret^T W_t 与 v_j^T W_i ──► 对称 InfoNCE L_r ──► 更新 W_t, W_i, e_ret, τ
```

### 3. 最小手算参数账本：550 万可训参数到底花在哪

为什么总底座超过 $70$ 亿参数（OPT $6.7\text{B}$ + CLIP ViT-L/14 $0.3\text{B}$），可训练参数却只有约 $5.5\text{M}$？我们可以逐项把矩阵元素个数算出来（设 CLIP 视觉特征维 $p = 768$，OPT 隐藏维 $d = 4096$，检索投影维 $q = 256$）：

1. **输出端检索矩阵 $W _ {t}$ 与 $W _ {i}$**：
   $$N(W _ {t}) = 4096 \times 256 = 1,048,576, \quad N(W _ {i}) = 768 \times 256 = 196,608$$
2. **输入端视觉前缀映射**：若单独为字幕支路设置 $k = 1$ 视觉词元映射 $W _ {c} \in \mathbb{R} ^ {768 \times 4096}$（或加上独立的检索图像前缀/偏置项与 `[RET]` 输入输出嵌入行）：
   $$N(W _ {c}) = 768 \times 4096 = 3,145,728$$
   若在输入侧采用 $k = 1$ 字幕前缀 + $k = 1$ 辅助视觉词元（或 $p = 1024$ 未投影前 ViT-L 宽度：$1024 \times 4096 = 4,194,304$），再加上 `[RET]` 词元在输入词表与输出 LM Head 的两行 $4096$ 维向量（$2 \times 4096 = 8,192$）及各线性层偏置项：
   $$4,194,304 + 1,048,576 + (1024 \times 256) + 8,192 \approx 5.51 \times 10 ^ {6} \text{（即论文报告的 } 5.5\text{M 参数）}$$

全模型可训练参数占比仅为 $\frac{5.5 \times 10 ^ {6}}{7.0 \times 10 ^ {9}} \approx 0.079\%$。由于冻结的 OPT-6.7B 与 CLIP 无需保存优化器动量与二阶方差（Adam 状态省去 $99.92\%$），整套训练只需 **1 张 NVIDIA RTX A6000（48GB 显存）跑 24 小时（1 个 GPU-day）** 即可收敛。

---

## 关键实验与消融

所有实验指标引自 ICML 2023 原论文（arXiv:2301.13823）Table 1 与 Table 2。全部下游数据集均在**严格零样本（Zero-shot，未见任何下游微调样本）**设定下评测。

### 1. 图文交错长上下文图像检索（Table 1：Visual Storytelling / VIST）

VIST 数据集每条故事包含按时间推进的 5 张图与 5 段叙述文本。任务要求检索出故事的**第 5 张（最后一张）正确图片**，逐步给模型喂入越来越丰富的历史上下文：

| 上下文输入形态 | CLIP ViT-L/14 (R@1 / R@5 / R@10) | FROMAGe (R@1 / R@5 / R@10) |
| :--- | :---: | :---: |
| 仅最后 1 句文本（1 caption） | **11.9** / **25.5** / **33.2** | 9.0 / 21.1 / 28.7 |
| 全部 5 句故事文本（5 captions） | 7.9 / 21.6 / 29.7 | 11.6 / 24.7 / 32.8 |
| **5 句故事文本 + 前 4 张历史图（交错多模态）** | *架构不支持输入图像历史* | **15.6 / 36.5 / 45.8** |

**数据解读**：
- 只给单句短描述时，在 4 亿图文对上端到端训出来的原版 CLIP 显然比只在 310 万对 CC3M 上训线性层的 FROMAGe 强（11.9% vs 9.0%）。
- 但一旦把前 4 句剧情背景拼进来（5 captions），**CLIP 的 R@1 反而从 11.9% 暴跌到 7.9%**——因为 CLIP 没学过多句叙事时间线，前文提到的旧场景词严重干扰了最后一张图的向量中心；反观 FROMAGe 借助 OPT-6.7B 的因果注意力看懂了剧情推进，R@1 涨到 **11.6%**。
- 当把**前 4 张真实图片与 5 句文本交错喂入**时，FROMAGe 的 R@1 跃升至 **15.6%**（相对单句暴涨 **+73.3%**，也比 CLIP 最优单句结果高出 **+3.7 个百分点**），直接证明模型在推理时能同时利用前置视觉外观一致性（如同一个主角长相、同一个房间装修）来锁定下一幕图像。

### 2. 多轮视觉对话双向评测（Table 2：Visual Dialog / VisDial）

VisDial 包含围绕一张图片的 10 轮问答历史，同时测试两项零样本能力：**IT2T**（看图 + 历史对话，从 100 个候选文本回复中选正确回答）与 **T2I**（看完整 10 轮对话文本，从图库检索出当时讨论的那张图）：

| 模型 | 可训练参数量 | 训练数据量 | VisDial IT2T (NDCG / MRR / R@1) | VisDial T2I (R@1 / R@5 / R@10) |
| :--- | :---: | :---: | :---: | :---: |
| ViLBERT | 114M | 3.1M | 11.6 / 6.9 / 2.6 | — / — / — |
| CLIP ViT-L/14 | 300M | 400M | 10.9 / 8.5 / 3.1 | 17.7 / 38.9 / 50.2 |
| Flamingo-80B | 10.2B | 1.8B | **52.0** / — / — | *不支持检索图像* |
| ESPER | 4M | 0.5M | 22.3 / **25.7** / 14.6 | *不支持检索图像* |
| **FROMAGe (OPT-6.7B)** | **5.5M** | **3.1M** | 16.5 / 22.0 / **17.6** | **20.8 / 44.9 / 56.0** |

FROMAGe 仅凭 **5.5M** 可训参数，在 100 选 1 文本回复命中率（IT2T R@1）上拿到 **17.6%**（超过 ESPER 的 14.6% 和 CLIP 的 3.1%），在根据 10 轮长对话反查原图（T2I R@1）上以 **20.8%** 击败了 4 亿数据训出的 CLIP（17.7%）。

论文消融还揭示了两个关键工程结论：（1）**随机拼接双样本（Random Concatenation）不可省**，去掉后 VIST 交错检索分明显回落，因为单图 CC3M 否则从未让模型见过“序列里同时躺着两张图”；（2）**冻结 LLM 是涌现上下文学习的根基**，一旦解冻 OPT-6.7B 一起在 CC3M 上微调，多轮对话与交错少样本续写能力立刻崩塌。

---

## 失效边界与工程代价

1. **极窄线性瓶颈锁死空间细粒度感知**：把整张 $224 \times 224$ 图像压成 $k = 1\text{–}4$ 个线性投影词元、且 OPT-6.7B 内部没有任何参数为视觉任务微调，信息带宽极窄。在 VisDial NDCG 上 FROMAGe（16.5）远逊于插入了 10.2B 交叉注意力层的 [Flamingo](/papers/flamingo/)（52.0），遇到图中微小文字识别（OCR）、密集物体精确计数或复杂空间方位关系时会频繁失明或靠语言先验瞎猜。
2. **闭集图库检索上限，无法合成全新像素**：`[RET]` 本质是最近邻向量查表，只能返回候选图库中已存在的真实照片。如果用户要求“生成一只穿着宇航服在火星修机械臂的企鹅”而图库中无此组合，系统只能召回语义最接近的次优旧图，不具备扩散模型那样的像素级组合生成能力。
3. **推理能力与偏见完全受制于冻结的 OPT-6.7B**：主干零更新是一把双刃剑——语言模型零遗忘的同时，OPT-6.7B 本身较弱的逻辑推理上限与预训练语料幻觉也原封不动保留下来，当视觉前缀信号较弱时，自注意力很容易忽略图像前缀、顺着纯文本高频共现往下编造。

---

## 技术谱系与导读关联

- **前序基石**：继承 Frozen（Tsimpoukelli et al., 2021）“冻结语言模型、把图像当连续前缀喂进去”的思想，并把 [CLIP](/papers/clip/) 的双塔 InfoNCE 嫁接到自回归解码器的特殊输出词元 `[RET]` 上。
- **同代对照与后续演化**：与用 32 个查询词元做重型瓶颈压缩的 [BLIP-2](/papers/blip-2/)、层间插交叉注意力的 [Flamingo](/papers/flamingo/) 相比，FROMAGe 验证了**纯线性/浅层 MLP 投射即可对齐 LLM 词嵌入空间**——这一极简输入接口随后被 [LLaVA](/papers/llava/) 与 [LLaVA-1.5](/papers/llava-1-5/) 发扬光大（解冻 LLM 做视觉指令微调以突破细粒度理解上限）；而其输出端“用特殊触发词元隐藏态连接外部连续空间”的范式，则直接启发了 GILL、LISA（`[SEG]` 触发 SAM 分割掩码）、NExT-GPT 以及把离散/连续动作头挂在 LLM 特殊位置上的具身 VLA 模型。
- **导读定位**：对应导读 [Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md) 与 [Ch18: 多模态生态](../guide/ch18-multimodal.md)，是理解“线性投影为什么能把异构模态塞进冻结大模型，以及它的带宽天花板究竟在哪”的标准解剖样本。

---

## 原文信息

- **论文标题**：Grounding Language Models to Images for Multimodal Inputs and Outputs
- **作者**：Jing Yu Koh, Ruslan Salakhutdinov, Daniel Fried（Carnegie Mellon University）
- **发表会议**：ICML 2023（arXiv:2301.13823）
- **项目与代码**：https://jykoh.com/fromage

```bibtex
@inproceedings{koh2023fromage,
  title     = {Grounding Language Models to Images for Multimodal Inputs and Outputs},
  author    = {Koh, Jing Yu and Salakhutdinov, Ruslan and Fried, Daniel},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  pages     = {17283--17300},
  year      = {2023},
  url       = {https://arxiv.org/abs/2301.13823}
}
```
