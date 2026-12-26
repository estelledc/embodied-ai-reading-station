---
title: "Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling"
slug: internvl-2-5
topic: vlm-foundation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2412.05271"
venue: arXiv
year: 2024
era: frontier
num: 138
generated_at: 2026-07-01
---

# InternVL 2.5: Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling

## 核心贡献（TL;DR）

InternVL 2.5 将**模型规模（1B–78B 七档阶梯）、数据质量过滤与测试时思维链扩展（Test-Time Scaling）**三根轴协同推至极限，使开源多模态大模型**首次在大学多学科综合基准 MMMU 上突破 70 分大关（70.1%，领先 Qwen2-VL-72B 5.6 分）**。工程机制上，它砍掉了初代沉重的 QLLaMA 中间件，采用 **`InternViT + Pixel Unshuffle (4× 空间无损折叠) + 两层 MLP + LLM`** 统一架构，通过**动态 $448 \times 448$ 宽高比切块**将每块视觉 token 从 1,024 压至 **256**，提出**平方根平均（Square Averaging, $w _{i} = 1 / \sqrt{l _{i}}$）词元损失重加权公式**消除长短回答梯度偏置，并实证揭示了“**6B 大视觉塔可节省约 90% 多模态训练 token**”与“**几千条复读噪声即可摧毁测试时思维链推理**”两条关键工程铁律。

---

## 场景与核心痛点

在多模态基础模型向高难度科学图表解析、复杂操作场景长程规划与工业质检落地时，模型既要能一字不漏地看清 4K 画面里的微小刻度和文本，又要在面对跨步骤难题时具备严密的多步逻辑推演能力。

在 InternVL 2.5（2024 年 12 月）发布前，开源多模态路线卡在三个实质障碍上：

1. **初代架构冗余与高清切块 Token 爆炸**：初代 [InternVL](/papers/internvl/) 拖着 8B 的 QLLaMA 中间件且分辨率仅 $336\text{px}$；若直接上高分辨率动态切块（例如把一张 4K 图切成 12 块 $448 \times 448$ 子图），每块按 $14 \times 14$ patch 会吐出 $32 \times 32 = 1{,}024$ 个 token，单张图累计超过 $13{,}000$ 个视觉 token，训练与在线推理根本吃不消。
2. **混合指令训练中的“长短序列梯度打架”**：现代多模态训练集同时混有**单字/短词回答**（如 VQAv2、OCR 识别，`l = 1~5` 个 token）与**数百字的多步思维链推导**（如几何证明、代码生成，`l = 300~800` 个 token）。传统按 token 平均损失会让长思维链垄断梯度、压垮短答准确率；按样本平均损失又会大幅稀释长回答中每个 token 的梯度，诱发长文逻辑断裂。
3. **测试时推理（CoT）频繁陷入死循环复读**：社区尝试把 OpenAI o1 式的测试时思维链搬到开源 VLM 时，经常遇到模型写到一半开始无限重复同一句话、最终耗尽上下文窗口崩溃——此前鲜有工作定位出这是微调数据中极少量特定分布脏样本引发的中毒效应。

---

## 方法拆解

### 1. 动态 $448 \times 448$ 高分辨率切块与 Pixel Unshuffle $4\times$ 压缩（§2.1）

InternVL 2.5 全面收敛至极简的 **`ViT–MLP–LLM`** 三段式架构（小模型 1B/2B/4B/8B 配蒸馏版 **InternViT-300M**；中大模型 26B/38B/78B 配 **InternViT-6B** [去除了顶层后实际 45 层、5.5B 参数，隐藏维 $D = 3200$]；语言塔按规模选用 InternLM2.5 或 Qwen2.5）：

```
任意分辨率输入图 I (例如 1344×896, 宽高比 3:2)
        │
        ├─► 1. 动态宽高比匹配: 选最佳网格 (m=3, n=2) ──► 切为 6 张 448×448 局部块
        └─► 2. 全局上下文保底: 原图直接缩放到 1 张 448×448 全局缩略图 (Thumbnail)
               (共计 m×n + 1 = 7 张 448×448 图像块并行进入 InternViT)
                                    │
                                    ▼
             [InternViT-300M / 6B] (patch 大小 14×14, 渐进对齐解冻)
               每块输出二维特征网格 F_k ∈ R^(32 × 32 × D)   (32×32 = 1,024 patches)
                                    │
                                    ▼
             [Pixel Unshuffle (缩放因子 r = 2)]  ★ 零参数空间-通道无损折叠
               将每 2×2 相邻空间格折入通道维: R^(32 × 32 × D) ──► R^(16 × 16 × 4D)
               展平为 16×16 = 256 个高密视觉向量 ∈ R^(256 × 4D)
                                    │
                                    ▼
             [2-Layer MLP Projector] (4D → d_LLM)
               每块固定输出 256 个视觉 tokens; 整图共 (m×n + 1) × 256 个 tokens
                                    │
                                    ▼ 拼入文本与多图/视频帧序列
             [InternLM2.5 / Qwen2.5 LLM (0.5B ~ 72B)] ──► 直接作答或 CoT + BoN 投票输出
```

- **动态网格切分与防失真随机 JPEG 增强**：给定最大切块数上限 $N _{\max}$（训练常规取 12，测试可扩至更高），预先枚举所有满足 $1 \le m \times n \le N _{\max}$ 的整数网格集合 $\mathcal{G} = \lbrace (m, n) \rbrace$，选取与原图宽高比最接近且不无谓浪费面积的 $(m, n)$，将原图缩放为 $(448m) \times (448n)$ 后切出 $m \times n$ 个局部 tile，并始终附带 $1$ 张 $448 \times 448$ 全局缩略图（单块 $1\times 1$ 时除外）以防丢失跨块全局构图；同时在训练期引入 **Random JPEG 压缩数据增强**（质量因子随机采样自 $[75, 100]$），消除模型对真实互联网有损压缩伪影的脆弱性。
- **Pixel Unshuffle 四倍压缩变换**：每张 $448 \times 448$ 图块经 $14 \times 14$ 切块得到 $32 \times 32 = 1{,}024$ 个空间特征 $\mathbf{F} \in \mathbb{R}^{32 \times 32 \times D}$。不同于双线性池化会抹平高频响应，Pixel Unshuffle（逆像素混洗，下采样率 $r = 2$）把每个 $2 \times 2$ 邻域内的 4 个向量无损拼接到通道维，再交给两层 MLP 统一降维至 $d _{\text{LLM}}$：
  $$\mathbf{U} = \text{PixelUnshuffle} _{r=2}(\mathbf{F}) \in \mathbb{R}^{16 \times 16 \times 4D}, \qquad \mathbf{H} _{v} = \text{MLP}\big(\text{Flatten}(\mathbf{U})\big) \in \mathbb{R}^{256 \times d _{\text{LLM}}}$$
- **最小算例（动态切块 + Pixel Unshuffle 的 Token 账本）**：
  - 输入一张 $1344 \times 896$ 的高清工业仪表或文档图：匹配到 $m = 3, n = 2$（因为 $1344 / 448 = 3,\; 896 / 448 = 2$，像素 $1:1$ 零缩放损失！），产生 $3 \times 2 = 6$ 张局部图块 + $1$ 张全局缩略图 $= 7$ 张 $448 \times 448$ 视图。
  - 若不做 Pixel Unshuffle，总视觉 token 为 $7 \times 1{,}024 = 7{,}168$ 个；经过 $r = 2$ 的 Pixel Unshuffle 折叠后（在 InternViT-6B 上通道从 $3200$ 折为 $4 \times 3200 = 12{,}800$ 后投影进 LLM），总视觉 token 骤降至 **$7 \times 256 = 1{,}792$ 个**——**序列长度立减 $4$ 倍，LLM 自注意力计算量下降 $16$ 倍，且原图 $1344 \times 896$ 的每一个像素特征都进入了 MLP 投影，没有任何空间插值抹平！**（若输入视频，单帧默认不切块仅占 **256 token**，或进一步缩至 **64 token**，从而在单次上下文内轻松吞下数十至上百帧视频。）

### 2. 平方根词元损失重加权公式（Square Averaging, §2.3）

设一个训练批次（或梯度累积步）中包含 $M$ 条样本，第 $i$ 条样本的目标回答序列共有 $l _{i}$ 个有效预测 token，第 $(i, t)$ 个目标 token 的交叉熵损失为 $\ell _{i,t} = -\log p _{\theta}(x _{i,t} \mid \mathbf{X} _{v}^{(i)}, \mathbf{x} _{i, <t})$。论文提出了由指数超参数 $p \in [0, 1]$ 控制的**统一词元重加权损失框架**，为第 $i$ 条样本中的**每一个目标 token** 分配权重 $w _{i} = \dfrac{1}{l _{i}^{p}}$：

$$w _{i} = \frac{1}{l _{i}^{p}}, \qquad \mathcal{L} _{\text{NTP}}(p) = \frac{\sum _{i=1}^{M} \sum _{t=1}^{l _{i}} w _{i} \,\ell _{i,t}}{\sum _{i=1}^{M} \sum _{t=1}^{l _{i}} w _{i}} = \frac{\sum _{i=1}^{M} l _{i}^{1-p} \,\bar{\ell} _{i}}{\sum _{i=1}^{M} l _{i}^{1-p}}, \quad \text{其中 } \bar{\ell} _{i} = \frac{1}{l _{i}}\sum _{t=1}^{l _{i}} \ell _{i,t}$$

对比三种指数取值下的物理梯度行为：
- **$p = 0$（Token Averaging，按词元平均）**：$w _{i} = 1$，每条样本的总损失权重正比于回答长度 $l _{i}^{1} = l _{i}$——长篇 CoT 样本完全淹没短答 VQA；
- **$p = 1$（Sample Averaging，按样本平均）**：$w _{i} = 1 / l _{i}$，每条样本总权重恒为 $l _{i}^{0} = 1$——长篇 CoT 中单个推理步骤的梯度被稀释 $l _{i}$ 倍，长文易退化；
- **$p = 0.5$（Square Averaging，InternVL 2.5 采用的平方根平均）**：
  $$w _{i} = \frac{1}{l _{i}^{0.5}} = \frac{1}{\sqrt{l _{i}}}, \qquad \text{样本级总有效权重 } \sum _{t=1}^{l _{i}} w _{i} = \sqrt{l _{i}}$$

- **最小算例（短答 OCR vs 长思维链数学题的梯度比重手算）**：
  - 假设同一批次里有一道 4 个 token 的仪表读数短答题 $A$（$l _{A} = 4$）和一道 400 个 token 的几何思维链推导题 $B$（$l _{B} = 400$，长度相差 $100$ 倍）：
    1. 按 **Token 平均（$p=0$）**：样本总梯度权重之比为 $400 : 4 = \mathbf{100 : 1}$，模型拼命迎合长文语气，把短答 VQA 也答成啰嗦长句；
    2. 按 **Sample 平均（$p=1$）**：样本总权重比为 $\mathbf{1 : 1}$，导致长题 $B$ 里每个关键推理符号分到的梯度只有短题 $A$ 单个词的 **$1 / 100$**；
    3. 按 **Square Averaging（$p=0.5$）**：每个 token 权重分别为 $w _{A} = 1/\sqrt{4} = 0.5$、$w _{B} = 1/\sqrt{400} = 0.05$，整条样本总有效权重之比为 $\sqrt{400} : \sqrt{4} = 20 : 2 = \mathbf{10 : 1}$——恰好取在两者的**几何均值**上，既保证长推理链有充足梯度，又不压垮短答精度！

### 3. 渐进式视觉塔复用、双层数据过滤与测试时扩展（§2.2–§2.4）

- **小模型先训好视觉塔、大模型直接热插拔复用**：三阶段训练（Stage 1 MLP 预热 $\to$ Stage 1.5 可选视觉塔增量知识学习 $\to$ Stage 2 全模型多任务指令微调）中，团队无需在昂贵的 78B 模型上从头磨合 InternViT-6B，而是先在 26B 等较小 LLM 上完成 Stage 1.5 高频域（多语种 OCR、数学图表）视觉塔精调，再把训熟的 InternViT-6B 直接迁移挂载到 Qwen2.5-72B 上做轻量对齐与 SFT，大幅削减旗舰训练开销。
- **双层数据清洗揪出“复读机毒药”**：团队构建了**数据源级质量配权 + 样本级 LLM 打分与启发式规则去噪**流水线，发现多模态长输出崩溃的罪魁祸首是训练语料中混入的**仅数千条循环重复模式异常样本**（例如 OCR 识别死循环或带无穷小数循环的劣质合成题）——彻底清除后，长思维链稳定性发生质变，并进一步通过 **MPO（Mixed Preference Optimization，混合偏好优化）** 与 **Best-of-N（BoN）采样投票** 解锁测试时算力扩展。

---

## 关键实验与消融

### 1. 大视觉塔的十倍数据效率与旗舰多学科突破（原文 Table 2–Table 5）

| 模型 | 总参数量 | 视觉编码器规模 | 多模态训练 Token 总量 | MMMU (val) | MMMU-Pro | MathVista (testmini) | MATH-Vision | DocVQA (test) | OpenCompass 综合分 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| InternVL2.5-1B | 0.9B | InternViT-300M | — | 40.9 | — | 47.0 | — | 84.8 | 54.5 |
| InternVL2.5-2B | 2.2B | InternViT-300M | — | 43.6 | — | 51.3 | — | 88.7 | 59.8 |
| InternVL2.5-4B | 3.7B | InternViT-300M | — | 52.3 | — | 60.5 | — | 91.6 | 65.1 |
| InternVL2.5-8B | 8.1B | InternViT-300M | — | 56.0 | 38.2 | 64.4 | — | 93.0 | 68.1 |
| InternVL2.5-26B | 25.5B | InternViT-6B | — | 60.0 | — | 67.7 | — | 94.0 | 71.3 |
| InternVL2.5-38B | 38.4B | InternViT-6B | — | 63.9 | — | 71.9 | — | **95.1** | 73.5 |
| Qwen2-VL-72B（同期开源最强） | 73B | 600M ViT | **~1.4T (1400B)** | 64.5 | 46.2 | 70.5 | 25.9 | **96.5** | — |
| **InternVL2.5-78B** | **78B** | **InternViT-6B (5.5B)** | **~120B (仅约 1/11!)** | **70.1** | **51.4** | **72.3** | **34.9** | **95.1** | **最高档** |
| GPT-4o（闭源对照） | 闭源 | 闭源 | 闭源 | 69.1 | 51.9 | 63.8 | 30.4 | 92.8 | — |

### 2. 三大科学发现与消融验证

1. **大视觉塔大幅节省下游对齐数据**：`Qwen2-VL-72B` 使用 600M 较小视觉塔，耗费了约 **1.4 万亿（1.4T）** 多模态训练 token；而配备 5.5B 强视觉底座的 `InternVL2.5-78B` 仅消耗 **约 1200 亿（120B）** 训练 token（不到前者的 **1/10**），就在 MMMU 上反超 **+5.6 分（70.1 vs 64.5）**，并在高难度视觉数学 MATH-Vision 上反超 **+9.0 分（34.9 vs 25.9）**。原因在于强视觉塔已经把复杂图形结构解耦到位，大幅减轻了后端 LLM 被迫用海量样本硬背视觉模式的负担。
2. **Square Averaging 与数据清洗收益**：消融证实采用 $p = 0.5$ 平方根重加权同时保住了短答 OCR/VQA 与长链数学推理精度；剔除重复异常样本并引入 MPO 后，思维链（CoT）推理在 MMMU 上稳定带来数个百分点的净增益。
3. **测试时扩展（Test-Time Scaling）的任务边界**：开启 CoT 多步草稿与 Best-of-N 评判后，多步逻辑密集的 **MMMU、MathVista、OlympiadBench 显著涨分**；但在“看一眼就认出文字或框位置”的纯粹感知任务（如通用 OCR、RefCOCO 视觉定位）上**增益几乎为零**——证明推理时额外算力只对存在多步演绎空间的问题有效。

---

## 失效边界与工程代价

1. **高分块 + 思维链推理彻底无缘实时高频闭环**：在具身机器人场景中，一张高清多块图像（如 1,792～3,328 个视觉 token）若再开启数百 token 的 CoT 自回归打草稿，单次响应延迟动辄数秒至十余秒。因此 InternVL 2.5 的测试时扩展**只能用于机器人异步慢系统（System 2 高层任务分解、故障复盘或离线轨迹标注）**，在板载快系统（System 1 实时动作输出）上必须选 **1B/2B/4B + InternViT-300M 轻量档、关掉切块与思维链**。
2. **小尺寸档位与 78B 旗舰能力落差显著**：虽然提供了 1B–8B 边缘友好型号，但换用 300M 视觉塔与小 LLM 后，1B/2B 档的 MMMU 分别回落至 40.9% / 43.6%（比 78B 低近 30 分），端侧部署仍面临“保帧率就要牺牲复杂物理常识”的硬权衡。
3. **纯二维图像块仍缺乏三维欧氏几何与动作动力学闭环**：尽管 Pixel Unshuffle 保住了极佳的 2D 边缘清晰度（DocVQA 达 95.1%），但它没有深度通道、相机位姿嵌入或物理接触力先验，直接猜三维遮挡后的精确距离或机械臂关节力矩仍会产生几何幻觉，需在下游嫁接 3D 编码器或连续扩散动作头（参见 **[Ch13: Diffusion Policy](../guide/ch13-diffusion-policy.md)**）。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 的开源规模化巅峰节点，验证了极简“ViT–MLP–LLM”架构在模型、数据与推理三轴协同扩展下的上限。
- **前后演进与横向对标**：
  - **家族演进**：由初代 [InternVL](/papers/internvl/) 砍掉 8B QLLaMA 瘦身而来，补齐了动态高分辨率、Pixel Unshuffle 与平方根损失重加权；
  - **2024 四大高分辨率流派对照**：Pixel Unshuffle $4\times$ 局部无损折叠（本篇）vs Higher AnyRes 双线性插值预算封顶（[LLaVA-OneVision](/papers/llava-onevision/)）vs SAM+SigLIP 双塔通道融合（[DeepSeek-VL](/papers/deepseek-vl/)）vs 原生 2D-RoPE 可变网格（[Pixtral 12B](/papers/pixtral-12b/)）；
  - **具身 VLA 下游底座**：其轻量档（InternVL2.5-1B/2B/4B/8B）凭借保留二维空间拓扑的 256-token Pixel Unshuffle 网格（避免了 [Idefics2](/papers/idefics-2/) 全局 Perceiver 丢失空间坐标的问题），已成为新一代国产开源机器人 VLA 策略（衔接 **[Ch12](../guide/ch12-openvla-vlas-mla.md)**）的高频选用视觉-语言骨干。

---

## 原文信息

- **论文标题**：Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- **作者**：Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, Lixin Gu, Xuehui Wang, Qingyun Li, Yimin Ren, Zixuan Chen, Jiapeng Luo, Jiahao Wang, Tan Jiang, Bo Wang, Conghui He, Botian Shi, Xingcheng Zhang, Han Lv, Yi Wang, Wenqi Shao, Pei Chu, Zhongying Tu, Tong He, Zhiyong Wu, Huipeng Deng, Jiaye Ge, Kai Chen, Kaipeng Zhang, Limin Wang, Min Dou, Lewei Lu, Xizhou Zhu, Tong Lu, Dahua Lin, Yu Qiao, Jifeng Dai, Wenhai Wang（OpenGVLab 上海人工智能实验室、清华大学、南京大学、商汤研究院等）
- **发表年份**：2024（arXiv:2412.05271）
- **论文与代码**：[arXiv:2412.05271](https://arxiv.org/abs/2412.05271) ｜ [GitHub](https://github.com/OpenGVLab/InternVL) ｜ [HuggingFace 模型集](https://huggingface.co/OpenGVLab/InternVL2_5-78B)

```bibtex
@article{chen2024internvl25,
  title   = {Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling},
  author  = {Chen, Zhe and Wang, Weiyun and Cao, Yue and Liu, Yangzhou and Gao, Zhangwei and Cui, Erfei and Zhu, Jinguo and Ye, Shenglong and Tian, Hao and Liu, Zhaoyang and others},
  journal = {arXiv preprint arXiv:2412.05271},
  year    = {2024}
}
```
