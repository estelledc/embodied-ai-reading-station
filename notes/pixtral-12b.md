---
title: "Pixtral 12B"
slug: pixtral-12b
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2410.07073"
venue: arXiv
year: 2024
era: frontier
num: 143
generated_at: 2026-07-01
---

# Pixtral 12B

## 核心贡献（TL;DR）

Pixtral 12B（Mistral AI，Apache 2.0 开源）彻底抛弃了预训练固定正方形 CLIP 的历史包袱，**从零训练了一个 4 亿参数的原生可变分辨率视觉编码器 `Pixtral-ViT`**，配合 120 亿参数的 `Mistral Nemo 12B`（128K 超长上下文）组成全自回归多模态模型。其核心架构创新包含三点：(1) 采用 **2D-RoPE（二维旋转位置编码）** 与块对角注意力掩码，无需填充黑边或切块拼接即可按图像**原始宽高比与任意分辨率**提取特征；(2) 在展平的视觉序列每一行末尾注入 **`[IMG_BREAK]`**、图像末尾注入 **`[IMG_END]`** 二维结构控制符，让 1D 自回归解码器精确还原任意长宽比的二维空间拓扑；(3) 在保住同级顶尖纯文本推理与代码能力（Text MT-Bench **7.68**）不退化的同时，以 12B 轻量规模在 MMMU（**52.5%**）、MathVista（**58.0%**）、ChartQA（**81.8%**）与 DocVQA（**90.7%**）上击败 Qwen2-VL-7B、Llama-3.2-11B 乃至参数量大 7.5 倍的组合式模型 Llama-3.2-90B。

---

## 场景与核心痛点

在实际的文档解析、GUI 桌面智能体与车载/机器人多相机系统中，输入图像的尺寸与长宽比千差万别：可能是一个 $160 \times 160$ 的小图标、一张 $256 \times 1024$ 的超宽前视全景车道图，或是一整页 $1024 \times 1024$ 的密集财务报表。

此前两条主流高分辨率路线各自带有明显的结构妥协：

1. **固定正方形缩放（CLIP / [LLaVA-1.5](/papers/llava-1-5/)）既浪费算力又毁细节**：把 $160 \times 160$ 小图标强行放大到 $384 \times 384$ 纯属空耗数倍视觉 token；而把长宽比 $4:1$ 的宽幅画面压进正方形，要么填充 75% 无效黑边，要么几何拉伸扭曲文字。
2. **网格硬切块方案（AnyRes / [LLaVA-OneVision](/papers/llava-onevision/) / [InternVL 2.5](/papers/internvl-2-5/)）存在接缝割裂**：把大图强行裁成若干个独立过 ViT 的 $384^2$ 或 $448^2$ 小方块，不仅需要额外附带一张全局缩略图兜底，跨切块边界的连续曲线、长表格横行或机械臂连杆在视觉编码阶段彼此看不见（只能在后端 LLM 里勉强缝合）。
3. **绝对二维位置编码外推脆弱**：传统 ViT 使用固定网格的可学习绝对位置编码，推理时一旦遇到训练未见过的长宽比，双线性插值容易引发空间频率失真。

Pixtral 12B 的解法是从源头重造“眼睛”：**用二维相对旋转位置编码（2D-RoPE）从零训练 `Pixtral-ViT`，让一张图该切多少行、每行多少列完全顺应原图自然尺寸，再用显式换行符 `[IMG_BREAK]` 把二维坐标语法直接教给语言模型。**

---

## 方法拆解

### 1. 400M 原生可变分辨率编码器 `Pixtral-ViT` 与块对角打包（§2.1）

`Pixtral-ViT` 是一个约 **400M 参数**、专为任意分辨率从零预训练的解码前视觉 Transformer，核心结构参数与标准 CLIP-ViT 的差异如下：

- **网络规格**：共 **24 层 Transformer Block**，隐藏层维度 $d _{v} = 1024$，前馈网络采用 **SwiGLU 门控激活**（中间维度 $4096$），图像切块大小（Patch Size）为 **$P = 16 \times 16$ 像素**，无 `[CLS]` 全局汇聚 token，层归一化采用 RMSNorm。
- **任意宽高比动态切块**：给定高宽为 $H \times W$ 的原始图像（最长边上限支持 $1024$ 像素，或总面积不超过 $1024 \times 1024$ 即最多 $4{,}096$ 个 patch，例如 $2048 \times 512$ 的超宽长图同样原生支持），直接通过二维卷积映射为 $R \times C$ 的二维特征网格：
  $$R = \left\lceil \frac{H}{16} \right\rceil, \quad C = \left\lceil \frac{W}{16} \right\rceil, \qquad \mathbf{Z} _{v} \in \mathbb{R}^{(R \cdot C) \times 1024}$$
- **零填充浪费的序列打包（Sequence Packing + Block-Diagonal Mask）**：同一批次（或同一条多图对话）中一张小图可能只有 $100$ 个 patch，另一张高清图有 $4{,}096$ 个 patch。`Pixtral-ViT` 不做图像级 padding，而是将多张不同尺寸图像的 patch 直接展平首尾相接成一条一维紧凑序列，并构造**二维块对角注意力掩码（Block-Diagonal Attention Mask）**——仅允许属于同一张图像内部的 patch 互相计算双向自注意力，跨图注意力权重严格屏蔽为 $-\infty$，实现 100% 有效算力利用率。

### 2. 二维旋转位置编码（2D-RoPE）数学公式（§2.1）

为了让 ViT 天然泛化到任意长宽比，Pixtral 将大语言模型的一维 RoPE 推广到二维图像网格坐标 $(r, c)$（其中行号 $r \in \lbrace 0, \dots, R-1 \rbrace$，列号 $c \in \lbrace 0, \dots, C-1 \rbrace$）。

设单个注意力头的特征维度为 $d _{h}$（偶整数），将位置 $(r, c)$ 处的查询向量 $\mathbf{q} \in \mathbb{R}^{d _{h}}$（同理键向量 $\mathbf{k}$）沿通道平分为前后两半：前 $d _{h}/2$ 维专门编码**行坐标（高度轴 $r$）**，后 $d _{h}/2$ 维专门编码**列坐标（宽度轴 $c$）**：

$$\mathbf{q} = \begin{bmatrix} \mathbf{q} _{\text{row}} \cr \mathbf{q} _{\text{col}} \end{bmatrix}, \quad \mathbf{q} _{\text{row}}, \mathbf{q} _{\text{col}} \in \mathbb{R}^{d _{h}/2}, \qquad \mathbf{R} _{\text{2D}}(r, c) = \begin{bmatrix} \mathbf{R} _{\text{1D}}(r) & \mathbf{0} \cr \mathbf{0} & \mathbf{R} _{\text{1D}}(c) \end{bmatrix}$$

其中每一半的 $\mathbf{R} _{\text{1D}}(m) \in \mathbb{R}^{(d _{h}/2) \times (d _{h}/2)}$ 是由 $d _{h}/4$ 个二维平面旋转子块组成的分块对角正交矩阵（频率基 $\theta _{i} = \Theta ^{-4(i-1)/d _{h}}$，$i = 1, \dots, d _{h}/4$）：

$$\mathbf{R} _{\text{1D}}(m) = \text{blockdiag} _{i=1}^{d _{h}/4} \begin{pmatrix} \cos(m\theta _{i}) & -\sin(m\theta _{i}) \cr \sin(m\theta _{i}) & \cos(m\theta _{i}) \end{pmatrix}$$

由此，任意两个图像块 $(r _{1}, c _{1})$ 与 $(r _{2}, c _{2})$ 旋转后的注意力内积严格满足**二维相对位移不变性**：

$$\big\langle \mathbf{R} _{\text{2D}}(r _{1}, c _{1})\mathbf{q},\; \mathbf{R} _{\text{2D}}(r _{2}, c _{2})\mathbf{k} \big\rangle = \mathbf{q} _{\text{row}}^{\top}\mathbf{R} _{\text{1D}}(r _{2} - r _{1})\mathbf{k} _{\text{row}} + \mathbf{q} _{\text{col}}^{\top}\mathbf{R} _{\text{1D}}(c _{2} - c _{1})\mathbf{k} _{\text{col}}$$

物理意义一目了然：**注意力分数只取决于两个 patch 在垂直方向隔了几行（$\Delta r = r _{2} - r _{1}$）、水平方向隔了几列（$\Delta c = c _{2} - c _{1}$）**——无论整张图是正方形 $32 \times 32$ 还是细长条 $64 \times 16$，相邻文字笔画与几何边缘的局部相对关系完全一致，无需任何插值近似。

### 3. `[IMG_BREAK]` / `[IMG_END]` 二维结构标记与 Token 算例（§2.2）

`Pixtral-ViT` 输出的 patch 向量经**两层 GELU MLP 适配器**（$1024 \to 5120$）投影进 `Mistral Nemo 12B` 解码器（隐藏维 $5120$，支持 **128K 上下文窗口**，采用 1D-RoPE）。这里藏着一个极其关键的几何歧义问题：

- **为什么一维展平必须加换行符？** 假设有一张 $512 \times 128$ 的横幅路牌图（切为 $8 \text{ 行} \times 32 \text{ 列} = 256$ 个 patch）和一张 $256 \times 256$ 的正方形图（切为 $16 \text{ 行} \times 16 \text{ 列} = 256$ 个 patch）。如果直接把 256 个视觉向量展平成一维序列喂给只用 1D-RoPE 的语言模型，**两张长宽比相差 4 倍的图在 LLM 眼里拥有完全相同的 256 长度一维位置索引**，LLM 根本不知道第 17 个 token 究竟是第一行继续往右走，还是已经折到了第二行开头！

Pixtral 通过插入两个与文本词表同维度的特殊可学习控制词元彻底消除这一歧义：在二维网格**前 $R-1$ 行的每一行末尾插入 `[IMG_BREAK]`**，在**最后一行（第 $R$ 行）末尾插入 `[IMG_END]`**（同时充当多图输入时的图像边界分隔符）：

```
原图尺寸 H×W ──► 切分为 R 行 × C 列二维网格 (R = ⌈H/16⌉, C = ⌈W/16⌉)
        │
        ▼  [Pixtral-ViT (400M, 24层, 2D-RoPE)] + [2-Layer GELU MLP (1024→5120)]
        │
        ▼  按行展平并注入二维结构标记:
  第 1 行:   [p_(1,1)] [p_(1,2)] ... [p_(1,C)] [IMG_BREAK]
  第 2 行:   [p_(2,1)] [p_(2,2)] ... [p_(2,C)] [IMG_BREAK]
   ...
  第 R 行:   [p_(R,1)] [p_(R,2)] ... [p_(R,C)] [IMG_END]
        │
        ▼  与多轮文本 token 任意交错拼接 (总预算共享 128,000 tokens 窗口)
  [Mistral Nemo 12B Decoder (1D-RoPE, GQA)] ──► 输出文本 / 代码 / 结构化 JSON
```

由此得到任意分辨率 $H \times W$ 图像送入 12B 语言解码器的**精确视觉 Token 总数公式**：

$$N _{\text{tokens}}(H, W) = \underbrace{R \cdot C} _{\text{图像块 tokens}} + \underbrace{(R - 1)} _{\text{行尾换行符}} + \underbrace{1} _{\text{图像结束符}} = R(C + 1) = \left\lceil \frac{H}{16} \right\rceil \left(\left\lceil \frac{W}{16} \right\rceil + 1\right)$$

- **最小算例（三种典型图像尺寸的精确 Token 账本手算）**：
  1. **小缩略图（$160 \times 160$）**：$R = 10, C = 10 \implies N _{\text{tokens}} = 10 \times (10 + 1) = \mathbf{110}$ 个 token（比固定 576 token 的 [LLaVA-1.5](/papers/llava-1-5/) 节省 **81%** 算力）；
  2. **同面积不同宽高比辨析**：
     - $256 \times 256$ 正方形图：$R = 16, C = 16 \implies 16 \times 17 = \mathbf{272}$ 个 token（含 15 个 `[IMG_BREAK]` + 1 个 `[IMG_END]`）；
     - $128 \times 512$ 宽幅环视图：$R = 8, C = 32 \implies 8 \times 33 = \mathbf{264}$ 个 token（含 7 个 `[IMG_BREAK]` + 1 个 `[IMG_END]`）——换行周期从每 16 格一断变为每 32 格一断，1D 语言模型瞬间看懂两者的二维几何差异！
  3. **满高清文档页（$1024 \times 1024$）**：$R = 64, C = 64 \implies 64 \times 65 = \mathbf{4{,}160}$ 个 token（$4{,}096$ 个视觉块 + $63$ 个换行符 + $1$ 个结束符）。在 **128K（131,072）上下文窗口**内，Pixtral 12B 一次对话可原汁原味吞下 **超过 30 页 $1024 \times 1024$ 高清扫描文档**或**上百张中等分辨率相机帧**。

---

## 关键实验与消融

论文强调评测协议的公开可复现性（指摘此前榜单混用不同 Prompt 与解析器导致分数虚高），在统一思维链/标准协议下评测了学术多模态基准，并开源了面向真实多轮图文指令交互的 **MM-MT-Bench**。

### 1. 多模态推理、文档图表与纯文本保持对比（原文 Table 1–Table 3）

| 评测基准 | 考察核心能力 | **Pixtral 12B** | Qwen2-VL-7B | LLaVA-OV-7B | Phi-3.5-Vision (4.2B) | 对标 Llama-3.2 (11B / 90B) 及闭源参考 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **MMMU** (CoT, val) | 大学多学科综合推理 | **52.5** | 47.6 | 45.1 | 38.3 | 越级击败同级 11B 及大 7.5 倍的 Llama-3.2-90B |
| **MathVista** (CoT, testmini) | 视觉几何与函数数学 | **58.0** | 54.4 | 36.1 | 39.3 | 同级开源第一，超越 Claude-3 Haiku / GPT-4o-mini 同设表现 |
| **ChartQA** (CoT, test) | 统计图表数值逻辑 | **81.8** | 38.6* | 67.1 | 67.7 | 原生不切块跨轴读取图表优势显著（*同显式 CoT 提示设定） |
| **DocVQA** (ANLS, test) | 扫描文档细粒度 OCR | **90.7** | **94.5** | 90.5 | 74.4 | 无切块接缝直读满页 A4 文档 |
| **VQAv2** (val) | 自然场景通用问答 | **78.6** | 75.9 | 78.3 | 56.1 | 自然图片感知稳健 |
| **MM-MT-Bench** (GPT-4o 1-10分) | 多轮实用图文交互 | **6.05** | 5.43 | 4.12 | 4.46 | 真实办公/代码/多图多轮问答大幅领先开源同级 |
| **MM-IFEval** (%) | 多模态严格格式遵循 | **52.7** | 38.9 | 42.5 | 31.4 | 领先 Qwen2-VL-7B **+13.8 分** |
| **Text MT-Bench** (1-10分) | **纯文本对话与推理保持** | **7.68** | 6.41 | 6.94 | 6.31 | **纯文本能力零退化**，显著强于同代开源 VLM |

### 2. 关键消融结论：从零训 `Pixtral-ViT` vs 改造现成 CLIP（原文 §4）

1. **原生可变分辨率 vs 固定分辨率缩放/裁剪**：在固定算力下，作者对比了从零训练支持 2D-RoPE 可变分辨率的 `Pixtral-ViT` 与微调固定分辨率预训练 CLIP——在自然照片（VQAv2）上两者差距不大，但在**高长宽比与细节密集的 DocVQA、ChartQA、InfoVQA 上，原生可变分辨率编码器取得压倒性优势**，证明“不缩放扭曲、不硬切碎块”是文档与 UI 理解的正解。
2. **全自回归 12B 越级反超组合式 90B（Llama-3.2-90B）**：[Llama 3](/papers/llama-3-herd/)（及开源版 Llama-3.2-11B/90B）为保纯文本能力冻结了 LLM，仅靠交叉注意力注入视觉；Pixtral 12B 则通过高质量图文与纯文本联合配比微调全自回归架构——既拿到了 `Text MT-Bench 7.68` 的无损文本表现，又在多模态指令遵循（MM-MT-Bench、MM-IFEval）与多步图表数学推理上以 **1/7.5 的参数量** 反超组合式 90B 模型，与 [Idefics2](/papers/idefics-2/)“解冻骨干下全自回归效率远高于交叉注意力”的规律高度吻合。

---

## 失效边界与工程代价

1. **无空间压缩下高清多相机流的算力与抖动代价**：Pixtral 没有像 [InternVL 2.5](/papers/internvl-2-5/) 那样加 $4\times$ Pixel Unshuffle，也没有像 [Idefics2](/papers/idefics-2/) 那样用 Perceiver 压到 64 token——一张 $1024 \times 1024$ 图像实打实吐出 **4,160 个 token**。在机器人多路高清相机输入（例如 3 路 $1024 \times 1024$ RGB 相机 $= 12{,}480$ token/步）时，12B 模型单次预填充延迟高达 1–2 秒以上；而且**输入分辨率可变会导致不同帧/不同裁剪窗口的 token 长度动态波动，引发机器人控制回路的推理周期抖动（Latency Jitter）**——实际部署具身控制时必须人为锁定相机下采样尺寸以固定每步耗时预算。
2. **12B 参数规模的深度学科知识上限**：虽然性价比极高，但在需要庞大百科记忆与极深推理链的大学多学科 MMMU 上（52.5%），仍显著低于 70B+ 级别的开源旗舰（如 [InternVL 2.5](/papers/internvl-2-5/)-78B 的 70.1% 与 [LLaVA-OneVision](/papers/llava-onevision/)-72B 的 56.8%）。
3. **缺乏三维几何与连续动作接口**：`[IMG_BREAK]` 与 2D-RoPE 完美保留了二维像素平面拓扑，但仍无深度标定、多视角三维一致性约束或机器人连续动作头；不过得益于 **Apache 2.0 宽松商用许可** 与无损二维网格拓扑，它是工业界二次微调 GUI 屏幕操作代理与具身视觉规划器最合规的开源中型基座之一。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 的前沿演进分支，代表 VLM 视觉前端彻底告别“固定小方块 CLIP 补丁期”、迈入**原生任意分辨率 2D-RoPE ViT** 时代（与同期阿里 Qwen2-VL 的 Naive Dynamic Resolution + M-RoPE 同属这一技术浪潮的双子星）。
- **四大视觉分辨率与连接器范式横向总表**：
  - [LLaVA-1.5](/papers/llava-1-5/)：固定 $336\times 336$ 方形缩放 $\to 576$ token（最简基线，小字易糊）；
  - [Idefics2](/papers/idefics-2/)：NaViT 原生比例 $\to$ Perceiver 池化至固定 $64$ token（极致省算力，但丢精细像素坐标）；
  - [LLaVA-OneVision](/papers/llava-onevision/) / [InternVL 2.5](/papers/internvl-2-5/)：网格切块（AnyRes / $448^2$ Tiling）+ 双线性池化或 Pixel Unshuffle $4\times$ 折叠（高分强细节，但有切块边界）；
  - **Pixtral 12B**：从零训 `Pixtral-ViT` + 2D-RoPE + `[IMG_BREAK]`/`[IMG_END]`（整图不切块、任意宽高比无损二维拓扑，代价是高清大图 token 数随面积线性增长）。

---

## 原文信息

- **论文标题**：Pixtral 12B
- **作者**：Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, Baptiste Bout, Devendra Chaplot, Jessica Chudnovsky, Diogo Costa, Baudouin De Monicault, Saurabh Garg, Theophile Gervet, Soham Ghosh, Amélie Héliou, Paul Jacob, Albert Q. Jiang, Kartik Khandelwal, Timothée Lacroix, Guillaume Lample 等（Mistral AI）
- **发表年份**：2024（arXiv:2410.07073）
- **论文与资源**：[arXiv:2410.07073](https://arxiv.org/abs/2410.07073) ｜ [HuggingFace 模型权重（Apache 2.0）](https://huggingface.co/mistralai/Pixtral-12B-2409) ｜ [vLLM / mistral-common 官方实现](https://github.com/mistralai/mistral-common)

```bibtex
@article{agrawal2024pixtral,
  title   = {Pixtral 12B},
  author  = {Agrawal, Pravesh and Antoniak, Szymon and Bou Hanna, Emma and Bout, Baptiste and Chaplot, Devendra and Chudnovsky, Jessica and Costa, Diogo and De Monicault, Baudouin and Garg, Saurabh and Gervet, Theophile and others},
  journal = {arXiv preprint arXiv:2410.07073},
  year    = {2024}
}
```
