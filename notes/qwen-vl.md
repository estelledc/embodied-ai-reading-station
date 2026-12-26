---
title: "Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond"
slug: qwen-vl
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2308.12966"
venue: arXiv
year: 2023
era: classic
num: 135
generated_at: 2026-07-01
---

# Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond

## 核心贡献（TL;DR）

Qwen-VL 以原生支持中英双语的 `Qwen-7B`（7.7B）为语言底座、以 `OpenCLIP ViT-bigG/14`（1.9B）为视觉编码器，在两者之间设计了一个仅 **0.08B（8000 万参数）的单层交叉注意力位置感知适配器（Position-Aware VL Adapter）**，将高分辨率 $448 \times 448$ 图像的 1024 个视觉块压缩为保留二维空间坐标信息的 **256 个视觉 token**，并通过三阶段渐进训练同时打通了中英双语问答、密集文字读取（OCR）、零新增位置词表的边界框定位（Grounding）与多图交错对话。

- **单层 256-Query 位置感知压缩器**：不同于 [BLIP-2](/papers/blip-2/) 32-Query 丢失空间坐标、也不同于 [LLaVA](/papers/llava/) 全量保留 patch 导致多图上下文爆炸，Qwen-VL 在单层交叉注意力的 Query-Key 对中显式注入 **2D 绝对位置编码**，用 256 个查询槽位在效率与细粒度空间定位之间取得最优折中（论文 Appendix E.2）。
- **零新增坐标词表的纯文本定位接口**：将边界框归一化至 $[0, 1000)$ 后直接格式化为普通数字字符串 `<ref>描述</ref><box>(X_tl,Y_tl),(X_br,Y_br)</box>`（倾斜 OCR 用四点 `<quad>`），仅引入结构定界标记即可复用原版 LLM 分词器自回归输出精确框。
- **三阶段“由粗到细、选择性冻解”训练配方**：从 50 亿网图清洗出 14 亿中英双语对做 $224^2$ 冻结 LLM 预对齐 → 升至 $448^2$ 全参数解锁混训 7680 万条 7 任务细粒度+交错图文数据 → 冻结视觉塔做 35 万条多图/定位 ChatML 指令微调，在同规模开源通用 VLM 中全面刷新 Caption、VQA、DocVQA/TextVQA 与 RefCOCO 定位纪录。

---

## 场景与核心痛点

2023 年上半年开源多模态大模型（如初版 [LLaVA](/papers/llava/)、MiniGPT-4、[BLIP-2](/papers/blip-2/)、InstructBLIP）证明了“视觉编码器 + 投影桥 + 7B/13B LLM”的可行性，但在真实业务与机器人高层感知落地时立刻暴露出三大短板（论文 Section 1）：

1. **粗粒度 $224 \times 224$ 视觉输入与无位置压缩导致“看不清字、指不出框”**：$224 \times 224$ 分辨率下文档小字与远处目标严重糊成一团；而像 BLIP-2 / MiniGPT-4 那样用 32 个无空间位置锚点的 Query 把整图池化后，二维像素方位几乎被抹平，既做不了密集文字读取（BLIP-2 在 TextVQA 仅 42.4%），也无法输出目标物体的精确边界框（Visual Grounding）。
2. **直接放大分辨率全量直连会撑爆多图上下文**：如果把输入升至 $448 \times 448$（按 stride 14 切出 $32 \times 32 = \mathbf{1024}$ 个 patch）并不加压缩直接塞进 LLM，单张图就要吞掉 1024 个上下文槽位；一旦进入多图对比对话或具身多视角/多帧历史输入（例如连续 4 张图就是 $4096$ 个视觉 token），7B LLM 的训练吞吐与推理显存瞬间告警。
3. **中英双语多模态与中文场景文字识别真空**：此前开源 VLM 几乎清一色构建在英文 LLaMA / Vicuna 与纯英文图文对之上，面对中文路牌、中文表格文档与中文指令定位时准确率断崖下跌。

---

## 方法拆解

### 1. 三组件模型架构与张量尺寸（论文 Section 2.1, Table 1）

Qwen-VL 总参数量为 **9.6B**，由三个职责清晰的组件串联而成：

| 组件名称 | 初始化来源 | 参数量 | 输入 / 输出张量形状（阶段 2 & 3，$448 \times 448$ 分辨率） |
| :--- | :--- | :---: | :--- |
| **Visual Encoder** | `OpenCLIP ViT-bigG/14` | **1.9B** | RGB 图像 $\mathbf{I} \in \mathbb{R}^{3 \times 448 \times 448} \to$ 步长 14 切分 $\mathbf{X} _ {\text{vis}} \in \mathbb{R}^{1024 \times d _ v}$ |
| **Position-Aware VL Adapter** | 随机初始化（**单层 Cross-Attention**） | **0.08B** | 256 个可学习 Query + **2D 绝对位置编码** $\to$ 压缩特征 $\mathbf{Z} \in \mathbb{R}^{256 \times d _ {\text{LLM}}}$ |
| **Large Language Model** | `Qwen-7B` 预训练权重 | **7.7B** | `<img>` + $\mathbf{Z}$ + `</img>` + 文本嵌入 $\to$ 自回归生成文本与 `<box>` 字符串 |

注：在阶段 1 低分辨率预训练时，输入图像为 $224 \times 224$，ViT 输出序列长度为 $(224/14)^2 = 256$；进入阶段 2 与阶段 3 后升至 $448 \times 448$，ViT 输出序列长度为 $(448/14)^2 = 1024$，而且论文通过严格消融（Appendix E.3，Table 10）**坚持在 ViT 全部层使用完整全局自注意力（Global Vanilla Attention）而非局部窗口注意力（Window Attention）**——实测 $448^2$ 下全局注意力与窗口注意力训练耗时几乎一样（10s/iter vs 9s/iter），但窗口注意力收敛损失明显更高。

端到端前向与接口格式化流程如下：

```text
图像输入 (例如多图对话中的 "Picture 1:", "Picture 2:")
  RGB 图像 I ∈ R^{3 × 448 × 448}
   └── ViT-bigG/14 (全局自注意力, stride=14) ──► 32×32 空间网格展平 X_vis ∈ R^{1024 × 1664}
         │
         ▼ [单层位置感知交叉注意力适配器 (0.08B)]
   256 个可学习查询 Q ∈ R^{256 × d} (注入 16×16 目标网格 2D 绝对位置编码 P_q)
   视觉键 K(X_vis) ∈ R^{1024 × d}   (注入 32×32 源网格 2D 绝对位置编码 P_k)
   ──► CrossAttn(Q + P_q, K + P_k, V(X_vis)) ──► 定长 256 个带空间坐标感知的视觉 token
         │
         ▼ 首尾包裹特殊边界符 <img> ... </img> 拼入 ChatML 文本 token 流
  "<im_start>user\nPicture 1: <img> [256 个视觉 token] </img>图里<ref>长颈鹿的耳朵</ref>在哪？<im_end>"
         │
         ▼ Qwen-7B 自回归解码 (无需任何新增 <loc> 坐标词表!)
  "<im_start>assistant\n<ref>长颈鹿的耳朵</ref><box>(176,106),(232,160)</box><im_end>"
```

### 2. 核心机制与数学形式化

#### （1）带 2D 绝对位置编码的单层交叉注意力压缩器（Section 2.1）

设输入图像经 `ViT-bigG/14` 编码得到 $N _ p = H _ p \times W _ p$ 个块特征 $\mathbf{X} _ {\text{vis}} \in \mathbb{R}^{N _ p \times d _ v}$（$448^2$ 时 $H _ p = W _ p = 32, N _ p = 1024$）。适配器维护 $M = 256$ 个可学习查询向量 $\mathbf{Q} \in \mathbb{R}^{256 \times d}$（对应 $16 \times 16$ 二维查询槽位）。

如果直接做无位置交叉注意力 $\text{Softmax}(\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d})\mathbf{V}$，由于矩阵乘法对输入行排列完全置换不变，二维网格上的行列几何坐标会在压缩瞬间严重混叠。为此，Qwen-VL 构造对应源特征网格（$32 \times 32$）的二维绝对位置编码 $\mathbf{P} _ {k} \in \mathbb{R}^{N _ p \times d}$ 与对应查询网格（$16 \times 16$）的二维绝对位置编码 $\mathbf{P} _ {q} \in \mathbb{R}^{256 \times d}$，在计算注意力相关性分数时显式注入 Query-Key 对：

$$\mathbf{A} = \operatorname{Softmax}\left( \frac{(\mathbf{Q} + \mathbf{P} _ {q}) \big(\mathbf{X} _ {\text{vis}} \mathbf{W} _ {K} + \mathbf{P} _ {k}\big)^{\top}}{\sqrt{d}} \right) \in \mathbb{R}^{256 \times N _ p}, \qquad \mathbf{Z} = \mathbf{A} \big(\mathbf{X} _ {\text{vis}} \mathbf{W} _ {V}\big) \mathbf{W} _ {O} \in \mathbb{R}^{256 \times d _ {\text{LLM}}}$$

这样每一个查询槽位既自带明确的二维空间辖区先验，又能灵活聚合邻域视觉特征，把 $1024$ 个高分辨率 patch 无损方位地浓缩进 $256$ 个 LLM 输入 token。

#### （2）`[0, 1000)` 归一化纯文本边界框与四点框接口（Section 2.2 & Appendix B.1）

与 [Florence-2](/papers/florence-2/) 或 Kosmos-2 往词表里硬塞 1000 个新 `<loc_k>` token 不同，Qwen-VL **完全不扩充数字/坐标词表**，仅新增三对结构化语义定界 token：
- `<img>` / `</img>`：界定 256 个连续视觉特征序列的起止；
- `<ref>` / `</ref>`：界定边界框所指代的名词或描述短语（防止一句话出现多个物体框时指代错乱）；
- `<box>` / `</box>`（及用于倾斜 OCR 文本行的四顶点 `<quad>` / `</quad>`）：内部直接把图像宽高 $[W, H]$ 归一化至 $[0, 1000)$ 整数区间，写成普通 ASCII 数字字符串：

$$X _ {\text{norm}} = \left\lfloor \frac{x}{W} \times 1000 \right\rfloor \in [0, 999], \qquad Y _ {\text{norm}} = \left\lfloor \frac{y}{H} \times 1000 \right\rfloor \in [0, 999]$$

```text
标准框文本格式：   <ref>bees</ref><box>(661,612),(833,812)</box>
倾斜文字四点格式： <ref>It is managed</ref><quad>(568,121),(625,131),(624,182),(567,172)</quad>
```

直接写成普通数字字符串的妙处在于：括号、逗号和 `0–999` 数字在 `Qwen-7B` 原生预训练中本就见过上千亿次，模型无需从零训练上千个冷启动新 token 的词嵌入矩阵，训练全流程仅需最小化目标文本（上图蓝色答复区，不对用户提问前缀算 loss）的标准自回归交叉熵。

#### 最小可跟算例：4 图交错对话的上下文节省账本与 `[0, 1000)` 框编码走通

1. **多图交错对话的 Token 预算对比**：在阶段 2/3，LLM 最大上下文长度设为 $L _ {\max} = 2048$。假设一轮具身多视角或多图对比对话输入了 **4 张 $448 \times 448$ 高清图像**：
   - 若无适配器直连（如 MLP 逐块映射）：仅视觉特征就占掉 $4 \times (448/14)^2 = 4 \times 1024 = \mathbf{4096}$ 个 token，直接超出 $2048$ 上下文窗口两倍；
   - 经单层 256-Query 适配器压缩后：4 张图加上 `<img>`/`</img>` 边界符共占 $4 \times (256 + 2) = \mathbf{1032}$ 个 token，稳稳留出 $1016$ 个 token 给多轮中英文指令与坐标框输出，同时自注意力矩阵元素量缩减至未压缩方案的 $(1/4)^2 = \mathbf{1/16}$。
2. **坐标文本化实例**：在 $W = 1000, H = 500$ 的宽屏画面中，左上角 $(176\text{ px}, 53\text{ px})$、右下角 $(232\text{ px}, 80\text{ px})$ 的目标区域按公式缩放：$X _ 1 = \lfloor 176/1000 \times 1000 \rfloor = 176$，$Y _ 1 = \lfloor 53/500 \times 1000 \rfloor = 106$，$X _ 2 = 232$，$Y _ 2 = 160$，直接生成字符串 `<box>(176,106),(232,160)</box>`；下游控制器正则匹配解析出 4 个整数后乘回 $(W/1000, H/1000)$ 即可还原像素框。

### 3. 三阶段渐进解冻与升分辨率训练配方（论文 Section 3 & Appendix C Table 8）

三阶段严格遵循“**哪块没对齐就只训哪块、练好的模块及时锁住保护**”的工程纪律：

| 训练阶段 | 输入分辨率（ViT 块数 → Query 数） | 冻结 / 可训练模块 | 数据规模与结构（Table 2 & Table 3） | 核心超参（Table 8, BF16） |
| :--- | :---: | :--- | :--- | :--- |
| **Stage 1：跨模态预对齐** | $224 \times 224$ ($256 \to 256$) | **冻结 LLM**；训 ViT + VL Adapter | 从 50 亿清洗留存 **14 亿（1.4B）** 图文对（**77.3% 英 + 22.7% 中**） | BS=30720, 50k 步 (~1.5B 样本), Peak LR=$2\times 10^{-4}$ |
| **Stage 2：多任务高分预训练** | **$448 \times 448$** ($1024 \to 256$) | **全网全解锁**（ViT + Adapter + LLM） | **7 类任务共 76.8M** 精标样本（含 24.8M 中英 OCR、20.9M 框定位、**7.8M 纯文本保底**），打包为 2048 长交错序列 | BS=4096, 19k 步, Peak LR=$5\times 10^{-5}$ → 产出 **`Qwen-VL`** |
| **Stage 3：指令微调（SFT）** | **$448 \times 448$** ($1024 \to 256$) | **冻结 ViT**；训 VL Adapter + LLM | **35 万（350k）** ChatML 多图对比、指代定位与中英双语多轮对话 + 纯文本对话 | BS=128, 8k 步, Peak LR=$1\times 10^{-5}$ → 产出 **`Qwen-VL-Chat`** |

两个关键细节（Appendix A & E.4）：(1) 阶段 1 用长宽比、最小尺寸、CLIP 分数、表情符/HTML 清洗等 8 道工序把 50 亿原始语料砍掉 72% 脏数据，保留 3.25 亿高质量中文图文；(2) 阶段 2 和阶段 3 专门混入 **780 万条纯文本自回归语料**与纯文本对话，确保多模态联合训练**零折损纯文本语言推理指标**（Table 11 实测 MMLU / CMMLU / C-Eval 保持与同代纯文本 7B 模型齐平甚至领先）。

---

## 关键实验与消融

### 1. 图说、通用问答、富文本 OCR 与视觉定位全榜对比（论文 Table 4, 5, 6, 7）

| 模型（语言底座规模） | Flickr30K 0-shot CIDEr | VQAv2 / OKVQA | TextVQA / DocVQA / ChartQA | RefCOCO val / testA / testB | MME 感知 / 认知总分 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Flamingo-80B (70B) | 67.2 | 56.3% / 50.6% | — | — | — |
| BLIP-2 (Vicuna-13B) | 71.6 | 65.0% / 45.9% | 42.4% / — / — | — | — |
| InstructBLIP (Vicuna-13B) | 82.8 | — / — | 50.7% / — / — | — | 1212.8 / 291.8 |
| mPLUG-DocOwl (LLaMA-7B) | — | — | 52.6% / 62.2% / 57.4% | — | — |
| Shikra-13B (定位专精 VLM) | 73.9 | 77.4% / 47.2% | — | 87.83% / 91.11% / 81.81% | — |
| **Qwen-VL (Qwen-7B)** | **85.8** | **79.5% / 58.6%** | **63.8% / 65.1% / 65.7%** | **89.36% / 92.26% / 85.34%** | — |
| **Qwen-VL-Chat (Qwen-7B)** | 81.0 | 78.2% / 56.6% | 61.5% / 62.6% / **66.3%** | 88.55% / **92.27%** / 84.51% | **1487.6 / 360.7** |

此外：
- 在更具挑战的长句指代定位基准 `RefCOCOg val / test`（Table 6）上，`Qwen-VL-Chat` 进一步达到 **85.96% / 86.32%**（超越 13B Shikra 的 82.64% / 83.16%）；
- 在真实开放指令评测（Table 7）中，`Qwen-VL-Chat` 在 `SEED-Bench` 总分达 **58.2%**（图像子项 **65.4%**，领先 InstructBLIP 的 58.8% 与 LLaVA 的 37.0%），在中英双语开放基准 `TouchStone` 上英文获 **645.2**、中文获 **401.2**（大幅甩开同期中文多模态基线 VisualGLM 的 247.1）。

### 2. 适配器 Query 数量与视觉注意力模式消融（论文 Appendix E.2 & E.3）

1. **为什么选 256 个 Query 而不是 64 或 400？（Figure 7）**：作者对比了 `L64`、`L144`、`L256`、`L400` 四档压缩长度。训练前 50 步内 Query 越少初始 Loss 越低，但进入 1k–5k 步收敛期后，过少的 `L64` 在阶段 2 面对 $448^2$ 产生的 $1024$ 个 patch 时压缩比高达 $16:1$，严重丢失密集文字与小目标位置信息；而过多的 `L400` 则拖慢收敛且抬高 LLM 上下文成本，**256 是收敛速度、显存与细粒度保真度的最佳折中点**。
2. **高分辨率为何不用窗口注意力？（Table 10 & Figure 8）**：在 $448 \times 448$ 下，ViT 全局注意力每步 10 秒，改用 $224 \times 224$ 窗口注意力仅快 1 秒（9 秒/步）却导致训练损失显著升高；而继续拉到 $896 \times 896$ 窗口注意力每步耗时暴增至 25 秒（慢 $2.5\times$），5000 步后的损失才勉强接近 $448 \times 448$ 全局注意力，因此最终敲定 **$448 \times 448$ 全层全局注意力**。

---

## 失效边界与工程代价

1. **固定 $448 \times 448$ 强制缩放与 256-Token 硬上限的分辨率天花板**：无论输入是一张 $1920 \times 1080$ 的车载环视宽屏图，还是一页 $1200 \times 3600$ 的超长扫描票据，Qwen-VL 一律各向异性硬缩放到 $448 \times 448$ 正方形并压进固定 256 个 token。极端长宽比图像会发生严重几何拉伸失真，超密小字依然会低于奈奎斯特采样极限（这一硬伤直接促使下一代 **Qwen2-VL** 废除固定分辨率适配器，改用原生动态分辨率 NaViT + 二维/三维旋转位置编码 M-RoPE）。
2. **纯数字字符串坐标缺乏连续欧氏距离梯度与三维物理深度**：把坐标 `661` 当作普通子词 token 用交叉熵训练时，预测偏离 1 个单位（如 `660`）与偏离 300 个单位（如 `361`）在 token 级交叉熵眼里都是“预测错词”，缺乏平滑的连续空间距离诱导偏置；同时输出的只是二维图像归一化框，没有相机深度与三维空间姿态（6-DoF Pose）。
3. **1.9B 沉重视觉塔限制了机载高频闭环动作控制**：`ViT-bigG/14` 单视觉编码器就占了 19 亿参数（几乎是 `SigLIP-SO400M` 的 5 倍），全模型 9.6B 在机器人机载算力上单次带框推理耗时约数百毫秒。因此在具身系统中，初代 Qwen-VL 主要充当 **$1\text{–}3\text{ Hz}$ 的高层语义规划与目标框定位大脑**（看懂“把洒了水的杯子旁边的纸巾拿过来”并输出 `<box>` 引导低层控制器），而要做端到端高频连续动作输出仍需后续结合轻量化视觉特征与专用动作头（详见本站 [Qwen-VLA](/papers/qwen-vla/) 与 [OpenVLA](/papers/openvla/)）。

---

## 技术谱系与导读关联

- **架构折中坐标**：在多模态连接器光谱上，恰好位于“[BLIP-2](/papers/blip-2/)（32-Query 无位置深度瓶颈，省 token 但丢空间定位）”与“[LLaVA-1.5](/papers/llava-1-5/)（2 层 MLP 保留全部 576 个 patch，定位准但多图 token 重）”的正中间——用**单层 256-Query + 显式 2D 位置编码**证明了交叉注意力压缩同样能做好高精度定位与 OCR。
- **与统一感知小模型的对照**：对比同有定位与 OCR 能力的 [Florence-2](/papers/florence-2/)（0.23B/0.77B，扩充 1000 个 `<loc_k>` token，无复杂对话推理），Qwen-VL 走的是“**7B 双语大模型主干 + 零新增位置词表纯文本化**”的大脑路线，兼具开放世界常识问答、多图对比推理与精准指物。
- **下游演进与具身延伸**：其“预对齐 → 多任务高分辨率全量预训练（混纯文本保智商）→ 冻结视觉指令微调”的三阶段配方成为国产多模态大模型（[InternVL](/papers/internvl/) / [InternVL-2.5](/papers/internvl-2-5/)、[DeepSeek-VL](/papers/deepseek-vl/) 等）的标准训练模板；后续演化为动态分辨率 + 原生视频理解的 `Qwen2-VL` / `Qwen2.5-VL`，并直接衍生出具身操作导航一体化模型 **[Qwen-VLA](/papers/qwen-vla/)**。
- **导读位置**：对应本站导读 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](../guide/ch09-blip2-llava.md)**，并向下衔接 **[Ch10 大模型高层具身规划](../guide/ch10-planning.md)** 与 **[Ch12 开源 VLA 体系](../guide/ch12-openvla-vlas-mla.md)**。

---

## 原文信息

- **论文标题**：Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- **作者**：Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, Jingren Zhou（阿里巴巴集团通义千问团队）
- **发表年份**：2023（arXiv 技术报告）
- **论文与代码**：[arXiv:2308.12966](https://arxiv.org/abs/2308.12966) · [github.com/QwenLM/Qwen-VL](https://github.com/QwenLM/Qwen-VL)

```bibtex
@article{bai2023qwenvl,
  title   = {{Qwen-VL}: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond},
  author  = {Bai, Jinze and Bai, Shuai and Yang, Shusheng and Wang, Shijie and Tan, Sinan and Wang, Peng and Lin, Junyang and Zhou, Chang and Zhou, Jingren},
  journal = {arXiv preprint arXiv:2308.12966},
  year    = {2023}
}
```
