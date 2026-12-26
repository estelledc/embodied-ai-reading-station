---
title: LLaVA-NeXT-Interleave
slug: llava-next-interleave
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2407.07895'
venue: arXiv
year: 2024
era: frontier
num: 140
generated_at: 2026-07-01T00:00:00.000Z
---

# LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models

## 核心贡献（TL;DR）

LLaVA-NeXT-Interleave 在不引入任何专用时序卷积或三维点云网络的前提下，将**多图对比（Multi-image）、视频理解（Multi-frame）、三维场景推理（Multi-view 3D）与高分辨率单图分块（Multi-patch）**统一建模为**图文交错序列（M4 Interleaved Format）**；构建了包含 **1,177.6K 条样本（覆盖 4 大领域、14 类任务、41 个子数据集）的 M4-Instruct 指令集**，配合二维空间池化控制视觉 token 预算，使单一开源模型（0.5B / 7B / 14B）同时在多图推理（Spot-the-Diff 40.5 vs GPT-4V 12.5）、视频问答（NExT-QA 79.1）与具身三维场景问答（ScanQA 34.5、ALFRED 62.0、nuScenes 76.7）上刷新或追平专用模型，并首次系统验证了单图/多图向视频与 3D 的跨任务正迁移。

---

## 场景与核心痛点

真实世界的具身机器人与多模态助手几乎从不只看一张孤立的静态图片：桌面操作需要同时对比**腕部近景相机与第三人称全局相机**（多图），判断抽屉正在被拉开还是推回需要连续观察**过去数秒的视频帧序列**（多帧视频），而在房间里导航寻物则需要拼接**环视一圈拍下的不同角度画面**（多视角 3D）。

在 LLaVA-NeXT-Interleave（2024 年 7 月）之前，开源多模态模型在多视觉输入上存在严重割裂：

1. **单图模型遇到多图直接失灵**：以 [LLaVA-1.5](/papers/llava-1-5/) 和初代 LLaVA-NeXT 为代表的模型在训练时只把单张 `<image>` 放在问题开头。一旦输入变成 `图 1 <image> 与图 2 <image> 有何区别？`，模型分不清哪组视觉 token 对应哪张图（在两图找不同基准 Spot-the-Diff 上，单图 LLaVA-NeXT-7B 准确率仅 **12.9%**，几乎退化为瞎猜）。
2. **专用模态分支彼此割裂且互相拖累**：视频模型（如 Video-LLaVA）专门设计时序池化模块，往往牺牲高分辨率单图 OCR 与细节能力；3D 视觉语言模型（如 3D-LLM）依赖点云重构或深度传感器，无法直接复用 2D VLM 在十亿级互联网图文上积累的开放词汇常识；多图模型（如 Mantis）则未覆盖视频与三维具身规划。
3. **多帧/多视角视觉 token 暴涨**：若每张 $384 \times 384$ 图像产出 729 个视觉 token，一段 16 帧视频或 12 视角室内扫描就会瞬间堆出上万个 token，直接撑爆显存与上下文窗口。

LLaVA-NeXT-Interleave 的核心洞察是：**多图、视频、3D 多视角与单图高清切片在数学形式上同构，都是“交错穿插在文本流中的多组 2D 视觉 token 序列”——只要统一序列格式、管住每帧 token 预算并配齐 M4 混合指令数据，标准自回归 LLM 就能一网打尽四类场景。**

---

## 方法拆解

### 1. M4 统一图文交错表示与 M4-Instruct 数据集（§3）

论文将四类视觉输入统一收编为 **M4 交错序列格式**，其中占位符 `<image>` 可出现在任意轮次与文本中间位置：

$$\mathcal{S} _{\text{M4}} = \big( \mathbf{X} _{q}^{(1)},\; \mathbf{I} _{1},\; \mathbf{X} _{q}^{(2)},\; \mathbf{I} _{2},\; \dots,\; \mathbf{I} _{K},\; \mathbf{X} _{q}^{(K+1)} \;\longrightarrow\; \mathbf{X} _{a} \big)$$

四类模态在此表示下仅体现为图像序列 $\lbrace \mathbf{I} _{1}, \dots, \mathbf{I} _{K} \rbrace$ 的物理采样轴不同：

| M4 维度 | 图像序列 $\lbrace \mathbf{I} _{k} \rbrace _{k=1}^{K}$ 的物理来源 | 代表任务与 M4-Instruct 核心数据源 |
| :--- | :--- | :--- |
| **Multi-image（多图语义关联）** | 不同物体、编辑前后对比、连环画或跨页文档截图 | 找不同（Spot-the-Diff、CLEVR-Change、MagicBrush）、视觉故事（VIST）、多图推理（NLVR2、RAVEN、Co-Instruct、IconQA、DEMON 子集） |
| **Multi-frame（时间轴视频）** | 按时间戳均匀采样的视频关键帧 $t _{1} < t _{2} < \dots < t _{K}$ | ShareGPT4Video / LLaVA-Hound 详细视频描述与问答、NExT-QA、ActivityNet-QA、Ego4D、Charades、YouCook2 |
| **Multi-view（空间轴 3D 具身）** | 围绕同一室内房间或自动驾驶车身不同朝向拍摄的视角图 | 室内 3D 场景问答（ScanQA、ScanNet、3D-LLM 对话与任务分解）、具身家务规划（ALFRED）、自动驾驶环视问答（nuScenes VQA） |
| **Multi-patch（分辨率轴单图）** | 单张高清大图按 AnyRes 网格切出的局部子块 + 全局缩略图 | 继承 LLaVA-NeXT 高分辨率单图指令集（OCR、图表、科学图解、数学几何） |

汇总而成的 **M4-Instruct** 共包含 **1,177.6K（约 118 万）条**高质量图文交错指令样本，横跨 **4 大领域、14 类任务、41 个数据集**。此外，作者还针对训练时的两种排版习惯做了**格式对齐实验**：
- **In-the-front 格式**：把所有图像集中堆在开头 `<image><image>... 提问文本`；
- **Interleaved 交错格式**：图像紧跟指代文字穿插 `这是第一视角 <image>，向右转后看到 <image>，请判断...`。
实验证明在微调中混合两种排版格式，能让模型无论面对集中喂图还是自由图文混排都保持稳健。

### 2. 网络架构与二维空间池化 Token 预算控制（§2–§3）

```
M4 输入序列: "视角1" <img_1> "视角2" <img_2> ... <img_K> "提问文本"
                       │               │             │
                       ▼               ▼             ▼
            [SigLIP-SO400M 视觉编码器] (384×384 输入, 14×14 patch → 27×27 网格)
                 每帧原始特征 Z_k ∈ R^(729×1152)
                       │
                       ▼ (多图/视频/多视角开启 2×2 双线性空间池化)
            [2D Spatial Bilinear Pooling]  27×27 → 14×14 (或 1/4 压缩)
                 每帧压缩特征 Z̃_k ∈ R^(196×1152)  (保留空间拓扑, 压减 ~3.72× token)
                       │
                       ▼
            [2-Layer MLP Projector] (1152 → d_LLM)
                 视觉词元 H_v^(k) ∈ R^(196×d_LLM)
                       │  按原始 <img_k> 出现位置替换回文本嵌入流
                       ▼
            [Qwen-1.5 LLM 主干] (0.5B / 7B / 14B, 32K 上下文窗口)
                       │  Stage 1 单图对齐继承 → Stage 2 M4-Instruct 全模型微调 (可选 Video-DPO)
                       ▼
               自回归生成跨图 / 跨帧 / 3D 空间回答 X_a
```

- **骨干选型**：视觉编码器采用 **SigLIP-SO400M/14@384px**（每张 $384 \times 384$ 图像编码为 $27 \times 27 = 729$ 个 1152 维特征向量 $\mathbf{Z} _{k} \in \mathbb{R}^{729 \times 1152}$）；连接器为两层 MLP（GELU 激活）；语言主干采用原生支持 32K 长上下文的 **Qwen-1.5（0.5B / 7B / 14B）**。
- **空间二维池化（2D Bilinear Pooling）控制序列长度**：单图高分辨率切片（AnyRes）可奢侈地使用数千个 token，但多图、多帧视频与多视角 3D 若直接拼接 $K$ 张完整特征图，token 总数 $729K$ 会迅速失控。作者将每帧 $27 \times 27 \times 1152$ 的二维特征网格通过双线性插值（或 $2 \times 2$ 空间池化）下采样至约 $1/4$ 空间面积（如 $14 \times 14 = 196$ 个 token，或 $13 \times 13 / 14 \times 14$ 预算档位），再经两层 MLP $\psi _{\theta}$ 投射进语言空间：
  $$\tilde{\mathbf{Z}} _{k} = \text{Flatten}\Big(\text{BilinearPool} _{2\times 2}\big(\text{Reshape} _{27\times 27}(\mathbf{Z} _{k})\big)\Big) \in \mathbb{R}^{196 \times 1152}, \qquad \mathbf{H} _{v}^{(k)} = \psi _{\theta}(\tilde{\mathbf{Z}} _{k}) \in \mathbb{R}^{196 \times d _{\text{LLM}}}$$
- **最小算例（16 帧视频 / 8 视角具身场景的 Token 与显存账本）**：
  - 输入一段采样 $K = 16$ 帧的机器人操作视频：若不池化，仅视觉 token 就高达 $16 \times 729 = 11{,}664$ 个；经 $2 \times 2$ 双线性空间池化至每帧 $196$ 个 token 后，总视觉长度降至 $16 \times 196 = 3{,}136$ 个 token，**序列缩短 $3.72$ 倍，LLM 自注意力计算量与激活开销下降 $(11664 / 3136)^{2} \approx 13.8$ 倍**。
  - 同理，输入自动驾驶 nuScenes 的 $K = 6$ 路环视相机画面，总视觉预算仅 $6 \times 196 = 1{,}176$ 个 token（即便保留完整 $729$ token 也仅 $6 \times 729 = 4{,}374$ token），轻松装入 Qwen-1.5 的上下文窗口。
- **从强单图检查点热启动**：模型并非从零混训多图，而是直接加载已经完成单图预训练与高分辨率单图指令微调的 **LLaVA-NeXT 单图检查点**，再在 M4-Instruct（混合保留部分高质量单图数据防退化）上联合微调视觉塔、MLP 与 LLM，最后可选接入 **Video-DPO** 强化视频细粒度时序一致性。

---

## 关键实验与消融

论文同步构建了包含域内（In-domain）与域外（Out-domain）两套子集的评测基准 **LLaVA-Interleave Bench**，并在视频与三维具身基准上与专用模型及 GPT-4V 正面对比（数据引自 arXiv:2407.07895 及同团队后续 [LLaVA-OneVision](/papers/llava-onevision/) Table 4 对照表）。

### 1. 多图推理与三维多视角具身场景对比

| 模型 | MI-VQA (多图问答) | NLVR2 (逻辑比对) | Spot-Diff (找不同) | TR-VQA (富文本多图) | BLINK (域外感知) | Mantis (域外多图) | MuirBench (域外综合) | ScanQA (室内 3D) | ALFRED (具身规划) | nuScenes (驾驶环视) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-4V | 52.0 | 88.8 | 12.5 | 54.5 | 51.1 | 62.7 | **62.3** | 32.6 | 10.3 | 63.7 |
| LLaVA-NeXT-Image-7B (单图基线) | 39.4 | 68.0 | 12.9 | 59.6 | 41.8 | 46.1 | — | — | — | — |
| VPG-C-7B (多图专用) | 46.8 | 73.2 | 27.8 | 38.9 | 43.1 | 52.4 | — | — | — | — |
| Mantis-7B (多图专用) | 52.5 | 87.4 | 17.6 | 45.2 | 46.4 | 59.5 | 36.1 | 16.1 | 14.0 | 46.2 |
| **LLaVA-NeXT-Interleave-7B** | 87.5 | 88.8 | 37.1 | 76.1 | **52.6** | 62.7 | 38.9 | — | — | — |
| **LLaVA-NeXT-Interleave-14B** | **95.0** | **91.1** | **40.5** | **78.6** | 52.1 | **66.4** | 40.7 | **34.5** | **62.0** | **76.7** |

- **多图与 3D 具身任务跃升**：在同为 7B 规模下，经过 M4-Instruct 微调后，多图找不同（Spot-the-Diff）从单图基线的 **12.9% 飙升至 37.1%**（14B 达 **40.5%**，是 GPT-4V 12.5% 的 3 倍以上）；在域外未见过的新基准 BLINK（52.6 vs GPT-4V 51.1）与 Mantis-Eval（14B 达 66.4 vs GPT-4V 62.7）上同样反超。在完全不吃点云、仅输入多视角 2D 图像的三维具身评测中，14B 模型在室内 **ScanQA（34.5 vs GPT-4V 32.6）**、3D-Chat（70.6）、家务任务分解 **ALFRED（62.0）** 与自动驾驶环视 **nuScenes-VQA（76.7 vs GPT-4V 63.7）** 上全面胜出。

### 2. 多帧视频理解与跨模态正迁移消融（原文 Table 2 及消融实验）

| 模型配置 | NExT-QA (准确率 %) | MVBench (准确率 %) | VDD 视频详述 (Acc / 5分制) | VideoChat-GPT (CI / DO / CU / TU / CO) |
| :--- | :---: | :---: | :---: | :---: |
| LLaVA-NeXT-Interleave-7B | 78.2 | — | 55.6 / 3.19 | 3.59 / 3.65 / 3.37 / 3.98 / 2.74 |
| **LLaVA-NeXT-Interleave-7B (+Video-DPO)** | 77.9 | 52.3 | 55.0 / 3.13 | **3.90 / 3.99 / 3.61 / 4.24 / 3.19** |
| **LLaVA-NeXT-Interleave-14B** | **79.1** | **54.9** | **56.2 / 3.19** | 3.59 / 3.65 / 3.37 / 3.98 / 2.74 |

- **跨任务迁移（Cross-Task Transfer）实证**：
  1. **单图 $\to$ 多图迁移**：从已经训好高分辨率单图指令的 LLaVA-NeXT 检查点初始化，比直接从预训练投影层训 M4-Instruct 在域外多图基准上高出显著身位；
  2. **多图 $\to$ 视频迁移**：即使完全去掉视频训练数据、仅用多图对比数据微调，模型在视频问答上的零样本表现也显著高于单图基线——因为“比较两张静态图的局部变化”与“追踪连续视频帧的动作演变”在自注意力层共享同一套跨帧特征差分机制；
  3. **涌现组合技能**：训练集中从未出现过“给多张连续油画编故事”或“把两张不同图表的数据合起来做算术对比”，但混训后的模型可零样本泛化完成。

---

## 失效边界与工程代价

1. **无相机外参标定的“伪 3D”几何盲区**：把 3D 场景降维成多张无位姿标注的 2D 视角图片，虽然足以回答高层语义与粗略方位问答（ScanQA / ALFRED），但彻底丢失了相机内外参矩阵 $(K, [R \mid t])$ 与真实欧氏距离尺度（Metric Depth）。若要求机械臂根据多视角图像直接输出毫米级 6-DoF 抓取位姿或避开背面盲区碰撞，纯 2D 交错序列无能为力（需结合显式深度/点云特征如 [3D-VLA](/papers/3d-vla/) 或 [MLA](/papers/mla/)）。
2. **多相机高频闭环的推理时延墙**：在具身双臂操作中（如 ALOHA 系统的“顶视 + 前视 + 左右双腕” 4 路相机 $\times$ 4 帧历史 $= 16$ 张图），即便经过 $2 \times 2$ 空间池化，每步仍需将 $16 \times 196 = 3{,}136$ 个视觉 token 送入 7B/14B LLM 做全注意力计算，单步首 token 延迟往往超过 0.5–1.5 秒（控制频率 < 1–2 Hz），只能充当高层子任务规划器或慢速视觉审阅器，无法直接驱动 20–50 Hz 接触式力控。
3. **空间池化对微小操作目标的二次损耗**：$27 \times 27 \to 14 \times 14$ 的双线性池化虽然救了显存，却让多图/视频模式下的空间分辨率比单图 AnyRes 低了一个量级——当机械臂需要看清多帧视频里一颗 5 毫米螺钉的插孔对齐状态，或阅读多页密集表格小字（见域外 MuirBench 仅 40.7%，仍落后 GPT-4V 的 62.3%）时，池化带来的高频细节模糊成为主要瓶颈。
4. **均匀抽帧漏掉瞬态物理接触**：长视频仅靠固定帧数（如 8–32 帧）均匀抽取，一旦夹爪滑脱、碰撞弹开等关键物理事件发生在两帧采样间隔的几百毫秒内，模型就会完全漏检。

---

## 技术谱系与导读关联

- **教程主线位置**：对应 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 向 **[Ch18: 多模态生态](../guide/ch18-multimodal.md)** 的过渡节点，解决了早期 LLaVA 系只能吃单张静态图的结构性短板。
- **直接前作与集大成续作**：上承 [LLaVA](/papers/llava/) 与 [LLaVA-1.5](/papers/llava-1-5/)（以及引入动态分块的 LLaVA-NeXT）；同团队在一个月后发布的 **[LLaVA-OneVision](/papers/llava-onevision/)** 直接继承了本篇的 M4-Instruct 多图数据与跨场景迁移思想，进一步引入 4M 合成知识学习阶段（Stage-1.5）、将语言基座升级为 Qwen-2（扩至 72B）并平衡了单图/多图/视频三者的最大视觉 token 预算。
- **横向与下游具身对比**：与走网页图文交错预训练 + Perceiver 64-token 极致压缩路线的 [Idefics2](/papers/idefics-2/)（基于 [OBELICS](/papers/obelics/)）及原生可变分辨率路线 [Pixtral 12B](/papers/pixtral-12b/) 互为对照；其“多视角相机 + 历史帧排成统一交错序列”的输入范式，直接启发了后续多视角具身规划与 VLA 模型（参见 **[Ch10: 高层规划](../guide/ch10-planning.md)** 中的 [PaLM-E](/papers/palm-e/) 与 **[Ch12](../guide/ch12-openvla-vlas-mla.md)**）。

---

## 原文信息

- **论文标题**：LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models
- **作者**：Feng Li, Renrui Zhang, Hao Zhang, Yuanhan Zhang, Bo Li, Wei Li, Zejun Ma, Chunyuan Li（ByteDance, HKUST, S-Lab NTU, CUHK）
- **发表年份**：2024（arXiv 技术报告，后发表于 ICLR 2025）
- **论文与代码**：[arXiv:2407.07895](https://arxiv.org/abs/2407.07895) ｜ [项目博客](https://llava-vl.github.io/blog/2024-06-16-llava-next-interleave/) ｜ [GitHub](https://github.com/LLaVA-VL/LLaVA-NeXT) ｜ [M4-Instruct 数据集](https://huggingface.co/datasets/lmms-lab/M4-Instruct-Data)

```bibtex
@article{li2024llavainterleave,
  title   = {LLaVA-NeXT-Interleave: Tackling Multi-image, Video, and 3D in Large Multimodal Models},
  author  = {Li, Feng and Zhang, Renrui and Zhang, Hao and Zhang, Yuanhan and Li, Bo and Li, Wei and Ma, Zejun and Li, Chunyuan},
  journal = {arXiv preprint arXiv:2407.07895},
  year    = {2024}
}
```
