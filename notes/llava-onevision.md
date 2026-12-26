---
title: 'LLaVA-OneVision: Easy Visual Task Transfer'
slug: llava-onevision
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2408.03326'
venue: arXiv
year: 2024
era: frontier
num: 141
generated_at: 2026-07-01T00:00:00.000Z
---

# LLaVA-OneVision: Easy Visual Task Transfer

## 核心贡献（TL;DR）

LLaVA-OneVision 整合了 LLaVA-NeXT 系列在视觉表征、合成知识与混合指令上的全部核心经验，成为**首个在单图、多图、视频三大视觉场景同时推高开源性能边界的单一多模态模型家族（0.5B / 7B / 72B）**。架构上采用 **SigLIP-SO400M + 两层 MLP + Qwen-2**，提出带双线性池化的 **Higher AnyRes** 视觉表征策略，刻意将单图（最高 7,290 token）、多图（最高 8,748 token）与视频（最高 6,272 token）的最大序列预算对齐在同一量级——让高分辨率单图长序列在结构上“模仿视频”，从而用极低视频训练成本实现**从单图/多图向视频理解的强跨场景任务迁移**（72B 模型在 MathVista 达 **67.5%**、MLVU 长视频达 **68.0%**，双双超越 GPT-4o）。

---

## 场景与核心痛点

一个真正通用的视觉底座（无论是部署在手机端做屏幕代理，还是装在机器人上同时看高清仪表特写、多机位环视图与连续动作视频），不能“切个场景就换一套模型权重”。

然而在 LLaVA-OneVision（2024 年 8 月）之前，开源多模态模型普遍陷在三个困境里（原文 §1–§2）：

1. **三场景跷跷板效应**：绝大多数开源工作只卷单图榜单；少数视频专用大模型（如 Video-LLaVA、PLLaVA）虽然拉高了视频问答指标，却因过早强行降采样或过拟合粗糙视频字幕而导致单图 OCR、文档和数学推理大幅退化；[LLaVA-NeXT-Interleave](/papers/llava-next-interleave/) 首次打通了输入格式，但在超大规模高质量知识与 70B+ 旗舰尺度上尚未推至极限。
2. **高分辨率切块导致视觉 token 失控**：原版 LLaVA-NeXT 的 AnyRes 每增加一档网格分辨率，视觉 token 数就按网格数成倍膨胀；若不加池化封顶机制，超高清大图与多帧视频根本无法放进同一套长序列训练预算。
3. **互联网原始图文对信噪比过低，视频高质量指令稀缺**：海量抓取的网页 alt-text 充满噪声，算力转化效率极低；与此同时，单图领域已有数百万条精细的 OCR、图表、数学推理指令，而视频领域的高质量人工指令数据量少且标注极贵——如果不能把单图练出的视觉推理能力“平滑迁移”给视频，开源视频理解就永远追不上 GPT-4V / GPT-4o。

---

## 方法拆解

### 1. 极简三段式架构（§3.1，Figure 1）

LLaVA-OneVision 延续极简连接哲学，把全部复杂度留给视觉 token 分配策略与分阶段课程数据：

- **视觉编码器 $g _{\psi}(\cdot)$**：采用开放视觉编码器中综合表现最优的 **SigLIP-SO400M/14@384px**。单张 $384 \times 384$ 图像（或单个局部切块/视频帧）输入后，输出 $27 \times 27 = 729$ 个视觉网格特征 $\mathbf{Z} _{v} = g _{\psi}(\mathbf{X} _{v}) \in \mathbb{R}^{729 \times 1152}$。
- **投影连接器 $p _{\theta}(\cdot)$**：两层 MLP（带 GELU 激活），将视觉特征映射至语言模型词嵌入空间 $\mathbf{H} _{v} = p _{\theta}(\mathbf{Z} _{v})$（参数量随 LLM 维度分别为 1.8M / 20.0M / 72.0M，见原文 Table 1）。
- **语言模型主干 $f _{\phi}(\cdot)$**：选用 **Qwen-2** 系列三档规模——**0.5B**（总参 0.8B，面向端侧/嵌入式设备）、**7.6B**（简称 7B，总参 8.0B，主力工作站档）与 **72.7B**（简称 72B，总参 73.2B，旗舰评测档）。分词后特殊标记 `<image>` 记为索引 `-200`（多图场景在文本中交错插入多个 `<image>`，视频场景在序列开头放置单个 `<image>`，见原文 §C.2），按标准因果自回归目标（原文 Eq. 1）仅在回答序列 $\mathbf{X} _{a} = (x _{1}, \dots, x _{L})$ 上计算损失：
  $$p(\mathbf{X} _{a} \mid \mathbf{X} _{v}, \mathbf{X} _{q}) = \prod _{i=1}^{L} p\big(x _{i} \mid \mathbf{X} _{v},\; \mathbf{X} _{q, <i},\; \mathbf{X} _{a, <i}\big)$$

### 2. Higher AnyRes 与跨场景均衡 Token 预算机制（§3.2，Eq. 2，Figure 2–3，§C.1）

作者通过实验发现：**在固定算力预算下，优先扩大输入像素分辨率、再对特征图做空间双线性池化，比盲目堆高视觉 token 总数更划算**（原文 §3.2）。

设单张高分辨率图像匹配的最小切块网格配置为宽 $a$ 块、高 $b$ 块（每个局部 crop 分辨率为 $384 \times 384$），外加 $1$ 张缩放到 $384 \times 384$ 的全局缩略图（base image）。若每个输入块经 SigLIP 产出 $T = 729$ 个 token，则池化前原始视觉 token 总数为 $L _{\text{raw}} = (a \times b + 1) \times T$。给定总视觉 token 阈值上限 $\tau$，**Higher AnyRes** 按式 (2) 动态调整每块的 token 数（超出阈值时在二维特征网格上执行双线性插值降采样）：

$$T _{\text{new}} = \begin{cases} \left\lfloor \dfrac{\tau}{a \times b + 1} \right\rfloor, & \text{若 } L _{\text{raw}} > \tau \cr T, & \text{若 } L _{\text{raw}} \le \tau \end{cases}$$

更关键的设计在于 **Figure 3 的跨场景视觉 Token 预算对齐**——作者刻意将单图、多图、视频三种模态的最大视觉序列长度控制在 **6,000～8,800 token 的同一区间**：

```
【单图 Single-Image: AnyResMax-9】
  1 张全局缩略图 (729) + 最多 N ≤ 9 张高清局部切块 (N × 729)
  ──► 上限 (1 + 9) × 729 = 7,290 视觉 tokens  (若切到 6×6=36 块超上限, 按式(2)双线性池化封顶)

【多图 Multi-Image】
  不做多块切分; 每张图保持宽高比零填充进 384×384, 过 SigLIP 后剔除 pad token
  ──► 训练每条最多 12 张图: 上限 12 × 729 = 8,748 视觉 tokens

【视频 Video】
  每帧缩放到 384×384 过 SigLIP 得 27×27=729 特征, 经 2×2 双线性插值压成 14×14 = 196 tokens/帧
  ──► 每段视频均匀采样最多 32 帧: 上限 32 × 196 = 6,272 视觉 tokens

  ★ 核心物理直觉 (§3.2 & §C.1):
     "一张超高清切块单图 ≈ 一组空间相邻的多图 ≈ 一段短时序视频"
     用海量高质量单图长序列 (7,290 tokens) 提前训练 LLM 处理长视觉上下文, 视频迁移水到渠成!
```

- **最小算例（式 2 阈值池化与三场景长度核验）**：
  1. 若一张长文档截图匹配到 $3 \times 3 = 9$ 块网格（`AnyResMax-9`），$L _{\text{raw}} = (9 + 1) \times 729 = 7{,}290 \le \tau$（取 $\tau = 7{,}290$），无需降采样，完整保留 $7{,}290$ 个高分辨率 token；
  2. 若在扩展配置 $\lbrace 1\times 1, \dots, 6\times 6 \rbrace$（Table 1）下输入一张超高分辨率大图切出 $6 \times 6 = 36$ 个局部块 + $1$ 张全局图（共 $37$ 份视图），原始 token 数 $L _{\text{raw}} = 37 \times 729 = 26{,}973 > 7{,}290$，触发双线性插值后每份视图被压缩为 $T _{\text{new}} = \lfloor 7290 / 37 \rfloor = 197$ 个 token（约 $14 \times 14$ 网格），总视觉 token 严格封顶在 $37 \times 197 = 7{,}289 \le 7{,}290$，恰好与 32 帧视频的 $32 \times 196 = 6{,}272$ token 密度一致！

### 3. 四步递进式训练课程与合成知识注入（§4–§5，Table 1，Figure 4–5）

为了在有限算力下最大化知识密度并稳定扩展序列长度，训练被拆解为四个递进阶段（每阶段仅跑 1 epoch；从 Stage-1.5 起全模型解冻，**视觉编码器学习率 $2 \times 10^{-6}$ 设为投影层与 LLM 学习率 $1 \times 10^{-5}$ 的 $1/5$**，防止破坏预训练视觉特征）：

| 训练阶段 | 样本规模与核心数据组成 | 视觉分辨率与最大 Token | 可训练模块 | 学习率 ($\psi _{\text{vision}}$ / $\lbrace \theta, \phi \rbrace$) |
| :--- | :--- | :---: | :---: | :---: |
| **Stage-1：图文对齐** | **558K** LCS 图文对 | $384\text{px}$，$729$ tokens | 仅两层 MLP | — / $1 \times 10^{-3}$ |
| **Stage-1.5：高质量知识学习** | **4.0M**（**99.8% 为合成数据**：LLaVA-NeXT-34B 重标注详细描述 3.5M + UReader/SynDOG 文档 OCR 1.1M + GPT-4V 中文详述 92K + Evo-Instruct 纯文本 143K） | AnyRes 最高 $2\times 2$，$\text{Max } 729 \times 5 = 3{,}645$ | 全模型（ViT + MLP + LLM） | $2 \times 10^{-6}$ / $1 \times 10^{-5}$ |
| **Stage-2a：单图指令微调（SI）** | **3.2M** 均衡单图集（通用问答 36.1%、文档/图表/屏幕 20.6%、数学推理 20.1%、通用 OCR 8.9%、Magpie-Pro 纯文本对话 14.3%） | Higher AnyRes 至 $\lbrace 6\times 6 \rbrace$，$\text{Max } 729 \times 10 = 7{,}290$ | 全模型 | $2 \times 10^{-6}$ / $1 \times 10^{-5}$ |
| **Stage-2b：全场景混合（OneVision）** | **约 1.6M** 跨模态混合（继承 [M4-Instruct](/papers/llava-next-interleave/) 的 560K 多图 + 350K 视频 [含 ShareGPT4Video 255K 等] + 从 Stage-2a 重采样的 800K 精选单图） | 单图 7,290 / 多图 8,748 / 视频 6,272（Fig. 3） | 全模型 | $2 \times 10^{-6}$ / $1 \times 10^{-5}$ |

> 注：原文 §4.2 正文所列 Stage-2b 三项子数相加为 $560\text{K} + 350\text{K} + 800\text{K} = 1{,}710\text{K}$（约数记为 1.6M；原文 Figure 5 饼图另按子集计为多图 43.0%、单图 31.2%、视频 25.9%）。这一阶段**不再引入任何新单图数据**，纯粹靠最后一步轻量混训激活跨模态迁移。

---

## 关键实验与消融

全部评测基于 `LMMs-Eval` 框架在 **0-shot、贪心解码（Greedy Decoding）** 下统一运行（原文 §6，Table 2–Table 5）。表中记 Stage-2a 结束后的单图检查点为 **`(SI)`**，Stage-2b 结束后的最终模型为 **`LLaVA-OV`**。

### 1. 三档规模（0.5B / 7B / 72B）跨三大模态主表对比（Table 2–Table 5）

| 模态场景 | 评测基准 | 考察核心能力 | LLaVA-OV-0.5B | LLaVA-OV-7B | LLaVA-OV-72B | GPT-4V | GPT-4o |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **单图** | **DocVQA** (test) | 扫描文档细粒度阅读 | 70.0 | 87.5 | **91.3** | 88.4 | **92.8** |
| **单图** | **ChartQA** (test) | 统计图表数值推理 | 61.4 | 80.0 | **83.7** | 78.5 | **85.7** |
| **单图** | **AI2D** (test) | 科学示意图解析 | 57.1 | 81.4 | **85.6** | 78.2 | **94.2** |
| **单图** | **MathVista** (testmini) | 视觉数学综合推理 | 34.8 | 63.2 | **67.5** | 49.9 | 63.8 |
| **单图** | **MMMU** (val) | 大学跨学科综合考题 | 31.4 | 48.8 | **56.8** | **56.8** | **69.1** |
| **单图** | **MMBench** (en-dev) | 综合感知与推理 | 52.1 | 80.8 | **85.9** | 75.0 | — |
| **多图 / 3D** | **LLaVA-Interleave** (域外) | 跨域多图泛化推理 | 33.3 | 64.2 | **79.9** | 60.3 | — |
| **多图 / 3D** | **Mantis-Eval** | 野外多图对比推理 | 39.6 | 64.2 | **77.6** | 62.7 | — |
| **多图 / 3D** | **ScanQA / nuScenes** | 室内 3D / 驾驶多视角 | 29.4 / 70.5 | 30.1 / **79.8** | **35.8** / 78.8 | 32.6 / 63.7 | — |
| **视频** | **EgoSchema** (test) | 第一视角长程视频推理 | 26.8 | 60.1 | **62.0** | — | — |
| **视频** | **MLVU** (m-avg) | 长视频综合理解 | 50.3 | 64.7 | **68.0** | 49.2 | 64.6 |
| **视频** | **VideoMME** (无字幕/有字幕) | 多领域中长视频理解 | 44.0 / 43.5 | 58.2 / 61.5 | **66.2 / 69.5** | 59.9 / 63.3 | **71.9 / 77.2** |

### 2. “单图检查点 (SI) vs 全场景检查点 (OV)”任务迁移定量证据

对比 Stage-2a 仅见过单图的 `LLaVA-OV (SI)` 与 Stage-2b 混训后的 `LLaVA-OV`（原文 Table 3, 4, 5），揭示了三条极有价值的迁移规律：

1. **零视频训练下的惊人零样本视频基线**：**连一帧视频都没训过**的 `LLaVA-OV-7B (SI)` 和 `72B (SI)`，直接在 ActivityNet-QA 上拿到 **55.1% / 62.1%**，在 EgoSchema 上拿到 **52.9% / 58.6%**，在 VideoMME 上拿到 **55.0% / 64.8%**（72B 单图模型零样本做视频甚至已经超过了 GPT-4V 的 59.9%！）。这直接证实了“用 AnyRes 长视觉 token 序列模仿视频”的架构假设。
2. **Stage-2b 混训双向增强数学与时序/3D 推理**：加入 1.6M 多图与视频混训后，7B 模型的 EgoSchema 从 $52.9 \to 60.1$（**+7.2**）、找不同 Spot-the-Diff 从 $7.9 \to 39.2$（**+31.3**）、具身家务 ALFRED 从 $32.0 \to 61.0$（**+29.0**），甚至反哺单图 MathVista 从 $56.1 \to 63.2$（**+7.1**）。论文第 7 节还展示了训练集中未显式包含的**图表+流程图跨图联合推理、手机 GUI 连续操作导航、Set-of-Mark 视觉标记指代与视频动作计数**等涌现技能。
3. **极小模型（0.5B）的容量挤占反例**：在 7B 和 72B 上全线正迁移的同时，`LLaVA-OV-0.5B` 经过 Stage-2b 混训后，EgoSchema 反而从 `0.5B (SI)` 的 **33.1% 掉到了 26.8%（-6.3 分）**（原文 Table 5）。这说明当语言主干容量过小（仅 5 亿参数）时，强行塞入单图、多图、视频三套长序列任务会引发严重的容量竞争与遗忘。

---

## 失效边界与工程代价

1. **7,000+ 视觉 Token 带来的高昂推理延迟与显存墙**：单图最多 7,290 token、多图最多 8,748 token 的长序列策略虽然喂饱了文档 OCR 和视频迁移，但让 LLM 预填充（Prefill）阶段的注意力计算与 KV Cache 成倍膨胀。在具身机器人的板载计算单元上，数千个视觉 token 会将单次推理帧率压低至 **< 1–2 Hz**，无法直接跑高频闭环伺服（只适合异步高层任务规划、异常检测或离线轨迹重标注；若做端侧实时控制，需退回低切块网格或采用视觉 token 剪枝）。
2. **端侧小模型（0.5B）跨模态混训负迁移**：如 Table 5 所示，0.5B 模型在需要复杂时间因果推理的 EgoSchema 上仅 26.8%（甚至不如混训前），且 MMMU 仅 31.4%（接近四选一随机猜测上限），不能指望亚十亿参数小模型同时兼顾高清感知与多步长程逻辑规划。
3. **固定 32 帧抽样与无显式 3D 度量几何**：视频分支最多均匀抽取 32 帧且每帧压缩到 $14 \times 14 = 196$ token，面对数十分钟长程家庭服务录像或毫秒级精密插拔接触瞬间，既无流式记忆缓存（Streaming KV Memory）也看不清细小形变；多视角 3D 分支同样不含深度图或相机外参投影，无法直接输出精确的三维末端执行器坐标。
4. **开放式真实对话与偏好对齐差距**：在 Vibe-Eval（72B 50.7 vs GPT-4o 63.1）和 LLaVA-Wilder 开放聊天基准上，仅做 SFT 未做大规模多模态 RLHF/DPO 的 LLaVA-OneVision 与顶尖闭源模型仍有超 10 分差距；此外部分由 Azure OpenAI 生成或涉及用户隐私的子集受政策限制未能随开源包直接放出（原文 §6, Appendix E.4）。

---

## 技术谱系与导读关联

- **教程主线位置**：位于 **[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 的家族收官位置，并衔接 **[Ch18: 多模态生态](../guide/ch18-multimodal.md)**。
- **LLaVA 四代演进完整闭环**：
  - [LLaVA](/papers/llava/)（2023.04）：224px + 线性层 + 158K GPT-4 合成指令，跑通“视觉指令微调”；
  - [LLaVA-1.5](/papers/llava-1-5/)（2023.10）：336px + 两层 MLP + 665K 学术混合数据 + 格式提示，打赢复杂桥接；
  - [LLaVA-NeXT-Interleave](/papers/llava-next-interleave/)（2024.07）：M4 图文交错格式 + M4-Instruct（1.18M），统一多图/视频/3D 输入；
  - **LLaVA-OneVision**（2024.08）：Higher AnyRes 均衡 token 预算 + 4M 合成知识 Stage-1.5 + Qwen-2（0.5B–72B），坐实跨场景任务迁移。
- **横向竞品与具身衔接**：与走“自训 6B 视觉塔 + Pixel Unshuffle 压缩 + 测试时思维链扩展”的 [InternVL 2.5](/papers/internvl-2-5/)、走“原生可变分辨率 ViT + 2D-RoPE”的 [Pixtral 12B](/papers/pixtral-12b/) 并称 2024 下半年三大开源多模态底座，常被直接用作下游具身机器人 VLA（**[Ch12](../guide/ch12-openvla-vlas-mla.md)**）与世界模型数据标注器的通用视觉-语言主干。

---

## 原文信息

- **论文标题**：LLaVA-OneVision: Easy Visual Task Transfer
- **作者**：Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, Chunyuan Li（ByteDance, S-Lab NTU, CUHK, HKUST）
- **发表年份**：2024（arXiv:2408.03326，后发表于 TMLR）
- **论文与代码**：[arXiv:2408.03326](https://arxiv.org/abs/2408.03326) ｜ [项目主页](https://llava-vl.github.io/blog/2024-08-05-llava-onevision/) ｜ [GitHub](https://github.com/LLaVA-VL/LLaVA-NeXT)

```bibtex
@article{li2024llavaonevision,
  title   = {LLaVA-OneVision: Easy Visual Task Transfer},
  author  = {Li, Bo and Zhang, Yuanhan and Guo, Dong and Zhang, Renrui and Li, Feng and Zhang, Hao and Zhang, Kaichen and Zhang, Peiyuan and Li, Yanwei and Liu, Ziwei and Li, Chunyuan},
  journal = {arXiv preprint arXiv:2408.03326},
  year    = {2024}
}
```
