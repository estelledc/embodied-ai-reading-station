---
title: "OpenVLA: An Open-Source Vision-Language-Action Model"
slug: openvla
difficulty: ⭐⭐⭐
status: deep-read
task: required
来源: papers/openvla/paper.md
generated_at: 2026-06-25
era: classic
num: 4
topic: vla
year: 2024
venue: CoRL
---

# OpenVLA：7B 全开源视觉-语言-动作基座模型与高效微调体系

## 一句话总结（TL;DR）

**OpenVLA**（Kim et al., CoRL 2024）以 **Prismatic-7B** 视觉语言模型（**DINOv2 + SigLIP 双视觉编码器 + Llama-2 7B**）为骨架，将 7 自由度末端控制动作按 **第 1–99 百分位区间均匀离散化为 256 个分箱**并覆写 Llama 词表末尾 256 个生僻词元，在 [Open X-Embodiment](/papers/open-x-embodiment/) 精选的 **97 万条跨机器人操作轨迹**上解冻视觉主干端到端预训练 27 轮。仅凭 **1/7 参数量（7B vs 55B）**，OpenVLA 在 WidowX 与 Google Robot 共 29 项真机任务上以平均 **+16.5 个百分点**击败闭源巨无霸 `RT-2-X`，同时首次打通了 **单卡 A100 LoRA 微调（仅训 $1.4\%$ 参数追平全参微调）** 与 **7 GB 显存 `int4` 无损量化推理** 的全开源生态。

---

## 场景与核心痛点

在 OpenVLA 问世前，想让一台真实机械臂根据开放自然语言指令在杂乱桌面上泛化操作（如“从水槽旁拿紫茄子放进锅里”“在多件杂物中挑出指定饮品”），研究者困在两条路线的夹缝中：

1. **闭源巨型 VLA（[RT-2](/papers/rt-2/) / `RT-2-X` 55B）算力昂贵且不可获取**：`RT-2-X` 证明了预训练 VLM 迁移到跨本体控制的威力，但模型权重、数据清洗管线与训练细节全部闭源，且 $55\text{B}$ 参数必须挂载在多 TPU 云端集群上运行，学术实验室既无法下载复现，更无从知道如何把数十亿参数的 VLA 低成本微调到自家的新机械臂上。
2. **从零训练的轻量开源通用策略（[Octo](/papers/octo/) 93M、`RT-1-X` 35M）缺乏互联网视觉-语义先验**：这类模型仅在数十万条实验室机器人录像上从头训练浅层视觉编码器，没见过十亿级开放世界图像；一旦遇到背景剧烈变动、新颖物体外观或需精细图文接地的指令，在 [BridgeData V2](/papers/bridgedata-v2/) 17 项真机任务上平均成功率仅 **18.5%–20.0%**。
3. **现成开源 VLM（如单流 [LLaVA](/papers/llava/)）直接转 VLA 存在空间几何短板与训练配方盲区**：标准图文对话训练习惯**冻结 CLIP/SigLIP 视觉编码器**并仅跑 1–2 个 epoch。然而对比学习视觉主干擅长高层语义分类却丢失像素级三维空间边缘定位；若直接冻结视觉主干在机器人视角下微调，夹爪极易出现厘米级对位偏差甚至姿态失稳（原文 Table 10 实测冻结视觉主干成功率从 **80.0% 暴跌至 46.7%**）。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：OpenVLA 预训练与下游多机器人闭环控制/高效微调总览](../papers/openvla/images/img_000.jpg)

*Figure 1（论文原图）：在 97 万条 OXE 跨形态轨迹上微调含双视觉主干的 Base VLM（Llama-2 7B），既可开箱零样本驱动多种机械臂，也支持通过 LoRA 参数高效微调适配全新工位。*

![Figure 2：OpenVLA 三段式模型架构（DINOv2 + SigLIP 双流融合 + Llama-2 7B + 动作反量化器）](../papers/openvla/images/img_029.jpg)

*Figure 2（论文原图）：输入 $224 \times 224$ 图像并行流经 DINOv2（补齐细粒度空间几何）与 SigLIP（提供开放词汇语义），通道拼接后经两层 MLP 映射为视觉词元，与语言提示词拼入 Llama-2 7B 自回归输出 7 个动作词元并查表反量化。*
<!-- paper-figures:end -->

### 1. 双视觉流张量变换与生僻词元覆写链路

OpenVLA 总参数量 **$7,188.1\text{M}$（约 $7.2\text{B}$）**，其中双视觉编码器约 $600\text{M}$、Llama-2 主干约 $6.6\text{B}$。单帧单步闭环推理的完整张量形状如下：

```text
单帧第三人称 RGB 图像 I_t: [224, 224, 3]
  ├──► DINOv2 ViT-L/14 (解冻端到端更新, patch=14 → 16×16=256 块) ──► F_dino: [256, 1024] (强空间几何与深度边缘)
  └──► SigLIP ViT-So400M/14 (解冻端到端更新, 256 块)             ──► F_sig:  [256, 1152] (强开放词汇与属性语义)
        │  沿特征通道维逐块对齐拼接 (Channel-wise Concatenation)
        ▼
  融合多尺度视觉特征 F_fused: [256, 2176] ──► 2 层 GeLU MLP Projector ──► 视觉词元序列 V_t: [256, 4096]
                                                                                │
  指令模板 "In: What action should the robot take to {task}?\nOut:" ──► Llama BPE 分词 ──► L_t: [N_txt, 4096]
                                                                                │
                                                                                ▼ 序列拼接 [256 + N_txt, 4096]
                         Llama-2 7B 自回归语言主干 (32 层, hidden = 4096, 词表大小 |V| = 32,000)
                                                                                │
                                                                                ▼ 连续 7 步因果自回归贪心解码
        输出词表末尾 256 个槽位 ID (Token ID ∈ {31744, ..., 31999} 对应分箱索引 b_1..b_7 ∈ {0..255})
                                                                                │
                                                                                ▼ 按对应数据集第 1%/99% 分位数反归一化
        7-DoF 连续末端控制指令 a_t = [Δx, Δy, Δz, Δroll, Δpitch, Δyaw, Gripper] ∈ R^7 (RTX 4090 ~6 Hz 闭环)
```

### 2. 核心数学公式：分位数抗离群分箱、动作掩码交叉熵与 LoRA 低秩适配

**（1）第 1–99 百分位截断的 256-Bin 均匀离散化**

异构遥操数据集（如 OXE 中的人类失误碰撞帧或传感器跳变帧）常含极端动作离群尖峰。若像 [RT-1](/papers/rt-1/) / [RT-2](/papers/rt-2/) 那样按全局 `min-max` 划分区间，单个极端值会把整个 `[-max, +max]` 撑大数倍，导致常规微动全部挤在中央十几个桶内丧失分辨率。OpenVLA 统计每个数据集第 $d \in \lbrace 1, \dots, 7 \rbrace$ 维动作的 **第 $1$ 百分位数 $q _ {d}^{(0.01)}$ 与第 $99$ 百分位数 $q _ {d}^{(0.99)}$**，先线性归一化裁剪至 $[-1, +1]$，再均匀映射为分箱编号 $b _ {t, d} \in \lbrace 0, \dots, 255 \rbrace$ 并绑定至 Llama-2 词表最末尾的 256 个生僻词元（因 Llama-2 原生仅预留 100 个特殊词元，不够容纳 256 档）：

$$\tilde{a} _ {t, d} = \text{clip}\left( 2 \cdot \frac{a _ {t, d} - q _ {d}^{(0.01)}}{q _ {d}^{(0.99)} - q _ {d}^{(0.01)}} - 1, \; -1, \; +1 \right), \qquad b _ {t, d} = \left\lfloor 255 \cdot \frac{\tilde{a} _ {t, d} + 1}{2} + \frac{1}{2} \right\rfloor$$

$$\text{TokenID}(b _ {t, d}) = \lvert \mathcal{V} \rvert - 1 - b _ {t, d} = 31999 - b _ {t, d}$$

推理反量化时由 $\hat{\tilde{a}} _ {t, d} = \frac{2 \hat{b} _ {t, d}}{255} - 1$ 线性逆映射回物理增量 $\hat{a} _ {t, d} = q _ {d}^{(0.01)} + \frac{\hat{\tilde{a}} _ {t, d} + 1}{2}\big(q _ {d}^{(0.99)} - q _ {d}^{(0.01)}\big)$。

**（2）仅针对动作词元的自回归交叉熵损失**

训练期屏蔽视觉前缀 $\mathbf{V} _ {t}$ 与文本提示词 $\mathbf{L} _ {t}$ 的预测损失，**仅对 7 个目标动作词元 $y _ {1 : 7}^{\text{act}}$ 计算负对数似然**，端到端同时反传更新 Llama-2、MLP 投影器以及解冻的 DINOv2 与 SigLIP 参数 $\Theta = (\theta _ {\text{llm}}, \theta _ {\text{proj}}, \theta _ {\text{dino}}, \theta _ {\text{sig}})$：

$$\mathcal{L} _ {\text{OpenVLA}}(\Theta) = - \sum _ {d = 1}^{7} \ln p _ {\Theta}\Big(y _ {d}^{\text{act}} \;\Big|\; \mathbf{V} _ {t}, \, \mathbf{L} _ {t}, \, y _ {< d}^{\text{act}}\Big)$$

**（3）全线性层低秩微调（LoRA）**

下游适配新机器人时冻结全部预训练权重 $\mathbf{W} _ {0} \in \mathbb{R}^{d _ {\text{out}} \times d _ {\text{in}}}$，向视觉与语言主干的所有线性层注入秩 $r = 32$ 的低秩增量矩阵（$\mathbf{B}$ 零初始化，$\mathbf{A}$ 高斯初始化）：

$$\mathbf{h} = \mathbf{W} _ {0} \mathbf{x} + \frac{\alpha}{r} \mathbf{B}\mathbf{A} \mathbf{x}, \qquad \mathbf{A} \in \mathbb{R}^{r \times d _ {\text{in}}}, \quad \mathbf{B} \in \mathbb{R}^{d _ {\text{out}} \times r}, \quad r = 32 \ll \min(d _ {\text{in}}, d _ {\text{out}})$$

### 3. 最小手算算例：Min-Max vs 分位数截断分辨率对比与显存账本

1. **为什么分位数截断能救回 $5\times$ 精细控制精度**：
   - 假设某数据集正常桌面单步位移 $98\%$ 落在 $[-0.02, +0.02]\text{ m}$（跨度 $40\text{ mm}$），但存在 $0.2\%$ 的遥操急停异常帧达到 $\pm 0.10\text{ m}$（跨度 $200\text{ mm}$）。
   - 若用朴素 `Min-Max` 归一化：每格宽度为 $200\text{ mm} / 255 \approx \mathbf{0.784\text{ mm}}$，高达 $80\%$ 的离散桶被闲置在极端异常区；
   - 改用 OpenVLA 的 **$[q^{(0.01)}, q^{(0.99)}]$ 截断**：有效区间聚焦回 $[-0.02, +0.02]\text{ m}$，每格物理步长精细至 $40\text{ mm} / 255 \approx \mathbf{0.157\text{ mm}}$，**有效动作分辨率直接提升 $5.0\times$**！
2. **显存与量化部署账本（核对自原文 Table 1 & Figure 6）**：
   - `bfloat16` 推理权重体积：$7.19 \times 10^{9} \times 2\text{ Bytes} \approx \mathbf{14.38\text{ GB}}$（加激活共占 **$16.8\text{ GB}$** 显存，单卡 RTX 4090 `24 GB` 可跑约 $6\text{ Hz}$）；
   - `int4` 权重量化推理：$7.19 \times 10^{9} \times 0.5\text{ Bytes} \approx 3.6\text{ GB}$ 权重（加视觉编码器 `bf16` 与运行时缓存总显存压至 **$7.0\text{ GB}$**），一张 12 GB 笔记本/桌面级 RTX 4070 即可无损部署；
   - `LoRA (r=32)` 训练显存：可训练参数仅 **$97.6\text{M}$**（占 $7,188.1\text{M}$ 的 **$1.36\%$**），省去 $7\text{B}$ 优化器二阶动量状态后，`batch=16` 训练峰值显存从双卡 FSDP 的 **`163.3 GB` 骤降至单卡 A100 可容纳的 `59.7 GB`**。

---

## 关键实验与消融

<!-- paper-figures:begin -->

![Figure 3：OpenVLA 在 97 万条 OXE 数据集上的训练底座与 BridgeData V2 WidowX 五维泛化真机对比](../papers/openvla/images/img_001.jpg)

*Figure 3a（论文原图）：OpenVLA 从 Open X-Embodiment 清洗并按多样性加权混合出 97 万条单臂真机轨迹（训练后期剔除拟合度过低的 DROID 子集以保护主分布精度）。*

![Figure 3b：BridgeData V2 WidowX 17 项真机任务五维泛化成功率柱状图](../papers/openvla/images/img_032.jpg)

*Figure 3b（论文原图）：从左至右对比 RT-1-X（蓝）、Octo（橙）、55B RT-2-X（绿）与 7B OpenVLA（红）在总平均（70.6% vs 50.6%）及视觉、运动、物理、语义、语言接地五大泛化维度的真机表现。*
<!-- paper-figures:end -->

### 1. 开箱多机器人真机评测与 LIBERO 仿真基准（核对自原文 Section 5.1, Figure 3–4 & Table 12）

| 评测平台与任务子集 | `RT-1-X` (35M) | [Octo](/papers/octo/) (93M) | `RT-2-X` (55B, 闭源) | **OpenVLA (7B, 全开源)** | 核心胜负归因 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **[BridgeData V2](/papers/bridgedata-v2/) WidowX 总平均（17 任务, 170 次试验）** | 18.5% | 20.0% | 50.6% | **70.6%** | **比 55B RT-2-X 高 +20.0 个百分点** |
| ↳ 细分：视觉泛化 / 运动泛化 / 物理泛化 | 8.0% / 25.0% / 10.0% | 29.0% / 7.5% / 20.0% | 52.0% / 55.0% / 26.7% | **87.0%** / **60.0%** / **76.7%** | DINOv2+解冻视觉使物理姿态与杂乱背景大幅领先 |
| ↳ 细分：语义泛化 / 多物体语言接地 | 26.3% / 30.0% | 0.0% / 40.0% | **38.8%** / 85.0% | 36.3% / **90.0%** | 多物体抗干扰指代定位达 90% |
| **Google Robot 总平均（12 任务, 60 次试验）** | 49.2% | — | 78.3% | **85.0%** | 跨 29 项真机任务综合领先 RT-2-X **+16.5%** |
| ↳ Google Robot 互联网新概念语义泛化专项 | — | — | **80.0%** | 60.0% | **唯一输给 RT-2-X 项**：纯机器人训练冲淡了部分名人/网梗记忆 |
| **[LIBERO](/papers/libero/) 四大仿真套件微调总平均（Table 12）** | — | 75.1 ± 0.6% | — | **76.5 ± 0.6%** | 高于从零训 [Diffusion Policy](/papers/diffusion-policy/) (72.4%)，但 `LIBERO-Long` 仅 53.7% |

此外在 7 项全新 **Franka-Tabletop（5 Hz）与 Franka-DROID（15 Hz）** 少样本（10–150 条演示）微调评测中（原文 Figure 5 & Table 7），从零训练的 Diffusion Policy 虽在窄域单指令定点任务上略占平滑优势，但在涉及多物体语言指令切换的任务上严重掉点；OpenVLA 取得全场最高综合平均成功率（领先从零 Diffusion Policy **+20.4%**），且是唯一在全部任务上成功率均 $\ge 50\%$ 的策略。

### 2. 预训练配方、LoRA 微调与量化部署硬消融（核对自原文 Table 1, Table 5, Table 9 & Table 10）

| 消融实验组 | 对比策略 / 模型变体 | 成功率（均值 ± 标准误） | 可训参数 / 显存开销 | 关键工程铁律 |
| :--- | :--- | :---: | :---: | :--- |
| **微调策略消融**（Table 1，Franka 33 次试验） | **Full FT（全参微调）** | **69.7 ± 7.2%** | 7,188.1M / 163.3 GB (2 卡) | 性能天花板，但需多卡 FSDP |
| | **LoRA ($r = 32$，全线性层)** | **68.2 ± 7.5%** | **97.6M (1.36%) / 59.7 GB** | **单卡 A100 追平全量微调（差距仅 1.5%）** |
| | Sandwich FT（仅解冻视觉+词表+末层） | 62.1 ± 7.9% | 914.2M / 64.0 GB | 缺少深层 LLM 适配掉点 7.6% |
| | **Frozen Vision（冻结视觉只训 LLM）** | 47.0 ± 6.9% | 6,760.4M / 156.2 GB | 证明**视觉编码器绝不能冻结** |
| | Last Layer Only（仅微调末层与词表） | 30.3 ± 6.1% | 465.1M / 51.4 GB | 严重欠拟合 |
| **预训练视觉解冻**（Table 10，Bridge WidowX） | **解冻双视觉主干** vs 冻结双视觉主干 | **80.0%** vs **46.7%** | — | 机器人斜俯视近景必须更新视觉特征，否则高出 33.3% 差距 |
| **数据与双眼消融**（Table 9，Bridge 8 任务） | **完整 OpenVLA** vs 仅训 Bridge 数据 vs **再删掉 DINOv2** | **76.3%** vs 45.6% vs **40.6%** | — | OXE 跨本体预训练贡献 **+30.7%**；DINOv2 空间特征额外贡献 **+5.0%** |
| **推理精度量化**（Table 5，Bridge 8 任务） | **`bfloat16`** vs `int8` vs **`int4` 量化** | **71.3%** vs 58.1% vs **71.9%** | 16.8 GB vs 8.5 GB vs **7.0 GB** | `int8` 算子反量化过慢掉帧导致闭环掉点；**`int4` 速度快且精度零损失** |

*注：原文还披露了两项反 VLM 常识的预训练经验——① 将图像分辨率从 $224 \times 224$ 升至 $384 \times 384$ 会使视觉词元暴增近 $3\times$、训练耗时翻 3 倍，但真机成功率**零提升**；② 机器人数据集规模远小于百亿图文语料，必须连续训练高达 **27 个 epoch**（耗时 64 张 A100 × 14 天 = 21,500 A100-hours，云算力成本约 3 至 6 万美元）直至动作词元准确率越过 $95\%$ 才充分收敛。*

---

## 失效边界与工程代价

1. **7 步串行自回归锁死低帧率（4–6 Hz），无法胜任高频灵巧控制**：每拍必须串行跑 7 次 7B 解码，在 A100 上吞吐仅 $4.2\text{--}8\text{ Hz}$、RTX 4090 上约 $6\text{ Hz}$。面对 $25\text{--}50\text{ Hz}$ 的双臂 ALOHA 动态插装或折衣任务严重卡顿（后由原班人马通过并行连续分块的 [OpenVLA-OFT](/papers/openvla-oft/) 提速 $26\times$ 彻底攻克）。
2. **仅吃单视角单帧图像且无本体状态输入**：原版架构既不输入历史帧序列、也不接入腕部近景相机和机械臂关节本体状态（Proprioception）。面对需要闭环速度记忆（如判断抽屉刚正在推还是在拉）或主相机被手臂自遮挡的精细对位任务（`LIBERO-Long` 仅 **53.7%**）力不从心。
3. **纯机器人数据预训练引发部分互联网语义遗忘**：与 [RT-2](/papers/rt-2/) 每个批次保留 34%–50% 网页图文联合微调不同，OpenVLA 为节约 21,500 A100-hours 预算，在 27 轮预训练中**未混入互联网图文数据**，导致训练后对机器人数据外罕见名人照片/网梗的识别率弱于 RT-2-X（60% vs 80%）。
4. **256-Bin 离散量化上限与单臂训练局限**：预训练过滤掉了全部双臂与灵巧手数据，无法开箱零样本控制双臂；且高反光、透明环状物体（如透明胶带卷）依然是 2D 视觉主干的高频抓空区。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](../guide/ch12-openvla-vlas-mla.md) 的头号主讲标杆，直接承接 [Ch11: RT-1 / RT-2](../guide/ch11-rt1-rt2.md) 的闭源 VLA 范式与 [Ch09: BLIP-2 / LLaVA](../guide/ch09-blip2-llava.md) 的开源多模态投影架构。
- **前后演化坐标**：
  - **直接继承与超越**：吸收 [RT-2](/papers/rt-2/) 的生僻词元动作化思路、[SigLIP](/papers/siglip/) + DINOv2 双流 Prismatic VLM 地基与 [Octo](/papers/octo/) 的 [Open X-Embodiment](/papers/open-x-embodiment/) 多样性采样权重，终结了高性能 VLA 闭源垄断；
  - **催生 2024–2025 全系列改进分支**（几乎全部以 OpenVLA 为第一基准或底座）：
    - **提速与连续分块微调**：原团队续作 [OpenVLA-OFT](/papers/openvla-oft/)（并行解码 + 动作分块 + L1 连续头，LIBERO `76.5%` $\to$ `97.1%`，吞吐 $26\times$）；
    - **独立扩散/流匹配动作专家**：[$\pi _ {0}$](/papers/pi0/)、[CogACT](/papers/cogact/)、[RDT-1B](/papers/rdt-1b/)、[DexVLA](/papers/dexvla/)；
    - **补齐历史轨迹与三维空间感知**：[TraceVLA](/papers/tracevla/)（在 OpenVLA 上叠加视觉轨迹提示）与 [SpatialVLA](/papers/spatialvla/)（注入自中心 3D 位置编码）；
    - **端侧极小化与线性注意力替代**：[TinyVLA](/papers/tinyvla/)、[SmolVLA](/papers/smolvla/) 与 [RoboMamba](/papers/robomamba/)。

---

## 原文信息

- **arXiv**：[2406.09246](https://arxiv.org/abs/2406.09246)（CoRL 2024）
- **项目主页、代码与权重**：[openvla.github.io](https://openvla.github.io) · [github.com/openvla/openvla](https://github.com/openvla/openvla) · [huggingface.co/openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b)

```bibtex
@inproceedings{kim2024openvla,
  title     = {OpenVLA: An Open-Source Vision-Language-Action Model},
  author    = {Kim, Moo Jin and Pertsch, Karl and Karamcheti, Siddharth and Xiao, Ted and Balakrishna, Ashwin and Nair, Suraj and Rafailov, Rafael and Foster, Ethan and Lam, Grace and Sanketi, Pannag and others},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2024}
}
```
