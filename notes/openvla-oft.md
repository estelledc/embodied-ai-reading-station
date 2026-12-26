---
title: "OpenVLA-OFT"
slug: openvla-oft
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2502.19645"
venue: RSS
year: 2025
era: frontier
num: 118
generated_at: 2026-07-01
---

# OpenVLA-OFT：面向高速高成功率控制的 VLA 优化微调配方

## 一句话总结（TL;DR）

**OpenVLA-OFT（Optimized Fine-Tuning）**（Kim, Finn & Liang, RSS 2025）在不改动 [OpenVLA](/papers/openvla/) 7B 预训练视觉-语言主干的前提下，将下游微调输出机制解耦为三项正交改造：**双向注意力并行解码（Parallel Decoding）**、**多步动作分块（Action Chunking）** 与 **基于极简 L1 回归的连续动作头（Continuous MLP + L1 Loss）**，并在多视角双臂场景下叠加 **FiLM 语言特征调制（OFT+）**。该配方在单卡 A100 上将动作生成吞吐量从原版的 **$4.2\text{ Hz}$ 提升至 $109.7\text{ Hz}$（加速 $26.1\times$）**，把 [LIBERO](/papers/libero/) 四大仿真套件平均成功率从 **76.5% 推高至 97.1%**，并在 $25\text{ Hz}$ 双臂 ALOHA 真机灵巧操作上全面超越微调版 [$\pi _ {0}$](/papers/pi0/)、[RDT-1B](/papers/rdt-1b/) 以及从零训练的 [ACT](/papers/act-aloha/) 与 [Diffusion Policy](/papers/diffusion-policy/)。

---

## 场景与核心痛点

将开源 7B 基座 [OpenVLA](/papers/openvla/) 部署到双臂高频主从平台（如 $25\text{--}50\text{ Hz}$、14 自由度的 [ACT / ALOHA](/papers/act-aloha/) 叠衣服与舀取食材任务）或长时程多阶段桌面基准时，原版“逐维 256-bin 离散词元 + 因果自回归解码”暴露出三道结构性瓶颈：

1. **串行自回归解码锁死实时控制帧率**：原版生成单步 7 维动作需连续跑 7 次 7B 语言模型解码迭代，在 NVIDIA A100 上单步耗时 **$0.240\text{ s}$（吞吐仅 $4.2\text{ Hz}$）**；若迁移到 14 维双臂并预测未来 $K = 25$ 步（共 $350$ 个动作标量），串行自回归需要 350 次解码，延迟高达数秒，物理上根本无法闭环。
2. **256-Bin 离散量化台阶与单步无分块累积漂移**：256 档分箱强行截断亚毫米连续微调量，导致末端轨迹呈阶梯状高频微抖；同时单步马尔可夫预测（$K = 1$）缺乏跨时间步动量约束，在长视界任务（如 `LIBERO-Long`，原版仅 **53.7%**）上极易因微小误差累积或悬停帧歧义而卡死。
3. **多视角视觉输入诱发“语言失聪”捷径过拟合**：双臂平台通常同时喂入顶视、前视与左右腕部共 3–4 路相机（视觉词元膨胀至 $768\text{--}1024$ 个，远多于仅十余个词元的语言指令）。微调数据较少时，Llama 自注意力极易直接盯住腕部近景物体的空间位置走视觉捷径，而忽略指令中“把**黄玉米**放进锅（而非旁边的红辣椒）”的语义区分。

---

## 方法拆解

### 1. 张量数据流与双向并行查询架构（OFT / OFT+）

OFT 完整继承 OpenVLA 的 `DINOv2 + SigLIP` 双视觉编码器与 `Llama-2 7B` 权重，彻底拆除词表尾部的 256 个离散动作词元分类头，改用**空动作查询嵌入（Empty Action Query Embeddings）+ 局部双向注意力掩码 + 独立连续 MLP 回归头**：

```text
多视角图像 I_t^{1..M}: [M, 224, 224, 3] (LIBERO 取第三人称+腕部 M=2; ALOHA 取顶视+双腕 M=3~4)
  │  DINOv2 ViT-L/14 + SigLIP ViT-So400M 逐块特征拼接
  │  【OFT+ 专属增强】: 语言句向量生成 (γ, β) 对视觉块特征执行 FiLM 逐通道调制 (1+γ)⊙F + β，强制防止语言失聪!
  ▼
两层 MLP 视觉投影 ──► 视觉词元 V_t: [M × 256, 4096]  (M=1 为 256 词元; M=2 为 512 词元)
本体关节/末端状态 q_t: [D_q] ──► 状态 MLP 投影 ──► 本体词元 S_t: [1, 4096]
自然语言指令 ℓ ──► Llama 分词器嵌入 ──► 文本词元 L: [N_txt, 4096]
空动作槽位查询 E_query: [K × D_a, 4096]  (LIBERO: K=8, D_a=7 → 56 槽位; ALOHA: K=25, D_a=14 → 350 槽位)
  │
  ▼  拼接完整输入序列 [V_t ; S_t ; L ; E_query]，送入 Llama-2 7B (LoRA r=32 微调，动作区切换双向注意力!)
Llama 顶层动作槽位隐藏态 H_act: [K × D_a, 4096] ──► 重塑为步级特征 [K, D_a × 4096] (或逐槽位投影)
  │  4 层 ResNet/MLP 连续动作回归头 f_head (~单次前向直出，零去噪迭代!)
  ▼
未来 K 步连续动作块 Â_t = [â_t, â_{t+1}, ..., â_{t+K-1}] ∈ R^{K × D_a}  (A100 单次仅 73~112 ms，吞吐 71~110 Hz!)
```

### 2. 核心数学机制：混合双向掩码、并行 L1 回归与 FiLM 调制

**（1）前缀因果 + 动作块全双向的混合注意力掩码（Parallel Decoding Mask）**

记前缀多模态上下文（视觉 + 本体 + 文本，共 $N _ {\text{ctx}}$ 个词元）索引集为 $\mathcal{I} _ {\text{ctx}} = \lbrace 1, \dots, N _ {\text{ctx}} \rbrace$，尾部 $N _ {\text{act}} = K \cdot D _ {a}$ 个空动作查询词元索引集为 $\mathcal{I} _ {\text{act}} = \lbrace N _ {\text{ctx}} + 1, \dots, N _ {\text{ctx}} + N _ {\text{act}} \rbrace$。OFT 将第 $i$ 个位置对第 $j$ 个位置的加性注意力掩码 $M _ {ij}$ 改造为：

前缀区（$i \in \mathcal{I} _ {\text{ctx}}$）严格维持下三角因果可见性，而动作查询区（$i \in \mathcal{I} _ {\text{act}}$）同时对全部前缀与全体动作槽位开放双向可见性（其余非法跨区位置统一置 $M _ {ij} = -\infty$）：

$$M _ {ij} = 0 \quad \text{iff} \quad \Big(i \in \mathcal{I} _ {\text{ctx}} \land j \in \mathcal{I} _ {\text{ctx}} \land j \le i\Big) \;\lor\; \Big(i \in \mathcal{I} _ {\text{act}} \land j \in \mathcal{I} _ {\text{ctx}} \cup \mathcal{I} _ {\text{act}}\Big)$$

拆掉动作槽位间的下三角因果锁后，未来 $K$ 步、每步 $D _ {a}$ 维动作在**同一次 Transformer 前向传播**中同时并行协同建模，不再需要 $K \cdot D _ {a}$ 步 KV-Cache 串行循环。

**（2）极简连续动作块 L1 回归目标 vs 多步条件扩散目标**

记 MLP 动作头从顶层隐藏态 $\mathbf{H} _ {\text{act}}$ 直接映射出的连续动作块为 $\hat{\mathbf{A}} _ {t} = f _ {\text{head}}(\mathbf{H} _ {\text{act}}) \in \mathbb{R}^{K \times D _ {a}}$，专家真值动作块为 $\mathbf{A} _ {t}^{\ast } = [\mathbf{a} _ {t}^{\ast }, \dots, \mathbf{a} _ {t+K-1}^{\ast }]$。`OpenVLA-OFT (Cont-L1)` 直接最小化平均绝对值误差：

$$\mathcal{L} _ {\text{OFT-L1}}(\theta) = \frac{1}{K \cdot D _ {a}} \sum _ {\tau = 0}^{K - 1} \sum _ {d = 1}^{D _ {a}} \big\lvert \hat{a} _ {t + \tau, d} - a _ {t + \tau, d}^{\ast } \big\rvert$$

作为严格对照，论文同时实现了以 $\mathbf{H} _ {\text{act}}$ 为条件的连续扩散变体 `OpenVLA-OFT (Cont-Diffusion)`（训练期随机采样时间步 $s$ 最小化噪声预测均方误差 $\mathbb{E} \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}(\mathbf{A} _ {t}^{(s)}, s, \mathbf{H} _ {\text{act}}) \rVert _ {2}^{2}$，推理期需迭代多步 DDIM 去噪）。消融证实：在大容量 7B VLM 已经提供强语义与多视角空间条件后，简单 L1 回归成功率与扩散头打平甚至略高，同时免除了多步采样开销且收敛步数大幅缩短。

**（3）OFT+ 的视觉块语言 FiLM 门控**

针对多相机场景下的语言失聪问题，`OFT+` 对语言指令词元的平均池化表征 $\bar{\mathbf{e}} _ {\ell} \in \mathbb{R}^{4096}$ 接仿射层预测缩放 $\boldsymbol{\gamma}$ 与偏移 $\boldsymbol{\beta}$，在视觉特征进入 LLM 前调制每一个视觉补丁特征 $\mathbf{v} _ {m, u}$：

$$\tilde{\mathbf{v}} _ {m, u} = \big(\mathbf{1} + \boldsymbol{\gamma}(\bar{\mathbf{e}} _ {\ell})\big) \odot \mathbf{v} _ {m, u} + \boldsymbol{\beta}(\bar{\mathbf{e}} _ {\ell})$$

### 3. 最小手算算例：$26.1\times$ 吞吐量跃迁与多视角序列长度账本

用原文 Table II 在单张 NVIDIA A100（`bfloat16`）上的实测延迟精确验算吞吐量提升来源：
1. **原版 OpenVLA（单视角 $256$ 视觉词元，自回归逐维生成 $K = 1, D _ {a} = 7$）**：
   - 必须串行跑 $1$ 次 Prefill + $6$ 次 Decode（共 7 步网络调用），单次决策总延迟 $T _ {\text{orig}} = \mathbf{0.240\text{ s}}$；
   - 有效动作生成吞吐量 $R _ {\text{orig}} = 1 / 0.240 \approx \mathbf{4.17\text{ Hz}}$（原文记为 **$4.2\text{ Hz}$**）。
2. **OpenVLA-OFT（单视角 $256$ 视觉词元，并行解码 $K = 8$ 步分块 + L1 回归头）**：
   - $56$ 个动作查询槽位并入单次 Prefill 一次算完，单块总延迟骤降至 $T _ {\text{oft-1cam}} = \mathbf{0.073\text{ s}}$（单次前向本身即比 7 步串行快 $3.29\times$）；
   - 一次吐出 $K = 8$ 步可执行连续动作，等效动作吞吐量 $R _ {\text{oft-1cam}} = 8 / 0.073 = \mathbf{109.59\text{ Hz}}$（原文报 **$109.7\text{ Hz}$**）；
   - 总吞吐加速比 $= 109.7 / 4.2 = \mathbf{26.12\times}$（即论文标题与摘要中 **$26\times$** 的精确拆解：$3.29\times$ 并行单次前向加速 $\times \; 8$ 步动作分块摊薄 $\approx 26.3\times$）！
3. **加入腕部相机 + 本体状态后（双视角 $512$ 视觉词元 + $1$ 状态词元，$K = 8$）**：
   - 序列长度几乎翻倍，单块前向延迟温和升至 $T _ {\text{oft-2cam}} = \mathbf{0.112\text{ s}}$，等效吞吐量仍高达 $8 / 0.112 = \mathbf{71.4\text{ Hz}}$，足以轻松喂饱 $25\text{ Hz}$ 真机双臂控制器。

---

## 关键实验与消融

### 1. LIBERO 四大仿真套件主榜单对比（核对自原文 Table I & OpenVLA Table 12，500 次试验 × 3 种子，单位：%）

在涵盖空间关系（Spatial）、新物体（Object）、不同任务目标（Goal）与十步长视界组合操作（Long）的 [LIBERO](/papers/libero/) 标准基准上对比从零训练与通用基座微调策略：

| 策略模型与动作机制 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | **四套件总平均** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [Diffusion Policy](/papers/diffusion-policy/)（从零训练，连续扩散分块） | 78.3% | 92.5% | 68.3% | 50.5% | 72.4% |
| [Octo](/papers/octo/)（OXE 预训练微调，连续扩散分块） | 78.9% | 85.7% | 84.6% | 51.1% | 75.1% |
| [OpenVLA](/papers/openvla/)（原版微调：单视角 + 256-bin 自回归单步） | 84.7% | 88.4% | 79.2% | 53.7% | 76.5% |
| **OpenVLA-OFT（本文：双视角+本体 + 并行 + 分块 $K=8$ + L1）** | **97.6%** | **98.4%** | **97.9%** | **94.5%** | **97.1%** |

**核心突破点**：完全相同的 7B 预训练基座，仅更换 OFT 微调配方与多模态输入接口，四套件总均分飙升 **+20.6 个百分点**；尤其在原版最薄弱的长视界 `LIBERO-Long` 上从 `53.7%` 暴涨至 **`94.5%`（+40.8 个百分点）**，彻底扭转了自回归 VLA 在长链操作上的累积漂移劣势。

### 2. 三大旋钮推理效率与 L1 vs 扩散头消融（核对自原文 Table II，单卡 NVIDIA A100）

| 变体配置（基于 OpenVLA-7B 基座） | 输入视觉词元数 | 分块长度 $K$ | 单次生成延迟 | 动作吞吐量 | 核心消融发现 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **原版 OpenVLA（离散自回归）** | 256（单相机） | $K = 1$ | 0.240 s | 4.2 Hz ($1.0\times$) | 7 步串行解码严重卡死实时帧率 |
| **+ 并行解码 (PD) + 分块 (AC) + 连续 L1** | 256（单相机） | $K = 8$ | **0.073 s** | **109.7 Hz ($26.1\times$)** | 单次前向直出 8 步，吞吐提升 26 倍 |
| **完整 OpenVLA-OFT（+ 腕部相机 + 本体状态）** | 512（双相机） | $K = 8$ | 0.112 s | **71.4 Hz ($17.0\times$)** | 腕部近景与本体状态显著拉升精细对位成功率 |
| **替换动作头：Cont-Diffusion（多步去噪）** | 512（双相机） | $K = 8$ | 显著高于 L1 | 低于 Cont-L1 | LIBERO 最终成功率与 L1 相当，但训练收敛慢数倍且推理耗时更高 |

逐项剥离消融同时表明：仅开并行解码不改离散词元会轻微掉点；叠加连续表征（消除分箱误差）与动作分块（压制时序抖动）后产生强正向协同，每一项单独开启均贡献数个至十余个百分点的成功率增益。

### 3. 双臂 ALOHA 真机高频灵巧与语言接地评测（核对自原文 Section VI & Table III）

在 $25\text{ Hz}$ 控制频率、14 自由度双臂 ALOHA 真机平台上（分块长度 $K = 25$，即单次输出 $1.0\text{ s}$ 轨迹），评测 **4 项高难任务**：`Fold Shorts`（折叠短裤）、`Fold Shirt`（多步折叠 T 恤等柔性衣物）、`Scoop X into Bowl`（用勺舀取指定食材入碗）与 `Put X into Pot`（多目标干扰下按语言指令抓指定食材入锅）：
- **综合胜出幅度**：`OpenVLA-OFT+`（即 OFT 叠加视觉 FiLM 语言调制）在 4 项任务上取得全场最高平均成功率，超越按各自官方配方微调的专门连续动作基座 **[$\pi _ {0}$](/papers/pi0/)** 与 **[RDT-1B](/papers/rdt-1b/)**，并领先从零训练的 **[ACT](/papers/act-aloha/)** 与 **[Diffusion Policy](/papers/diffusion-policy/)** 最高达 **+15 个百分点**。
- **FiLM 在多视角语言接地中的决定性作用**：在 `Put X into Pot` 等桌面同时摆放多种食材的多指令任务中，从零训练的 ACT 及**未加 FiLM 的朴素 OpenVLA-OFT** 极易忽视文本提示而随机抓取视野中最显眼的物体（语言遵循率大幅滑坡）；加入 `OFT+` 的 FiLM 视觉通道门控后，语言指令遵循准确率被彻底拉回高位。

---

## 失效边界与工程代价

1. **长分块开环窗口对突发动态扰动的相位滞后**：在 ALOHA 上取 $K = 25$（$25\text{ Hz}$ 下长达 $1\text{ s}$）开环执行或粗粒度重规划时，若外部在 $t + 0.2\text{ s}$ 突然碰歪目标物体，机器人在当前块剩余周期内无法即时改道；若强行每步重跑 7B 模型做时序集成，在消费级显卡（如 RTX 4090）上又会撞上 $15\text{--}20\text{ GB}$ 显存与单次 $> 100\text{ ms}$ 的算力墙。
2. **单点 L1 回归在极端对称双峰避障场景下的理论折中风险**：L1 损失最优统计估计对应条件分布的逐维**中位数（Median）**。虽然比 L2 均值更能抵抗离群轨迹，但在“障碍物正居中央、左右绕行概率严格 50% 对 50%”的强对称分叉任务上，单峰确定性 MLP 仍可能落入中间碰撞区，此时流匹配（[$\pi _ {0}$](/papers/pi0/)）或扩散头（[CogACT](/papers/cogact/)）更具分布表达优势。
3. **非零样本方案且微调显存开销高于原版**：OFT 拆掉了预训练的离散动作头并换上随机初始化的连续 MLP 头 + 空查询词元 + FiLM 层，**必须针对目标本体收集数十至上百条演示重新微调**才能输出有效动作（无开箱零样本能力），且双视角 $512$ 视觉词元 + $350$ 动作槽位使序列长度显著长于原版单步 OpenVLA。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](../guide/ch12-openvla-vlas-mla.md) 中 [OpenVLA](/papers/openvla/) 的直接工程升级版，同时架起了通往 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 与 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 连续动作分块体系的桥梁。
- **前后演化坐标**：
  - **基座与零件溯源**：主干取自 [OpenVLA](/papers/openvla/)，动作分块与 L1 损失直接汲取自 [ACT / ALOHA](/papers/act-aloha/)，多视角抗捷径 FiLM 门控回溯至 [RT-1](/papers/rt-1/)；
  - **与流匹配/扩散 VLA 的路线分野**：同期 [$\pi _ {0}$](/papers/pi0/)、[RDT-1B](/papers/rdt-1b/)、[CogACT](/papers/cogact/)、[DexVLA](/papers/dexvla/) 均采用数亿至十亿参数的独立扩散/流匹配动作专家解决连续高频控制，而 OpenVLA-OFT 证明**仅靠双向并行查询 + 轻量 L1 MLP 头**即可在大多数桌面与双臂基准上以更低推理延迟打平甚至反超迭代生成路线；而另一分支 [$\pi _ {0}\text{-FAST}$](/papers/pi0-fast/) 则通过 DCT 频域压缩把离散自回归词元路线本身提速。

---

## 原文信息

- **arXiv**：[2502.19645](https://arxiv.org/abs/2502.19645)（RSS 2025）
- **项目主页与开源代码**：[openvla-oft.github.io](https://openvla-oft.github.io/) · [github.com/moojink/openvla-oft](https://github.com/moojink/openvla-oft)

```bibtex
@inproceedings{kim2025openvlaoft,
  title     = {Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success},
  author    = {Kim, Moo Jin and Finn, Chelsea and Liang, Percy},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2025}
}
```
