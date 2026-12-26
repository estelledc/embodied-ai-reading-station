---
title: "Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies"
slug: discrete-diffusion-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2508.20072"
venue: arXiv
year: 2025
era: frontier
num: 166
generated_at: 2026-07-14
---

# Discrete Diffusion VLA：在统一 VLM 主干内实现“先易后难 + 二次重掩码纠错”的离散扩散解码

## 一句话总结（TL;DR）

香港大学、上海 AI 实验室、上海交通大学与华为云团队（Liang 等人，arXiv:2508.20072，2025 年 8 月，ICML 2026 录用）针对主流 VLA 要么用单向自回归逐词生成动作（顺序僵化、前缀错一步步步错）、要么外挂独立连续扩散头（割裂特征通路、冲刷预训练图文先验）的结构两难，在单一 **Prismatic-7B（[OpenVLA](/papers/openvla/) 同源主干）** 内部引入原生**离散掩码扩散动作解码（Discrete Diffusion VLA）**：
1. **单一 Transformer 内的双向动作扩散**：完全沿用 256 桶分位数离散词元接口与原生交叉熵目标，仅将动作块区间开放为**双向注意力（Bidirectional Action Attention）**，配合余弦掩码调度训练单一主干填补任意被 `[MASK]` 的动作维度。
2. **“先易后难”自适应解码 + 二次重掩码（Secondary Re-Masking）自纠错**：推理期经 $R = 12$ 轮迭代（约 $3\text{ Hz}$ 动作块生成率），每轮按最大概率或 Top-1/Top-2 **置信度间隔（Confidence Gap）**优先并行敲定高把握动作元素，并对后续轮次中置信度跌落的早期已提交词元执行**二次重掩码回撤重算**——在 [LIBERO](/papers/libero/) 四套件上斩获 **$96.3\\%$** 平均成功率（严格匹配相同分词器的 [OpenVLA-OFT](/papers/openvla-oft/) Discrete 为 $95.5\\%$，原版 OpenVLA 仅 $76.5\\%$），在 [SimplerEnv](/papers/simpler-env/) Google Robot 与 WidowX 上分别取得 **$64.1\\%$** 与 **$54.2\\%$** 综合成功率。

---

## 场景与核心痛点

当机器人一次需要输出长度为 $H = 8$ 步、每步 $D _ {\text{act}} = 7$ 维（共 $56$ 个动作词元）的动作块（Action Chunk）时，现有两套主流 VLA 解码机制各自暴露硬伤：

1. **左到右自回归（Autoregressive, AR）的顺序枷锁与不可逆误差累积**：[RT-2](/papers/rt-2/) 与 [OpenVLA](/papers/openvla/) 强制按 $a _ {1,x} \to a _ {1,y} \to \dots \to a _ {H,g}$ 的人为固定顺序串行生成 $56$ 步。但在物理抓取中，“第 $8$ 步夹爪闭合（$g=1$）”或“Z 轴高度保持水平”往往一眼就能确定，而“第 $2$ 步微调绕腕偏航角”却存在多解不确定性；强迫模型先猜难项再算易项，一旦前几个词元采样偏离，后续词元只能在错误前缀上将错就错，且 $56$ 步串行解码严重卡死推理帧率。
2. **外挂连续扩散/MLP 头的信息通路割裂与预训练遗忘**：在 VLM 外部另起炉灶接一个连续扩散网络或 L1 回归 MLP，必须用连续回归梯度反传改造原本只适应离散交叉熵分布的 LLM 隐藏层，不仅破坏了“图文输入—动作输出共享同一词元嵌入空间”的简洁性，还容易导致预训练视觉语言接地能力显著退化。
3. **一次性并行解码（One-Shot Parallel Decoding）缺乏关节间条件协同**：像 [OpenVLA-OFT](/papers/openvla-oft/) 的离散并行变体那样一步同时独立预测全部 $56$ 个位置的 $\arg\max$，虽然极快，但由于各动作维度在同一前向步内**彼此互不可见最终采样值**，当轨迹存在“从左侧绕行”与“从右侧绕行”两条等价多峰路径时，各维度独立取最大概率会拼出“X 轴走左路、Y 轴走右路”的穿模废动作（多模态边际化冲突）。

---

## 方法拆解

Discrete Diffusion VLA 不加任何外挂网络参数，直接在 **OpenVLA / Prismatic-7B**（`SigLIP` + `DINOv2` 双视觉编码器 + `Llama-2-7B` 主干）内部修改注意力掩码与训练/解码协议，把连续去噪扩散的渐进优势无缝搬进离散词元空间：

```text
【单一统一 Transformer 主干：SigLIP + DINOv2 视觉特征 V_t + 语言指令 L_t (前缀因果/可见)】
          │
          ▼ 拼接离散动作块槽位: X ∈ { {0..255} ∪ [MASK] }^{H × 7} (LIBERO/Fractal H=8 ──► 56 tokens; Bridge H=3 ──► 21 tokens)
【混合注意力掩码矩阵】
  图文前缀 (V_t, L_t): 保持预训练因果注意力 (零破坏原生 VLM 表示，可预填缓存 KV Cache!)
  动作块区间 (X_{1..56}): 开放全双向自注意力 (Bidirectional Attention) + 读取全部图文前缀 KV!
          │
          ├─► 训练期: 按余弦调度 γ(u) = cos(πu/2) 随机将动作位子集置为 [MASK]，仅在掩码位算原生 256 桶交叉熵
          │
          └─► 推理期 (R=12 轮自适应离散扩散去噪，从全 [MASK] X^(0) 出发):
                Step A [先易后难并行提交]: 计算各 [MASK] 位置信度/Top1-Top2 间隔 Δp_i，按余弦计划批量揭晓高确定性动作位
                Step B [二次重掩码纠错 (Secondary Re-Masking)]:
                       巡检更早轮次已揭晓的旧词元 ──► 若在新上下文下置信度跌破阈值 τ_low 或残差骤降 Δc > δ
                       ──► 重新打回 [MASK] 撤回错招，交由下一轮双向重算!
                ──► R=12 轮收敛 (~3 Hz 整块生成) ──► 1st–99th 分位数反量化 ──► 连续控制块 Â_{t:t+H}
```

### 1. 抗离群点 256 桶分位数离散化与混合双向注意力

对于单步 $D _ {\text{act}} = 7$ 维连续控制向量（$3$ 维平移 + $3$ 维旋转 + $1$ 维夹爪），模型沿用 OpenVLA 的抗极值分位数方案：仅取训练集每个动作维度的 **$1\text{st}\sim 99\text{th}$ 百分位区间**均匀划分为 $B = 256$ 个离散桶（过滤遥操作偶发尖峰噪声），映射至 Llama-2 词表中复用率最低的 $256$ 个词元，将时域 $H$ 的动作块编码为长度 $L = H \cdot D _ {\text{act}}$ 的离散序列 $\mathbf{x} _ 0 \in \lbrace 1, \dots, 256 \rbrace^L$。

在注意力拓扑上，设多模态图文前缀长度为 $N _ p$，动作块长度为 $L$。模型构造**前缀因果 + 动作双向（Prefix-LM 混合掩码）**：
- 前 $N _ p$ 个图文词元内部维持原版单向因果掩码，且**看不见后面的动作词元**——这意味着在 $R = 12$ 轮迭代去噪期间，**图文前缀的 Key/Value 状态只需在第 $1$ 轮预填（Prefill）计算一次并全程固定复用**，后面 $11$ 轮只需对短短 $L = 56$ 个动作词元跑双向注意力！
- 后 $L$ 个动作位置之间完全放开双向注意力，使任意时刻 $h$、任意自由度 $d$ 都能实时感知整段轨迹中已敲定的全部空间锚点。

### 2. 余弦掩码调度训练与“先易后难 + 二次重掩码”推理公式

1. **余弦掩码训练目标**：在训练步随机采样归一化扩散进度 $u \sim \mathcal{U}(0, 1)$，采用**余弦掩码调度（Cosine Mask Schedule）**确定需掩盖的动作词元数量 $M(u) = \lceil \gamma(u) \cdot L \rceil$，其中：

$$\gamma(u) = \cos\left(\frac{\pi}{2} u\right) \in [0, 1]$$

从 $L$ 个动作位置中均匀无放回抽取大小为 $M(u)$ 的掩码索引集 $\mathcal{I} _ u$ 替换为 `[MASK]` 得到 $\tilde{\mathbf{x}} _ u$，直接在被掩码位置上优化与 VLM 预训练完全同构的交叉熵损失：

$$\mathcal{L} _ {\text{DD-VLA}}(\theta) = \mathbb{E} _ {u,\, \mathcal{I} _ u} \left[ -\frac{1}{\lvert \mathcal{I} _ u \rvert} \sum _ {i \in \mathcal{I} _ u} \log P _ {\theta}\big(x _ {0, i} \mid V _ t, L _ t, \tilde{\mathbf{x}} _ u\big) \right]$$

2. **置信度间隔（Confidence Gap）引导的“先易后难”提交**：推理共运行 $R = 12$ 轮（$r = 1, \dots, R$），从全掩码 $\mathbf{x} ^ {(0)} = (\texttt{[MASK]})^L$ 起步。在第 $r$ 轮，记模型对位置 $i$ 预测的 256 桶概率分布中最高概率为 $p _ i^{(1)}$（对应预测桶 $\hat{x} _ i$）、次高概率为 $p _ i^{(2)}$。论文支持以最大概率 $s _ i = p _ i^{(1)}$ 或 **置信度间隔（Confidence Gap）**作为确定性判据：

$$s _ {i}^{(r)} = p _ {i}^{(1)} - p _ {i}^{(2)}$$

（当某个自由度面临“左绕 $0.49$ vs 右绕 $0.48$”的双峰歧义时，$p _ i^{(1)}$ 看似接近 $0.5$，但其间隔 $s _ i^{(r)} = 0.01 \approx 0$ 会精准暴露该位置尚处于多峰未决态，阻止其过早草率提交！）。按照余弦调度目标剩余掩码数 $M _ r = \lfloor \gamma(r/R) \cdot L \rfloor$，仅将当前分数 $s _ i^{(r)}$ 排名前 $(L - M _ r)$ 的高确定性位置提交揭示，其余继续保留 `[MASK]`。

3. **二次重掩码（Secondary Re-Masking）动态撤回机制**：普通掩码扩散一旦揭晓某个词元便终生不可更改（“落子无悔”）。Discrete Diffusion VLA 引入二次审计：对于在早期轮次 $r' < r$ 已经提交锁定的位置 $j \notin \mathcal{M} _ {r-1}$，在第 $r$ 轮看到更多同伴词元揭晓后，重新核查模型在位置 $j$ 上对原提交值 $x _ j^{(r-1)}$ 的后验置信度 $p _ j^{\text{curr}}$ 及其较首次提交时置信度 $p _ j^{\text{init}}$ 的**残差跌落量（Residual Drop）**：

$$\text{ReMask}(j) = \mathbb{I}\Big[ p _ {j}^{\text{curr}} < \tau _ {\text{low}} \ \ \lor \ \ \big(p _ {j}^{\text{init}} - p _ {j}^{\text{curr}}\big) > \delta _ {\text{drop}} \Big]$$

一旦触发上述任一不等式，说明早期在上下文不足时猜出的词元与后续逐渐明朗的全局轨迹几何发生矛盾，系统立即将位置 $j$ **回退重置为 `[MASK]`**，在下轮用更完整的上下文重算纠偏。

### 3. 最小数值算例（$H=8, L=56$ 词元的置信度间隔避坑与二次回撤推演）

设在 [LIBERO](/papers/libero/) 任务（块长 $H = 8, D _ {\text{act}} = 7 \implies L = 56$ 词元，总轮数 $R = 12$）中机械臂需绕过桌心障碍物抓杯：
1. **余弦进度账本**：第 $r = 3$ 轮（$r / R = 0.25$）时，余弦剩余掩码比例为 $\gamma(0.25) = \cos(\pi / 8) \approx 0.9239$，目标保留掩码数 $M _ 3 = \lfloor 0.9239 \times 56 \rfloor = 51$，即前 $3$ 轮只谨慎敲定最铁板钉钉的 $56 - 51 = \mathbf{5}$ 个词元（如前 $5$ 步保持夹爪张开的 `gripper = 0` 词元，其 $p^{(1)} = 0.99, p^{(2)} = 0.005 \implies \Delta p = \mathbf{0.985}$）；而到了第 $r = 9$ 轮（$r / R = 0.75$），$\gamma(0.75) = \cos(3\pi / 8) \approx 0.3827 \implies M _ 9 = 21$，在轨迹主干明朗后加速批量揭晓。
2. **双峰冲突识别与二次重掩码纠错**：假设在第 $4$ 轮，第 $2$ 步横向位移词元 $x _ {2,y}$ 以初始置信度 $p^{\text{init}} = 0.68$ 勉强提交了桶 `#145`（轻微偏左）；到第 $7$ 轮时，后续第 $5\sim 7$ 步因右侧空旷全部高置信（$>0.94$）锁定了右绕桶 `#92`——此时双向注意力重算位置 $(2, y)$ 对旧桶 `#145` 的概率骤跌至 $p^{\text{curr}} = 0.29$。设阈值 $\tau _ {\text{low}} = 0.35, \delta _ {\text{drop}} = 0.25$：
   - 绝对置信度检查：$0.29 < 0.35$（触发！）；
   - 残差跌落检查：$0.68 - 0.29 = \mathbf{0.39} > 0.25$（双重触发！）。
   $x _ {2,y}$ 被当场退回 `[MASK]`，并在第 $8$ 轮重算时顺滑切换为与右绕轨迹自洽的桶 `#104`（新置信度 $0.91$），彻底消灭了“左起手接右收尾”的轨迹折返抖动！
3. **KV Cache 加速下的真实吞吐**：由于数百个图文前缀词元的 KV 仅在第 $1$ 轮计算一次，后面 $11$ 轮仅更新 $56$ 个动作词元，7B 模型在单卡上仍能维持约 **$3\text{ Hz}$ 的整块生成频率**（对应等效底层执行控制率 $3\text{ Hz} \times 8\text{ steps} = \mathbf{24\text{ Hz}}$）。

---

## 关键实验与消融

论文在三大具身操作基准上严格对标自回归基线、外挂连续扩散/流匹配基线以及**使用完全相同 256 桶分词与动作块长度的 [OpenVLA-OFT](/papers/openvla-oft/) Discrete**，做到了真正的“单变量解码机制公平对照”。

### 1. LIBERO 与 SimplerEnv 跨机器人主实验对比（原文 Tables 1–3，单位：%）

| 策略模型与动作解码范式 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | **LIBERO 平均** | **Simpler-Fractal (Google Robot)** | **Simpler-Bridge (WidowX)** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [OpenVLA](/papers/openvla/) (7B · 单步自回归 AR) | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | — | — |
| [$\pi_0$](/papers/pi0/) (3.3B · 外挂连续流匹配专家) | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 | — | — |
| [OpenVLA-OFT](/papers/openvla-oft/) (Discrete · 同分词一步并行) | — | — | — | — | 95.5 | — | — |
| **Discrete Diffusion VLA（7B · 本文）** | **$97.2$** | **$98.6$** | **$97.4$** | **$92.0$** | **$96.3$** | **$64.1$（VM $71.2$）** | **$54.2$** |

### 2. 解码策略消融（原文 Table 4，LIBERO-Goal）

| 解码器配置 | LIBERO-Goal 成功率 | 关键机制贡献解读 |
| --- | :---: | --- |
| One-Shot Parallel（$R=1$ 一步全部贪心并行输出） | $95.6\\%$ | 速度最快，但各维度独立采样存在多峰边际不协调 |
| 固定随机顺序多步去噪（Random Order Masking） | $96.2\\%$ | 多轮条件更新优于一步并行，但盲目随机先猜难位仍易引入伪锚点 |
| **Adaptive Confidence + Secondary Re-Masking（本文完整版，$R=12$）** | **$97.4\\%$** | **“先易后难”锁定确定性锚点 + 二次重掩码动态撤回错招，推至最高精度** |

---

## 失效边界与工程代价

1. **$12$ 轮迭代带来的推理延迟与高频动态响应折中**：尽管图文前缀 KV 可缓存复用，动作段仍需串行穿过 32 层 7B Llama-2 主干 $12$ 次，整块生成率约 **$3\text{ Hz}$（单块耗时约 $330\text{ ms}$）**。在静态桌面任务上配合 $H = 8$ 分块足以流畅运行，但面对高速抛接或接触瞬间需 $<30\text{ ms}$ 闭环力反馈的场景仍显迟缓。
2. **256 桶离散量化的亚毫米分辨率上限**：将 $1\text{st}\sim 99\text{th}$ 分位区间切为 $256$ 格意味着单步位移最小分辨率约为行程量程的 $1/256$；对于过盈配合插孔、拧极细螺钉等极高精度任务，离散量化底噪仍逊于纯连续浮点流匹配头。
3. **掩码填补训练收敛成本高于普通自回归微调**：由于模型必须学会在任意掩码率 $u \in (0, 1)$ 与任意掩码组合下恢复缺失动作，训练期需要遍历的排列条件空间远大于固定从左到右的自回归微调，所需优化步数更高。

---

## 技术谱系与导读关联

- **教程主线锚点**：直接对应 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（对 OpenVLA 自回归解码瓶颈的原地手术改造）与 [Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（连续扩散 [Diffusion Policy](/papers/diffusion-policy/) 在离散词元空间的对偶实现）。
- **核心相邻工作对比**：
  - 对比 [OpenVLA-OFT](/papers/openvla-oft/)：OFT 证明把 OpenVLA 改成双向注意力一步并行输出就能大幅提速提分，而本文进一步证明**在一步并行之上引入“多步先易后难 + 二次重掩码纠错”**能解决一步并行无法处理的联合分布多峰协调问题（LIBERO 从 $95.5\\%$ 再升至 $96.3\\%$，尤其 `LIBERO-Long` 达 $92.0\\%$）；
  - 对比 [LLaDA-VLA](/papers/llada-vla/)：LLaDA-VLA 从原生扩散语言模型（LLaDA-V）出发迁往机器人，而本文证明**无需等待稀缺的扩散 VLM 基座，直接在任何成熟的开源自回归 VLM（如 Prismatic/Llama-2）上改双向动作掩码**即可收获离散扩散红利，复现与生态兼容门槛更低。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2508.20072](https://arxiv.org/abs/2508.20072)
- **PDF 链接**：[https://arxiv.org/pdf/2508.20072](https://arxiv.org/pdf/2508.20072)

```bibtex
@inproceedings{liang2026discretediffusionvla,
  title     = {Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies},
  author    = {Zhixuan Liang and Yizhuo Li and Tianshuo Yang and Chengyue Wu and Sitong Mao and Liuao Pei and Tian Nian and Shunbo Zhou and Xiaokang Yang and Jiangmiao Pang and Yao Mu and Ping Luo},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {arXiv:2508.20072},
  url       = {https://arxiv.org/abs/2508.20072}
}
```
