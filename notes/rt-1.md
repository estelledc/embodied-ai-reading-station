---
title: "RT-1: Robotics Transformer for Real-World Control at Scale"
slug: rt-1
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/rt-1/paper.md
venue: RSS
year: 2022
era: founder
num: 109
generated_at: 2026-06-25
---

# RT-1：面向大规模真实世界控制的机器人 Transformer

## 一句话总结（TL;DR）

**RT-1（Robotics Transformer 1）**（Brohan et al., RSS 2023）将多任务真实机器人闭环控制建模为高吞吐离散序列转换问题：利用 **13 台移动操作机器人在 17 个月内采集的 13 万条人类遥操轨迹（覆盖 744 条语言指令）**，通过 **零初始化 FiLM 语言早期融合的 EfficientNet-B3** 提取任务聚焦视觉特征，经 **TokenLearner** 将每帧 $81$ 个空间词元压缩至 $8$ 个（$6$ 帧历史共 $48$ 词元），再由 $19\text{M}$ 解码器 Transformer **一次性非自回归并行输出 11 维 256-bin 离散动作词元**。全网仅 **$35\text{M}$ 参数**、单步推理耗时 **$15\text{ ms}$**（支持 $3\text{ Hz}$ 实时闭环），在超 $3000$ 次真机评测中取得已见任务 **97%**、未见指令组合 **76%**、干扰物场景 **83%** 成功率，奠定了端到端视觉-语言-动作（VLA）架构与大规模跨任务数据缩放的工程基线。

---

## 场景与核心痛点

在真实办公厨房环境中，让一台带 7 自由度机械臂与移动底盘的机器人执行数百种开放桌面指令（如从特定层抽屉取出饮料罐立放到台面、拉开纸巾盒抽纸），早期技术路线卡在三处硬约束上：

1. **单帧连续回归策略丧失时序上下文且遭遇多峰坍缩**：以 BC-Z 为代表的前馈行为克隆策略仅接收单帧 RGB 图像并输出单峰高斯连续动作参数。一方面，缺少历史帧导致策略无法分辨“手臂刚伸向抽屉把手”与“刚松开把手准备后撤”；另一方面，多人遥操数据天然包含左绕/右绕等多模态轨迹，单峰高斯最大似然会把概率质量推向两条合法路径的算术均值，造成未见指令成功率跌至 **19%**。
2. **通用多模态大模型推理过慢且晚期融合抗干扰极差**：DeepMind 同期的 Gato（$1.2\text{B}$ 参数）将图像块与文本词元简单拼接后送入自回归 Transformer（晚期融合）。一方面，$1.2\text{B}$ 模型在机载/近端硬件上单步推理高达 **$1.9\text{ s}$**，根本无法支撑真机闭环；即便强行缩减至与 RT-1 相当的 $37\text{M}$ 参数（单步仍需 $129\text{ ms}$），由于视觉分块编码时完全不知当前语言目标，大量背景杂物词元涌入自注意力层，桌面加入 9 个干扰物后成功率仅 **43%**。
3. **跨任务泛化受制于数据采集同质化**：传统机器人学习倾向在单一狭窄任务上堆砌数千条重复轨迹，策略过拟合特定物体纹理与工位坐标，既无法在已有技能与物体间做零样本组合泛化，也缺乏吸收异构仿真或异构机械臂数据的统一动作与观测接口。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：RT-1 的 3 Hz 实时闭环控制全局流水线](../papers/rt-1/images/img_000.jpg)

*Figure 1（论文原图）：输入自然语言指令与最近 6 帧头顶相机 RGB 历史图像，RT-1 在单个 $35\text{M}$ 网络内完成视觉-语言融合与时序推理，以 $3\text{ Hz}$ 闭环输出模式、7-DoF 手臂与 3-DoF 移动底盘共 11 维离散动作词元。*

![Figure 2：RT-1 内部模块架构（USE + FiLM-EfficientNet-B3 + TokenLearner + Transformer）](../papers/rt-1/images/img_001.jpg)

*Figure 2（论文原图）：USE 512 维句向量在 EfficientNet-B3 各 MBConv 层后通过 $(1+\gamma)\odot \mathbf{F} + \beta$ 逐通道调制视觉特征，经 $1\times 1$ 卷积生成 $9\times 9$ 空间网格词元，再由 TokenLearner 软注意力池化压缩为每帧 8 个词元送入自注意力骨干。*

![Figure 3：13 万条真机多技能遥操数据集代表性任务序列](../papers/rt-1/images/img_002.jpg)

*Figure 3（论文原图）：覆盖开合多层抽屉、存取瓶罐、扶正倾倒易拉罐、移动海绵至指定零食袋旁、从纸巾盒抽纸等 8 大核心技能族与高难日常操作。*
<!-- paper-figures:end -->

### 1. 端到端张量数据流与实时延迟账本

RT-1 全模型约 **$35\text{M}$ 参数**（前端视觉-语言编码侧约 $16\text{M}$，后端 Transformer 约 $19\text{M}$），每次闭环决策的完整张量形状变换如下：

```text
自然语言指令 ℓ ("pick apple from top drawer...")
  │  Universal Sentence Encoder (USE, 预训练固定语义空间)
  ▼
句向量 e_ℓ: [512] ──────────────────────────────────────────┐ (生成 26 组 γ_l, β_l ∈ R^{C_l})
                                                            ▼
历史 6 帧 RGB 图像 I_{t-5:t}: [6, 300, 300, 3] ──► ImageNet 预训练 EfficientNet-B3 (~12M, 26 个 MBConv 块 + FiLM)
                                                            │  1×1 线性卷积投影 + 空间网格展平 (9×9 = 81)
                                                            ▼
早期语言调制视觉词元 X_{t-5:t}: [6, 81, 512]   (推理期缓存前 5 帧已算结果，仅对最新帧 I_t 跑主干，提速 1.7×!)
  │  TokenLearner 空间软注意力聚合 (8 个空间权重分支 w_i: R^{81×512} → R^{81} 经 Softmax 加权求和)
  ▼
紧凑时空词元序列 Z_{t-5:t}: [6, 8, 512] ──► 展平并叠加位置编码 ──► [48, 512]
  │  8 层 Decoder-only Transformer (19M 参数，帧级因果掩码 Causal Masking)
  ▼
取最新时刻槽位表征 ──► 并行线性分类头 ──► 11 维离散动作对数几率 Logits: [11, 256] (非自回归一次前向，总耗时 15 ms)
  │  各维独立取类别 / 采样并反量化至物理量纲：
  │    · 模式切换 Mode [1] (控制手臂 / 控制底盘 / 终止当前轨迹)
  │    · 手臂末端增量 [7]: Δx, Δy, Δz, Δroll, Δpitch, Δyaw + 夹爪连续开合度
  │    · 移动底盘增量 [3]: Δx_base, Δy_base, Δyaw_base
  ▼
固定同步等待至 280 ms 消除系统抖动 (Jitter) ──► 333 ms 周期 (3.0 Hz) 闭环下发电机执行
```

### 2. 核心数学机制：恒等初始化 FiLM、TokenLearner 与非自回归交叉熵

**（1）保护预训练权重的恒等初始化 FiLM（Identity-Initialized Early Fusion）**

记 EfficientNet-B3 第 $l$ 个 MBConv 块输出的第 $c$ 通道二维特征图为 $\mathbf{F} _ {l, c} \in \mathbb{R}^{H _ {l} \times W _ {l}}$，USE 提取的句向量为 $\mathbf{e} _ {\ell} \in \mathbb{R}^{512}$。两个仿射映射网络 $f _ {\gamma, l}, f _ {\beta, l}$ 生成通道级缩放与偏置参数，对视觉特征执行如下调制（原文 Section 5.1）：

$$\text{FiLM}\big(\mathbf{F} _ {l, c} \mid \mathbf{e} _ {\ell}\big) = \Big(1 + \gamma _ {l, c}(\mathbf{e} _ {\ell})\Big) \cdot \mathbf{F} _ {l, c} + \beta _ {l, c}(\mathbf{e} _ {\ell})$$

注意式中的 **$1 + \gamma$** 而非朴素 $\gamma$：作者将生成 $\gamma _ {l, c}$ 与 $\beta _ {l, c}$ 的全连接层权重与偏置**全部初始化为 $0$**。训练第 $0$ 步时 $\gamma _ {l, c} = 0, \beta _ {l, c} = 0$，FiLM 层严格退化为恒等映射 $\text{FiLM}(\mathbf{F} _ {l, c}) = \mathbf{F} _ {l, c}$，丝毫不破坏 ImageNet 预训练卷积核的初始特征流；随梯度更新推进，网络平滑长出任务相关的空间滤波器，在特征提取源头筛除无关干扰物。

**（2）TokenLearner 空间软选择池化**

对单帧展开后的 $81$ 个空间词元矩阵 $\mathbf{X} _ {t} = [\mathbf{x} _ {t, 1}, \dots, \mathbf{x} _ {t, 81}]^{\top} \in \mathbb{R}^{81 \times 512}$，TokenLearner 利用 $M = 8$ 组多层感知机映射 $\mathcal{A} _ {i}: \mathbb{R}^{81 \times 512} \to \mathbb{R}^{81}$ 计算归一化空间注意力权重并聚合出第 $i$ 个紧凑词元 $\mathbf{z} _ {t, i} \in \mathbb{R}^{512}$：

$$\boldsymbol{\alpha} _ {t, i} = \text{Softmax}\big(\mathcal{A} _ {i}(\mathbf{X} _ {t})\big) \in \Delta^{80}, \qquad \mathbf{z} _ {t, i} = \sum _ {u = 1}^{81} \alpha _ {t, i, u} \cdot \mathbf{x} _ {t, u}, \quad i \in \lbrace 1, \dots, 8 \rbrace$$

**（3）256-Bin 均匀动作离散化与并行分类损失**

对第 $d \in \lbrace 1, \dots, 11 \rbrace$ 维连续动作分量 $a _ {t, d} \in [a _ {d, \min}, a _ {d, \max}]$（模式切换维直接映射到 3 个有效类），均匀划分为 $B = 256$ 个离散区间，量化索引 $b _ {t, d}^{\ast } \in \lbrace 0, 1, \dots, 255 \rbrace$ 与训练期非自回归多维分类交叉熵损失为：

$$b _ {t, d}^{\ast } = \text{clip}\left(\left\lfloor 255 \cdot \frac{a _ {t, d} - a _ {d, \min}}{a _ {d, \max} - a _ {d, \min}} + \frac{1}{2} \right\rfloor, \, 0, \, 255\right)$$

$$\mathcal{L} _ {\text{RT-1}}(\theta) = - \sum _ {d = 1}^{11} \ln p _ {\theta}\Big(b _ {t, d} = b _ {t, d}^{\ast } \;\Big|\; \mathbf{I} _ {t-5:t}, \, \ell\Big)$$

由于各动作维度在同一时刻独立输出 256 类任意概率直方图（无需单峰对称假设），模型可同时对“从左侧抓取”与“从右侧抓取”对应的离散桶赋予双峰概率，规避了连续高斯回归均值折中问题。

### 3. 最小手算算例：Token 压缩加速账本与 256-Bin 物理步长

1. **注意力算力与缓存提速核算**：
   - 若不用 TokenLearner，$6$ 帧共产生 $N _ {\text{raw}} = 6 \times 81 = 486$ 个词元，单层自注意力配对矩阵规模为 $486^{2} = \mathbf{236,196}$；经 TokenLearner 压至每帧 $8$ 个词元后，$N _ {\text{comp}} = 6 \times 8 = 48$，配对规模骤降至 $48^{2} = \mathbf{2,304}$，**自注意力二次项开销直降 $102.5\times$**，实测端到端网络延迟从 $36\text{ ms}$ 缩减至 **$15\text{ ms}$（提速 $2.4\times$）**。
   - 闭环相邻两拍之间，窗口 `[t-5, ..., t]` 中前 $5$ 帧的视觉-语言词元 $\mathbf{Z} _ {t-5:t-1}$ 已在上一拍算毕；启用 **Token 缓存**后每拍只需编码最新 $1$ 帧 $\mathbf{I} _ {t}$（前端卷积计算量降至 $1/6$），整体推理再快 **$1.7\times$**（两项合计加速约 **$4.1\times$**）。
2. **256-Bin 空间量化精度核算**：
   - 设单步末端平移增量范围为 $[-0.05, +0.05]\text{ m}$（跨度 $10\text{ cm}$），旋转增量范围为 $[-15^{\circ}, +15^{\circ}]$（跨度 $30^{\circ}$）。
   - 单格平移步长 $\Delta _ {\text{pos}} = 0.10 / 255 \approx \mathbf{0.392\text{ mm}}$，最大单步舍入误差仅 $\pm 0.20\text{ mm}$；单格角度步长 $\Delta _ {\text{rot}} = 30^{\circ} / 255 \approx \mathbf{0.118^{\circ}}$。这对易拉罐抓取与开抽屉等厘米级任务绰绰有余，但如果换算成全域绝对关节空间（如 $180^{\circ}$ 跨度则每格粗达 $0.71^{\circ}$）或亚毫米插装，则会撞上量化台阶瓶颈。

---

## 关键实验与消融

### 1. 真机多维泛化与长时程基准对比（核对自原文 Table 2, Table 4–6）

评测在两间真实办公厨房与训练教室中执行超 **$3000$ 次真机试验**。所有基线（含缩减至 $37\text{M}$ 以满足上机帧率的 Gato 与同参数量级 BC-Z XL）均在同一套 13 万条 RT-1 数据集上重训：

| 评测维度 | 具体测试设定 | **RT-1 (35M)** | Gato (37M) | BC-Z | BC-Z XL | 核心结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **已见指令**（Table 2） | $>200$ 条训练指令，随机摆放 | **97%** | 65% | 72% | 56% | 单纯把 ResNet 放大（BC-Z XL）反而过拟合退化 |
| **未见指令组合**（Table 2） | 21 条未见“技能×物体”新组合 | **76%** | 52% | 19% | 43% | 组合泛化领先次优 Gato **+24 个百分点** |
| **干扰物鲁棒性**（Table 2） | 桌面额外观测混入最多 9 个杂物 | **83%** | 43% | 47% | 23% | FiLM 早期语言过滤比 Gato 晚融合高 **+40 个百分点** |
| **跨背景/光照**（Table 2） | 全新厨房台面纹理与剧烈光照变化 | **59%** | 35% | 41% | 35% | 保持显著领先，但暴露出纯机器人视觉的域偏移上限 |
| **50 步长程任务**（Table 6） | 接入 [SayCan](/papers/saycan/) 在陌生 Kitchen2 执行 | **67%** | 0% | 13% | — | 陌生厨房中基线彻底崩溃，RT-1 与 Kitchen1（67%）零衰减 |
| **单步网络推理耗时**（Table 13） | 机载实时推理网络前向延迟 | **15 ms** | 129 ms | **5.3 ms** | 5.9 ms | 比同规模 Gato 快 **$8.6\times$**，稳跑 $3\text{ Hz}$ 闭环 |

此外，在真实数据中混入 $518\text{k}$ 条仿真轨迹后，仅在仿真中见过的物体在真机上的抓取成功率从 **23% 跃升至 87%**（已见真机任务仅微降 2%，原文 Table 4）；混入异构 Kuka 机械臂垃圾箱拾取数据后，Everyday Robots 在同类场景成功率从 **22% 提升至 39%**（Table 5），首次实证了跨本体数据正向迁移。

### 2. 架构、动作表征与数据多样性消融（核对自原文 Table 7 & Table 13）

| 消融类别 | 被替换或移除的设计项 | 已见任务 | 未见任务 | 干扰物鲁棒性 | 推理耗时 | 机制归因 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **完整模型** | **RT-1 标准配置** | **97%** | **76%** | **83%** | **15 ms** | 精度与延迟帕累托最优 |
| **动作分布** | 256-bin 离散 $\to$ **连续高斯分布** | 68% (-29) | 43% (-33) | 37% (-46) | 15 ms | 单峰高斯在多操作员多峰轨迹上发生严重均值坍缩 |
| **预训练权重** | **移除 ImageNet + USE 预训练**（从零训） | 90% (-7) | **43% (-33)** | 64% (-19) | 15 ms | 通用视觉与句向量先验是未见组合泛化的支柱 |
| **时序上下文** | $6$ 帧历史 $\to$ **仅当前单帧**（w/o history） | 82% (-15) | 62% (-14) | 50% (-33) | 15 ms | 丢失运动方向与阶段记忆后极易被杂物带偏 |
| **解码依赖** | 非自回归并行 $\to$ **自回归串行输出** | 93% (-4) | 71% (-5) | 67% (-16) | **36 ms** | 延迟翻 $2.4\times$ 且准确率不升反降 |
| **数据缩放律** | **砍掉 25% 任务种类**（仍保留 97% 总数据量） | — | **退化幅度 $\approx$ 直接砍掉 49% 总数据量** | — | — | **任务多样性的泛化杠杆率约为纯堆数据量的 $2\times$**（Table 7） |

---

## 失效边界与工程代价

1. **缺乏互联网语义常识，无法识别训练集外开放概念**：EfficientNet-B3 仅具备 ImageNet 级视觉特征，USE 缺乏视觉-语言细粒度对齐；一旦指令涉及机器人演示中从未出现过的名人照片、品牌标志或算术逻辑推理，RT-1 成功率仅 **17%**（见后续 [RT-2](/papers/rt-2/) Table 5 对照）。
2. **只能重组已知技能，无法外推全新物理运动拓扑**：RT-1 的 76% 未见任务泛化严格局限于“已见动作原语 × 已见物体”的排列组合；面对“叠毛巾”“推转办公椅”等全新运动轨迹，成功率直接跌至 **0%–16.7%**（见 [RT-Trajectory](/papers/rt-trajectory/) Table 4 实测）。
3. **3 Hz 低频控制与 280 ms 强制同步等待上限**：为消除系统通信与推理抖动，RT-1 强制在采集状态后固定等待 $280\text{ ms}$ 再执行动作，控制周期锁死在 $333\text{ ms}$。面对快速滚动体拦截、双臂高频协同或柔顺力控插拔（需 $20\text{--}50\text{ Hz}$）完全不适用。
4. **纯模仿天花板与工业级采数壁垒**：纯离线行为克隆决定了策略上限受限于人类 VR 遥操员的速度与失误分布；同时 13 台定制机器人连续 17 个月的人力采集成本极高，权重亦未向社区开放微调。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](../guide/ch11-rt1-rt2.md) 的前半章基石，上接 [Ch10: 高层规划——SayCan / Code-as-Policies](../guide/ch10-planning.md) 的分层执行器瓶颈，下启 [Ch12: 开源 VLA——OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)。
- **核心演进脉络**：
  - **注入互联网大脑**：[RT-2](/papers/rt-2/) 保留 RT-1 的 256-bin 离散动作词元与数据集，将 $35\text{M}$ 小网络直接替换为 $12\text{B}\text{--}55\text{B}$ 预训练 VLM（[PaLM-E](/papers/palm-e/) / PaLI-X），补齐开放世界常识推理；
  - **升级几何条件输入**：[RT-Trajectory](/papers/rt-trajectory/) 在完全不改 RT-1 骨干与 73K 子集数据的前提下，将 FiLM 语言条件替换为 2.5D 轨迹草图通道，攻克新运动模式泛化；
  - **跨本体开放生态与连续动作演进**：RT-1 的跨机器人混训实验直接催生了 [Open X-Embodiment](/papers/open-x-embodiment/) 联盟，随后衍生出模块化扩散基座 [Octo](/papers/octo/)、7B 开源标杆 [OpenVLA](/papers/openvla/) 以及连续流匹配 VLA [$\pi _ {0}$](/papers/pi0/)。

---

## 原文信息

- **arXiv**：[2212.06817](https://arxiv.org/abs/2212.06817)（RSS 2023）
- **官方开源代码**：[github.com/google-research/robotics_transformer](https://github.com/google-research/robotics_transformer)

```bibtex
@inproceedings{brohan2023rt1,
  title     = {RT-1: Robotics Transformer for Real-World Control at Scale},
  author    = {Brohan, Anthony and Brown, Noah and Carbajal, Justice and Chebotar, Yevgen and Dabis, Joseph and Finn, Chelsea and Gopalakrishnan, Keerthana and Hausman, Karol and Herzog, Alex and Hsu, Jasmine and others},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2023}
}
```
