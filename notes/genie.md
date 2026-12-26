---
title: "Genie: Generative Interactive Environments"
slug: genie
topic: world-model
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2402.15391"
venue: ICML
year: 2024
era: frontier
num: 154
generated_at: 2026-07-01
---

# Genie: Generative Interactive Environments

## 一句话总结（TL;DR）

Genie 首次证明**无需任何真实动作标签、仅凭海量互联网无标注裸视频**即可训练出逐帧可控的百亿参数基础世界模型（总规模 $10.7\text{B} \approx 11\text{B}$）：通过专门设计的 **ST-ViViT 时空视频分词器（$200\text{M}$）**、仅含 **$\lvert \mathcal{A} \rvert = 8$ 个离散码字（每帧仅 $3\text{ bits}$ 极端信息瓶颈）的潜动作模型（LAM，$300\text{M}$）** 与 **MaskGIT 并行解码动力学模型（$10.1\text{B}$）**，模型从相邻帧像素变化中自监督提炼出跨场景语义一致的虚拟手柄按键；推理时只需输入单张任意来源静态图片（文生图、手绘草图、真实照片或机械臂画面），人类或智能体即可按帧按键操控世界演化，且学出的潜动作仅需 $200$ 条真实专家动作即可快速对齐迁移至未见强化学习环境。

---

## 场景与核心痛点

通往通用世界模型（Foundation World Model）的最大拦路虎是**互联网海量视频与动作标注之间的剪刀差**：

1. **带动作标签的世界模型（[DreamerV3](/papers/dreamer-v3/)、[GAIA-1](/papers/gaia-1/)、[UniSim](/papers/unisim/)）受困于专用采集硬件**：要在自动驾驶车或机械臂上同步记录 `(画面, 转向/关节动作)`，数据总量顶多几千到几万小时；而互联网上有数亿小时包含丰富物理交互的视频，却没有任何一条标了“第 $t$ 帧按了哪个键或施加了多大推力”。
2. **被动文生视频模型（Sora、Phenaki）缺乏帧级因果控制（Agency）**：只输入一段开头文本生成整段视频的模型无法响应逐帧实时干预；若强行用无约束自编码器从相邻两帧 $(\mathbf{x} _ {t}, \mathbf{x} _ {t+1})$ 提取连续潜向量当“动作”，编码器会立刻作弊——直接把下一帧 $\mathbf{x} _ {t+1}$ 的全部像素内容塞进该潜向量，导致动力学模型退化成无视历史状态的恒等拷贝器，推理期随便换个输入就会画面崩坏。
3. **三维全局时空注意力显存爆炸**：视频词元总数为 $T \times H \times W$，传统全局注意力或 C-ViViT 的时间-空间耦合结构随序列拉长呈二次方算力膨胀，难以扩展到百亿参数规模。

Genie 的破局核心是用**极窄的离散 VQ 信息瓶颈（$\lvert \mathcal{A} \rvert = 8$，每步仅允许通过 $3$ 比特信息！）逼迫潜动作模型放弃抄袭整帧像素、只浓缩“解释前后两帧差异最关键的控制意图”**，并全栈采用对帧数呈线性主导开销的 **ST-Transformer** 骨架直推至 $11\text{B}$ 参数。

![Figure 1：Genie 在零样本分布外单图 Prompt 上的跨风格交互控制](../papers/genie/images/img_001.jpg)

*上图说明：原文 Figure 1 零样本泛化演示——尽管仅在互联网 2D 平台游戏视频上无监督训练，推理期输入文生图（顶行）、手绘草图（中行）或真实世界照片（底行）作为单张开局帧，用户按动 8 键潜动作虚拟手柄即可一致地操控前景主体跳跃与横移。*

---

## 方法拆解

Genie 的三个核心组件全部基于统一的 **ST-Transformer（时空解耦 Transformer）** 构建，采用两阶段训练：**阶段 1** 单独预训练并冻结视频分词器（300k 步）；**阶段 2** 在原始像素与冻结视觉词元上联合训练潜动作模型 LAM 与 MaskGIT 动力学模型（最终版在 256 张 TPUv5p 上以批大小 $512$ 训练 125k 步，累计吞吐 $942\text{B}$ 词元，原文 §2）。

![Figure 2：同一初始画面在不同玩家输入不同潜动作序列下的受控未来轨迹分叉](../papers/genie/images/img_002.jpg)

*上图说明：原文 Figure 2 帧级因果可控性——从左侧完全相同的单张起始帧出发，Player 1 与 Player 2 输入不同的离散潜动作整数序列 $\lbrace 0, \dots, 7 \rbrace$，Dynamics 模型分别生成出“角色腾空跃上右侧高台”与“角色停留在底层平台”两条物理自洽的未来分支。*

```
==================== 阶段 1 & 2 训练期 (输入无标签裸视频 x_{1:T}, T=16 帧 @ 10 FPS, 160×90) ====================
  原始像素流 x_{1:T}
    ├──► [1. ST-ViViT 视频分词器 (200M, Patch=4, 阶段 1 训完冻结)]
    │      因果时空编码 (12L, d=512) ──VQ 查表 (码本 K=1024, dim=32)──► 离散帧词元 z_{1:T} ∈ {1..1024}^{T × 900}
    │
    └──► [2. 潜动作模型 LAM (300M, Patch=16, 必须吃原始像素而非词元!)]
           因果编码器看历史 x_{1:t} + 下一真帧 x_{t+1} (20L, d=1024)
           ──VQ 极窄瓶颈量化 (码本 |A|=8, dim=32, 仅 3 bits/帧!)──► 离散潜动作 ã_t ∈ {0..7}
           ├─ 辅助像素解码器: 用 (x_{1:t}, ã_{1:t}) 重建像素 x̂_{t+1} (给 LAM 提供帧间运动梯度，推理期整块丢弃!)
           └─ 动作嵌入向量 sg[e(ã_{1:t})] (截断梯度防共谋，且用“加性注入”而非拼接!)
                 │
                 ▼ 与随机掩码后的视觉词元 z_{1:t} 逐位置相加
         [3. MaskGIT 动力学模型 (10.1B, 48L, 36 头, d=5120, QK-Norm, bfloat16)]
           按掩码率 r ~ U[0.5, 1.0] 预测下一帧全部被掩码词元 ẑ_{t+1} (交叉熵损失)

==================== 推理交互期 (LAM 编码器与辅助解码器全部卸除，仅保留 8 个 VQ 动作码向量) ====================
  单张起始图 x_1 ──ST-ViViT 编码──► z_1
  循环 t = 1, 2, ... :
    人类或 Agent 按下虚拟键 a_t ∈ {0..7} ──查 LAM 8 词码本──► 动作向量 e(a_t)
    ──加性注入 10.1B Dynamics + 25 步 MaskGIT 并行迭代去掩码 (温度 2)──► ẑ_{t+1} ──ST-ViViT 解码──► 下一帧画面 x̂_{t+1}
```

### 1. ST-Transformer 线性时间骨架与 ST-ViViT 分词器（$200\text{M}$，原文 §2.1）

将 $T = 16$ 帧、分辨率 $160 \times 90$ 的视频按补丁大小 $p = 4$ 切分为每帧 $D = 40 \times 22.5$（对齐填充后约 $900$ 个 patch）词元。每个 **ST-Block** 依次串联：① **帧内空间自注意力**（仅在同一时刻 $t$ 的 $H \times W$ 个图块间互看）、② **跨帧因果时间自注意力**（仅在同一空间格点 $(h, w)$ 的历史时刻 $1 \dots t$ 间单向回看，绝不偷看未来帧）、③ **仅保留一个后置前馈层 FFN**（砍掉传统时空块中的空间后置 FFN，把省下的参数预算全部投入扩大模型宽度与深度）。

**ST-ViViT 视频分词器**在编码器（12 层，$d = 512$）和解码器（20 层，$d = 1024$，论文发现放大解码器比放大编码器显著提升重建画质）中全程采用因果 ST-Transformer，配合容量 $1024$、嵌入维度 $32$ 的 VQ 码本。与只做单帧独立空间编码的 ViT 不同，ST-ViViT 的第 $t$ 帧离散词元 $\mathbf{z} _ {t}$ 天然融合了 $\mathbf{x} _ {1:t}$ 的历史动态上下文，帧间闪烁大幅降低且显存开销远小于 C-ViViT。

### 2. 潜动作模型（LAM）的 3-bit 信息瓶颈与两处防塌缩设计（配最小手算算例）

LAM（20 层 ST-Transformer，$p = 16, d = 1024$，共 $300\text{M}$ 参数）专门解决无监督动作发现难题：
1. **为何 LAM 必须吃原始像素 $\mathbf{x} _ {1:t+1}$ 而不能吃分词器输出的 $\mathbf{z} _ {1:t+1}$**：视频分词器为了在 $1024$ 词表内保住全图背景纹理，不可避免会量化抹平角色几像素的细微起跳初速度或亚像素位移；让 LAM 直接读取原始像素差，可控性指标 $\Delta _ {4}\text{PSNR}$ 从吃词元时的 $1.33$ 大幅跃升至 **$1.91$**（原文 Table 2）。
2. **Dynamics 侧动作 Stop-Gradient + 加性嵌入（Additive Embedding）**：把 LAM 量化出的潜动作码向量 $\tilde{\mathbf{a}} _ {t}$ 喂给 $10.1\text{B}$ 动力学模型时，**一方面施加停止梯度 $\mathrm{sg}[\tilde{\mathbf{a}} _ {t}]$**（防止庞大的 Dynamics 把 LAM 拽成只有自己能懂的病态私有密码，LAM 自身仅靠轻量的像素重建辅助解码器更新）；**另一方面抛弃 [IRIS](/papers/iris-world-model/) / [TWM](/papers/transformer-world-model/) 把动作词元拼在序列末尾的惯例，改为将动作嵌入直接广播加到对应帧的每一个视觉词元上**，使每个局部图块在每层空间注意力中都直接感知当前按键指令。

**最小手算算例（ST-Transformer 算力降维账本 + $3\text{ bits}$ 信息瓶颈为何能根治“抄画面作弊”）**：
设视频窗口 $T = 16$ 帧，每帧 $D = 40 \times 23 = 920$ 个视觉词元，视觉码本 $K = 1024$，潜动作码本 $\lvert \mathcal{A} \rvert = 8$：
1. **注意力词元对交互次数对比**：
   - 若用传统三维全局自注意力，总序列长 $T \cdot D = 16 \times 920 = 14,720$，单层注意力矩阵词元对数量为 $(T D)^{2} = 14,720^{2} = 216,678,400 \approx 2.17 \times 10^{8}$；
   - **ST-Transformer** 拆为 $T$ 次帧内空间注意力与 $D$ 次跨帧时间注意力，单层总词元对数量为：

$$N _ {\text{ST}} = T \cdot D^{2} + D \cdot T^{2} = 16 \times 920^{2} + 920 \times 16^{2} = 13,542,400 + 235,520 = 13,777,920 \approx 1.38 \times 10^{7}$$

**单层注意力计算量直接缩减为全局注意力的 $\frac{1.38 \times 10^{7}}{2.17 \times 10^{8}} \approx 6.36\%$（省去 $15.7$ 倍算力）**，且主导项 $T \cdot D^{2}$ 对帧数 $T$ 严格呈线性增长！
2. **$3,066 : 1$ 的极端信息瓶颈算账**：要完整描述下一帧画面 $\mathbf{z} _ {t+1}$ 的 $920$ 个视觉词元（每个词元 $\log _ {2} 1024 = 10\text{ bits}$），总共需要 $920 \times 10 = 9,200\text{ bits}$ 的信息容量；而 LAM 夹在历史帧 $\mathbf{x} _ {1:t}$ 与未来帧 $\mathbf{x} _ {t+1}$ 之间的离散通道每步只允许从 $\lvert \mathcal{A} \rvert = 8$ 个码字中选 $1$ 个，最大信道容量仅为 **$\log _ {2} 8 = 3\text{ bits}$**（压缩比 $9,200 / 3 \approx 3,066.7 : 1$）！区区 $3\text{ bits}$ 连半个背景图块的颜色都装不下，解码器要想减小下一帧重建误差，99.9% 的静态背景和惯性物理必须靠历史帧自己外推，唯一的这 $3\text{ bits}$ 被迫全部用来编码历史帧无法预测的外部自由度——即玩家刚刚按下的“左 / 右 / 跳 / 停”控制信号。

### 3. $10.1\text{B}$ MaskGIT 并行动力学与可控性度量 $\Delta _ {t}\text{PSNR}$

动力学模型（48 层、36 头、$d = 5120$，开启 **QK-Normalization** 防止百亿参数注意力 logits 溢出发散，bfloat16 混合精度）训练时对 $t \ge 2$ 的视觉词元按随机比例 $r \sim \mathcal{U}[0.5, 1.0]$ 施加伯努利掩码，最小化被掩码位置的交叉熵损失：

$$\mathcal{L} _ {\text{dyn}} = - \mathbb{E} _ {\mathbf{m}} \left[ \sum _ {t=2}^{T} \sum _ {i : m _ {t, i} = 1} \ln p _ {\theta}\!\left(z _ {t, i} \;\middle|\; \widetilde{\mathbf{z}} _ {1:t}, \, \mathrm{sg}[\tilde{\mathbf{a}} _ {1:t-1}]\right) \right]$$

推理生成下一帧时不再像 [IRIS](/papers/iris-world-model/) / [GAIA-1](/papers/gaia-1/) 那样逐个词元串行跑几百步，而是从全掩码画布出发，执行 **$25$ 步 MaskGIT 按置信度并行揭晓**（采样温度 $= 2$）。为定量评估“生成的未来画面到底听不听潜动作指挥”，论文定义了**可控性峰值信噪比增益 $\Delta _ {t}\text{PSNR}$**（原文 §3）：固定历史帧 $\mathbf{x} _ {1:t}$，比较喂入“由真实视频 LAM 推断出的潜动作序列”（重建画面 $\hat{\mathbf{x}} _ {t+\Delta t}^{\text{inf}}$）与喂入“均匀随机乱按的潜动作序列”（重建画面 $\hat{\mathbf{x}} _ {t+\Delta t}^{\text{rand}}$）各自相对真实未来帧 $\mathbf{x} _ {t+\Delta t}$ 的 PSNR 之差（常取 $\Delta t = 4$ 帧）：

$$\Delta _ {\Delta t}\mathrm{PSNR} = \mathrm{PSNR}\!\left(\mathbf{x} _ {t+\Delta t}, \, \hat{\mathbf{x}} _ {t+\Delta t}^{\text{inf}}\right) - \mathrm{PSNR}\!\left(\mathbf{x} _ {t+\Delta t}, \, \hat{\mathbf{x}} _ {t+\Delta t}^{\text{rand}}\right)$$

$\Delta _ {4}\mathrm{PSNR}$ 越大，说明换掉潜动作会导致未来第 4 帧发生剧烈且符合真实因果的偏离，即虚拟手柄控制力越强。

---

## 关键实验与消融

### 1. 参数与批大小幂律缩放规律（原文 §3.1 Figure 7）

![Figure 3：Genie 动力学模型在参数量与批大小双维度的训练损失缩放曲线](../papers/genie/images/img_000.jpg)

*上图说明：原文 Scaling 实验结果——左、中图展示 Dynamics 模型参数从 $41\text{M}$ 依次扩展至 $96\text{M}, 192\text{M}, 404\text{M}, 811\text{M}, 1.6\text{B}, 2.7\text{B}$ 时，训练交叉熵随计算量（FLOPs）呈干净幂律单调下降；右图展示固定 $2.3\text{B}$ 模型将批大小从 $128 \to 256 \to 448$ 放大同样持续压低最终损失，直接支撑最终推上 $10.1\text{B}$ + 批大小 $512$。*

### 2. 核心架构消融、数据清洗效益与机器人无标签迁移（原文 §3.3–§3.4 Table 2–4）

| 实验组别与对比配置 | 参数量 / 显存 | 视频保真度 FVD $\downarrow$ | 可控性 $\Delta _ {4}\text{PSNR}$ $\uparrow$ | 一手证据结论 |
| --- | --- | --- | --- | --- |
| **分词器：空间独立 ViT**（无时间注意力） | $230\text{M}$ | $114.5$ | $1.39$ | 缺跨帧动态上下文，帧间一致性与可控性偏弱 |
| **分词器：C-ViViT**（Phenaki 时空结构） | $225\text{M}$（$1.6\text{ GB}$） | $272.7$ | $1.37$ | 显存重且严重过拟合，泛化生成质量崩坏 |
| **分词器：ST-ViViT（Genie 采用）** | **$205\text{M}$（$0.9\text{ GB}$）** | **$81.4$** | **$1.66$** | **省近一半显存，保真度与动作可控性双项最优** |
| **LAM 输入：离散视觉词元 $\mathbf{z}$** | $2.3\text{B}$ Platformers | **$38.8$** | $1.33$ | FVD 虽微降，但词元量化抹掉细微运动，手柄失灵 |
| **LAM 输入：原始像素 $\mathbf{x}$（Genie 采用）** | **$2.5\text{B}$ Platformers** | $40.1$ | **$1.91$** | **可控性提升 $+0.58\text{ dB}$，证明 LAM 必须看原始像素** |
| **数据清洗前：55M 原始 YouTube 片段（244k 小时）** | $580\text{M}$ 模型对照 | $61.4$ | — | 混有大量游戏菜单、主播头像框与静态废片污染动力学 |
| **数据清洗后：6.8M 精选片段（30k+ 小时）** | **$580\text{M}$ 模型对照** | **$54.8$** | — | **仅花 10 人时标 10k 条训 ResNet18 过滤，删 88% 数据反提质** |
| **Robotics 真机视频无标签训练（[RT-1](/papers/rt-1/) 等）** | **$2.5\text{B}$ 机器人模型** | **$82.7$** | — | **全程零动作标签**，自发学出机械臂上/下/左移与捏扁软袋形变 |

### 3. 下游控制迁移：仅用 $200$ 步真动作对齐未见 RL 环境（原文 §3.3 Figure 15）

在从未见过的 Procgen **CoinRun** 平台跳跃环境中，作者冻结互联网视频训好的 LAM，直接给无动作标签的专家通关录像打上离散潜动作伪标签 $\tilde{a} _ {t} \in \lbrace 0, \dots, 7 \rbrace$，先在纯视频上训出潜动作行为克隆策略 $\pi(\tilde{a} _ {t} \mid \mathbf{x} _ {t})$；接着**仅采集 $200$ 步带真实游戏按键的专家样本**统计一张极小的 $8 \times \lvert \mathcal{A} _ {\text{real}} \rvert$ 潜动作-真动作映射字典，在 Hard 难度关卡上即取得了**与全程使用全量真实动作标签训练的 Oracle BC 完全持平的通关成功率**——有力证明无监督学出的 8 个潜动作码字构成了跨环境通用的运动控制基元。

---

## 失效边界与工程代价

1. **推理帧率仅约 $1\text{ FPS}$，远未达实时可玩标准**：尽管 MaskGIT 把单帧 $900$ 个词元的生成压到了 $25$ 步并行迭代，但在 $10.1\text{B}$ 参数规模下，每生成 $1$ 帧仍需执行 $25$ 次百亿参数 ST-Transformer 前向传递，实测交互帧率仅约 **$1\text{ FPS}$**（比人类流畅操控所需的 $30$–$60\text{ FPS}$ 慢三十倍以上）。
2. **仅 $16$ 帧（$1.6\text{ s}$）极短上下文记忆与自回归幻觉**：在 $10\text{ FPS}$ 下 $T = 16$ 的滑动窗口只能记住过去 $1.6$ 秒的画面——一旦角色走出屏幕边缘再折返，原先的地形与障碍物就会被模型重新“脑补”改写，且长时间游玩仍会出现角色穿墙、悬浮或平台凭空消失的自回归物理幻觉。
3. **$\lvert \mathcal{A} \rvert = 8$ 离散码本无法覆盖高维连续复合控制**：$3\text{ bits}$ 的 8 选 1 按键在 2D 横版跳跃游戏或简单单轴机械臂平动上刚好够人类摸清语义，但面对三维第一视角双摇杆视角旋转、自动驾驶连续转向+油门制动、或灵巧手 $20+$ 自由度协同接触时，$8$ 个离散槽位表达力严重不足；而盲目调大 $\lvert \mathcal{A} \rvert$ 又会削弱信息瓶颈、重新诱发拷贝像素作弊并丧失人类可玩性（原文 Appendix C 明确讨论了此两难权衡）。
4. **低分辨率（$160 \times 90$）与闭源算力门槛**：主干仅在 $160 \times 90$ 缩略分辨率上运行（网页演示靠额外训练的独立超分解码器拉到 $360\text{p}$），且 $256$ 张 TPUv5p 的工业级训练与未开源权重使学术界只能在 CoinRun 等微型子集上复现原理。

---

## 技术谱系与导读关联

- **本导读主线位置**：对应 [Ch15: 世界模型](../guide/ch15-world-models.md) §5 第三条演化支线的核心锚点——它打通了“从互联网无标签裸视频直接自监督孵化可交互世界模型”的范式跃迁。
- **技术坐标与演进路线**：
  - **对比经典在线 RL 世界模型（[World Models](/papers/world-models-ha/) $\to$ [DreamerV3](/papers/dreamer-v3/)）**：Dreamer 在特定仿真环境内消费真实动作标签服务于单任务策略优化；Genie 抛弃动作标签吃互联网跨游戏视频，直接产出一个能被单图 Prompt 实例化出无数新世界的基础环境生成器。
  - **对比有监督生成式仿真器（[GAIA-1](/papers/gaia-1/) / [UniSim](/papers/unisim/)）**：GAIA-1 与 UniSim 仍需传感器记录的速度曲率、机械臂位移或人工文本指令做条件监督；Genie 的 **VQ 潜动作模型（LAM）** 则证明动作接口本身可以从帧间像素变化中自发涌现。
  - **直接下游影响**：Genie 的无监督 VQ 潜动作思想不仅直接催生了支持 3D 实时长记忆交互的续作 Genie 2，更被具身 VLA 领域广泛借用（例如在海量无标签人类操作视频上预训练统一潜动作空间，再极少样本对齐异构机械臂，参见导读 [Ch12](../guide/ch12-openvla-vlas-mla.md) 与 [Universal Actions](/papers/universal-actions/)、[Cosmos-Policy](/papers/cosmos-policy/)）。

---

## 原文信息

- **论文标题**：Genie: Generative Interactive Environments
- **作者**：Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, Yusuf Aytar, Sarah Bechtle, Feryal Behbahani, Stephanie Chan, Nicolas Heess, Lucy Gonzalez, Simon Osindero, Sherjil Ozair, Scott Reed, Jingwei Zhang, Konrad Zolna, Jeff Clune, Nando de Freitas, Satinder Singh, Tim Rocktäschel（Google DeepMind / University of British Columbia）
- **发表会议**：International Conference on Machine Learning（ICML 2024）
- **原文链接**：https://arxiv.org/abs/2402.15391 ｜ 项目主页：https://sites.google.com/view/genie-2024/

```bibtex
@inproceedings{bruce2024genie,
  title     = {Genie: Generative Interactive Environments},
  author    = {Bruce, Jake and Dennis, Michael and Edwards, Ashley and Parker-Holder, Jack and Shi, Yuge and Hughes, Edward and Lai, Matthew and Mavalankar, Aditi and Steigerwald, Richie and Apps, Chris and others},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024},
  note      = {arXiv:2402.15391}
}
```
