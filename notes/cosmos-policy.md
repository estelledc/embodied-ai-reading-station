---
title: "Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control"
slug: cosmos-policy
difficulty: ⭐⭐⭐⭐⭐
status: deep-read
task: required
来源: papers/cosmos-policy/paper.md
generated_at: 2026-06-25
era: frontier
num: 7
topic: world-model
year: 2025
venue: arXiv
---

## 一句话总结（TL;DR）

Cosmos Policy 在**零网络架构改动、不外挂任何新动作头**的前提下，通过“潜帧注入（Latent Frame Injection）”将机械臂动作块、本体姿态与状态价值编码成伪潜帧塞进 2B 预训练视频扩散模型（`Cosmos-Predict2-2B-Video2World`），单阶段联合训出“策略 + 世界模型 + 价值函数”三合一模型，在 LIBERO（$98.5\%$）、RoboCasa（仅 50 条演示达 $67.1\%$）与真实双臂 ALOHA（$93.6\%$）全面刷新 SOTA，开启 Best-of-N 模型规划后在困难真机任务上再涨 $+12.5$ 个百分点。

## 场景与核心痛点

预训练大规模视频生成模型（如 [Cosmos World Foundation Model](/papers/cosmos-world-foundation/)）在海量视频中见识过丰富的刚体运动与手物接触规律，但把它变成高频精准的机器人控制器时，主流方案一直卡在“结构割裂”与“串行延迟”两难里：

1. **外挂动作头破坏预训练耦合**：很多工作把视频骨干当作冻结或半冻结特征提取器，在旁边新接一个随机初始化的扩散动作专家（Action Expert）或 MLP 头。新旧模块之间缺乏深层时空注意力交互，小样本微调时很难把视频骨干里的物理动态先验直接传导给关节轨迹生成。
2. **“先生成视频、再反推动作”串行误差与延迟翻倍**：另一类两阶段方法先让视频扩散模型推理几十步画出未来高清图像，再喂给逆动力学模型（IDM）反解电机指令。不仅推理耗时翻倍，一旦第一阶段生成的夹爪边缘有一点模糊伪影，IDM 就会算出剧烈抖动的错位动作。

核心工程追问是：**能否原封不动保留预训练视频扩散模型的四维时空潜张量 $(1 + T') \times H' \times W' \times 16$，把机器人的连续动作块、未来多视角画面和任务预期价值放在同一个去噪步里并行吐出来？**

## 方法拆解

### 1. 视频底座与潜帧注入（Latent Frame Injection）

Cosmos Policy 基于 `Cosmos-Predict2-2B-Video2World` 构建。其底层的 Wan2.1 因果时空 VAE 将 $(1 + T) \times H \times W \times 3$ 的 RGB 视频片段按时间 $4\times$、空间 $8 \times 8$ 压缩为形状 $(1 + T / 4) \times (H / 8) \times (W / 8) \times 16$ 的潜张量序列。

```text
[同一 11 槽四维潜序列 Z ∈ R^{11 × H' × W' × 16}，零架构修改直接送入 2B 视频 DiT]
槽0     槽1        槽2      槽3     槽4      槽5         槽6        槽7       槽8      槽9       槽10
[ ∅ | 本体 s_t | 腕相机 | 主相机1 | 主相机2 | 动作块 a | 未来本体 s' | 未来腕图 | 未来图1 | 未来图2 | 价值 V(s') ]
 ──┴───────────────────────┴──────────────┘  └──────────┴─────────────────────┴─────────────────┴──────────┘
       条件区（注入极小噪声 σ_cond → 0）                   目标生成区（按训练角色掩码注入高斯噪声 σ）
```

为了让原本只吃图像的四维潜序列直接吞下低维控制量（本体状态 $s _ {t} \in \mathbb{R}^{d _ {s}}$、未来 $K$ 步动作块 $a _ {t:t+K-1} \in \mathbb{R}^{K \times d _ {a}}$、未来第 $t+K$ 步本体状态 $s _ {t+K}$ 以及标量预期回报 $V(s') \in \mathbb{R}$），论文设计了无参数**潜帧注入**：

1. **编码平铺（Normalize & Tile）**：将每一维非图像标量按训练集统计量线性缩放到 $\lbrack -1, +1 \rbrack$，随后沿空间与通道轴重复平铺，填满整张 $H' \times W' \times 16$ 的三维潜帧槽位，替换多视角交错视频流中的空白占位帧（如上图所示的 11 个潜时间槽）。
2. **反平铺均值解码（De-tiling Average）**：扩散去噪结束后，对动作潜帧和价值潜帧内属于同一物理分量的所有重复网格单元取算术平均，无需任何线性投射头即可还原出平滑控制向量并压低单点去噪方差。

![Cosmos Policy 潜帧注入与单模型三角色联合训练机制（原文 Figure 2）](../papers/cosmos-policy/images/img_001.jpg)

### 2. 单模型三角色联合训练（50 / 25 / 25 批切分）

骨干网络沿用 EDM 加权 $L _ {2}$ 去噪目标：

$$\mathcal{L} _ {\text{EDM}}(\theta) = \mathbb{E} _ {\mathbf{x} _ {0}, \sigma, \mathbf{n}} \left\lbrack \lambda(\sigma) \lVert D _ {\theta}(\mathbf{x} _ {0} + \mathbf{n}; \sigma, \mathbf{c}) - \mathbf{x} _ {0} \rVert _ {2}^{2} \right\rbrack$$

通过调整 11 个潜帧槽位中“谁保持干净作条件 $\mathbf{c}$、谁加高斯噪声 $\mathbf{n}$ 作预测目标 $\mathbf{x} _ {0}$”，同一个训练 batch 被精确切分为三项协同任务：

- **50% 样本训联合策略** $p\left(a, s', V(s') \mid s\right)$：仅使用高质专家成功演示数据，输入当前多视角图像与本体 $s$，并行去噪生成动作块 $a$、未来多视角潜帧与本体 $s'$ 以及价值 $V(s')$（强迫动作生成共享未来视觉状态演化的内部梯度）。
- **25% 样本训动作条件世界模型** $p\left(s', V(s') \mid s, a\right)$：同时覆盖成功与失败轨迹，把当前状态 $s$ 和实际执行动作块 $a$ 都设为干净条件，预测动作执行 $K$ 步后的视觉/本体结果 $s'$ 与价值。
- **25% 样本训状态价值函数** $p\left(V(s') \mid s, a, s'\right)$：把 $s, a, s'$ 全部作为条件，单独去噪槽位 10 以拟合折扣蒙特卡洛回报：

$$G _ {t} = \gamma^{H - t} R(s _ {H}, a _ {H})$$

### 3. 最小可跟算例：双臂 ALOHA 动作块平铺容量与降噪倍率

以真实双臂 ALOHA 平台（原文 Section 3.2 & 4.1）为例核算潜帧维度：
- 输入三路相机图像统一缩放至 $256 \times 256 \times 3$，经 Wan2.1 VAE $8 \times 8$ 空间下采样与 $16$ 通道编码后，**单个潜帧槽位的浮点容量**为：

$$N _ {\text{slot}} = \frac{256}{8} \times \frac{256}{8} \times 16 = 32 \times 32 \times 16 = 16,384 \text{ floats}$$

- 双臂加双夹爪共 $d _ {a} = 14$ 个自由度，底层控制频率 $25\text{ Hz}$，每次预测未来 $2\text{ s}$ 即 $K = 50$ 步动作块，待编码动作参数总量为 $50 \times 14 = 700$ 个浮点数。
- 将这 $700$ 个数值在槽位 5 的 $16,384$ 个潜单元中循环平铺，每个动作分量至少拥有 $\lfloor 16,384 / 700 \rfloor = 23$ 份空间冗余副本（前 $284$ 个分量拥有 $24$ 份副本）。反平铺取均值时，若各空间位置残余去噪误差近似独立且方差为 $\sigma _ {\epsilon}^{2}$，平均后的动作输出噪声方差即被压缩至约 $\sigma _ {\epsilon}^{2} / 23$，解释了为何零附加动作头就能输出极度顺滑的真机轨迹。

### 4. 双部署模式：直接并行策略 vs Best-of-N 世界模型规划

![Cosmos Policy 推理阶段双部署模式：直接策略采样与 Best-of-N 模型规划（原文 Figure 1）](../papers/cosmos-policy/images/img_006.jpg)

1. **直接策略模式（Direct Policy，高频低延迟）**：给定当前观测 $s$，用 5–10 步快速 ODE 求解器并行去噪全部目标槽，直接提取槽位 5 的动作块 $a$ 下发机械臂（无需再跑任何逆动力学后处理）。
2. **Best-of-N 模型规划模式（Model-Based Planning，高难接触任务攻坚）**：先收集少量直接策略在位滚动（On-policy rollout）的成败轨迹，以 **90% 世界模型/价值 + 10% 策略** 的配比微调出一个精专规划副本；在线推理时并行采样 $N$ 组候选动作块 $\lbrace a^{(i)} \rbrace _ {i=1}^{N}$，对每组动作运行 $3$ 次世界模型推演未来潜状态 $\hat{s}'$，对每个想象状态再采样 $5$ 次价值预测（共 $3 \times 5 = 15$ 次评估，采用“先判成功/失败多数类、再取类内均值”的 Majority-Mean 聚合），挑选预期价值最高的动作块 $a^{\ast}$ 执行。

## 关键实验与消融

全部实验数据核对自本地原文 `papers/cosmos-policy/paper.md` 的 Table 1、Table 2、Table 3 与 Section 4.2–4.3：

| 评测基准 / 平台 | 任务规模与数据设定 | Cosmos Policy 成功率 | 核心对照基线（同基准原文汇报） |
| :--- | :--- | :--- | :--- |
| **LIBERO 仿真（4 套件均值）** | Spatial / Object / Goal / Long 共 40 任务 | **$98.5\%$**（分项 $98.1 / 100.0 / 98.2 / 97.6\%$） | [Diffusion Policy](/papers/diffusion-policy/) $72.4\%$，$\pi _ {0.5}$ $96.9\%$，OpenVLA-OFT $97.1\%$，CogVLA $97.4\%$ |
| **RoboCasa 厨房仿真** | 24 项移动操作任务，**每任务仅 50 条人类演示** | **$67.1\%$** | GR00T-N1.5 $64.1\%$（用 300 条演示），DP-VLA $57.3\%$（用 3,000 条演示） |
| **真实双臂 ALOHA（直接策略）** | 4 项高难任务（叠衬衫、封拉链袋、装糖果、插花） | **$93.6\%$**（平均任务完成度得分） | 全面超越 $\pi _ {0.5}$、OpenVLA-OFT 与 Diffusion Policy |
| **真实 ALOHA 困难子集（+Best-of-N）** | 基于 648 条在位滚动轨迹后训练规划模型（$N=8$） | 在高基线上再提升 **$+12.5\text{ 个百分点}$** | 状态价值 $V(s')$ 规划显著优于无模型动作价值 $Q(s, a)$ 排序 |

**关键消融证据（原文 Section 4.2）**：
1. **视频基座预训练权重是性能支柱**：保留完全相同的 2B 网络与训练配方，但**不加载 Cosmos 视频预训练权重从头训练（From Scratch）**，LIBERO 平均成功率下跌 $-3.9\%$，而在数据稀缺的真机 ALOHA 叠衬衫任务上得分**暴跌 $-18.7$ 分**，机械臂出现明显卡顿与生硬折返。
2. **联合预测未来画面与价值的正则收益**：推理时即便完全丢弃未来画面与价值槽位，训练期保留这两项辅助去噪目标仍使 LIBERO 平均成功率提升 $+1.5\%$（从 $97.0\%$ 升至 $98.5\%$）。
3. **推理步数效率**：在 LIBERO 上仅用 **5 个去噪步**即可达到 $98.5\%$ 峰值性能，单张 H100 上生成一整段动作块仅耗时约 $0.16\text{ s}$。

## 失效边界与工程代价

1. **Best-of-N 规划模式的算力与延迟代价沉重**：直接策略模式单卡仅需几百毫秒，但开启 Best-of-N（$N=8$ 候选 $\times 3$ 次世界模型想象 $\times 5$ 次价值打分）后，即便动用 **$N=8$ 张 H100 GPU 并行分发候选动作**，每执行完一个动作块仍需原地停顿约 **$5\text{ s}$** 等待规划结果（单卡串行则高达数十秒），完全无法用于动态抛接或高速人机协作。
2. **潜序列槽位上限制约多传感器与多步树搜索**：受预训练视频底座上下文帧数约束，每增加一路相机视角（需同时占当前槽与未来槽共 2 帧）都会挤压序列预算；且当前规划仅在单个动作块跨度（约 $2\text{ s}$）内做一步展开（Depth-1 Rollout），尚未支持跨多个动作块的多步蒙特卡洛树搜索。
3. **纯视觉与关节位置控制缺乏高频力觉闭环**：潜帧注入处理的是 $25\text{ Hz}$ 关节位置指令块，面对亚毫米级过盈装配或易碎物自适应控力时，缺乏千赫兹级接触力/触觉反馈通道（对比 [Tactile-VLA](/papers/tactile-vla/)）。

## 技术谱系与导读关联

- **直接上游底座**：建立在 [Cosmos World Foundation Model](/papers/cosmos-world-foundation/) 的 `Cosmos-Predict2` 视频扩散基座之上，动作块生成思想继承自 [ACT / ALOHA](/papers/act-aloha/) 与 [Diffusion Policy](/papers/diffusion-policy/)。
- **横向范式对比**：不同于 [OpenVLA](/papers/openvla/) 与 [π0](/papers/pi0/) 以图文 VLM 为主干外接动作头，Cosmos Policy 证明了**以视频世界模型为主干、把控制信号伪装成视频潜帧**是数据效率极高的另一条具身基座主线。
- **导读位置**：详见 [世界模型导读](../guide/ch15-world-models.md) 与 [扩散策略导读](../guide/ch13-diffusion-policy.md)。

## 原文信息

- **论文标题**：Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning
- **来源路径**：站内本地全文 `papers/cosmos-policy/paper.md`（2025）
- **核心评测环境**：[LIBERO](/papers/libero/)、RoboCasa、ALOHA 双臂真机平台
