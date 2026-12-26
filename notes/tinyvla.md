---
title: TinyVLA
slug: tinyvla
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2409.12514'
venue: RA-L
year: 2024
era: frontier
num: 122
generated_at: 2026-07-01T00:00:00.000Z
---

# TinyVLA：跳过百万级机器人预训练，用轻量 Pythia 底座与扩散动作头实现 14 ms 实时操控

## 一句话总结（TL;DR）

TinyVLA 针对 7B 级自回归 VLA 推理极慢且严重依赖百万条机器人轨迹预训练的两大痛点，构建了 `0.4B–1.3B` 轻量多模态主干（`Llava-Pythia`）+ 条件扩散策略解码器（Diffusion Policy Decoder）的双段式架构：**完全跳过大规模机器人数据预训练阶段**，仅在下游少量演示上用 LoRA 联合训练扩散头，即在 Franka 真机 5 项任务上取得 **94.0%** 平均成功率（超越 7.2B [OpenVLA](/papers/openvla/) 的 68.3%），并将单步动作推理延迟从 292 ms 压缩至 **14 ms（提速约 20 倍）**。

- **解耦语义理解与连续控制**：主干每次决策只需 **1 次前向传播**提取多视角视觉-语言条件特征，彻底抛弃 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/) 逐维度串行自回归吐 7 个离散 action token 的高延迟范式。
- **零机器人预训练的高数据效率**：证明通用图文预训练的小型 VLM（740M–1.3B）已具备足够的视觉物体定位与指令解析先验，配合擅长小样本连续多峰轨迹建模的扩散动作头，无需先烧数千 GPU 小时跑 [Open X-Embodiment](/papers/open-x-embodiment/) 预训练。
- **清晰揭示小底座语义尺度下限**：通过 `TinyVLA-S`（422M）、`TinyVLA-B`（740M）、`TinyVLA-H`（1.3B）三档严格对照，定量定位了多模态指令接地在 400M 区间断崖坍缩、在 740M–1.3B 区间跃升饱和的物理边界。

---

## 场景与核心痛点

以 [RT-2](/papers/rt-2/)（55B）与 [OpenVLA](/papers/openvla/)（7.2B）为代表的第一代自回归 VLA 在走向机载边缘部署与新机器人任务微调时，同时撞上“推理速度”与“数据门槛”两堵墙（论文 Section I & Section II）：

1. **串行自回归解码拖垮闭环控制频率**：自回归 VLA 将 7 维连续动作（$\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}, \text{gripper}$）离散化为 256 个分箱 token。每输出一步动作，7B 语言模型必须串行执行 **7 次自回归解码迭代**；即便在单张高端 NVIDIA A6000 GPU 上，`OpenVLA-7B` 单次动作延迟仍高达 **292 ms**（仅约 $3.4\text{ Hz}$），面对接触丰富（contact-rich）的翻杯子、精密堆叠或双臂协同任务时极易因控制滞后导致抖动滑脱。
2. **重度依赖百万级跨本体机器人预训练**：离散 action token 抹平了连续欧氏空间的梯度平滑性（预测错 1 个箱与错 100 个箱在交叉熵下惩罚同构），导致自回归 VLA 必须先在 [Open X-Embodiment](/papers/open-x-embodiment/) 的约 97 万条机器人轨迹上做大规模预训练才能学会稳定控制；一旦缺少这层昂贵预训练，仅靠下游几十条真机演示极难收敛。
3. **传统扩散策略缺乏开放语言指令接地**：纯模仿学习路线如 [Diffusion Policy](/papers/diffusion-policy/) 与 [ACT](/papers/act-aloha/) 虽然只需几十条演示就能高频生成平滑连续轨迹，但缺少经过大规模互联网图文对齐的 VLM 主干，面对多任务自然语言指令切换、背景干扰物或未见指令表述时泛化能力薄弱。

---

## 方法拆解

### 1. 整体架构与张量尺寸链路（论文 Section III, Figure 2）

TinyVLA 将系统拆为“前端轻量 VLM 语义条件提取器”与“后端条件扩散动作块解码器”两级流水线，并提供三种参数量级：

| 模型变体 | 语言底座（`Pythia` 系列） | 总参数量 | 微调可训练参数量（LoRA + 扩散头） | 定位与适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **`TinyVLA-S`** | `Pythia-410M` 级多模态底座 | **422M** | **101M** | 探索极小规模下限（复杂指令易欠拟合） |
| **`TinyVLA-B`** | `Pythia-1B` 级多模态底座 | **740M** | **138M** | 跨过语义接地阈值的高性价比均衡点 |
| **`TinyVLA-H`** | `Pythia-1.3B/1.4B` 多模态底座 | **1.3B** | **143M** | 主力配置：14 ms 延迟下全面超越 7.2B OpenVLA |

端到端张量变换与信号流如下（以多视角单臂 `d_a = 7` 或双臂 `d_a = 14` 控制、动作块时域长度 $H$ 为例）：

```text
多视角相机画面 I_t ∈ R^{N_cam × 3 × H_img × W_img} (如腕部 + 第三人称双视角)
  └──► 冻结/微调视觉编码器 + 2 层 MLP 投影桥 ──► 视觉块特征 E_vis ∈ R^{(N_cam·N_p) × d_m} ┐
自然语言指令 l ("把网球放进包里")                                                          ├─► 1 次单步前向传播!
  └──► Tokenizer + Embedding ─────────────────► 文本嵌入 E_txt ∈ R^{L_txt × d_m} ─────────┘   Llava-Pythia 主干 (LoRA 微调)
                                                                                                    │
                                                                    多模态语义摘要特征 c_vl ∈ R^{d_c} ◄─┘
本体状态 s_t ∈ R^{d_s} (当前关节角 / 末端位姿)                                                        │
  └──► 3-Layer MLP 状态编码器 ────────────────► 本体嵌入 c_prop ∈ R^{d_c} ───────────────────────────┤
                                                                                                    ▼ 特征拼接与归一化
                                                                              联合条件向量 c_t ∈ R^{2d_c}
                                                                                                    │
高斯噪声动作块 A_t^{(K)} ~ N(0, I) ∈ R^{H × d_a}                                                    ▼
  └──► [DDIM 加速反向去噪 S 步迭代: ε_θ(A_t^{(k)}, k, c_t) (约 100M 参数扩散策略头)] ──► 连续动作块 A_t^{(0)} ∈ R^{H × d_a}
```

各环节的输入输出细节：
1. **第一阶段通用图文构建 `Llava-Pythia`（零机器人数据）**：沿用 [LLaVA](/papers/llava/) 配方，将开源 `Pythia` 语言模型与预训练视觉编码器通过 2 层 MLP 连接，**仅在通用互联网图文对与视觉指令问答数据上训练**，完全不碰任何机器人轨迹数据。
2. **单次前向多模态特征与本体状态融合**：在时刻 $t$，多视角 RGB 图像与文本指令送入挂有 **LoRA**（Low-Rank Adaptation，低秩矩阵旁路）的 `Llava-Pythia`，仅做一次前向计算即可拿到浓缩当前目标物体位置与任务意图的条件表征 $\mathbf{c} _ {\text{vl}}$；同时机器人当前本体感受状态 $\mathbf{s} _ {t} \in \mathbb{R}^{d _ {s}}$ 经一个 **3 层 MLP** 映射为 $\mathbf{c} _ {\text{prop}}$，经 LayerNorm 归一化后与 $\mathbf{c} _ {\text{vl}}$ 融合为最终控制条件 $\mathbf{c} _ {t}$。
3. **条件扩散策略头生成动作块（Action Chunk）**：后端挂载参数量约 **100M** 的扩散策略网络 $\boldsymbol{\epsilon} _ {\theta}$（继承 [Diffusion Policy](/papers/diffusion-policy/) 的时序去噪结构，通过 FiLM 或交叉注意力注入 $\mathbf{c} _ {t}$），一次性并行生成未来 $H$ 步连续动作序列 $\mathbf{A} _ {t}^{(0)} = [\mathbf{a} _ {t}, \mathbf{a} _ {t+1}, \dots, \mathbf{a} _ {t+H-1}] \in \mathbb{R}^{H \times d _ {a}}$（单臂末端控制包含三维平移、旋转与夹爪；双臂 UR5 则翻倍扩展动作维度）。闭环执行时采用滚动时域（Receding Horizon）策略：执行前 $H _ {\text{exec}} \le H$ 步后重新采集最新画面纠偏。

### 2. 核心数学机制：LoRA 条件化的 DDPM 训练与 DDIM 加速采样

#### （1）前向加噪与端到端去噪训练目标（论文 Section III-B）

设专家演示在时刻 $t$ 的真实未来连续动作块为 $\mathbf{A} _ {t}^{(0)} \in \mathbb{R}^{H \times d _ {a}}$。在训练阶段，从离散扩散步集合 $\lbrace 1, \dots, K \rbrace$ 中均匀采样噪声步 $k$，按预设余弦/线性噪声调度累乘系数 $\bar{\alpha} _ {k} = \prod _ {i=1}^{k} \alpha _ {i} \in (0, 1)$ 对真值动作块施加高斯白噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$：

$$\mathbf{A} _ {t}^{(k)} = \sqrt{\bar{\alpha} _ {k}} \, \mathbf{A} _ {t}^{(0)} + \sqrt{1 - \bar{\alpha} _ {k}} \, \boldsymbol{\epsilon}$$

记冻结原权重并注入 LoRA 参数 $\phi$ 后的前端 VLM 与本体 MLP 联合编码函数为 $\mathbf{c} _ {t} = f _ {\phi}(\mathbf{I} _ {t}, l, \mathbf{s} _ {t})$。训练同时优化前端 LoRA 参数 $\phi$、本体投影器与后端去噪网络参数 $\theta$，最小化预测噪声与真实注入噪声之间的均方误差：

$$\mathcal{L} _ {\text{TinyVLA}}(\theta, \phi) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\mathbf{I} _ {t}, l, \mathbf{s} _ {t}, \mathbf{A} _ {t}^{(0)})} \left[ \left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\!\left(\mathbf{A} _ {t}^{(k)}, k, f _ {\phi}(\mathbf{I} _ {t}, l, \mathbf{s} _ {t})\right) \right\rVert _ {2}^{2} \right]$$

这里有一个极关键的工程设计：去噪损失 $\mathcal{L} _ {\text{TinyVLA}}$ 的梯度会直接穿过扩散头 $\boldsymbol{\epsilon} _ {\theta}$ **反向传播进前端 VLM 的 LoRA 旁路 $\phi$**（对于任意主干线性层 $\mathbf{W} _ {0} \in \mathbb{R}^{d _ {\text{out}} \times d _ {\text{in}}}$，仅更新低秩增量 $\Delta \mathbf{W} = \mathbf{B}\mathbf{A}$，秩 $r \ll \min(d _ {\text{in}}, d _ {\text{out}})$）。这既迫使 VLM 把注意力聚焦到与控制误差直接相关的像素区域（如杯柄朝向），又靠冻结主干 $\mathbf{W} _ {0}$ 保住了通用语言语义不被几十条机器人轨迹冲毁。

#### （2）推理阶段的 DDIM 跳步确定性采样

若在推理阶段跑满全部 $K$（如 50 或 100）步标准 DDPM 反向采样，去噪头会反过来成为延迟大户。TinyVLA 在部署时采用确定性 **DDIM（Denoising Diffusion Implicit Models）** 采样（噪声方差系数设为 0），选取长度仅 $S \ll K$（例如 $S = 5\text{–}10$ 步）的稀疏子序列 $\tau _ {S} > \tau _ {S-1} > \dots > \tau _ {1} \ge 0$。从当前步 $k$ 一步跨到更干净的步 $k'$ 时，先估计干净动作块 $\hat{\mathbf{A}} _ {t}^{(0)}$，再重构下一步状态：

$$\hat{\mathbf{A}} _ {t}^{(0)} = \frac{\mathbf{A} _ {t}^{(k)} - \sqrt{1 - \bar{\alpha} _ {k}} \, \boldsymbol{\epsilon} _ {\theta}\!\left(\mathbf{A} _ {t}^{(k)}, k, \mathbf{c} _ {t}\right)}{\sqrt{\bar{\alpha} _ {k}}}$$

$$\mathbf{A} _ {t}^{(k')} = \sqrt{\bar{\alpha} _ {k'}} \, \hat{\mathbf{A}} _ {t}^{(0)} + \sqrt{1 - \bar{\alpha} _ {k'}} \, \boldsymbol{\epsilon} _ {\theta}\!\left(\mathbf{A} _ {t}^{(k)}, k, \mathbf{c} _ {t}\right)$$

注意在上述整个 $S$ 步去噪循环中，条件向量 $\mathbf{c} _ {t} = f _ {\phi}(\mathbf{I} _ {t}, l, \mathbf{s} _ {t})$ **只需要在循环开始前算 1 次并全程缓存复用**！1.3B 的 VLM 主干完全不参与 $S$ 步内循环，内循环只跑 ~100M 的小扩散头，这是总延迟能压进 **14 ms** 的核心物理原因。

### 3. 最小手算算例：14 ms vs 292 ms 延迟拆解与 DDIM 跳步数值推演

1. **单张 A6000 GPU 推理延迟拆解对比**：
   - **`OpenVLA-7B`（自回归离散 token）**：单次生成 1 步 7-DoF 动作需串行调用 7B 主干 7 次（1 次 Prefill + 6 次 Decode），实测总耗时 **约 292 ms**（平均每个动作维度消耗 $41.7\text{ ms}$，最高决策频率仅 $3.42\text{ Hz}$）；即便缩到 `OpenVLA-1B`，7 步串行仍需 **约 140 ms**（$7.14\text{ Hz}$）。
   - **`TinyVLA-H`（1.3B 主干 + ~100M 扩散头）**：`Pythia-1.3B` VLM 单次前向计算 $\mathbf{c} _ {t}$ 仅耗约 $8\text{–}9\text{ ms}$，随后缓存 $\mathbf{c} _ {t}$ 在 100M 扩散头上跑少量 DDIM 去噪步仅耗约 $5\text{–}6\text{ ms}$，总计 **14 ms**（提速 **$292 / 14 \approx 20.86\times$**，单步推理频率超 $70\text{ Hz}$），且一次直接吐出一整段平滑连续动作块。
2. **一维动作的 DDIM 跳步手算**：跟踪机械臂末端 $z$ 轴下压位移维度。设当前噪声步 $k = 50$（对应 $\sqrt{\bar{\alpha} _ {50}} = 0.6$，$\sqrt{1 - \bar{\alpha} _ {50}} = 0.8$），一步跳至 $k' = 25$（对应 $\sqrt{\bar{\alpha} _ {25}} = 0.8$，$\sqrt{1 - \bar{\alpha} _ {25}} = 0.6$）：
   - 假设当前带噪位移值 $a^{(50)} = 0.52\text{ m}$，扩散头根据视觉条件 $\mathbf{c} _ {t}$ 预测出的噪声分量 $\epsilon _ {\theta} = 0.60\text{ m}$；
   - 第一步反推干净目标估计值：$\hat{a}^{(0)} = (0.52 - 0.8 \times 0.60) / 0.6 = (0.52 - 0.48) / 0.6 = 0.04 / 0.6 \approx 0.0667\text{ m}$（即预测真实需要下压 $6.67\text{ cm}$）；
   - 第二步合成 $k' = 25$ 处状态：$a^{(25)} = 0.8 \times 0.0667 + 0.6 \times 0.60 = 0.0533 + 0.3600 = \mathbf{0.4133\text{ m}}$，噪声权重由 $0.8$ 平稳收敛至 $0.6$，再经数次跳步即精准落回 $0.0667\text{ m}$。

---

## 关键实验与消融

### 1. Franka 单臂真机 5 项精密与接触操作对比（论文 Table II）

在 7-DoF Franka Panda 单臂真机平台上，作者测试了 5 项涵盖柔性接触、姿态翻转与精细堆叠的多任务操作（`PlaceTennis` 抓网球入袋、`FlipMug` 翻转马克杯、`StackCubes` 叠方块、`CloseDrawer` 关抽屉、`OpenBox` 开盒盖），所有模型在相同演示集上微调：

| 模型 | 总参数量 | 可训练参数量 | PlaceTennis | FlipMug | StackCubes | CloseDrawer | OpenBox | 5 任务平均成功率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [Diffusion Policy](/papers/diffusion-policy/) | 111M | 111M | 16.7% | 30.0% | 3.3% | 73.3% | 53.3% | **35.3%** |
| `Multimodal Diffusion` | 230M | 230M | 23.3% | 13.3% | 6.7% | 36.7% | 10.0% | **18.0%** |
| [OpenVLA](/papers/openvla/)（含 OXE 预训练） | 7.2B | 195M | 83.3% | 51.7% | 40.0% | 85.0% | 81.7% | **68.3%** |
| **`TinyVLA-S`** | 422M | 101M | 8.3% | 6.7% | 6.7% | 60.0% | 35.0% | **23.3%** |
| **`TinyVLA-B`** | 740M | 138M | 76.7% | 76.7% | 71.7% | 81.7% | 80.0% | **77.4%** |
| **`TinyVLA-H`（本文主力）** | **1.3B** | **143M** | **90.0%** | **98.3%** | **98.3%** | **96.7%** | **86.7%** | **94.0%** |

这张真机主表同时验证了两个关键物理事实：
1. **连续扩散动作头对精密操作至关重要**：在需要高连续姿态精度的 `FlipMug`（翻杯）和 `StackCubes`（叠块）上，离散 256 分箱的 `OpenVLA` 分别只有 $51.7\%$ 与 $40.0\%$，而 `TinyVLA-H` 双双达到 **98.3%**，5 任务均值高出 **25.7 个百分点**。
2. **422M → 740M 存在陡峭的多模态语义相变**：`TinyVLA-S`（422M）在需要精细指令与物体绑定的前三项任务上几乎崩盘（仅 $6.7\%\text{–}8.3\%$，均值 $23.3\%$），而底座扩至 `TinyVLA-B`（740M）时成功率立刻跃升 **54.1 个百分点**至 **77.4%**，到 1.3B 达 **94.0%**。

### 2. Meta-World 50 任务仿真、双臂 UR5 与推理延迟对比（论文 Section IV）

- **[Meta-World](/papers/meta-world/) 50 任务多任务基准**：按 Easy / Medium / Hard / Very Hard 四级难度联合训练评测，`TinyVLA-H` 平均成功率较传统 [Diffusion Policy](/papers/diffusion-policy/) 高出约 **21.5 个百分点**，尤其在需要跨任务语义区分的 Hard 级别任务上取得了最高达 **6 倍**的成功率提升。
- **双臂 UR5 高维协同与分布外泛化**：在由两条 6-DoF UR5 机械臂组成的双臂系统（如 `PlaceTennisBag` 双手配合装袋、复杂桌面整理）以及视角偏移、背景杂物干扰、光照变化和未见指令改写评测中，`TinyVLA-H` 均保持显著领先于 `OpenVLA` 与纯扩散策略的鲁棒性。
- **单步推理延迟实测（NVIDIA A6000）**：

| 对比模型 | 输出机制 | 单次推理延迟 | 相对 OpenVLA-7B 加速比 |
| :--- | :--- | :---: | :---: |
| `OpenVLA-7B` | 7B 自回归逐 token 解码 | 约 292 ms | $1.0\times$ |
| `OpenVLA-1B` | 1B 自回归逐 token 解码 | 约 140 ms | $2.1\times$ |
| **`TinyVLA-H`（1.3B）** | **1 次 VLM 前向 + 并行扩散动作块** | **约 14 ms** | **约 $20.8\times$** |

---

## 失效边界与工程代价

1. **低于 500M 底座的语义与空间定位坍缩**：`TinyVLA-S`（422M）在真机多任务中仅得 23.3%（甚至不如无 VLM 的 111M Diffusion Policy 的 35.3%），证明过度缩小的 VLM 不仅带不来语言泛化，反而会向后端扩散头注入混乱的条件特征噪声；实际工程选型不宜把多模态底座压到 700M 以下。
2. **跳过机器人预训练牺牲了零样本跨本体泛化能力**：TinyVLA 的核心取舍是“省掉百万条机器人预训练以换取训练极简与高数据效率”，代价是模型在部署到一台新机械臂前**不具备开箱即用的零样本（Zero-Shot）控制能力**，必须在目标机器人上采集几十至上百条任务演示做 LoRA + 扩散头微调（不同于在 110 万条轨迹上预训练后能零样本测 [SimplerEnv](/papers/simpler-env/) 的 [SpatialVLA](/papers/spatialvla/)）。
3. **DDIM 极少步数与多峰分布采样的抖动权衡**：为了把总耗时压进 14 ms，DDIM 采样步数被压缩得很短。在同时存在多个对称可行解（如既可左手接也可右手接）的分岔状态附近，过少的去噪步数容易在相邻两次重规划之间产生轨迹模态跳变，工程上需要配合动作块时间加权平滑（Temporal Ensembling）抑制高频抖动。
4. **长时程复杂常识推理上限受限于 1.3B `Pythia`**：面对包含多重否定、空间计数或隐式物理因果（如“先拿走压在蓝色盒子上面的重物，再打开盒盖”）的复杂指令，1.3B 早期 `Pythia` 语言底座的推理深度明显不及 3B–7B 新一代底座（如基于 `Qwen2.5-VL-3B` 的 [EO-1](/papers/eo-1/)）。

---

## 技术谱系与导读关联

- **直接融合的两条上游脉络**：前端继承 [LLaVA](/papers/llava/) 式的轻量视觉语言对齐底座，后端直接引入 [Diffusion Policy](/papers/diffusion-policy/) 与 [ACT](/papers/act-aloha/) 的连续动作块（Action Chunking）去噪生成，率先在 1B 级规模验证了“VLM 单次提特征 + 独立连续动作专家”的高效解耦范式。
- **与同代及后续 VLA 的演进对照**：
  - **对比大模型动作专家路线**：[π0](/papers/pi0/)、[CogACT](/papers/cogact/) 与 [DexVLA](/papers/dexvla/) 同样采用“VLM 主干 + 扩散/流匹配动作专家”，但它们保留了 3B–7B 底座与海量跨本体机器人预训练以追求通用泛化上限；TinyVLA 则走“**零机器人预训练 + 1.3B 极速微调上真机**”的轻快工程路线。
  - **对比同赛道轻量化 VLA**：[RoboMamba](/papers/robomamba/) 靠换线性 SSM 主干 + 3.7M 单峰 MLP 头提速（缺多模态动作建模）；[SmolVLA](/papers/smolvla/) 则进一步沿着 TinyVLA 的思路升级为更现代的小型 VLM + 流匹配（Flow Matching）异步推理栈。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)** 与 **[Ch13: Diffusion Policy 连续动作生成](../guide/ch13-diffusion-policy.md)** 的交叉节点。

---

## 原文信息

- **论文标题**：TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation
- **作者**：Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, Yaxin Peng, Feifei Feng, Jian Tang（华东师范大学、美的集团 AI 研究院等）
- **发表期刊/会议**：IEEE Robotics and Automation Letters (RA-L) / CoRL Workshop, 2024
- **论文链接**：https://arxiv.org/abs/2409.12514

```bibtex
@article{wen2024tinyvla,
  title   = {TinyVLA: Towards Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation},
  author  = {Wen, Junjie and Zhu, Yichen and Li, Jinming and Zhu, Minjie and Wu, Kun and Xu, Zhiyuan and Liu, Ning and Cheng, Ran and Shen, Chaomin and Peng, Yaxin and Feng, Feifei and Tang, Jian},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2024},
  url     = {https://arxiv.org/abs/2409.12514}
}
```
