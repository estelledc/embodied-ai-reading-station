---
title: "RoboFlamingo"
slug: roboflamingo
topic: planning
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2311.01378"
venue: ICLR
year: 2024
era: classic
num: 82
generated_at: 2026-07-01
---

# RoboFlamingo: Vision-Language Foundation Models as Effective Robot Imitators

## 核心贡献（TL;DR）

针对从头训练或全量共训闭源机器人大模型（如 [RT-2](/papers/rt-2/)、[PaLM-E](/papers/palm-e/)）算力门槛极高、而静态开源 VLM 又缺乏跨帧连续动作记忆的难题，RoboFlamingo（ICLR 2024）提出了**“单步视觉-语言语义接地面（开源 OpenFlamingo）+ 显式帧间时序策略头（LSTM + MLP）”的解耦架构**。微调时**冻结绝大部分预训练视觉塔与 LLM 主干权重**，仅在 [CALVIN](/papers/calvin/) 基准**占比仅 1% 的语言标注模仿轨迹**上微调跨模态交叉注意力层与轻量策略头，便将长程连续 5 子任务链的平均完成长度（`Avg. Len`）从此前全量数据 SOTA（HULC）的 **3.06 大幅推高至 4.09**（在零样本未见新场景 `ABC → D` 上达 **2.48**，翻倍领先），并通过消融铁证揭示：**一旦去掉显式历史记忆头退化为无状态单帧 MLP，长程操作性能会断崖式崩塌。**

---

## 场景与核心痛点

在家庭或实验台长程连续操作场景（如 [CALVIN](/papers/calvin/) 基准：要求一台 7 自由度 Franka 机械臂根据自由自然语言指令，一口气连续完成“拉开抽屉 $\to$ 拿起蓝色积木 $\to$ 把积木放进抽屉 $\to$ 推上滑门 $\to$ 按亮绿灯”5 个子任务）中，策略网络必须同时搞定两件事：**看懂多样化的开放语言与陌生背景指代**，以及**在 30 Hz 连续闭环控制中记住过去几十步的运动状态**。

在 RoboFlamingo（2023 年 11 月）之前，社区的两类主流方案各卡在一头：

1. **纯机器人模仿学习基线（MCIL、HULC）语义泛化极弱**：这类模型在 CALVIN 全部 24 小时无标注玩耍数据 + 1% 语言数据上从头学视觉与语言对齐，没见过互联网规模的图文常识——一旦换到没见过的桌面纹理与新指令措辞（`ABC → D` 零样本泛化），长程任务链立刻崩溃（HULC 平均只能完成约 1 个子任务）。
2. **闭源端到端 VLA（[RT-2](/papers/rt-2/)）造价昂贵，而直接拿开源静态 VLM 接 MLP 会丧失时序马尔可夫性**：RT-2 把动作离散成词表 token 并连同海量网页图文一起微调百亿级 VLM，普通实验室既拿不到权重也烧不起算力；而如果直接拿开源的 **OpenFlamingo**（3B–9B）逐帧看当前画面输出动作，由于静态 VLM 预训练时只见过孤立的图像-文本对，单凭某一帧静止画面根本分不清机械臂此刻是“正伸向抽屉准备拉开”还是“刚关好抽屉正在撤回”。

RoboFlamingo 的核心设计思想是**职责解耦**：**让现成开源 OpenFlamingo 专心干它最擅长的“单步图文语义融合”，把“跨帧运动历史记忆与连续 7-DoF 动作回归”交给挂载在顶部的轻量显式 LSTM 策略头。**

---

## 方法拆解

### 1. 冻结主干的 OpenFlamingo 单步视觉-语言特征提取（§3.1–§3.2）

在每个控制时间步 $t \in \lbrace 1, \dots, T \rbrace$，机器人输入两路同步 RGB 观测——第三人称全局静态相机 $\mathbf{I} _{t}^{s} \in \mathbb{R}^{224 \times 224 \times 3}$ 与腕部夹爪特写相机 $\mathbf{I} _{t}^{g} \in \mathbb{R}^{224 \times 224 \times 3}$，以及当前子任务的自然语言指令词元序列 $L = (w _{1}, \dots, w _{M})$：

```
时间步 t 观测:  全局静态相机 I_t^s (224×224×3) + 腕部夹爪相机 I_t^g (224×224×3)
                              │
                              ▼
               [CLIP ViT-L/14 视觉编码器]  (❄ 全程冻结)
                              │ 多块视觉网格特征
                              ▼
               [Perceiver Resampler 重采样器] (🔥 可训练, 浓缩为固定 64 个视觉潜查询 token)
                              │ X̂_t^v ∈ R^(64 × d)
                              ▼
   语言指令 L ──► [MPT 语言主干 (1B / 3B / 7B): 自注意力与 FFN ❄ 全程冻结]
                 [层间插入 tanh 门控交叉注意力 Gated Cross-Attn 🔥 可训练]
                              │ 末层词元表征经 Max/Mean Pooling 聚合为单步语义向量
                              ▼
                     单步图文融合特征 z_t ∈ R^(d_LLM)
                              │
         ┌────────────────────┼────────────────────┐  沿时间轴 t-2, t-1, t 串入循环记忆
         ▼                    ▼                    ▼
   ... ──► [显式策略头 Policy Head: 多层 LSTM 🔥] ──► 隐状态 h_t ∈ R^(d_h)
                                                            │
                                          ┌─────────────────┴─────────────────┐
                                          ▼ MLP_pose                          ▼ σ(MLP_grip)
                            6-DoF 末端相对位姿增量 â_t^pose ∈ R^6     夹爪开合概率 â_t^grip ∈ (0,1)
                            [Δx, Δy, Δz, Δφ, Δθ, Δψ] (MSE 损失)       二元开/闭动作 (BCE 损失)
```

1. **双视角视觉重采样**：静态与夹爪图像通过**冻结的 ViT-L/14** 提取 patch 特征后，输入**可训练的 Perceiver Resampler**（用固定数量的潜查询向量与图像时空特征做交叉注意力），压缩成紧凑的视觉词元表征 $\hat{\mathbf{X}} _{t}^{v} \in \mathbb{R}^{K _{v} \times d}$（OpenFlamingo 标准配置 $K _{v} = 64$）。
2. **冻结自注意力 + 可训练门控交叉注意力融合**：语言指令嵌入 $\mathbf{Y} _{0}$ 进入预训练解码器（如 MPT-1B / RedPajama-3B / MPT-7B）。在每一组解码块中，**原有的语言自注意力层与 FFN 权重全部冻结**以完整锁住预训练语言常识，仅放开层间插入的 **`tanh` 门控交叉注意力层（Gated Cross-Attention）** 更新参数：
   $$\hat{\mathbf{Y}} _{\ell} = \mathbf{Y} _{\ell - 1} + \tanh(\alpha _{\ell}) \cdot \text{CrossAttn}\big(\mathbf{Y} _{\ell - 1},\; \hat{\mathbf{X}} _{t}^{v}\big), \qquad \mathbf{Y} _{\ell} = \hat{\mathbf{Y}} _{\ell} + \tanh(\beta _{\ell}) \cdot \text{FFN} _{\text{xattn}}(\hat{\mathbf{Y}} _{\ell}) + \text{SelfAttnBlock} _{\text{frozen}}(\hat{\mathbf{Y}} _{\ell})$$
   取最后一层输出序列经特征池化（Feature Pooling），得到浓缩了“当前画面几何 + 当前语言目标”的单步向量 $\mathbf{z} _{t} \in \mathbb{R}^{d _{\text{LLM}}}$。

### 2. 显式帧间 LSTM + MLP 策略头与连续动作回归损失公式（§3.2–§3.3）

拿到单步融合特征序列 $(\mathbf{z} _{1}, \mathbf{z} _{2}, \dots, \mathbf{z} _{t})$ 后，RoboFlamingo 在顶部接入显式时序策略头（论文对比了四种结构变体，默认定型为 **LSTM + MLP**）：

1. **帧间状态记忆递推与 7-DoF 动作解码**：利用循环神经网络隐状态 $(\mathbf{h} _{t}, \mathbf{c} _{t})$ 聚合从当前子任务起点 $t=1$ 至当前帧 $t$ 的历史运动轨迹（每当切换到下一条新子任务语言指令时重置初始隐状态 $\mathbf{h} _{0} = \mathbf{0}, \mathbf{c} _{0} = \mathbf{0}$），再由两路轻量 MLP 分别回归 **6 自由度末端执行器相对位姿增量** $\hat{\mathbf{a}} _{t}^{\text{pose}} = [\Delta x, \Delta y, \Delta z, \Delta \phi, \Delta \theta, \Delta \psi]^{\top} \in \mathbb{R}^{6}$ 与 **1 自由度二元夹爪开合概率** $\hat{a} _{t}^{\text{grip}} \in (0, 1)$：
   $$\mathbf{h} _{t}, \mathbf{c} _{t} = \text{LSTM}\big(\mathbf{z} _{t},\; (\mathbf{h} _{t-1}, \mathbf{c} _{t-1})\big)$$
   $$\hat{\mathbf{a}} _{t}^{\text{pose}} = \text{MLP} _{\text{pose}}(\mathbf{h} _{t}) \in \mathbb{R}^{6}, \qquad \hat{a} _{t}^{\text{grip}} = \sigma\big(\text{MLP} _{\text{grip}}(\mathbf{h} _{t})\big) \in (0, 1)$$
2. **行为克隆复合模仿损失函数**：给定专家演示轨迹的真实末端增量 $\mathbf{a} _{t}^{\text{pose}} \in \mathbb{R}^{6}$ 与二值夹爪状态 $a _{t}^{\text{grip}} \in \lbrace 0, 1 \rbrace$，联合最小化连续位姿的**均方误差（MSE）**与离散夹爪动作的**二元交叉熵（BCE，配权重系数 $\lambda _{\text{grip}}$）**：
   $$\mathcal{L} _{\text{policy}} = \sum _{t=1}^{T} \Big( \lVert \hat{\mathbf{a}} _{t}^{\text{pose}} - \mathbf{a} _{t}^{\text{pose}} \rVert _{2}^{2} + \lambda _{\text{grip}} \, \text{BCE}\big(\hat{a} _{t}^{\text{grip}},\, a _{t}^{\text{grip}}\big) \Big)$$
   $$\text{其中 } \text{BCE}(\hat{p}, y) = -\big[ y \log \hat{p} + (1 - y)\log(1 - \hat{p}) \big]$$

- **最小算例（微调参数开销与开环推理加速账本）**：
  - 以主力型号 `OpenFlamingo-3B`（ViT-L/14 约 0.3B + MPT-1B 语言主干约 1.3B + 交叉注意力与 Perceiver 约 1.0B）为例：冻结 ViT 与 MPT 主干后，仅微调 Perceiver、门控交叉注意力与顶部几千万参数的 LSTM+MLP 头，单机多卡即可在 **CALVIN 仅占总数据 1% 的约 2 万条语言标注短轨迹** 上快速收敛（**完全不需要动用另外 99% 的 24 小时无标注玩耍轨迹**！）。
  - **开环动作块推理（Open-Loop Control）**：由于“重型 VLM 提特征”与“轻量 LSTM 出动作”解耦，推理时可每隔 $K$ 个控制步才调用一次 OpenFlamingo，或者一次性预测未来 $K$ 步动作序列连续下发——将重型 VLM 的前向调用频率降低 $K$ 倍，使十亿级 VLM 策略在算力受限的低配 GPU 平台上也能跑通实时控制循环。

---

## 关键实验与消融

全部主实验在 **[CALVIN](/papers/calvin/) 长程多任务语言控制基准（LH-MTLC，1000 条每条由 5 个连续子任务组成的测试链）** 上严格评测，核心综合指标为连续成功完成的子任务期望长度 **`Avg. Len`**（满分 5.00，等于第 1 至第 5 步连续成功率之和：$\text{Avg. Len} = \sum _{k=1}^{5} \text{SR} _{k}$）。

### 1. CALVIN 主表对比：仅用 1% 语言标注数据碾压全量数据 SOTA（原文 Table 1）

| 方法 | 训练环境 $\to$ 测试环境 | 使用训练数据范围 | 第 1 步 (%) | 第 2 步 (%) | 第 3 步 (%) | 第 4 步 (%) | 第 5 步 (%) | **`Avg. Len` (满分 5.0)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MCIL（CALVIN 原论文基线） | `ABCD → D` | 100% Full (玩耍+语言) | 30.4 | 1.3 | 0.17 | 0.09 | 0.08 | 0.31 |
| HULC（此前模仿学习 SOTA） | `ABCD → D` | 100% Full (玩耍+语言) | 82.7 | 64.9 | 50.4 | 38.5 | 28.3 | **3.06** |
| HULC（同条件仅语言数据） | `ABCD → D` | **仅 1% Lang** | 78.9 | 58.3 | 41.2 | 29.1 | 19.8 | ~2.27 |
| RT-1（复现对比） | `ABCD → D` | **仅 1% Lang** | 84.4 | 61.7 | 43.8 | 32.3 | 22.7 | **2.45** |
| **RoboFlamingo（本文, LSTM）** | **`ABCD → D`** | **仅 1% Lang** | **96.4** | **89.6** | **82.4** | **74.0** | **66.2** | **4.09 (+1.03 vs Full HULC)** |
| HULC（零样本新环境泛化） | `ABC → D` | 100% Full | 41.8 | 16.5 | 5.7 | 1.9 | 0.5 | ~0.67 (改进版 ~1.1) |
| RT-1（零样本新环境泛化） | `ABC → D` | **仅 1% Lang** | 53.3 | 22.2 | 9.4 | 3.8 | 1.3 | 0.90 |
| **RoboFlamingo（零样本新场景）** | **`ABC → D`** | **仅 1% Lang** | **82.4** | **61.9** | **46.6** | **33.1** | **23.5** | **2.48 (>2× 翻倍提升!)** |
| **RoboFlamingo（单环境少样本）** | **`D → D`** | **仅 1% Lang** | — | — | — | — | — | **显著领先同设 HULC (Lang) 与 RT-1** |

- **算术核验与数据效率震撼力**：
  - 在 `ABCD → D` 标准赛道上，核验连续 5 步成功率之和：$0.964 + 0.896 + 0.824 + 0.740 + 0.662 = \mathbf{4.086 \approx 4.09}$！即使做到连续第 5 个子任务，RoboFlamingo 依然保持 **66.2%** 的高成功率（而原版 MCIL 仅 0.08%、全量数据 HULC 仅 28.3%），且**只用了那 1% 带语言标签的轨迹，省去了 99% 无标签数据的昂贵预训练**。
  - 在训练从未见过环境 D 桌面颜色、木纹与灯光布局的 **`ABC → D` 零样本视觉泛化**赛道上，`Avg. Len` 从 RT-1 的 0.90 和 HULC 的 ~1.0 直接拉升至 **2.48**（第 1 步高达 82.4%），实打实吃到了 OpenFlamingo 在亿级互联网图文上见多识广的视觉鲁棒性红利。

### 2. 四种策略头消融：为什么去掉历史记忆会断崖暴跌？（原文 §4.3 / Figure 3）

作者固定同一套 OpenFlamingo 骨干，严格对比了四种动作解码头在 CALVIN 上的表现：

| 策略头变体 | 时序历史建模机制 | 相对性能表现与底层物理归因 |
| :--- | :--- | :--- |
| **`MLP w/o hist`（无历史单帧 MLP）** | 仅将当前单步特征 $\mathbf{z} _{t}$ 直接映射为动作 $\hat{\mathbf{a}} _{t}$ | **断崖式暴跌垫底（长程链几乎全面崩溃）**：缺乏速度、加速度与前期阶段记忆，遇到非马尔可夫遮挡或往复动作（如推/拉同一扇滑门）直接原地卡死震荡 |
| **`MLP w/ hist`（视觉端塞历史帧）** | 把过去若干帧图片加位置编码直接喂进 OpenFlamingo 视觉塔 | **虽优于无历史 MLP，但仍远逊于 LSTM / GPT**：因为 OpenFlamingo 预训练只见过静态独立图文对，其冻结的骨干与 Perceiver **无法捕捉相邻控制帧之间毫米级的细微运动位移差分** |
| **`GPT`（因果 Transformer 策略头）** | 在 $\mathbf{z} _{1:t}$ 序列上跑小型因果自注意力解码器预测动作 | **第一梯队高分（与 LSTM 持平）**：显式在动作特征层建模帧间演变，但长窗口下计算开销略重 |
| **`LSTM`（循环记忆策略头，默认）** | 用循环隐状态 $\mathbf{h} _{t}$ 递推累积 $\mathbf{z} _{1:t}$ 后接 MLP 输出 | **最高分（`Avg. Len = 4.09`）且推理最轻量**：每步仅需 $O(1)$ 状态更新，无需维护历史帧窗口缓存 |

- 此外，作者对比不同规模与不同 VLM 预训练检查点还发现：**在视觉问答（VQAv2）上零样本分数更高的 OpenFlamingo 底座（如经过高质量图文共训的 MPT-3B/4B/9B 变体），微调后的机器人操作成功率也水涨船高**；而在未见同义改写指令（Unseen Language Instructions）评测中，RoboFlamingo 同样凭借冻结的预训练 LLM 保持了极低的性能衰减。

---

## 失效边界与工程代价

1. **单峰确定性 MSE 回归在多模态轨迹分布下的“动作平均”顽疾**：RoboFlamingo 的 `LSTM + MLP` 头本质是确定性单峰均方误差（L2/MSE）回归。当桌面上一个障碍物既可以从左侧绕过、也可以从右侧绕过（演示数据中左右各占一半）时，最小化 MSE 会逼迫网络输出左右两边的算术平均值——**笔直撞向中间的障碍物**！这也是后续机器人策略纷纷将顶部确定性 MLP 替换为**扩散动作头（[Ch13: Diffusion Policy](../guide/ch13-diffusion-policy.md)、Octo、$\pi _{0}$）**的核心动因。
2. **开环动作块执行对中途突发扰动失明**：为了在低算力平台上降频运行大 VLM 而开启多步开环控制时，在开环窗口的 $K$ 步之内机器人不再重跑视觉语言融合——如果此时目标积木被外力碰偏或从夹爪滑落，开环序列无法在毫秒内纠偏。
3. **子任务切换依赖外部重置信号与纯仿真验证局限**：在 5 子任务连续测试中，LSTM 隐状态 $(\mathbf{h} _{t}, \mathbf{c} _{t})$ 需要在上一个子任务完成、下一条语言指令下达的边界处显式清零重置，否则上一段轨迹残留的循环记忆会干扰新指令的起始动作；而在真实世界中并没有仿真器提供先知的“子任务完成触发器”（需像 [PaLM-E](/papers/palm-e/) 那样额外训练完成度/失败检测器）。同时全文实验集中于 PyBullet 仿真器下的 CALVIN 固定桌面，未覆盖真机柔性接触力控与剧烈光照深度噪声。
4. **受限于早期 OpenFlamingo 底座的 64-Token Perceiver 瓶颈**：OpenFlamingo 前端使用 Perceiver Resampler 将单张 $224 \times 224$ 画面压成 64 个全局潜 token——正如后来 [OpenVLA](/papers/openvla/) 所证实的，随着算力与工程优化推进，改用保留二维局部网格的 LLaVA 式双塔特征（SigLIP + DINOv2）能进一步提升真机精细空间定位上限。

---

## 技术谱系与导读关联

- **教程主线位置**：横跨 **[Ch10: 高层规划](../guide/ch10-planning.md)**、**[Ch11: RT-1 与 RT-2](../guide/ch11-rt1-rt2.md)** 与 **[Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md)**（并紧密关联 **[Ch14: 模仿学习](../guide/ch14-imitation-learning.md)** 与 **[Ch21: 数据集与基准](../guide/ch21-datasets.md)** 中的 [CALVIN](/papers/calvin/)）。它是开源界最早证明“**无需百亿闭源算力、仅靠微调现成开源 VLM + 轻量时序头就能在标准长程操作基准上大幅击败传统模仿学习**”的开山代表作。
- **三大“VLM 变机器人 VLA”架构路线横向对照**：
  1. **语言子目标分层派（[PaLM-E](/papers/palm-e/)）**：VLM（1 Hz）只输出自然语言步骤文本，交给底层 [RT-1](/papers/rt-1/)（5 Hz）动电机——逻辑解耦清晰，但受限于底层固定技能词典；
  2. **离散动作词元统一派（[RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）**：把 7-DoF 连续动作切成 256 个离散区间塞进 LLM 词表自回归生成——架构最统一，但每步都要完整自回归解码多个 token，控制频率低（3–5 Hz，后由 [OpenVLA-OFT](/papers/openvla-oft/) 并行连续回归提速）；
  3. **单步 VLM 表征 + 显式连续策略头解耦派（本篇 RoboFlamingo）**：VLM（[Flamingo](/papers/flamingo/) 系）只提稠密语义特征 $\mathbf{z} _{t}$，由顶部专用时序头（本文为 `LSTM + MLP`，后续演进为 Diffusion / Flow-Matching 动作专家）直接回归连续高频动作——兼顾预训练语义泛化与低成本实时控制，成为当今双系统快慢结合 VLA 的重要雏形。

---

## 原文信息

- **论文标题**：Vision-Language Foundation Models as Effective Robot Imitators
- **作者**：Xinghang Li, Minghuan Liu, Hanbo Zhang, Cunjun Yu, Jie Xu, Hongtao Wu, Chilam Cheang, Ya Jing, Weinan Zhang, Huaping Liu, Hang Li, Tao Kong（ByteDance Research、清华大学、上海交通大学、新加坡国立大学）
- **发表会议**：ICLR 2024
- **论文与代码**：[arXiv:2311.01378](https://arxiv.org/abs/2311.01378) ｜ [项目主页](https://roboflamingo.github.io) ｜ [GitHub](https://github.com/RoboFlamingo/RoboFlamingo)

```bibtex
@inproceedings{li2024roboflamingo,
  title     = {Vision-Language Foundation Models as Effective Robot Imitators},
  author    = {Li, Xinghang and Liu, Minghuan and Zhang, Hanbo and Yu, Cunjun and Xu, Jie and Wu, Hongtao and Cheang, Chilam and Jing, Ya and Zhang, Weinan and Liu, Huaping and Li, Hang and Kong, Tao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024}
}
```
