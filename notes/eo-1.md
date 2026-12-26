---
title: "EO-1: Interleaved Vision-Text-Action Pretraining for General Robot Control"
slug: eo-1
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2508.21112"
venue: arXiv
year: 2025
era: frontier
num: 162
generated_at: 2026-07-14
---

# EO-1：在同一 3B 主干内融合交错图文动作序列自回归与连续流匹配的统一具身基座

## 一句话总结（TL;DR）

针对以往 VLA 将“静态图文问答”与“纯动作轨迹”拆成两条孤立样本流分别训练、导致高层具身推理与底层连续动作闭环脱节的核心痛点，本文推出开源统一具身基座体系 **EO-Robotics**：基于 `Qwen2.5-VL-3B` 构建零独立重型动作专家网络的单一 Decoder-Only 主干 **`EO-1`（3B）**，在超过 150 万条按真实物理时间线交错编排的 **`EO-Data1.5M`** 数据集上，对文本 token 施加自回归交叉熵损失、对连续动作块同时施加**直整流匹配（Rectified Flow Matching）**去噪损失。`EO-1` 在 [LIBERO](/papers/libero/) 上取得 **98.2%** 总成功率（较纯离散自回归版 `EO-1-fast` 跃升 **+10.2 个百分点**），在 `RoboVQA`（BLEU-4 **58.5** vs `GPT-4o` **47.2**）、[SimplerEnv](/papers/simpler-env/) 及多平台真机评测（平均完成率 **86.0%** vs `GR00T-N1.5` **71.0%**、[π0](/papers/pi0/) **68.0%**）上全面领先。

- **按物理交互因果时间线交错预训练（Interleaved Pretraining）**：将机器人操作回合组织为“观察画面 $\to$ 空间/状态/子任务推理文本 $\to$ 本体状态 $\to$ 连续动作块 $\to$ 动作后新画面 $\to$ 状态核验与下一步规划”的单一时间序列，让模型真正学会“推理指导动作、动作改变世界后再修正下一轮推理”。
- **单主干双头混合目标无缝协同**：不额外外挂参数割裂的独立扩散大图，而是在同一个 3B Transformer 共享注意力流内同时完成离散语言自回归生成与连续动作流匹配速度场回归，兼得开放世界推理深度与高频精细控制平滑度。
- **证伪“盲目混入通用对话指令有益论”**：论文通过严格数据消融揭示，混入脱离物理状态的通用纯语言指令微调数据反而削弱机器人物理接地，只有与视觉状态变化和动作时序严密锚定的交错具身问答（`EO-Data1.5M`）才能同步拉升推理（`EO-Bench`）与操作成功率。

---

## 场景与核心痛点

当机器人从“桌面单步抓水杯”走向“按顺序制作三明治、整理杂乱抽屉并在抓滑后自主重抓”等长时程开放场景任务时，现有 VLA 架构与预训练数据范式暴露出三处结构性裂痕（论文 Section 1 & Section 2）：

1. **分立式 Co-Training 割裂了“状态推理 $\leftrightarrow$ 物理行动”的时间因果链**：为了防止机器人数据冲掉 VLM 的视觉常识，[RT-2](/papers/rt-2/)、[π0.5](/papers/pi05/) 等工作采用协同训练（Co-Training），但它们的训练批次往往是**并列分离**的——一条样本只做 `[图 + 问题 -> 文字回答]`，另一条样本只做 `[图 + 总指令 -> 动作]`。因为同一条序列里从来没有出现过“先推理当前面包在哪 $\to$ 执行放火腿动作 $\to$ 看到火腿放歪了 $\to$ 调整下一步动作”的跨模态时序闭环，模型很容易分裂成“问答时头头是道、动手时盲目反射”的两张皮。
2. **离散动作自回归与外挂独立动作专家的两难困境**：一派如 [OpenVLA](/papers/openvla/)、[π0-FAST](/papers/pi0-fast/) 把动作硬切成离散 token 走纯自回归解码，虽能与文本无缝拼成一串，但量化误差导致精细操作掉点严重（论文同底座纯离散版 `EO-1-fast` 在 LIBERO 上比流匹配版低整整 $10.2\%$）；另一派如 [CogACT](/papers/cogact/)、`GR00T-N1` 在 VLM 之外单独外挂庞大的扩散/流匹配动作专家网络，又引入了主干与专家之间的特征瓶颈，难以在多轮交错序列中双向共享深层因果上下文。
3. **通用 VQA 评测完全测不出具身物理状态盲区**：主流多模态基准主要考静态常识与 OCR，哪怕 `GPT-4o` 在普通看图说话上遥遥领先，面对机器人第一视角下的“夹爪此刻是否已卡入把手槽位”“抽屉拉到这个位置能不能放进苹果”“多视角相机里哪两个点对应同一物体边缘”等具身空间-状态判断时依然频频答错。

---

## 方法拆解

### 1. 交错序列格式与单主干双头张量链路（论文 Section 2 & Section 3）

`EO-1` 直接以原生支持动态图像分辨率与多维旋转位置编码（M-RoPE）的 **`Qwen2.5-VL-3B-Instruct`**（约 3B 参数，隐藏层维度 $d = 2048$）为唯一共享主干，不增设任何独立的重型 Action Expert Transformer，仅添置极轻量的本体/带噪动作线性-MLP 编码器与流速度场输出头。

为在同一条因果注意力序列中无歧义地混排五种模态，论文引入成对的模态边界特殊标记（Boundary Tokens）：
- `[BOI] ... [EOI]`：包裹单帧图像或多帧视频片段经动态分辨率 ViT 编码后的视觉 token 序列；
- 自然语言与具身推理文本 token：包含用户总任务指令、空间定位可供性点选（Affordance Pointing）、中间子任务规划与动作执行后的状态核验问答；
- `[BOR] ... [EOR]`：包裹当前时刻机械臂本体感受状态 $\mathbf{s} _ {t} \in \mathbb{R}^{d _ {s}}$ 经轻量 `State MLP` 映射得到的状态嵌入；
- `[BOA] ... [EOA]`：包裹长度为 $H$ 的带噪连续动作块 $\mathbf{x} _ {\tau} \in \mathbb{R}^{H \times d _ {a}}$ 与流时间步 $\tau \in [0, 1]$ 经 `Action-Time MLP` 映射得到的 $H$ 个动作查询向量。

各组件在单条交错序列上的端到端张量流如下：

```text
【按真实交互时间轴排列的单条交错序列 Z (共享同一 3B Qwen2.5-VL 因果 Transformer 主干)】

  [BOI] 观测画面 I_1 [EOI]  ──► "Q: 杯柄朝哪？下一步做什么？ A: 朝左，先移至左侧抓取点"  ──► [BOR] 本体状态 s_1 [EOR]
           │                                       │                                                │
    动态 ViT 视觉嵌入                      标准子词 Embedding                               State-MLP 投影 (R^{d_s}→R^{2048})
           │                                       │                                                │
           └───────────────────────────────────────┼────────────────────────────────────────────────┼──────┐
                                                   ▼                                                │      │
  [BOA] 带噪动作块 x_{1,τ} ∈ R^{H × d_a} + 流时间 τ ∈ [0,1] [EOA] ──► Action-MLP (R^{H × 2048}) ◄───┘      │
           │                                                                                               │
           └──► 拼入后续时刻: [BOI] 动作后新画面 I_2 [EOI] ──► "状态核验: 已抓稳杯柄，准备抬升" ──► [BOA] x_{2,τ} [EOA] ...
                                                   │
                                                   ▼
                      ┌─────────────────────────────────────────────────────────┐
                      │       共享 Qwen2.5-VL-3B Decoder-Only Transformer       │
                      │    文本段与图像段因果自注意力 + 动作块段条件注意力掩码     │
                      └────────────────────────────┬────────────────────────────┘
                                                   │ 输出统一上下文隐状态 H ∈ R^{L_seq × 2048}
                     ┌─────────────────────────────┴─────────────────────────────┐
                     ▼ [作用于所有推理/问答文本位置 i ∈ I_txt]                    ▼ [作用于所有动作块位置 m ∈ I_act]
            LM Head (词表线性分类层)                                     Flow Head (轻量 MLP 速度场解码器)
         ──► 自回归预测下一文本 Token y_i (L_AR)                      ──► 回归直整流速度向量场 v_θ(x_τ, τ, c) ∈ R^{H × d_a} (L_FM)
```

配合该统一主干，论文构建了核心数据资产 **`EO-Data1.5M`**（超过 **150 万条**交错具身理解与控制样本、约 **1.0B tokens**，并置于总计 **260.6M 样本 / 135.4B tokens** 的多模态+机器人联合预训练语料池中）：通过 VLM 自动生成结合人工严格质检，在真实机器人操作视频轨迹的物理时间节点上织入物理常识、空间三维关系、物体框/可供性点选、多视角对应与子任务分解问答，设计了三种灵活交错模板使推理 QA 与前后动作块产生直接注意力耦合。

### 2. 核心数学机制：交错序列上的自回归与直整流匹配联合优化

#### （1）连续动作块的直整流匹配（Rectified Flow Matching，论文 Section 3.2）

不同于 [TinyVLA](/papers/tinyvla/) 采用曲线噪声调度的离散步 DDPM，EO-1 与 [π0](/papers/pi0/) 一脉相承，采用路径最直、推理积分步数更少的**直整流匹配（Rectified Flow）**生成长度为 $H$、单步自由度为 $d _ {a}$ 的连续动作块。

记专家演示在当前时间节点的干净真值动作块为 $\mathbf{x} _ {1} = \mathbf{A} _ {t} \in \mathbb{R}^{H \times d _ {a}}$，从标准高斯先验采样的纯噪声动作块为 $\mathbf{x} _ {0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$。在连续流时间 $\tau \in [0, 1]$ 上定义从噪声直达真值的线性插值路径 $\mathbf{x} _ {\tau}$：

$$\mathbf{x} _ {\tau} = (1 - \tau) \, \mathbf{x} _ {0} + \tau \, \mathbf{x} _ {1}$$

沿着这条直线轨迹对流时间 $\tau$ 求导，目标常值速度向量场（Target Velocity Field）直接等于终点真值减起点噪声：

$$\mathbf{v} _ {\text{target}} = \frac{\mathrm{d}\mathbf{x} _ {\tau}}{\mathrm{d}\tau} = \mathbf{x} _ {1} - \mathbf{x} _ {0} \in \mathbb{R}^{H \times d _ {a}}$$

#### （2）单条交错序列的混合训练目标与推理前缀 KV 缓存复用（论文 Section 3.3）

对于一条包含多个观测、多段具身推理文本与多段动作块的交错序列 $\mathbf{Z}$，设序列中所有待预测推理/回答文本 token 的下标集合为 $\mathcal{I} _ {\text{txt}}$，所有插入的动作块片段集合为 $\mathcal{I} _ {\text{act}}$。模型在一次前向传播中同时计算两项损失并加权求和：

$$\mathcal{L} _ {\text{AR}}(\theta) = - \frac{1}{|\mathcal{I} _ {\text{txt}}|} \sum _ {i \in \mathcal{I} _ {\text{txt}}} \log P _ {\theta}\!\left(y _ {i} \;\middle|\; \mathbf{z} _ {< i}\right)$$

$$\mathcal{L} _ {\text{FM}}(\theta) = \mathbb{E} _ {\tau \sim \mathcal{U}(0, 1), \, \mathbf{x} _ {0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \frac{1}{|\mathcal{I} _ {\text{act}}|} \sum _ {m \in \mathcal{I} _ {\text{act}}} \left\lVert \mathbf{v} _ {\theta}\!\left(\mathbf{x} _ {m, \tau}, \, \tau, \, \mathbf{z} _ {< m}\right) - \left(\mathbf{x} _ {m, 1} - \mathbf{x} _ {m, 0}\right) \right\rVert _ {2}^{2} \right]$$

$$\mathcal{L} _ {\text{EO-1}}(\theta) = \mathcal{L} _ {\text{AR}}(\theta) + \lambda \, \mathcal{L} _ {\text{FM}}(\theta)$$

其中 $\mathbf{z} _ {< m}$ 代表第 $m$ 个动作块之前的所有历史图像、先前已执行的动作结果以及**刚刚生成出来的中间文本推理 token**，权重超参 $\lambda > 0$ 平衡两类模态梯度量级。注意注意力掩码的关键设计：后续时刻的文本推理不能偷看前面时刻训练期注入的随机带噪动作中间态，而动作块内部 $H$ 个时间步之间则可双向协同去噪，同时因果关注前面全部视觉与文本推理前缀 $\mathbf{z} _ {< m}$。

**推理阶段的前缀 KV Cache 加速欧拉积分**：闭环控制时，先将当前画面（及按需生成的简短推理文本）与本体状态作为前缀跑一遍 3B 主干，把前缀 Key-Value 矩阵锁进 **KV Cache**；随后从 $\hat{\mathbf{x}} _ {0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，仅针对末尾 `[BOA]...[EOA]` 这 $H$ 个动作槽位执行 $S$ 步（步长 $\Delta \tau = 1 / S$）前向欧拉常微分方程（ODE）积分，即可在 $\tau = 1$ 处还原平滑连续动作块：

$$\hat{\mathbf{x}} _ {\tau + \Delta \tau} = \hat{\mathbf{x}} _ {\tau} + \Delta \tau \cdot \mathbf{v} _ {\theta}\!\left(\hat{\mathbf{x}} _ {\tau}, \, \tau, \, \text{KVCache}(\mathbf{z} _ {< m})\right), \qquad \tau = 0, \frac{1}{S}, \dots, \frac{S - 1}{S}$$

### 3. 最小手算算例：交错序列联合 Loss 计算与 2 步欧拉流匹配积分还原

跟踪一条极简交错片段：`[画面 I_1]` $\to$ 模型需自回归输出 2 个推理词 `"抓"`、`"把手"` $\to$ `[状态 s_1]` $\to$ 输出 $x$ 轴前伸连续位移真值 $x _ {1} = +0.08\text{ m}$（$+8\text{ cm}$）：

1. **训练单步联合损失手算**：
   - **文本段 $\mathcal{L} _ {\text{AR}}$**：假设 `LM Head` 在给定 `I_1` 下对 `"抓"` 赋予概率 $0.80$、对 `"把手"` 赋予概率 $0.90$，则交叉熵损失为：

$$\mathcal{L} _ {\text{AR}} = - \frac{1}{2}\left(\ln 0.80 + \ln 0.90\right) \approx - \frac{1}{2}\left(-0.2231 - 0.1054\right) = \mathbf{0.1643}$$

   - **动作段 $\mathcal{L} _ {\text{FM}}$**：随机采得流时间 $\tau = 0.5$，高斯初值噪声 $x _ {0} = -0.12\text{ m}$。先构造喂入 `[BOA]` 槽位的插值带噪输入：$x _ {0.5} = (1 - 0.5)\times(-0.12) + 0.5 \times 0.08 = -0.06 + 0.04 = \mathbf{-0.02\text{ m}}$；真实目标速度为 $v _ {\text{target}} = x _ {1} - x _ {0} = 0.08 - (-0.12) = \mathbf{+0.20\text{ m}}$。若 `Flow Head` 结合前面 `"抓把手"` 的上下文预测出速度 $v _ {\theta} = +0.18\text{ m}$，则流匹配均方误差为：

$$\mathcal{L} _ {\text{FM}} = (0.18 - 0.20)^{2} = \mathbf{0.0004}$$

   - 取 $\lambda = 1.0$（或按维度缩放后），总损失 $\mathcal{L} _ {\text{EO-1}} = 0.1643 + 0.0004 = \mathbf{0.1647}$，两股梯度汇合在同一组 3B Transformer 权重中同步更新。
2. **推理 2 步欧拉积分（$S = 2, \Delta \tau = 0.5$）手算还原**：
   - 前缀 `[I_1, "抓把手", s_1]` 计算一次并缓存 KV；采样初始噪声 $\hat{x} _ {0} = -0.12\text{ m}$；
   - **第 1 步（$\tau = 0 \to 0.5$）**：若学准的直线流场输出 $\mathbf{v} _ {\theta}(\hat{x} _ {0}, 0) = +0.20\text{ m}$，则 $\hat{x} _ {0.5} = -0.12 + 0.5 \times 0.20 = \mathbf{-0.02\text{ m}}$；
   - **第 2 步（$\tau = 0.5 \to 1.0$）**：在 $\hat{x} _ {0.5} = -0.02\text{ m}$ 处再次查询流场得 $\mathbf{v} _ {\theta}(\hat{x} _ {0.5}, 0.5) = +0.20\text{ m}$，推进得最终执行动作 $\hat{x} _ {1.0} = -0.02 + 0.5 \times 0.20 = \mathbf{+0.08\text{ m}}$，因路径为严格直线，仅 2 步积分即零误差命中 $+8\text{ cm}$ 目标！

---

## 关键实验与消融

作者同时在**具身视觉推理基准**（`EO-Bench`、`RoboVQA`、`ERQA`）与**仿真/多平台真机连续控制基准**上对 `EO-1`（3B）进行了全方位检验（论文 Table 2, Table 3, Table 4, Table 5）。

### 1. 具身空间与状态推理评测：3B 反超闭源旗舰（论文 Table 2）

论文专门构建了包含 **700 道多选视觉问答任务**的 **`EO-Bench`**，从物理常识（Physical Common Sense）、空间三维理解（Spatial Understanding）、任务状态估计（State Estimation）与长程任务推理（Task Reasoning）四个正交维度考核机器人的“具身眼睛与脑子”：

- 在经典真实机器人视频规划问答基准 **`RoboVQA`** 上，`EO-1`（3B）取得 **BLEU-4 = 58.5**，不仅大幅甩开同级 3B/7B 开源 VLM（以及早期 2.8B [RoboMamba](/papers/robomamba/) 的 42.8），更正面超越闭源旗舰大模型 **`GPT-4o`（47.2）** 达 **+11.3 分**；
- 在 `EO-Bench` 与 Google DeepMind 具身推理基准 `ERQA` 上，`EO-1` 同样在状态进展识别与空间可供性判断上显著优于未经交错动作数据锤炼的同底座 `Qwen2.5-VL-3B/7B`，证明**混入真实动作时间线反过来教会了 VLM 看懂物理状态变化**。

### 2. LIBERO、SimplerEnv 仿真与多平台真机操作全榜对比（论文 Table 3 & Table 4）

| 评测基准 / 平台 | 强力对比基线得分 | **`EO-1`（3B，混合流匹配版）** | 核心对照结论 |
| :--- | :--- | :---: | :--- |
| **[LIBERO](/papers/libero/) 四子集总均值** | `EO-1-fast`（同底座纯离散自回归）**88.0%**；超越 [OpenVLA-OFT](/papers/openvla-oft/)、[π0](/papers/pi0/)、`GR00T-N1` | **98.2%** | **同主干同数据下，加入流匹配比纯离散自回归暴涨 +10.2 个百分点**，逼近基准满分饱和线 |
| **[SimplerEnv](/papers/simpler-env/)（WidowX）** | [OpenVLA](/papers/openvla/) 16.7%、[TraceVLA](/papers/tracevla/) 27.7%、[SpatialVLA](/papers/spatialvla/) 42.7% | **72.7%** | 跨真实-仿真视觉鸿沟的精细抓取放置成功率大幅跃升 |
| **[SimplerEnv](/papers/simpler-env/)（Google Robot）** | `Visual Matching` / `Variant Aggregation` 双协议对比 [SpatialVLA](/papers/spatialvla/)（71.9% / 75.1% 微调）等 | **VM 76.5% / VA 63.0%** | 3B 单主干在高难度背景与纹理扰动下保持极强泛化 |
| **多平台真机长程与精细操作** | [π0-FAST](/papers/pi0-fast/) **43.0%**、[π0](/papers/pi0/) **68.0%**、`GR00T-N1.5` **71.0%** | **86.0%**（平均任务完成率） | 真机综合完成率领先 [π0](/papers/pi0/) **+18.0 个百分点**、领先 `GR00T-N1.5` **+15.0 个百分点** |

### 3. 核心消融实验结论（论文 Section 4.4）

1. **连续流匹配 vs 离散动作 Token（`EO-1` 98.2% vs `EO-1-fast` 88.0%）**：两者共享完全一致的 `Qwen2.5-VL-3B` 底座与 `EO-Data1.5M` 数据，唯一区别是 `EO-1-fast` 将动作量化为离散 token 用纯自回归解码，而 `EO-1` 使用 `Flow Head` 连续去噪。高达 **10.2 个百分点**的差距无可辩驳地坐实了连续流匹配对高频精细控制的关键价值。
2. **交错具身数据 vs 通用纯语言/图文指令数据**：消融显示，若将 `EO-Data1.5M` 中的时间交错具身问答替换为等量的通用互联网指令微调（Generic Instruction-Following）数据，虽然普通聊天指标好看，但机器人的物理空间接地与真机操作成功率**反而倒退下降**；只有把推理问答按时间顺序严密锚定在动作前后的真实状态变化上，推理与控制才会产生双向正增益。

---

## 失效边界与工程代价

1. **同步显式推理（Inline Text Reasoning）带来的实时控制停顿**：如果在真机闭环执行中要求模型在每个动作块前都先自回归吐出 30–50 个文本推理 token（如“先确认火腿已放平，现在移动至生菜上方……”），3B 模型逐词解码这串文字就会消耗数百毫秒甚至近 1 秒，导致机械臂在两个子动作之间出现肉眼可见的“思考发呆停顿”。因此高频动态场景下要么只在关键子任务切换节点触发文本推理，要么必须将系统拆成快慢双线程异步流水线（参见本站 [Fast-Slow VLA](/papers/fast-slow-vla/)）。
2. **3B 全主干参与多步流匹配 ODE 积分的算力开销**：与 [TinyVLA](/papers/tinyvla/)（外挂仅 100M 小扩散头）或 [π0](/papers/pi0/)（主干 3B PaliGemma + 独立缩小的 300M 动作专家）相比，`EO-1` 坚持“零独立动作专家、所有流匹配层完全跑在 3B 主干内部”。尽管前缀视觉和文本可以通过 KV Cache 缓存，但在做 $S$ 步（如 10 步）欧拉积分时，末尾那 $H$ 个带噪动作 token 仍需穿透全部 3B Transformer 层迭代 $S$ 次，单卡边缘推理吞吐负担明显重于轻量独立动作头方案。
3. **交错具身数据集 `EO-Data1.5M` 的高昂构建与质检门槛**：普通机器人数据集只需录下相机视频流和关节编码器读数即可入库；而要复刻 `EO-Data1.5M`，必须针对长轨迹中的关键物理转折帧生成空间框点、可供性坐标、失败/状态核验与子任务规划，并投入大模型清洗与人工核验剔除幻觉（一旦中间推理标注了错误的左右方位，会直接把动作头带偏）。
4. **能力范围仍局限于操作臂与视觉推理**：模型目前未整合三维移动底盘全身避障导航、高带宽触觉/力矩柔顺反馈以及多智能体/人机物理力交互安全机制。

---

## 技术谱系与导读关联

- **从“空间表征补丁”到“统一交错基座”的直接跃迁**：对比同团队前作 [SpatialVLA](/papers/spatialvla/)（4B PaliGemma2 + 离散自适应高斯网格，无交错文本推理），**EO-1** 完成了两项根本升级——输出端用**连续直整流匹配**彻底取代仍有量化台阶的三维离散动作网格，数据与训练端用**交错图文动作序列**打通了具身推理与闭环控制。
- **2025 前沿统一 VLA 架构光谱坐标**：
  - **外挂轻量/中型连续动作专家派**：[TinyVLA](/papers/tinyvla/)（1.3B + 100M 扩散头）、[CogACT](/papers/cogact/)、[π0](/papers/pi0/) / [π0.5](/papers/pi05/)（3B VLM + 300M Flow Expert，`GR00T-N1` 双系统架构）——推理轻快，但推理主干与动作网络物理分离；
  - **显式分层生成子任务派**：[LoHoVLA](/papers/lohovla/)——先用大模型显式生成子任务文本再调底层动作；
  - **单主干原生多模态交错 + 混合自回归/流匹配派**：**EO-1**——把视频、空间指物、推理草稿、本体状态与连续流匹配全部压进同一个 `Qwen2.5-VL-3B` 因果序列，代表了 VLA 向通用具身基座（Embodied Foundation Model）演进的重要收敛形态。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)**、**[Ch21: 具身数据集与基准全景](../guide/ch21-datasets.md)** 以及 **[Ch15: 具身世界模型与状态预测](../guide/ch15-world-models.md)**。

---

## 原文信息

- **论文标题**：EO-1: Interleaved Vision-Text-Action Pretraining for General Robot Control（项目亦称 *EO-1: An Open Unified Embodied Foundation Model for General Robot Control* / *EO-Robotics*）
- **作者**：Delin Qu, Haoming Song, Qizhi Chen, Zhaoqing Chen, Xianqiang Gao, Xinyi Ye, Qi Lv, Modi Shi 等（上海人工智能实验室、复旦大学、智元机器人 AgiBot 等）
- **发表年份**：arXiv Preprint, 2025（2025 年 8 月公开）
- **论文链接**：https://arxiv.org/abs/2508.21112
- **项目与开源生态**：EO-Robotics（含 `EO-1-3B` 权重、`EO-Data1.5M` 与 `EO-Bench`）

```bibtex
@article{qu2025eo1,
  title   = {EO-1: Interleaved Vision-Text-Action Pretraining for General Robot Control},
  author  = {Qu, Delin and Song, Haoming and Chen, Qizhi and Chen, Zhaoqing and Gao, Xianqiang and Ye, Xinyi and Lv, Qi and Shi, Modi and others},
  journal = {arXiv preprint arXiv:2508.21112},
  year    = {2025},
  url     = {https://arxiv.org/abs/2508.21112}
}
```
