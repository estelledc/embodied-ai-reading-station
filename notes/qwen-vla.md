---
title: "Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments"
slug: qwen-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2605.30280"
venue: arXiv
year: 2026
era: frontier
num: 163
generated_at: 2026-07-14
---

# Qwen-VLA：跨操作、导航与第一视角轨迹的统一流匹配具身基座

## 一句话总结（TL;DR）

Qwen 团队（arXiv:2605.30280，2026 年 5 月）针对机械臂操作、视觉语言导航（VLN）、人类第一视角运动与轨迹预测长期割裂为异构专用系统的痛点，在原生多模态基座 **Qwen3.5-4B** 上耦合并行 **DiT 条件流匹配（Flow-Matching）连续动作解码器**，推出统一具身基础模型 **Qwen-VLA**：
1. **文本本体协议 + 私有 Multi-MLP 共享潜空间**：不靠堆叠特定任务分支，而是通过结构化**本体感知提示词（Embodiment-Aware Prompt）**显式声明机器人形态、坐标系约定、控制频率 $f _ c$ 与预测时域 $H$，再用轻量私有 `Multi-MLP` 将不同自由度的原生动作投射进共享 DiT 潜空间，把操作动作块、导航路点与人手三维轨迹统一为同一连续序列生成问题（且默认剥离易引发跨域漂移的本体关节状态输入）。
2. **T2A 动作先验解压缩 + 异构混训 + 稀疏奖励 RL**：首创**文本到动作（Text-to-Action, T2A）**预训练先学“短指令解压缩为高维连续轨迹”的运动学先验，经跨模态联合持续预训练、指令微调（`Qwen-VLA-Instruct`）与稀疏二值奖励 RL 后训练，在 [LIBERO](/papers/libero/) 取得 **$97.9\\%$**、[SimplerEnv](/papers/simpler-env/) WidowX 取得 **$73.7\\%$**、RoboTwin Easy/Hard 取得 **$86.1\\% / 87.2\\%$**、VLN R2R OSR 取得 **$69.0\\%$**，并将真实双臂 ALOHA 分布外（OOD）泛化成功率从无预训练的 **$36.2\\%$ 拉升至 $76.9\\%$**。

---

## 场景与核心痛点

具身智能领域存在四类高频连续决策数据源：单/双臂桌面操作（输出 $7\text{D}/14\text{D}$ 末端位姿或关节增量）、室内移动导航（输出平面路点 $(x, y, \theta)$）、人类第一视角（Egocentric）操作视频（记录手腕 $6\text{D}$ 轨迹与手指关键点）以及通用轨迹预测。传统 VLA 路线在整合这四类数据时撞上三道硬墙：

1. **观测与动作接口碎片化阻断跨任务规模化**：[OpenVLA](/papers/openvla/) 等模型仅锁定单臂桌面操作；一旦混入移动底盘导航或人类手部视频，各数据源的控制维度 $d _ e$、物理单位（弧度 vs 米）、采样频率（$5\text{ Hz}$ 导航路点 vs $30\text{ Hz}\sim 50\text{ Hz}$ 双臂伺服）截然不同，共享单一线性输出头会产生严重的维度语义打架。
2. **自回归离散动作词元在长时域高维轨迹上的前缀脆弱性**：像 [RT-2](/papers/rt-2/) 那样把连续动作量化进 $256$ 个桶并按“从左到右”顺序逐个吐词元，对于双臂 $14$ 维、时域 $H = 16$ 步（共 $224$ 个标量）的动作块而言，不仅推理步数冗长，且早期维度的微小量化误差会沿因果掩码向后级联放大，破坏双臂协同的几何平滑性。
3. **跨本体关节状态（Proprioception）引发捷径过拟合与迁移脆弱**：许多 VLA 强依赖机器人当前关节角向量 $s _ t$ 作为输入条件，导致策略倾向于“死记历史关节外推惯性”而忽视视觉反馈（状态捷径效应），一旦跨平台部署或相机外参微移，闭环成功率便急剧跳水。

---

## 方法拆解

Qwen-VLA 将“多视角视觉理解 + 文本语义与本体协议解析”交给 **Qwen3.5-4B** 视觉语言主干，将“异构维度连续轨迹去噪生成”交给基于 Diffusion Transformer（**DiT**）的条件流匹配解码器：

```text
【异构多模态输入】
  多视角 RGB 图像/视频帧 I_t  +  自然语言任务指令 l
  + 结构化本体提示词 P_emb (声明平台类型 / 双臂配置 / 坐标系约定 / 控制频率 f_c / 预测步数 H)
  (注：默认不输入低维关节状态 s_t，强迫策略完全基于视觉闭环定位!)
          │
          ▼ [1. Qwen3.5-4B 原生多模态主干]
  视觉编码与图文联合注意力 ──► 提取融合语义、空间接地与本体协议的上下文特征 C_t ∈ R^{L_c × d_vlm}
          │
          ▼ [2. 私有 Multi-MLP 跨本体输入投影 + DiT 条件流匹配动作解码器]
  当前本体 e 的带噪动作/轨迹块 A_e^τ ∈ R^{H × d_e} (d_e 随单臂/双臂/导航路点/人手轨迹变化)
          ──► 本体专属编码器 ϕ_e^in (Multi-MLP) ──► 统一潜空间序列 Z^τ ∈ R^{H × d_h}
          ──► N 层 DiT Blocks (时间步 τ AdaLN 调制 + Cross-Attention 读取 C_t + 时序双向 Self-Attention)
          ──► 本体专属解码器 ϕ_e^out (Multi-MLP) ──► 预测速度场 v_θ(A_e^τ, τ | C_t) ∈ R^{H × d_e}
          │
          ▼ [3. 四阶段递进训练闭环]
  Stage 1: T2A 文本到动作先验预训练 (Beta 时间采样)
  Stage 2: 跨操作/导航/第一视角/VQA 联合持续预训练 (Log-Normal 时间采样)
  Stage 3: 下游平台 SFT (Qwen-VLA-Instruct) ──► Stage 4: SimplerEnv 稀疏二值成功奖励 RL 对齐
```

### 1. 本体感知提示协议与私有 Multi-MLP 潜空间对齐

为防止同一数值在不同身体上产生歧义，Qwen-VLA 在文本侧构造显式的 **Embodiment-Aware Prompt** $P _ {\text{emb}}$，用自然语言结构化写明当前受控体元数据（例如：`单/双臂平台名称`、`末端笛卡尔增量或关节角控制空间`、`控制频率 Hz` 与 `预测窗口长度 H`），使 Qwen3.5-4B 主干在提取条件上下文 $\mathbf{C} _ t$ 时提前对齐时间步距与物理尺度。

在动作张量侧，设第 $e$ 类本体（如 $7\text{D}$ Franka 单臂、$14\text{D}$ ALOHA 双臂、$3\text{D}$ 导航路点或人类手腕轨迹）在窗口 $H$ 内的连续目标块为 $\mathbf{A} _ e^1 \in \mathbb{R}^{H \times d _ e}$。论文系统对比了三种跨维度对齐方案：
- `Zero-Padding`（统一补零至最大维度 $d _ {\max}$）：无效零通道浪费注意力容量且引入伪梯度；
- `Concatenation`（按位拼接所有本体槽位）：新接入本体必须改动张量总宽度；
- **`Multi-MLP`（Qwen-VLA 最终采用）**：为每类动作格式配备极轻量的私有输入/输出多层感知机 $(\phi _ e^{\text{in}}, \phi _ e^{\text{out}})$，仅在进出口做 $d _ e \leftrightarrow d _ h$ 维度转换，中间全部 DiT 权重跨操作、导航与人手轨迹 $100\\%$ 共享：

$$\mathbf{Z} ^ {\tau} = \phi _ {e}^{\text{in}}\big(\mathbf{A} _ {e}^{\tau}\big) \in \mathbb{R}^{H \times d _ h}, \qquad \hat{\mathbf{v}} _ {e} = \phi _ {e}^{\text{out}}\Big(\text{DiT}\big(\mathbf{Z} ^ {\tau}, \tau, \mathbf{C} _ {t}\big)\Big) \in \mathbb{R}^{H \times d _ e}$$

此外，原文 Table 12 的关键消融揭示：**默认不喂入低维本体感受状态（Proprioceptive State）**，不仅彻底免除了跨机器人状态维度对齐的工程包袱，还能倒逼视觉主干从像素中精确推断夹爪与物体的相对位姿，显著增强跨场景鲁棒性。

### 2. 条件流匹配目标函数与 T2A（Text-to-Action）流时间分布调度

动作生成采用直线最优传输路径的**条件流匹配（Conditional Flow Matching, CFM）**。给定真值轨迹块 $\mathbf{A} _ e^1 \in \mathbb{R}^{H \times d _ e}$ 与高斯白噪声 $\mathbf{A} _ e^0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，在流时间 $\tau \in [0, 1]$ 处做线性插值：

$$\mathbf{A} _ {e}^{\tau} = \tau \cdot \mathbf{A} _ {e}^{1} + (1 - \tau) \cdot \mathbf{A} _ {e}^{0}$$

DiT 解码器在多模态上下文 $\mathbf{C} _ t = \text{Qwen3.5}\big(I _ t, \ell, P _ {\text{emb}}\big)$ 条件下直接回归恒定目标速度场 $(\mathbf{A} _ e^1 - \mathbf{A} _ e^0)$，按阶段特定的流时间采样分布 $p(\tau)$ 计算均方误差损失：

$$\mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {e, \tau \sim p(\tau), \mathbf{A} _ e^0, \mathbf{A} _ e^1} \Big\lVert \mathbf{v} _ {\theta}\big(\mathbf{A} _ {e}^{\tau}, \tau \mid \mathbf{C} _ {t}\big) - \big(\mathbf{A} _ {e}^{1} - \mathbf{A} _ {e}^{0}\big) \Big\rVert _ {2}^{2}$$

论文在此提出两项精细的训练机制设计：
1. **T2A（Text-to-Action）运动学解压缩预热**：几句话的自然语言指令是高度压缩的离散意图，而一段双臂轨迹包含上百个强时间耦合的连续浮点数。在接入复杂图像做全模态混训前，先用纯文本指令条件训练 DiT 解码器（T2A Pretraining），让 DiT 先掌握“语言动词 → 平滑多维运动流形”的解压缩先验，避免随机初始化的 DiT 反向冲垮预训练 VLM 的视觉特征。
2. **分阶段非均匀流时间采样 $p(\tau)$（Beta vs. Log-Normal）**：原文 Figure 6 针对不同阶段探索了流时间 $\tau$ 的采样偏置——在 **T2A 阶段采用 Beta 分布**重点打磨高噪区全局轨迹轮廓，而在 **持续预训练（CPT）与 SFT 阶段切换为 Log-Normal（对数正态）分布**将采样密度集中在中间过渡流时间段，使下游 SFT 成功率达到 **$71.09\\%$** 的峰值（显著优于全程均匀采样）。

### 3. 跨四类具身任务的张量对齐与欧拉积分最小算例

用一组具体数值把“单臂操作、双臂操作与室内导航如何在同一个 DiT 中并存并完成推理”算清楚：
- **异构维度统一进共享潜空间**：设 DiT 隐藏维度 $d _ h = 1024$，统一分块步数 $H = 16$。
  - 当输入为 **WidowX 单臂操作**（$f _ c = 5\text{ Hz}$，$d _ {\text{single}} = 7$：末端 $[\Delta x, \Delta y, \Delta z, \Delta r, \Delta p, \Delta y, g]$），原生动作块形状为 $[16, 7]$（共 $112$ 个连续量），私有编码器 $\phi _ {\text{single}}^{\text{in}} \in \mathbb{R}^{7 \times 1024}$ 将其映射为 $\mathbf{Z} ^ \tau \in \mathbb{R}^{16 \times 1024}$；
  - 当输入切换为 **ALOHA 双臂协同**（$f _ c = 25\text{ Hz}$，$d _ {\text{dual}} = 14$），原生块 $[16, 14]$（$224$ 个连续量）经 $\phi _ {\text{dual}}^{\text{in}} \in \mathbb{R}^{14 \times 1024}$ 同样变成 $\mathbf{Z} ^ \tau \in \mathbb{R}^{16 \times 1024}$；
  - 当输入切换为 **VLN-CE 连续导航**（预测未来平面路点序列 $(x, y, \cos\theta, \sin\theta)$，$d _ {\text{nav}} = 4$），原生块 $[16, 4]$ 经 $\phi _ {\text{nav}}^{\text{in}} \in \mathbb{R}^{4 \times 1024}$ 依然变成 $\mathbf{Z} ^ \tau \in \mathbb{R}^{16 \times 1024}$。
- **推理期主干一次前向 + DiT $K$ 步积分账本**：设推理采用 $K = 10$ 步显式欧拉积分（步长 $\Delta\tau = 0.1$）。在单个控制重规划周期内，体量达 $4\text{B}$ 的 Qwen3.5 主干只需对当前相机帧与提示词**执行 $1$ 次前向传播**缓存 $\mathbf{C} _ t$；随后仅轻量 DiT 解码器从 $\hat{\mathbf{A}} ^ 0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 循环迭代 $10$ 步：

$$\hat{\mathbf{A}} _ {e}^{\tau + 0.1} = \hat{\mathbf{A}} _ {e}^{\tau} + 0.1 \cdot \mathbf{v} _ {\theta}\big(\hat{\mathbf{A}} _ {e}^{\tau}, \tau \mid \mathbf{C} _ {t}\big), \qquad \tau \in \lbrace 0.0, 0.1, \dots, 0.9 \rbrace$$

若采用和它同规模（4B）的自回归离散动作 VLA 生成双臂 $224$ 个动作词元，必须串行跑满 **$224$ 次 4B 主干自回归解码**；而 Qwen-VLA 仅需 **$1$ 次 4B 主干 Prefill + $10$ 次轻量 DiT 并行去噪**，在彻底消除自回归前缀累积误差的同时把生成轮数压缩了 $20$ 倍以上。

### 4. 联合预训练数据配方与稀疏奖励 RL 后训练

- **跨源联合持续预训练（CPT）**：将真实机械臂操作轨迹、人类第一视角操作视频、物理仿真合成轨迹、连续视觉语言导航（VLN）、三维空间接地（Spatial Grounding）、自动驾驶场景问答、动作字幕与通用图文语料混合共训，在赋予模型物理运动能力的同时守住基础视觉语言智商。
- **针对性稀疏奖励 RL**：在 SFT 得到 `Qwen-VLA-Instruct` 后，并不盲目在所有离线静态榜单上硬跑 RL，而是专门在具备高保真闭环反馈的 [SimplerEnv](/papers/simpler-env/) 仿真器中采集**稀疏二值成功奖励（Sparse Binary Success Reward，$r \in \lbrace 0, 1 \rbrace$）**做在线策略对齐，针对性弥合行为克隆在接触边缘处的累积漂移。

---

## 关键实验与消融

论文横跨静态单/双臂仿真（[LIBERO](/papers/libero/)、[SimplerEnv](/papers/simpler-env/)、RoboTwin）、连续视觉语言导航（VLN-CE R2R / RxR）、动态物体操作（DOMINO）以及**真实双臂 ALOHA 分布外（OOD）评测**检验统一建模的实际增益。

### 1. 跨操作、导航与真机 OOD 全景成绩单（原文摘要与 Tables 6, 7, 9）

| 任务域与评测基准 | 核心评测设置 / 子集 | **Qwen-VLA-Instruct 表现** | 关键对照基线与增益解读 |
| --- | --- | :---: | --- |
| **单臂多任务仿真** | [LIBERO](/papers/libero/) 四套件平均成功率 | **$97.9\\%$** | 大幅超越 [OpenVLA](/papers/openvla/) ($76.5\\%$) 与 [$\pi_0$](/papers/pi0/) ($94.2\\%$) |
| **Sim2Real 视觉匹配仿真** | Simpler-WidowX 平均成功率 | **$73.7\\%$** | 验证小样本跨相机/光照/控制匹配鲁棒性 |
| **双臂协同仿真** | RoboTwin (Easy / Hard) | **$86.1\\% \ / \ 87.2\\%$** | Hard 难度反超 Easy，体现强抗干扰双臂时空协调 |
| **连续视觉语言导航** | VLN-CE R2R (OSR) / RxR (SR) | **$69.0\\% \ / \ 59.6\\%$** | 同一权重原生输出连续导航轨迹（Table 7） |
| **真机双臂 OOD 泛化** | 真实 ALOHA 跨未见物体/背景平均 SR | **$76.9\\%$** | **无大规模联合预训练对照仅为 $36.2\\%$（暴涨 $+40.7$ 个百分点，Table 6）** |
| **动态环境零样本操作** | DOMINO 动态操作基准 (Zero-Shot SR / MS) | **$26.6\\% \ / \ 39.5$** | 优于现有基线，同时暴露高速动态目标闭环仍是硬骨头（Table 9） |

### 2. 核心设计消融结论（Figure 6 & Table 12）

1. **异构预训练对真机 OOD 的决定性拉动（Table 6）**：在真实双臂 ALOHA 面对训练未见物体与干扰背景时，从零在下游微调的对照模型成功率仅 $36.2\\%$，而经历跨任务联合预训练的 Qwen-VLA 跃升至 **$76.9\\%$**（翻倍有余），直接证实第一视角人手视频、导航空间几何与异构操作数据之间存在强正迁移。
2. **T2A 先验与流时间采样分布协同（Figure 6）**：T2A 阶段使用 Beta 分布配合 CPT/SFT 阶段使用 Log-Normal 分布的组合拿到 **$71.09\\%$** SFT 成功率，证明语言到高维连续轨迹的分布热身能显著稳定后续多模态流匹配收敛。

---

## 失效边界与工程代价

1. **高速动态运动目标与在线重规划瓶颈（DOMINO 仅 $26.6\\%$）**：尽管静态与常规 OOD 桌面操作接近饱和（LIBERO $97.9\\%$），但在物体持续移动、要求毫秒级预测截击与中途纠错的 DOMINO 零样本基准上，成功率仍只有 **$26.6\\%$**。块状开环执行（Action Chunking）在面对环境突变时的响应滞后仍未根除。
2. **默认剔除本体感受状态（Proprioception）的双刃剑效应**：不输入关节角向量 $s _ t$ 虽然换来了极简跨本体迁移与抗状态过拟合（Table 12），但在**严重视觉遮挡**（如机械手伸入深箱体内部看不见末端）或**精细力控装配**（需感知关节阻尼/接触偏差）任务中，纯靠 RGB 画面无法观测隐蔽接触状态。
3. **多域梯度拉扯对纯文本推理的轻微折损**：将连续动作流匹配、导航路点与通用 VQA 塞进同一颗 4B 模型联合训练时，高频运动控制梯度仍会对纯开放域复杂文本逻辑推理产生轻微优化折中。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch04: 具身智能技术版图](../guide/ch04-landscape.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（通用 VLA 统一接口演进）与 [Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（DiT 条件流匹配连续动作头）。
- **前后代演化坐标**：
  - 对比 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/)：从“单臂操作 + 256 桶离散自回归词元”跨越到“操作/导航/第一视角全统一 + DiT 连续流匹配并行去噪”；
  - 对比 [$\pi_0$](/papers/pi0/) / [$\pi _ {0.5}$](/papers/pi05/)：共享“VLM 主干 + Flow-Matching 动作专家”范式，但 Qwen-VLA 进一步引入 **T2A 文本到动作解压缩预热、显式文本本体协议 + Multi-MLP 异构投影**，把连续室内导航与人类第一视角轨迹也纳入同一套可泛化接口；
  - 对比同期跨本体方法 [X-VLA](/papers/x-vla/)（软提示吸收数据源差异）与 [HiMoE-VLA](/papers/himoe-vla/)（分层稀疏专家隔离动作空间）：三者分别从**文本协议 + Multi-MLP**、**可学习软提示**与**边界/平衡双层 MoE** 三个正交维度给出了异构机器人数据混训的解法。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2605.30280](https://arxiv.org/abs/2605.30280)
- **PDF 链接**：[https://arxiv.org/pdf/2605.30280](https://arxiv.org/pdf/2605.30280)

```bibtex
@article{qwen2026qwenvla,
  title   = {Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments},
  author  = {Qwen Team},
  journal = {arXiv preprint arXiv:2605.30280},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.30280}
}
```
