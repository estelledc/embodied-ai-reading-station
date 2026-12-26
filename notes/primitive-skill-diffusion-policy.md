---
title: "Learning Diffusion Policy from Primitive Skills for Robot Manipulation"
slug: primitive-skill-diffusion-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2601.01948"
venue: arXiv
year: 2026
era: frontier
num: 189
generated_at: 2026-07-15
---

# SDP：基于可解释原语技能路由与动态前馈调制的分层扩散策略

## 核心贡献（TL;DR）

**SDP（Skill-conditioned Diffusion Policy）**（Gu et al., AAAI 2026, `arXiv:2601.01948`）针对多任务语言条件扩散策略中**高层抽象任务指令与底层短时电机动作之间的严重时间粒度错位（Granularity Misalignment）**，在视觉-语言状态编码与扩散动作去噪器之间插入了一层显式可解释的 **8 类可复用原语技能（Primitive Skills）**。系统通过组合提示词集成与正交正则化构建互不重叠的技能原型向量，由轻量路由器（Router）在每个控制时刻动态指派当前子技能，并通过**技能依赖动态前馈网络（Skill-Dependent FFN）**调制扩散 Transformer 特征。仅需 **4 步去噪迭代**（较传统扩散基线提速 $2.5\times$），SDP 在 **CALVIN `ABC → D` 零样本五连长程任务上取得 `76.9%` 成功率（平均完成链长 `4.49`，领先 MoDE +14.5%、领先 UniVLA +20.4%）**，在 **LIBERO 四大套件上取得 `96.9%` 平均成功率**（唯一在 `LIBERO-Long` 突破 90% 的策略），并在 9 项真机任务上达到 **86.1%**（对比标准 [Diffusion Policy](/papers/diffusion-policy/) **63.3%**）。

---

## 场景与核心痛点

在多阶段桌面操作中，人类给出的一句全局语言指令（如 *“Pick up the lemon and put it into the yellow pan”*）在长达数百个控制步（10–20 秒）的全过程中保持恒定不变；然而底层扩散去噪网络每次预测的只是未来零点几秒的短动作块 $(\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}, g)$。直接拿静态全局句子嵌入去条件化短程动作去噪，暴露出两大结构性缺陷：

1. **指令-动作粒度错位导致跨阶段漂移**：同一句“把柠檬放进黄锅”在第 1 秒要求 `move down`（下探）、第 2 秒要求 `close the gripper`（闭合夹爪）、第 3 秒要求 `move up`（抬升）、第 5 秒要求 `translate`（平移）。全局文本特征无法提供当前半秒钟应当激活哪组自由度的局部几何先验，导致长程任务链（如 CALVIN 连续 5 条指令或 LIBERO-Long 十步组合）中极易发生“未抓紧就提前平移”或“悬停在目标上方迟迟不松爪”的阶段错位。
2. **端到端隐式黑盒无法做故障归因**：以往的多任务扩散 Transformer（如 MDT、MoDE）或隐式技能模型将阶段切换完全藏在高维潜向量中。一旦真机抓取失败，工程师根本分不清是**高层视觉没看懂当前执行到了哪一阶段**，还是**底层扩散去噪器的轨迹精度不够**。

---

## 方法拆解

SDP 的破局思路是：**把人类能直接读懂的 8 个短程刚体运动原语显式抽出来做成正交技能词表，让轻量路由器负责“看图+读指令选当前动作短语”，让动态调制的扩散 Transformer 专心负责“把选定的短语渲染成平滑连续轨迹”**。

### 1. 张量数据流与整体计算架构

```text
【离线/联合构建：8 类可复用原语技能原型库 P ∈ R^{8 × d}】
8 个原语词: {roll, yaw, open the gripper, close the gripper, move up, move down, translate, rotate}
  └──► 组合提示词集成 CPE ("the robot arm is going to {skill}" 等多模板)
        └──► CLIP Text Encoder + MLP 投影 + 正交正则约束 L_Orth ──► 8 个正交技能原型 [p_1 ... p_8]: [8, d]

【在线闭环控制：仅需 4 步去噪采样】
全局相机 I_static + 腕部相机 I_wrist + 高层任务指令 l ("Pick up the lemon...")
  │
  ▼ VLM 多模态表征编码器 + 跨模态注意力
当前视觉-语言状态特征 z_vl: [B, d]
  │
  ├──► 轻量技能路由器 R(z_vl): MLP + Softmax/Top-1 ──► 8 维技能重要性权重 α = [α_1 ... α_8] (实时输出可读技能标签!)
  │                                                      │
  │                                                      ▼ 加权/选定当前活跃技能向量 z = ∑ α_i p_i: [B, d]
  ▼
带噪动作块 a_k: [B, T_p, D_a] + 扩散步 k (K_infer = 4 步!)
  └──► 技能条件化 Diffusion Transformer (AdaLN 先验注入 + Skill-Dependent FFN 动态参数调制层)
        └──► 预测噪声 ε_θ(a_k, k, z_vl, z): [B, T_p, D_a] ──► 4 步去噪输出技能对齐连续动作 a_0: [B, T_p, D_a]
```

### 2. 核心数学公式：正交技能原型、动态路由与 Skill-Dependent FFN

**（1）组合提示词集成（CPE）与正交正则化损失 $\mathcal{L} _ {\text{Orth}}$**

定义 8 个跨任务通用的短程操作原语集合 $\mathcal{S} = \lbrace s _ {1}, \dots, s _ {8} \rbrace$。若只用单个单词喂给 CLIP 文本编码器，语义表征过于单薄；若套用统一句式模板（如 `"the robot arm is going to {skill}"`），不同技能句共享了绝大部分前缀词，原始 CLIP 句向量之间的余弦相似度极高（往往 $> 0.90$），极易引发路由混淆。

为此，SDP 对每个技能采用多模板提示词集成并通过 MLP 映射得到技能原型 $\mathbf{p} _ {i} \in \mathbb{R}^{d}$，同时在训练目标中显式施加**成对正交正则化损失（Orthogonal Regularization Loss）**，强迫 8 个技能原型在特征空间两两垂直：

$$\mathcal{L} _ {\text{Orth}} = \sum _ {1 \le i < j \le 8} \left( \frac{\mathbf{p} _ {i}^{\top} \mathbf{p} _ {j}}{\Vert \mathbf{p} _ {i} \Vert _ {2}   \Vert \mathbf{p} _ {j} \Vert _ {2}} \right)^{2}$$

**（2）轻量状态路由器与技能条件分配**

给定多视角图像与高层指令融合提取的状态特征 $\mathbf{z} _ {vl} \in \mathbb{R}^{d}$，轻量路由网络 $\mathcal{R}: \mathbb{R}^{d} \to \Delta^{8}$ 计算当前状态属于 8 个原语技能的归一化得分，并合成为当前时刻的活跃技能调制向量 $\mathbf{z} \in \mathbb{R}^{d}$（推理与可视化时可直接取 `argmax` Top-1 技能索引观察机器人实时意图）：

$$\mathbf{z} = \sum _ {i=1}^{8} \mathcal{R}(\mathbf{z} _ {vl}) _ {i} \cdot \mathbf{p} _ {i}, \qquad \sum _ {i=1}^{8} \mathcal{R}(\mathbf{z} _ {vl}) _ {i} = 1$$

**（3）技能依赖动态前馈层（Skill-Dependent FFN）与联合扩散目标**

如果仅仅把技能向量 $\mathbf{z}$ 作为一个额外 token 拼在输入序列末尾，在深层自注意力中很容易被上百个视觉 patch token 淹没。SDP 在保留 AdaLN 时间/先验注入的基础上，直接对去噪骨干每个 Transformer 块的前馈网络（FFN）做**类 LoRA 的低秩动态乘法参数化调制**：

$$\text{FFN} _ {\text{SDP}}(\mathbf{x}, \mathbf{z}) = \text{FFN} _ {\text{ori}}(\mathbf{x}) + \sigma\left( \mathbf{x} \mathbf{W} _ {1} \mathbf{z} + \mathbf{b} _ {1} \right) \mathbf{W} _ {2}$$

其中 $\mathbf{x}$ 为当前层动作隐特征，$\text{FFN} _ {\text{ori}}(\mathbf{x})$ 为基础共享前馈映射，$\mathbf{W} _ {1}, \mathbf{W} _ {2}, \mathbf{b} _ {1}$ 为轻量可学习交互投影参数，$\sigma(\cdot)$ 为非线性激活（如 SiLU / SwishGLU 变体）。这种结构相当于**每切换一个原语技能 $\mathbf{z}$，就在基础运动网络之上即时挂载一个专属的残差子网络通道**。

配合标准扩散噪声预测均方误差（加权系数 $\gamma > 0$），端到端联合优化总损失为：

$$\mathcal{L} _ {\text{total}}(\theta) = \mathbb{E} _ {k, \mathbf{a} _ {0}, \boldsymbol{\epsilon}} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{a} _ {k}, k, \mathbf{z} _ {vl}, \mathbf{z}\right) \Big\Vert _ {2}^{2} + \gamma   \mathcal{L} _ {\text{Orth}}$$

由于选定的原语技能 $\mathbf{z}$ 已经预先砍掉了绝大部分无关方向的动作自由度（例如当 $\mathbf{z} = \text{close the gripper}$ 时，平移与旋转分量的搜索空间被强先验锁定在零附近），去噪场的曲率大幅降低，**推理时仅需 $K _ {\text{infer}} = 4$ 步去噪**即可生成高精度平滑轨迹（对比 MDT 与 MoDE 必须走满 10 步）。

### 3. 最小手算算例：正交化前后路由区分度与接触瞬间的阶段翻转

用一个两技能简化算例看清 $\mathcal{L} _ {\text{Orth}}$ 与路由器在抓取接触瞬间的数值行为：
1. **无正交正则时**：设技能 5（`move down`）与技能 6（`move up`）经 CLIP 编码后的单位向量分别为 $\tilde{\mathbf{p}} _ {5} = (0.98, 0.20)^{\top}$、$\tilde{\mathbf{p}} _ {6} = (0.98, -0.20)^{\top}$。两者余弦相似度高达 $\tilde{\mathbf{p}} _ {5}^{\top}\tilde{\mathbf{p}} _ {6} = 0.9604 - 0.04 = \mathbf{0.9204}$（夹角仅 $23^{\circ}$）。此时状态特征只要掺入微小视觉噪声，路由打分 $\mathbf{z} _ {vl}^{\top}\tilde{\mathbf{p}} _ {i}$ 就会在“上抬”与“下压”之间误判；
2. **施加 $\gamma \mathcal{L} _ {\text{Orth}}$ 收敛后**：余弦平方惩罚 $\cos^{2}\theta \to 0$ 将两原型推至严格正交基底 $\mathbf{p} _ {5} = (1, 0)^{\top}$、$\mathbf{p} _ {6} = (0, 1)^{\top}$（共 $\binom{8}{2} = 28$ 对技能全部正交张成 8 维子空间，最小欧氏间距从 $0.40$ 扩大 $3.5\times$ 至 $\sqrt{2} \approx 1.414$）；
3. **接触瞬间显式切换追踪**：
   - 在 $t = 1.2\text{ s}$（腕部相机看到柠檬位于夹爪下方 $4\text{ cm}$，指尖张开）：路由器输出 $\alpha _ {\text{move down}} = 0.89$，Skill-FFN 激活 $Z$ 轴负向位移通道 $\Delta z = -1.5\text{ cm/step}$，夹爪通道保持张开；
   - 在 $t = 1.5\text{ s}$（柠檬进入双指中心遮挡腕部视野底部）：全局指令 $l$ 虽未改变，但 $\mathbf{z} _ {vl}$ 突变触发路由器瞬间翻转至 $\alpha _ {\text{close gripper}} = 0.93$，Skill-FFN 立即关断平移残差（$\Delta x, \Delta y, \Delta z \approx 0$）并拉满夹爪闭合指令，彻底杜绝边夹边移把柠檬弹飞的经典失误。

---

## 关键实验与消融

论文在两大主流长程多任务仿真基准 **CALVIN**、**LIBERO** 以及 **6-DoF Lebai 真机机械臂**（9 项多任务与视觉干扰实验）上完成了全面对标。

### 1. CALVIN `ABC → D` 零样本长程五连指令链评测（核对自原文 Table 1）

在严苛的跨环境零样本设置（在环境 A、B、C 训练，在未见过的环境 D 连续执行由 5 条自然语言子任务组成的长链，共 1000 条指令序列）下：

| 策略模型 | 去噪步数 | 第 1 步成功 | 第 2 步成功 | 第 3 步成功 | 第 4 步成功 | **第 5 步连成率** | **平均完成链长 (Avg. Len.)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **标准 Diffusion Policy 基线** | 10 | — | — | — | — | — | 4.24 |
| **UniVLA（大型 VLA 基线）** | — | — | — | — | — | 56.5% | — |
| **MoDE（混合专家扩散 Transformer）** | 10 | — | — | — | — | 62.4% | — |
| **SDP（本文，8 原语技能条件）** | **4** | **99.3%** | **98.4%** | **94.1%** | **87.5%** | **76.9%** | **4.49** |

核心突破：SDP 用**不到一半的去噪步数（4 步 vs 10 步）**，将最难的五连任务通关率推高至 **76.9%**（较 MoDE 绝对提升 **+14.5%**，较 UniVLA 绝对提升 **+20.4%**），证明显式短程技能路由大幅抑制了跨子任务阶段的累积漂移。

### 2. LIBERO 四大任务套件与真机 9 任务评测（原文 Table 2 & 真机实验）

- **LIBERO 多任务基准**（含 `LIBERO-Spatial` 空间关系、`LIBERO-Object` 物体泛化、`LIBERO-Goal` 多目标、`LIBERO-Long` 长程十步组合，每套件 10 任务 $\times 50$ 条人类示教）：SDP 四套件**总平均成功率高达 `96.9%`**，大幅超越多模态扩散 Transformer **MDT（+13.4%）** 与 **UniVLA（92.5%，SDP 领先 +4.4%）**，更是对比表中**唯一在最难的 `LIBERO-Long` 长程套件上突破 `90%` 成功率大关**的方法。
- **模块消融（Table 3）**：逐步移除组合提示词集成（CPE）、正交正则 $\mathcal{L} _ {\text{Orth}}$、AdaLN 先验注入或将 Skill-Dependent FFN 退化为简单特征拼接，在 `LIBERO-Long` 与 CALVIN 第 5 步上均观察到显著的阶梯式掉点，证实“正交技能空间 + 动态 FFN 权重调制”缺一不可。
- **6-DoF Lebai 真机实验**（9 项涵盖多任务分拣与背景杂物视觉干扰的接触操作，每任务仅 30 条示教、评测 20 次）：SDP 取得 **86.1%** 总平均成功率，较标准 Diffusion Policy（**63.3%**）大幅提升 **+22.8 个百分点**，且研究者可通过实时打印路由器激活的 Top-1 原语序列直接定位故障阶段。

---

## 失效边界与工程代价

1. **8 类手工刚体原语词表的表达力天花板**：论文预定义的 8 个原语（`move up/down`、`translate`、`roll/yaw/rotate`、`open/close gripper`）本质上是**单臂平行夹爪在笛卡尔空间的刚体运动学正交分解**。一旦迁移到需要连续力控阻抗调节（如恒力擦拭曲面）、多指灵巧手手内搓转（22 自由度指间非刚体协同）或双臂异相复杂配合（左手固定、右手剪切柔性织物）的场景，8 类粗糙几何标签无法覆盖耦合动作模态。
2. **路由器误判引发的级联错位与遮挡脆弱性**：底层扩散网络被训成了高度服从技能向量 $\mathbf{z}$ 的条件生成器。当关键目标物体被机械臂自身遮挡或遇到极端反光干扰导致路由器 $\mathcal{R}(\mathbf{z} _ {vl})$ 在搬运中途误触发 `open the gripper` 时，底层去噪器会毫不犹豫地松爪摔落物体，缺乏跨层反向质疑与自动恢复机制。
3. **语义可解释性不等于物理安全保证**：人类在调试面板上看到当前激活标签为合理的 `translate`，并不代表生成的连续轨迹不会在平移途中刮碰侧面障碍物，工业部署仍须挂载底层运动学碰撞检测包络。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇属于 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 在**长程多任务分层控制**方向的最新演进，同时与 [Ch10: 具身任务规划](../guide/ch10-planning.md) 中的“高层语义技能调度 + 底层运动原语”思想在端到端神经网络内部实现了融合。
- **与同切片兄弟论文的机制对照**：
  - **对比 [Discrete Policy](/papers/discrete-policy/)**：两者都靠“离散中间层”解耦多任务动作分布，但 Discrete Policy 用 VQ-VAE 从动作数据中无监督学出 $K = 512$ 个不可读潜码，再做潜空间扩散；SDP 则用 CLIP 锚定 **8 个完全人类可读的语言技能原语**，通过动态 FFN 直接调制 4 步快速动作扩散，兼具高成功率与白盒可调试性；
  - **对比 [Trace-Focused Diffusion Policy (TF-DP)](/papers/trace-focused-diffusion-policy/)**：SDP 解决的是“长句子指令不知当前该做哪个短动作”的**纵向粒度错位**；TF-DP 解决的是“长程循环中两帧画面一模一样不知已做完第几轮”的**横向历史记忆歧义**，两者在长程机器人系统中天然互补。

### 原文与开源链接

- **arXiv**：[2601.01948](https://arxiv.org/abs/2601.01948)（AAAI 2026）

```bibtex
@inproceedings{gu2026primitiveskills,
  title     = {Learning Diffusion Policy from Primitive Skills for Robot Manipulation},
  author    = {Gu, Zhihao and Yang, Ming and Zou, Difan and Xu, Dong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2026}
}
```
