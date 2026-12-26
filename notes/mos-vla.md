---
title: "MoS-VLA: A Vision-Language-Action Model with One-Shot Skill Adaptation"
slug: mos-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2510.16617"
venue: arXiv
year: 2025
era: frontier
num: 173
generated_at: 2026-07-14
---

# MoS-VLA：基于技能基函数线性规划的无梯度单次示范 VLA 适配

## 一句话总结（TL;DR）

针对预训练 VLA 迁移到陌生机位或分布外新任务时零样本成功率归零、而常规参数微调又需数十条示范与高昂反向传播的痛点，德州大学奥斯汀分校（UT Austin）Zhao 等人（arXiv:2510.16617，2025 年 10 月）提出无梯度单次示范技能适配框架 MoS-VLA：

1. **多技能基函数空间预训练（Mixture-of-Skills Basis Space）**：在 [OpenVLA](/papers/openvla/)（7B）主干之上并行构建 **$k = 16$ 个可学习基函数动作头（Basis Functions）**，在 [Open X-Embodiment](/papers/open-x-embodiment/)（Magic Soup Plus）大规模跨本体数据集上联合预训练（32 节点 GH200 运行 5,000 步），将连续操作策略显式建模为有限技能基函数的线性张成空间。
2. **单条专家轨迹 + $L_1$ 线性规划（LP）秒级无梯度校准**：部署至未见新任务时完全冻结 7B 模型权重，仅输入 **1 条专家示范轨迹** 前向计算基函数响应矩阵，通过最小化 **$L_1$ 绝对动作误差（Least Absolute Error）的凸线性规划** 在数秒内求得全局最优混合系数 $\boldsymbol{\alpha} ^ {\ast}$；在原版 [OpenVLA](/papers/openvla/) 零样本 **全线 $0\%$ 成功率** 的 5 项 [Robosuite](/papers/robosuite/) 仿真与 Franka Emika Panda 真机任务上实现 **$70\%\text{–}100\%$ 成功率**（其中 3 项真机任务包括精密插笔 `Insert Pen` 全部达 **$100\%$**）。

---

## 场景与核心痛点

当研究者把开源 7B 通用策略（如 [OpenVLA](/papers/openvla/)）下载到自己实验室的机械臂工位上时，往往立刻撞上“零样本开箱即崩、少样本微调太贵”的两难困局：

1. **相机外参偏移与运动增益失配导致分布外（OOD）零样本全线归零**：预训练数据（如 OXE 中的 Bridge 或 Fractal）与本地实验室（如自定义俯仰角的 RealSense 相机 + Franka Emika Panda 末端笛卡尔阻抗控制器）在相机视角投影、坐标系极性、单步位移尺度以及毫米级接触容差（如笔尖对准笔筒插孔）上存在显著域鸿沟（Domain Shift）。哪怕方向偏出十几度或步长缩放失配两倍，闭环执行就会在几秒内偏离目标或卡死，导致原版 OpenVLA 在未见环境零样本成功率直接跌至 $0\%$。
2. **单样本（One-Shot）极限下梯度微调（Full FT / LoRA）的过拟合与算力门槛**：常规全量微调或 LoRA 适配不仅需要大显存 GPU 跑数千步反向传播（耗时数十分钟至数小时）和 50–100 条人工遥操作轨迹；如果强行在 **仅有 1 条示范轨迹（例如 $T = 50$ 步）** 上用梯度下降更新数千万个 LoRA 参数，模型会在几十步内死记硬背这 50 帧图像的背景光照像素，彻底摧毁预训练视觉语义泛化，一旦测试时方块换个起始位置便完全失控。
3. **图像序列上下文学习（In-Context VLA Prompting）引发推理延迟爆炸**：若仿照大语言模型把整条专家示范的 $50$ 帧画面与动作直接拼接进 VLM 的输入 Prompt 做无梯度上下文学习，单次推理的输入序列会瞬间暴增上万个视觉 Token，使每步控制延迟恶化一个数量级，根本无法支撑实时闭环控制。

---

## 方法拆解

MoS-VLA（Mixture-of-Skills VLA）借鉴函数逼近论中的基函数展开思想，把“学习一个全新高维神经网络策略”转化为“在预训练好的 $k$ 维技能基坐标系下，用凸优化解出 $k$ 个标量坐标”：

```text
【阶段一：大规模多技能基空间预训练 (32 × GH200 节点, Open-X Magic Soup Plus, 5,000 步)】
  RGB 图像 o_t + 语言指令 l ──► OpenVLA 7B 多模态主干 Φ_θ(o_t, l) ──► 共享隐状态特征 h_t ∈ R^d
                                                                          │
                      ┌──────────────────┬──────────────────┬─────────────┴────┐
                      ▼                  ▼                  ▼                  ▼
               基函数头 g_1(h_t)   基函数头 g_2(h_t)   ... (共 k=16 个)  基函数头 g_16(h_t)
                      └──────────────────┴────────┬─────────┴──────────────────┘
                                                  ▼ 任务/数据集特定系数加权联合预训练张成技能空间

【阶段二：测试期单次示范无梯度校准 (1 条新任务专家轨迹 τ_exp = {(o_t, l, a_t^exp)}_{t=1}^T, 零反向传播!)】
  冻结全部神经网络权重! 将 τ_exp 的 T 帧批量前向跑 1 次 ──► 缓存基响应张量 g_i(o_t, l) ∈ R^{d_a} (i=1..16)
  展平构造超定响应矩阵 G ∈ R^{(T·d_a) × 16} 与专家真值动作向量 y ∈ R^{T·d_a}
          │
          ▼ 凸线性规划求解器 (CVXPY Linear Program, CPU 秒级全局最优解, 抗遥操作抖动噪点)
  α* = argmin_{α ∈ R^{16}} || y - G α ||_1   ──► 得到该新任务的 16 维专属技能配比向量 α* ∈ R^{16}

【阶段三：实时闭环控制执行 (与原版 OpenVLA 相同上下文长度，零额外 Token 延迟)】
  新起始状态观测 o_t + 指令 l ──► 主干跑 1 次前向得 {g_1..g_16} ──► 线性合成动作 â_t = Σ_{i=1}^{16} α*_i · g_i(o_t, l)
```

### 1. 策略的技能基函数展开（Policy as Linear Combination of Basis Skills）

设机器人的连续控制动作空间维度为 $d_a$（例如标准 7-DoF 末端笛卡尔位姿增量 $[\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}]$ 加二值/连续夹爪开合 $a _ {\text{grip}}$）。MoS-VLA 不再让 [OpenVLA](/papers/openvla/) 主干只挂单一的离散词元输出头，而是在多模态隐表征 $\mathbf{h} _ t = \Phi _ {\theta}(\mathbf{o} _ t, \ell) \in \mathbb{R}^{d}$ 末端并行实例化 **$k = 16$ 个连续基函数神经网络头** $\lbrace \mathbf{g} _ {1}, \mathbf{g} _ {2}, \dots, \mathbf{g} _ {k} \rbrace$，其中每个基头 $\mathbf{g} _ {i}: \mathcal{O} \times \mathcal{L} \to \mathbb{R}^{d_a}$ 输出一个与输入观测和语言相关的候选技能向量场。任意目标任务或新机位环境 $\mathcal{T}$ 下的控制策略 $\pi _ {\boldsymbol{\alpha}}$ 被参数化为这 $k$ 个基函数的线性组合：

$$\hat{\mathbf{a}} _ {t} = \pi _ {\boldsymbol{\alpha}}(\mathbf{o} _ {t}, \ell) = \sum _ {i=1}^{k} \alpha _ {i} \, \mathbf{g} _ {i}\big(\mathbf{o} _ {t}, \ell\big) = \mathbf{G}(\mathbf{o} _ {t}, \ell) \, \boldsymbol{\alpha}$$

其中 $\mathbf{G}(\mathbf{o} _ {t}, \ell) = [\mathbf{g} _ {1}(\mathbf{o} _ {t}, \ell), \dots, \mathbf{g} _ {k}(\mathbf{o} _ {t}, \ell)] \in \mathbb{R}^{d_a \times k}$ 为单步基响应矩阵，$\boldsymbol{\alpha} = [\alpha _ 1, \dots, \alpha _ k]^{\top} \in \mathbb{R}^{k}$ 为任务专属技能混合系数向量（注意 $\alpha _ i$ 允许取任意实数而不强行锁死在概率单纯形 $\alpha _ i \ge 0$ 上，从而支持新机位下的坐标轴反向、速度增益缩放与误差抵消）。

在预训练阶段，模型在 [Open X-Embodiment](/papers/open-x-embodiment/) 的 `Magic Soup Plus` 跨本体混合数据集上端到端联合更新主干 $\theta$、全部 $k = 16$ 个基函数头及不同训练子集的组合权重，迫使 $\lbrace \mathbf{g} _ 1, \dots, \mathbf{g} _ {16} \rbrace$ 自发分化为互补的运动原语基（涵盖三轴趋近、旋转对齐、闭合抓取、抬升撤离等不同视角增益下的子空间分量）。

### 2. 基于 $L_1$ 最小绝对误差（LAE）的凸线性规划单样本校准

进入一个从未见过的仿真或真机新任务时，彻底冻结 $\theta$ 与 $\lbrace \mathbf{g} _ i \rbrace _ {i=1}^{k}$ 的全部数十亿参数，仅由人类操作员提供 **1 条长度为 $T$ 的成功专家示范轨迹** $\tau _ {\text{exp}} = \lbrace (\mathbf{o} _ {t}, \ell, \mathbf{a} _ {t}^{\text{exp}}) \rbrace _ {t=1}^{T}$。先将该轨迹的 $T$ 帧观测批量喂入冻结网络做**唯一一次纯前向推理**，收集并展平所有时间步与动作维度的基响应矩阵 $\mathbf{G} \in \mathbb{R}^{M \times k}$ 与专家目标向量 $\mathbf{y} \in \mathbb{R}^{M}$（其中总标量方程数 $M = T \cdot d_a$）：

$$\boldsymbol{\alpha} ^ {\ast} = \arg\min _ {\boldsymbol{\alpha} \in \mathbb{R}^{k}} \big\Vert \mathbf{y} - \mathbf{G} \boldsymbol{\alpha} \big\Vert _ {1} = \arg\min _ {\boldsymbol{\alpha} \in \mathbb{R}^{k}} \sum _ {t=1}^{T} \sum _ {j=1}^{d_a} \left\lvert a _ {t, j}^{\text{exp}} - \sum _ {i=1}^{k} \alpha _ {i} \, g _ {i, j}(\mathbf{o} _ {t}, \ell) \right\rvert$$

通过引入非负松弛变量向量 $\mathbf{u} \in \mathbb{R}^{M}$，上述无约束非光滑 $L_1$ 回归可等价重写为标准**线性规划（Linear Program, LP）**：

$$\min _ {\boldsymbol{\alpha} \in \mathbb{R}^{k}, \, \mathbf{u} \in \mathbb{R}^{M}} \mathbf{1} _ {M}^{\top} \mathbf{u}$$

$$\text{s.t.} \quad -\mathbf{u} \le \mathbf{G} \boldsymbol{\alpha} - \mathbf{y} \le \mathbf{u}, \qquad \mathbf{u} \ge \mathbf{0}$$

这一设计在统计鲁棒性与计算效率上同时占优：
1. **天然免疫单样本过拟合（强超定系统 $M \gg k$）**：一条仅 $T = 60$ 步的 7-DoF 轨迹即可提供 $M = 60 \times 7 = 420$ 个线性约束，而待求解自由度仅有 $k = 16$ 个标量！方程数是未知数的 **$26$ 倍以上**，且视觉编码器权重分毫未动，因此当测试期目标物体移到新位置时，模型依然能依靠预训练视觉泛化给出正确的基函数方向。
2. **$L_1$ 范数对人类遥操作抖动奇异点的强鲁棒性**：人类采集的唯一一条示范难免带有手部停顿颤抖、夹爪闭合瞬间的速度尖峰等离群帧（Outliers）。若用常规 $L_2$ 最小二乘（OLS），平方惩罚会强迫 $\boldsymbol{\alpha}$ 扭曲全局增益去迁就少数抖动帧；而 $L_1$ 最小绝对误差对应条件中位数估计，能自动忽略孤立噪点帧，并在 CPU 上通过 `CVXPY` 内点法/单纯形法在数毫秒至数秒内求得**全局唯一类型的凸最优解**（零学习率调参、零局部极小值发散）。

### 3. 最小数值手算算例：$L_1$ 线性规划 vs $L_2$ 最小二乘在遥操作抖动下的生死分野

构造一个可直接手算的 $k = 2$ 个基函数、单自由度垂直抬升速度 $\Delta z$（$T = 4$ 步，即 $M = 4$）校准问题。设预训练基函数 $\mathbf{g} _ 1$ 在这 4 帧上的输出为稳态抬升场 $[2, 2, 2, 2]^{\top}$，基函数 $\mathbf{g} _ 2$ 输出为末端修正场 $[0, 0, 1, -1]^{\top}$；真实物理环境需要的理想速度为恒定 $1.0\text{ cm/step}$，但操作员在第 $4$ 步手部偶发抽动了一下，采集到的唯一示范真值为 $\mathbf{y} = [1.0, \, 1.0, \, 1.0, \, \mathbf{3.0}]^{\top}$（第 4 步含 $+2.0$ 离群噪点）：

1. **$L_1$ 线性规划求解（MoS-VLA）**：目标为最小化 $J _ 1(\alpha _ 1, \alpha _ 2) = \lvert 2\alpha _ 1 - 1 \rvert + \lvert 2\alpha _ 1 - 1 \rvert + \lvert 2\alpha _ 1 + \alpha _ 2 - 1 \rvert + \lvert 2\alpha _ 1 - \alpha _ 2 - 3 \rvert$。
   - 取理想无偏系数 $\boldsymbol{\alpha} ^ {\ast} = [\mathbf{0.5}, \, \mathbf{0.0}]^{\top}$，模型预测速度为 $[1.0, 1.0, 1.0, 1.0]^{\top}$，总 $L_1$ 误差 $J _ 1(0.5, 0) = 0 + 0 + 0 + \lvert 1.0 - 3.0 \rvert = \mathbf{2.0}$；
   - 检验局部最优与全局凸性：若将 $\alpha _ 1$ 增大 $\delta > 0$ 去迎合第 4 步噪点，前 3 个干净步误差合计增加 $+6\delta$，第 4 步误差最多减少 $-2\delta$，净增 $+4\delta > 0$；而在 $\alpha _ 1 = 0.5$ 下后两项之和为 $\lvert \alpha _ 2 \rvert + \lvert \alpha _ 2 + 2 \rvert \ge \lvert (\alpha _ 2 + 2) - \alpha _ 2 \rvert = 2.0$（由三角不等式严格保底）。因此 **$L_1$ 线性规划精确锁定真实物理增益 $\alpha _ 1^{\ast} = 0.5$**，将那帧遥操作手抖彻底滤除！
2. **对比若改用 $L_2$ 最小二乘回归（$\mathbf{G}^{\top}\mathbf{G}\boldsymbol{\alpha} = \mathbf{G}^{\top}\mathbf{y}$）**：
   - 计算格拉姆矩阵 $\mathbf{G}^{\top}\mathbf{G} = \text{diag}(2^2 \times 4, \, 1^2 + (-1)^2) = \text{diag}(16, \, 2)$，右端项 $\mathbf{G}^{\top}\mathbf{y} = [2 \times (1+1+1+3), \, 1 \times 1 + (-1) \times 3]^{\top} = [12, \, -2]^{\top}$；
   - 解得 $\boldsymbol{\alpha} _ {L_2} = [\frac{12}{16}, \, \frac{-2}{2}]^{\top} = [\mathbf{0.75}, \, \mathbf{-1.00}]^{\top}$，对应预测速度序列变为 $[1.5, \, 1.5, \, 0.5, \, 2.5]^{\top}$——单帧遥操作手抖直接把所有干净时间步的主抬升增益拉偏了 **$+50\%$**，并凭空混入幅度为 $1.0$ 的虚假反向振荡！这正是单样本校准必须采用 $L_1$ 线性规划的数学根基。

---

## 关键实验与消融

MoS-VLA 基于 `OpenVLA-7B` 初始化并扩展 $k = 16$ 个基函数头，使用 **32 个 NVIDIA GH200 超算节点** 在 [Open X-Embodiment](/papers/open-x-embodiment/) 的 `Magic Soup Plus` 混合集上预训练 5,000 步（约 24 小时）。评测选取预训练期间从未见过的 **2 项 [Robosuite](/papers/robosuite/) 仿真任务** 与 **3 项真实 Franka Emika Panda 机械臂任务**；MoS-VLA 在每项任务上**严格只使用 1 条专家示范轨迹做无梯度 LP 校准**，与原版 `OpenVLA-7B` 开箱闭环表现正面对比。

### 未见仿真与真实 Franka Panda 机械臂闭环成功率对比（原文 Table 1）

| 评测环境与平台 | 具体操作任务 | 原版 [OpenVLA](/papers/openvla/) (Zero-Shot) | **MoS-VLA（1 条示范 · 零梯度 LP 校准）** | 核心物理挑战剖析 |
| --- | --- | :---: | :---: | --- |
| **仿真（Robosuite · Franka）** | `Lift Block`（抓取抬升方块） | $0\%$ | **$70\%$** | 新仿真相机内参/外参与控制步长域偏移 |
| **仿真（Robosuite · Franka）** | `Open Door`（拉把手开门） | $0\%$ | **$75\%$** | 铰接门圆弧运动约束与夹爪施力方向耦合 |
| **真机（Franka Emika Panda）** | `Reach`（末端定点触达） | $0\%$ | **$100\%$** | 真实实验室相机外参极性与笛卡尔增益对齐 |
| **真机（Franka Emika Panda）** | `Lift Block`（真机抓块抬起） | $0\%$ | **$100\%$** | 真实接触摩擦、接近高度与夹爪闭合时机协同 |
| **真机（Franka Emika Panda）** | `Insert Pen`（精密将笔插入笔筒） | $0\%$ | **$100\%$** | 小孔径对准（对 OpenVLA 256 桶离散量化极不友好） |

**实验关键洞察**：
1. **打破“零样本 $0\%$ 死局”的秒级部署杠杆**：原版 `OpenVLA-7B` 在全部 5 项任务中无一成功（全线 **$0\%$**），并非因为其视觉编码器认不出方块或门把手，而是其单头 256 桶离散动作输出绑定了 OXE 训练相机坐标系与特定动作归一化区间；MoS-VLA 仅靠 1 条示范与一次凸线性规划，就在不动主干一分一毫的前提下完成了视角旋转缩放与连续动作精度的重映射。
2. **连续基线性合成对精密插孔（`Insert Pen`）的增益**：原版 OpenVLA 将连续动作量化为 256 个离散词元，在笔尖对准窄口笔筒这类毫米级容差任务上存在固有量化阶梯误差；而 MoS-VLA 对 $16$ 个基头做实数域连续线性叠加，在真机 `Insert Pen` 上达成了 **$100\%$ 成功率**。

---

## 失效边界与工程代价

1. **基函数线性张成空间的能力硬天花板（Linear Span Ceiling）**：测试期线性规划只能合成位于 $\text{span}\lbrace \mathbf{g} _ 1, \dots, \mathbf{g} _ {16} \rbrace$ 子空间内的策略。若目标新任务包含 OXE 预训练从未覆盖的全新动力学拓扑（例如灵巧手指间搓转、双臂抛接或高刚度力控刮擦），无论怎样调整 16 个标量权重 $\boldsymbol{\alpha}$，也无法无中生有拼出子空间之外的控制律。
2. **单条校准轨迹的状态覆盖偏差与坏示范放大风险**：$\boldsymbol{\alpha} ^ {\ast}$ 完全由唯一那条专家示范 $\tau _ {\text{exp}}$ 经过的状态轨迹拟合决定。若任务具有多模态分支（例如有时需从左侧绕障、有时需从右侧绕障，或中途滑落后需二次重抓），单条静态全局系数向量 $\boldsymbol{\alpha} ^ {\ast}$ 无法覆盖未在示范中出现的分支；反之若这唯一一条人类示范本身质量低劣，LP 会忠实地把策略校准到错误轨迹上。
3. **评测任务自由度简化与长程复杂度边界**：原文为缓解单目相机深度估计歧义，在部分真机任务中限制了前后方向的自由运动，且评测的 5 项任务均为单阶段或短程操作原语；在多阶段长程组合任务（如连续打开抽屉、取物、关抽屉、摆盘）上，固定静态权重 $\boldsymbol{\alpha}$ 往往难以贯穿全部子阶段（需进一步引入分段动态路由或高层规划器）。
4. **前期重预训练的高昂算力门票**：$k = 16$ 个基函数头并不能直接外挂在现成冻结的开源 OpenVLA 权重上即插即用，而是必须先动用 **32 节点 GH200 集群在 OXE 数据集上重跑 24 小时联合预训练** 才能撑起结构化技能空间。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（通用 VLA 新环境低成本迁移）、[Ch14: 模仿学习基础](../guide/ch14-imitation-learning.md)（单样本示范与凸回归策略校准）、[Ch17: Sim-to-Real 与域适应](../guide/ch17-sim-to-real.md) 及 [Ch21: 具身数据集全景](../guide/ch21-datasets.md)（[Open X-Embodiment](/papers/open-x-embodiment/) 跨本体预训练先验复用）。
- **“把 VLA 低成本迁移到新场景/新本体”四条路线横向对比**：
  - **高吞吐参数微调派**（[OpenVLA-OFT](/papers/openvla-oft/)）：靠 LoRA + 并行解码 + 连续 $L_1$ 回归头拿到极高微调上限，但仍需数十条新环境示范与 GPU 反向传播训练；
  - **跨本体软提示适配派**（[X-VLA](/papers/x-vla/)）：为不同机械臂本体分配专属可学习 Soft Prompts 来吸收异构控制差异，新本体适配仍需梯度优化软提示；
  - **合成轨迹预训练迁移派**（[ET-VLA](/papers/et-vla/)）：从数据端跨本体对齐运动表征以降低下游样本需求；
  - **基函数凸规划无梯度派（本文 MoS-VLA）**：走向“**1 条示范 + 0 次梯度更新 + 秒级 CPU 线性规划**”的极简校准端点，为现场快速换工位校准提供了独特的数学视角。

---

## 原文信息

```bibtex
@article{zhao2025mosvla,
  title   = {MoS-VLA: A Vision-Language-Action Model with One-Shot Skill Adaptation},
  author  = {Zhao, Rui-Han and Ingebrand, Tyler and Chinchali, Sandeep P. and Topcu, Ufuk},
  journal = {arXiv preprint arXiv:2510.16617},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.16617}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2510.16617](https://arxiv.org/abs/2510.16617)
- **PDF 链接**：[https://arxiv.org/pdf/2510.16617](https://arxiv.org/pdf/2510.16617)
