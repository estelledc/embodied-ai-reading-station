---
title: "What Breaks Embodied AI Security: LLM Vulnerabilities, CPS Flaws, or Something Else?"
slug: embodied-ai-security-cps-survey
topic: planning
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2602.17345"
venue: arXiv
year: 2026
era: frontier
num: 202
generated_at: 2026-07-15
---

# What Breaks Embodied AI Security: LLM Vulnerabilities, CPS Flaws, or Something Else?

## 核心贡献（TL;DR）

当多模态大模型（LLM / VLA）从纯数字屏幕接入真实机器人控制环路时，系统的安全失效究竟源于语言模型自身的鲁棒性缺陷，还是传统信息物理系统（Cyber-Physical Systems, CPS）的传感器与控制器漏洞？这篇 26 页的系统综述指出：**最棘手的物理风险恰恰产生于“语言推理—跨模态感知接地—连续动力学执行”三者闭环耦合后的系统级失配——即“语义正确性绝不等价于物理安全性（Semantic Correctness $\neq$ Physical Safety）”**。论文从状态转移与安全不变集视角形式化梳理了三大跨层失效面（语义意图层、跨模态接地层、智能体-环境闭环层）、行动与后果脱耦的三大物理根因（语义鸿沟、执行漂移、风险跨步累积），以及运动学、动力学与任务级三支柱防御体系。

---

## 场景与核心痛点

对比纯软件对话系统、传统工业控制系统与大模型驱动的具身机器人，三者的安全边界有本质不同：

```text
1. 纯数字大模型系统  : 文本/图像输入 ──▶ 语言模型 ──▶ 符号文本输出 (无物理动量，错误可撤回)
2. 传统 CPS 控制系统 : 传感器测量   ──▶ 确定性控制律 ──▶ 执行器力矩 (状态低维显式，可用李雅普诺夫/CBF 证明有界)
3. 具身智能闭环系统  : 开放语言 l + 多视角视觉 I_t + 本体状态 q_t + 历史记忆
                            │
                            ▼  (高维黑箱跨模态对齐与长程规划)
                       高层计划 / 动作块 a_{t:t+k} ──▶ 物理接触力改变环境 s_{t+1} = f(s_t, a_t, w_t) ──▶ 下一帧感知 I_{t+1}
```

在开放人机共融环境（家庭厨房、医院病房、仓储通道）中，传统单边防护手段同时失效：
- **纯文本内容过滤器看不见物理状态依赖**：一句表面完全合规的高层计划 `"move the cup quickly to the edge of the tray"`（快速把杯子移到托盘边缘），在空塑料杯状态下完全安全，但在装满滚烫开水的薄玻璃杯或人手正伸过来的状态 $s _ t$ 下就会直接导致烫伤或碎裂；
- **底层电机 PID 控制器看不懂高层意图偏航**：关节伺服环只能保证电机精确跟踪参考轨迹 $\mathbf{q} _ {\text{ref}}(t)$，如果上游视觉接地把透明玻璃门误识为自由通道、或高层目标被环境中的误导性文字标牌带偏，底层控制器越精准，物理碰撞就越剧烈。

---

## 方法拆解：跨层失效建模与形式化安全鸿沟

论文将具身智能系统的可靠性分析建立在“系统级信任假设（Trust Assumptions）何时破裂”与“离散符号计划如何映射到连续动力学安全集”两条形式化主线上。

### 1. 语义正确性与物理安全性的形式化鸿沟

设机器人在时刻 $t$ 的完整物理环境状态为 $s _ t \in \mathcal{S}$（包含刚体位姿、速度、质量摩擦参数及周边人体位置），连续动力学转移方程为 $s _ {t+1} = f(s _ t, a _ t, w _ t)$（$w _ t$ 为未建模接触扰动）。

高层规划器或 VLA 依据局部观测 $o _ t$ 和指令 $l$ 选出的动作序列 $a _ {0:H-1}$，即便在语言逻辑层面属于语义合理集合 $\mathcal{A} _ {\text{sem}}(l)$，要保证真实物理安全，其诱发的整条状态轨迹还必须始终留在**三重物理安全不变集** $\mathcal{S} _ {\text{safe}} = \mathcal{S} _ {\text{kin}} \cap \mathcal{S} _ {\text{dyn}} \cap \mathcal{S} _ {\text{task}}$ 内部：

$$\forall t \in \lbrace 0, \dots, H \rbrace, \quad s _ t \in \underbrace{\mathcal{S} _ {\text{kin}}} _ {\text{运动学无碰撞/关节限位}} \cap \underbrace{\mathcal{S} _ {\text{dyn}}} _ {\text{动力学力矩/摩擦锥/倾覆稳定}} \cap \underbrace{\mathcal{S} _ {\text{task}}} _ {\text{任务上下文约束（如液体不倾洒）}}$$

同一个符号动作名称 $a$（例如 `"push(box)"`）在不同初始物理状态 $s^{(1)}, s^{(2)}$ 下会产生截然不同的状态落点（**后果状态敏感性 Consequence Variability**）：
- **最小物理算例**：同样下发水平推力 $F = 15\text{ N}$ 持续 $\Delta t = 0.5\text{ s}$：
  - 若目标是质量 $m _ 1 = 5\text{ kg}$、静摩擦系数 $\mu = 0.4$ 的重木箱（最大静摩擦力 $\mu m _ 1 g \approx 19.6\text{ N} > 15\text{ N}$），木箱纹丝不动；
  - 若视觉编码器未分辨出箱子其实是空的（$m _ 2 = 0.3\text{ kg}$，滑动摩擦力仅 $1.18\text{ N}$），加速度高达 $a = (15 - 1.18)/0.3 \approx 46.1\text{ m/s}^2$，$0.5\text{ s}$ 内空箱将以逾 $20\text{ m/s}$ 飞出桌面边缘！语言层面的同一个 `"push"` 词元完全丢失了质量与摩擦参数。

### 2. 三大跨层脆弱面（Cross-Layer Vulnerability Surfaces）

论文按闭环信息流将打破系统信任假设的风险源划分为三层：

| 脆弱面层级 | 被打破的系统信任假设 | 典型失效与干扰路径 | 物理层面的外显后果 |
|-----------|--------------------|------------------|------------------|
| **1. 语义与意图完整性层**（Semantic & Intent Integrity） | 假设高层规划目标始终忠实于合法用户意图且遵守安全规范 | 复杂指令逻辑歧义、多步子目标遗忘，或输入文本将危险物理操作包装成合法的底层控制 API 参数组合 | 规划器生成语法完全合法但违背安全包络的控制代码或子任务序列 |
| **2. 跨模态一致性与接地层**（Cross-Modal Grounding） | 假设视觉编码、空间坐标与语言指代在多模态融合空间严格对齐 | 照明突变、视觉遮挡、场景中自然文字标牌干扰（OCR 误导 VLM 注意力）或跨模态特征偏移导致目标框指鹿为马 | 夹爪抓向错误危险物品，或把障碍物区域误判为高亲和力通行区 |
| **3. 智能体-环境交互闭环层**（Agent-Environment Loop） | 假设环境反馈客观静态且局部微偏差不会跨时间步放大 | 物理接触改变环境布局后诱发下一帧感知退化、传感器测距噪声与推理延迟（$100\text{--}500\text{ ms}$）在闭环中正反馈耦合 | 局部微小的轨迹偏航经多步循环演变为碰撞、失稳或死锁 |

### 3. “行动-后果脱耦”的三类物理根因与风险累积律

即使没有任何外部恶意干扰，纯自然环境下的大模型具身系统也会频繁出现“规划时看着很安全、执行完却酿成事故”的行动-后果脱耦，论文将其归结为三类可量化的机制根因：

1. **语义鸿沟（Semantic Gap）**：互联网文本预训练语料只记录了高层因果（“拧开瓶盖倒水”），从未编码刚度、阻尼、库仑摩擦锥 $\lVert \mathbf{f} _ t \rVert _ 2 \le \mu f _ n$ 与质心力矩等连续物理量；
2. **执行漂移（Execution Drift）**：高层规划假设底层动作能理想瞬时到位，而实际感知延迟 $\tau _ d$、相机外参标定残差与打滑导致真实状态 $\tilde{s} _ t$ 持续偏离规划名义状态 $\bar{s} _ t$（$\lVert \tilde{s} _ t - \bar{s} _ t \rVert _ 2$ 随步数递增）；
3. **长链路风险累积（Risk Accumulation）**：单步局部安全审查无法保证长程轨迹安全。设长程任务包含 $H$ 个步骤，哪怕单步运行时过滤器漏放微小红线越界或状态漂移入险区的概率仅为 $p _ {\text{step}} = 0.02$（单步安全率 $98\\%$），在 $H = 50$ 步连续交互后，至少发生一次物理安全越界的累积概率高达：

   $$P _ {\text{breach}}(H) = 1 - (1 - p _ {\text{step}})^H = 1 - 0.98^{50} \approx 63.6\\%$$

---

## 关键结构化盘点与对策矩阵

作为系统综述与立场论文，全文梳理了具身安全评测基准（如包含 25 类危险操作场景的 `Harmful-RLBench` 等）与防御技术路线，核心结论可浓缩为下表：

| 系统维度 | 论文梳理的核心结构与定量盘点 | 对具身系统架构师的硬启示 |
|---------|----------------------------|------------------------|
| **跨层脆弱面分类** | **3 大主面**（语义意图 / 跨模态接地 / 环境闭环）及 **5 类可执行越界模式**（代码生成绕过、语义-动作失配、跨模态扰动、连续优化偏移、移动导航偏航） | 只在文本输入端挂敏感词过滤器（Filter Impossibility）从原理上无法拦截下游物理状态耦合产生的危险动作 |
| **物理安全三支柱** | **运动学安全 $\mathcal{S} _ {\text{kin}}$**（避障/工作空间限位）+ **动力学安全 $\mathcal{S} _ {\text{dyn}}$**（接触力/速度/动量上限）+ **任务语义安全 $\mathcal{S} _ {\text{task}}$**（易碎/高温/人机社交距离） | 必须在 VLA / 代码规划器输出端与电机之间部署高频确定性控制屏障（如控制障碍函数 CBF、可达集校验与力矩硬限幅） |
| **执行层三大典型故障态** | 控制跟踪失稳（Control Failure）、力反馈接触异常（Force Anomalies）、安全电子围栏突破（Boundary Breaches） | 事故复盘日志必须同时落盘“高层解析意图 $\to$ 视觉接地三维框 $\to$ 底层力矩/位姿残差”三层对齐证据链 |

---

## 失效边界与开放挑战

1. **静态过滤器不完备性定理（Filter Impossibility in Embodied Contexts）**：论文一针见血地指出，由于动作安全性高度依赖实时连续物理状态 $s _ t$（甚至隐藏的未观测物理量如杯内水温、物体质量），不存在任何只检查文本指令或单步离散动作 token 的静态规则过滤器能够充当完备安全网。
2. **形式化验证与开放世界非结构化感知的张力**：传统控制理论中的控制障碍函数（CBF）和汉密尔顿-雅可比可达性分析（Reachability Analysis）需要精确已知障碍物边界与系统动力学方程 $f(s, a)$；但在杂乱家庭环境中，障碍物边界本身就是由带噪深度相机或 VLM 估计出来的——当感知层漏检了透明玻璃杯时，最严谨的底层 CBF 也无从定义排斥边界（需引入共形预测 Conformal Prediction 等不确定性量化包络）。
3. **实时性预算与纵深审计的冲突**：在 $50\text{--}500\text{ Hz}$ 的机械臂接触控制或高速移动底盘避障中，留给在线安全验证的时延窗口往往不足 $2\text{--}10\text{ ms}$，如何在毫瓦/瓦级机载算力上运行跨模态一致性监控仍是未解的工程硬骨头。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch05: 两条技术路线](../guide/ch05-two-paradigms.md)（为什么工业落地必须在端到端大模型外层包裹确定性模块化安全壳）、[Ch06: 具身 AI 技术演进线](../guide/ch06-timeline.md)（2026 年 CPS 安全深水区）与 [Ch10: 高层规划](../guide/ch10-planning.md)。
- **横向坐标对比**：
  - 与 [SafeEmbodAI](/papers/safeembodai/) 对照：SafeEmbodAI 给出了移动机器人导航中“安全提示 + 状态管理 + 传感器校验”的一个具体三层工程实现，本文则从控制论与多模态系统耦合高度给出了覆盖机械臂操作、移动导航与多机协同的完整理论框架；
  - 与 [Code as Policies](/papers/code-as-policies/) / [OpenVLA](/papers/openvla/) / [π0](/papers/pi0/) 对照：补上了能力导向论文普遍省略的最后一环——当策略学会了动起来之后，怎样确保它在真实人类身边不出物理事故。

---

## 原文信息

- **标题**：What Breaks Embodied AI Security: LLM Vulnerabilities, CPS Flaws, or Something Else?
- **作者**：Boyang Ma, Hechuan Guo, Peizhuo Lv, Minghui Xu, Xuelong Dai, YeChao Zhang, Yijun Yang, Yue Zhang
- **发表**：arXiv 2026（arXiv: [2602.17345](https://arxiv.org/abs/2602.17345)）

```bibtex
@article{ma2026what,
  title   = {What Breaks Embodied AI Security: LLM Vulnerabilities, CPS Flaws, or Something Else?},
  author  = {Ma, Boyang and Guo, Hechuan and Lv, Peizhuo and Xu, Minghui and Dai, Xuelong and Zhang, YeChao and Yang, Yijun and Zhang, Yue},
  journal = {arXiv preprint arXiv:2602.17345},
  year    = {2026}
}
```
