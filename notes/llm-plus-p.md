---
title: 'LLM+P: Empowering LLMs with Optimal Planning'
slug: llm-plus-p
topic: planning
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2304.11477'
venue: arXiv
year: 2023
era: founder
num: 77
generated_at: 2026-07-01T00:00:00.000Z
---

# LLM+P: Empowering Large Language Models with Optimal Planning Proficiency

## 核心贡献（TL;DR）

大语言模型本质上是基于局部上下文的自回归下一词预测器，缺乏显式状态空间搜索与回溯机制——面对汉诺塔、多机械臂协同搬运或复杂积木重排（Blocksworld）这类步数多、前后动作强耦合的组合规划问题时，哪怕用上 GPT-4 和思维链（CoT / Tree-of-Thoughts），直接生成的动作序列也极易违反物理前置条件或陷入死锁。LLM+P 提出经典的**神经-符号解耦（Neuro-Symbolic）架构**：**不让 LLM 自己做搜索规划，只让它利用少样本上下文学习把自然语言任务描述翻译为标准形式化规划问题文件 `problem.pddl`**，连同领域专家编写的规则文件 `domain.pddl` 一并交给完备的经典符号规划器（Fast Downward）求出理论最优解，在国际规划竞赛（IPC）多个高难基准上将成功率从纯 GPT-4 的 $0\\%\text{--}35\\%$ 跃升至 $85\\%\text{--}100\\%$。

---

## 场景与核心痛点

设想仓库里有两台双夹爪移动机器人和四个房间，用户口头下令：“把 1 号房间的球 A、B 和 2 号房间的球 C 全部运到 4 号房间，但机器人每次最多只能左手抓一个、右手抓一个，且步数要尽可能少。”

这类长程组合规划任务暴露了纯神经网络与纯符号规划各自的单边死穴：

1. **纯 LLM / CoT / ToT 直接规划的组合崩溃**：自回归采样每一步只按条件概率往前吐词，没有全局状态图记忆。当积木 A 压在积木 B 上、B 又压在 C 上，而目标要求把 C 叠到 A 上时，LLM 常常在还没把 A 挪开的情况下直接输出 `pick-up(B)`（违反 `clear(B)` 前置条件），或者搬了十几步后绕回原状，完全无法保证**可行性（Soundness）**与**步数/代价最优性（Optimality）**。
2. **经典符号规划器（Classical Planner）的语言高墙**：自 1998 年起统治国际规划竞赛（IPC）的求解器（如 Fast Downward），依托启发式图搜索（$A^{\ast}$ / LAMA）能在毫秒至秒级给出数学上可证明完备或最优的动作序列，但它们**一个字的自然语言都读不懂**，只接受语法极其严苛的 **PDDL（Planning Domain Definition Language）** 形式化文件。

LLM+P 的核心判断非常清醒：**把自然语言翻译成结构化形式语言（序列到序列语义解析）恰恰是大模型最擅长的强项，而长程状态空间搜索恰恰是经典算法最擅长的强项——把两者用 PDDL 接口焊在一起，就能同时拿到自然语言交互的易用性与符号搜索的最优性硬担保。**

---

## 方法拆解

### 1. 经典规划问题与 PDDL 双文件形式化定义

一个确定性经典规划问题在数学上定义为五元组 $\Xi = \langle \mathcal{O}, \mathcal{P}, \mathcal{A}, s _ 0, \mathcal{G} \rangle$，在 PDDL 标准中被严格拆分为两个独立文件：

1. **领域规则文件 `domain.pddl`（由人类专家一次性定义，跨该领域所有任务复用）**：
   - **谓词集合 $\mathcal{P}$（Predicates）**：描述世界状态的布尔原子命题，例如积木域中的 `(on ?x ?y)`（`x` 叠在 `y` 上）、`(ontable ?x)`、`(clear ?x)`（`x` 顶部无遮挡）、`(handempty)`；
   - **动作模式集合 $\mathcal{A}$（Action Schemas）**：每个动作算子 $a \in \mathcal{A}$ 由三部分精确定义——参数列表、**前置条件 $\text{pre}(a)$**（在状态 $s$ 下可执行当且仅当 $\text{pre}(a) \subseteq s$）、以及执行后的**添加效果 $\text{add}(a)$ 与删除效果 $\text{del}(a)$**，状态转移函数严格遵循集合代数：

     $$s _ {t+1} = \Gamma(s _ t, a _ t) = \left( s _ t \setminus \text{del}(a _ t) \right) \cup \text{add}(a _ t), \qquad \text{要求 } \text{pre}(a _ t) \subseteq s _ t$$

2. **具体实例文件 `problem.pddl`（随每次用户口头指令动态变化，由 LLM 实时生成）**：
   - **当前场景对象集合 $\mathcal{O}$（Objects）**：如积木 `b1 b2 b3`；
   - **初始状态 $s _ 0 \subseteq \mathcal{P}(\mathcal{O})$**：当前所有为真的地面谓词合取；
   - **目标条件 $\mathcal{G} \subseteq \mathcal{P}(\mathcal{O})$**：要求最终状态 $s _ T$ 满足 $\mathcal{G} \subseteq s _ T$。

规划求解器的优化目标是寻找一条总代价（或总步数 $T$）最小且每一步严格满足前置条件的合法动作序列 $\pi^{\ast} = (a _ 0, a _ 1, \dots, a _ {T-1})$：

$$\pi^{\ast} = \arg\min _ {a _ {0:T-1}} \sum _ {t=0}^{T-1} c(a _ t) \quad \text{s.t.} \quad \text{pre}(a _ t) \subseteq s _ t,\;\; s _ {t+1} = \Gamma(s _ t, a _ t),\;\; \mathcal{G} \subseteq s _ T$$

### 2. LLM+P 四步闭环流水线与具体转换算例

```text
用户自然语言任务 T_nl ("桌上有 b1, b2，b2 压在 b1 上；请反过来把 b1 叠到 b2 上")
       │
       ▼  ① Few-shot 上下文语义解析 (给 LLM 1~2 对同领域 "自然语言 → problem.pddl" 样例)
[LLM 仅生成实例文件 problem.pddl] (:objects b1 b2  :init (ontable b1)(on b2 b1)(clear b2)(handempty)  :goal (on b1 b2))
       │
       ├─────── 拼入领域专家预写的固定规则文件 domain.pddl
       ▼  ② 符号状态空间启发式搜索
[Fast Downward 求解器 (SEQ-OPT-LM-CUT / LAMA)] ──▶ 展开状态图，保证完备性/最优性或立刻报错无解
       │
       ▼  ③ 输出零幻觉符号动作链
`(unstack b2 b1) -> (put-down b2) -> (pick-up b1) -> (stack b1 b2)`
       │
       ▼  ④ LLM / 底层控制器后处理映射
自然语言汇报或按序触发机械臂底层 `unstack / put_down / pick_up / stack` 运动原语
```

沿着上面的 2 块积木最小算例走一遍状态集合演化，就能看清为什么符号求解器绝不会犯 LLM 的跳步错误：
- 初始态 $s _ 0 = \lbrace \texttt{ontable(b1)}, \texttt{on(b2,b1)}, \texttt{clear(b2)}, \texttt{handempty} \rbrace$。注意此时 $\texttt{clear(b1)} \notin s _ 0$，若直接尝试 `pick-up(b1)`，因前置条件 $\text{pre}(\texttt{pick-up(b1)}) = \lbrace \texttt{clear(b1)}, \texttt{ontable(b1)}, \texttt{handempty} \rbrace \nsubseteq s _ 0$ 被求解器当场剪枝；
- 第 1 步执行 `unstack(b2, b1)`：删除 $\lbrace \texttt{on(b2,b1)}, \texttt{clear(b2)}, \texttt{handempty} \rbrace$，添加 $\lbrace \texttt{holding(b2)}, \texttt{clear(b1)} \rbrace$；
- 第 2 步执行 `put-down(b2)`：手重新变空 $\texttt{handempty}$，同时 $\texttt{ontable(b2)}, \texttt{clear(b2)}$ 成立；
- 第 3、4 步依次 `pick-up(b1)`、`stack(b1, b2)`：最终态 $s _ 4 \supseteq \lbrace \texttt{on(b1, b2)} \rbrace = \mathcal{G}$，4 步理论最短路径搜索完毕。

求解器内部配置可根据时延需求切换两档：追求严格理论最短步数时运行基于地标割启发式的 $A^{\ast}$ 搜索（`SEQ-OPT-LM-CUT`，时间上限 200 秒），追求超大规模状态空间快速可行解时运行 `LAMA` 贪心最佳优先搜索。

---

## 关键实验与消融结论

论文在国际规划竞赛（IPC）的 **7 个经典高难度符号规划领域**（每个领域 20 道自动生成的多步组合测试题，底座统一采用 **GPT-4**）上，对比了零样本/少样本直接让 GPT-4 写计划（`LLM`）、接入思维树搜索的 `LLM-ToT`、不给上下文示例直接让 GPT-4 裸写 PDDL 的消融版（`LLM+P (w/o context)`）以及完整版 `LLM+P`（原论文 Table I，数值为规划成功率 $\\%$，括号内为使用非最优快速求解器 LAMA 时的可行解成功率）：

| IPC 规划领域 | 任务核心组合难点 | 纯 GPT-4 直接规划 (`LLM`) | 思维树 (`LLM-ToT`) | 裸写 PDDL (`w/o context`) | **LLM+P 完整版 (Ours)** |
|------------|----------------|-------------------------|-------------------|--------------------------|------------------------|
| **Barman**（酒保调酒） | 双手占用、量杯清洗与多原料配比强顺序约束 | 0% | 0% | 0% | **20% (100%)** |
| **Blocksworld**（积木重排） | 遮挡压栈解锁，顺序错一步即死锁 | 15% – 20% (30%) | 0% (5%) | 0% | **90%** |
| **Grippers**（多机双爪搬运） | 多机器人跨房间双夹爪并行装载调度 | 25% – 35% | 10% (20%) | 0% | **95% (100%)** |
| **Storage**（仓库吊装移库） | 狭窄通道腾挪避免集装箱互相堵死 | 0% (25%) | 0% | 0% | **85%** |
| **Termes**（白蚁造三维塔） | 机器人须先搭辅助台阶才能爬高放块再拆台阶 | 0% | 0% | 0% | **20%** |
| **Floortile**（网格刷地板） | 机器人绝不能踩到刚刷好油漆的格子（极易把自己封死） | 0% | 0% | 0% | **0%**（核心反例！） |

Table I 给出了极具信息量的三条实证结论：

1. **纯大模型（哪怕 GPT-4 + ToT）在强约束组合搜索面前几乎全军覆没**：在需要几十步严密腾挪的 `Barman`（调酒洗杯）和 `Storage`（防堵死移库）上，纯 GPT-4 与 ToT 成功率全为 **$0\\%$**；切到 LLM+P 后直接冲上 **$100\\%$（LAMA 可行解）** 与 **$85\\%$**。
2. **上下文示例（Few-shot Context）是语法对齐的命脉**：`LLM+P (w/o context)` 一列全为 $0\\%$——因为如果不给 1 个与当前 `domain.pddl` 谓词名严格对应的示例，GPT-4 会自己臆造谓词名（如把领域定义的 `(on-table b1)` 写成 `(ontable b1)`），导致 Fast Downward 语法解析直接报错。
3. **`Floortile` 0% 暴露了 LLM 空间拓扑翻译的真实软肋**：为什么连 LLM+P 也在刷地板任务上拿了 $0\\%$？作者深入排查发现，`Floortile` 的自然语言题目要求把网格间的上下左右邻接关系全部显式展开成几十条 `(up cell_1_1 cell_0_1)`、`(right cell_0_2 cell_0_1)` 初始谓词——GPT-4 在默写大段二维网格邻接表时频繁漏写一两条边或搞反行列下标，导致输入给求解器的地图本身就是断的！

---

## 失效边界与工程代价

1. **“一字翻错、全盘归零”的脆弱接口**：符号求解器对语法和谓词完备性零容忍。只要 LLM 在生成 `problem.pddl` 时漏写了一个初始条件（如忘了写 `(handempty)`）或拼错一个对象名，Fast Downward 要么直接报 `unsolvable` 无解，要么在错误的初始世界上算出无法在真机运行的计划（后续工作常通过将求解器报错日志喂回 LLM 做多轮语法自纠来缓解）。
2. **`domain.pddl` 仍高度依赖人类专家手工建模**：本方法假设世界的动作转移规则 `domain.pddl` 已经由人类专家毫厘不差地写好。一旦进入一个事先没写过规则的全新开放家务场景，如果让 LLM 连 `domain.pddl` 一起生成，动作前置与删除效果稍有遗漏就会彻底破坏求解器的物理正确性保证。
3. **经典规划的四大刚性假设与真实机器人物理现实冲突**：标准 PDDL 默认环境**完全可观测、状态离散有限、动作确定性 $100\\%$ 成功且无连续几何/力控耦合**。在真实机器人环境中：
   - 它不包含从 RGB-D 像素提取 `(on b2 b1)` 符号谓词的视觉感知网络（上游漏检即崩）；
   - 它只管高层任务符号排序，完全不考虑三维运动学碰撞（符号上合法的 `(stack b1 b2)` 可能因桌子边缘障碍物导致机械臂逆运动学 IK 无解，需进一步升级为集成几何约束的 TAMP 任务与运动规划器）。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch10: 高层规划](../guide/ch10-planning.md)，是“神经语言前端 + 经典符号搜索后端”混合架构的代表作。
- **在规划路线图中的坐标**：
  - 对比 [SayCan](/papers/saycan/) / [Inner Monologue](/papers/inner-monologue/) / [Tree-Planner](/papers/tree-planner/)：那三篇仍让 LLM 自己承担动作排序推理（无全局最优保证，易在 15 步以上严密依赖任务中死锁），LLM+P 把搜索彻底外包给完备算法；
  - 对比 [Code as Policies](/papers/code-as-policies/) / [ProgPrompt](/papers/progprompt/)：同属“LLM 生成形式化代码交外部引擎运行”，区别在于 Python 是命令式执行语言（LLM 自己写怎么做 *How*），而 PDDL 是声明式问题规范语言（LLM 只写初始态与目标态 *What*，把 *How* 留给 $A^{\ast}$ 搜索器）。

---

## 原文信息

- **标题**：LLM+P: Empowering Large Language Models with Optimal Planning Proficiency
- **作者**：Bo Liu, Yuqian Jiang, Xiaohan Zhang, Qiang Liu, Shiqi Zhang, Joydeep Biswas, Peter Stone（UT Austin, SUNY Binghamton, Sony AI）
- **发表**：arXiv 2023（arXiv: [2304.11477](https://arxiv.org/abs/2304.11477)）
- **代码仓库**：[https://github.com/Cranial-Lab/llm-p](https://github.com/Cranial-Lab/llm-p)

```bibtex
@article{liu2023llmp,
  title   = {LLM+P: Empowering Large Language Models with Optimal Planning Proficiency},
  author  = {Liu, Bo and Jiang, Yuqian and Zhang, Xiaohan and Liu, Qiang and Zhang, Shiqi and Biswas, Joydeep and Stone, Peter},
  journal = {arXiv preprint arXiv:2304.11477},
  year    = {2023}
}
```
