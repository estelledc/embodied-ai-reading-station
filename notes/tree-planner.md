---
title: Tree-Planner
slug: tree-planner
topic: planning
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2310.08582'
venue: ICLR
year: 2024
era: classic
num: 83
generated_at: 2026-07-01T00:00:00.000Z
---

# Tree-Planner: Efficient Close-loop Task Planning with Large Language Models

## 核心贡献（TL;DR）

用大语言模型做具身长程任务规划时，过往方法陷入两难：**一次性开环规划**（如 [ProgPrompt](/papers/progprompt/)）只调一次 LLM 很省钱，但中途抓空或门打不开就缺乏全局改道能力；**逐步迭代重规划**（如 [Inner Monologue](/papers/inner-monologue/) 或 Global Replan）每走一步或每次报错都把冗长的历史观测塞回 LLM 重新生成整段剩余计划，不仅 token 开销爆炸，还常在同一错误上反复打转。Tree-Planner 将闭环规划重构为**“事前一次性高温采样 $N$ 条候选计划 → 折叠公共前缀构建动作树（Action Tree）→ 执行期仅在当前树节点的几个子分支间做轻量级环境接地择优与失败回溯”**三阶段范式，在 VirtualHome 家务基准上实现最高成功率与目标召回率的同时，**相比全局重规划基线削减了高达 $92.2\\%$ 的 token 消耗，并将错误修正重试次数降低了 $40.5\\%$**。

---

## 场景与核心痛点

机器人在家庭环境中执行“把三文鱼放进冰箱，再刷干净盘子摆上餐桌”这类跨越 10–20 个子动作的长时程任务。把 LLM 放进这个闭环时，算一笔**通信与 token 复杂度账本**就能看清传统迭代重规划的瓶颈：

- 设单次提示词中的环境物体表与少样本示例长度为 $L _ {\text{prompt}}$（常达 $1500\text{--}3000$ tokens），任务总步数为 $T$。
- 在 **Global Replan / 逐步迭代范式**下，每执行一步动作或每次遇到前置条件报错（如冰箱门关着），系统都要把完整的 `Prompt + 已执行动作历史 + 最新环境报错观测` 重新发给大模型请求重排后续计划。整趟任务累计输入 token 量高达 $\mathcal{O}(T \cdot L _ {\text{prompt}} + T^2 \cdot L _ {\text{step}})$，不仅云端 API 延迟与费用随步数飙升，更麻烦的是大模型面对拉长的报错历史极易产生“重复修正循环”（刚试过关着的柜子失败，两步后忘了又去拉同一个柜子）。

作者观察到一个关键统计规律：**对同一个任务，如果让大模型一次性并行采样 $N$ 条多样化计划（利用批处理共享同一个 Prompt 前缀 KV Cache！），这 $N$ 条计划的前半程往往高度重合，只在存在物理不确定性或多种解法的分岔口裂开几条支路。** 把这 $N$ 条扁平序列折叠成一棵前缀树，就能把昂贵的“全局开放生成”降维成廉价的“树节点局部多选一 + 确定性失败剪枝回溯”。

---

## 方法拆解

Tree-Planner 将整个任务的生命周期严格切分为**执行前建树（阶段 1–2）**与**环境中闭环走树（阶段 3）**。

```text
[阶段 1: 离线计划采样 Plan Sampling]
  任务指令 g + 现场物体集 O + 少样本示例 ──(单次共享前缀并行采样 N 条完整序列)──► {P^(1), P^(2), ..., P^(N)}
                                                                                      │
                                                                                      ▼
[阶段 2: 动作前缀树构建 Action Tree Construction]
  合并相同动作前缀构建 Trie 树 T = (V, E):
            [ROOT]
              │ walk(kitchen)          (N 条计划共享主干)
              ▼
         node_1: find(salmon)
         ├──► 分支 A: walk(fridge) -> open(fridge) -> putin(...)
         └──► 分支 B: grab(salmon) -> walk(fridge) -> open(fridge) -> putin(...)
                                                                                      │
                                                                                      ▼
[阶段 3: 闭环接地决策与回溯 Grounded Deciding & Backtracking]
  在当前树节点 u 获取其仅有的 k 个孩子候选动作 C(u) = {a_1, ..., a_k}:
    • 若 |C(u)| == 1 : 零 LLM 开销直接下发唯一子节点动作!
    • 若 |C(u)| >  1 : 仅把当前局部环境观测 o_t 与 k 个候选选项喂给 LLM 做极短单选题选出 a*
    • 若 a* 物理执行报错: 将失败边从树上剪枝标记，沿父指针回溯 (Backtrack) 切换至未尝试兄弟分支!
```

### 1. 阶段一：共享前缀并行计划采样（Plan Sampling）

给定高层自然语言指令 $g$、当前环境可见对象集 $\mathcal{O}$、合法动作原语集 $\mathcal{A}$ 与少样本示例 $\mathcal{E}$，系统只构造**一次**完整长提示词，在较高采样温度 $\tau > 0$（或核采样 Top-$p$ / 束搜索变体，典型采样数 $N \in [20, 50]$）下一次性并行解码生成 $N$ 条完整候选动作序列：

$$\mathcal{P} = \left\lbrace P^{(i)} = \left( a _ 1^{(i)}, a _ 2^{(i)}, \dots, a _ {L _ i}^{(i)} \right) \right\rbrace _ {i=1}^{N}, \qquad P^{(i)} \sim P _ {\text{LM}}\left(\cdot \;\middle|\; \mathcal{E}, \mathcal{O}, \mathcal{A}, g\right)$$

**为什么这一步极其省算力？** 在 Transformer 推理引擎中，同一 Prompt 并行采样 $N$ 条序列时，占 token 总量 $90\\%$ 以上的长前缀 $\left(\mathcal{E}, \mathcal{O}, \mathcal{A}, g\right)$ **只计算一次 Prefill 并共享同一份 KV Cache**，额外开销仅来自几十个输出动作 token 的批量解码，成本远低于分 $N$ 轮串行重发长 Prompt。

### 2. 阶段二：动作前缀树聚合（Action Tree Construction）

将采样得到的 $N$ 条线性计划插入一棵以虚拟起始点 $v _ {\text{root}}$ 为根的**前缀树（Trie / Action Tree）** $\mathcal{T} = (\mathcal{V}, \mathcal{E} _ {\text{tree}})$：
- 从根到任意叶节点的唯一路径对应采样集中某一条去重后的完整计划；
- 若两条计划在前 $m$ 步完全一致（$a _ {1:m}^{(i)} = a _ {1:m}^{(j)}$），它们在树中共享同一条前缀链节点，直到第 $m+1$ 步动作不同时才分裂出不同的孩子节点 $C(u) = \lbrace a \mid (u \xrightarrow{a} v) \in \mathcal{E} _ {\text{tree}} \rbrace$。

这棵树天然完成了**隐式动作空间降维**：原本在任意时刻环境中有上千种“动词 $\times$ 物体”组合，经过动作树过滤后，在节点 $u$ 处合法的下一步候选集被压缩到了极小的分支扇出 $|C(u)| \ll |\mathcal{A} \times \mathcal{O}|$（在绝大多数共识步骤上甚至只有 $|C(u)| = 1$）。

### 3. 阶段三：环境接地局部择优与确定性树回溯（Grounded Deciding & Backtracking）

这里要注意一个容易被误解的机制细节：**Tree-Planner 在执行阶段并非完全不调用 LLM，而是把“每步重生成整段长计划”替换成了“只在遇到分岔路口 $|C(u)| > 1$ 时做极轻量的局部多项选择”**：

1. **单分支直通**：当当前节点 $u$ 只有一个未失败的子动作（$|C _ {\text{active}}(u)| = 1$）时，直接向环境控制器下发该动作，无需请求 LLM；
2. **分岔口轻量接地择优**：当 $|C _ {\text{active}}(u)| > 1$ 时，采集当前环境局部状态观测 $o _ t$（如机器人当前持物状态、邻近物体的开关/位置属性），构造一个仅包含当前任务目标、最新局部观测与这几个候选动作选项的精简查询，让 LLM 选出最契合当前现场的一支：

   $$a _ t^{\ast} = \text{LLM\\_Select}\left( C _ {\text{active}}(u) \;\middle|\; g, o _ t, h _ {\text{local}} \right)$$

3. **失败剪枝与回溯纠错（Tree Backtracking）**：若下发动作 $a _ t^{\ast}$ 后环境返回执行失败（例如违反物理前置条件：还没走到冰箱旁就伸手抓、或目标容器未打开），系统立刻将该有向边标记为不可达（从 $C _ {\text{active}}(u)$ 中剔除）：
   - 若当前节点 $u$ 还有其他未尝试的兄弟分支（例如分支 A 忘了写 `open(fridge)` 碰壁了，而兄弟分支 B 写了 `open(fridge)`），立刻在同层切换到兄弟分支执行；
   - 若当前节点所有子分支均已耗尽，则沿父指针回退到上层祖先分岔点（注意：物理世界中已经改变的不可逆环境状态不会像纯软件搜索那样自动撤销，但回退到上层替代策略路径可尝试另一套完成子目标的动作分支），同时彻底杜绝了无记忆 LLM 反复踏入同一条死胡同的死循环。

---

## 关键实验与消融结论

论文在 **VirtualHome** 家庭长程任务基准（涵盖 Novel Scenes 新场景、Novel Tasks 新任务等测试集）上，以 ProgPrompt 之前定义的三项标准指标——**完全成功率（SR）**、**目标条件召回率（GCR）**、**动作可执行率（Exec）**——外加**总 Token 消耗量**和**错误修正次数**，全面对比了开环规划（[ProgPrompt](/papers/progprompt/)）与两类迭代闭环重规划基线（每次报错重排全局剩余计划的 `Global Replan`、局部修补当前步的 `Local Replan`）：

| 规划范式对比 | 闭环纠错能力 | 相比 Global Replan 的 Token 消耗 | 错误修正循环次数 | 综合 SR / GCR 表现结论 |
|------------|------------|--------------------------------|----------------|----------------------|
| **ProgPrompt（一次性开环代码）** | 仅靠预写局部 `assert`，无全局改道 | 低（单次生成） | 无动态重规划 | 一旦主路径漏步骤或物体状态意外变化即卡死，SR 显著偏低 |
| **Global Replan（报错即调 LLM 全局重排）** | 有（动态重生成剩余全序列） | $100\\%$（基准高开销，反复重发长历史与少样本头） | $100\\%$（易在同一错误上反复重犯） | 虽优于开环，但高 token 成本且长上下文易诱发重复无效修正 |
| **Local Replan（报错仅请求单步局部补丁）** | 局部修补 | 中高 | 偏高（缺乏长远路径视野） | 修了当前步常破坏后续步骤衔接 |
| **Tree-Planner（采样 $N$ 条建树 + 树上接地回溯）** | **强（天然多备选分支 + 剪枝防重犯）** | **最高直降 $92.2\\%$（仅占约 $7.8\\%$！）** | **减少 $40.5\\%$** | **在 VirtualHome 各测试拆分上取得最优 SR 与 GCR** |

实验与消融进一步验证了两条工程规律：
1. **采样规模 $N$ 的边际收益曲线**：随着离线采样条数 $N$ 从 $1$（退化为单线开环）增加到 $20\text{--}50$，动作树对正确前置条件序列（如先 `walk` 再 `open` 再 `putin`）的覆盖率迅速爬升并趋于饱和；因为共享 Prompt 前缀，把 $N$ 从 $10$ 扩到 $25$ 带来的边际 token 增幅极小。
2. **显式剪枝消除“原地鬼打墙”**：错误修正次数下降 **$40.5\\%$** 的直接原因在于前缀树显式记录了哪些分支已经在当前状态下碰过壁——传统迭代 LLM 没有外部搜索树账本，经常在修完 B 错误后又生成两步前刚失败过的 A 动作。

---

## 失效边界与工程代价

1. **静态树的“覆盖率死穴”（Out-of-Tree Failure）**：动作树在任务开始前一次性采样封顶。如果现场发生了采样阶段完全没预料到的极端意外（例如所有 $N=50$ 条候选计划都默认厨房里有干净盘子，结果走进厨房发现所有盘子都是脏的，必须先去洗碗），整棵树里没有任何一条分支包含 `wash(plate)`，此时无论怎么在树上回溯都变不出新动作（工程上需在整棵树回溯耗尽至根节点时兜底触发一次 Global Replan 重建新树）。
2. **“树上回溯”不等于“物理世界可回滚”**：在纯下棋或代码搜索里，回溯一个节点可以把棋盘状态完美撤回；但在真实物理机器人上，如果你走分支 A 时已经把鸡蛋打碎在锅里才发现没开火，退回树上的父节点并不能让碎鸡蛋回到蛋壳里。虚拟仿真器（VirtualHome）中大多数导航/开关门动作是可逆或无损报错拒绝的，掩盖了真机不可逆副作用的风险。
3. **离散符号动作假设**：与 ProgPrompt 一样，动作树的节点合并依赖于**两个动作在离散符号上完全相等**（如字符串均为 `grab(salmon)`）。如果放到连续三维末端轨迹或微调角度空间，两条轨迹的浮点数永远不可能逐位相等，简单字符串 Trie 合并会失效（需先做技能聚类或离散化抽象）。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch10: 高层规划](../guide/ch10-planning.md)，精准落在“一次性开环规划”与“高频迭代重规划”的帕累托折中点上。
- **横向坐标对比**：
  - 对比 [Inner Monologue](/papers/inner-monologue/)：Inner Monologue 每步都把不断膨胀的文本历史喂回大模型自由续写；Tree-Planner 把自由生成前置到首轮并行采样，执行期靠前缀树结构把大模型锁在几个合法分岔口内做廉价单选题；
  - 对比纯文本推理的 **Tree-of-Thoughts (ToT)**：ToT 在展开树的每一层都要串行多次请求 LLM 生成子节点并打分评估（token 消耗比单链高十余倍），Tree-Planner 则一次性并行物化整棵候选树，专攻具身交互中的在线低延迟与低 token 预算约束。

---

## 原文信息

- **标题**：Tree-Planner: Efficient Close-loop Task Planning with Large Language Models
- **作者**：Mengkang Hu, Yao Mu, Xinmiao Yu, Mingyu Ding, Shiguang Wu, Wenqi Shao, Qiguang Chen, Bin Wang, Yu Qiao, Ping Luo（HKU, Shanghai AI Laboratory, UC Berkeley, HIT）
- **发表**：ICLR 2024（arXiv: [2310.08582](https://arxiv.org/abs/2310.08582)）
- **代码仓库**：[https://github.com/Aaron617/tree-planner](https://github.com/Aaron617/tree-planner)

```bibtex
@inproceedings{hu2024treeplanner,
  title     = {Tree-Planner: Efficient Close-loop Task Planning with Large Language Models},
  author    = {Hu, Mengkang and Mu, Yao and Yu, Xinmiao and Ding, Mingyu and Wu, Shiguang and Shao, Wenqi and Chen, Qiguang and Wang, Bin and Qiao, Yu and Luo, Ping},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2310.08582}
}
```
