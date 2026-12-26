---
title: "ProgPrompt"
slug: progprompt
topic: planning
difficulty: ⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2209.11302"
venue: ICRA
year: 2023
era: founder
num: 79
generated_at: 2026-07-01
---

# ProgPrompt: Generating Situated Robot Task Plans using Large Language Models

## 核心贡献（TL;DR）

直接让大语言模型用自由自然语言写机器人任务计划，既容易编出机器人根本没有的动作，又难以处理执行中途的前提不满足（如“去微波炉热食物”时微波炉门其实是关着的）。ProgPrompt 提出**情境化程序式提示（Situated Programmatic Prompting）**：将机器人的动作原语声明为 Python 函数导入、将当前房间的可见物体声明为 `objects` 列表变量，并在少样本计划函数中内嵌自然语言意图注释与 **`assert` 前提状态检查 + `else` 恢复分支**，在零微调条件下将 VirtualHome 家务规划成功率从自由文本基线的 $0.00$ 提升至 $0.40$（可执行率达 $0.90$），并部署于 Franka Panda 实体机械臂。

---

## 场景与核心痛点

给家庭服务机器人下达高层任务“把桌上的青柠扔进垃圾桶”或“用微波炉热一块三明治”，规划器输出的不应只是抽象常识，而必须满足**情境化（Situatedness）**与**前提鲁棒性（Precondition Robustness）**两条硬约束：

1. **动作与物体必须严格绑定现场**：这台机器人只有单只夹爪、房间里只有 `['salmon', 'microwave', 'plate']` 而没有烤箱——自由文本 LLM 常凭语料高频共现写出 `"put sandwich in oven"`，下游解析器无从执行。
2. **省去全量枚举打分的高昂开销**：[SayCan](/papers/saycan/) 为了约束输出空间，每走一步都要对 $N _ {\text{actions}} \times N _ {\text{objects}}$ 的笛卡尔积候选（数百至数千条短语）逐一算对数概率；当房间里有 80 件家具物品和 15 种动作原语时，候选空间膨胀到上千项，逐步枚举评分极其笨重。
3. **动作前置条件随时可能不成立**：在执行 `putin('salmon', 'microwave')` 前，必须满足“手里已拿着三文鱼”且“微波炉门处于打开状态”——一旦某条前提未满足，单线计划直接报错崩溃。

ProgPrompt 的破局点在于发现：**代码大模型在亿万行开源 Python 代码中学到的语法作用域与异常处理结构，天然就是零样本约束动作集合、绑定现场变量并内嵌状态断言的最佳形式化载体。**

---

## 方法拆解

ProgPrompt 将一次任务规划组织为**“环境头文件（API + 现场物体表）→ 少样本带断言示范函数 → 目标任务函数续写 → 解释器逐行闭环执行”**四段式流水线。

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 程序式环境头文件 (Situated Header)                                    │
│    from actions import walk, find, grab, open, close, putin, switchon   │
│    objects = ['salmon', 'microwave', 'fridge', 'counter', 'trashcan']   │
├─────────────────────────────────────────────────────────────────────────┤
│ 2. 少样本示范函数 (含意图注释 # + 状态断言 assert + 恢复分支 else)        │
│    def put_wine_in_fridge(): ...                                        │
├─────────────────────────────────────────────────────────────────────────┤
│ 3. 待求解新任务签名                                                       │
│    def microwave_salmon():   ◄── LLM 从此处自回归生成结构化计划函数体     │
└──────────────────────────────┬──────────────────────────────────────────┘
                               ▼
       逐行解释执行 ──▶ 遇到动作调用 `open('microwave')` 则下发底层控制器
                    ──▶ 遇到 `assert('close' in state)` 实时查询环境感知状态：
                          ├─ 条件为真 (True)  ──▶ 跳过恢复块，继续下一步
                          └─ 条件为假 (False) ──▶ 触发 `else:` 恢复动作修正现场
```

### 1. 程序式提示词的三层语法约束

传给 LLM（GPT-3 / Codex）的完整上下文严格遵循合法的 Python 模块结构：

```python
from actions import walk, find, grab, open, putin, close, switchon

# 当前现场感知系统检测到的真实可用物体集合
objects = ['salmon', 'microwave', 'fridge', 'plate', 'sink']

def microwave_salmon():
    # Step 1: locate and pick up the salmon
    find('salmon')
    assert('close_to' in get_state('salmon'))
    else: find('salmon')
    grab('salmon')
    # Step 2: go to microwave, ensure door is open before placing
    walk('microwave')
    assert('opened' in get_state('microwave'))
    else: open('microwave')
    putin('salmon', 'microwave')
    close('microwave')
    switchon('microwave')
```

这里每一类语法元素都承担着明确的计算职能（并在后文消融实验中得到逐项量化验证）：
- **`from actions import ...` + `objects = [...]`**：在词法作用域层面锁死合法的函数标识符与字符串实参，使 LLM 无需外部枚举打分即可自觉只在现场存在的物体与本机支持的动作内采样；
- **行内自然语言注释 `# ...`**：充当嵌入代码内部的**局部思维链（In-code Chain-of-Thought）**——模型先写出一句高层子目标注释，再紧跟 1–3 行具体 API 调用，大幅降低跳步漏动作的概率；
- **`assert (condition) ... else: recovery_action`**：将经典符号规划（如 STRIPS/PDDL）中的**动作前置条件（Precondition）显式编码进生成代码**。执行器在运行到 `assert` 语句时调用环境状态估计器校验谓词：若微波炉门原本就是开着的，断言通过直接放食物；若门关着，触发紧随其后的恢复分支 `open('microwave')`，从而把单次静态生成的程序变成了具备局部状态自适应能力的闭环状态机。

### 2. 三项定量评测指标的严格数学定义

为避免只看“最终成没成”掩盖中间执行质量，论文在 VirtualHome 环境中定义了三项互补指标。设某任务的真实目标状态谓词集合为 $\mathcal{G}^{\ast}$，初始状态谓词集合为 $\mathcal{S} _ 0$，计划执行结束后的最终环境状态谓词集合为 $\mathcal{S} _ T$，生成的总动作步数为 $M$，其中满足环境物理可执行条件（未报非法指令或前置条件违例）的步数为 $M _ {\text{valid}}$：

1. **目标条件召回率（Goal Conditions Recall, GCR）**——衡量任务需要改变的状态子目标究竟完成了百分之多少：

   $$\text{GCR} = \frac{\left| (\mathcal{G}^{\ast} \setminus \mathcal{S} _ 0) \cap \mathcal{S} _ T \right|}{\left| \mathcal{G}^{\ast} \setminus \mathcal{S} _ 0 \right|} \in [0, 1]$$

   **最小算例**：若“热三文鱼”相比初始状态 $\mathcal{S} _ 0$ 需要新达成 4 条状态谓词 $\mathcal{G}^{\ast} \setminus \mathcal{S} _ 0 = \lbrace \texttt{in(salmon, microwave)},\, \texttt{closed(microwave)},\, \texttt{on(microwave)},\, \texttt{heated(salmon)} \rbrace$，机器人放进去了也关了门，但漏掉了最后一步 `switchon`（仅达成前 2 条），则 $\text{GCR} = 2 / 4 = 0.50$。
2. **任务完全成功率（Success Rate, SR）**——只有当所有目标谓词 $100\\%$ 达成（即 $\text{GCR} = 1.0$）时记为 $1$，否则记为 $0$：

   $$\text{SR} = \mathbb{I}\left[ \text{GCR} = 1 \right]$$

3. **动作可执行率（Executability, Exec）**——衡量生成代码对本机 API 与现场物理前置约束的遵守程度：

   $$\text{Exec} = \frac{M _ {\text{valid}}}{M} \in [0, 1]$$

---

## 关键实验与消融结论

### 1. VirtualHome 家务规划主实验与逐项消融（论文 Table I）

在包含几十类复杂房间物体的 VirtualHome 基准上（跨多随机种子报告均值与标准差），对比纯自然语言提示基线（`LangPrompt` 与 Huang et al. 零样本规划）以及砍掉注释/断言的消融变体：

| 提示结构与底座模型配置 | 完全成功率 (**SR**) | 动作可执行率 (**Exec**) | 目标条件召回 (**GCR**) | 消融揭示的核心规律 |
|----------------------|-------------------|-----------------------|----------------------|------------------|
| **ProgPrompt 完整版 (Codex)** | **$0.40 \pm 0.11$** | **$0.90 \pm 0.05$** | **$0.72 \pm 0.09$** | 代码预训练底座最擅长遵守 API 与断言语法 |
| **ProgPrompt 完整版 (GPT-3)** | **$0.34 \pm 0.08$** | **$0.84 \pm 0.01$** | **$0.65 \pm 0.05$** | 同一 GPT-3 底座上显著碾压自由文本规划 |
| 去掉代码内注释 (`w/o comments`, GPT-3) | $0.28 \pm 0.04$ | $0.82 \pm 0.01$ | $0.56 \pm 0.02$ | 无局部思维链注释，子步骤遗漏导致 GCR 掉 9 点 |
| 去掉前提断言 (`w/o assertions`, GPT-3) | $0.30 \pm 0.00$ | **$0.65 \pm 0.01$** | $0.58 \pm 0.02$ | 砍掉 `assert` 恢复，遇到关门等状态不符直接令 Exec 暴跌 **19 点** |
| 同时去掉注释与断言 (GPT-3) | $0.18 \pm 0.04$ | $0.68 \pm 0.01$ | $0.42 \pm 0.02$ | 退化为光秃秃的函数序列，SR 近乎腰斩 |
| `LangPrompt`（自由自然语言提示, GPT-3） | **$0.00 \pm 0.00$** | $0.36 \pm 0.00$ | $0.42 \pm 0.02$ | 接近三分之二动作不合法或物体失配，全程零通关 |
| Huang et al. 零样本自由规划基线 (GPT-3) | **$0.00 \pm 0.00$** | $0.45 \pm 0.03$ | $0.21 \pm 0.03$ | 无现场 `objects` 列表约束，严重幻觉现场不存在的物品 |

Table I 的消融非常干净地拆解了每一分增益的来处：**程序化函数头 + 物体列表**负责把可执行率从 $0.36$ 拉到 $0.68$；**`assert` 状态断言与恢复**再把可执行率从 $0.65$ 推上 $0.84\text{--}0.90$；**行内自然语言注释**则负责维持长序列的逻辑连贯性，把 GCR 再推高 $9$ 个百分点。

### 2. Franka Emika Panda 真机桌面验证

作者进一步在配备 RGB-D 相机的 **Franka Panda 7-DoF 实体机械臂**上部署了 ProgPrompt：由 ViLD 开放词汇目标检测器实时扫描桌面动态生成 `objects = [...]` 头文件，底层封装 `pick`、`place` 等运动规划原语，在桌面餐具整理与水果分拣任务上跑通了从视觉物体列表提取到代码断言执行的真机链路。

---

## 失效边界与工程代价

1. **强依赖上游感知给出的扁平符号列表**：ProgPrompt 的“情境化”完全寄托在 `objects = [...]` 和 `get_state(obj)` 这两层符号接口上。如果开放词汇检测器漏检了藏在碗后的青柠，或者视觉状态分类器误判了抽屉开关状态，`assert` 恢复机制就会建立在错误的符号真值上。
2. **只覆盖单步局部恢复，缺乏全局搜索回溯**：`assert ... else: recovery` 只能修补诸如“门没开就先开门”这类**一步可逆的局部前置条件**。如果计划走错了一条大分支（例如把唯一干净的盘子弄脏了，或者选错了房间），单靠局部 `else` 无法推翻重排整段程序（需引入 [Tree-Planner](/papers/tree-planner/) 的前缀树回溯或 [LLM+P](/papers/llm-plus-p/) 的形式化求解器）。
3. **无连续三维几何计算能力**：与同期同在 ICRA 2023 发表的 [Code as Policies](/papers/code-as-policies/) 相比，ProgPrompt 的函数实参全是离散物体名字符串（`'microwave'`），没有暴露三维坐标数组与 NumPy 几何运算，因此只能做高层符号任务规划，无法直接表达“往左挪 $8\text{ cm}$ 避开水杯”这类连续空间轨迹策略。
4. **大场景物体列表干扰**：论文实验发现，当把 VirtualHome 整栋房子上百个无关物体一次性全塞进 `objects` 列表时，部分模型（如早期的 `text-davinci` 系列）注意力易被无关物品分散，需结合场景图裁剪出任务相关子集。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch10: 高层规划](../guide/ch10-planning.md)，是将经典规划的“前置条件校验”嫁接进大模型代码生成的代表性范式。
- **横向坐标对比**：
  - 对比 [SayCan](/papers/saycan/)：免去了每步对数百个候选技能做前向评分的开销，直接靠导入头与列表变量一次性生成多步带分支程序；
  - 对比 [Code as Policies](/papers/code-as-policies/)：CaP 侧重用 NumPy + 递归子函数直接参数化连续几何控制（但默认无断言恢复），ProgPrompt 侧重离散符号动作的前置断言与局部纠错；
  - 对比 [LLM+P](/papers/llm-plus-p/)：ProgPrompt 让 LLM 自己直接写出含控制流的近似计划，而 LLM+P 只让 LLM 把问题翻成 PDDL 交由经典搜索算法保证步数全局最优。

---

## 原文信息

- **标题**：ProgPrompt: Generating Situated Robot Task Plans using Large Language Models
- **作者**：Ishika Singh, Valts Blukis, Arsalan Mousavian, Ankit Goyal, Danfei Xu, Jonathan Tremblay, Dieter Fox, Jesse Thomason, Animesh Garg（USC, NVIDIA, Georgia Tech, UW, U of Toronto）
- **发表**：ICRA 2023（arXiv: [2209.11302](https://arxiv.org/abs/2209.11302)）
- **项目主页**：[https://progprompt.github.io](https://progprompt.github.io)

```bibtex
@inproceedings{singh2023progprompt,
  title     = {ProgPrompt: Generating Situated Robot Task Plans using Large Language Models},
  author    = {Singh, Ishika and Blukis, Valts and Mousavian, Arsalan and Goyal, Ankit and Xu, Danfei and Tremblay, Jonathan and Fox, Dieter and Thomason, Jesse and Garg, Animesh},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2209.11302}
}
```
