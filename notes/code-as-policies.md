---
title: "Code as Policies: Language Model Programs for Embodied Control"
slug: code-as-policies
topic: planning
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/code-as-policies/paper.md
venue: ICRA
year: 2023
era: founder
num: 75
generated_at: 2026-06-25
---

# Code as Policies: Language Model Programs for Embodied Control

## 核心贡献（TL;DR）

[SayCan](/papers/saycan/) 等文本规划器只能从预定义的封闭技能菜单里挑动作，遇到“把可乐罐往右挪 10 厘米”或“把所有积木围成一个正方形”这类涉及连续算术、几何插值与条件循环的指令立刻卡死。Code as Policies（CaP）提出**语言模型程序（Language Model Programs, LMP）**：在零训练、零微调的前提下，通过结构化少样本提示让代码大模型（Codex）直接生成调用开放词汇感知 API、NumPy/Shapely 数学库及底层控制原语的可执行 Python 代码，并利用抽象语法树（AST）递归补全未定义子函数（分层代码生成），在未见物体与未见空间几何操作基准上将成功率从模仿学习基线 CLIPort 的 $0.01\\%$ 拉升至 $62.0\\%\text{--}80.0\\%$。

---

## 场景与核心痛点

当人类对桌面或厨房机器人下达开放式空间操作指令时，需求往往包含三类自然语言文本规划器极不擅长的计算结构：

1. **连续度量与模糊量词映射**：“把紫碗往左挪一点（a bit to the left）” vs “往左挪远一点（way to the left）”；
2. **集合遍历与条件控制流**：“只要红块还在蓝碗左边，就每次往右推 5 厘米”“把面积大于阈值的积木全部挑出来”；
3. **空间几何合成**：“在红碗和蓝碗连线上等距摆 3 块积木”“在白板上画一个比刚才小一半、左移 10 厘米的正六边形”。

如果沿用 SayCan 式的离散技能选择 $\pi^{\ast} \in \Pi$，无论预先录制 500 个还是 5,000 个技能标签，都不可能穷举连续三维空间里的任意坐标偏移和几何图形。CaP 的核心洞察是：**Python 代码天然具备 `for/while/if` 控制流、NumPy 向量代数以及第三方几何库调用能力——与其让 LLM 输出需要二次解析的自然语言步骤，不如直接让代码本身充当机器人的控制策略（Policy）**。

![Figure 1：Code as Policies 核心机制——给定 API 导入提示与少量“注释指令 → Python 代码”示例，代码大模型直接将新自然语言指令编译为调用视觉检测 API、NumPy 几何运算与控制原语的可执行策略程序](../papers/code-as-policies/images/img_000.jpg)

---

## 方法拆解

CaP 的运行时是一套**“结构化提示组装 → LLM 代码续写 → AST 未定义函数递归补全 → 受限命名空间安全扫描与 `exec` 执行”**的确定性编译管线，全程无需任何梯度更新。

```text
用户指令 ("把最左边的积木放到所有碗的几何中心")
     │  格式化为 Python 注释 `# put the leftmost block at the center of all bowls.`
     ▼
[顶层 UI LMP Prompt = API Hints (import) + 场景物体列表 + Few-shot 示例 + 会话历史]
     │
     ▼  Codex 贪心解码生成顶层 Python 代码块 C_0
[AST 语法树静态解析 (ast.walk)] ──▶ 发现未在 globals 注入的自定义函数调用 f_new()?
     │ 否                                    │ 是 (深度优先递归)
     │                                       ▼
     │                         调用 function_generation LMP 自动补写 `def f_new(...):`
     │                         并递归检查 f_new 内部是否还调了更底层未定义函数
     ◄───────────────────────────────────────┘
     ▼
[静态安全闸门] 拦截 `import` / `__` 双下划线内省 / `exec` / `eval`
     ▼
`exec(full_code, globals_dict, locals_dict)` ──▶ 直接驱动底层视觉 API (ViLD/MDETR) 与机械臂原语
```

### 1. 结构化 Prompt 契约：Hints 类型暗示与行为常识锚定

每份 LMP 提示词由两部分严谨拼成：
- **API 声明头（Hints）**：用标准 Python 导入语句声明当前作用域允许调用的感知与动作接口，如 `import numpy as np`、`from utils import get_pos, get_obj_bbox_xyxy, put_first_on_second`。论文实验总结出一条关键工程规律：**变量与函数命名后缀直接充当隐式类型系统**——写成 `pt_np` 模型就会自动用 NumPy 广播加减，写成 `bbox_xyxy` 模型就能一次解包 `x1, y1, x2, y2 = get_obj_bbox_xyxy(name)` 而不混淆宽高格式。
- **少样本行为常识标定（Behavioral Commonsense Calibration）**：通过在 3–5 个示例中给出一个基准尺度（例如 `# move bowl left` 对应 `get_pos('bowl') + [-0.3, 0]`，单位：米），大模型无需任何机器人数据微调，就能按比例内插出上下文一致的物理量级——将 `"a bit left"` 映射为 `[-0.1, 0]`（$10\text{ cm}$），将 `"a little"` 映射为 `[-0.05, 0]`（$5\text{ cm}$），将 `"faster"` 映射为 `velocity *= 2.0`。

### 2. 多 LMP 职能解耦组合（Micro-LMP Composition）

为防止单个巨型 Prompt 撑爆上下文窗口并引发跨任务示例干扰，CaP 将系统拆分为按职责嵌套调用的多个专用子 LMP，通过 `locals_dict['ret_val']` 传递返回值：
- `tabletop_ui` / `mobile_ui` / `draw_ui`：顶层任务编排与动作循环下发；
- `parse_obj_name`：开放语义与空间关系指代消解。例如查询 `"the leftmost block"` 时，它现场写出向量化比较代码：

  $$\hat{k} = \arg\min _ {k \in \mathcal{B}} \left( \mathbf{p} _ k^\top \mathbf{e} _ x \right) \quad \Longleftrightarrow \quad \texttt{block\\_names[np.argmin([get\\_pos(n)[0] for n in block\\_names])]}$$

- `parse_position` / `parse_shape_pts`：利用 `np.linspace`、旋转矩阵 $\mathbf{R}(\theta) \in SO(2)$ 或 `shapely.geometry` 计算多边形顶点、包围盒偏移与插值路径点。

### 3. 分层递归代码生成（Hierarchical Code Generation）

这是全文最核心的工程贡献。当顶层指令逻辑较深（例如“找出面积大于 $0.02\text{ m}^2$ 的所有积木并按从左到右排成一线”）时，让 LLM 在单个代码块里把坐标解包、面积公式、过滤排序和放置循环一锅炖，极易出现括号或索引错位。

CaP 允许顶层 LMP **直接调用尚未存在的理想辅助函数**（如 `big_blocks = get_objs_bigger_than_area(objs, 0.02)`）：
1. 系统用 Python 标准库 `ast.parse(code)` 遍历所有 `ast.Call` 节点，提取不在 `globals_dict` 和当前已定义作用域中的符号集合 $\mathcal{U}$；
2. 对每个 $f \in \mathcal{U}$，自动构造提示词 `# define function: get_objs_bigger_than_area(obj_names, th)` 送入 `function_generation` LMP 生成短小精悍的函数定义；
3. 对新生成的函数体深度优先递归执行步骤 1–2（例如它在内部又调用了未定义的 `get_obj_area(name)`，则继续补写 `get_obj_area` 直到底层全部落到 `get_obj_bbox_xyxy` 等已知原语上）；
4. 将生成的函数按依赖拓扑顺序拼回作用域，并且**缓存在当前会话 `locals_dict` 中供后续新指令直接复用**。

### 4. 沙箱化执行与多平台适配

生成代码在送入 `exec(code, globals_dict, locals_dict)` 前先过静态禁用词扫描（禁绝 `import`、`__` 双下划线属性访问及嵌套 `exec/eval`），且 `globals_dict` 中只暴露封装了底层运动学限幅与碰撞保护的机器人原语与数学库，从而跨 4 类硬件平台零改动复用同一套代码生成引擎：

![Figure 2：Code as Policies 跨四种机器人形态实测——(a)-(b) UR5e 桌面视觉抓放、(c) UR5e 白板几何绘图、(d) Everyday Robots 真实厨房移动导航与操作](../papers/code-as-policies/images/img_001.jpg)

![Figure 3：多层级 LMP 协同执行轨迹与会话记忆——通过保留前序指令定义的 Python 变量，直接支持“撤销上一步（undo）”与相对几何变换](../papers/code-as-policies/images/img_002.jpg)

---

## 关键实验与消融结论

论文从**通用/机器人代码合成基准**、**空间数值推理对照**与**Ravens 大规模仿真操作泛化**三个层面给出了完整定量证据：

### 1. 分层代码生成的净增益与模型规模阈值（HumanEval & 自建 37 题 RoboCodeGen）

| 代码生成模型 | RoboCodeGen (Flat 扁平生成) | RoboCodeGen (**Hierarchical 分层递归**) | HumanEval Greedy (Flat $\to$ Hier.) |
|------------|----------------------------|----------------------------------------|-------------------------------------|
| GPT-3 6.7B | 3% | 5%（+2%，小模型抽象拆函数能力不足） | — |
| GPT-3 175B | 68% | **84%**（**+16 个百分点**） | — |
| Codex (`code-davinci-002`) | 81% | **95%**（**+14 个百分点**） | 50.6% $\to$ **53.0%**（P@100 达 **95.7%**） |

数据清晰揭示了一条架构分界线：只有当底座模型跨越代码抽象阈值（如 175B / Codex 级，能够合理规划子函数签名职责）时，分层递归代码生成才能带来 $+14\text{--}16$ 个百分点的跃升。

### 2. 代码推理 vs 自然语言思维链（Table IV，精确物体与空间坐标选择准确率）

| 推理载体 | 复杂空间关系选物体 (`Object Selection`) | 几何内插/偏移算目标点 (`Position Selection`) |
|---------|---------------------------------------|-------------------------------------------|
| 纯自然语言直接输出（Vanilla NL） | 39% | 30% |
| 自然语言思维链（NL Chain-of-Thought） | 68% | 48% |
| **CaP 语言模型程序（Python + NumPy）** | **96%** | **100%** |

这组对照直接回答了为什么精确空间推理不能靠大白话 CoT：让语言模型心算 5 个三维坐标的质心或线性插值几乎必出算术幻觉，而让它写出 `np.mean(positions, axis=0)` 交给 Python 解释器执行则能达到 $100\\%$ 精确度。

### 3. Ravens 10 积木 + 10 碗长程桌面操作评测（Table III，每组设置 50 次随机试验）

测试划分为已知/未知属性（SA/UA）与已知/未知指令（SI/UI）组合，对比用 **30,000 条专家演示训练**的端到端模仿网络 CLIPort 与少样本自然语言规划器（NL Planner）：

| 评测任务集 | CLIPort（3 万条演示训练） | NL Planner（自然语言规划） | **Code as Policies（0 训练）** |
|-----------|------------------------|--------------------------|------------------------------|
| **SA-SI（已知物体属性 + 已知指令长程任务）** | 78.8% | 86.4% | **97.2%** |
| **UA-UI（未见物体属性 + 未见长程组合指令）** | 0.0%（分布外彻底失效） | 64.0% | **80.0%** |
| **UA-UI Spatial-Geometric（未见精确几何排列）** | 0.01% | 不适用（文本无法表达连续坐标） | **62.0%** |

---

## 失效边界与工程代价

1. **能力天花板被手写 API 锁死**：CaP 只能拼装工程师预先暴露在 `Hints` 里的感知与控制接口。因为感知 API（ViLD / MDETR）只返回 2D 包围盒与三维质心坐标，系统看不见物体的三维曲面法向、材质摩擦、柔顺形变或轨迹颠簸；控制端只有 `put_first_on_second` 等抓放原语，无法完成拧紧瓶盖、叠软布料或过盈插孔等连续接触密集型操作。
2. **默认开环一次性 `exec`，缺乏运行时异常恢复**：除非针对简单循环显式写出 `while get_pos(...)` 条件，否则生成的 Python 脚本一旦进入 `exec` 就一路跑到尾——中途吸盘漏气掉件或视觉检测框漂移时，既没有语法级 `try/except` 物理状态回滚，也不会像 [Inner Monologue](/papers/inner-monologue/) 那样停下来重问大模型。
3. **无物理可供性校验（盲目自信编译）**：与 [SayCan](/papers/saycan/) 不同，CaP 没有价值函数 $V^\pi(s)$ 把关物理可行性。对它说“把重达 50 公斤的铁砧放到架子顶层”或目标超出机械臂臂展，LLM 照样会生成语法合法的 `put_first_on_second` 代码下发执行，全靠底层控制器硬件限幅硬扛。
4. **嵌套调用延迟与字符串级安全检查脆弱性**：一次复杂指令触发 `UI LMP → parse_obj → parse_pos → 2 层递归 function_gen` 往往需要串行请求云端大模型 $3\text{--}6$ 次（耗时数秒）；同时仅靠子串匹配禁用 `import` 和 `__` 并非形式化完备沙箱，不能直接面向不可信的恶意攻击输入（详见 [Embodied AI Security CPS Survey](/papers/embodied-ai-security-cps-survey/)）。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch05: 两条技术路线](../guide/ch05-two-paradigms.md) 与 [Ch10: 高层规划](../guide/ch10-planning.md)，是模块化代码生成路线的集大成之作。
- **前后演进脉络**：
  - 同代平行对照：[ProgPrompt](/papers/progprompt/) 强调将世界物体列表与前提断言 `assert` 写进计划函数做失败恢复；[LLM+P](/papers/llm-plus-p/) 则让 LLM 生成 PDDL 问题文件交由经典搜索规划器求最优解；
  - 交互工程扩展：[ChatGPT for Robotics](/papers/chatgpt-for-robotics/) 在高层函数库之上引入多轮对话纠错与人在环（Human-on-the-loop）安全审查；[GenSim](/papers/gensim/) 把 CaP 的代码生成能力反转用于离线批量合成百余个 Ravens 仿真训练任务；
  - 向三维稠密几何升级：为打破手写 `put_first_on_second` 原语无法避开中途动态障碍与表达连续空间偏好的瓶颈，同一团队次年推出 [VoxPoser](/papers/voxposer/)——让 LLM 写代码直接在三维体素网格上绘制连续亲和力场与避障代价场。

---

## 原文信息

- **标题**：Code as Policies: Language Model Programs for Embodied Control
- **作者**：Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, Andy Zeng（Robotics at Google）
- **发表**：ICRA 2023（arXiv: [2209.07753](https://arxiv.org/abs/2209.07753)）
- **项目主页**：[https://code-as-policies.github.io](https://code-as-policies.github.io)

```bibtex
@inproceedings{liang2023code,
  title     = {Code as Policies: Language Model Programs for Embodied Control},
  author    = {Liang, Jacky and Huang, Wenlong and Xia, Fei and Xu, Peng and Hausman, Karol and Ichter, Brian and Florence, Pete and Zeng, Andy},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2023}
}
```
