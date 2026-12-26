# Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue

> Part 3: 核心主线精读
> 前置章节：[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](ch09-blip2-llava.md)
> 后续章节：[Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](ch11-rt1-rt2.md)

---

有了大语言模型（LLM）与视觉语言模型（VLM）后，最直接的工程问题是：**如何让一个只读过互联网文本、从未接触过物理力学的语言模型，安全地指挥一台 20 公斤重的真实机械臂？**

在端到端 VLA（[Ch11](ch11-rt1-rt2.md)）诞生之前，2022—2023 年最具代表性的路线是**分层模块化规划**：保持底层预训练控制技能（强化学习策略或运动规划原语）不动，把 LLM 架在顶层充当符号任务规划器。本章拆解这条路线上的三篇奠基工作——**SayCan**（价值函数可行性接地）、**Code-as-Policies**（程序合成与几何组合）与 **Inner Monologue**（多源语言反馈闭环），推演它们的联合评分数学机制，并点明所有高层开环/半闭环规划在接触密集操作上的共同死穴。

---

## 1. 核心矛盾：语言模型的“悬空规划”与传统 TAMP 的脆弱性

在 LLM 介入前，机器人高层任务规划主要依赖 **TAMP（Task and Motion Planning，任务与运动联合规划）**，即用 PDDL 等形式化谓词逻辑手工定义世界状态（如 `On(Apple, Table)`、`HandEmpty`）与每个动作的前置条件/后置效果，再通过符号搜索求解动作序列。TAMP 拥有严格的逻辑完备性保证，但面临两个工程死结：
1. **开放语义与模糊指令失效**：用户说“我刚运动完，帮我拿点健康的补给”（SayCan 原文测试题）或“桌面洒了饮料帮我收拾”，PDDL 无法从常识推断“运动完的健康补给 = 水 + 苹果（而非可乐 + 薯片）”；
2. **闭世界假设易碎**：任何未提前写入谓词表的物体或状态变化都会导致搜索器直接报错无解。

直接换用大语言模型（如 PaLM-540B 或 GPT-4）虽能解决开放常识拆解，却会立刻掉进**物理失接地（Ungrounded Generation）**陷阱。给未接地的 LLM 输入 `"I spilled my drink, can you help?"`，它会输出 `"I can vacuum that up for you"` 或 `"Use a paper towel to wipe the floor"`——语法与生活常识满分，但现场这台单臂轮式机器人**既没有吸尘器，台面上也没有纸巾（只有一块海绵），更可能正站在离厨房三米远的走廊里够不着任何东西**。

要把 LLM 的常识转化成真机可执行序列，必须解决三层接地约束：
- **能力与环境接地（SayCan）**：候选动作必须在当前物理状态 $s_t$ 下够得着、抓得稳；
- **几何与逻辑组合接地（Code-as-Policies）**：支持带空间坐标算术、循环与条件分支的新技能组合，而非死选固定菜单；
- **执行状态闭环接地（Inner Monologue）**：底层抓取滑脱或目标被遮挡时，高层必须收到失败状态并重规划。

```text
用户自然语言指令 l ("我把饮料洒了，帮我收拾")
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ 高层符号规划层 (LLM Planner, ~0.1–0.5 Hz)                          │
│  ├─ SayCan          : argmax [ p_LLM(技能|指令) × V^π(技能|状态) ] │
│  ├─ Code-as-Policies: 生成带坐标计算与循环的 Python 策略代码       │
│  └─ Inner Monologue : 每步追加 [场景描述 + 成败检测] 文本重规划    │
└───────────────────────────────┬───────────────────────────────────┘
                                │ 离散技能 ID c_t 或 API 调用 place(x, y, z)
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│ 底层技能执行层 (BC / RL 预训练策略 或 传统 IK + 轨迹跟踪, 10–500 Hz)│
└───────────────────────────────────────────────────────────────────┘
```

---

## 2. SayCan：语言有用性 $\times$ TD 价值函数可供性

**SayCan**（*Do As I Can, Not As I Say: Grounding Language in Robotic Affordances*，Ahn et al., CoRL 2022）在 Google Everyday Robots 移动单臂机器人上预置了一套有限技能库 $\Pi = \lbrace c_1, c_2, \dots, c_K \rbrace$（原文共 **$K = 551$ 个离散技能**，覆盖 `pick`、`place`、`find`、`go to`、`put on top`、`open/close` 等 7 大族），每个技能 $c_i \in \Pi$ 绑定三样东西：
1. 一句固定格式的英文短标签 $\ell_{c_i}$（如 `"pick up the sponge"`）；
2. 一个底层视觉闭环控制策略 $\pi_{c_i}(a \mid s)$（原文以 BC-Z 行为克隆策略为主执行器）；
3. 一个**可供性价值函数（Affordance Value Function）** $V^{\pi}(c_i \mid s_t) \in [0, 1]$，估计在当前视觉与本体状态 $s_t$ 下启动技能 $c_i$ 最终成功完成的概率。

### 2.1 联合概率分解公式（原文 Section 3 & Algorithm 1）

给定高层语言指令 $l$、当前环境状态 $s_t$ 以及此前已选择的技能历史 $c_{< t} = (c_1, \dots, c_{t-1})$，我们真正想最大化的是“在状态 $s_t$ 执行技能 $c_i$ 能切实推进高层指令 $l$”的联合成功事件（记为二元随机变量 $e_l = 1$）。

令 $e_{c_i} \in \lbrace 0, 1 \rbrace$ 表示底层技能 $c_i$ 本身在物理世界中是否执行成功。假设：
1. 若底层技能物理执行失败（$e_{c_i} = 0$），则推进任务概率为 $0$；
2. 若底层技能执行成功（$e_{c_i} = 1$），该技能在语义上恰好是完成指令 $l$ 正确下一步的条件概率由语言模型给出：$p_{\text{LLM}}(c_i \mid l, c_{< t})$。

按全概率公式展开，即可导出 SayCan 的**乘性联合评分公式**：

$$\pi(c_i \mid s_t, l, c_{< t}) \propto \underbrace{p_{\text{LLM}}(c_i \mid l, c_{< t})} _ {\text{Say：任务语义合理性}} \cdot \underbrace{V^{\pi}(c_i \mid s_t)} _ {\text{Can：当前状态物理可行性}}$$

每一步 $t$ 遍历全部候选技能（含终止技能 `"done"`），取乘积最大者下发执行：

$$c_t^{\ast } = \arg\max_{c_i \in \Pi \cup \lbrace \text{done} \rbrace} \Big[ p_{\text{LLM}}(c_i \mid l, c_{< t}) \cdot V^{\pi}(c_i \mid s_t) \Big]$$

执行完 $c_t^{\ast }$ 后，把对应文本 `"t. <skill description>"` 追加进对话提示词，采集新状态 $s_{t+1}$ 进入第 $t+1$ 轮打分，直至选中 `"done"`。

#### 公式两项在计算图里到底怎么算？

1. **$p_{\text{LLM}}(c_i \mid l, c_{< t})$（受限候选打分，而非自由生成）**：
   自由采样 LLM 极易生成技能库外的不合法动词。SayCan 固定前缀提示（如 `"User: I spilled my drink, can you help?\nRobot: I would: 1. "`），把每个候选技能标签 $\ell_{c_i} = (w_1, \dots, w_M)$ 拼在后面做一次 Teacher-Forcing 前向传播，累乘其条件词元概率：

   $$p_{\text{LLM}}(c_i \mid l, c_{< t}) = \prod_{m=1}^{M} p_{\text{LM}}\big(w_m \mid \text{prompt}(l, c_{< t}), w_{< m}\big)$$

2. **$V^{\pi}(c_i \mid s_t)$（稀疏奖励 TD 价值函数即物理成功概率）**：
   为什么强化学习里的价值函数能直接当概率乘？SayCan 在底层多任务强化学习（MT-Opt）中定义了**无折扣（或 $\gamma \approx 1$）稀疏终点奖励**：技能成功完成时终点 $r_T = 1$，失败及所有中间步 $r = 0$。在此定义下，从状态 $s_t$ 出发沿策略 $\pi_{c_i}$ 演化的状态价值函数期望，在数学上**严格等于该技能的伯努利成功完成概率**：

   $$V^{\pi}(c_i \mid s_t) = \mathbb{E} _ {\tau \sim \pi_{c_i}}\left[\sum_{k=t}^{T} r_k \middle| s_t\right] = 1 \cdot P(\text{技能 } c_i \text{ 成功} \mid s_t) + 0 \cdot P(\text{失败} \mid s_t) = p(e_{c_i}=1 \mid s_t) \in [0, 1]$$

   实际训练时，网络以当前相机图像 $I_t$、本体状态与冻结句子编码器提取的技能描述向量为输入，通过时序差分（TD Backup）回归 $V^{\pi}$。当视野里根本没有海绵或距离超出机械臂工作空间时，$V^{\pi}(\text{"pick up the sponge"} \mid s_t) \to 0$。

### 2.2 最小数值算例：Affordance 如何否决“语言满分但够不着”的技能

设用户指令 $l =$ `"I spilled my drink, can you help?"`（我把饮料洒了，帮我一下），当前时刻 $t=1$，**机器人正停在吧台一侧：手边 $30\text{ cm}$ 处摆着一罐可乐，但擦桌用的海绵远在另一头的水槽旁（不在当前相机视野内）**。

考察技能库中最具代表性的 3 个候选技能，分别读取 PaLM 的语言打分与视觉价值网络输出：

| 候选技能 $c_i$ | 语言合理性 $p_{\text{LLM}}(c_i \mid l)$ | TD 物理价值 $V^{\pi}(c_i \mid s_1)$ | 联合未归一化得分 $p_{\text{LLM}} \cdot V^{\pi}$ | 归一化选择概率 $\pi(c_i \mid s_1, l)$ | 物理仲裁机制解释 |
| --- | --- | --- | --- | --- | --- |
| $c_1$: `"pick up the sponge"` | **0.52**（最高） | **0.04**（视野无海绵，够不着） | $0.52 \times 0.04 = 0.0208$ | $5.8\%$ | **被 Affordance 一票否决**：语言上最直奔主题，但机械手当前抓不到，避免空抓 |
| $c_2$: `"find a sponge"` | 0.35（次高） | **0.88**（底盘可自由导航搜寻） | $0.35 \times 0.88 = \mathbf{0.3080}$ | **86.4%（胜出）** | 语义相关且当前物理可执行，驱动底盘先去找海绵 |
| $c_3$: `"pick up the coke can"` | **0.03**（语义无关） | **0.92**（可乐就在手边极易抓） | $0.03 \times 0.92 = 0.0276$ | $7.8\%$ | **被 LLM 一票否决**：虽然伸手就能抓，但拿可乐对擦桌子毫无帮助 |

（注：三项未归一化得分之和为 $0.0208 + 0.3080 + 0.0276 = 0.3564$，归一化后 $\pi(c_2 \mid s_1, l) = 0.3080 / 0.3564 \approx 86.4\%$。）

第 1 步执行完 $c_2$（底盘导航到水槽边，海绵进入相机抓取视野）后，状态更新为 $s_2$：此时 $V^{\pi}(\text{"pick up the sponge"} \mid s_2)$ 从 $0.04$ 跃升至 **$0.86$**，而历史提示更新为 `"1. find a sponge, 2."` 后 $p_{\text{LLM}}(\text{"pick up the sponge"} \mid l, c_1)$ 升至 **$0.68$**，乘积 $0.68 \times 0.86 = 0.5848$ 顺理成章拿下第 2 步！

**乘性形式 vs 加性形式的本质差异**：如果误把评分设计成相加 $p_{\text{LLM}} + V^{\pi}$，算例中的 $c_3$（$0.03 + 0.92 = 0.95$）就会压倒一切——机器人会变成一个“什么好抓就乱抓什么”的多动症系统；乘积相当于逻辑“与门（AND）”，任何一端趋近 $0$ 都会直接把总分清零。

### 2.3 原论文实验基准与隐藏数学缺陷

在 **101 个厨房真实长程任务**（`papers/saycan/paper.md` Section 5.1, Table 2）上：
- **PaLM-SayCan** 取得 **84% 规划成功率（Plan Success）** 与 **74% 真机执行成功率（Execution Success）**（迁移至全新真实办公厨房后，规划与执行分别为 81% 与 60%）；
- **去掉价值函数接地（No VF，纯靠 $p_{\text{LLM}}$ 选最大）**：规划成功率从 **84% 跌至 67%**；而跳过 LLM、直接把高层抽象指令喂给底层行为克隆策略（BC-NL），成功率为 **0%**；
- **误差归因（Section 5.1）**：总失败案例中 **65% 源于 LLM 规划失误**（尤其是长序列提前输出 `done` 以及对“拿一个**不是**苹果的零食”这类否定句失灵），**35% 源于底层可供性误判或执行失败**。

同时要注意 SayCan 评分公式在工程实现上的两个**概率校准隐患**：
1. **词元长度偏置**：$p_{\text{LLM}}$ 是子词概率连乘，长描述技能（如 `"put the coke can in the top drawer"`，8 个词）天然比短描述（`"done"`，1 个词）多乘几次小于 1 的数，需做长度归一化或精心对齐标签句式；
2. **每步 $K$ 次评分的推理开销**：551 个候选技能意味着每决策一步都要对 551 条后缀算对数似然并查询 551 个技能价值（尽管前缀 KV Cache 可共享，技能库扩展到数千项时延迟仍线性恶化）。

---

## 3. Code-as-Policies 与 Inner Monologue：补齐组合性与状态反馈

SayCan 只能从写死的 551 道“固定菜单”里一步步点单，既写不出循环和几何坐标偏移，也不知道上一步抓没抓稳。同期两项工作分别向这两个方向突围：

### 3.1 Code-as-Policies（CaP）：用 Python 程序合成替代离散菜单

**Code-as-Policies**（*Code as Policies: Language Model Programs for Embodied Control*，Liang et al., ICRA 2023）的核心观察是：代码大模型（Codex / GPT-4）不仅能续写自然语言，还能直接把自然语言指令编译成**调用感知 API 与控制 API 的可执行 Python 函数（Language Model Programs, LMPs）**。

```python
# Few-shot 提示暴露底层感知与动作原语 API:
# get_obj_names() -> list[str]; get_obj_pos(name) -> np.ndarray([x, y, z])
# put_first_on_second(arg1, arg2); goto_pos(xyz)

# 用户新指令: "把所有积木排成一排，每个间隔 8cm，放在蓝碗右侧 10cm 处"
bowl_pos = get_obj_pos("blue bowl")
blocks = [name for name in get_obj_names() if "block" in name]
for idx, block in enumerate(blocks):
    target_xyz = bowl_pos + np.array([0.10 + 0.08 * idx, 0.0, 0.02])
    put_first_on_second(block, target_xyz)   # 直接做精确的连续向量算术与变长 for 循环
```

CaP 还引入了**分层递归代码生成（Hierarchical Code-Gen）**：当顶层生成的代码调用了一个尚未定义的辅助函数（如 `parse_position("topmost block")` 或 `make_square(size, center)`）时，系统自动扫描 AST（抽象语法树）捕获未定义符号，再次调用 LLM 即时补全该子函数实现。

**原论文实证（`papers/code-as-policies/paper.md` Table III，每类 50 次试验）**：在最具挑战性的**未见属性 + 未见指令（UA-UI）**泛化测试中：
- 端到端监督模型 **CLIPort** 直接崩溃至 **0.00%（长时序任务）** 与 **0.01%（空间几何任务）**；
- 纯自然语言规划器（NL Planner）在长时序上为 **64.00%**，面对需要数值坐标计算的空间几何任务则根本无法表达（**N/A**）；
- **CaP** 在两项上分别拿到 **80.00%（长时序）** 与 **62.00%（空间几何）**。

但 CaP 付出的代价同样沉重：**LLM 在写代码时“看不见”真实三维碰撞体**——它常写出 `target_xyz = plate_pos` 却漏加盘沿高度偏置导致机械臂砸盘子，且整段 `for` 循环一旦生成便**一次性开环跑完**，中途任何一步抓空都无法自检。

### 3.2 Inner Monologue：把物理反馈翻译成文本注入上下文闭环

**Inner Monologue**（*Embodied Reasoning through Planning with Language Models*，Huang et al., CoRL 2022）针对开环盲区，在每执行完一个底层动作原语后，将三类环境观测自动转写成自然语言句子追加回 LLM 的对话上下文：
1. **成败检测（Success Detection）**：由分类器、夹爪力矩/行程阈值或目标框启发式判定刚刚那步技能是否成功，注入 `"Action was not successful."`；
2. **被动/主动场景描述（Scene / Object Description）**：由开放词表检测器（如 MDETR）或 VQA 模型实时汇报当前桌面可见物体清单及遮挡变化；
3. **人类交互纠正（Human Feedback，可选）**：允许操作员插话修正目标指代。

**原论文实证（`papers/inner-monologue/paper.md` Section 4.2, Table 2）**：在真实 UR5e 桌面整理任务（完成 3 块积木堆叠 + 按常识把水果和调料瓶分盘）中，作者故意向底层吸盘动作注入标准差 $\sigma = 4\text{ mm}$（截断于 $2\sigma$）的高斯位置噪声模拟抓取失误：
- 仅在开局跑一次目标检测的**开环 LLM 基线**：总成功率仅 **20%**（初始被挡住的积木漏检 + 抓空后不重试）；
- 只加实时物体识别反馈（`+Object`）：升至 **45%**；只加成败检测（`+Success`）：升至 **40%**；
- 两者结合的完整 **Inner Monologue（`Object + Success`）**：总成功率跃升至 **90%**（单靠闭环文本重规划挽回了 $+70$ 个百分点的物理噪声损失）。

### 3.3 三种高层模块化方案横向对照

| 对比维度 | SayCan (CoRL 2022) | Code-as-Policies (ICRA 2023) | Inner Monologue (CoRL 2022) |
| --- | --- | --- | --- |
| **动作输出接口** | 从固定技能表 $\Pi$（551 项）选 1 项 | 生成含 API 调用、算术与循环的 Python 代码 | 技能选择 + 每步语言状态反馈循环 |
| **物理接地锚点** | 预训练 RL 稀疏奖励 TD 价值函数 $V^{\pi}(c \mid s)$ | 视觉检测器输出的 3D 包围盒坐标 + 运动原语 | 成败检测器 + 实时物体检测/VQA 文本流 |
| **空间算术与新逻辑组合** | 不支持（受限于预设技能枚举） | **强**（支持任意 `numpy` 几何运算与控制流） | 弱（仍受底层离散技能集合约束） |
| **执行失误在线恢复** | 弱（无显式成败反馈，易空手继续下一步） | 无（脚本生成后开环顺序执行） | **强**（检测到 `not successful` 自动重试或换策略） |
| **单步规划开销与瓶颈** | 需遍历全部候选技能打分 | 1 次代码生成，但受限于手写 API 抽象粒度 | 上下文随重试轮数膨胀，受感知转写误报牵连 |

---

## 4. 失效边界：高层规划在接触密集任务上的根本死穴

为什么 Google DeepMind 团队在做出 SayCan 和 Inner Monologue 仅一年后，就转身在 RT-2（[Ch11](ch11-rt1-rt2.md)）里彻底抛弃了“LLM 高层符号规划 + 独立底层策略”的双层割裂架构？因为这套范式在面对真实物理接触任务（Contact-Rich Manipulation）时存在**三个无法靠提示工程修补的结构性死穴**：

### 4.1 符号接口的“带宽坍缩”（文字传不过去连续几何与接触力）

一张 $300 \times 300 \times 3$ 的相机画面包含 $2.7 \times 10^5$ 个连续像素值，编码了杯把的朝向角、洗碗机上层隔栏 $12\text{ cm}$ 的狭窄倾角间隙、海绵表面湿滑形变以及周围杂物的精细轮廓。而在模块化架构里，高层与底层之间只隔着**一条几个单词的字符串**（`"place mug on top rack"`）或**一个三维质心点** `[x, y, z]`。

一旦任务动作取决于**视觉细节与电机轨迹的实时紧耦合**——例如：
- 把铲子以 $15^{\circ}$ 倾角贴着锅底滑入煎蛋下方（[Ch12](ch12-openvla-vlas-mla.md) MLA 实验任务）；
- 把异形插头对准插座倒角边微调姿态边柔顺压入；
- 用抹布擦拭曲面并根据反光判断哪块还没擦净；

语言符号根本报不出连续的六维位姿轨迹与力矩变化率，高层再聪明也只能干瞪眼，全部压力又退回给那个不懂全局语义的底层死板原语。

### 4.2 “技能内开环”的时间尺度断层

即便是闭环的 Inner Monologue，它的反馈闭环也只发生在**两个宏技能交界处**（周期通常为 $3\text{--}10\text{ 秒}$，等效闭环频率 $0.1\text{--}0.3\text{ Hz}$）。在底层执行 `pick_up("glass_cup")` 的这 5 秒钟内，高层大模型处于完全失明状态：如果第 $1.2\text{ s}$ 杯子发生微滑移或碰倒了旁边的醋瓶，必须等待整个原语超时宣告失败、再转写成文本发给 LLM 反思——此时杯子早已摔碎在地。

### 4.3 感知转写级联误差与技能库天花板

Inner Monologue 与 CaP 高度依赖外置检测器（如 MDETR/ViLD）把画面转成文本列表或坐标：只要检测器漏检了半遮挡物体，或者成败分类器把“苹果掉在碗外紧贴碗沿”误判为“在碗内（成功）”，高层 LLM 就会基于错误事实做出完全荒谬的决策；同时，只要用户下达一个超越底层原语集合的新动作（如“拧松瓶盖”“把毛巾对折”），无论高层怎么排列组合 `pick` 和 `place`，物理成功率永远是 **$0\%$**。

要打破文字接口的带宽瓶颈与原语集合的天花板，唯一的出路是**消灭中间那层人类自然语言接力棒**——把连续的机器人电机动作直接编码进 Transformer 的词表，让同一个多模态大模型吃进像素与指令、以数赫兹到数十赫兹的频率直接吐出底层控制动作。这就是下一章 **RT-1 与 RT-2** 开启的端到端 VLA 范式。

---

> 前置章节：[Ch09: VLM 地基 (II)——从 BLIP-2 到 LLaVA，给 AI 装上对话能力](ch09-blip2-llava.md)
> 后续章节：[Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](ch11-rt1-rt2.md)
> [返回目录](README.md)

<!-- papers: saycan, code-as-policies, inner-monologue, clip, progprompt, llm-plus-p, palm-e -->
