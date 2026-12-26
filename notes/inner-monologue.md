---
title: "Inner Monologue: Embodied Reasoning through Planning with Language Models"
slug: inner-monologue
topic: planning
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/inner-monologue/paper.md
venue: CoRL
year: 2022
era: founder
num: 76
generated_at: 2026-06-25
---

# Inner Monologue: Embodied Reasoning through Planning with Language Models

## 核心贡献（TL;DR）

[SayCan](/papers/saycan/) 虽然用可供性价值函数评估了动作执行前的可行性，但一旦动作开始执行便退化为步间开环——夹爪手滑抓空或有人半途移走目标物体时，语言模型毫不知情，只会按原剧本盲目往下走。Inner Monologue 提出在不微调任何大模型权重的前提下，将**动作执行成败检测（Success Detection）、被动场景状态描述（Passive Scene Description）与主动视觉/人工问答（Active Scene Description）统一转写为自然语言文本流**，实时追加回 LLM 提示词形成连续“内心独白”，在真实厨房对抗干扰测试中将任务成功率从开环 SayCan 的 $4.2\\%$ 提升至 $50.9\\%$（全场景总成功率从 $30.8\\%$ 翻倍至 $60.4\\%$）。

---

## 场景与核心痛点

真实物理操作充满随机扰动与状态跳变：机械臂伸手抓可乐罐时吸盘漏气滑脱了、抽屉拉了一半卡住了，或者用户在机器人转身时改口说“算了，给我换瓶无糖的”。

此前基于 LLM 的任务规划器（如 Zero-Shot Planner 与原版 SayCan）存在共同的结构缺陷——**信息流是单向开环的**：
- SayCan 在第 $t$ 步传给 LLM 的历史序列 $h _ {t-1} = (\ell _ {\pi _ 1}, \dots, \ell _ {\pi _ {t-1}})$ **默认前 $t-1$ 步全部执行成功**；
- 一旦第 $2$ 步 `pick up the coke` 实际抓空，历史记录里依然写着“已拿起可乐”，第 $3$ 步 LLM 必然输出 `bring it to user`，于是机器人举着空夹爪走到人面前交差。

Inner Monologue 要解决的核心工程问题是：**如何在不重训多模态大模型的前提下，把异构视觉感知器、底层控制器成败信号和人类交互反馈无缝接入语言规划闭环？**

![Figure 1：Inner Monologue 闭环总览——将场景描述器、成功检测器与人类反馈全部转成自然语言注入 LLM 上下文，使机器人在夹爪打滑、抽屉受阻或人为蓄意挪走物体时能实时重试或重规划](../papers/inner-monologue/images/img_000.jpg)

---

## 方法拆解

Inner Monologue 的核心设计哲学是**“自然语言即通用传感器总线”**：不对视觉特征和文本特征做底层张量融合，而是用现成感知模块把物理事件翻译成结构化英文短句，按时间步交替拼接到同一段上下文提示词中。

### 1. 闭环提示词状态转移形式化

设用户初始指令为 $i$，预训练底层技能库为 $\Pi = \lbrace \pi _ 1, \dots, \pi _ K \rbrace$（对应技能描述 $\ell _ \pi$）。在决策步 $t$，系统维护的上下文序列 $\mathcal{H} _ t$ 不再只是理想动作列表，而是包含每一步真实环境文本反馈 $o _ k$ 的完整交互轨迹：

$$\mathcal{H} _ t = \left( i,\; a _ 1, o _ 1,\; a _ 2, o _ 2,\; \dots,\; a _ {t-1}, o _ {t-1} \right)$$

其中 $a _ k = \ell _ {\pi _ k}$ 为第 $k$ 步执行的技能文本，$o _ k = \text{concat}(o _ k^{\text{succ}}, o _ k^{\text{scene}}, o _ k^{\text{human}})$ 为执行后采集到的多源环境反馈字符串。

- **在纯生成式桌面设置（InstructGPT）中**：下一步动作与显式思维链（`Robot thought:`）直接由条件自回归采样给出，$a _ t \sim P _ {\text{LM}}(\cdot \mid \mathcal{E} _ {\text{few-shot}}, \mathcal{H} _ t)$；
- **在结合可供性的真实厨房设置（PaLM 540B + SayCan）中**：保留可供性乘积决策公式，但把语言模型的条件上下文替换为带真实反馈的 $\mathcal{H} _ t$：

  $$\pi _ t^{\ast} = \arg\max _ {\pi \in \Pi} \left[ P _ {\text{LM}}(\ell _ \pi \mid \mathcal{H} _ t) \cdot V^\pi(s _ t) \right]$$

### 2. 三类环境语言反馈分类学

论文将物理环境回传给规划器的文本信号严格解耦为三个正交维度，以便逐项消融它们的信息增益：

![Figure 2：三类文本反馈机制对比——Success Detection 提供动作级二值成败校验，Passive Scene Description 每步自动刷新可见物体与已完成子目标，Active Scene Description 允许 LLM 主动向人类或 VQA 模型发问消歧](../papers/inner-monologue/images/img_001.jpg)

| 反馈类别 | 触发时机与底层数据源 | 注入 Prompt 的文本格式示例 | 修补的规划盲区 |
|---------|--------------------|--------------------------|--------------|
| **1. Success Detection（成功检测）** | 每步技能结束后自动触发（仿真读真值；真实桌面看 MDETR 检测框位移启发式；真实厨房跑动作前后图像对分类网络） | `Success: False` / `Success: True` | 解决**动作执行失败不自知**（看到 `False` 自动触发原地重试或换技能） |
| **2. Passive Scene Description（被动场景描述）** | 每步自动触发（MDETR 开放词汇检测器列物体 `Object`，或任务完成度判别器列子目标 `Scene`） | `Scene: I see coke, lime soda.` 或 `Completed: ['Red block in bowl']` | 解决**环境动态突变与长程进度迷失**（物体被人拿走后列表消失，立即放弃原目标改计划） |
| **3. Active Scene Description（主动场景查询）** | LLM 判断信息不足时主动生成 `Robot Ask:` 前缀语句，路由给现场人类或 VQA 模型作答 | `Robot Ask: Which drink do you want?` $\to$ `Human: Something without caffeine.` | 解决**指代模糊与部分可观测盲区**（按需获取语义澄清或被遮挡状态） |

结合 `Robot thought:` 思维链行，一段在外部重物干扰下动态改计划的真实上下文数据流如下：

```text
Human: Put two blocks inside the purple bowl.
Scene: Objects = [red block, purple block, blue block, purple bowl]
Robot thought: I need to put two blocks into the purple bowl. Start with red block.
Robot action: Pick the red block and place it in the purple bowl.
Scene: Completed ['Red block is in purple bowl.']
Robot thought: One more block is needed. Try the purple block.
Robot action: Pick the purple block and place it in the purple bowl.
Scene: Failed! The purple block is too heavy to be picked up.
Robot thought: Purple block cannot be moved. I should pick the lighter blue block instead.
Robot action: Pick the blue block and place it in the purple bowl.
Scene: Completed ['Red block is in purple bowl.', 'Blue block is in purple bowl.']
Robot thought: Two blocks are now in the purple bowl. Task finished.
Robot action: Done.
```

### 3. 三套异构物理与仿真平台验证

为证明“文本反馈总线”独立于具体大模型型号和底层控制栈，论文刻意在三套软硬件完全异构的系统上实例化同一套循环：

![Figure 3：三套异构实例化系统——顶部为 Ravens/CLIPort 仿真桌面重排（InstructGPT），中部为 UR5e + RealSense + MDETR 零训练吸盘真机桌面操作（InstructGPT），底部为 Everyday Robots + PaLM 540B + RL 可供性策略的真实厨房移动操作](../papers/inner-monologue/images/img_002.jpg)

---

## 关键实验与消融结论

### 1. 仿真桌面重排（Table 1，注入像素/热图/放置高斯噪声测试抗扰泛化）

| 方法变体 | Seen 已知任务平均成功率 | Unseen 未见任务平均成功率 | 典型未见任务 `mismatched bowls` |
|---------|-----------------------|-------------------------|-------------------------------|
| CLIPort（纯端到端模仿学习 + 真值终止） | ~15% | 0.0% | 0.0%（完全无法泛化到颜色错配新规则） |
| LLM + Object（仅初始看一眼物体，开环） | ~58% | ~35% | 62.0% |
| **IM: Object + Success（闭环重试）** | ~61% | ~43% | 76.0% |
| **IM: Object + Scene（闭环物体 + 进度）** | **~68%** | **~50%** | **86.0%** |

### 2. UR5e 真实桌面操作（Table 2，无 Oracle，全靠 MDETR 真实带噪视觉检测 + 人为注入 $\sigma=4\text{ mm}$ 动作误差）

| 方法变体 | 三块积木堆叠 (`3-block stacking`) | 水果分类 (`Sort fruits`) | 真机总成功率 |
|---------|---------------------------------|-------------------------|------------|
| LLM + Object（开环单次生成） | 20% | 20% | 20% |
| IM: 仅闭环刷新 Object 列表 | 40% | 50% | 45% |
| IM: 仅闭环 Success 成败检测 | 40% | 40% | 40% |
| **IM: Object + Success 双反馈联合** | **100%** | **80%** | **90%** |

注意这组极具启发性的超线性叠加效应：单加 Object（$45\\%$）只解决了“积木被机械臂挡住后重新露出来”的可见性问题，单加 Success（$40\\%$）只解决了“吸盘没吸稳重试”的问题；两者合在一起直接冲到 **$90\\%$（开环基线的 $4.5$ 倍）**，证明感知状态更新与动作结果校验在物理闭环中缺一不可。

### 3. 真实厨房移动操作与人为对抗干扰（Table 3，共 120 次真机试验）

测试中途人为制造恶劣扰动（伸手打掉夹爪里的可乐罐、趁机器人移动时把海绵挪走、强行关上刚拉开的抽屉）：

| 方法变体（均基于 PaLM 540B + 可供性评分） | 无外部干扰成功率 | **有人为对抗干扰成功率** | 全部 120 次综合成功率 |
|----------------------------------------|----------------|------------------------|---------------------|
| **SayCan（步间开环基线）** | 61.1% | **4.2%**（一遇干扰近乎全军覆没） | 30.8% |
| **IM: 仅加视觉 Success 检测** | 65.3% | 31.5% | 48.7% |
| **IM: Object + Success 完整闭环** | **83.3%** | **50.9%**（抗扰能力提升 **12 倍**） | **60.4%** |

此外，在零微调条件下，加入 `Robot thought:` 的提示结构还自然表现出了**中文指令零样本跨语种规划、重物抓不动时自主替换可行子目标、拼写错误鲁棒纠偏**等五类未在少样本示例中显式教学的推理行为。

---

## 失效边界与工程代价

1. **假阳性成功检测（False Positive）引发连锁雪崩**：所有感知反馈都被硬二值化为绝对肯定的文本 `Success: True` 或 `False`，完全丢失了检测器置信度。实验表明，一旦视觉成功检测器误报 `Success: True`（实际没抓上来却判为成功），LLM 就会在错误的信念状态上继续往下推进，后续步骤全盘跑偏；反之持续假阴性则会把机器人卡死在原地无限重试。
2. **Oracle 场景描述器的落地折扣**：在仿真和真实厨房实验中，精细的子目标进度描述或复杂物体列表部分依赖仿真脚本或人工辅助（论文附录 Table 5 显示换成纯学习型场景描述网络后成功率明显回落）——“把连续微妙的物理接触状态翻译成几句英文”本身存在严重的信息有损压缩。
3. **步间串行阻塞与上下文窗口膨胀**：反馈只在整个原子技能（耗时数秒）跑完后才触发一次，属于**秒级步间闭环**而非毫秒级步内伺服纠偏；且随着重试次数增加，不断追加的 `Action / Success / Scene / Thought` 文本令单任务 token 消耗随步数二次方累积（这也是后续 [Tree-Planner](/papers/tree-planner/) 着力压缩的痛点）。
4. **底层技能天花板不变**：与 SayCan 一样，LLM 只能重新排列或重试既有技能库中的动作，无法修补底层策略本身抓不起异形滑腻物体的控制缺陷。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch10: 高层规划](../guide/ch10-planning.md)，与 [SayCan](/papers/saycan/)（物理可供性先验）、[Code as Policies](/papers/code-as-policies/)（代码组合表达力）共同构成 2022 年大模型机器人规划的三块基石。
- **技术演进坐标**：
  - 向纯智能体领域外溢：本文提出的 `Thought → Action → Observation` 语言闭环早于 NLP 社区著名的 ReAct（2022.10）三个月，直接奠定了现代 Tool-use / Web / 游戏 Agent（如 Voyager）的标准循环骨架；
  - 向原生多模态演进：为了消除“视觉模型先转英文字符串再喂给盲人 LLM”的翻译瓶颈，同一核心团队半年后推出 [PaLM-E](/papers/palm-e/)，把图像特征与连续状态向量直接作为多模态句子token注入大模型，并最终演进为 [RT-2](/papers/rt-2/) 与 [LoHoVLA](/papers/lohovla/)（在单一 VLA 内部显式预测子任务并设失败重试阈值 $K$）。

---

## 原文信息

- **标题**：Inner Monologue: Embodied Reasoning through Planning with Language Models
- **作者**：Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, Pierre Sermanet, Noah Brown, Tomas Jackson, Linda Luu, Sergey Levine, Karol Hausman, Brian Ichter（Robotics at Google）
- **发表**：CoRL 2022（arXiv: [2207.05608](https://arxiv.org/abs/2207.05608)）
- **项目主页**：[https://innermonologue.github.io](https://innermonologue.github.io)

```bibtex
@inproceedings{huang2022inner,
  title     = {Inner Monologue: Embodied Reasoning through Planning with Language Models},
  author    = {Huang, Wenlong and Xia, Fei and Xiao, Ted and Chan, Harris and Liang, Jacky and Florence, Pete and Zeng, Andy and Tompson, Jonathan and Mordatch, Igor and Chebotar, Yevgen and Sermanet, Pierre and Brown, Noah and Jackson, Tomas and Luu, Linda and Levine, Sergey and Hausman, Karol and Ichter, Brian},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022}
}
```
