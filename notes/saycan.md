---
title: "SayCan: Do As I Can, Not As I Say"
slug: saycan
difficulty: ⭐⭐
status: deep-read
task: required
来源: papers/saycan/paper.md
generated_at: 2026-06-25
era: founder
num: 3
topic: planning
year: 2022
venue: CoRL
---

# SayCan: Do As I Can, Not As I Say — Grounding Language in Robotic Affordances

## 核心贡献（TL;DR）

大语言模型（LLM）拥有丰富的日常任务拆解常识，但看不见物理现场，容易下达“去拿吸尘器（现场根本没有）”这类无法执行的空头指令。SayCan 提出用**语言有用性概率 $P _ {\text{LM}}$（Say）与强化学习价值函数评估的物理可行概率 $V^\pi(s)$（Can）逐技能相乘**来逐步选动作，首次在真实办公室厨房用 540B 语言模型驱动移动机械臂完成 101 条长程自然语言指令（规划成功率 $84\\%$，端到端执行成功率 $74\\%$ / 跨真实厨房 $60\\%$）。

---

## 场景与核心痛点

用户对家庭服务机器人随口说一句：“我不小心把可乐洒在桌上了，能帮我处理一下吗？”

要完成这句高层抽象指令，机器人必须跨越**语义规划与物理执行脱节（Grounding Problem，物理接地问题）**的鸿沟：

1. **纯 LLM 零样本规划（只管 Say，不管 Can）**：直接让 GPT-3 或 PaLM 生成文本步骤，它可能会写出 `1. 拿吸尘器吸干液体` 或 `1. 打开洗碗机`——但当前厨房台面上只有一块海绵，或者机械臂手里已经抓着一个罐子根本腾不出手。此外，自由生成的文本很难零误差地映射到机器人底层的控制接口。
2. **纯底层强化学习 / 行为克隆（只管 Can，不懂高层语义）**：通过演示或试错训出的底层策略只认 `"pick up sponge"` 这种固定原子短语，听不懂“我把可乐洒了”与“海绵”之间的因果链条。

SayCan 的解决思路直接命中要害：**把高层规划从“开放文本续写”改成“在固定预训练技能菜单上的联合概率打分”**——只有当大模型认为某技能对推进任务有用，且机器人看着当前摄像头画面确认自己当下真能做成时，该技能才会被选中执行。

![SayCan 总体架构：用户指令输入 LLM 对所有候选技能文本计算语言对数概率（Say），同时当前视觉观测输入各技能对应的价值函数计算当前物理成功率（Can），两者相乘选出最高分技能交由底层策略执行](../papers/saycan/images/img_004.jpg)

---

## 方法拆解

整个系统围绕一个预定义的**底层技能库 $\Pi$** 循环运行，直到选出终止技能 `"done"`。

```text
用户指令 i ("我把可乐洒了，帮帮我") + 已执行技能历史 ℓ_{1:n-1}
       │
       ├─────────────────────────────┐
       ▼                             ▼
[540B PaLM 打分模式 (Say)]    [头顶 RGB 画面 s_n → 价值函数 V^π(s_n) (Can)]
对菜单中全部 551 个技能描述 ℓ_π   评估在当前物理状态 s_n 下执行技能 π
计算条件生成概率 p(ℓ_π | i, ...)  成功抵达终止奖励 1 的期望概率 p(c_π | s_n, ℓ_π)
       │                             │
       └──────────────┬──────────────┘
                      ▼  逐项相乘取最大
       π_n* = argmax_{π ∈ Π} [ p(ℓ_π | i, ℓ_{1:n-1}) · p(c_π | s_n, ℓ_π) ]
                      │
                      ▼
       调用底层 BC/RL 策略执行 π_n* → 更新历史 ℓ_{1:n} → 进入第 n+1 步
```

### 1. 技能库构建（Skill Library $\Pi$）

预先准备 $|\Pi| = 551$ 个短时程原子技能（涵盖拾取 `pick`、放置 `place`、导航 `go to`、开关抽屉 `open/close` 等 7 大类动作与厨房常见物体的组合）。每个技能 $\pi \in \Pi$ 绑定三件套：
- **固定的英文文本标签 $\ell _ \pi$**（如 `"find a sponge"`、`"pick up the sponge"`）；
- **底层执行策略 $\pi(a \mid s, \ell _ \pi)$**：输入机器人头顶 RGB 图像 $s$、本体关节状态与 Universal Sentence Encoder 编码的技能文本向量，输出末端执行器 6-DoF 位姿增量、夹爪开合与底盘移动速度（实际部署采用基于 6.8 万条真机 VR 遥操作轨迹训练的 BC-Z 行为克隆策略）；
- **可供性价值函数 $V^\pi(s)$**：基于 MT-Opt 强化学习（时序差分 TD 学习）在仿真器中训练，并通过 RetinaGAN 图像风格迁移做 Sim-to-Real 适配。

### 2. 任务接地（Say 分数）：强制 LLM 进入候选打分模式

给定用户自然语言指令 $i$ 以及前 $n-1$ 步已选技能的文本历史 $h _ {n-1} = (\ell _ {\pi _ 1}, \dots, \ell _ {\pi _ {n-1}})$，系统构造标准化少样本提示词（如 `Human: ... \n Robot: 1. find a sponge, 2. `），**不让 LLM 自由采样生成 token**，而是将 551 个候选技能短语 $\ell _ \pi$ 逐一拼接到当前位置后，前向计算该短语的条件语言概率：

$$p(\ell _ \pi \mid i, h _ {n-1}) = \prod _ {k=1}^{|\ell _ \pi|} P _ {\text{LM}}\left( w _ k \;\middle|\; i, h _ {n-1}, w _ {<k} \right)$$

这种打分模式（Scoring Mode）带来两个硬保证：第一，输出空间 $100\\%$ 落在机器人拥有的 551 个合法技能加 `"done"` 之内，彻底消灭越界幻觉；第二，为每个候选动作保留了平滑的概率分布而非单一 argmax 文本。

### 3. 世界接地（Can 分数）：稀疏奖励价值函数等价于执行成功率

在强化学习设定中，若将单个技能 $\pi$ 的奖励函数定义为稀疏终止奖励——技能成功完成时给 $r = 1$ 并结束该技能回合，中途每步及超时失败全给 $r = 0$，且折扣因子 $\gamma \to 1$——则该技能从当前视觉状态 $s _ n$ 出发的状态价值函数在数学上精确收敛于**执行成功概率**（即物理可供性 Affordance，$c _ \pi = 1$ 表示物理执行成功）：

$$p(c _ \pi = 1 \mid s _ n, \ell _ \pi) \approx V^\pi(s _ n) = \mathbb{E} _ {\pi}\left[ \sum _ {t=0}^{T} \gamma^t r _ t \;\middle|\; s _ 0 = s _ n \right] \in [0, 1]$$

![价值函数可供性打分可视化：面对同一画面，视野内无苹果时 pick up apple 的价值函数接近 0，而视野正前方的海绵或可打开的抽屉获得高可供性分](../papers/saycan/images/img_014.jpg)

### 4. 联合概率分解与最小手算算例

我们要找在第 $n$ 步令“对完成用户指令 $i$ 真正有效且物理可执行”事件 $c _ i = 1$ 概率最大的技能 $\pi _ n$。按全概率与条件独立近似展开，单步最优决策写为两个分数的直接乘积：

$$\pi _ n^{\ast} = \arg\max _ {\pi \in \Pi} \left[ p(\ell _ \pi \mid i, h _ {n-1}) \cdot p(c _ \pi = 1 \mid s _ n, \ell _ \pi) \right]$$

用一组三候选数值走一遍第 1 步（指令 $i = \text{“洒了可乐，帮我擦干净”}$，机器人此时站在料理台前，台面上只有海绵，没有纸巾，手里为空）：

| 候选技能 $\ell _ \pi$ | 语言概率 $p(\ell _ \pi \mid i)$（Say） | 物理可供性 $V^\pi(s _ 1)$（Can） | 乘积总分 $\text{Say} \times \text{Can}$ | 算例解读 |
|-------------------|------------------------------------|------------------------------|---------------------------------------|---------|
| `"pick up paper towel"` | $0.45$（语义最顺） | $0.02$（画面里根本没纸巾） | $0.009$ | 物理否决：避免去抓空气 |
| `"place sponge on counter"` | $0.01$（还没拿海绵） | $0.01$（夹爪为空） | $0.0001$ | 语义与物理双否决 |
| `"pick up the sponge"` | $0.35$（语义次优合理） | $0.90$（海绵就在夹爪前方） | **$0.315$** | **胜出执行** |

这里必须用**乘法**而非加权加法：若改用算术平均 $(\text{Say} + \text{Can})/2$，第一项 `"pick up paper towel"` 会拿到 $(0.45 + 0.02)/2 = 0.235$ 的虚高分，在许多长尾场景下极易压过语义分稍低但物理可行的真实最优解。乘法实现了严格的逻辑“与门”——任一侧趋近 $0$ 即一票否决。

此外，针对原版打分在否定句（如 `"bring me a drink without caffeine"` 中 `"caffeine"` 词频出现反而拉高可乐概率）上的脆弱性，论文进一步引入思维链提示（Chain-of-Thought，先让 LLM 生成一行 `Explanation:` 推理文本，再进入技能打分循环），有效缓解了词汇表面共现误导。

---

## 关键实验与消融结论

实验在两套物理环境中评测 7 大指令家族共 **101 条自然语言任务**：一套是采集过训练数据的模拟样板厨房（Mock Kitchen），另一套是从未进入训练集的真实办公室厨房（Real Office Kitchen），搭载 Google Everyday Robots 移动单臂机器人（10 台真机历时 11 个月采集 6.8 万条遥操作演示 + 仿真 RL）。

| 实验配置 / 消融变体 | 样板厨房：规划率 | 样板厨房：执行率 | 真实厨房：规划率 | 真实厨房：执行率 | 关键机制结论 |
|-------------------|----------------|----------------|----------------|----------------|-------------|
| **PaLM-SayCan (540B，完整版)** | **84%** | **74%** | **81%** | **60%** | 跨未知真实厨房规划仅掉 3 点，证明语义接地稳健 |
| **No Affordance（去掉 $V^\pi$，纯 LLM）** | 67% | — | — | — | 砍掉物理可行性分暴跌 **17 个百分点** |
| **Generative + 句向量硬匹配** | 74% | — | — | — | 自由生成文本再最近邻匹配技能不如直接菜单打分稳 |
| **FLAN-SayCan (137B)** | 70% | 61% | — | — | 底座语言模型推理能力直接决定规划上限 |
| **PaLM-SayCan (8B)** | 38% | — | — | — | 8B 小模型缺乏长程生活常识，规划接近腰斩 |

![长程多步任务执行序列示意：机器人在真实厨房连续串联导航、寻找、拾取与递送多个原子技能完成抽象人类需求](../papers/saycan/images/img_109.jpg)

从实验数据可以抽出三条硬结论：
1. **大模型规模红利首次传导至真机**：不重训任何一行底层控制网络，仅把语言底座从 PaLM 8B 换成 540B，规划准确率直接从 $38\\%$ 拉升至 $84\\%$。
2. **规划与执行的剪刀差暴露底层控制器短板**：在陌生真实厨房中，规划准确率高达 $81\\%$，但端到端执行率掉到 $60\\%$（落差 $21$ 个百分点），说明单步抓取手滑与移动底盘停靠误差是主要物理瓶颈。
3. **失败归因拆解**：在全部失败案例中，约 **$65\\%$ 源于 LLM 规划失误**（其中最典型的是跨多物体的长程任务做完一半便过早给 `"done"` 打出高分提前收工），**$35\\%$ 源于可供性价值函数失准或底层执行滑脱**。

---

## 失效边界与工程代价

1. **551 技能菜单彻底锁死行为上限**：如果人类要求“把抹布拧干”或“按微波炉加热键”，只要不在预训练的 551 个技能列表里，系统既无法现场合成新轨迹，也无法拒绝，只能强行挑一个乘积相对最高的旧技能误操作。
2. **步间开环，缺乏失败感知（盲目推进）**：每选出一个技能 $\pi _ n^{\ast}$ 执行完后，系统**默认它已经成功**并直接把 $\ell _ {\pi _ n^{\ast}}$ 写进历史提示词 $h _ n$。如果夹爪抓海绵时打滑没抓起来，LLM 毫不知情，下一步仍会继续下令“带着空夹爪去擦桌子”——这一硬伤直接催生了三个月后的续作 [Inner Monologue](/papers/inner-monologue/)。
3. **LLM 仍是“视觉盲人”且单步评分开销线性膨胀**：540B 语言模型完全看不见摄像头像素，复杂空间遮挡关系（“苹果被碗扣住了，得先挪开碗”）无法通过单个标量 $V^\pi(s) \in [0, 1]$ 传回规划层；同时每走一步都要对 $|\Pi| = 551$ 个候选短语做前向评分，技能库扩展到数千项时推理延迟与算力开销显著恶化。
4. **跨场景价值函数重标定脏活**：不同价值函数的原始输出区间常挤压在 $[0.2, 0.5]$ 等非标准范围，换房间光照后需人工做分位数归一化标定才能与语言概率在同一尺度相乘。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch05: 两条技术路线](../guide/ch05-two-paradigms.md) 与 [Ch10: 高层规划](../guide/ch10-planning.md)，是模块化“LLM 高层规划 + 预训练底层技能”范式的奠基标杆。
- **前后演进脉络**：
  - 补闭环反馈：[Inner Monologue](/papers/inner-monologue/) 在每步执行后把成败检测与场景物体列表拼回提示词，修补 SayCan“抓空不自知”的缺陷；
  - 破封闭菜单：[Code as Policies](/papers/code-as-policies/) 与 [VoxPoser](/papers/voxposer/) 让 LLM 直接写带算术与循环的 Python 代码或三维体素代价场，挣脱 551 个固定技能标签的束缚；
  - 破视觉信息窄口：[PaLM-E](/papers/palm-e/) 将图像与状态向量直接注入 562B 语言模型，最终走向 [RT-2](/papers/rt-2/) 与 [OpenVLA](/papers/openvla/) 的端到端动作 token 生成。

---

## 原文信息

- **标题**：Do As I Can, Not As I Say: Grounding Language in Robotic Affordances
- **作者**：Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Daniel Ho, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Eric Jang, Rosario Jauregui Ruano, Kyle Jeffrey, Sally Jesmonth, Nikhil J. Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Kuang-Huei Lee, Sergey Levine, Yao Lu, Linda Luu, Carolina Parada, Peter Pastor, Jornell Quiambao, Kanishka Rao, Jarek Rettinghouse, Diego Reyes, Pierre Sermanet, Nicolas Sievers, Clayton Tan, Alexander Toshev, Vincent Vanhoucke, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Mengyuan Yan, Andy Zeng（Robotics at Google）
- **发表**：CoRL 2022（arXiv: [2204.01691](https://arxiv.org/abs/2204.01691)）
- **项目主页**：[https://say-can.github.io](https://say-can.github.io)

```bibtex
@inproceedings{ahn2022saycan,
  title     = {Do As I Can, Not As I Say: Grounding Language in Robotic Affordances},
  author    = {Ahn, Michael and Brohan, Anthony and Brown, Noah and Chebotar, Yevgen and Cortes, Omar and David, Byron and Finn, Chelsea and Fu, Chuyuan and Gopalakrishnan, Keerthana and Hausman, Karol and others},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022}
}
```
