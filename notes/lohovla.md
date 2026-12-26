---
title: "LoHoVLA: A Unified Vision-Language-Action Model for Long-Horizon Embodied Tasks"
slug: lohovla
topic: planning
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2506.00411"
venue: arXiv
year: 2025
era: frontier
num: 160
generated_at: 2026-07-14
---

# LoHoVLA: A Unified Vision-Language-Action Model for Long-Horizon Embodied Tasks

## 核心贡献（TL;DR）

面对需要连续执行十余步推理与搬运的长程桌面任务（如“数出偶数个同色积木并按大小摆进对应颜色区”），传统模块化分层方案（如 LoHoRavens 的 `Planner + Actor + Reporter` 三网分离）受困于跨模块文本损耗与状态不同步，而直接端到端输出动作的普通 VLA（Vanilla VLA）因缺少显式中间进度表征，在多步逻辑任务上成功率常跌至 $0\\%$。LoHoVLA 提出在**单一共享视觉-语言主干（PaliGemma-3B）上同时自回归生成高层子任务文本 $\hat{s} _ k$ 与 1024-bin 离散动作 token $\hat{a} _ k$**，配合带有失败重试阈值 $K=2$ 的**分层闭环控制机制**（区分底层抓取偶然滑脱与高层子任务规划错误）以及配套构建的 20 任务长程基准 **LoHoSet**，在最复杂的计数-颜色-空间组合任务 `put-even-blocks-in-same-color-zone` 上取得 **$85.1$ 平均得分与 $81.0\\%$ 成功率**，全面超越分体式分层基线与普通端到端 VLA。

---

## 场景与核心痛点

短程操作指令（“把红方块放进绿碗”）只需单次视觉定位加一步抓放；一旦进入长程逻辑操作指令（“把桌面上颜色数量为偶数的积木全部搬进对应颜色的区域，奇数个的不动”），机器人面临双重耦合挑战：

1. **普通端到端 VLA（Vanilla VLA）的“进度失忆与高频模式过拟合”**：如果不强制模型显式说出当前正在执行哪一步子目标，仅给定当前单帧图像 $I _ t$ 和总指令 $g$ 直接映射动作 $a _ t$，模型看不出“现在是第 1 步还是第 5 步”，极易退化为按训练集高频统计惯性盲目抓块放进同色碗，遇到反常规逻辑条件直接拿到 $0\\%$ 成功率。
2. **分体式模块化架构（Planner + Actor + Reporter）的“传话断层与重规划抖动”**：把高层规划器（大 VLM）、底层执行器（CLIPort 类小网络）和成败汇报器拆成三个独立模型后，视觉细节在转成简短汇报文本时大量丢失；且一旦底层吸盘偶然滑脱一次，若立即惊动高层重排整套计划，不仅推理开销高昂，还常引发子目标前后跳变震荡。

LoHoVLA 的破局思路是**“架构统一、表征分层、纠错分级”**：用同一套 PaliGemma-3B 权重共享视觉-语言-动作特征空间，但在输出端强制先生成可读的子任务句子再生成动作 token，并在运行期用阈值计数器管理“重试当前动作”与“推翻重想子任务”的切换边界。

---

## 方法拆解

```text
当前俯视/多视角观测 I_t + 总任务指令 g ("把偶数个同色积木放入同色区")
                 │
                 ▼
      [共享多模态主干: PaliGemma-3B-mix-224 (LoRA r=16)]
                 │
     ┌───────────┴───────────────────────────────┐
     ▼ (阶段 A: 高层子任务推理)                   ▼ (阶段 B: 条件动作解码)
自回归生成当前子任务文本 ŝ_k                以 (I_t, ŝ_k) 为条件生成 1024-bin 离散动作 token a_k
("pick up the red block and place in red zone")   反量化还原为连续抓放位姿 (T_pick, T_place)
                                                 │
                                                 ▼  物理/仿真环境执行与结果判定
                                       ┌─────────┴─────────┐
                                   执行成功             执行失败 (fail_count += 1)
                                       │                   ├── fail_count ≤ K (K=2): 保持 ŝ_k 不变，仅重采样低层动作 a_k
                                       ▼                   └── fail_count > K      : 判定子任务不可行，触发高层重生成新 ŝ_{k+1}
                              清零计数器，推进下一子任务
```

### 1. 统一架构下的条件概率分解与 1024-bin 动作离散化

设全局自然语言目标为 $g$，当前时刻视觉图像观测为 $o _ t$，显式中间子任务文本为 $\hat{\ell} _ t$，底层执行动作为 $a _ t$。LoHoVLA 在单个自回归多模态 Transformer $\pi _ \theta$（基于 `PaliGemma-3B-mix-224` 初始化，采用秩 $r=16$ 的 LoRA 微调）内部，将长程策略联合分布按链式法则显式拆解为两个串联条件生成过程：

$$\pi _ \theta(a _ t, \hat{\ell} _ t \mid o _ t, g) = \underbrace{\pi _ \theta(\hat{\ell} _ t \mid o _ t, g)} _ {\text{高层子任务规划}} \cdot \underbrace{\pi _ \theta(a _ t \mid o _ t, \hat{\ell} _ t)} _ {\text{子任务条件动作生成}}$$

为了在共享词表头中精细表达桌面抓放的连续三维位姿与旋转角度，LoHoVLA 没有沿用 [OpenVLA](/papers/openvla/) 较粗的 256 档量化，而是将每一维连续动作归一化后均匀离散化为 **$B = 1024$ 个区间（uniform bins）**：

$$b _ j = \text{round}\left( \frac{a _ j - a _ {j,\min}}{a _ {j,\max} - a _ {j,\min}} \cdot 1023 \right) \in \lbrace 0, 1, \dots, 1023 \rbrace$$

对于边长 $0.5\text{ m}$ 的桌面工作空间，1024 档量化将单格空间分辨率从 256 档的约 $2.0\text{ mm}$ 加密至约 **$0.49\text{ mm}$**，显著降低了积木精密堆叠时的离散量化截断误差。

### 2. 两阶段课程联合训练目标（防止低层动作梯度淹没高层推理）

如果从训练第 1 步起就把海量原子抓放数据与复杂长程规划数据混在一起联合优化，数量庞大的低层动作 token 交叉熵梯度会迅速主导共享主干，导致 VLM 丧失计数与空间逻辑拆解能力。论文为此设计了两阶段课程训练：

- **Stage 1（高层规划对齐）**：在 14 个长程任务（4 个已知基准任务 + 10 个新增多样化逻辑任务，每任务 1,000 条专家轨迹）的子任务拆解序列上优化文本交叉熵 $\mathcal{L} _ {\text{text}}$，夯实视觉计数、颜色匹配与顺序分解表征；
- **Stage 2（规划-动作联合微调）**：混入 3 类基础抓放原语（每类 10,000 条演示）与长程动作标签，同时最小化子任务文本损失与动作 token 交叉熵损失之和：

  $$\mathcal{L} _ {\text{total}}(\theta) = \mathcal{L} _ {\text{text}}(\theta) + \mathcal{L} _ {\text{action}}(\theta) = -\sum _ {m=1}^{|\hat{\ell}|} \log \pi _ \theta(\hat{\ell} _ m \mid o _ t, g, \hat{\ell} _ {<m}) - \sum _ {j=1}^{D _ a} \log \pi _ \theta(b _ j \mid o _ t, \hat{\ell}, b _ {<j})$$

### 3. 带容错阈值 $K$ 的分层闭环控制（Hierarchical Closed-Loop Control）

长程执行中途出现一步未达标，根因可能有两类：**高层规划错**（比如目标区域已被占满，子任务本身选错了积木）或**底层执行偶然误差**（子任务选对了，只是抓放位姿偏了 $2\text{ mm}$ 没吸稳）。

LoHoVLA 引入离散重试计数器 $c _ {\text{fail}}$ 与容错阈值 $K$（实验优选 $K = 2$）：
- 当动作执行后未达成当前子任务时，$c _ {\text{fail}} \leftarrow c _ {\text{fail}} + 1$；
- 若 $c _ {\text{fail}} \le K$：**冻结当前子任务文本 $\hat{\ell} _ t$ 不变**，仅结合最新画面 $o _ {t+1}$ 重新调用 $\pi _ \theta(a \mid o _ {t+1}, \hat{\ell} _ t)$ 修正抓取位姿——既省去了重算高层规划的 token 开销，又避免了子目标来回横跳；
- 若连续失败超过阈值（$c _ {\text{fail}} > K$）：判定当前子任务本身在物理上受阻或规划有误，清零计数器并强制触发 $\pi _ \theta(\hat{\ell} \mid o _ {t+1}, g)$ 重新生成新的高层子任务路径。

### 4. 配套长程基准数据集 LoHoSet

针对既有评测集长程逻辑维度单一的短板，论文基于 Ravens 仿真器构建了 **LoHoSet**：包含 **3 个基础抓放原语任务**（各 10,000 条演示）与 **20 个长程多步组合任务**（10 个继承自 LoHoRavens 用于严格对齐比较 + 10 个新增扩展任务，涵盖颜色/尺寸排序、奇偶计数、区域匹配与多层堆叠，每个长程任务采集 1,000 条带完整 `(观测, 总指令, 子任务标签, 专家动作)` 的轨迹）。

---

## 关键实验与消融结论

评测同时报告两项指标：**平均得分（Average Score，$0\text{--}100$，按正确完成的抓放子步骤比例折算部分分）**与**严格完全成功率（Success Rate，$\\%$，全部子步骤走完才算成功）**，对比不带子任务监督的 `Vanilla VLA` 与多模块分体架构 `LoHoRavens`（显式/隐式反馈变体）：

| 实验维度 / 对照组 | 核心定量结果与对比表现（原论文实验表） | 揭示的机制结论 |
|------------------|-------------------------------------|--------------|
| **Vanilla VLA（无显式子任务直出动作）** | 在多项长程组合与未见逻辑任务上**成功率直接为 $0.0\\%$** | 缺乏显式子任务进度锚点时，模型严重过拟合高频局部视觉模式而无视全局逻辑约束 |
| **高难逻辑推理代表任务**（`put-even-blocks-in-same-color-zone`） | LoHoVLA 取得 **平均得分 $85.1$ / 完全成功率 $81.0\\%$**，大幅甩开分体与无分层基线 | 共享主干同时保住了视觉颜色计数推理与 1024-bin 精确落点控制 |
| **训练任务多样性扩展消融（4 任务 vs 14 长程任务）** | 仅在 4 个已知任务上训练易把新指令误判为旧模板；扩展至 14 个长程任务后**未见任务（Unseen Tasks）零样本泛化显著跃升** | 任务语义分布宽度是防止高层子任务生成器背模板的关键 |
| **闭环重试阈值 $K$ 与训练阶段消融** | $K=2$ 显著优于开环（无重试）与 $K=0$（一败即重排子任务）；两阶段课程训练稳定优于单阶段混合训练 | 适度容忍底层动作重试 + 先规划后动作的课程学习是长程稳定的工程关键 |

---

## 失效边界与工程代价

1. **原语步与时间步绑定假设（1 Sub-task = 1 Pick-and-Place Primitive）**：由于实验建立在 Ravens 吸盘抓放环境上，模型输出的一组动作 token 实质上对应一次高层抓放原语的起止位姿 $(\mathbf{T} _ {\text{pick}}, \mathbf{T} _ {\text{place}})$，而非 $50\text{ Hz}$ 连续电机关节力矩流。若直接迁移到需要几十步连续接触微调才能完成一个子任务的真实灵巧操作（如拧瓶盖或叠衣服），单步离散 1024-bin 解码无法替代连续流匹配动作块（需升级为 [π0.5](/papers/pi05/) 式的“文本子任务头 + Flow Matching 连续动作块专家”架构）。
2. **外部子任务完成判别器依赖**：分层闭环逻辑中的“判断当前动作执行成功还是失败（从而决定推进下一步还是累加 `fail_count`）”在仿真器里可以干净读取环境状态或规则判别；搬上真实家庭机器人时，必须额外构建高可靠的视觉/力觉子目标完成检测器，一旦判别器出现假阳性或假阴性就会扰乱阈值状态机。
3. **密集子任务文本标注成本与纯仿真局限**：每条训练演示都需要精确切分并标注自然语言子任务句子 $\ell _ k$；且全文评测均在 Ravens 刚体桌面仿真中完成，未覆盖真实厨房光照遮挡、吸盘换平行夹爪摩擦滑移及非刚体动力学干扰。

---

## 技术谱系与导读关联

- **主线章节**：位于导读 [Ch10: 高层规划](../guide/ch10-planning.md) 与 [Ch11](../guide/ch11-rt1-rt2.md)–[Ch12: 端到端 VLA](../guide/ch12-openvla-vlas-mla.md) 的交汇处，清晰展示了高层规划与端到端 VLA 在 2025 年的合流形态。
- **横向坐标对比**：
  - 对比 [SayCan](/papers/saycan/) / [Inner Monologue](/papers/inner-monologue/)：消除了分体式架构中盲人 LLM 与底层控制器之间的文本传话瓶颈，在单一 VLM 主干内联合优化子任务拆解与动作预测；
  - 对比同期工业界旗舰 [π0.5](/papers/pi05/)：两者完全殊途同归地采用了 $\pi(a, \hat{\ell} \mid o, g) = \pi(\hat{\ell} \mid o, g)\pi(a \mid o, \hat{\ell})$ 这一**统一网络内部分层推理分解**！区别在于 LoHoVLA 在开源桌面基准上用 1024-bin 离散原语系统验证了带阈值 $K$ 的重试/重规划状态机，而 $\pi _ {0.5}$ 将低层动作端升级为 50 Hz 流匹配连续关节块并推向了真实陌生家庭移动操作。

---

## 原文信息

- **标题**：LoHoVLA: A Unified Vision-Language-Action Model for Long-Horizon Embodied Tasks
- **作者**：Yi Yang, Jiaxuan Sun, Siqi Kou, Yihan Wang, Zhijie Deng（Shanghai Jiao Tong University 等）
- **发表**：arXiv 2025（arXiv: [2506.00411](https://arxiv.org/abs/2506.00411)）

```bibtex
@article{yang2025lohovla,
  title   = {LoHoVLA: A Unified Vision-Language-Action Model for Long-Horizon Embodied Tasks},
  author  = {Yang, Yi and Sun, Jiaxuan and Kou, Siqi and Wang, Yihan and Deng, Zhijie},
  journal = {arXiv preprint arXiv:2506.00411},
  year    = {2025}
}
```
