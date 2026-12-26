---
title: "Embodiment Transfer Learning for Vision-Language-Action Models"
slug: et-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2511.01224"
venue: arXiv
year: 2025
era: frontier
num: 169
generated_at: 2026-07-14
---

# ET-VLA：用合成持续预训练与具身思维图把单臂自回归 VLA 迁向双臂/多机协作

## 一句话总结（TL;DR）

上海大学团队（Li & Peng，arXiv:2511.01224，2025 年 11 月）针对以 [OpenVLA](/papers/openvla/)（7B）为代表的单臂自回归 VLA 在直接微调到双臂/多机器人协作场景时频繁出现**动作词元数量吐错（从 $14$ 维退化回 $7$ 维）、左右臂职责串线与异步等待死锁**（多项真机任务成功率跌至 $0\\%$）的系统性崩溃，提出免人工双臂预训练采集的跨本体迁移框架 **ET-VLA**：
1. **合成持续预训练（Synthetic Continued Pretraining, SCP）**：零成本复用现有单臂数据，在训练批次内通过空间/序列组合构造合成多机动作词元流，提前把自回归解码器的输出句法校准到精确的 $7N$ 维多本体词元长度（去掉 SCP 真机成功率直接从 **$59.74\\%$ 暴跌至 $6.49\\%$**）。
2. **具身思维图（Embodied Graph-of-Thought, EGoT）**：突破一维线性文本思维链（CoT）无法表达双臂并发与等待同步的局限，将协作任务分解为带显式原语状态标签（`Grasp` / `Release` / `Waiting` / `End` / `Complete`）的有向依赖图节点引导多臂动作解码，在双臂仿真 `RLBench2`（**$10.2\\%$** vs OpenVLA $1.2\\%$）、`RoboTwin`（**$40.1\\%$** vs OpenVLA $4.1\\%$）及真实**双台 UR5e 六项协作任务**（平均成功率 **$59.74\\%$**，较基线净增超 $+53$ 个百分点）上实现跨越式提升。

---

## 场景与核心痛点

社区中绝大多数大规模开源 VLA 权重（如基于 [Open X-Embodiment](/papers/open-x-embodiment/) 预训练的 [OpenVLA](/papers/openvla/)）95% 以上预训练语料来自**单机械臂（Unimanual，$7\text{D}$ 动作词元）**。当工程团队试图把这颗 7B 模型迁移到双台工业臂（如双 UR5e 协同扶盘擦拭、双手递物、拉紧绳索）且手头只有每任务 $50\sim 100$ 条真机示范时，直接做监督微调（SFT）会撞上两处致命失效：

1. **单臂词元长度强先验导致的“多机词元截断/错位（Token Count Collapse）”**：OpenVLA 在数百万帧单臂轨迹上形成了极顽固的自回归句法惯性——每看到一帧图像与指令，固定连续吐出 $7$ 个离散动作词元后紧跟结束符 `<EOS>`。当双臂任务要求严格连续吐出 $2 \times 7 = 14$ 个动作词元（左臂 $7$ 维 + 右臂 $7$ 维）时，少量下游微调根本掰不动底层停止分布，模型极易在第 $7$ 个词元后提前终止或把第 $8\sim 14$ 位吐成乱码，直接触发底层控制器维度校验报错或右臂原地瘫痪。
2. **线性语言指令无法显式约束“谁等谁、谁接谁”的并发时序拓扑**：双臂协作不是两条独立单臂轨迹的简单拼接。例如在 `InsertPlate`（左臂扶稳餐盘架、右臂取盘插入槽位）或 `Block Handover`（空中交接积木）中，一侧手臂必须处于精确的 **`Waiting`（悬停保持）** 状态，直到另一侧手臂抵达 **`Release`（松爪交接）** 节点才能触发下一动作。普通纯动作映射或一维线性文本提示缺乏跨机器人的状态机同步锁，极易引发两臂同时抢抓碰撞或未接稳先松爪掉落。

---

## 方法拆解

ET-VLA 在保持 [OpenVLA](/papers/openvla/)（Prismatic-7B 视觉语言自回归底座 + 256 桶离散动作分词）统一词元接口不变的前提下，插入“**零人工采集成本的 SCP 句法热身 → EGoT 有向子任务图状态推理 → 多本体对齐动作词元自回归输出**”两级迁移机制：

```text
【阶段一：SCP 合成持续预训练 (Synthetic Continued Pretraining — 零额外真机遥操作成本!)】
  同 Batch 内采样 N 条现有单臂轨迹样本 {(I_i, l_i, a_i ∈ V_act^7)}_{i=1}^N
          ──► 视觉拼接/多本体提示合成 + 动作词元严格串联 a_syn = [a_1 ; a_2 ; ... ; a_N] ∈ V_act^{7N}
          ──► 持续预训练校准 LLM 输出句法分布：根除“吐完 7 个词元就提前发 <EOS>”的单臂强偏置!

【阶段二：EGoT 具身思维图引导的双臂/多机闭环微调与推理】
  单路俯视 RGB 图像 (224×224, 如 RealSense D457) + 协作自然语言总指令 l
          │
          ▼ [1. Embodied Graph-of-Thought (EGoT) 有向协作图生成]
  解析并追踪有向无环图 G = (V, E)，每个节点 v_m = (Robot_ID, Primitive_Type, Target_Obj):
    Arm-1: [v_1: Grasp(Plate)] ────► [v_2: Waiting(HoldSteady)] ────► [v_5: Complete]
                                            │ (跨臂同步依赖边 e_{2→3})
    Arm-2: [v_0: Waiting(Idle)] ───► [v_3: Wipe/Insert(Plate)] ─────► [v_4: End/Release]
          │
          ▼ [2. 图条件多本体动作词元自回归解码]
  以当前激活图节点状态 G_t 为前缀条件 ──► 精确自回归生成 14 个离散动作词元:
  [ â_t^(Arm1) (7 tokens: Δx,Δy,Δz,Δr,Δp,Δy,g)  |  â_t^(Arm2) (7 tokens: Δx,Δy,Δz,Δr,Δp,Δy,g) ] + <EOS>
          ──► 反量化分发至双台 UR5e + Robotiq 夹爪同步伺服执行
```

### 1. 合成持续预训练（SCP）：零遥操作成本打破 $7$ 词元单臂句法锁

为在不花费昂贵人力采集大规模双臂预训练数据的前提下教会模型“同时控制 $N$ 台机器人（双臂 $N = 2$）”，**SCP（Synthetic Continued Pretraining）** 直接在已有单臂数据集的训练批次（Mini-batch）内部通过算法合成多本体训练对：
- 从单臂训练池中抽取 $N$ 条样本 $\lbrace (I _ r, \ell _ r, \mathbf{a} _ r) \rbrace _ {r=1}^{N}$，其中每条单臂离散动作词元向量为 $\mathbf{a} _ r = (a _ {r,1}, \dots, a _ {r,7}) \in \mathcal{V} _ {\text{act}}^{7}$；
- 按多机输入模板组合观测与角色化复合指令 $\tilde{\ell} = \text{Compose}(\ell _ 1, \dots, \ell _ N)$，并将目标动作词元严格按本体槽位顺序拼接为长度 $7N$ 的联合序列 $\mathbf{a} _ {\text{syn}} = [\mathbf{a} _ 1 \,;\, \mathbf{a} _ 2 \,;\, \dots \,;\, \mathbf{a} _ N] \in \mathcal{V} _ {\text{act}}^{7N}$，末尾紧跟 `<EOS>` 终止符；
- 在合成流上最小化精确长度的多本体自回归负对数似然：

$$\mathcal{L} _ {\text{SCP}}(\theta) = -\mathbb{E} _ {( \tilde{I}, \tilde{\ell}, \mathbf{a} _ {\text{syn}} )} \left[ \sum _ {r=1}^{N} \sum _ {d=1}^{7} \log P _ {\theta}\Big( a _ {r, d} \ \Big\lvert \ \tilde{I}, \tilde{\ell}, \mathbf{a} _ {1:r-1}, a _ {r, 1:d-1} \Big) + \log P _ {\theta}\big(\texttt{<EOS>} \mid \tilde{I}, \tilde{\ell}, \mathbf{a} _ {\text{syn}}\big) \right]$$

通过 SCP 预热，模型在进入稀缺真机双臂数据微调前，已经将第 $7$ 位之后的 `<EOS>` 误触发概率压至零，并建立起“前 $7$ 个词元归属 $1$ 号臂、第 $8\sim 14$ 个词元归属 $2$ 号臂”的槽位边界先验。

### 2. 具身思维图（Embodied Graph-of-Thought, EGoT）协同建模

面对真实双臂紧耦合协作，ET-VLA 在动作词元之前显式引入结构化的**具身思维图 $G = (\mathcal{V}, \mathcal{E})$**：
- **节点集 $\mathcal{V} = \lbrace v _ 1, \dots, v _ M \rbrace$**：每个节点 $v _ m = (r _ m, \tau _ m, o _ m)$ 三元组显式绑定**执行本体编号** $r _ m \in \lbrace 1, \dots, N \rbrace$、**具身原语状态类型** $\tau _ m \in \lbrace \texttt{Grasp}, \texttt{Release}, \texttt{Waiting}, \texttt{End}, \texttt{Complete} \rbrace$ 以及**交互目标对象/语义** $o _ m$；
- **有向边集 $\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$**：同时编码**同臂时序先后边**（如左臂 `Grasp` $\to$ 左臂 `Hold/Waiting`）与**跨臂同步触发边**（如必须等左臂到达固定姿态节点 $v _ i$，右臂的操作节点 $v _ j$ 才解除 `Waiting` 进入激活态）。

在时刻 $t$，模型将序列化后的当前有向子任务图状态表示 $\mathbf{g} _ t$ 与关节指令联合纳入条件概率链：

$$P _ {\theta}\big(\mathbf{g} _ {t}, \mathbf{a} _ {t}^{(1:N)} \mid I _ {t}, \ell\big) = \underbrace{P _ {\theta}\big(\mathbf{g} _ {t} \mid I _ {t}, \ell\big)} _ {\text{EGoT 角色分工与等待状态对齐}} \cdot \underbrace{\prod _ {r=1}^{N} \prod _ {d=1}^{7} P _ {\theta}\Big(a _ {t, d}^{(r)} \ \Big\lvert \ I _ {t}, \ell, \mathbf{g} _ {t}, \mathbf{a} _ {t}^{(1:r-1)}, a _ {t, 1:d-1}^{(r)}\Big)} _ {\text{图条件约束下的双臂 14 词元精确控制}}$$

当某只手臂在 $\mathbf{g} _ t$ 中被显式标记为 `Waiting` 节点时，注意力上下文会直接引导其对应的 $7$ 个动作词元收敛至零速度保持桶（$\Delta x = \Delta y = \Delta z = 0$，夹爪锁紧），从根源上防止空闲臂乱动撞翻正在作业的另一只手。

### 3. 最小数值算例（单臂 7 词元截断崩溃 vs SCP + EGoT 双臂 14 词元协同）

用真实双 UR5e 协作任务 `WipePlate`（$1$ 号左臂抓起并举稳餐盘，$2$ 号右臂持海绵擦拭盘面，$N = 2$，每步目标长度 $2 \times 7 = 14$ 个动作词元，256 桶中 `#128` 代表零位移静止桶）：
1. **无 SCP 直接拿 75 条真机示范微调 OpenVLA 的崩溃账本**：受百万帧单臂预训练先验支配，模型在吐完第 $7$ 个词元 $a _ {t,7}^{(1)}$ 后，预测第 $8$ 位为 `<EOS>` 的概率仍高达 $P(\texttt{<EOS>} \mid a _ {1:7}) = 0.82$！结果在一段需连续执行 $60$ 个控制步（$60 \times 14 = 840$ 个词元）的擦盘任务中，只要任意一步触发长度截断或槽位错位，右臂就会漏收控制帧或误吃左臂的位移增量——这正是原文 Table 4 中**去掉 SCP 后真机总成功率仅剩 $5 / 77 = 6.49\\%$** 的直接数学根因。
2. **加入 SCP 但去掉 EGoT（成功率 $29 / 77 = 37.66\\%$）**：SCP 把每步合法吐满 $14$ 个动作词元的语法合规率拉回近 $100\\%$；但在第 $t = 18$ 步（左臂刚抓到盘缘尚未举升到位时），缺乏显式图状态锁的模型不知道右臂此时应等待，提前给右臂输出了向盘心横扫的非零位移桶（如 `#165`），导致海绵撞飞尚未夹紧的餐盘。
3. **SCP + EGoT 完整闭环（成功率 $46 / 77 = 59.74\\%$）**：在 $t = 1\sim 20$ 步期间，EGoT 显式输出激活图状态 `Arm1: Grasp(Plate) | Arm2: Waiting(Sponge)`，强制锁定右臂输出 `[128, 128, 128, 128, 128, 128, 255]`（原地握紧海绵零位移等待）；直到 $t = 21$ 步俯视相机观测到餐盘就位，图边切换为 `Arm1: Waiting(HoldPlate) | Arm2: Wipe(PlateSurface)`，两臂角色无缝互换，协同完成擦拭。

---

## 关键实验与消融

论文同时在两大双臂/多机协作仿真基准（**RLBench2** 与 **RoboTwin**）以及**真实双 UR5e 协作平台**（两台 UR5e 机械臂 + Robotiq 二指夹爪 + 顶部单颗 Intel RealSense D457 相机输出单路 $224 \times 224$ RGB，涵盖 `PickBread`、`PickFruits`、`WipePlate`、`InsertPlate`、`PullString`、`BuildBlocks` 6 项双臂任务，每任务 $50\sim 100$ 条示范，在 $16 \times \text{A100}$ 上微调 $20$ 个 epoch）上进行了严格对比与消融。

### 1. 双臂协作仿真基准对比（原文 Tables 2 & 3，平均成功率 %）

| 策略模型与架构路线 | **RLBench2 多机基准** | **RoboTwin 双臂协同基准** | RoboTwin 代表子任务表现 (`ET-VLA`) |
| --- | :---: | :---: | --- |
| [OpenVLA](/papers/openvla/) (7B 单臂预训练直接微调) | $1.2\\%$ | $4.1\\%$ | 单臂词元先验导致双臂严重失调崩溃 |
| [ACT](/papers/act-aloha/) (双臂专用 CVAE 分块基线) | $5.9\\%$ | — | 缺乏预训练视觉语言语义先验 |
| [Diffusion Policy](/papers/diffusion-policy/) (连续扩散基线) | — | $27.7\\%$ | 轨迹平滑但跨臂长程阶段同步偏弱 |
| **ET-VLA（7B · SCP + EGoT · 本文）** | **$10.2\\%$** | **$40.1\\%$** | `Apple Cabinet Storage` **$85\\%$**，`Block Handover` **$45\\%$** |

### 2. 真机双 UR5e 六任务消融实验（原文 Table 4，总计 77 次真机测试）

| 模型变体 | 真机成功次数 / 总试验数 | **真机平均成功率 (%)** | 核心模块必要性归因 |
| --- | :---: | :---: | --- |
| 原版 [OpenVLA](/papers/openvla/) 直接微调 | 极低（多项任务 $0\\%$） | $<6.5\\%$ | 无法跨越单臂到双臂的词元格式与协同鸿沟 |
| `ET-VLA w/o SCP`（去掉合成持续预训练） | $5 \ / \ 77$ | $6.49\\%$ | **掉 $-53.25$ 点**：证实在稀缺真机数据下，不先用 SCP 掰正 $14$ 词元句法结构，单靠 EGoT 也无法正常控臂 |
| `ET-VLA w/o EGoT`（仅保留 SCP 热身） | $29 \ / \ 77$ | $37.66\\%$ | **掉 $-22.08$ 点**：学会吐双臂词元后已能完成简单并发抓放，但缺图节点等待约束导致紧耦合交接频繁碰撞 |
| **ET-VLA 完整版（SCP + EGoT）** | **$46 \ / \ 77$** | **$59.74\\%$** | **两模块互补咬合，较基线净提超 $+53.2$ 个百分点** |

---

## 失效边界与工程代价

1. **单俯视 $224 \times 224$ 图像与单步自回归的精细力控天花板（RoboTwin $40.1\\%$）**：注意 ET-VLA 沿用了 OpenVLA 的单路 $224 \times 224$ 低分辨率输入与逐词自回归离散动作解码（每次推理需串行吐出“EGoT 图节点词元 + 14 个动作词元”），不仅控制频率显著低于流匹配分块方案（对比采用双流流匹配动作块的 [Qwen-VLA](/papers/qwen-vla/) 在 RoboTwin 达 $86\\%+$），在双臂近距离交接产生手部互相遮挡时也缺少双腕部相机补盲。
2. **合成数据与真实物理耦合动力学的分布落差**：SCP 虽然以零人工成本解决了多机词元格式与独立运动先验问题，但批次内随机拼合的两条单臂轨迹并不包含真实的**双臂物理力耦合**（如两只手共同拉紧同一根绳索 `PullString` 时的张力反作用），这部分动力学仍完全依赖下游 $50\sim 100$ 条真实双臂示范来补课。
3. **EGoT 图结构模板依赖预定义原语集合**：当前有向图的节点类型（`Grasp / Release / Waiting / End / Complete`）针对桌面抓放交接任务定制；面对连续揉面、双臂协调拧大阀门等难以切分为离散等待节点的连续依从控制，图节点粒度需要重新定义，且尚未扩展到 $N \ge 3$ 台异构移动操作机器人的动态组网验证。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch10: 具身任务规划](../guide/ch10-planning.md)（从线性思维链走向图结构任务分解 EGoT）、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（单臂开源 VLA 向双臂系统的低成本迁移改造）及 [Ch14: 模仿学习与双臂控制](../guide/ch14-imitation-learning.md)（与双臂原生标杆 [ACT](/papers/act-aloha/)、[ALOHA 2](/papers/aloha-2/)、[RDT-1B](/papers/rdt-1b/) 对照阅读）。
- **双臂协作 VLA 两条建设路径对比**：
  - **原生双臂重投入路线**（[RDT-1B](/papers/rdt-1b/)、[$\pi_0$](/papers/pi0/)、[HiMoE-VLA](/papers/himoe-vla/)）：直接收集数百万帧双臂遥操作数据、设计固定 $14\text{D}\sim 24\text{D}$ 连续扩散/流匹配统一向量从头大规模预训练；
  - **存量单臂低成本迁移路线（ET-VLA 本文）**：在算力与双臂数据有限的场景下，证明用 **SCP 批次内合成多机序列 + EGoT 显式角色/等待图推理**，即可把现成 7B 单臂自回归模型盘活为可用的双臂协同控制器。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2511.01224](https://arxiv.org/abs/2511.01224)
- **PDF 链接**：[https://arxiv.org/pdf/2511.01224](https://arxiv.org/pdf/2511.01224)
- **项目主页**：[https://et-vla.github.io/](https://et-vla.github.io/)

```bibtex
@article{li2025etvla,
  title   = {Embodiment Transfer Learning for Vision-Language-Action Models},
  author  = {Chengmeng Li and Yaxin Peng},
  journal = {arXiv preprint arXiv:2511.01224},
  year    = {2025},
  url     = {https://arxiv.org/abs/2511.01224}
}
```
