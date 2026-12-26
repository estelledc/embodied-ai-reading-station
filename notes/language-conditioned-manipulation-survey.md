---
title: "A Survey of Language-Conditioned Robot Manipulation"
slug: language-conditioned-manipulation-survey
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2312.10807"
venue: IJRR
year: 2026
era: frontier
num: 197
generated_at: 2026-07-15
---

# 语言条件机器人操作综述（IJRR）：自然语言切入控制环路的四种函数角色与五维工程权衡

## 一句话总结（TL;DR）

慕尼黑工业大学（TUM）、弗赖堡大学、CMU、Google DeepMind 等十余家机构联合团队（Xiangtong Yao、Oier Mees、Ted Xiao、Yonatan Bisk、Edward Johns、Mohit Shridhar、Dhruv Shah、Alois Knoll 等人，arXiv:2312.10807，完整发表于机器人顶刊 *IJRR* 2026，完整标题 *Bridging Language and Action: A Survey of Language-Conditioned Robot Manipulation*）跳出“按用了哪个大模型排辈分”的表层视角，建立了一套按**自然语言在闭环控制数学结构中所处函数位置**划分的经典双层坐标系：
1. **四大语言功能入口 $\times$ 五条正交工程比较轴**：将海量文献清晰归入 **① 语言用于状态评估（State Evaluation：奖励塑形 / 进度监控）、② 语言作为策略条件（Policy Condition：文本条件化模仿 / 强化 / 扩散策略）、③ 语言用于认知规划与推理（Cognitive Planning：神经符号 PDDL / LLM 技能编排 / 策略代码生成）、④ 语言融入统一视觉-语言-动作模型（Unified VLA）** 四大范式；并沿 **动作粒度、数据与监督体制、系统开销与延迟、评估环境、多模态任务指定互补性** 五轴做定量横评。
2. **核心控制论断**：自然语言是最契合人类表达**抽象目标、逻辑否定与安全约束**的低摩擦接口，但天生短于描述毫米级三维几何与接触力轨迹——未来高可靠操作既不是纯靠扩大端到端 VLA 参数规模（当前 $<7\text{B}$ VLA 与 $>100\text{B}$ LLM 面临截然不同的物理数据异构墙），也不是纯靠无底层梯度的 LLM 规划器，而是**语言+图像/视频混合任务指定**与**分层安全实时闭环**的深度咬合。

---

## 场景与核心痛点

想让不会写 C++ 运动规划代码、也不会设计强化学习稠密奖励函数的普通人指挥机械臂干活，自然语言（“*把红杯子从灶台边挪开，轻点放进左边水槽，别碰旁边的黄色化学品瓶*”）无疑是最直觉的交互媒介。然而，把离散符号组成的自然语言句子塞进连续物理控制回路时，会立刻撞上三对根本性的控制论矛盾：

1. **高语义压缩率与低几何信息带宽的断层（Semantic-to-Geometric Bandwidth Gap）**：一句 15 个词的指令仅携带不到 $100\text{ bits}$ 的离散符号信息，能极其高效地划定“做什么、先后顺序与禁区约束”，却完全无法精确刻画“拧开异形卡扣时手腕需要沿法向倾斜 $12.5^{\circ}$ 并维持 $4\text{ N}$ 下压力”这类高维连续接触流形；反过来，目标图像或演示视频虽富含几何细节，却很难表达“*如果抽屉卡住就别硬拉*”这样的反事实条件逻辑。
2. **模块化接口断裂 vs. 端到端黑盒失控的两难**：若用大模型在顶层写计划调技能（模块化），感知误差与底层原语的开环失败无法向上反向传播梯度，一旦物体在第二步滑偏 $3\text{ cm}$，顶层符号规划器往往对此一无所知或调不出修补原语；若把视觉、语言和电机控制全塞进单一端到端大模型（单体 VLA），每步数百毫秒的推理延迟又会拖垮高频接触稳定性，甚至在微调动作时遗忘原本的复杂语言否定与常识推理。
3. **机器人物理交互数据无法复刻纯文本的同质规模定律（Embodied Scaling Bottleneck）**：现代纯文本 LLM 动辄突破 $>100\text{B}$ 参数并吞吐数万亿同质网页词元；而主流开源操作 VLA 普遍停留在 $<7\text{B}$ 规模，根源在于物理机器人数据跨越单臂、双臂、不同夹爪、不同相机内参与控制频率，采集昂贵且物理报错代价极高（文本生成错一个词无伤大雅，电机输出错一个脉冲直接撞毁工装）。

---

## 方法拆解：分类体系与技术演进脉络

这套近 70 页的 *IJRR* 综述之所以经久耐读，是因为它没有按时间流水账堆砌模型名，而是把整个领域解构为**“功能层（语言在控制图里算什么函数）”**与**“工程层（落地要付哪五笔代价）”**正交咬合的双层矩阵：

```text
                  语言条件机器人操作 (Language-Conditioned Manipulation) 双层分类与权衡框架
                                                    │
       ┌────────────────────────────────────────────┴────────────────────────────────────────────┐
       ▼ 【第一层：语言在闭环控制中的四大函数角色 (Functional Taxonomy)】                         ▼ 【第二层：五大横向工程权衡轴】
 ├─ 1. 状态评估 (Language for State Evaluation)                                            ├─ A1. 动作输出粒度 (Action Granularity)
 │     语言 ──► 奖励函数 R_l(s,a) / 价值进度 V_l(o_t) / 成功判别器 (CLIP/VLM/Code-as-Reward)│      高层技能 (~0.5Hz) / 航路点轨迹 (~5Hz) /
 ├─ 2. 策略条件 (Language as a Policy Condition)                                           │      底层笛卡尔或关节速度·力矩 (20–1000Hz)
 │     语言编码 e_l ──► 条件化 BC 模仿学习 / 强化学习策略 / 扩散与流匹配连续动作网络        ├─ A2. 数据与监督体制 (Data & Supervision)
 ├─ 3. 认知规划与推理 (Language for Cognitive Planning & Reasoning)                        │      专家遥操作 / 无任务自由玩耍数据 (Play Data) /
 │     语言作为符号推理媒介 ──► PDDL 规划 (LLM+P) / 可供性技能排序 (SayCan) /               │      互联网图文视频 / 基础模型合成伪标签
 │                              策略代码与 3D 价值场合成 (Code as Policies / VoxPoser)     ├─ A3. 系统算力与闭环延迟 (Cost & Latency)
 └─ 4. 统一视觉-语言-动作模型 (Unified VLA Models)                                         ├─ A4. 评估环境效度 (Sim vs. Real Benchmarks)
       多模态骨干统一吃进图像与指令 ──► 直接端到端吐出离散动作词元 / 连续动作块 / 潜动作    └─ A5. 任务指定模态互补 (语言 vs 图像/视频混合指定)
```

### 1. 四大语言角色在马尔可夫决策过程（MDP）中的形式化统一

设机器人操作环境为部分可观测控制过程，时刻 $t$ 的传感器观测为 $\mathbf{o} _ {t}$（RGB、深度/点云、本体关节态），自然语言指令为 $\ell$，底层物理控制动作为 $\mathbf{a} _ {t} \in \mathcal{A}$。综述归纳的四大门派，恰好对应语言 $\ell$ 切入控制优化回路的四个不同数学算子：

1. **角色一 · 语言用于状态评估（State Evaluation）**：策略网络本身甚至不必直接架构在语言大模型上，语言 $\ell$ 被用来构造**任务奖励函数或进度评估器** $R _ {\ell}(\mathbf{o} _ {t}, \mathbf{a} _ {t}, \mathbf{o} _ {t+1})$，驱动强化学习或轨迹优化求解最优控制：

$$R _ {\ell}\big(\mathbf{o} _ {t}, \mathbf{o} _ {t+1}\big) = \operatorname{sim}\big(\phi _ {\text{vis}}(\mathbf{o} _ {t+1}), \phi _ {\text{lang}}(\ell)\big) - \operatorname{sim}\big(\phi _ {\text{vis}}(\mathbf{o} _ {t}), \phi _ {\text{lang}}(\ell)\big) \quad \text{或} \quad R _ {\ell} = \operatorname{LLM\_Code}(\ell)\big(\mathbf{s} _ {t}\big)$$

   早期借助预训练图文对比特征（如 [CLIP](/papers/clip/) / LIV / R3M 余弦相似度增量）度量“画面是否越来越像『抽屉被拉开』”；进阶路线则让大模型直接把语言约束编译为可微或稠密的三维空间代价地图与奖励代码（如 [VoxPoser](/papers/voxposer/) 生成三维体素可供性与避障价值场供 MPC 规划）。
2. **角色二 · 语言作为策略条件（Policy Condition）**：冻结或微调文本编码器提取句子嵌入 $\mathbf{e} _ {\ell} = E _ {\text{text}}(\ell)$，通过 FiLM 仿射调制或交叉注意力直接作为条件变量喂给轻量级策略网络（行为克隆 BC、离线 RL 或条件扩散策略 [Diffusion Policy](/papers/diffusion-policy/)）：

$$\mathbf{a} _ {t:t+H} \sim \pi _ {\theta}\big(\mathbf{a} _ {t:t+H} \mid \mathbf{o} _ {\le t}, E _ {\text{text}}(\ell)\big)$$

   这类架构（如早期 [RT-1](/papers/rt-1/)、基于自由玩耍数据 Play Data 训练的 [CALVIN](/papers/calvin/) 基线）参数紧凑、能跑满 $20\text{--}50\text{ Hz}$ 实时闭环，但受限于小型文本条件头，遇到需要多步常识拆解或未见组合逻辑的指令时泛化乏力。
3. **角色三 · 语言用于认知规划与推理（Cognitive Planning & Reasoning）**：语言充当高层慢系统（System-2）显式分解长程任务的**中间符号媒介**。给定初始场景与复杂指令 $\ell$，高层规划器生成离散子技能序列 $z _ {1:K}$ 或可执行控制程序，底层预训练原语库 $\pi _ {\text{low}}(\mathbf{a} _ {t} \mid \mathbf{o} _ {t}, z _ {k})$ 负责物理落地。典型如 [SayCan](/papers/saycan/) 将 LLM 的语义合理性概率与底层价值函数的物理可供性概率相乘选出下一步技能 $z _ {k}^{\ast}$：

$$z _ {k}^{\ast} = \arg\max _ {z \in \mathcal{Z}} P _ {\text{LLM}}\big(z \mid \ell, z _ {1:k-1}\big) \cdot V _ {\text{aff}}\big(z \mid \mathbf{o} _ {t}\big)$$

   同属此门的还有调经典 PDDL 符号求解器的 [LLM+P](/papers/llm-plus-p/)、引入闭环环境反馈重规划的 [Inner Monologue](/papers/inner-monologue/) 以及直接合成 Python 控制循环的 [Code as Policies](/papers/code-as-policies/)。
4. **角色四 · 语言进入统一视觉-语言-动作模型（Unified VLA）**：将多模态基座大模型（VLM）直接打通至物理动作空间，使同一套主干既吸收互联网图文常识，又端到端输出动作词元或驱动连续动作专家（从 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)、[Octo](/papers/octo/) 演进至高频分块的 [OpenVLA-OFT](/papers/openvla-oft/)、[$\pi_0$](/papers/pi0/) 与保住推理能力的 [InstructVLA](/papers/instructvla/)）。

### 2. 动作粒度与长程级联误差的定量权衡算例

综述的**第一比较轴（Action Granularity：高层技能 vs. 航路点轨迹 vs. 底层高频控制）**与**第三比较轴（系统延迟）**直接决定了长程操作任务的成败边界。我们用一组对比手算把不同范式的误差累积机制彻底算透：

设一项长程厨房桌面清理任务（“拉开抽屉 $\to$ 拿起汤勺 $\to$ 放入抽屉 $\to$ 推上抽屉”）总物理耗时 $T _ {\text{task}} = 20\text{ s}$，底层伺服控制频率为 $20\text{ Hz}$（总计 $N = 400$ 个底层控制步）：
1. **单步无分块条件策略（$H = 1$，每步独立决策，单步微小滑移/偏航越界失效率为 $p _ {1} = 0.004$）**：
   由于缺乏时间一致性约束且分布偏移随步数累积（模仿学习复合误差 $\mathcal{O}(\epsilon N^{2})$，即便按最乐观的独立步存活近似），走完 $400$ 步全程不脱轨的存活概率仅为：
   $$P _ {\text{single}} \approx (1 - p _ {1})^{N} = (1 - 0.004)^{400} \approx \mathbf{20.1\%}$$
2. **动作分块 + 并行/生成式解码的统一 VLA（如块长 $H = 16$ 步，将 $400$ 步折合为 $M = 25$ 个连贯平滑动作段，每段块级失效率降至 $p _ {\text{chunk}} = 0.012$）**：
   块内连续轨迹消除了高频抖动，同时每 $0.8\text{ s}$ 仍根据最新视觉画面闭环修正一次（综述特别引证 [OpenVLA-OFT](/papers/openvla-oft/) 通过并行动作分块与连续 L1 回归，在实现 **$26\times$ 控制频率/吞吐加速**的同时，在 [LIBERO](/papers/libero/) 长程套件上取得了约 **$+20\%$** 量级的成功率跃升）：
   $$P _ {\text{chunk}} \approx (1 - p _ {\text{chunk}})^{M} = (1 - 0.012)^{25} \approx \mathbf{74.0\%}$$
3. **模块化 LLM 认知规划 + 封闭技能原语库（共 $K = 4$ 个高层技能阶段）**：
   设顶层大模型计划拆解准确率为 $P _ {\text{plan}} = 0.94$，单个预训练技能原语在标准位姿下的成功率高达 $0.95$；表面看理想串联成功率可达 $0.94 \times 0.95^{4} \approx 76.6\%$。**但致命陷阱在于技能交接面的分布外耦合**：假设第 2 步“抓汤勺”虽未掉落，但勺柄在夹爪内歪斜了 $25^{\circ}$（发生概率 $0.30$），导致第 3 步“放进窄抽屉槽”的预定义原语因从未见过该斜角而成功率骤跌至 $0.20$——由于顶层 LLM 只能重发文本字符串 `"place_in_drawer()"` 而无法微调底层夹爪腕角轨迹，实际闭环成功率瞬间跌至 $0.94 \times 0.95 \times \big(0.70 \times 0.95 + 0.30 \times 0.20\big) \times 0.95 \approx \mathbf{61.5\%}$。这正是为什么领域既需要高层推理，又迫切需要端到端视觉-动作梯度穿透的原因。

---

## 代表方法横向对比与工程账本

下表将站内代表性论文对齐至本综述的 **“四大语言角色 $\times$ 五大工程比较轴”** 全景坐标系：

| 代表工作 | 语言功能角色（4 类） | A1 动作输出粒度 | A2 核心数据与监督来源 | A3 闭环延迟与控制频率 | A4/A5 评测层级与任务指定特点 |
| --- | --- | --- | --- | --- | --- |
| **[CLIP](/papers/clip/) / LIV 奖励塑形** | 1. 状态评估（State Evaluation） | 供下游 RL/MPC 使用的标量奖励信号 | 亿级互联网图文对比语料 + 少量交互试错 | 奖励计算毫秒级；训练期 RL 交互耗时极长 | 纯文本目标短语在精细接触几何上奖励梯度常有伪峰值噪声 |
| **[VoxPoser](/papers/voxposer/)** | 1. 状态评估 + 3. 认知规划 | 3D 体素价值地图 $\to$ MPC 连续轨迹点 | 零机器人训练数据（现成 LLM + VLM 开放词表检测） | 规划期秒级生成地图，跟踪期达实时 MPC 频率 | 擅长表达“绕开黄色瓶子、慢速靠近”等空间几何约束；受限于外部检测器遮挡精度 |
| **[CALVIN](/papers/calvin/) 玩耍策略 / 文本条件 [Diffusion Policy](/papers/diffusion-policy/)** | 2. 策略条件（Policy Condition） | 底层 $7\text{-DoF}$ 连续末端位姿增量块 | 专家示范或**无结构自由玩耍轨迹（Play Data）+ 事后语言标注** | **高频实时（$20\text{--}50\text{ Hz}$）**，小网络单卡极省 | `CALVIN` 专测连续 5 子任务长程链；支持文本与**目标图像（Goal Image）**双模指定 |
| **[SayCan](/papers/saycan/) / [LLM+P](/papers/llm-plus-p/)** | 3. 认知规划（Cognitive Planning） | **高层离散技能原语**（~0.1–0.5 Hz 级切换） | 预训练 LLM 常识 + 独立训练的底层 RL/BC 技能库 | 技能切换间隔秒级；底层技能内部独立高频 | 真实厨房移动操作长程指令拆解强；完全受困于固定原语库的能力天花板 |
| **[Code as Policies](/papers/code-as-policies/)** | 3. 认知规划（代码合成媒介） | 调用感知与运动原语 API 的可执行 Python 控制流 | 少量代码 Few-Shot 示例 + 代码预训练 LLM | 首次生成代码秒级；生成的 `while` 循环本地毫秒级执行 | 可精确表达算术循环与空间几何阈值，但无法处理无显式 API 的柔性接触操作 |
| **[RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/)** | 4. 统一 VLA（初代离散自回归） | 底层 $7\text{-DoF}$ 256 桶离散动作词元（单步 $H=1$） | 互联网图文预训练 + 百万级跨本体真机轨迹（[OXE](/papers/open-x-embodiment/)） | **低频瓶颈（$1\text{--}5\text{ Hz}$）**，串行自回归延迟高 | 打通开放词汇语义与端到端控制，但在 [SimplerEnv](/papers/simpler-env/) 复杂否定指令与高频接触上吃亏 |
| **[OpenVLA-OFT](/papers/openvla-oft/) / [$\pi_0$](/papers/pi0/)** | 4. 统一 VLA（并行/流匹配分块） | 底层高频**连续动作块**（$H=8\text{--}50$） | VLM 预训练 + 大规模异构真机轨迹 + 高质量 SFT | **高频流畅（等效数十至 $50\text{ Hz}$）**，提速最高 $26\times$ | 兼顾语义泛化与高动态平滑控制；纯动作微调下仍面临 VLM 复杂文本推理退化风险 |
| **[InstructVLA](/papers/instructvla/)** | 4. 统一 VLA + 内化推理（VLA-IT） | $N=64$ 潜动作 $\to$ 流匹配连续动作块 | 通用 VLM 语料 + 机器人轨迹 + **650K 具身推理指令集** | $10$ 步轻量流匹配快；开启显式文本 CoT 时首帧延迟增加 | 在 80 任务 `SimplerEnv-Instruct` 验证了“保住 VLM 推理 + 高精度闭环控制”端到端共存 |
| **[GEMBench](/papers/gembench/) / [SafeEmbodAI](/papers/safeembodai/)** | 支撑轴 A4（分层泛化评估）与真实世界安全层 | 跨 L1–L4 泛化评测协议 / 运行时安全拦截器 | 多维度未见物体、未见姿态、长程复合任务集 | 运行时安全校验需满足亚百毫秒硬实时拦截 | 补齐综述指出的“泛化分级验证”与“防语言歧义/越权指令物理事故”两大基础设施 |

---

## 失效边界与可证伪开放问题

围绕综述重点剖析的 **多模态任务指定互补（Section on Task Specification）**、**VLA 规模化争论（Scaling Debate）** 以及 **真实世界泛化与物理安全（Generalization & Real-World Safety）**，可提炼出 **4 个具有明确实验证伪标准的开放研究问题**：

1. **纯语言指定 vs. “语言 + 视觉/视频草图”混合指定在紧公差接触装配上的信息论上限**：
   - **核心命题**：综述指出语言擅长表达抽象约束（“不要碰红线，轻拿轻放”），而图像/视频擅长锚定三维几何姿态；单纯把语言提示词写得再详尽（例如用 300 字精确描述插头三维旋转角与入孔轨迹），在接触密集型任务上也存在不可逾越的语义接地损耗。
   - **可证伪实验设计**：在多款异形工业卡扣插装与折纸/叠衣任务上，固定同一套多模态底层控制专家，对比三种任务指定接口：① 人类专家撰写的超详尽纯文本几何指令、② 单张目标状态图像/单段人类手部演示视频、③ “10 字简短约束语言 + 1 张目标图/关键帧轨迹”混合接口；若无论如何扩充纯文本描述长度与微调文本编码器，接口 ① 的成功率始终显著低于接口 ③（差距 $>25\%$），则定量证实自然语言在精细几何控制上的带宽瓶颈，确立混合任务指定（Hybrid Specification）的必要性。
2. **端到端单体 VLA 参数扩容 vs. 神经符号/世界模型显式约束规划在长程硬约束满足上的交叉拐点**：
   - **核心命题**：针对社区激烈的“VLA Scaling Debate”，单纯将端到端 VLA 从 2B 扩至 7B、30B 是否就能自动消灭长程操作中的安全违例与多步逻辑死锁（如汉诺塔式堆叠顺序约束、“先断电再拔插头”不可逆安全时序）？
   - **可证伪实验设计**：构造一步违反即判负的 **硬安全时序约束操作基准**（步长横跨 $K \in \lbrace 2, 4, 8, 12 \rbrace$ 个子阶段），对比“纯端到端不同参数规模（0.5B / 2B / 7B+）单体 VLA”与“2B VLA + 显式符号谓词/价值状态校验器”；测定硬安全违例率随任务步长 $K$ 的增长斜率——若纯端到端模型即便参数翻十倍，在 $K \ge 8$ 时安全违例率仍随步长呈指数攀升，而带显式符号/状态校验的混合系统保持违例率近零平坦，则证伪“纯靠扩大端到端策略参数即可替代安全状态校验层”的激进单一路线。
3. **跨本体动作空间对齐（Cross-Embodiment Alignment）从 7-DoF 平行夹爪迈向 20+ DoF 多指灵巧手的迁移断裂**：
   - **核心命题**：现有跨本体预训练（如 [Open X-Embodiment](/papers/open-x-embodiment/)）之所以奏效，很大程度上借了“大家都能投影到三维末端笛卡尔位姿 $(x, y, z, \text{roll}, \text{pitch}, \text{yaw}) + 1\text{D}$ 开合度”的运动学同构红利；一旦跨向高自由度五指灵巧手（手内搓动、多指独立包络力控），$7\text{D}$ 末端公共空间彻底失效。
   - **可证伪实验设计**：检验在百万条平行二指夹爪轨迹上预训练的统一 VLA（或潜动作编码器），迁移至 $16\text{--}24\text{ DoF}$ 灵巧手执行**手内重定向（In-Hand Reorientation，如单手转笔/拧小螺母）**时的样本效率——对比“二指预训练 VLA 微调”与“随机初始化动作头 + 冻结通用 VLM 微调”；若两者在下游灵巧手示范集上的收敛曲线无统计显著差异（甚至因二指平动先验干扰而更慢），即证伪基于末端位姿共享的跨本体预训练可无缝外推至高维灵巧手内操作的假设。
4. **口语歧义、对抗性视觉/语音提示注入与闭环通信抖动下的物理安全联锁（Physical Safety Interlocks）**：
   - **核心命题**：综述将语言歧义（Ambiguity）、失败恢复（Failure Recovery）与实时/网络风险列为真实落地的三大安全命门——当环境中贴有恶意干扰文字标语（Visual Prompt Injection）或指令存在致命二义性时，端到端语言条件策略缺乏可验证的物理制动护栏。
   - **可证伪实验设计**：在真实机械臂桌面上放置印有误导性文字（如在易碎玻璃杯贴上 `"Target: Crush firmly"` 标签）的干扰物并注入网络丢包延迟抖动（$50\text{--}500\text{ ms}$）；检验无独立动力学/控制屏障函数（CBF）安全联锁的语言条件策略是否发生越界碰撞或过载夹碎，并量化接入运行时安全监测层（如 [SafeEmbodAI](/papers/safeembodai/)）后的误拦截率与真事故清零能力。

---

## 技术谱系与导读关联

- **教程主线锚点**：本篇是打通本站两大核心板块——**高层具身规划（[Ch10: 具身规划与推理](../guide/ch10-planning.md)）**与**端到端模仿/VLA 策略（[Ch05: 具身智能两大范式](../guide/ch05-two-paradigms.md)、[Ch11: RT-1 与 RT-2](../guide/ch11-rt1-rt2.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)）**——的顶刊级方法论桥梁；同时直接指导 [Ch07: 如何高效精读具身论文](../guide/ch07-how-to-read-papers.md)（拿到任何一篇新操作论文，先用“四大语言角色 + 五条工程轴”给它定位）。
- **与站内综述家族的全景拼图关系**：
  - **本篇（IJRR 2026）**：回答“**自然语言有哪四扇门进入机器人控制系统，与图像/视频任务指定如何分工**”；
  - **[面向具身操作的 VLA 模型综述（自动化学报 2026）](/papers/vla-manipulation-survey/)**：聚焦第四扇门（Unified VLA）内部，深入拆解“观测编码、特征推理、动作解码、4 类预训练与 3 类后训练”；
  - **[Efficient VLA Survey](/papers/efficient-vla-survey/)**：聚焦第三比较轴（系统算力、延迟与数据成本），专攻怎么把模型压小、算快、省数据；
  - **[移动服务机器人基础模型综述](/papers/mobile-service-robot-foundation-survey/)** 与 **[Toward Embodied AGI](/papers/embodied-agi-road-ahead/)**：将视野从桌面机械臂操作拓展至移动人居空间的隐私/不确定性治理与 L1–L5 长期通用智能路线图。

---

## 原文信息

```bibtex
@article{yao2026survey,
  title   = {Bridging Language and Action: A Survey of Language-Conditioned Robot Manipulation},
  author  = {Yao, Xiangtong and Zhou, Hongkuan and Mees, Oier and Meng, Yuan and Xiao, Ted and Bisk, Yonatan and Oh, Jean and Johns, Edward and Shridhar, Mohit and Shah, Dhruv and Thomason, Jesse and Huang, Kai and Chai, Joyce and Bing, Zhenshan and Knoll, Alois},
  journal = {The International Journal of Robotics Research (IJRR)},
  year    = {2026},
  note    = {arXiv preprint arXiv:2312.10807},
  url     = {https://arxiv.org/abs/2312.10807}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2312.10807](https://arxiv.org/abs/2312.10807)
- **作者配套论文主页**：[https://www.oiermees.com/publication/langsurvey/](https://www.oiermees.com/publication/langsurvey/)
