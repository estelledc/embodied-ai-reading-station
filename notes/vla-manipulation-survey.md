---
title: "Survey of Vision-Language-Action Models for Embodied Manipulation"
slug: vla-manipulation-survey
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2508.15201"
venue: arXiv
year: 2025
era: frontier
num: 178
generated_at: 2026-07-14
---

# 面向具身操作的 VLA 模型全景综述：从观测编码、动作解码到预训练-后训练-评估五维框架

## 一句话总结（TL;DR）

中国科学院自动化研究所赵冬斌、李浩然团队（Hao-Ran Li、Yu-Hui Chen、Dong-Bin Zhao 等人，arXiv:2508.15201，正式发表于《自动化学报》2026 年第 52 卷第 1 期 18–51 页，DOI: `10.16383/j.aas.c250394`）从“环境-本体-进化算法”耦合的具身控制系统视角出发，系统梳理了**具身操作视觉-语言-动作模型（VLA for Embodied Manipulation）**的全栈演进脉络：
1. **三阶段演化史与五维主干坐标系**：将 VLA 发展划分为**萌芽阶段、探索阶段、快速发展阶段**，并围绕 **模型结构（观测编码 / 特征推理 / 动作解码 / 分层系统）、训练数据集、预训练方法（4 类）、后训练方法（3 类）与模型评估体系（3 类）** 建立完整工程检索目录。
2. **核心控制视角**：戳破了“把多模态大模型直接接上机械臂就等于通用操作”的幻觉——具身操作的成败不仅取决于 VLM 的跨模态语义融合，更受制于三维几何/触觉观测缺失、动作空间离散化量化截断误差、双峰分布回归坍缩，以及虚实接触动力学鸿沟（Sim-to-Real Contact Gap）。

---

## 场景与核心痛点

与单纯看图说话的静态视觉语言任务（VQA）截然不同，**具身操作（Embodied Manipulation）**要求机械臂与灵巧夹爪在连续物理时间里走近物体、建立刚性或柔性接触、施加恰当力矩并改变环境物理状态（如抓取、插装、旋拧、开门、折叠织物）。把大模型能力迁移进这一物理控制回路时，面临四大原生技术断层：

1. **二维语义特征强而三维几何与接触力感知盲**：主流互联网预训练 VLM 只吃二维 RGB 图像补丁（如 [SigLIP](/papers/siglip/)），虽擅长认出“桌上有把红柄螺丝刀”，却丢失了毫米级空间深度、遮挡背面几何以及夹爪接触瞬间的切向滑移与法向接触力（$100\text{--}1000\text{ Hz}$ 高频力/触觉信号），导致“看得懂目标却抓不准接触点”。
2. **离散词元输出与连续多模态物理轨迹的表示冲突**：语言模型天生输出离散词表概率分布，而机械臂控制需要平滑、高精度的连续位姿/关节轨迹，且同一操作目标常存在多条等价合法轨迹（如从障碍物左侧或右侧绕行抓取）。强行用单一确定性回归会算成撞上障碍物的中间均值，而粗糙离散分桶又会在精细装配中引入致命量化台阶。
3. **跨源异构数据的分布撕裂与灾难性遗忘**：真实机器人遥操作数据带精确动作但昂贵稀缺、绑定特定机械臂构型；互联网图文与人类视频语义丰富却无电机动作标签。不同数据域在预训练与后训练中混合时，极易发生参数竞争与推理退化。
4. **单一仿真刷榜无法反映真实物理接触可靠性**：在刚体碰撞简化的仿真基准上拿到 $90\%$ 成功率的模型，一旦迁往光照剧变、桌面摩擦系数未知或柔性可变形物体的真机台面，成功率常腰斩；而纯真机评测又面临硬件损耗高、场景不可严格复现的矛盾。

---

## 方法拆解：分类体系与技术演进脉络

综述首先按时间与架构收敛度勾勒出三阶段演进史——**① 萌芽阶段**（尚未确立 VLA 命名，以 Gato 等早期多任务序列模型试探统一感知-决策词元化）、**② 探索阶段**（以 [RT-1](/papers/rt-1/)、[RoboFlamingo](/papers/roboflamingo/) 为代表，确立 Transformer 为融合视觉语言与历史动作的可扩展骨干）、**③ 快速发展阶段**（自 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)、[$\pi_0$](/papers/pi0/)、[CogACT](/papers/cogact/) 起，全面融合百亿词元预训练 VLM、三维/触觉多模态感知、分层快慢架构与扩散/流匹配生成式动作头）——进而展开以下**五维全景技术树**：

```text
                       面向具身操作的视觉-语言-动作模型 (VLA) 五维全景架构与训练评估体系
                                                    │
   ┌────────────────────────┬───────────────────────┼───────────────────────┬────────────────────────┐
   ▼                        ▼                       ▼                       ▼                        ▼
【1. 模型结构四模块】      【2. 训练数据源三层】     【3. 预训练方法四范式】  【4. 后训练方法三路线】   【5. 模型评估三层级】
 ├─ 观测编码               ├─ 真实机器人轨迹         ├─ 单一领域数据预训练    ├─ 监督微调 (SFT)         ├─ 真实物理环境评估
 │  (语言/RGB/深度/点云/触觉)│  (OXE/DROID/RH20T)     │  (纯机器人域学习策略)  │  (全量/LoRA/OFT 适配)   │  (真机泛化/抗扰动)
 ├─ 特征推理               ├─ 物理仿真合成轨迹       ├─ 跨域分阶段训练        ├─ 强化微调 (RFT)         ├─ 物理仿真器基准评估
 │  (单体 VLM / 分层推理)   │  (LIBERO/RoboCasa)     │  (先图文 VLM 后迁动作) │  (在线交互纠偏与探索)   │  (CALVIN/RLBench/
 ├─ 动作解码               └─ 互联网图文与人类视频   ├─ 跨域数据联合训练      └─ 推理期计算扩展         │   SimplerEnv/LIBERO)
 │  (离散词元/连续 MLP/     (语义常识与无标注时空先验)│  (图文+动作同池共训)      (Inference-Time       └─ 可学习世界模型评估
 │   扩散与流匹配/潜动作)                            └─ 思维链 (CoT) 增强预训练   Scaling / 采样搜索)      (神经仿真器 UniSim 等)
 └─ 分层系统 (高层语义规划 System-2 + 底层高频控制 System-1)
```

### 1. 模型结构拆解：观测编码 $\to$ 特征推理 $\to$ 动作解码

综述将任意具身操作 VLA 抽象为串联三算子映射 $\mathbf{a} _ {t:t+H} \sim \mathcal{D} _ {\text{act}}\big(\mathcal{F} _ {\text{reason}}(\mathcal{E} _ {\text{obs}}(\mathbf{o} _ {\le t}, \ell))\big)$：
- **观测编码层 $\mathcal{E} _ {\text{obs}}$**：从早期单一二维 RGB 图像编码（ViT / [CLIP](/papers/clip/) / [SigLIP](/papers/siglip/) + 卷积 ResNet），快速向**三维几何感知**（深度图、体素与点云编码，如 [3D-VLA](/papers/3d-vla/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/) 抵抗相机视角变化）以及**接触物理模态**（高分辨率视触觉传感器与六维力矩编码，如 [Tactile-VLA](/papers/tactile-vla/)、[TLA](/papers/tla-tactile-language-action/)）扩展，将异构传感器信号对齐投影至统一词元维度。
- **特征推理层 $\mathcal{F} _ {\text{reason}}$**：分为**单层端到端融合**（将视觉、语言、本体状态拼成单一序列送入大模型直接出动作，结构极简但推理周期受大模型拖累）与**多层分层系统**（高层多模态模型低频输出子目标文本、空间可供性热图或潜动作向量，底层轻量策略高频闭环伺服）。
- **动作解码层 $\mathcal{D} _ {\text{act}}$（决定物理执行精度的咽喉）**：演化出四条核心路线——① **离散动作词元化**（将连续控制区间均匀分桶映射进 LLM 词表末尾，如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）；② **直接连续回归头**（MLP / L1 动作块并行回归，如 [OpenVLA-OFT](/papers/openvla-oft/)）；③ **扩散与流匹配生成式动作头**（在连续空间迭代去噪或沿直线速度场积分，如 [Octo](/papers/octo/)、[$\pi_0$](/papers/pi0/)、[CogACT](/papers/cogact/)）；④ **潜动作中介解码**（先预测离散/连续潜动作表征再映射为关节电机量，如 [InstructVLA](/papers/instructvla/)、[villa-X](/papers/villa-x/)）。

### 2. 预训练四范式、后训练三路线与评估三层级

1. **四类预训练范式的梯度权衡**：
   - **单一领域预训练**（如仅在 [Open X-Embodiment](/papers/open-x-embodiment/) 机器人集上从头或轻底座训 [Octo](/papers/octo/)）动作分布纯粹但开放词汇常识弱；
   - **跨域分阶段训练**（先在大规模图文上训好 VLM，再切到机器人轨迹微调，如 [OpenVLA](/papers/openvla/)）工程最省事，但第二阶段极易冲毁第一阶段的语言推理权重；
   - **跨域数据联合训练**（每步 Batch 同时采样互联网图文 VQA 与机器人动作样本联合反向传播，如 [RT-2](/papers/rt-2/)、[PaLM-E](/papers/palm-e/)、[InstructVLA](/papers/instructvla/)）能保住开放语义泛化，但需精细设计损失配比或 MoE 适配器化解参数竞争；
   - **思维链（CoT）增强训练**（显式监督子任务规划、目标边界框、夹爪二维轨迹点等中间推理步骤，如 Embodied CoT / [TraceVLA](/papers/tracevla/)）显著提升了长程可解释性与复杂场景泛化，代价是推理延迟随中间词元数线性增长。
2. **三类后训练与三层评估闭环**：后训练阶段通过**监督微调（SFT）**快速对齐目标工位相机与夹爪，通过**强化微调（RFT，如 [DPPO](/papers/dppo/)）**利用真机/仿真试错突破人类遥操作次优上限，或通过**推理扩展（Inference-Time Scaling，如多候选动作采样 + 价值函数重排序）**免训练以时间换成功率。评估端则由高保真**真实物理台面**、高吞吐可控**物理仿真器**（[CALVIN](/papers/calvin/)、[LIBERO](/papers/libero/)、[RLBench](/papers/rlbench/)、[SimplerEnv](/papers/simpler-env/)）以及新兴的**神经世界模型评估器**（如 [UniSim](/papers/unisim/)，在学到的视频/状态转移模型内低成本闭环预测策略成败）构成互补金字塔。

### 3. 动作解码量化分辨率下界与双峰坍缩定量手算算例

为什么综述强调动作解码从“256 桶离散词元”走向“连续扩散/流匹配专家”是快速发展阶段的分水岭？可用两组精确物理公式算清：

设机械臂某一笛卡尔平移控制轴的工作空间有效跨度为 $[a _ {\min}, a _ {\max}]$，采用 $B$ 个均匀离散词元桶（[RT-2](/papers/rt-2/) 与 [OpenVLA](/papers/openvla/) 标准取 $B = 256$）做均匀量化，则单桶物理步长 $\Delta a _ {\text{bin}}$、单轴最坏量化截断误差 $\varepsilon _ {\text{axis}}$ 与三维空间欧氏最坏定位量化底噪 $\varepsilon _ {\text{3D}}$ 为：

$$\Delta a _ {\text{bin}} = \frac{a _ {\max} - a _ {\min}}{B - 1}, \qquad \varepsilon _ {\text{axis}} = \frac{\Delta a _ {\text{bin}}}{2}, \qquad \varepsilon _ {\text{3D}} = \sqrt{3} \cdot \varepsilon _ {\text{axis}}$$

同时，若面对一个对称圆杯或桌面障碍物，人类示教数据在同一视觉状态 $\mathbf{o} _ {t}$ 下包含左右两条等概率绕行动作模态 $p(\mathbf{a} \mid \mathbf{o} _ {t}) = 0.5 \delta(\mathbf{a} - \mathbf{a} _ {+}) + 0.5 \delta(\mathbf{a} - \mathbf{a} _ {-})$（其中 $\mathbf{a} _ {-} = -\mathbf{a} _ {+}$），任何最小化均方误差 $\mathcal{L} _ {\text{MSE}}(\hat{\mathbf{a}}) = \mathbb{E}\big[\lVert \hat{\mathbf{a}} - \mathbf{a} \rVert _ {2}^{2}\big]$ 的单峰确定性回归头，其理论全局最优解必然坍缩至条件期望：

$$\hat{\mathbf{a}}^{\ast} _ {\text{MSE}} = \mathbb{E}\big[\mathbf{a} \mid \mathbf{o} _ {t}\big] = 0.5 \mathbf{a} _ {+} + 0.5 (-\mathbf{a} _ {+}) = \mathbf{0}$$

#### 最小手算算例（$1.0\text{ m}$ 桌面跨度下 256 桶量化误差 vs 紧公差插装与双峰绕障）

1. **离散分桶的毫米级精度天花板**：设机械臂单步位置目标或归一化工作空间跨度为 $[-0.50\text{ m}, +0.50\text{ m}]$（总跨度 $1000\text{ mm}$），取 $B = 256$ 桶：
   - 单桶宽度 $\Delta a _ {\text{bin}} = 1000\text{ mm} / 255 \approx \mathbf{3.92\text{ mm}}$；
   - 单轴最大舍入误差 $\varepsilon _ {\text{axis}} \approx \mathbf{1.96\text{ mm}}$，三维合成最坏几何量化误差达 $\varepsilon _ {\text{3D}} = \sqrt{3} \times 1.96 \approx \mathbf{3.40\text{ mm}}$！
   - **物理后果**：抓一个直径 $65\text{ mm}$ 的易拉罐（容差 $\pm 15\text{ mm}$）绰绰有余；但若执行 **USB-C 接口插装或精密轴孔装配（配合公差 $\le \pm 0.8\text{ mm}$）**，$3.40\text{ mm}$ 的词表量化底噪已超出物理容差 **$4$ 倍以上**，即使主干 VLM 视觉定位绝对零误差，离散解码器也必定卡死在孔口边缘（注：即便改用步幅限幅在 $\pm 50\text{ mm}$ 的相对增量 $\Delta x$ 分桶，单步量化误差仍有 $0.2\text{ mm}$，且闭环微调时在零点附近的离散跳桶极易引发夹爪抖动）。
2. **双峰绕障算例**：设正前方 $y = 0$ 处立有一根直径 $40\text{ mm}$ 的立柱，示教集中一半轨迹向左偏转 $\mathbf{a} _ {+} = +60\text{ mm}$ 绕过，另一半向右偏转 $\mathbf{a} _ {-} = -60\text{ mm}$ 绕过。单峰 MSE 回归头直接算出均值 $\hat{a}^{\ast} = 0\text{ mm}$——**笔直撞向立柱正中心**；而基于分数阶梯度场或直线速度场积分的 [Diffusion Policy](/papers/diffusion-policy/) / [$\pi_0$](/papers/pi0/) 流匹配动作解码器，则会根据初始高斯噪声 $\mathbf{a}^{0}$ 的符号干净收敛至 $+60\text{ mm}$ 或 $-60\text{ mm}$ 任一合法单侧分支。

---

## 代表方法横向对比与工程账本

下表依据本综述的五维分类框架，对具身操作演进脉络上的 9 个标志性系统进行结构化对照：

| 代表模型 | 演进阶段 | 观测编码模态 | 特征推理拓扑 | 动作解码机制 | 预训练范式（4 类） | 后训练与核心评估（3 类） |
| --- | :---: | --- | --- | --- | --- | --- |
| **[RT-1](/papers/rt-1/)** | 探索阶段 | 多帧 RGB + FiLM 语言融合 | TokenLearner + Transformer | 256 桶离散动作词元 | 单一领域预训练（13 万条真机轨迹） | 真机日常办公厨房抓放（低频 ~3 Hz） |
| **[RT-2](/papers/rt-2/)** | 快速发展 | 2D RGB + 自然语言 | 单体超大规模 VLM（PaLI-X 55B / PaLM-E 12B） | 256 桶字符串/词表离散词元 | **跨域数据联合训练**（互联网图文 + 机器人轨迹） | 涌现符号/常识推理；云端推理仅 1–3 Hz |
| **[Octo](/papers/octo/)** | 快速发展 | 多视角 RGB + 语言 / 目标图 | 轻量 Transformer 主干（93M） | 小型连续**扩散动作头** | 单一领域跨本体预训练（[OXE](/papers/open-x-embodiment/) 80 万轨迹） | 快速 SFT 微调适配新机械臂与新传感器槽位 |
| **[OpenVLA](/papers/openvla/)** | 快速发展 | 2D RGB（DINOv2 + SigLIP 双编码）+ 语言 | 单体 7B Llama-2 主干 | 256 桶自回归离散词元 | **跨域分阶段训练**（Prismatic VLM $\to$ OXE 97 万轨迹） | LoRA SFT 微调；开源基线，真机与 [LIBERO](/papers/libero/) |
| **[3D-VLA](/papers/3d-vla/)** | 快速发展 | **3D 点云 / 深度 + RGB** + 语言 | 3D 空间对齐 LLM 主干 + 世界模型想象 | 3D 目标位姿词元 + 具身扩散生成 | 跨域 3D 场景与交互数据预训练 | 提升遮挡与跨视角三维空间定位鲁棒性 |
| **[Tactile-VLA](/papers/tactile-vla/)** | 快速发展 | **视触觉/力传感器** + RGB + 语言 | 跨模态触觉-视觉对齐 VLM | 接触力感知动作调制输出 | 分阶段视觉语言 + 触觉接触对齐训练 | SFT 微调；专攻易碎物、插拔与力敏感接触真机评估 |
| **[$\pi_0$](/papers/pi0/)** | 快速发展 | 多路 RGB + 语言 + 高维本体关节态 | PaliGemma VLM + 独立动作专家（共 3.3B） | **条件流匹配**（Flow Matching 连续块，$50\text{ Hz}$） | 跨域分阶段 + 万小时多本体真机预训练 | SFT 高质量精调；胜任叠衣服、装盒等高动态变形操作 |
| **[CogACT](/papers/cogact/)** | 快速发展 | 2D RGB + 语言 | 认知 VLM 主干 + 解耦动作模块 | 专用 **DiT 扩散动作变换器**（条件于认知特征） | 跨域分阶段（VLM 底座 + OXE 大规模动作预训练） | SFT 微调；在 [SimplerEnv](/papers/simpler-env/) 与真机大幅超越离散解码 |
| **[InstructVLA](/papers/instructvla/)** | 快速发展 | RGB（Eagle2 ViT + DINOv2）+ 复杂指令 | 2B VLM + **MoE LoRA 双专家** | $N=64$ **潜动作** + FiLM 流匹配动作专家 | 分阶段动作预训练 + **跨域联合 VLA-IT**（含 CoT） | SFT + 推理期文本思维链扩展；`SimplerEnv-Instruct` 零样本泛化 |

---

## 失效边界与可证伪开放问题

结合综述在末尾指出的泛化性、实时性、多模态融合与虚实评估瓶颈，可将具身操作 VLA 尚未攻克的硬边界收敛为 **4 个可严格检验与证伪的开放问题**：

1. **跨域联合训练（Co-Training）的注意力特征竞争与负迁移边界**：
   - **核心症结**：综述将“跨域数据联合训练”列为兼顾语义与动作的主力路线，但共享注意力层同时拟合“跨视角不变的高层语义问答”与“对像素平移极度敏感的末端微操”时存在表征拉扯。
   - **可证伪实验设计**：在固定总算力预算与相同机器臂数据集下，系统扫描图文 VQA 数据与机器人动作数据的混合采样比 $\rho \in \lbrace 0:1, 0.2:0.8, 0.5:0.5, 0.8:0.2 \rbrace$，对比无专家隔离的单体稠密 VLA 与带 MoE 路由（如 [InstructVLA](/papers/instructvla/)）架构在**亚毫米精密插装成功率**与 **`MMMU` 多模态得分**上的帕累托曲线；若稠密单体模型在所有 $\rho > 0.2$ 处均较 $\rho = 0$ 出现精密操作成功率统计显著下滑（$>5\%$），即证实无参数路由隔离的暴力混训存在不可消除的几何精度税。
2. **千赫兹触觉/力控信号进入低频词元化 VLM 的带宽瓶颈（High-Rate Force vs. Low-Rate Token Bottleneck）**：
   - **核心症结**：现有触觉 VLA 多把触觉图像降采样到与 RGB 相同的 $5\text{--}15\text{ Hz}$ 塞入 VLM 主干，但真实插拔卡阻或滑移发生在 $5\text{--}10\text{ ms}$（$100\text{--}200\text{ Hz}$）窗口内。
   - **可证伪实验设计**：在盲态紧公差轴孔装配（孔径间隙 $0.2\text{ mm}$）与易滑玻璃杯防滑握持任务上，对照“触觉词元直接进 VLM 主干（$10\text{ Hz}$）”与“VLM 仅输出阻抗刚度矩阵/潜动作，触觉直连底层 $200\text{ Hz}$ 快系统流匹配/导纳环”；若前者在摩擦系数突变扰动下破损/卡死率高出后者 $3\times$ 以上，则证伪“纯靠主干级多模态词元拼接即可解决接触丰富操作”的路线。
3. **强化后训练（RFT）在真机交互中的奖励黑客与硬件磨损代价**：
   - **核心症结**：综述指出强化微调虽有望突破模仿学习天花板，但尚缺稳定里程碑——原因在于用 VLM 自动判别成功与否作为稀疏奖励时，策略极易学会卡视角遮挡欺骗视觉判别器，或通过高冲击力猛砸完成装配。
   - **可证伪实验设计**：以“峰值接触力越限次数 + 累计关节扭矩冲击功 + 人工盲测真实完工率”联合审计真机 RFT 过程；检验在不引入物理力矩惩罚与独立几何验证传感器时，纯 VLM 视觉奖励驱动的 VLA 强化微调是否在 $<500$ 次交互内系统性退化为高冲击力或视觉欺骗行为。
4. **可学习世界模型评估器（World-Model-as-Evaluator）在分布外接触失败上的排序失真**：
   - **核心症结**：综述展望用神经世界模型（如视频生成仿真器）替代昂贵真机评测 VLA 策略，但纯像素预测世界模型常在夹爪与物体发生微小打滑时生成“物体凭空吸附在夹爪上”的物理幻觉画面。
   - **可证伪实验设计**：选取 $10$ 个不同架构/检查点的 VLA 策略，在同一组含分布外摩擦与重心的真实台面任务上测出真实成功率排名 $\mathbf{r} _ {\text{real}}$，再分别测出刚体物理仿真器（如 [SimplerEnv](/papers/simpler-env/)）与视频世界模型评估器给出的预测排名 $\mathbf{r} _ {\text{WM}}$，计算斯皮尔曼等级相关系数 $\rho _ {s}$；若在接触密集型任务上 $\rho _ {s}(\mathbf{r} _ {\text{real}}, \mathbf{r} _ {\text{WM}}) < 0.5$，则证伪无显式刚柔接触物理约束的视频生成模型可独立充当操作策略裁判的假设。

---

## 技术谱系与导读关联

- **教程主线锚点**：本篇是串联本站整个具身操作板块的中文权威总纲，直接对齐 [Ch04: 具身智能全景地图](../guide/ch04-landscape.md)、[Ch11: RT-1 与 RT-2 演进](../guide/ch11-rt1-rt2.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)、[Ch18: 触觉与多模态感知](../guide/ch18-multimodal.md) 与 [Ch21: 核心数据集与基准全景](../guide/ch21-datasets.md)。
- **三篇核心操作/VLA 综述的互补阅读法**：
  - **想建立“结构-数据-预训练-后训练-评估”工程模块全图**：先读本篇（《自动化学报》2026 综述）；
  - **想深挖“自然语言在控制环路里究竟充当奖励评估、策略条件、符号规划还是端到端统一建模”**：对照阅读 IJRR 综述 [A Survey of Language-Conditioned Robot Manipulation](/papers/language-conditioned-manipulation-survey/)；
  - **想算清“怎么把推理延迟、训练卡时与遥操作采集成本砍下来部署上机”**：接续阅读 [Efficient VLA Survey](/papers/efficient-vla-survey/)。

---

## 原文信息

```bibtex
@article{li2026vlamanipulationsurvey,
  title   = {Survey of Vision-Language-Action Models for Embodied Manipulation},
  author  = {Li, Hao-Ran and Chen, Yu-Hui and Cui, Wen-Bo and Liu, Wei-Heng and Liu, Kai and Zhou, Ming-Cai and Zhang, Zheng-Tao and Zhao, Dong-Bin},
  journal = {Acta Automatica Sinica (自动化学报)},
  volume  = {52},
  number  = {1},
  pages   = {18--51},
  year    = {2026},
  doi     = {10.16383/j.aas.c250394},
  note    = {arXiv preprint arXiv:2508.15201}
}
```

- **arXiv 预印本**：[https://arxiv.org/abs/2508.15201](https://arxiv.org/abs/2508.15201)
- **《自动化学报》正式出版 DOI**：`10.16383/j.aas.c250394`
