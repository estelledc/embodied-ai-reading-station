---
title: "DexVLA"
slug: dexvla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2502.05855"
venue: arXiv
year: 2025
era: frontier
num: 117
generated_at: 2026-07-01
---

# DexVLA：插件式十亿参数扩散动作专家与内生分步推理的跨本体灵巧控制模型

## 一句话总结（TL;DR）

针对主流 VLA“数十亿参数堆在 VLM、动作头仅几千万参数”的架构失衡与超长程任务依赖外部规划器两大痛点，DexVLA 以 Qwen2-VL-2B 为认知底座，外接 10 亿参数多头扩散动作专家（ScaleDP-H，32 层、隐维 1280），配合“跨本体扩散预热 → 本体对齐 → 长程专项适应”三阶段具身课程学习与内生分步推理生成，仅用约 100 小时预训练数据并在单张 A6000 上达到 60 Hz 控制吞吐，在无专项微调双臂叠衬衫（0.92 分）、直接指令叠脏衣服（0.40 vs π0 的 0.20）及百条示范迁移灵巧手/双臂新本体（0.90 分）上全面领先。

## 场景与核心痛点

把一件揉成一团的脏衬衫从桌面抓起、抖开、抚平双袖褶皱再对称折叠整齐，耗时往往超过 2 分钟，涉及数十次双臂协同抓取与柔性织物接触形变。要让一套通用 VLA 同时驾驭单臂、双臂与 12 自由度多指灵巧手完成此类复杂操作，前代方案暴露出三处结构性卡点：

1. **“巨脑小手”的容量倒挂与数据低效**：以 [OpenVLA](/papers/openvla/)（7B VLM 直出离散词元，耗用约 4000 小时数据）和 [π0](/papers/pi0/)（3B VLM 外接约 300M 动作专家，耗用约 10000 小时数据）为代表的模型，把 90% 以上的参数预算投在互联网静态图文预训练的 VLM 上，而真正负责拟合高频接触动力学与多峰轨迹流形的动作生成模块只有几百万至几亿参数。对于柔性衣物形变与 12-DoF 灵巧手多指耦合控制，过小的动作头成为真正的表征瓶颈。
2. **超长程任务强依赖外部固定频率规划器**：面对超 2 分钟的多阶段任务，单条高层指令（“把衣服叠好”）跨度太大，扩散动作头无法独立跨越十余个子阶段；即便强如 π0 也需外挂类似 [SayCan](/papers/saycan/) 的高层规划器按固定周期（如每 2 秒）刷新子指令。然而不同操作阶段的自然耗时差异悬殊——拎起衣角只需 1 秒，抚平顽固褶皱可能耗时 8 秒——机械按每 2 秒切片既破坏端到端闭环，又会在慢阶段制造冗余重复状态、在快阶段引发切换滞后。
3. **十亿级扩散动作专家冷启动端到端联训发散**：若简单将扩散动作头直接放大至 10 亿参数，并在随机初始化状态下与数十亿参数的 VLM 端到端联合反向传播，随机扩散头的剧烈梯度噪声会冲击 VLM 语义表征，同时 VLM 未对齐的条件信号也无法引导庞大去噪网络收敛，导致模型完全无法学出有效动作（实测成功率为 0）。

## 方法拆解

DexVLA 通过“Qwen2-VL-2B + 1B 多头 ScaleDP-H”扭转参数配比，并用**三阶段具身课程学习**解决十亿动作专家冷启动难题，同时把高层任务分解内化为**自生成分步推理（Sub-step Reasoning）**。

### 1. 张量级输入 → Qwen2-VL-2B 双路条件 → ScaleDP-H 1B 扩散专家 → 输出链路

```text
多相机视角 RGB 图像 [V_cam, 240, 320, 3] + 自然语言高层指令 ℓ
   │
   ▼ Qwen2-VL-2B 视觉-语言主干 (28 层, 隐维 d_VLM = 1536, MLP 中间维 8960)
   │
   ├──► 1) 内生分步推理文本输出 (每约 5 秒自适应切分子步, 如 "flatten left sleeve")
   │         └──► 推理词元隐状态 h_t^{reason} [M_r, 1536]
   │                └──► FiLM 参数生成器 ──► 缩放 γ [1280], 平移 β [1280] ──┐
   │                                                                      ▼
   └──► 2) 动作条件隐状态 h_t^{act} [M_a, 1536] ──► 2 层 Linear + LayerNorm 投影 + FiLM 调制
                                                          │ 输出调制后条件张量 c̃_t [M_a, 1280]
                                                          ▼
本体状态 s_t + 加噪动作块 A_t^{(k)} [50, D_a^{(e)}] ──► ScaleDP-H 十亿参数扩散动作专家 (1B 参数)
 + 扩散时间步 k                                         (32 层 Transformer, 隐维 d_DP = 1280, 16 头)
                                                          │
                                                          ▼ 跨本体多输出头路由 (Multi-Head Output)
                                        ┌─────────────────┼──────────────────────┐
                                        ▼                 ▼                      ▼
                               Head 1: 双臂 AgileX   Head 2: Franka+12-DoF  Head 3: 双臂 UR5e
                                 [50, 14] 动作块       灵巧手 [50, 19] 动作块   [50, 14] 动作块
                                        └─────────────────┼──────────────────────┘
                                                          ▼ 10 步 DDIM 快速去噪采样
                                              单卡 A6000 等效 60 Hz 连续轨迹控制输出
```

核心架构的张量规格与设计要点如下：

1. **认知底座与双通道接口（Connector + FiLM 调制）**：输入多视角 $320 \times 240 \times 3$ RGB 图像与语言指令，经 [Qwen-VL](/papers/qwen-vl/) 家族的 **Qwen2-VL-2B**（28 层，隐层维度 $1536$）编码后分出两条协同通路：
   - **动作语义投影通路**：VLM 输出的动作条件隐表征经类似 [LLaVA](/papers/llava/) 的两层线性连接器加 LayerNorm（$1536 \to 1280$）映射至扩散专家维度；
   - **内生分步推理 FiLM 通路**：在复杂长程任务中，VLM 先自回归生成当前阶段的子步自然语言推理词元（标注粒度约为每 5 秒一个语义子步，作为**中间语言输出监督**而非外部输入），推理词元特征经 **FiLM（Feature-wise Linear Modulation）** 层生成逐通道仿射缩放与平移向量 $(\boldsymbol{\gamma}, \boldsymbol{\beta}) \in \mathbb{R} ^ {1280} \times \mathbb{R} ^ {1280}$，对连接器输出的动作条件做动态调制，把高层子目标直接拧进底层运动基元生成空间。
2. **ScaleDP-H 十亿参数多头扩散动作专家**：弃用传统的百万参数级 1D-UNet，采用基于 Transformer 扩展的 **ScaleDP-H（32 层，隐维 $1280$，16 个注意力头，总参数约 1B）**。为兼容异构机器人混训且避免不同构型动作分布互相污染（类似 [Octo](/papers/octo/) 的设计哲学），32 层 Transformer 主干在所有本体间完全共享以沉淀通用接触运动先验，仅在顶层挂载**本体专属输出线性头（Multi-Head）**——第 $e$ 号本体对应输出形状为 $[H, D _ {a} ^ {(e)}]$（动作块时域步长 $H = 50$，推理期采用 **10 步 DDIM** 采样）。

### 2. 三阶段具身课程学习配方（原文 Table I）

为让 1B 参数的 ScaleDP-H 稳定收敛且仅靠约 **100 小时**跨本体预训练数据即发挥大容量优势，论文设计了严格递进的三阶段课程（全部采用 AdamW 优化器，$\beta _ {1} = 0.9, \beta _ {2} = 0.95$，权重衰减 $0.0$）：

| 训练阶段 | 参与训练与冻结的模块 | 数据与监督配置 | 学习率与调度（5 Epochs） | 核心解决的问题 |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 1：跨本体动作专家独立预热** | **仅训 1B ScaleDP 多头专家**（暂不接 Qwen2-VL；临时配 ResNet-50 图像 + DistilBERT 语言 + FiLM） | 约 100 小时多本体异构轨迹（单臂/双臂/灵巧手） | $1 \times 10 ^ {-4}$（Constant） | 单独预热 1B 随机扩散参数，习得跨本体通用抓放运动基元，避免联训梯度崩溃 |
| **Stage 2：本体特定 VLA 对齐** | 接上 Qwen2-VL-2B，**冻结 VLM 视觉编码器**，联训 VLM 语言层 + Connector/FiLM + 1B ScaleDP | 单一目标本体多任务数据 + 分步推理中间输出监督 | $2 \times 10 ^ {-5}$（Constant） | 消除 Stage 1 跨本体干扰，将 VLM 语义/分步推理精准接地到目标身体（完成后已可直接叠衬衫） |
| **Stage 3：高难长程专项后训练** | 同 Stage 2 可训范围 | 超长程任务（如叠脏衣服）流畅示范 + 人工核验分步推理 | $2 \times 10 ^ {-5}$（Cosine 衰减） | 攻克 >2 分钟高形变软体操作的状态切分与长链累积误差 |

### 3. 核心公式与容量配比 / 60 Hz 吞吐手算算例

**（1）FiLM 分步推理调制与扩散-语言联合损失（原文 $\alpha = 1.0$）**

设连接器对动作隐状态 $\mathbf{h} _ {t} ^ {\text{act}} \in \mathbb{R} ^ {1536}$ 的基础投影为 $\mathbf{u} _ {t} = \text{LN}(\mathbf{W} _ {2} \sigma(\mathbf{W} _ {1} \mathbf{h} _ {t} ^ {\text{act}})) \in \mathbb{R} ^ {1280}$，分步推理隐状态 $\mathbf{h} _ {t} ^ {\text{reason}}$ 生成仿射参数 $(\boldsymbol{\gamma}, \boldsymbol{\beta})$，则调制后送入第 $e$ 号本体扩散头的条件特征 $\tilde{\mathbf{c}} _ {t}$ 及 Stage 2/3 总损失（连续动作扩散去噪损失 $\mathcal{L} _ {\text{diff}}$ 加内生分步推理下一词元交叉熵损失 $\mathcal{L} _ {\text{ntp}}$）为：

$$\tilde{\mathbf{c}} _ {t} = \boldsymbol{\gamma}\left(\mathbf{h} _ {t} ^ {\text{reason}}\right) \odot \mathbf{u} _ {t} + \boldsymbol{\beta}\left(\mathbf{h} _ {t} ^ {\text{reason}}\right)$$

$$\mathcal{L} _ {\text{diff}}(\theta, \phi, \psi) = \mathbb{E} _ {\mathbf{A} _ {t}, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), k}\left[\left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta} ^ {(e)}\left(\mathbf{A} _ {t} ^ {(k)}, k, \tilde{\mathbf{c}} _ {t}, \mathbf{s} _ {t}\right) \right\rVert _ {2} ^ {2}\right]$$

$$\mathcal{L} _ {\text{total}} = \mathcal{L} _ {\text{diff}} + \alpha \cdot \mathcal{L} _ {\text{ntp}} = \mathcal{L} _ {\text{diff}} - \alpha \sum _ {j=1} ^ {M _ {r}} \log p _ {\phi}\left(r _ {j} \mid r _ {<j}, \mathbf{I} _ {t}, \ell\right)$$

其中 $\mathbf{A} _ {t} \in \mathbb{R} ^ {50 \times D _ {a} ^ {(e)}}$ 为未来 $H = 50$ 步真值连续动作块，$r _ {1:M _ {r}}$ 为当前阶段自回归输出的分步推理词元序列，所有实验中权重系数固定取 $\alpha = 1.0$。

**（2）最小手算算例：动作容量占比反转与单卡 A6000 60 Hz 动作吞吐核算**

1. **“认知 vs 动作”参数预算占比核算**：
   - 传统轻量动作头 VLA（如 7B VLM 外接 10M MLP/小扩散头）：动作专家参数占比仅为 $10 / 7010 \approx 0.14\%$；
   - [π0](/papers/pi0/)（约 3B VLM + 约 300M 流匹配动作专家）：动作专家参数占比约为 $300 / 3300 \approx 9.09\%$；
   - **DexVLA**（Qwen2-VL-2B 约 2B + ScaleDP-H 约 1B）：总参数约 3B，其中专职连续轨迹去噪的动作专家占比高达 $1.0 / (2.0 + 1.0) = 33.3\%$，在总规模不膨胀的前提下把动作流形拟合容量拉高了 3 至 10 倍。
2. **10 步 DDIM + $H = 50$ 动作块支撑 60 Hz 实时控制账本**：
   - 在单张 NVIDIA RTX A6000 GPU 上，若要求机械臂以 $f _ {\text{ctrl}} = 60\text{ Hz}$ 连续输出关节/末端指令，留给每一步动作的平均计算时间预算为 $\Delta t _ {\text{step}} = 1000\text{ ms} / 60 \approx 16.67\text{ ms}$；
   - 由于 ScaleDP-H 采用 **10 步 DDIM** 并行去噪一次性生成未来 **$H = 50$ 步**连续动作块 $\hat{\mathbf{A}} _ {t} \in \mathbb{R} ^ {50 \times D _ {a} ^ {(e)}}$，且分步推理文本仅在子任务阶段切换（约每 $5\text{ s}$，即约每 $300$ 个控制步）时重生成，单次完整前向（Qwen2-VL-2B 视觉语言条件提取 + 10 步 1B Transformer 去噪）只需控制在 $50 \times 16.67\text{ ms} \approx 833\text{ ms}$ 以内即可完全覆盖整块窗口（实测单次块推理远低于该阈值，摊薄后单卡动作吞吐稳定达到 **60 Hz**），彻底消除了 7B 逐词元自回归模型（仅 3–6 Hz）在柔顺操作中的卡顿。

## 关键实验与消融

### 1. 无专项微调多任务与视觉泛化评测（Stage 2 权重直接测试，原文 Table II 及主对比实验）

仅训练到 Stage 2（未经过任何单任务专项 Stage 3 微调，预训练数据仅约 100 小时，每项任务评测 10 次试验取里程碑归一化平均分），在双臂 AgileX 平台上对比 [OpenVLA](/papers/openvla/)、[Octo](/papers/octo/) 与 [Diffusion Policy](/papers/diffusion-policy/)：

| 评测任务 / 视觉泛化维度 | 评价尺度 | OpenVLA / Octo / Diffusion Policy | DexVLA（仅 Stage 2） | 核心结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Shirt Folding（双臂叠衬衫，已见分布）** | 满分 3 归一化（0~1） | **0.00**（无法完成有效折叠步骤） | **0.92** | 一套权重无需单任务精调即可稳定叠衣 |
| **Shirt Folding — Novel Object（未见新衣物）** | 归一化得分（Table II） | 接近 0.00 | **0.78** | 跨颜色、材质与版型保持折叠结构 |
| **Shirt Folding — Novel Scene（未见新桌面背景）** | 归一化得分（Table II） | 接近 0.00 | **0.78** | 继承 Qwen2-VL 开放视觉抗背景干扰能力 |
| **Shirt Folding — Novel Object & Scene（双未见）** | 归一化得分（Table II） | 接近 0.00 | **0.56** | 物体与环境同时剧变仍过半完成 |
| **Bin Picking & Table Bussing（杂物分拣/收桌）** | 多阶段平均得分 | 仅零星抓起单件，总分极低 | **显著领先各基线** | 多头大模型预热支撑多技能共存 |

### 2. 超长程直接指令（对比 π0 与外部 SayCan）及跨新本体迁移

| 实验组别 | 具体任务与硬件平台 | 对照模型 / 方案 | 对照成绩 | DexVLA（本文） |
| :--- | :--- | :--- | :---: | :---: |
| **超长程直接指令**（>2 分钟） | **Laundry Folding（杂乱脏衣服展平折叠，4 里程碑）** | [π0](/papers/pi0/)（无外部规划直接下指令） | 0.20 | **0.40**（得分翻倍） |
| **高层规划方式对比** | **Table Bussing (Hard)（高难度长程收拾餐桌）** | DexVLA 外接固定 2s 周期 [SayCan](/papers/saycan/) | 0.58 | **0.70**（内生自适应推理胜出） |
| **少样本迁移全新本体** | **双臂 UR5e 装箱 + Franka 配 12-DoF 灵巧手倒饮料** | Diffusion Policy / OpenVLA（≤100 条演示） | 明显落后 / 挣扎 | **0.90**（仅用 ≤100 条新本体演示） |
| **零样本末端跨构型替换** | **Franka 二指夹爪策略零样本换装 1-DoF Inspire 灵巧手** | 抓取 30 类未见日常物体 | — | **0.60**（零样本跨夹具泛化） |

### 3. 动作专家规模、分步推理与三阶段课程消融（原文 Table IV & Table V）

在双臂叠衬衫（Shirt Folding）与超长程叠脏衣服（Laundry Folding）上逐一把关三个核心假设：

| 消融维度 | 具体变体配置 | 叠衬衫归一化得分 | 叠脏衣服归一化得分 | 机制归因 |
| :--- | :--- | :---: | :---: | :--- |
| **动作专家参数规模**（Table IV） | 传统 1D-UNet 扩散头（**93M**） | 0.17 | — | 小动作头容量触顶，无法拟合复杂衣物形变流形 |
| **动作专家参数规模**（Table IV） | ScaleDP 中号扩散专家（**410M**） | 0.63 | — | 放大动作专家立竿见影（+0.46） |
| **动作专家参数规模**（Table IV） | **ScaleDP-H 十亿扩散专家（1B，完整版）** | **0.92** | **0.40** | **坐实动作表征容量是 VLA 灵巧控制主瓶颈** |
| **内生分步推理消融**（Table V） | 去掉分步推理，改用单条直接指令训扩散专家 | 0.07 | — | 无中间子步解耦，长序列多峰状态严重混叠 |
| **内生分步推理消融**（Table V） | Stage 2 与 Stage 3 全程去掉分步推理 | **0.00** | **0.00** | 长程任务彻底瘫痪 |
| **三阶段课程消融** | 跳过 Stage 1 预热（随机 1B 专家直接接 VLM 联训） | **0.00** | **0.00** | 1B 扩散网络冷启动优化失败，学不出任何有效动作 |
| **三阶段课程消融** | 仅 Stage 1 + Stage 2（跳过 Stage 3 专项后训练） | **0.92** | **0.00** | 超高难软体长程任务必须靠 Stage 3 高一致性示范收口 |

## 失效边界与工程代价

1. **超长程高形变软体操作距离工业可靠仍有大段鸿沟**：即便走完三阶段课程，在超过 2 分钟、随机揉成团的叠脏衣服（Laundry Folding）直接指令评测中，DexVLA 平均里程碑得分也仅为 **0.40**（虽然已是 π0 0.20 的两倍）。一旦衣物中途翻折缠绕或滑脱指尖，缺乏多轮闭环错误检测与重抓恢复策略会导致后续子步连锁失效。
2. **分步推理半自动标注与人工质检成本**：内生分步推理并非凭空涌现，Stage 2 与 Stage 3 训练数据必须切分出每约 5 秒一段的语义子步标签。尽管论文借助 Gemini 2.0 配合 Grounding-DINO 搭建了半自动标注管线，但在 Stage 3 高难任务上仍需人工逐条核验边界与语义准确性，扩大任务库时存在标注摩擦。
3. **十亿动作专家冷启动脆弱与跨本体负迁移**：消融证实跳过 Stage 1 预热直接联训得分为 0，且 Stage 1 多本体混训对单一目标本体存在一定负干扰，必须经过 Stage 2 单本体专属数据对齐才能恢复高精度，无法跳过 Stage 2 零样本直控任意新构型双臂。
4. **冻结视觉编码器与纯视觉无触觉上限**：Stage 2 冻结了 Qwen2-VL 的视觉编码器以节省算力并防遗忘，但在衣物同色双层叠压边缘识别以及灵巧手握持易瘪纸杯/倾倒液体等力敏感场景中，纯 RGB 无触觉力反馈制约了精细力控上限。

## 技术谱系与导读关联

- **上游技术渊源**：连续去噪动作生成源自 [Diffusion Policy](/papers/diffusion-policy/)（详见 [Ch13：扩散策略与流匹配](../guide/ch13-diffusion-policy.md)）及其 Transformer 规模化扩展 ScaleDP；多头跨本体共享主干架构借鉴自 [Octo](/papers/octo/)；视觉语言连接器与多阶段对齐范式承接自 [LLaVA](/papers/llava/) 与 [Qwen-VL](/papers/qwen-vl/)（详见 [Ch09：BLIP-2 与 LLaVA](../guide/ch09-blip2-llava.md)）。
- **同族 VLA 深度对照**：
  - 对照 [OpenVLA](/papers/openvla/) 与 [RT-2](/papers/rt-2/)：证明用“2B VLM + 1B 连续扩散动作专家 + 100 小时数据”完胜“7B VLM + 离散动作词元 + 4000 小时数据”；
  - 对照 [π0](/papers/pi0/) 与 [π0.5](/papers/pi05/)：π0 需要外接高层策略辅助分解超长程洗衣叠衣任务，而 DexVLA 通过把分步推理作为中间文本输出训练、再用 FiLM 注入 1B 动作专家，率先在单一模型内部闭环了高层子步切分与底层连续控制（后续 π0.5 与 [EO-1](/papers/eo-1/) 也走向了交错语义子步推理与连续动作统一训练的道路）；
  - 对照 [CogACT](/papers/cogact/) 与 [RDT-1B](/papers/rdt-1b/)：CogACT 将 DiT 动作头扩展到 308M（DiT-Large），DexVLA 与 RDT-1B 则进一步把扩散动作网络推上 **1B–1.2B** 量级，共同确立了“动作专家同样需要十亿级 Scaling”的赛道共识。
- **站内导读跳转**：对应 [Ch12：OpenVLA 与分层/专家化 VLA 演进](../guide/ch12-openvla-vlas-mla.md) 及 [Ch13：扩散策略](../guide/ch13-diffusion-policy.md)。

## 原文信息

- **论文标题**：DexVLA: Vision-Language Model with Plug-In Diffusion Expert for General Robot Control
- **发表年份**：2025（arXiv 预印本）
- **arXiv 链接**：[https://arxiv.org/abs/2502.05855](https://arxiv.org/abs/2502.05855)
- **项目主页**：[https://dex-vla.github.io/](https://dex-vla.github.io/)

```bibtex
@article{wen2025dexvla,
  title   = {DexVLA: Vision-Language Model with Plug-In Diffusion Expert for General Robot Control},
  author  = {Wen, Junjie and Zhu, Yichen and Li, Jinming and Tang, Zhibin and Shen, Chaomin and Feng, Feifei},
  journal = {arXiv preprint arXiv:2502.05855},
  year    = {2025}
}
```
