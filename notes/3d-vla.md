---
title: "3D-VLA"
slug: 3d-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.09631"
venue: ICML
year: 2024
era: frontier
num: 114
generated_at: 2026-07-01
---

# 3D-VLA：融合三维点云感知与目标态扩散想象的生成式世界模型

## 一句话总结（TL;DR）

针对传统 2D VLA 丢失三维空间深度与缺乏动作后果前瞻推演的两大短板，3D-VLA 以 BLIP-2（Flan-T5-XL）为骨干引入三维场景特征与空间-动作交互词表，并通过 Transformer 投影器对齐预训练的具身 RGB-D 与点云扩散解码器，先生成任务完成后的三维目标状态再自回归解码 7-DoF 离散动作序列；配合从 2D 具身视频自动提炼的 200 万条 3D-语言-动作样本，在三维定位（IoU 29.33%）、RLBench 与 CALVIN 规划基准上显著超越 2D 与无目标推演基线。

## 场景与核心痛点

在杂乱厨房台面上执行指令“把最远端的马克杯绕过前排牛奶盒放进中间抽屉”时，机器人不仅要算出牛奶盒与马克杯在相机光轴方向（$z$ 轴）的前后距离差，还要预判抽屉拉开后的三维空间位置与夹爪避障轨迹。在 3D-VLA 之前，四类主流路线都在这一闭环上存在明显断点：

1. **2D VLA 的透视坍缩与反应式映射**：以 [RT-2](/papers/rt-2/)、[PaLM-E](/papers/palm-e/) 和 [OpenVLA](/papers/openvla/) 为代表的 2D 模型只接收单帧或多帧平面 RGB 图像 $\mathbf{I} \in \mathbb{R} ^ {H \times W \times 3}$，三维几何沿相机射线坍缩为二维像素，模型只能靠遮挡边缘与透视尺度间接猜测深度，面对“最远”“书本后方”等空间方位指令极易抓空或撞击前排障碍物；同时它们直接拟合“当前观测 → 下一步动作”的条件反射映射，不具备推演“执行动作后世界会变成什么样”的内部动力学模型。
2. **静态三维语言模型缺乏未来推演与控制输出**：以 3D-LLM 为代表的三维多模态语言模型虽然将点云或多视角三维特征接入大语言模型，能回答当前可见场景的静态几何问题，但无法生成超出当前观测状态的未来目标几何（例如被拉开后的抽屉点云），也未打通到底层机械臂 7-DoF 动作空间的执行链路。
3. **通用图像/视频扩散模型的几何失真**：若直接调用互联网预训练视频生成模型（如 Runway）或像 DreamLLM 那样直接冻结通用 Stable Diffusion 来预测“拉开抽屉”后的未来帧，由于缺乏机器人固定视角几何约束与局部刚体交互先验，生成的图像会出现相机视角漂移、背景纹理重绘与刚体扭曲崩坏，无法充当动作规划的空间锚点。
4. **具身三维监督数据荒**：超过 95% 的公开机器人操作与人类交互数据集（如 [Open X-Embodiment](/papers/open-x-embodiment/)）仅记录了 2D RGB 视频流与末端动作，既无时序一致的度量深度与彩色点云，也缺少被操作物体的三维轴对齐包围盒（AABB）标注。

## 方法拆解

3D-VLA 由“200 万条具身三维数据自动提炼流水线”与“3D-LLM 认知底座 + 投影器对齐具身扩散世界模型”两部分耦合构成。

### 1. 200 万条具身三维数据自动提炼流水线

为补齐三维监督信号，论文从 12 个 [Open X-Embodiment](/papers/open-x-embodiment/) 子集、Dobb-E、[RH20T](/papers/rh20t/)、[RLBench](/papers/rlbench/)、[CALVIN](/papers/calvin/) 机器人数据集以及 Epic-Kitchens、HOI4D 人-物交互数据集中，通过四步几何与语义管线自动合成 `<3D 场景, 语言指令, 3D 包围盒, 未来目标态, 7-DoF 动作>` 训练元组：

- **跨帧尺度一致的单目深度抬升**：对无真值深度的 2D 视频帧，先用零样本深度估计器 ZoeDepth 逐帧推理初始深度图 $\hat{\mathbf{D}} _ {t}$；为消除逐帧独立估计的尺度跳变，用 RAFT 计算相邻帧稠密光流，在固定相机片段中筛选光流幅值接近零的静态背景像素集合 $\mathcal{B} _ {t}$，求解全局缩放系数对齐相邻帧背景深度，再结合相机内参矩阵 $\mathbf{K}$ 与外参将 RGB-D 像素反投影为三维彩色点云 $\mathbf{P} _ {t} \in \mathbb{R} ^ {N \times 6}$（每点含 $(x, y, z, r, g, b)$）。
- **被操作物体 3D AABB 自动标注**：用 spaCy 对任务文本做句法分析提取名词短语，送入开放词汇分割模型 Grounded-SAM 生成候选物体 2D 实例掩码，将掩码内像素反投影至 $\mathbf{P} _ {t}$ 并滤除离群噪点后拟合三维轴对齐包围盒 $[x _ {\min}, y _ {\min}, z _ {\min}, x _ {\max}, y _ {\max}, z _ {\max}]$；当画面存在多个同类候选时，综合 RAFT 光流运动幅值与分割置信度锁定真正被机械臂操作的动态目标。
- **未来完成态与多任务对话构造**：直接提取同一轨迹末端或关键子步完成帧的重建 RGB-D 图像 $\mathbf{I} _ {T} ^ {\text{RGBD}}$ 与三维点云 $\mathbf{P} _ {T}$ 作为世界模型“目标想象”的监督真值，配齐数据集原生 7-DoF 末端动作，再用结构化模板配合 GPT-3.5-turbo（给 2 至 3 个人工少样本示例）扩写出涵盖具身问答、任务描述、反事实问答、三维定位、目标生成与动作预测六大任务的 200 万条指令对。

### 2. 张量级输入 → 主干 / 扩散世界模型 → 输出链路

3D-VLA 不加载室内静态场景偏置严重的 3D-LLM 权重，而是直接以预训练 [BLIP-2](/papers/blip-2/)（Flan-T5-XL，约 3B 参数，隐层维度 $d _ {\text{model}} = 2048$）为初始化底座，完整前向张量流如下：

```text
多视角 RGB-D / 点云 P_t [N, 6]
   │
   ▼ 3D 场景特征提取 + BLIP-2 Q-Former (32 个可学习 Query)
3D 视觉前缀特征 F_3D [32, 2048] ──┐
自然语言指令 + 交互词元序列 ───────┼──► Flan-T5-XL 编码-解码主干 (约 3B, d=2048)
(<obj>, <loc0..255>, <scene>)   │        │
                                │        ├─► 1) 空间定位输出: <obj> 名词 </obj> + 6 个 <loc> 词元 (3D AABB)
                                │        │
                                │        ├─► 2) 世界模型触发: 输出 <image>...</image> 或 <pcd>...</pcd>
                                │        │         │ 区间隐状态 H_goal [M, 2048]
                                │        │         ▼
                                │        │   Transformer Projector g_φ (对齐至扩散条件空间)
                                │        │         │
                                │        │         ├──► RGBD→RGBD 扩散解码器 (SD v1.4 + LoRA, 8通道潜空间)
                                │        │         │      └─► 想象目标 RGB-D 图 Î_T [H_img, W_img, 4]
                                │        │         └──► Point→Point 扩散解码器 (Point-E + LoRA)
                                │        │                └─► 想象目标点云 P̂_T [N_p, 6]
                                │        │
                                └────────┴─► 3) 目标条件动作规划 (将想象目标经 <scene> 重新注入或上下文条件化)
                                                   └─► 自回归解码 7-DoF 离散动作词元 (每步 7 个 <act0..255>,
                                                       步间以 <ACT_SEP> 分隔) ──► 反量化动作序列 Â [H, 7]
```

各核心模块的接口与词表设计如下：

1. **三维特征压缩与四类交互词元（Interaction Tokens）**：多视角图像特征在三维空间聚合为 3D 场景表征后，经 Q-Former 的 32 个可学习查询向量压缩为 $\mathbf{F} _ {\text{3D}} \in \mathbb{R} ^ {32 \times 2048}$（训练时解冻 Q-Former 与新增词元输入/输出嵌入层）。词表新增四类具身交互词元：
   - **物体词元** `<obj>` 与 `</obj>`：包裹句中被操作物体的名词短语（如 `<obj> red mug </obj>`），显式绑定语义指代；
   - **位置词元** `<loc0>` 至 `<loc255>`：将三维工作空间归一化坐标均匀切分为 256 个离散桶，任意三维 AABB 包围盒由连续 6 个位置词元编码为 $[x _ {\min}, y _ {\min}, z _ {\min}, x _ {\max}, y _ {\max}, z _ {\max}]$；
   - **场景词元** `<scene>` 与 `</scene>`：包裹静态三维场景特征块 $\mathbf{F} _ {\text{3D}}$，使编码器支持“初始三维场景 + 想象目标三维场景 + 文本指令”的交错序列输入；
   - **动作词元** `<act0>` 至 `<act255>` 与分隔符 `<ACT_SEP>`：机械臂单步 7-DoF 末端控制量 $\mathbf{a} _ {t} = [\Delta x, \Delta y, \Delta z, \Delta \phi, \Delta \theta, \Delta \psi, g] \in \mathbb{R} ^ {7}$（三维平移、三维欧拉角旋转与夹爪开合）按各维度第 1 至第 99 百分位范围独立均匀离散化为 256 个桶，每步输出 7 个动作词元，多步轨迹之间以 `<ACT_SEP>` 切分，反量化后恢复为 $\hat{\mathbf{A}} \in \mathbb{R} ^ {H \times 7}$ 开环执行。
2. **双模态具身扩散解码器与投影器对齐**：
   - **机器人域预训练扩散专家**：为防止通用生成模型改乱背景，论文先在自建机器人状态转移对上独立预训练两个条件扩散模型——**RGBD→RGBD 解码器**基于 Stable Diffusion v1.4 改造，将初始帧 RGB 潜特征与深度潜特征沿通道维拼接（连同加噪目标潜特征构成多通道 VAE 潜空间输入），仅局部编辑被操作物体及其深度；**Point→Point 解码器**基于 Point-E 改造，以初始点云特征为几何条件生成完成态点云 $\hat{\mathbf{P}} _ {T}$。
   - **桥接对齐（Projector + LoRA）**：当 Flan-T5-XL 解码出模态包裹符 `<image> ... </image>` 或 `<pcd> ... </pcd>` 时，提取包裹区间内的解码器最后一层隐状态序列 $\mathbf{H} _ {\text{goal}} \in \mathbb{R} ^ {M \times 2048}$（连同内部预测出的 `<obj>` 与 6 个 `<loc>` 注意力锚点），输入多层 Transformer 投影器 $g _ {\phi}$ 映射为扩散模型交叉注意力条件张量；同时冻结扩散主干绝大部分权重，仅注入低秩适配层（LoRA）与投影器 $g _ {\phi}$ 联合微调，避免在百万级对齐数据上破坏预训练生成质量。

### 3. 核心公式与空间-动作量化手算算例

**（1）位置与 7-DoF 动作的 256 桶均匀量化公式**

对任意归一化空间坐标或裁剪至 $[v _ {d} ^ {\min}, v _ {d} ^ {\max}]$（第 1 与第 99 百分位）的第 $d$ 维连续动作分量 $v _ {d}$，其离散词元索引 $b _ {d} \in \lbrace 0, 1, \dots, 255 \rbrace$ 与反量化重建值 $\hat{v} _ {d}$ 为：

$$b _ {d} = \text{clip}\left(\left\lfloor \frac{v _ {d} - v _ {d} ^ {\min}}{v _ {d} ^ {\max} - v _ {d} ^ {\min}} \cdot 255 + 0.5 \right\rfloor, 0, 255\right)$$

$$\hat{v} _ {d} = v _ {d} ^ {\min} + \frac{b _ {d}}{255} \cdot \left(v _ {d} ^ {\max} - v _ {d} ^ {\min}\right)$$

**（2）语言-定位-动作自回归与具身世界模型扩散联合损失**

模型对齐与多任务阶段联合最小化 LLM 序列交叉熵损失 $\mathcal{L} _ {\text{LLM}}$（覆盖文本问答、`<loc>` 框定位、桥接指令与 `<act>` 动作词元）和条件扩散去噪均方误差损失 $\mathcal{L} _ {\text{diff}}$：

$$\mathcal{L} _ {\text{LLM}}(\psi) = - \sum _ {i=1} ^ {L} \log p _ {\psi}\left(w _ {i} \mid w _ {<i}, \mathbf{F} _ {\text{3D}}\right)$$

$$\mathcal{L} _ {\text{diff}}(\theta _ {\text{LoRA}}, \phi) = \mathbb{E} _ {\mathbf{z} _ {0}, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), k}\left[\left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta, \text{LoRA}}\left(\mathbf{z} _ {k}, k, \mathbf{z} _ {\text{init}}, g _ {\phi}(\mathbf{H} _ {\text{goal}})\right) \right\rVert _ {2} ^ {2}\right]$$

$$\mathcal{L} _ {\text{total}} = \mathcal{L} _ {\text{LLM}}(\psi) + \lambda \cdot \mathcal{L} _ {\text{diff}}(\theta _ {\text{LoRA}}, \phi)$$

其中 $\mathbf{z} _ {0}$ 为完成态 RGB-D（潜空间表示）或目标三维点云真值，$\mathbf{z} _ {k}$ 为第 $k$ 个扩散步的加噪样本，$\mathbf{z} _ {\text{init}}$ 为初始观测条件，$g _ {\phi}(\mathbf{H} _ {\text{goal}})$ 为 Transformer 投影器输出的语义与三维位置锚点特征，$\lambda$ 为平衡系数。

**（3）最小手算算例：从三维遮挡杯定位到单步动作量化误差**

设桌面三维工作空间边界为 $x \in [-0.50, 0.50]\text{ m}$、$y \in [-0.50, 0.50]\text{ m}$、深度 $z \in [0.00, 0.80]\text{ m}$。台面上前排牛奶盒位于 $z \in [0.22, 0.30]\text{ m}$，后排目标马克杯真实三维包围盒为 $[0.10, 0.20, 0.48, 0.18, 0.28, 0.60]\text{ m}$：

1. **三维包围盒编码**：
   - $x _ {\min} = 0.10\text{ m} \implies b _ {1} = \lfloor (0.10 - (-0.50)) / 1.00 \times 255 + 0.5 \rfloor = \lfloor 153.5 \rfloor = 153$（对应 `<loc153>`），$x$ 轴单桶物理步长为 $1.00 / 255 \approx 3.92\text{ mm}$；
   - $y _ {\min} = 0.20\text{ m} \implies b _ {2} = \lfloor 0.70 \times 255 + 0.5 \rfloor = 179$（`<loc179>`）；
   - $z _ {\min} = 0.48\text{ m} \implies b _ {3} = \lfloor (0.48 / 0.80) \times 255 + 0.5 \rfloor = \lfloor 153.5 \rfloor = 153$（`<loc153>`），而前排牛奶盒 $z _ {\max} = 0.30\text{ m}$ 对应 `<loc96>`，$153 > 96$ 在词元数值上直接消除了 2D 透视歧义；
   - 同理算得上界角点 $(0.18, 0.28, 0.60)\text{ m}$ 对应 `<loc173> <loc199> <loc191>`。模型先在 `<image> ... </image>` 内生成带该 6 个位置词元锚点的内部指令，驱动扩散解码器绘出马克杯被移入抽屉后的目标帧。
2. **动作分箱量化精度核算**：设单步末端平移增量统计区间为 $\Delta x \in [-0.05, +0.05]\text{ m}$（跨度 $0.10\text{ m}$），夹爪需向前推进 $\Delta x = +0.018\text{ m}$：
   - 量化桶编号 $b _ {\Delta x} = \lfloor (0.018 - (-0.05)) / 0.10 \times 255 + 0.5 \rfloor = \lfloor 173.9 \rfloor = 173$（输出 `<act173>`）；
   - 反量化执行值 $\Delta \hat{x} = -0.05 + (173 / 255) \times 0.10 \approx +0.01784\text{ m}$，单步最大均匀量化截断误差为 $0.5 \times (0.10 / 255) \approx 0.196\text{ mm}$；但若模型做长程一次性开环预测（连续吐出 $H = 20$ 步动作且中途无闭环重观测），单轴量化与动力学偏差线性累加可达数毫米至厘米级，这也直接解释了后文精密抓取小方块与超长任务链的失效边界。

## 关键实验与消融

### 1. 三维具身推理与三维物体定位（原文 Table 1 & Table 2，Held-in 测试集）

对比在相同机器人数据集上微调过的最强 2D 基线 BLIP-2（Flan-T5-XL）以及灌入真值深度图（GT Depth）的 2D 定位基线 Kosmos-2 / CoVLM：

| 评测维度 / 子任务 | 对比基线 | 基线成绩 | 3D-VLA（本文） | 核心增益来源 |
| :--- | :--- | :---: | :---: | :--- |
| Embodied QA（BLEU-4 / ROUGE-L / EM@1） | BLIP2 FlanT5XL | 15.48 / 38.92 / 15.35 | **26.80 / 49.33 / 24.53** | 显式点云几何消除遮挡歧义 |
| Task Caption（BLEU-4 / ROUGE-L / EM@1） | BLIP2 FlanT5XL | 3.16 / 26.12 / 7.75 | **34.88 / 62.01 / 29.34** | `<scene>` 交错理解状态前后变化 |
| What-if QA（BLEU-4 / ROUGE-L / EM@1） | BLIP2 FlanT5XL | 0.06 / 28.41 / 5.85 | **29.38 / 52.82 / 14.70** | 反事实状态推演依赖世界模型先验 |
| Dense Caption（BLEU-4 / ROUGE-L / EM@1） | BLIP2 FlanT5XL | 13.96 / 40.56 / 13.10 | **34.62 / 55.91 / 39.49** | 百万级 `<obj>` + `<loc>` 密集对齐 |
| 3D 定位（IoU / Acc@25 / Acc@50，%） | Kosmos-2 (w/ GT Depth) | 10.92 / 12.73 / 3.85 | **29.33 / 42.26 / 27.09** | 直接三维空间包围盒预测胜过 2D 框反投 |
| 3D 定位（IoU / Acc@25 / Acc@50，%） | CoVLM (w/ GT Depth) | 19.81 / 25.39 / 16.61 | **29.33 / 42.26 / 27.09** | IoU 提升 +9.52 个百分点 |

### 2. 未见场景目标态生成与中间 3D 框消融（原文 Table 3 & Table 4，Open-X 未见测试集）

| 目标生成模态 | 方法 / 消融变体 | PSNR ↑ | SSIM ↑ | FID ↓ | 点云 P-FID ↓ | Chamfer-$L _ {1}$ ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| RGB 目标图生成 | Instruct-P2P（零样本通用模型） | 14.41 | 0.389 | 0.309 | — | — |
| RGB 目标图生成 | SuSIE（具身子目标生成基线） | 15.20 | 0.549 | 0.182 | — | — |
| RGB 目标图生成 | NeXT-GPT（通用多模态生成 LLM） | 8.86 | 0.153 | 0.432 | — | — |
| RGB 目标图生成 | Instruct-P2P*（同机器人数据微调） | 16.67 | 0.628 | 0.178 | — | — |
| RGB / 点云消融 | Point-E*（同机器人数据微调） | — | — | — | 5.241 | 0.159 |
| RGB / 点云消融 | 3D-VLA w/o Predicted Box（去掉中间 3D 框） | 17.02 | 0.632 | **0.173** | 4.914 | — |
| **完整模型** | **3D-VLA（含 `<loc>` 预测框引导）** | **17.21** | **0.636** | 0.177 | **4.796** | **0.139** |

消融表明：首先，未经机器人域训练的通用多模态生成模型（NeXT-GPT PSNR 仅 8.86）在具身操作场景中几乎完全失真；其次，即便与同数据微调的 Instruct-P2P* 和 Point-E* 相比，3D-VLA 依托 LLM 内部先预测被操作物体的 3D 包围盒作为空间注意力锚点，仍能进一步提升背景保持度与几何保真度（去掉预测框后 PSNR 从 17.21 降至 17.02，点云 P-FID 从 4.796 恶化至 4.914）。

### 3. RLBench 与 CALVIN 机械臂动作规划评测（原文 Table 5 & Table 6）

在 [RLBench](/papers/rlbench/) 动作规划（成功率 %）与 [CALVIN](/papers/calvin/) ABC→D 长程连续指令链（连续完成 1 至 5 个子任务成功率 % 及平均完成长度 Avg. Len）上的完整对比如下：

| 评测基准 | 方法 | Put Knife | Take Umbrella | Pick up Cup | Pick up Cup (unseen) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **RLBench**（Table 5） | LanCon-Learn | 28.8 | 45.6 | 23.2 | — |
| **RLBench**（Table 5） | LanCon-Learn w/ History | 32.2 | 50.8 | **44.2** | — |
| **RLBench**（Table 5） | 3D-VLA w/o Goal（不生成目标态） | 58.0 | **68.0** | 34.0 | **24.0** |
| **RLBench**（Table 5） | **3D-VLA（先想象目标再规划）** | **68.0** | 52.0 | 40.0 | **24.0** |

| 评测基准 | 方法 | 连续 1 步 | 连续 2 步 | 连续 3 步 | 连续 4 步 | 连续 5 步 | Avg. Len |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CALVIN**（Table 6） | MCIL | 28.2% | 2.5% | 0.3% | 0.0% | 0.0% | 0.31 |
| **CALVIN**（Table 6） | **3D-VLA** | **44.7%** | **16.3%** | **8.1%** | **1.6%** | **0.0%** | **0.71** |

实验揭示了两条关键事实：在需要将刀具精准放置到砧板（Put Knife）和抓取杯子（Pick up Cup）等依赖目标位姿约束的任务上，先想象目标完成态分别带来 +10.0 和 +6.0 个百分点的增益，并在未见变体上取得 24.0% 的零样本泛化；但在 Take Umbrella 等特定几何轨迹任务上，若扩散生成的目标图存在轻微姿态幻觉，反而会比无目标直出（68.0% → 52.0%）引入额外干扰。

## 失效边界与工程代价

1. **伪三维数据管线的几何误差级联**：训练数据中绝大多数点云并非来自真实激光雷达或高精度结构光相机，而是由单目 ZoeDepth 估计并经 RAFT 缩放拼接。面对透明水杯、高反光金属厨具或剧烈遮挡的杂乱桌面，单目深度伪影与 Grounded-SAM 误分割会直接污染 3D AABB 真值（论文因此被迫人工过滤掉部分高杂乱度数据集）。
2. **开环离散动作在高精与超长程任务上的崩塌**：原文明确指出，受限于粗粒度三维场景采样（32 个 Q-Former 词元）与 256 桶离散动作量化，模型在 RLBench 抓取极小方块等毫米级精密操作上表现不佳；同时由于采用开环规划执行，在 CALVIN 连续 5 步长程测试中误差逐级放大，第 5 步成功率跌至 **0.0%**（Avg. Len 仅 0.71，远低于专用的高频闭环扩散控制策略）。
3. **双阶段生成链路的推理高延迟与重算力门槛**：训练阶段消耗了极高算力（3D-LLM 预训练动用 $6 \times 32 = 192$ 张 V100 GPU，扩散对齐阶段动用 $6 \times 64 = 384$ 张 V100 GPU）。推理时若完整开启“3D 特征提取 → LLM 生成桥接词元 → Stable Diffusion / Point-E 数十步去噪生成目标态 → 重新编码目标态 → LLM 自回归生成动作词元”，单次规划延迟高达数秒级，无法直接满足 10–50 Hz 的实时闭环力位伺服需求。
4. **缺乏世界模型幻觉校准机制**：当扩散模型想象出的目标图像或点云出现物体错位时，下游动作解码器没有置信度门控或物理可行性校验，会盲目追随错误的子目标锚点。

## 技术谱系与导读关联

- **上游基础**：三维多视角特征注入继承自 3D-LLM，多模态视觉语言骨干取自 [BLIP-2](/papers/blip-2/)（详见 [Ch09：BLIP-2 与 LLaVA](../guide/ch09-blip2-llava.md)），7-DoF 动作的 256 桶词元化延续了 [RT-1](/papers/rt-1/) 与 [RT-2](/papers/rt-2/) 的序列建模范式。
- **横向对比**：与纯 2D 端到端路线 [OpenVLA](/papers/openvla/) 相比，3D-VLA 补上了显式三维空间锚点与未来状态生成；与同样引入三维点云但专注高频连续轨迹去噪的 [3D Diffusion Policy (DP3)](/papers/3d-diffusion-policy/) 或底层快手采用 3D 扩散的 [OpenHelix](/papers/openhelix/) 相比，3D-VLA 走的是“重多模态问答与世界模型目标想象、轻高频闭环控制”的统一生成大模型路线；与利用海量 2D 互联网视频学动态先验的 [GR-2](/papers/gr-2/) 相比，两者分别代表了**显式 3D 几何世界模型**与**大规模 2D 视频世界模型**两条互补分支。
- **站内导读跳转**：建议配合 [Ch11：端到端 VLA 起点（RT-1 / RT-2）](../guide/ch11-rt1-rt2.md)、[Ch12：OpenVLA 与 VLA 架构演进](../guide/ch12-openvla-vlas-mla.md) 以及 [Ch15：具身世界模型](../guide/ch15-world-models.md)（对照 [Genie](/papers/genie/)、[UniSim](/papers/unisim/)、[Cosmos](/papers/cosmos-world-foundation/)）串联阅读。

## 原文信息

- **论文标题**：3D-VLA: A 3D Vision-Language-Action Generative World Model
- **发表会议**：ICML 2024
- **arXiv 链接**：[https://arxiv.org/abs/2403.09631](https://arxiv.org/abs/2403.09631)
- **项目主页**：[https://vis-www.cs.umass.edu/3dvla/](https://vis-www.cs.umass.edu/3dvla/)

```bibtex
@inproceedings{zhen20243dvla,
  title     = {3D-VLA: A 3D Vision-Language-Action Generative World Model},
  author    = {Zhen, Haoyu and Qiu, Xiaowen and Chen, Peihao and Yang, Jincheng and Yan, Xin and Du, Yilun and Hong, Yining and Gan, Chuang},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2024}
}
```
