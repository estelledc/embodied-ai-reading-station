# Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet

> Part 5: 感知模态扩展
> 前置章节：[Ch17: Sim-to-Real——仿真训练与真机部署](ch17-sim-to-real.md)
> 后续章节：[Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP](ch19-rf-perception.md)
> [返回目录](README.md)

---

## 18.1 单一 2D RGB 镜头在具身操作中的三大物理盲区

在 Part 3（[Ch08](ch08-clip.md)–[Ch14](ch14-imitation-learning.md)）构建的经典 VLA 与扩散策略流水线里，机器人的感官输入几乎完全局限于 **2D RGB 图像 + 自然语言指令 + 关节角**。然而当机械臂走出光照均匀的摆拍桌面、进入真实家庭与工业现场时，纯 2D 光学视觉立刻暴露出三处硬盲区：

1. **接触瞬间的自遮挡与力-滑移盲区**：当夹爪伸向草莓或玻璃杯并开始合拢时，宽大的手指和手腕本身正好挡在相机视线前方；更核心的是，相机拍不到力——指尖“还差 $0.5\text{ mm}$ 没碰到”“刚好稳稳夹住”与“已经施加 $30\text{ N}$ 即将捏爆草莓”在 RGB 像素上几乎一模一样。只有**高分辨率触觉传感器**与**接触声学信号**能直接观测局部法向形变、切向微滑移与碰撞瞬间脉冲。
2. **三维空间度量与背面拓扑缺失**：单张 2D 图像只是三维世界在成像平面上的透视投影，不仅丢失了绝对物理尺度，还完全看不到物体背面的把手、凹槽或支撑面。要规划无碰撞抓取位姿与补全残缺遮挡几何，模型必须原生理解与生成**三维表面/神经场表示**。
3. **恶劣光照、热状态与机身动力学盲区**：全黑房间、浓烟遮挡（需热成像或 [Ch19](ch19-rf-perception.md) 毫米波/Wi-Fi 射频信号）、刚出炉滚烫烤盘与常温铁盘的区分（需红外热成像），以及移动底座颠簸打滑（需高频 IMU 惯性测量），都在可见光波段之外。

要把图像、文本、音频、三维点云、深度、热成像、IMU 与触觉接进同一套智能体系统，核心难点不再是“给每种传感器单独训一个分类器”，而是**跨模态表征对齐与生成**。本章精读三条最具代表性的底层架构路线：
- **ImageBind**（Girdhar et al., CVPR 2023）：以图像为中心锚点，仅靠 `(图像, 模态 M)` 两两自然共现数据，通过对称 InfoNCE 将 6 种模态拉进同一单位超球面，产生跨模态**涌现零样本对齐**；
- **AnyMAL**（Moon et al., Meta 2023）：用轻量投射器把多模态编码特征转换成冻结 70B 大语言模型的词嵌入 Token 序列，打通多模态自由指令推理；
- **3DShape2VecSet**（Zhang et al., SIGGRAPH 2023）：剥离显式三维锚点坐标，用**交叉注意力把稠密点云压缩为固定长度的无序潜向量集合（VecSet）**，支撑高保真连续神经场解码与 18 步三维潜集合扩散生成。

---

## 18.2 ImageBind：以图像为锚点的跨模态 InfoNCE 对齐与传递误差边界

### 18.2.1 全配对组合爆炸与星型锚点拓扑

假设系统包含 $M = 6$ 种模态：图像/视频（$I$）、文本（$T$）、音频（$A$）、深度图（$D$）、红外热成像（$Th$）与惯性测量单元（$U$）。如果想照搬 CLIP（见 [Ch08](ch08-clip.md)）的做法对任意两种模态直接做对比学习，一共需要收集 $\binom{6}{2} = 15$ 类大规模成对标注数据集——现实世界里虽然不缺十亿级网页图文 `(I, T)`，但根本不存在百万级精确配对的 **`(红外热成像, 文本)`**、**`(IMU 加速度波形, 音频)`** 或 **`(深度图, 音频)`** 语料。

**ImageBind**（核对本地原文 `papers/imagebind/paper.md` Section 3）抓住了多传感器采集的一个物理共性：**几乎所有传感器在采集时都天然伴随着一台摄像头**。只要把图像/视频 $I$ 固定为中心锚点（Anchor），利用现成自然共现的 $5$ 组 `(I, M)` 数据，把其余 $5$ 种模态各自拉向同一个冻结的图像特征空间，就能在从未见过的非图像模态对 $(M_1, M_2)$ 之间诱导出**涌现式零样本对齐（Emergent Zero-Shot Alignment）**。

核对原文 Section 3.3 与 Section 4 的六模态输入预处理、编码器规模与配对数据源：

| 模态标识 | 传感器原始输入与张量预处理 | 骨干编码器 | 训练期状态 | 自然共现配对数据源 |
|---------|--------------------------|-----------|-----------|------------------|
| **图像 / 视频 $I$** | 单张 RGB 图，或 $2\text{ s}$ 片段抽 $2$ 帧（时间膨胀 Patch 投影） | OpenCLIP `ViT-H/14`（$630\text{M}$ 参数） | **全程冻结** | 作为所有配对分支的中心锚点 |
| **文本 $T$** | BPE 分词序列 | OpenCLIP `Text Transformer`（$302\text{M}$ 参数） | **全程冻结** | 数十亿级 Web `(Image, Text)` 预训练权重 |
| **音频 $A$** | $16\text{ kHz}$ 采样 $2\text{ s}$ 波形 $\to 128$-bin 2D Mel 频谱图（Patch $16$，步长 $10$） | `ViT-B` | 可训练 + 线性头 | **AudioSet** `(Video, Audio)` 自然共现视频 |
| **深度 $D$** | 单通道深度图 $\to$ 转换为尺度不变视差图（Disparity Map） | `ViT-S` | 可训练 + 线性头 | **SUN RGB-D** `(Image, Depth)` 室内实测（复制 $50\times$ 平衡采样） |
| **热成像 $Th$** | 单通道远红外热辐射灰度图 | `ViT-B` | 可训练 + 线性头 | **LLVIP** `(Image, Thermal)` 街景昼夜配对（复制 $50\times$） |
| **惯导 $U$ (IMU)** | $5\text{ s}$ 三轴加速度计 + 三轴陀螺仪序列，形状 $6 \times 2000$ | 核宽 $8$ 的 `1D-Conv` + `Transformer` | 可训练 + 线性头 | **Ego4D** `(Video, IMU)` 头戴第一视角运动视频 |

### 18.2.2 对称跨模态 InfoNCE 目标与温度消融规律

对于任意与图像配对的模态 $M \in \lbrace A, D, Th, U \rbrace$，给定一个包含 $B$ 对同步观测 $\lbrace (I_i, M_i) \rbrace _ {i=1}^{B}$ 的 mini-batch，分别通过图像编码器 $f(\cdot)$ 与模态编码器+线性投射头 $g_M(\cdot)$ 提取特征并做 $L_2$ 单位归一化：

$$\mathbf{q} _ i = \frac{f(I_i)}{\lVert f(I_i) \rVert_2} \in \mathbb{S}^{d-1}, \quad \mathbf{k} _ i = \frac{g_M(M_i)}{\lVert g_M(M_i) \rVert_2} \in \mathbb{S}^{d-1}$$

同一下标 $(i, i)$ 为同一物理时刻/场景采集的正样本对，批内其余 $j \neq i$ 全部作为负样本（共 $B - 1$ 个）。单向图像到模态 $M$ 的 **InfoNCE 对比损失**（原文 Section 3.2 Eq. 1）与双向对称总损失为：

$$\mathcal{L} _ {I, M} = -\frac{1}{B} \sum _ {i=1}^{B} \log \frac{\exp\left(\mathbf{q} _ i^{\top} \mathbf{k} _ i / \tau_M\right)}{\exp\left(\mathbf{q} _ i^{\top} \mathbf{k} _ i / \tau_M\right) + \sum _ {j \neq i} \exp\left(\mathbf{q} _ i^{\top} \mathbf{k} _ j / \tau_M\right)}, \quad \mathcal{L} _ {\text{sym}}(I, M) = \mathcal{L} _ {I, M} + \mathcal{L} _ {M, I}$$

原文 Section 5 的消融实验揭示了三个极易踩坑的工程细节：
1. **必须冻结高容量视觉-文本锚点**：冻结 `ViT-H` 能把网页十亿图文训练好的细粒度语义几何结构原封不动保留下来；且将视觉锚点从 `ViT-B` 放大到 `ViT-H`（保持音频/深度编码器大小不变），所有非视觉模态的涌现零样本分类准确率同步显著跃升（原文 Figure 6）。
2. **模态特异的固定温度 $\tau_M$ 优于可学习温度**：CLIP 对图文采用可学习温度（初值 $0.07$），但 ImageBind 发现非文本模态改用**固定温度**更稳——音频需要较低温度以拉大相近环境音的细微频谱区分，而深度、热成像和 IMU 与视觉画面是一对多弱相关（同一种走路 IMU 波形可能对应街头、走廊或草地画面），需要**更高温度**平滑 softmax 分布以防强行过拟合单一背景纹理。
3. **线性投射头优于非线性 MLP 头**：在 SimCLR 等单模态自监督里 MLP 头更好，但在跨模态绑定到冻结 CLIP 空间时，单层线性投射显著减少了对模态私有伪特征的过拟合。

核对原文 Table 2 与 Table 3 的**严格零文本配对（Emergent Zero-Shot）**评测结果：在训练全程未见过任何一条 `(Audio, Text)` 样本的前提下，ImageBind 直接用文本提示检索/分类音频，在 **ESC-50** 环境音分类上达到 **$66.9\\%$** Top-1 准确率（逼近直接用 AudioSet 类别文本监督训练的 AudioCLIP 的 $68.6\\%$），在 **Clotho** 文本搜音频上 R@1 / R@10 达到 **$6.0\\% / 28.4\\%$**（直接训练音频-文本损失的 AVFIC 仅为 $3.0\\% / 17.5\\%$，性能接近翻倍）；同时在 **NYU-D** 深度零样本场景分类达 **$54.0\\%$**，在 **Ego4D** 纯 IMU 运动场景零样本分类达 **$25.0\\%$**（随机猜测仅 $0.9\\%$）。此外，由于共享同一线性超球面，直接把音频嵌入与图像嵌入相加 $\mathbf{q} _ {\text{img}} + \mathbf{k} _ {\text{aud}}$ 即可实现跨模态语义组合检索，甚至无需重训即可把音频向量直接喂进原本只认 CLIP 文本向量的检测器 Detic 或图像生成模型 DALLE-2（原文 Figure 4 & 5）。

### 18.2.3 “桥接模态传递误差”的几何推导与物理失效边界

为什么靠图像做“二传手”有时很准，有时却彻底失灵？我们直接在单位超球面 $\mathbb{S}^{d-1}$ 上算清**桥接传递误差（Bridge Modality Transitive Error）**的数学硬边界。

对任意三个单位向量 $\mathbf{k}^{(M_1)}, \, \mathbf{q}^{(I)}, \, \mathbf{k}^{(M_2)} \in \mathbb{S}^{d-1}$，球面弦长平方与余弦相似度的精确关系为 $\lVert \mathbf{u} - \mathbf{v} \rVert_2^2 = 2\left(1 - \mathbf{u}^{\top}\mathbf{v}\right)$。假设模态 $M_1$（如音频）与锚点图像 $I$ 的余弦对齐度为 $s_1 = \left(\mathbf{k}^{(M_1)}\right)^{\top}\mathbf{q}^{(I)}$，模态 $M_2$（如文本）与同一锚点图像 $I$ 的余弦对齐度为 $s_2 = \left(\mathbf{q}^{(I)}\right)^{\top}\mathbf{k}^{(M_2)}$（即球面夹角分别为 $\theta_1 = \arccos s_1, \, \theta_2 = \arccos s_2$）。由球面测地线三角不等式 $\theta _ {12} \le \theta_1 + \theta_2$，未直接配对的两模态余弦相似度最坏下界为：

$$\left(\mathbf{k}^{(M_1)}\right)^{\top} \mathbf{k}^{(M_2)} = \cos \theta _ {12} \ge \cos(\theta_1 + \theta_2) = s_1 s_2 - \sqrt{\left(1 - s_1^2\right)\left(1 - s_2^2\right)}$$

**代入两组数值立刻看清误差非线性放大效应**：
- **强对齐区间**：若 $s_1 = 0.92, \, s_2 = 0.92$（夹角各约 $23.1^\circ$），则跨模态余弦下界为 $0.92^2 - (1 - 0.92^2) = 0.8464 - 0.1536 = \mathbf{+0.6928}$，两模态仍稳稳聚在同一高相似语义簇内；
- **中等对齐塌缩区间**：若两个分支各自只做到中等对齐 $s_1 = 0.70, \, s_2 = 0.70$（单独看 $0.70$ 在高维空间已是很显著的正相关，夹角各约 $45.6^\circ$），传递后的跨模态余弦下界却直接跌至 $0.49 - 0.51 = \mathbf{-0.02}$（夹角可达 $91.1^\circ$，完全退化为正交无关向量！）。

除了几何角度叠加，以图像为唯一桥梁在具身物理世界中还有三处本质盲区：
1. **视觉不可观测信息被锚点彻底滤除（Visual Bottleneck Filtering）**：两个外观完全相同的金属易拉罐，一个是空的、一个装满水；或者一台外观静止的伺服电机内部齿轮已经出现 $4\text{ kHz}$ 啸叫磨损。因为它们对应的锚点图像特征 $\mathbf{q}^{(I)}$ 完全相同，对比损失会强迫编码器把“空罐摇晃声 vs 满罐沉闷声”“正常电机音 vs 异响音”映射到同一个图像点上，恰恰抹杀了音频/触觉原本独有的物理判别力！
2. **一图多源语义混叠**：一段海滩视频同时伴随海浪声、海鸥叫声与人体慢跑的 IMU 震动，以该帧图像为中转会把“海鸥叫声”与“慢跑 IMU 步频”错误拉近。
3. **只有相似度标量，没有因果推理能力**：ImageBind 只能输出两个向量的内积分数，无法回答“听刚才那声清脆响声加上手腕力矩突然归零，机器人手里抓的瓷杯发生了什么？下一步该怎么处理？”。要让多模态感知真正驱动符号推理与决策，必须把传感器特征送进大语言模型的上下文空间——这正是下一节 AnyMAL 的核心工作。

---

## 18.3 AnyMAL：冻结 70B 大语言模型的多模态 Token 投射与指令对齐

**AnyMAL（Any-Modality Augmented Language Model，Moon et al., Meta FAIR 2023, 核对本地原文 `papers/anymal/paper.md`）** 将 [Ch09](ch09-blip2-llava.md) 中 BLIP-2 / LLaVA 的“视觉编码器 $\to$ 投射器 $\to$ LLM”范式系统化扩展到了**图像、视频、音频与 IMU 惯导序列**，并在单套冻结的 **LLaMA-2-70B-chat** 底座上支持任意多模态交错输入（Interleaved Multimodal Prompting，例如同时喂入一张第一视角图片 + 一段 $5$ 秒手腕 IMU 运动序列，联合推理“人正拿着什么工具在做什么动作”）。

### 18.3.1 模态对齐投射与自回归条件似然公式

核对原文 Section 3.1（Figure 2 & Eq. 1–2），AnyMAL 的架构设计遵循两条工程准则：**第一，优先选用已做过文本语义预对齐的模态编码器 $g(\cdot)$**（图像用 CLIP ViT-L / ViT-G 或 DINOv2，音频用 CLAP，IMU 用 IMU2CLIP，视频用 InterVideo），大幅降低投射层的翻译难度；**第二，将任意变长传感器信号重采样/投射为固定数量 $N _ {\text{tok}} \in [64, 256]$ 个与 LLM 词嵌入同维的连续 Token**：

$$Z _ {\text{mod}} = \text{Projection} _ \theta\left(h _ {\text{latents}}, \, g(X _ {\text{mod}})\right) \in \mathbb{R}^{N _ {\text{tok}} \times d _ {\text{llm}}}$$

其中视觉分支采用 **Perceiver Resampler**（引入 $N _ {\text{tok}} = 64 \sim 256$ 个可学习潜查询向量 $h _ {\text{latents}}$ 对密集视觉 Patch 做交叉注意力汇聚，把数千个图像/视频块压成固定长度 Token），音频与 IMU 等分支直接采用轻量线性投射层。对于 LLaMA-2-70B，词嵌入维度 $d _ {\text{llm}} = 8192$。

将投射得到的模态前缀 Token 序列 $Z _ {\text{mod}}$ 与文本 Token 嵌入序列 $Z _ {\text{text}}$ 直接在序列维拼接，全程**冻结底层 LLM 参数**，仅对投射器参数 $\theta$ 最大化配对描述文本 $X _ {\text{text}} = (X _ {\text{text}}^{[1]}, \dots, X _ {\text{text}}^{[L]})$ 的自回归条件对数似然：

$$\log p _ \theta(X _ {\text{text}} \mid X _ {\text{mod}}) = \sum _ {i=1}^{L} \log p _ \theta\left(X _ {\text{text}}^{[i]} \mid Z _ {\text{mod}}, \, Z _ {\text{text}}^{[1:i-1]}\right)$$

由于所有模态投射器都对齐到**同一个冻结 LLaMA-2-70B 的输入嵌入流形**，各模态投射器可以在各自单模态配对语料（$2$ 亿清洗后 LAION 图像、$220$ 万 AudioSet/AudioCaps/Clotho 音频、$52.8$ 万 Ego4D IMU-文本序列、$2800$ 万视频）上独立高效预训练，推理时直接拼进同一条 Prompt `[<Instruction>, Z_img, Z_imu]` 即可零样本联合推理。

### 18.3.2 4-bit/8-bit 冻结底座量化训练显存账本与两阶段微调

在 $2$ 亿条样本上为 $70\text{B}$（$700$ 亿参数）大模型训练投射器，如果按常规 BF16/FP16 加载底座，光冻结权重就要占 $70 \times 2 = 140\text{ GB}$ 显存，单张 $80\text{ GB}$ A100 根本装不下，必须跨多卡跑高通信开销的 FSDP 分片。

AnyMAL（原文 Section 3.1 *Quantization*）利用“底座完全冻结、梯度只需回传到输入端投射器”的特性，**在预训练阶段将冻结的 70B LLM 权重量化为 4-bit / 8-bit**（4-bit 权重仅占约 $35\text{ GB}$ 显存，激活与百兆级投射器梯度占约 $25\text{ GB}$），从而在**单张 80GB A100 GPU 上以 batch size 4 直接跑通 70B 模型对齐训练**，使用一半的 GPU 算力达到与全分片 FSDP 相同的吞吐率；而在部署推理时，由于投射器对齐的是输入层嵌入空间，**直接把底座无缝换回全精度 FP16 LLaMA-2-70B** 即可恢复最佳生成精度！

预训练之后，AnyMAL 进入**阶段二：多模态指令微调（MM-IT，原文 Section 3.2）**——使用 $6$ 万条人工严格接地的跨模态复杂推理指令（强制要求问题必须结合图像/视频/音频内容才能作答，杜绝纯语言先验猜答案）外加 $15$ 万条由开源 LLaMA-2-70B 合成的指令数据微调投射器（或配合 LoRA 轻调 LLM）。在零样本评测中（原文 Table 2–4），AnyMAL 在 COCO 图像描述上取得 **$99.5$ CIDEr**（超越 Flamingo-80B 的 $84.3$ 与 IDEFICS-80B 的 $91.8$），在 AudioCaps 音频描述上相对提升 $+14.5\\%$ CIDEr，在 $1,000$ 题复杂多模态推理人工盲评中取得 $41.1\\%$ 胜率（LLaVA 为 $34.4\\%$）。

**具身部署边界**：AnyMAL 证明了多传感器高层语义推理（如听音辨故障、视惯联合判断人手意图）可以直接复用冻结 LLM；但 Perceiver Resampler 把整幅场景压成 $64 \sim 256$ 个语义 Token 的过程中抹平了精确的三维欧氏几何度量，不能直接拿来输出毫米级避障与抓取六自由度位姿——精细三维空间理解必须依靠专门的三维几何表征。

---

## 18.4 3DShape2VecSet：无坐标潜向量集合与三维神经场扩散生成

当机器人需要抓取造型复杂的未知物体（如带细手柄的马克杯、镂空椅子或只被深度相机扫到正面一半的遮挡零件）时，应该用什么数据结构在神经网络内部表示三维几何？

### 18.4.1 传统三维几何表示的四难困境

核对本地原文 `papers/3dshape2vecset/paper.md`（Zhang et al., SIGGRAPH / ACM TOG 2023，Section 1–2 & Figure 2），前人三维表示在“局部几何保真度”与“扩散生成友好性”之间长期顾此失彼：

| 三维表示家族 | 代表方法 | 数据结构形态 | 核心致命短板 |
|------------|---------|------------|------------|
| **规则三维体素网格** | 3D-GAN / ConvOccNet | 稠密网格 $\mathbb{R}^{R \times R \times R \times C}$ | 显存与算力按分辨率立方 $O(R^3)$ 爆炸，生成模型通常只能压到 $8^3 \sim 32^3$ 低分辨率，丢失薄壁与锐利边缘 |
| **离散点云** | PointNet++ / PVD / LION | 无序坐标集 $\lbrace \mathbf{x} _ i \in \mathbb{R}^3 \rbrace _ {i=1}^N$ | 仅是表面离散采样点，无拓扑连通性与内外水密曲面定义，后处理泊松重建在稀疏/噪声处极易破洞 |
| **单全局潜向量 + 神经场** | OccNet / DeepSDF | 单个向量 $\mathbf{f} \in \mathbb{R}^C$ + 坐标 MLP | 信息瓶颈过窄，整件复杂物体的所有局部细节挤在一个向量里，高频细结构严重糊化（ShapeNet 平均 IoU 仅 $0.825$） |
| **不规则坐标锚点潜网格** | 3DILG（Zhang et al., NeurIPS 2022） | 坐标-特征对集合 $\lbrace (\mathbf{x} _ i \in \mathbb{R}^3, \, \mathbf{f} _ i \in \mathbb{R}^C) \rbrace _ {i=1}^M$ | 解码靠欧氏距离核回归 $\phi(\lVert \mathbf{x} - \mathbf{x} _ i \rVert)$；第二阶段做扩散生成时**必须同时联合生成连续 3D 坐标 $\mathbf{x} _ i$ 与高维特征 $\mathbf{f} _ i$**，分布耦合极难收敛 |

**3DShape2VecSet** 提出了一个极其干净的破局设计（原文 Section 4 Eq. 13–15）：**彻底扔掉附着在潜向量上的显式三维锚点坐标 $\lbrace \mathbf{x} _ i \rbrace$，把任意复杂三维物体纯表示为一组固定长度 $M$ 的无位置潜向量集合（Latent Vector Set）$\lbrace \mathbf{f} _ i \in \mathbb{R}^C \rbrace _ {i=1}^M$；空间位置关系由编码器隐式写入特征内部，查询任意空间点 $\mathbf{x}$ 时的插值权重不再靠手工欧氏距离核，而是靠交叉注意力（Cross-Attention）在特征空间动态算出！**

### 18.4.2 编码 → 变分压缩 → 神经场解码 → 潜集合扩散的完整数学链路

我们按原文 Section 5 与 Section 6（Eq. 13–23）完整走通张量维度与公式（标准配置取输入点云点数 $N = 2048$，潜向量个数 **$M = 512$**，主干通道数 **$C = 512$**，KL 压缩瓶颈维度 **$C_0 = 32$**）：

```
【阶段一：三维形状变分自编码器 (3D Shape VAE)】
表面采样点云 X ∈ R^{3 × 2048}
   ├──► 最远点下采样 X_0 = FPS(X) ∈ R^{3 × 512} ──► PosEmb(X_0) ∈ R^{512 × 512} (作 Query)
   └──► PosEmb(X) ∈ R^{512 × 2048} (作 Key, Value)
                 │
                 ▼ Cross-Attention 聚合压缩 (Eq. 17)
         初始潜集合 {f_i ∈ R^512}_{i=1}^512
                 │
                 ▼ KL 瓶颈线性降维 FC_μ, FC_σ : R^512 → R^32 (Eq. 18-20, 仅扩散阶段启用)
         紧凑潜集合 {z_i ∈ R^32}_{i=1}^512   (总潜变量仅 512 × 32 = 16,384 个浮点数!)
                 │
                 ▼ FC_up : R^32 → R^512 + L 层 Self-Attention 全局信息交互 (Eq. 21)
         解码潜集合 {f̃_i ∈ R^512}_{i=1}^512  (作 Key, Value)
                 │
任意 3D 查询点 x ∈ [-1, 1]^3 ──► q(x) (作 Query) ──► Cross-Attention 可学习插值 (Eq. 13) ──► FC ──► 占据率 Ô(x) ∈ [0, 1]

【阶段二：潜集合 EDM 扩散生成 (Latent Set Diffusion)】
高斯噪声集合 {z_i + n_i} ∈ R^{512 × 32} + 条件 C (类别 / 单目 RGB / 文本 / 残缺点云)
   ──► Self-Attn + Cross-Attn 去噪器 (18 步采样) ──► 生成 {z_i}_{i=1}^512 ──► 送入冻结解码器 + 128^3 Marching Cubes 提取网格
```

1. **FPS 引导的交叉注意力点云编码（Eq. 16–17）**：
   给定三维表面采样的 $N = 2048$ 个点 $X \in \mathbb{R}^{3 \times 2048}$，如何聚合为 $M = 512$ 个潜向量？原文对比了两种 Query 构造方案：
   - **可学习固定查询（Learned Queries，Eq. 16）**：$\text{Enc} _ {\text{learn}}(X) = \text{CrossAttn}(L, \, \text{PosEmb}(X))$，其中 $L \in \mathbb{R}^{512 \times 512}$ 为与输入无关的参数矩阵；
   - **最远点采样点查询（Point Queries，Eq. 17，最终默认方案）**：先对输入点云做最远点采样（Furthest Point Sampling）抽出均匀覆盖物体骨架的 $M = 512$ 个代表点 $X_0 = \text{FPS}(X) \in \mathbb{R}^{3 \times 512}$，经柱状位置编码 $\text{PosEmb}: \mathbb{R}^3 \to \mathbb{R}^{512}$ 后作为输入自适应的 Query，向全量点云做交叉注意力汇聚（之后显式丢弃 $X_0$ 的三维坐标，只保留输出的 $512$ 个特征向量）：

$$\lbrace \mathbf{f} _ i \rbrace _ {i=1}^{M} = \text{CrossAttn}\left(\text{PosEmb}(\text{FPS}(X)), \, \text{PosEmb}(X)\right) \in \mathbb{R}^{C \times M}$$

2. **低维 KL 正则压缩块（Eq. 18–20）**：
   若直接在 $512 \times 512 = 262,144$ 维空间训扩散模型，维度偏高难以收敛。编码后的每个向量 $\mathbf{f} _ i \in \mathbb{R}^{512}$ 经两个独立线性层 $\text{FC} _ \mu, \text{FC} _ \sigma: \mathbb{R}^{512} \to \mathbb{R}^{C_0}$（$C_0 = 32 \ll 512$）预测均值 $\mu _ {i,j}$ 与对数方差 $\log \sigma _ {i,j}^2$，重参数化采样 $z _ {i,j} = \mu _ {i,j} + \sigma _ {i,j} \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$），并施加权重为 $10^{-3}$ 的逐元素平均 KL 散度正则：

$$\mathcal{L} _ {\text{reg}}\left(\lbrace \mathbf{f} _ i \rbrace _ {i=1}^{M}\right) = \frac{1}{M \cdot C_0} \sum _ {i=1}^{M} \sum _ {j=1}^{C_0} \frac{1}{2} \left( \mu _ {i,j}^2 + \sigma _ {i,j}^2 - 1 - \log \sigma _ {i,j}^2 \right)$$

   随后通过线性层 $\text{FC} _ {\text{up}}: \mathbb{R}^{C_0} \to \mathbb{R}^{512}$ 升回 $512$ 维，再经过 $L$ 层标准 Transformer 自注意力块 $\text{SelfAttn}^{(l)}$ 交换全局对称与拓扑结构信息。

3. **交叉注意力可学习核插值解码（Eq. 13–14 & Eq. 22）**：
   传统径向基函数（RBF）用固定距离核 $\phi(\lVert \mathbf{x} - \mathbf{x} _ i \rVert)$ 插值；3DShape2VecSet 改为将连续查询坐标 $\mathbf{x} \in [-1, 1]^3$ 映射为查询向量 $q(\mathbf{x}) \in \mathbb{R}^d$，与 $M$ 个潜向量的键 $k(\mathbf{f} _ i)$、值 $v(\mathbf{f} _ i)$ 做交叉注意力插值，再过单层全连接网络预测该点位于物体内部的占据概率 $\hat{O}(\mathbf{x}) \in [0, 1]$：

$$\hat{\mathbf{F}}(\mathbf{x}) = \sum _ {i=1}^{M} \frac{\exp\left(q(\mathbf{x})^{\top} k(\mathbf{f} _ i) / \sqrt{d}\right)}{\sum _ {r=1}^{M} \exp\left(q(\mathbf{x})^{\top} k(\mathbf{f} _ r) / \sqrt{d}\right)} \, v(\mathbf{f} _ i), \quad \hat{O}(\mathbf{x}) = \sigma\left(\text{FC}\left(\hat{\mathbf{F}}(\mathbf{x})\right)\right)$$

   训练时每轮在 $[-1, 1]^3$ 包围盒均匀采样 $1,024$ 个体素点、在表面附近采样 $1,024$ 个高梯度边界点，最小化二元交叉熵损失 $\mathcal{L} _ {\text{recon}} = \mathbb{E} _ {\mathbf{x} \in \mathbb{R}^3}\left[\text{BCE}(\hat{O}(\mathbf{x}), O(\mathbf{x}))\right]$。重建网格时在 $128^3$ 规则点阵上批量查询 $\hat{O}(\mathbf{x})$，用 Marching Cubes 提取 $0.5$ 等值面。

4. **潜集合 EDM 扩散生成（Eq. 23）**：
   冻结阶段一 VAE 后，每个三维物体都被整齐表示为固定形状的二维矩阵 $Z = \lbrace \mathbf{z} _ i \in \mathbb{R}^{32} \rbrace _ {i=1}^{512}$。集合去噪 Transformer（每层由 1 个潜集合 Self-Attention + 1 个条件 $\mathbf{C}$ Cross-Attention 组成，条件 $\mathbf{C}$ 可以是类别嵌入、单视图 ResNet-18 特征、BERT 文本特征，或是**深度相机扫到的残缺局部点云经同一编码器提取的潜集合**）最小化 EDM 去噪目标：

$$\mathcal{L} _ {\text{EDM}} = \mathbb{E} _ {\sigma, \, \mathbf{n} _ i \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})} \left[ \frac{1}{M} \sum _ {i=1}^{M} \left\lVert \text{Denoiser}\left(\lbrace \mathbf{z} _ r + \mathbf{n} _ r \rbrace _ {r=1}^{M}, \, \sigma, \, \mathbf{C}\right) _ i - \mathbf{z} _ i \right\rVert_2^2 \right]$$

   推理阶段仅需 **$18$ 步**确定性/随机微分方程（ODE/SDE）采样即可生成完整潜集合。

### 18.4.3 压缩率手算账本与 ShapeNet 一手实验证据

算清 VecSet 的空间压缩效率与实验增益（核对原文 Table 3 `papers/3dshape2vecset/images/img_020.jpg` 与 Section 8.1–8.2）：
- **显存与维度账本**：若用 $128^3$ 稠密浮点占据网格直接做三维扩散，单件物体状态维度为 $128^3 = 2,097,152$ 个浮点数；经过 VecSet + KL 瓶颈（$M = 512, \, C_0 = 32$）后，潜空间仅含 $512 \times 32 = 16,384$ 个浮点数——**维度直接压缩 $128$ 倍**（仅相当于一张 $128 \times 128$ 单通道灰度小图），同时解码出任意连续分辨率的光滑水密曲面！
- **ShapeNet 55 类表面重建精度全面领跑（Table 3 全 55 类均值）**：

| 方法 | 潜空间结构 | 体素 IoU $\uparrow$ | Chamfer 距离 $\downarrow$ | F-Score $\uparrow$ |
|------|-----------|-------------------|-------------------------|-------------------|
| **OccNet** | 单一全局潜向量 | $0.825$ | $0.072$ | $0.858$ |
| **ConvOccNet** | 规则三维特征网格 | $0.888$ | $0.052$ | $0.933$ |
| **IF-Net** | 多尺度规则特征网格 | $0.934$ | $0.041$ | $0.967$ |
| **3DILG** | 不规则坐标+特征点集 | $0.953$ | $0.040$ | $0.966$ |
| **3DShape2VecSet（Learned Queries）** | $512$ 个固定查询无坐标潜向量 | $0.955$ | $0.039$ | $0.966$ |
| **3DShape2VecSet（Point Queries）** | **$512$ 个 FPS 自适应无坐标潜向量** | **$0.965$** | **$0.038$** | **$0.970$** |

- **“重建维度 vs 扩散可学性”的黄金甜点（原文 Section 8.1–8.2 Table 5 & 6）**：在第一阶段自编码器中，$C_0$ 从 $8$ 增大到 $64$ 时重建 IoU 单调微升；但到了第二阶段无条件扩散生成时，**$C_0 = 32$ 在所有生成质量指标（Rendering-FID / PointNet++ FPD）上全面达到最优，而 $C_0 = 64$ 生成指标反而劣化**——这是因为过宽的潜通道降低了 VAE 空间紧致度，显著增加了有限样本下高维扩散去噪器的拟合方差。这一“先靠交叉注意力压成紧致潜集、再做低步数扩散”的架构直接成为后续三维生成基座（如 Michelangelo、CraftsMan、CLAY / Hunyuan3D）以及机器人残缺点云几何补全抓取的标准骨架。

**工程代价**：提取可视网格或碰撞网格时，需对 $128^3 \approx 2.1 \times 10^6$ 个体素查询点与 $M=512$ 个潜向量做交叉注意力前向计算，单次稠密网格提取仍需数百毫秒级 GPU 开销（实时控制中通常采用由粗到细八叉树稀疏查询，或直接把 $512 \times 32$ 潜集合本身喂入下游三维策略网络，见 [Ch12](ch12-openvla-vlas-mla.md) MLA 与 [Ch13](ch13-diffusion-policy.md) 3D Diffusion Policy）。

---

## 18.5 视触觉跨模态接地：跨越米级视觉与毫米级接触的尺度鸿沟

前面三节解决了全局场景的语义绑定、语言推理与三维几何补全；而在夹爪真正捏住物体的最后一厘米，**触觉（Tactile Sensing）**才是决定接触成败的终极反馈。

### 18.5.1 视触觉融合的核心难题：空间尺度失配

核对本地原文 `papers/touch-vision-cross-modal/paper.md`（Li et al., MIT CSAIL, CVPR 2019 *Connecting Touch and Vision via Cross-Modal Prediction / VisGel*），视觉与触觉直接融合的最大障碍是**两个数量级以上的空间视场失配（Scale Discrepancy）**：
- 第三视角 RGB 相机一眼覆盖 $1\text{ m} \times 1\text{ m}$ 的整张工作台，单个物体只占几十个像素；
- 安装在指尖的 **GelSight / DIGIT 视触觉传感器**（内部由透明亚克力导光板、表面涂有漫反射银灰涂层的毫米厚软硅胶弹性体、环绕红绿蓝三色斜射 LED 灯带以及底部微距 CMOS 相机组成）视场仅有 **$15\text{ mm} \times 15\text{ mm}$**，却能以 $240 \times 320$ 像素（约 $50\text{ }\mu\text{m}/\text{pixel}$）的超高空间分辨率，把接触表面的百微米级织物纹理、杯沿棱线法向压痕以及即将滑脱时的胶垫切向扭曲场直接拍成高对比度光度立体图像！

VisGel 通过机械臂带 GelSight 实地按压日常物体采集大规模同步 `(全局视觉参考图 + 当前交互帧, 指尖 GelSight 触觉图)` 序列，用显式引入接触位置与尺度信息的条件生成模型实现了双向预测：**看图预测触感**（在未接触杯口边缘前先从视觉预测预期的尖锐压痕分布，用于预调夹持刚度）与**凭触感反推接触部位**（视觉被手爪严密遮挡时，仅凭指尖压痕定位当前捏在物体的哪个棱角上）。

### 18.5.2 主流触觉硬件选型与接入 VLA 的工程路线

在实际搭建带触觉的机械臂系统时，五类主流传感器的物理指标与工程取舍如下：

| 传感器型号 | 传感物理机理 | 原始输出信号维度 / 频率 | 单件成本量级 | 优势与真机失效边界 |
|-----------|------------|----------------------|------------|------------------|
| **GelSight Mini** | 光学弹性体形变 + 三色光度立体 | $320 \times 240 \times 3$ RGB 图 @ $25\text{ Hz}$ | 约 $300\text{--}500$ 美元 | 百微米级几何纹理与切向滑移极清晰；硅胶表层反光涂层在高频刮擦几千次后会磨损脱落，需定期更换胶垫 |
| **DIGIT (Meta)** | 紧凑型光学视触觉 | $240 \times 320 \times 3$ RGB 图 @ $60\text{ Hz}$ | 约 $50\text{--}300$ 美元 | 体积小可装入 Allegro 多指灵巧手，生态开源（**Sparsh** 自监督 MAE/DINO 表征即在此预训练）；不同批次硅胶个体光照差异大，需减背景帧校准 |
| **ReSkin / AnySkin** | 磁粉弹性体 + 三轴霍尔磁力计阵列 | $5 \times 3 = 15$ 维连续磁场变化量 @ $> 100\text{ Hz}$ | 约 $20\text{--}50$ 美元 | 无相机体积超薄、高频响应快、破损换皮无需重标定；空间分辨率较低，且易受外部铁磁金属干扰 |
| **uSkin (XELA)** | 三轴压阻/电容磁微阵列 | $16$ 触点 $\times 3$ 轴力 $(F_x, F_y, F_z)$ @ $100\text{ Hz}$ | 约 $500\text{--}1500$ 美元 | 直接输出法向与切向三分量力矢量、耐用稳定；无超高频表面几何纹理成像 |
| **六维腕部力矩传感器 (ATI)** | 应变片电桥 | 末端整体 $(F_x, F_y, F_z, M_x, M_y, M_z) \in \mathbb{R}^6$ @ $1\text{ kHz}$ | 约 $3000\text{--}8000$ 美元 | 高频高精度轴孔阻抗控制金标准；只能测末端合力矩，分不清指尖多点接触分布与局部微滑 |

将触觉接入现代 VLA / 扩散策略（如 **Sparsh**、**Tactile-VLA**、**TLA** 与 [Ch12](ch12-openvla-vlas-mla.md) **MLA**）时，最关键的一条工程纪律是**采样率对齐与差分去底噪**：光学触觉传感器必须在每次回合开始未接触物体时采集一帧零负载基准图 $I _ {\text{ref}}$，将实时差分图 $\Delta I_t = I_t - I _ {\text{ref}}$ 送入自监督预训练 ViT（如 Sparsh 编码器）提取接触特征 Token；对于需要毫秒级急停防滑的底层闭环，切勿让触觉信号排队等待 $5\text{ Hz}$ 的 7B 大语言模型自回归生成，而应将高频触觉/力矩接入 $50 \sim 200\text{ Hz}$ 的快通道扩散动作专家或自适应夹持力内环。

到本章为止，我们的所有新感官（深度、热成像、三维点云、触觉）依然遵循“要么看得见光线、要么碰得到实体”的约束。如果目标完全隔着一堵石膏墙、隐没在火灾浓烟背后，或者藏在拐角死角之外呢？下一章 [Ch19: 射频感知](ch19-rf-perception.md)，我们将深入电磁波的相位、差频与镜面多径几何，拆解毫米波雷达与 Wi-Fi 如何赋予机器人穿墙与全天候的空间感知力。

---

> 前置章节：[Ch17: Sim-to-Real——仿真训练与真机部署](ch17-sim-to-real.md)
> 后续章节：[Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP](ch19-rf-perception.md)
> [返回目录](README.md)

<!-- papers: imagebind, obelics, anymal, 3dshape2vecset, clip, blip-2, llava, flamingo, siglip, onellm, fromage, palm-e, audiopalm, sparsh, sparsh-x, tactile-vla, tla-tactile-language-action, touch-vision-cross-modal -->
