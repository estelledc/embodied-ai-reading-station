---
title: "Sparsh: Self-supervised Touch Representations"
slug: sparsh
topic: multimodal
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2410.24090"
venue: CoRL
year: 2024
era: frontier
num: 72
generated_at: 2026-07-01
---

## 一句话总结（TL;DR）

Meta FAIR 提出首个跨多型号视触觉传感器（DIGIT、GelSight、GelSight Mini）的通用自监督触觉表征家族 **Sparsh**（梵语“触觉”，CoRL 2024），在 **46 万+ 张无标签触觉图像**上采用去背景跨步双帧拼接输入，系统对比了像素级重建（MAE）与潜空间自监督（DINO、I-JEPA），证实**潜空间表征学习能免疫硅胶眩光与传感器批次伪影、显著击败像素重建**，并在配套建立的 6 任务标准基准 **TacBench** 上较从头端到端训练取得平均 **$+95.1\%$** 的相对性能提升。

## 场景与核心痛点

以 GelSight 和 DIGIT 为代表的视触觉传感器把指尖接触形变转化成了标准 RGB 图像，按理说最容易借上视觉基础模型（ViT）的东风。但在 Sparsh 出现前，机器人触觉模型几乎处于“换颗指尖就废、每个任务重采重训”的碎片化状态：

1. **硅胶个体差异与光学伪影极重**：视触觉传感器的凝胶弹性体为手工或小批量浇筑，哪怕是同一型号的两颗 DIGIT 指尖，内部红绿蓝 LED 的混光色偏、反光涂层微划痕、球面畸变与黑点印刷位置都不一样。在 A 传感器上用昂贵六维力传感器标定几千条数据训出的回归网络，直接装到 B 传感器上误差就会成倍发散。
2. **自然图像 MAE 搬到触觉图上会“把算力全花在背背景底色上”**：一张自然照片里到处是语义物体，而一张 $224 \times 224$ 视触觉图像里通常 $80\%$ 面积是平滑单调的彩光背景，真正编码三维法向压力与切向滑移的只是局部微弱阴影梯度。直接按像素 MSE 损失跑掩码自编码（MAE），解码器会把绝大部分容量耗费在拟合特定传感器固有的眩光斑和划痕噪声上。
3. **单帧静态图分不清剪切滑移速度，且领域缺少“触觉版 ImageNet 评测集”**：单张触觉快照看不出物体是否正在从指间打滑；同时各实验室在私有平台上自定指标，一直缺乏覆盖力、滑移、位姿、材质与闭环操作的统一公开标尺。

## 方法拆解

Sparsh 用一套“去背景跨步双帧输入 + 46 万跨硬件无标签预训练 + 6 任务 TacBench 统一探针”完整打通了视触觉基础编码器范式：

```text
跨硬件无标签触觉库 (460,000+ 帧：DIGIT / GelSight / GelSight Mini)
  │
  ▼  [物理预处理：各自减去空载背景图 I_bg ──► 沿通道轴拼接当前帧与 5 帧前历史帧]
输入张量 X_t = Concat(I_t - I_bg, I_{t-5} - I_bg) ∈ R^{224 × 224 × 6}  (编码 ~83–167ms 动态形变增量)
  │  [16×16 Patchify → N = 196 个形变块 Token → ViT 编码器主干]
  ├──► 路线 1: Sparsh (MAE)    ──► 掩盖 75% 块，解码器在像素空间重建 ΔI（易受 LED 眩光/底噪干扰）
  ├──► 路线 2: Sparsh (DINO)   ──► 多裁剪 + 光照色彩强扰动，教师-学生原型软分布自蒸馏（抗跨传感器色偏）
  └──► 路线 3: Sparsh (I-JEPA) ──► 在动量教师潜空间直接预测多个连续空间目标块特征（彻底剥离像素级散斑噪声）
                                        │
                                        ▼
         [TacBench 6 大下游任务统一评测：T1 三轴力 / T2 滑移 / T3 位姿 / T4 抓取稳定 / T5 织物 / T6 穿珠操作]
```

### 1. 去背景 6 通道跨步差分张量构造

为同时消除不同传感器的静态光照底色并赋予编码器瞬态动力学感知力，Sparsh 没有引入高延迟的外部光流计算，而是直接构造简洁高效的 **6 通道时序差分输入**：
1. 对每颗传感器预先记录未接触任何物体时的空载参考帧 $I _ {\text{bg}}$，在线将所有原始帧做像素级减法 $\tilde{I} _ {t} = I _ {t} - I _ {\text{bg}}$；
2. 将当前帧 $\tilde{I} _ {t}$ 与固定跨度 $\Delta k = 5$ 帧之前的历史帧 $\tilde{I} _ {t-5}$ 沿色彩通道维直接拼接：

$$\mathbf{X} _ {t} = \text{Concat}\left(I _ {t} - I _ {\text{bg}}, \; I _ {t-5} - I _ {\text{bg}}\right) \in \mathbb{R}^{224 \times 224 \times 6}$$

在主流视触觉传感器 $30\text{–}60\text{ Hz}$ 帧率下，$5$ 帧跨度恰好锁定了 **$83\text{–}167\text{ ms}$** 的物理微变形时间窗，第一层 $16 \times 16 \times 6$ 卷积分块投影天然学会提取接触区的法向压入速率与切向拉伸矢量场（共生成 $(224 / 16)^{2} = 196$ 个 token）。

### 2. 像素空间重建 vs 潜空间自监督三路线同台对比

团队在汇集了 DIGIT、GelSight 与 GelSight Mini 的 **460,000+ 张无标签交互帧**上，用同一 ViT 主干系统训练并对比了三种自监督目标：

- **Sparsh (MAE)**：随机掩盖 $75\%$（即 $147$ 个）patch，仅将剩余 $49$ 个可见块送入编码器，由轻量解码器在 6 通道像素空间回归被掩盖区域的归一化像素值：

$$\mathcal{L} _ {\text{MAE}} = \frac{1}{\lvert \mathcal{M} \rvert} \sum _ {i \in \mathcal{M}} \lVert \hat{\mathbf{x}} _ {i} - \mathbf{x} _ {i} \rVert _ {2}^{2}$$

- **Sparsh (DINO)**：对 6 通道触觉图施加多尺度局部/全局裁剪与色彩通道抖动（模拟不同传感器红绿蓝 LED 增益漂移），令学生网络输出经温度缩放的原型概率分布 $P _ {s}$ 去匹配指数滑动平均（EMA）教师网络输出的中心化软分布 $P _ {t}$：

$$\mathcal{L} _ {\text{DINO}} = - \sum _ {k=1}^{K} P _ {t}^{(k)} \log P _ {s}^{(k)}$$

- **Sparsh (I-JEPA)**：不施加强破坏性的色彩扭曲，从单张触觉图中抽取上下文可见块送入学生编码器，让轻量预测器在**教师编码器的高维特征潜空间**直接回归 $M$ 个大面积空间连续目标块的特征向量（$\text{sg}$ 表示停止梯度）：

$$\mathcal{L} _ {\text{I-JEPA}} = \frac{1}{M} \sum _ {m=1}^{M} \lVert \hat{\mathbf{z}} _ {\text{target}}^{(m)} - \text{sg}\left(\mathbf{z} _ {\text{teacher}}^{(m)}\right) \rVert _ {2}^{2}$$

因为预测目标位于高层抽象潜空间而非原始 RGB 像素，I-JEPA 天然丢弃了高频CMOS热噪声与局部硅胶划痕，把表征容量集中在压痕几何曲率与切向应变张量上。

### 3. 最小可跟算例：为何选 $\Delta k = 5$ 帧跨度而非相邻帧（$\Delta k = 1$）捕捉临界微滑移？

抓取光滑水杯即将脱手前，接触面边缘会先发生肉眼难辨的**初始临界微滑移（Incipient Slip）**。代入真实 DIGIT 传感器物理参数核算信噪比：
- 传感窗宽 $16.0\text{ mm}$ 映射为 $224\text{ px}$，空间分辨率为 $16.0 / 224 \approx 0.0714\text{ mm/px}$；采集帧率 $f = 60\text{ Hz}$（单帧间隔 $16.67\text{ ms}$）；LED 闪烁与图像二值质心抖动引入的等效位置底噪约为 $\sigma _ {\text{noise}} = 0.35\text{ px}$。
- 设水杯开始以 $v _ {s} = 1.8\text{ mm/s}$ 的缓慢切向速率发生早期微滑：
  1. **若只拼相邻两帧（$\Delta k = 1$，$\Delta t = 16.67\text{ ms}$）**：胶膜特征点真实移动量仅为 $\Delta d _ {1} = 1.8 \times 0.01667 / 0.0714 \approx \mathbf{0.42\text{ px}}$，位移信噪比 $\text{SNR} _ {1} = 0.42 / 0.35 = \mathbf{1.2}$，滑移信号几乎被淹没在传感器单帧底噪里，极易引发高频误报或漏检；
  2. **采用 Sparsh 的 $\Delta k = 5$ 帧跨度（$\Delta t = 83.33\text{ ms}$）**：胶膜累积切向位移放大至 $\Delta d _ {5} = 1.8 \times 0.08333 / 0.0714 \approx \mathbf{2.10\text{ px}}$，位移信噪比跃升至 $\text{SNR} _ {5} = 2.10 / 0.35 = \mathbf{6.0}$（信噪比整整提升 $5\times$），同时 $83\text{ ms}$ 的检测窗口依然远快于物体彻底滑落所需的 $250\text{–}400\text{ ms}$ 物理过程，留给夹爪充足的增力抢救裕度。

## 关键实验与消融

论文同步开源了包含 6 项标准化物理感知与操作任务的 **TacBench** 基准，以下核心结论核对自原论文（arXiv:2410.24090，CoRL 2024）TacBench 主评测表与跨传感器消融：

| TacBench 任务编号与名称 | 物理预测目标与硬件场景 | Sparsh 预训练核心发现与对比表现 |
| :--- | :--- | :--- |
| **`T1` 三轴接触力估计（Force Estimation）** | 由无标记点/有标记点触觉图回归法向力 $F _ {z}$ 与切向力 $F _ {x}, F _ {y}$（N） | **DINO / I-JEPA 显著优于 MAE**；更换全新未见硅胶帽（Unseen Elastomer）仅用 $10\%$ 标定数据微调即超越从头全量训练 |
| **`T2` 滑动检测（Slip Detection）** | 在线二分类判别夹持物是否发生切向滑移 | 6 通道跨步输入较单帧输入大幅压低漏报率，冻结探针即可高精度泛化 |
| **`T3` 接触位姿估计（Pose Estimation）** | 估计刚性边缘/工件相对于指尖的局部 $\text{SE}(2)/\text{SE}(3)$ 接触位姿 | I-JEPA 块级空间潜预测对局部几何倾角保留最精确（优于全局池化的单向量特征） |
| **`T4` 抓取稳定性（Grasp Stability）** | 抬起前仅凭闭合瞬间的双指压痕预测是否会掉物 | 跨 GelSight / DIGIT 联合预训练显著提升小样本分类准确率 |
| **`T5` 织物纹理识别（Textile Recognition）** | 区分数十种外观近似但编织粗糙度不同的布料 | 自监督触觉特征显著优于直接迁移 ImageNet 自然图像预训练的 ViT / ResNet |
| **`T6` 穿珠迷宫操作（Bead Maze Manipulation）** | 真实机械臂捏持细珠沿弯曲金属丝顺畅滑动的闭环控制 | **TacBench 六项任务整体较端到端从头训练（From Scratch）取得平均 $+95.1\%$ 相对性能提升** |

**注意力可解释性消融**：提取 ViT 最后一层自注意力图可见，Sparsh (MAE) 的注意力弥散在整块发光硅胶底面上，而 **Sparsh (DINO) 与 Sparsh (I-JEPA) 的注意力精准锁定在真实物体接触轮廓与剪切形变区**，直接佐证了潜空间目标过滤传感器光学背景伪影的机理。

## 失效边界与工程代价

1. **受制于 $30\text{–}60\text{ Hz}$ 相机帧率，对百赫兹以上高频振动完全失明**：光学视触觉靠微型 CMOS 曝光成像，无法捕获精细纹理快速划擦产生的千赫兹声波或金属卡扣弹入的毫秒级冲击波——团队次年推出的 [Sparsh-X](/papers/sparsh-x/) 正是为了补齐这一高频非像素物理盲区。
2. **仅含 $0.1\text{ s}$ 瞬时双帧窗口，缺少多秒级装配历史状态记忆**：$\lbrack \tilde{I} _ {t}, \tilde{I} _ {t-5} \rbrack$ 只能充当局部接触瞬时编码器（类似触觉“视觉主干”），面对需要跨数十步推理卡阻演化历史的轴孔紧配任务，必须在下游策略侧额外引入序列大模型（如 [TLA](/papers/tla-tactile-language-action/)）。
3. **硬件覆盖范围仅限光学弹性体家族**：预训练权重与 6 通道图像分块机制专为 DIGIT / GelSight 类相机型触觉传感器设计，不能直接用于压阻式电子皮肤、电容阵列或磁霍尔离散触觉点阵。

## 技术谱系与导读关联

- **承前启后枢纽**：向上承接 [VisGel 视触觉跨模态预测](/papers/touch-vision-cross-modal/) 开启的光学触觉表征探索，将其从依赖固定外部相机的 cGAN 推进到纯触觉跨传感器大规模 ViT 潜空间预训练；向下直接演化出四模态全向指尖模型 [Sparsh-X](/papers/sparsh-x/)，并为 [TLA](/papers/tla-tactile-language-action/)、[Tactile-VLA](/papers/tactile-vla/) 等触觉-语言-动作大模型提供了高信噪比触觉编码设计范本。
- **导读位置**：详见 [多模态感知导读](../guide/ch18-multimodal.md)。

## 原文信息

- **论文标题**：Sparsh: Self-supervised touch representations for vision-based tactile sensing
- **作者**：Carolina Higuera, Akash Sharma, Chaithanya Krishna Bodduluri, Taosha Fan, Patrick Lancaster, Mrinal Kalakrishnan, Michael Kaess, Byron Boots, Mike Lambeta, Tingfan Wu, Mustafa Mukadam（Meta FAIR / CMU / UW）
- **发表会议**：CoRL 2024（arXiv:2410.24090）
- **链接**：[https://arxiv.org/abs/2410.24090](https://arxiv.org/abs/2410.24090)
