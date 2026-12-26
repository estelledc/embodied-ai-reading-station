---
title: >-
  3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D
  Representations
slug: 3d-diffusion-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/3d-diffusion-policy/paper.md
venue: RSS
year: 2024
era: classic
num: 39
generated_at: 2026-06-25T00:00:00.000Z
---

# 3D Diffusion Policy (DP3)：单视角稀疏无色点云驱动的高样本效率扩散策略

## 核心贡献（TL;DR）

**3D Diffusion Policy（DP3）**（Ze et al., RSS 2024）在不改动 [Diffusion Policy](/papers/diffusion-policy/) 底层时序卷积去噪决策网络的前提下，将前端 2D RGB 图像编码器替换为**单视角深度相机反投影、工作空间裁剪、最远点采样（FPS）后的稀疏无色三维点云 + 极简三层 LayerNorm MLP 编码器（不足 6 万参数）**。这一“做减法”的三维几何表征彻底消除了 2D 像素空间的透视深度歧义与颜色纹理捷径过拟合：仅凭 **10–40 条专家示教**，在 72 个仿真灵巧与机械臂任务上平均成功率达 **74.4%**（相对 2D Diffusion Policy 提升 **+24.2%**），在 4 个 22 自由度灵巧手/机械臂真机任务上从 **35.0%** 跃升至 **85.0%**（安全违规率 **0%**），同时保持 **12.7 FPS**（精简版 **25.3 FPS**）的实时闭环帧率。

---

## 场景与核心痛点

原版 2D [Diffusion Policy](/papers/diffusion-policy/) 证明了动作扩散对多峰轨迹的强大拟合力，但真机落地时每个任务往往要采集 100–200 条遥操作示教，且稍有风吹草动就会泛化失效。病根出在**用二维 RGB 投影像素去猜三维空间运动**：

1. **透视尺度与深度歧义**：在单目 RGB 图像中，距离镜头 $30\text{ cm}$ 的小号杯子与距离镜头 $60\text{ cm}$ 的大号杯子占据几乎相同的二维像素框；相机外参哪怕偏转 $10^{\circ}$，同一物理目标在图像平面上的 $(u, v)$ 坐标就会剧烈漂移，逼迫策略靠海量示教死记不同视角下的像素映射。
2. **颜色与光照捷径过拟合（Shortcut Learning）**：在小样本（如 10–40 条示教）下，高容量 2D CNN 极易抓住训练集中偶然不变的背景光照、桌布纹理或物体颜色当判据——训练时用绿方块能抓准，测试时换成同尺寸红方块或傍晚灯光变暗，策略立刻脱靶。
3. **既有 3D 机器人策略难以兼顾高自由度连续控制与实时帧率**：以 PerAct、Act3D、RVT、3D Diffuser Actor 为代表的前期三维方法普遍采用“多相机融合体素/NeRF + 预测稀疏末端关键帧位姿（Keyframe）+ 运动规划器插值”范式。一方面，三维体素网格显存随分辨率立方增长，导致推理极慢（PerAct 仅 **2.23 FPS**，3D Diffuser Actor 仅 **1.67 FPS**）；另一方面，关键帧范式只适用于 7 自由度平行夹爪的刚体抓取，根本无法表达 **22 自由度 Allegro 灵巧手揉面皮、捏饺子褶**这类高频连续变形体接触动作。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：DP3 与 2D Diffusion Policy 在 72 项仿真及 4 项真机任务上的全景对比](../papers/3d-diffusion-policy/images/img_000.jpg)

*Figure 1（论文原图）：(a) 72 个仿真任务成功率分布、4 个真机任务（85.0% vs 35.0%）、四维泛化测试（95.0% vs 5.0%）、推理帧率（12.7 FPS）与样本效率曲线；(b) 仿真与真机 22-DoF 灵巧手操作场景。*

![Figure 2：DP3 端到端感知-决策架构图](../papers/3d-diffusion-policy/images/img_001.jpg)

*Figure 2（论文原图）：单视角深度点云经工作区三维裁剪与 FPS 下采样去除颜色后，由三层 `Linear + LayerNorm + ReLU` 与全局 MaxPool 压缩为 64 维三维特征，拼接机器人状态后通过 FiLM 条件化扩散去噪网络。*

![Figure 3：MetaWorld Reach 三维空间插值与外推泛化示意](../papers/3d-diffusion-policy/images/img_002.jpg)

*Figure 3（论文原图）：仅给定 5 个三维训练目标点（红点），DP3 在整个三维工作空间体（蓝点）内均能准确到达；而 BC-RNN 彻底失败，2D Diffusion Policy 与 IBC 仅能覆盖二维切片平面。*
<!-- paper-figures:end -->

DP3 严格遵循“**只升级三维几何前端，不动底层扩散决策器**”的极简工程原则。整条前向流水线包含五个确定性几何与神经网络变换阶段。

### 1. 张量数据流与完整闭环时序账本

以真机 22 自由度 Allegro 灵巧手 + Franka 机械臂平台（单台固定机位 Intel RealSense L515 激光雷达深度相机，控制频率 $10\text{ Hz}$，回看窗口 $N _ {\text{obs}} = 2$，预测窗口 $H = 4$，执行窗口 $N _ {\text{act}} = 3$）为例：

```text
单视角深度图 D_t: [84, 84] (彻底丢弃 RGB 通道! 桌面工作距离 0.5~1.0m)
  │  (~1 ms) 相机内参 K 与外参 [R|t] 针孔反投影至世界/基座坐标系
  ▼
原始三维点集 P_raw: [N_raw <= 7056, 3] (含桌面、地面与背景墙壁杂点)
  │  (~5 ms) ① 工作空间轴对齐 3D 包围盒裁剪 (Crop) 剔除背景
  │          ② 最远点采样 (FPS) 均匀抽取骨架几何点，保护小物体边缘
  ▼
稀疏无色点云 P_t: [N = 1024, 3] (简单任务取 N = 512, 仅保留纯几何坐标 X, Y, Z)
  │  (~1 ms) DP3 MLP Encoder (总参数量仅 58,624):
  │          逐点三层 MLP: (3 → 64 → 128 → 256), 每层 Linear + LayerNorm + ReLU
  ▼
逐点高维特征: [1024, 256] ──► 沿 N 维全局 Max-Pooling: [256] ──► Linear(256→64)+LN ──► v_t: [64]
                                                                                          │
本体关节状态 q_t: [22] ──► 状态 MLP (22 → 64 → 64, ReLU) ──► s_t: [64] ────────────────────┤ 拼接 (回看 2 帧)
                                                                                          ▼
条件特征向量 c_t: [N_obs=2, 128] ──► FiLM 注入 1D 时序卷积 UNet (~70 ms, 10 步 DDIM 采样预测干净样本 Â_t^0)
                                                                                          │
输出干净动作块 Â_t^0: [H=4, D_a=22] ──► 跳过首步边界帧，下发后 N_act = 3 步动作连续执行 (300 ms @ 10 Hz)
```

单轮完整感知-去噪推理总耗时约 **$77\text{--}80\text{ ms}$（12.7 FPS）**，甚至略快于采用 ResNet-18 编码 $84 \times 84$ RGB 图的 2D Diffusion Policy（12.3 FPS）；若进一步缩减 UNet 通道数（Simple DP3），帧率翻倍至 **25.3 FPS**（单次推理 $< 40\text{ ms}$）。

### 2. 核心几何变换、网络结构与样本预测扩散公式

**（1）深度反投影与工作空间裁剪**

设深度图任意像素 $(u, v)$ 测得的深度值为 $d(u, v) > 0$，已知相机内参矩阵 $\mathbf{K}$（焦距 $f _ {x}, f _ {y}$，主点 $c _ {x}, c _ {y}$）及相机到机器人基座坐标系的外参刚体变换 $(\mathbf{R}, \mathbf{t}) \in SE(3)$，该像素对应的基座系三维坐标 $\mathbf{p} _ {w} = (X _ {w}, Y _ {w}, Z _ {w})^{\top}$ 为：

$$\mathbf{p} _ {c} = \begin{bmatrix} \dfrac{(u - c _ {x})  d(u, v)}{f _ {x}} & \dfrac{(v - c _ {y})  d(u, v)}{f _ {y}} & d(u, v) \end{bmatrix}^{\top}, \qquad \mathbf{p} _ {w} = \mathbf{R}\mathbf{p} _ {c} + \mathbf{t}$$

随后保留落在预设三维工作区包围盒 $\mathcal{B} = [X _ {\min}, X _ {\max}] \times [Y _ {\min}, Y _ {\max}] \times [Z _ {\min}, Z _ {\max}]$ 内的点集，并通过贪心**最远点采样（FPS）**迭代选取距离已选集合最远的点 $\mathbf{p} _ {m+1} = \arg\max _ {\mathbf{p} \in \mathcal{P} _ {\text{crop}}} \min _ {\mathbf{q} \in \mathcal{S} _ {m}} \Vert \mathbf{p} - \mathbf{q} \Vert _ {2}$ 直至选满 $N$ 个点。相比均匀随机采样，FPS 避免了点云扎堆在平坦大面积部件上而漏采螺丝刀尖端、碗沿等小体积关键几何特征。

**（2）置换不变极简 MLP 编码器与为什么 T-Net / BatchNorm 必崩**

记三层带 LayerNorm 的逐点共享感知机为 $\phi: \mathbb{R}^{3} \to \mathbb{R}^{256}$，投影头为 $\psi: \mathbb{R}^{256} \to \mathbb{R}^{64}$，则无序点集 $\mathbf{P} _ {t} = \lbrace \mathbf{p} _ {1}, \dots, \mathbf{p} _ {N} \rbrace$ 的编码满足严格的**排列置换不变性**：

$$\mathbf{v} _ {t} = \psi\left( \max _ {i \in \lbrace 1, \dots, N \rbrace} \phi(\mathbf{p} _ {i}) \right) \in \mathbb{R}^{64}$$

为什么这套不到 6 万参数的“傻瓜 MLP”在原文 Table V 中以 **78.3%** 碾压 PointNet（**15.7%**）、PointNet++（**2.2%**）和 Point Transformer（**1.0%**）？原文 Table VI 的逐步拆解揭示了两个致命错位：
- **T-Net / 相对中心化抹杀了绝对空间坐标**：3D 物体分类骨干为了实现“椅子无论放在房间哪个角落都识别为椅子”，会通过 T-Net 空间变换矩阵或局部邻域质心减法（$\mathbf{p} _ {j} - \bar{\mathbf{p}}$）消除绝对平移与旋转；但**固定机位机械臂伸手抓取最核心的输入恰恰是目标在基座系下的绝对坐标 $(X _ {w}, Y _ {w}, Z _ {w})$**！
- **BatchNorm 在高时间相关轨迹小样本上统计量失稳**：10 条连续示教抽出的 mini-batch 内含大量高度相似帧，BatchNorm 跨样本均值方差剧烈抖动；改用单样本内部特征归一化的 **LayerNorm** 并移除 T-Net 后，PointNet 成功率立刻从 `15.7%` 暴涨至 **`72.3%`**。

**（3）高维动作空间下的干净样本预测（Sample Prediction）目标**

不同于原版 2D DP 预测噪声 $\boldsymbol{\epsilon}$，DP3 让条件去噪 UNet $\mathbf{f} _ {\theta}$ 直接预测**未加噪的干净动作块 $\mathbf{A} _ {t}^{0} \in \mathbb{R}^{H \times D _ {a}}$**（原文 Section III-C）：

$$\mathcal{L} _ {\text{DP3}}(\theta) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\mathbf{P} _ {t}, \mathbf{q} _ {t}, \mathbf{A} _ {t}^{0})} \Big\Vert \mathbf{A} _ {t}^{0} - \mathbf{f} _ {\theta}\left(\sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}, k, \mathbf{v} _ {t}, \mathbf{s} _ {t}\right) \Big\Vert _ {2}^{2}$$

在 22–52 维灵巧手动作空间中，高斯白噪声 $\boldsymbol{\epsilon}$ 各维度独立无序、缺乏低维几何约束；而真实多指关节轨迹具有强烈的跨关节协同与时间平滑结构，直接回归结构化干净样本 $\mathbf{A} _ {t}^{0}$ 能令收敛速度从 3000 epoch 缩短至 **500 epoch** 以内，平均成功率比预测 $\boldsymbol{\epsilon}$ 高出 **11.3 个百分点**（`78.3%` vs `67.0%`）。

### 3. 最小手算算例：$84 \times 84$ 深度分辨率校验与编码器参数量核算

很多人初看 $84 \times 84$ 深度图会怀疑分辨率太低抓不准小物体。用真实针孔几何手算一遍即可验证：
- 设深度相机在 $84 \times 84$ 下等效焦距 $f _ {x} = f _ {y} = 80\text{ px}$，主点 $(c _ {x}, c _ {y}) = (42, 42)\text{ px}$，桌面操作距离 $d = 0.60\text{ m}$。
- 图像中心右侧第 10 个像素 $(u, v) = (52, 42)$ 反投影得：$X _ {c} = (52 - 42) \times 0.60 / 80 = \mathbf{0.075\text{ m}} = 7.5\text{ cm}$，$Y _ {c} = 0\text{ m}$，$Z _ {c} = 0.60\text{ m}$。
- 相邻 1 个像素在 $0.60\text{ m}$ 处的物理横向采样间距仅为 $\Delta X = 1 \times 0.60 / 80 = \mathbf{0.0075\text{ m} = 7.5\text{ mm}}$！一个直径 $4.5\text{ cm}$ 的饺子皮或电钻握把在 $84 \times 84$ 深度图上仍能覆盖约 $6 \times 6 = 36$ 个有效三维表面点，经 FPS 均匀采样后轮廓曲率完全够用；盲目把深度图放大到 $640 \times 480$（30.7 万点）只会在 FPS 阶段白耗几十毫秒距离矩阵开销，最终仍被下采样回 1024 点。
- **参数量精确清点**：$\text{Linear}(3 \to 64)$ 含 $3 \times 64 + 64 = 256$；$\text{Linear}(64 \to 128)$ 含 $8320$；$\text{Linear}(128 \to 256)$ 含 $33024$；投影层 $\text{Linear}(256 \to 64)$ 含 $16448$；四处 LayerNorm（维度 $64, 128, 256, 64$，每维含缩放与偏移 2 个参数）共 $2 \times 512 = 1024$。总计 **$59,072$ 个参数**（不到 ResNet-18 约 $1.1 \times 10^{7}$ 参数的 **$0.54\\%$**），彻底杜绝了 10 条示教下的视觉编码过拟合。

---

## 关键实验与消融

### 1. 视觉表征、点云骨干与关键设计消融（核对自原文 Table IV, V, VI, VII）

在横跨 Adroit（Hammer/Door/Pen）、Bi-DexHands（Bottle Cap/Scissors）与 DexArt（Faucet）的 6 个代表性高难任务（每任务仅 **10 条示教**）上，单变量控制实验结果如下：

| 消融维度 | 对比变体 | 6 任务平均成功率 | 核心机制结论 |
| :--- | :--- | :---: | :--- |
| **输入表征**（Table IV） | **DP3（无色稀疏点云）** | **78.3%** | **甚至反超真值状态 Oracle State（76.8%）**，因点云隐含物体三维几何形状 |
| | 2D RGB Image / RGB-D / Depth | 40.7% / 34.7% / 32.0% | 把深度通道直接拼给 2D ResNet（RGB-D 34.7%）比纯 RGB 更差，无法建立三维度量 |
| | 3D Voxel（VoxelCNN） | 32.3% | 低分辨率体素量化丢失细粒度指尖接触边界 |
| **点云编码器**（Table V & VI） | **DP3 三层 MLP Encoder** | **78.3%** | 无中心化、LayerNorm 保留绝对工作区坐标且小样本极稳 |
| | PointNet / 去 T-Net 与 BN 的 PointNet | 15.7% / **72.3%** | **铁证 T-Net 坐标变换与 BatchNorm 是点云分类骨干在控制中崩溃的元凶** |
| | PointNet++ / PointNeXt（含预训练） | 2.2%（6.8%） / 2.3%（8.8%） | 多级局部相对坐标聚合抹除全局绝对定位信息 |
| **工程组件**（Table VII） | **去掉工作区裁剪（w/o Cropping）** | **45.3%**（-33.0%） | 桌面与背景墙杂点抢占 FPS 配额并污染 MaxPool 激活，**裁剪是第一生命线** |
| | 保留 RGB 颜色（w/ Color） | 72.0%（-6.3%） | 颜色通道诱发外观过拟合，杂乱桌面换色抓取测试中直接归零（Table XIII） |
| | 换回噪声预测（$\boldsymbol{\epsilon}$-prediction） | 67.0%（-11.3%） | 高维 22-DoF 灵巧手动作空间下预测干净样本 $\mathbf{A} _ {t}^{0}$ 收敛显著更准 |
| | DDIM 换成 DPM-Solver++ | 48.3%（-30.0%） | 高阶多步求解器在高维动作流形边缘存在严重数值过冲失稳 |

### 2. 72 项仿真全集与 4 项真机灵巧操作评测（原文 Table I & Table VIII–XIV）

- **72 项仿真任务（7 大基准）**：DP3 平均成功率 **74.4% ± 29.9%**，大幅领先 2D Diffusion Policy 的 **59.8% ± 35.9%**（成功率超 90% 的任务近 30 个，低于 10% 的彻底失败任务为 **0 个**）。
- **真机实验（每任务 40 条示教，10 次测试，Table VIII）**：在 Allegro 灵巧手 **Roll-Up（卷橡皮泥，90% vs 2D DP 0%）**、**Dumpling（包饺子捏褶，70% vs 30%）**、**Drill（抓重型电钻触碰方块，80% vs 70%）** 与 Franka **Pour（抓碗倾倒肉松，100% vs 40%）** 上，DP3 平均成功率达 **85.0%**（2D RGB DP 为 `35.0%`，2D Depth DP 为 `20.0%`）。
- **四维零样本泛化与零碰撞安全（Table IX–XIV）**：同一组 40 条示教训出的 DP3 在**未见空间位置（4/5 成功 vs 基线 0/5）**、**换 5 种颜色（5/5 全通 vs 0/5）**、**换 5 类未见日常物体实例（5/5 全通）** 与 **小幅移动相机视角（3/3 全通）** 上展现出真正的三维空间策略属性；真机全程急停安全违规率为 **0%**（2D DP 因深度误判撞桌，违规率高达 **32.5%**）。

---

## 失效边界与工程代价

1. **强依赖相机外参标定与手工 3D 裁剪包围盒**：DP3 的空间不变性建立在固定相机外参 $[\mathbf{R} \mid \mathbf{t}]$ 精确已知且手工设定的轴对齐包围盒 $\mathcal{B}$ 恰好框住操作区之上（去掉裁剪直掉 33 个百分点）。一旦相机被大幅挪动或安装到移动底盘/人形机器人头部而未做本体运动学实时外参补偿，固定基座包围盒就会切丢目标或混入地面杂点（后续同团队的 [iDP3](/papers/idp3/) 专门改用相机本体坐标系缓解该限制）。
2. **“色盲”几何表征无法处理颜色/纹理语义区分任务**：刻意丢弃 RGB 让外观泛化拉满，但也意味着当任务指令要求“把红杯子放左边、同形状蓝杯子放右边”或靠表面焦黄颜色判断煎烤状态时，纯 $(X, Y, Z)$ 点云在信息论意义上不可区分。
3. **消费级深度传感器对透明与高反光材质的物理盲区**：RealSense L515（LiDAR/ToF）与双目红外结构光相机面对透明玻璃杯、亮面金属餐具、黑色吸光塑料或距离镜头 $< 10\text{ cm}$ 的贴脸遮挡时，会出现大面积深度空洞与飞点噪声，直接污染 FPS 采样点集。
4. **单视角自遮挡与短视界局限**：单相机无法看到物体背光面及灵巧手掌心遮挡区；同时 $H = 4$ 的短动作窗口与无语言条件接口使其仅聚焦于单任务中短程灵巧技能，尚未具备跨任务开放语义指令规划能力。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 的第二个核心节点（第 3 节“感知维度升级”）。注意阅读站内另有一篇聚焦工程极简视角的姊妹卡片 [DP3](/papers/dp3/)，两者对应同一篇 RSS 2024 论文。
- **前后演化坐标**：
  - **直接前驱**：完整继承 [Diffusion Policy](/papers/diffusion-policy/) 的 1D CNN FiLM 去噪器与 DDIM 跳步闭环控制，仅替换前端感知表征；
  - **同代三维策略对照**：相比带多视角注意力与语言条件的 **3D Diffuser Actor**（及后续加速它的 [TUDP](/papers/time-unified-diffusion-policy/)），DP3 放弃多视角与语言语义，换取了高自由度灵巧手连续控制能力与 $6\text{--}15\times$ 的推理帧率优势；
  - **移动与人形扩展**：[iDP3](/papers/idp3/) 去掉外部标定相机与紧裁剪框，将自中心三维点云扩散推向全身人形移动操作。

### 原文与开源链接

- **arXiv**：[2403.03954](https://arxiv.org/abs/2403.03954)（RSS 2024）
- **项目主页与代码**：[3d-diffusion-policy.github.io](https://3d-diffusion-policy.github.io) · [github.com/YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy)

```bibtex
@inproceedings{ze2024dp3,
  title     = {3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations},
  author    = {Ze, Yanjie and Zhang, Gu and Zhang, Kangning and Hu, Chenyuan and Wang, Muhan and Xu, Huazhe},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```
