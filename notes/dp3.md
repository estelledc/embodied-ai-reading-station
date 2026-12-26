---
title: "3D Diffusion Policy (DP3)"
slug: dp3
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2403.03954"
venue: RSS
year: 2024
era: classic
num: 110
generated_at: 2026-07-01
---

# 3D Diffusion Policy (DP3)：面向少样本泛化与高维灵巧控制的极简三维扩散策略

## 一句话总结（TL;DR）

**3D Diffusion Policy（DP3）**（Ze et al., RSS 2024）直击二维视觉运动策略“高数据消耗与空间/外观泛化脆弱”的病根：在原封不动保留 [Diffusion Policy](/papers/diffusion-policy/) 条件一维时序卷积去噪器与滚动时域控制框架的前提下，将前端视觉感知替换为**单视角低分辨率（$84 \times 84$）深度图反投影、工作区包围盒裁剪、最远点采样（FPS）后的稀疏无色三维点云（$512\text{--}1024$ 点），并由一个不足 $6$ 万参数的三层 LayerNorm MLP + 全局最大池化编码为 $64$ 维紧凑三维几何向量**。仅凭每任务 **10–40 条专家示范**，DP3 在横跨 7 大基准的 72 项仿真操作任务上取得 **74.4%** 平均成功率（超越 2D Diffusion Policy 的 **59.8%**，相对提升 **24.2%**），在 4 项 22 自由度灵巧手/机械臂真机任务上达到 **85.0%** 成功率与 **0%** 急停违规率，且保持 **12.7–25.3 FPS** 实时推理速度。

---

## 场景与核心痛点

在多指灵巧手操作可变形物体（如 22 自由度 Allegro 灵巧手卷面皮、捏饺子褶、握电钻触碰目标）或跨桌面三维空间泛化抓取时，既有视觉模仿学习路线卡在三重矛盾上：

1. **二维 RGB 投影丢失三维深度度量，逼迫策略吞噬上百条示范死记像素**：2D [Diffusion Policy](/papers/diffusion-policy/) 依赖 ResNet 从平面像素隐式反推三维距离，真机单个任务常需采集 $100\text{--}200$ 条遥操轨迹；且小样本下高容量 2D 卷积极易走“颜色与背景纹理捷径”——训练时抓红色杯子百发百中，测试时换成同尺寸蓝色杯子或稍微挪动相机俯仰角，成功率即刻崩盘。
2. **关键帧体素/多视角 3D 策略（PerAct、RVT、3D Diffuser Actor）推理过慢且无法执行密集连续接触控制**：主流语言条件三维策略将多路 RGB-D 离散化为三维体素网格或稠密注意力词元，仅预测稀疏末端关键帧位姿（Keyframe）后交由运动规划器连线。一方面，体素立方复杂度拖累帧率（PerAct 仅 **$2.23\text{ FPS}$**，3D Diffuser Actor 仅 **$1.67\text{ FPS}$**）；另一方面，关键帧插值只能处理 7-DoF 刚体抓放，根本无法表达 $22\text{--}52$ 自由度灵巧手指尖连续高频揉捏动作。
3. **现成大型点云骨干（PointNet++ / PointNeXt / Point Transformer）移植到控制任务时集体失效**：直接把三维物体分类领域的预训练大骨干接在扩散策略前端，在小样本轨迹上不仅不会涨点，反而会因内部空间中心化变换抹除机械臂最需要的绝对工作区坐标而暴跌至个位数成功率。

---

## 方法拆解

### 1. 感知-决策全链路张量变换与滚动时域执行

DP3 严格践行“**前端极简三维几何做减法、后端条件扩散保多峰**”的设计，以回看观测窗口 $N _ {\text{obs}} = 2$、动作预测窗口 $H = 4$（或仿真 $H = 16$）、执行步长 $N _ {\text{act}} = 3$ 为例：

```text
单台固定深度相机低分深度图 D_t: [84, 84]  (刻意丢弃 RGB 三通道! 彻底斩断颜色与光照过拟合路径)
  │  相机内参 K 与基座外参 [R|t] 针孔反投影 (~1 ms)
  ▼
原始基座系点集 P_raw: [N_raw <= 7056, 3]
  │  ① 轴对齐三维工作区包围盒 B 裁剪剔除桌面/地面/墙壁背景 (~5 ms, 最关键去噪步!)
  │  ② 最远点采样 (FPS) 均匀抽取几何骨架点，保留细小把手与边缘
  ▼
稀疏无色点云 P_t: [N = 512 或 1024, 3]  (仅含基座系绝对坐标 X, Y, Z)
  │  DP3 极简点云编码器 (~5.9 万参数，无 T-Net、无局部质心减法、全用 LayerNorm 替代 BatchNorm):
  │    逐点共享 3 层 MLP: Linear(3→64)+LN+ReLU → Linear(64→128)+LN+ReLU → Linear(128→256)+LN+ReLU
  │    跨点对称聚合: max_{i=1..N} [N, 256] → [256] → Linear(256→64)+LN
  ▼
紧凑三维几何特征 v_t: [64] ────────────────────────────┐
本体关节状态 q_t: [D_q] ──► MLP(D_q→64→64) ──► s_t: [64] ┴─► 拼接最近 2 帧条件 c_t: [2, 128]
                                                               │  FiLM 逐层调制 1D 时序卷积条件 UNet
                                                               ▼  DDIM 快速采样器 (训练 100 步 → 推理 10 步, ~70 ms)
直接预测干净样本动作块 Â_t^0: [H, D_a] (Allegro 真机 D_a=22, Shadow 仿真 D_a=52) ──► 执行前 N_act 步后闭环重规划 (12.7~25.3 FPS)
```

### 2. 核心数学公式：绝对坐标保留编码与高维干净样本预测（Sample Prediction）

**（1）深度反投影、FPS 下采样与置换不变绝对坐标编码**

给定深度图像素 $(u, v)$ 的深度读数 $d(u, v)$、内参 $(f _ {x}, f _ {y}, c _ {x}, c _ {y})$ 及相机至机器人基座外参 $(\mathbf{R}, \mathbf{t}) \in SE(3)$，反投影并经三维工作区盒子 $\mathcal{B} = [X _ {\min}, X _ {\max}] \times [Y _ {\min}, Y _ {\max}] \times [Z _ {\min}, Z _ {\max}]$ 过滤后的有效点集为：

$$\mathcal{P} _ {\text{crop}} = \left\lbrace \mathbf{R} \left[ \frac{(u - c _ {x}) d(u, v)}{f _ {x}}, \; \frac{(v - c _ {y}) d(u, v)}{f _ {y}}, \; d(u, v) \right]^{\top} + \mathbf{t} \;\middle|\; d(u, v) > 0 \right\rbrace \cap \mathcal{B}$$

经 FPS 迭代贪心选取距离已选子集 $\mathcal{S} _ {m}$ 最远的点 $\mathbf{p} _ {m+1} = \arg\max _ {\mathbf{p} \in \mathcal{P} _ {\text{crop}}} \min _ {\mathbf{q} \in \mathcal{S} _ {m}} \lVert \mathbf{p} - \mathbf{q} \rVert _ {2}$ 得到无序点云 $\mathbf{P} _ {t} = \lbrace \mathbf{p} _ {1}, \dots, \mathbf{p} _ {N} \rbrace$。DP3 编码器对其执行逐点带 LayerNorm 的非线性变换 $h _ {\phi}: \mathbb{R}^{3} \to \mathbb{R}^{256}$ 与对称最大池化投影 $g _ {\psi}: \mathbb{R}^{256} \to \mathbb{R}^{64}$：

$$\mathbf{v} _ {t} = g _ {\psi}\left( \max _ {i \in \lbrace 1, \dots, N \rbrace} h _ {\phi}(\mathbf{p} _ {i}) \right) \in \mathbb{R}^{64}$$

对任意点序排列置换 $\pi$，$\max _ {i} h _ {\phi}(\mathbf{p} _ {\pi(i)}) \equiv \max _ {i} h _ {\phi}(\mathbf{p} _ {i})$ 严格满足置换不变性；同时因为**绝不减去点云质心 $\bar{\mathbf{p}}$ 也绝不乘 T-Net 旋转对齐矩阵**，$\mathbf{v} _ {t}$ 完整保留了目标物体相对于机械臂基座的真实米制度量坐标。

**（2）面向高维灵巧动作流形的干净样本预测损失與 DDIM 10 步去噪**

设余弦/平方线性噪声调度累积系数为 $\bar{\alpha} _ {k}$（训练总扩散步 $K _ {\text{train}} = 100$），向真值动作序列 $\mathbf{A} _ {t}^{0} \in \mathbb{R}^{H \times D _ {a}}$ 注入高斯白噪声得 $\mathbf{A} _ {t}^{k} = \sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}$。不同于常规 2D 扩散预测各维独立白噪声 $\boldsymbol{\epsilon}$，DP3 训练网络 $\mathbf{f} _ {\theta}$ **直接回归干净动作样本 $\mathbf{A} _ {t}^{0}$**（原文 Section III-C）：

$$\mathcal{L} _ {\text{DP3}}(\theta, \phi, \psi) = \mathbb{E} _ {k \sim \mathcal{U}\lbrace 1, \dots, 100 \rbrace, \, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \Big\lVert \mathbf{A} _ {t}^{0} - \mathbf{f} _ {\theta}\big(\mathbf{A} _ {t}^{k}, \, k, \, \mathbf{c} _ {t}\big) \Big\rVert _ {2}^{2}$$

推理期抽取步长间隔为 $10$ 的子序列 $\lbrace \tau _ {10}, \tau _ {9}, \dots, \tau _ {1} \rbrace$，执行确定性 DDIM 反向更新（$\eta = 0$）：

$$\hat{\mathbf{A}} _ {t}^{0} = \mathbf{f} _ {\theta}\big(\mathbf{A} _ {t}^{(\tau _ {m})}, \tau _ {m}, \mathbf{c} _ {t}\big), \qquad \mathbf{A} _ {t}^{(\tau _ {m-1})} = \sqrt{\bar{\alpha} _ {\tau _ {m-1}}}\, \hat{\mathbf{A}} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {\tau _ {m-1}}} \cdot \frac{\mathbf{A} _ {t}^{(\tau _ {m})} - \sqrt{\bar{\alpha} _ {\tau _ {m}}}\, \hat{\mathbf{A}} _ {t}^{0}}{\sqrt{1 - \bar{\alpha} _ {\tau _ {m}}}}$$

在 $22\text{--}52$ 维多指关节空间中，真实动作位于强耦合低维运动学流形上，直接预测低维平滑结构样本 $\mathbf{A} _ {t}^{0}$ 比预测全空间发散的高维白噪声 $\boldsymbol{\epsilon}$ 梯度方差小得多，使收敛轮数从 $3000$ 轮压缩至约 $500$ 轮且成功率高出 **+11.3 个百分点**。

### 3. 最小手算算例：三维透视消歧几何验证与 5.9 万参数清点

1. **为什么 2D 像素必然混淆尺度与距离，而 $84 \times 84$ 点云一眼消歧**：
   - 设 $84 \times 84$ 深度相机等效焦距 $f _ {x} = f _ {y} = 80\text{ px}$。桌面上情形 A 放置一个宽 $W _ {A} = 4.0\text{ cm}$、距镜头 $Z _ {A} = 0.40\text{ m}$ 的小杯；情形 B 放置一个宽 $W _ {B} = 8.0\text{ cm}$、距镜头 $Z _ {B} = 0.80\text{ m}$ 的大杯。
   - 在二维 RGB 图像上，两者投影像素宽度同为 $\Delta u = f _ {x} \cdot W / Z = 80 \times 0.04 / 0.40 = 80 \times 0.08 / 0.80 = \mathbf{8.0\text{ px}}$——单目 2D CNN 从单帧局部轮廓极易把 $0.80\text{ m}$ 处的大杯误判为 $0.40\text{ m}$ 处提前闭合夹爪抓空！
   - 反投影为点云后，情形 A 点集的 $Z$ 均值直接读出 $0.40\text{ m}$、横向跨度 $X _ {\max} - X _ {\min} = 0.040\text{ m}$；情形 B 直接读出 $Z = 0.80\text{ m}$、跨度 $0.080\text{ m}$。且在 $Z = 0.60\text{ m}$ 典型工作距离下，$84 \times 84$ 相邻像素横向间距仅 $\Delta X = 1 \times 0.60 / 80 = \mathbf{7.5\text{ mm}}$，足以刻画饺子皮与电钻握把几何。
2. **DP3 点云编码器精确参数账本**：
   - 四层线性权重与偏置：$(3 \times 64 + 64) + (64 \times 128 + 128) + (128 \times 256 + 256) + (256 \times 64 + 64) = 256 + 8320 + 33024 + 16448 = 58,048$；
   - 四层 LayerNorm 仿射参数：$2 \times (64 + 128 + 256 + 64) = 1,024$；
   - 合计仅 **$59,072$ 个参数**（约为 ResNet-18 一千一百多万参数的 **$1 / 190$**），10 条轨迹微调绝不发生视觉层过拟合。

---

## 关键实验与消融

### 1. 7 大仿真基准共 72 项任务全景对比（核对自原文 Table I，多数任务仅 10 条示范，单位：%）

| 评测域（子任务数量与核心挑战） | **DP3（本文，稀疏点云）** | 2D [Diffusion Policy](/papers/diffusion-policy/)（RGB） | 绝对增益 |
| :--- | :---: | :---: | :---: |
| **Adroit (3)**：24-DoF 灵巧手砸钉子、开门、转笔 | **68.3%** | 31.7% | **+36.6%** |
| **Bi-DexHands (6)**：双 24-DoF Shadow 灵巧手拧瓶盖、用剪刀（最高 52 维动作） | **70.2%** | 61.3% | +8.9% |
| **DexArt (4)**：灵巧手操作未见铰接物体（水龙头、马桶盖、笔记本电脑） | **68.5%** | 49.0% | **+19.5%** |
| **DexDeform (6)**：双臂/多指塑性变形体捏塑 | 87.8% | **90.5%** | -2.7% |
| **DexMV (2)** & **HORA (1)**：灵巧抓取移物与掌内旋转重定向 | **99.5%** / **71.0%** | 95.0% / 49.0% | +4.5% / **+22.0%** |
| **[Meta-World](/papers/meta-world/) Easy (28) / Medium (11)** | **90.9%** / **61.6%** | 83.6% / 31.1% | +7.3% / **+30.5%** |
| **[Meta-World](/papers/meta-world/) Hard (6) / Very Hard (5)** | **31.7%** / **49.0%** | 9.0% / 26.6% | **+22.7%** / **+22.4%** |
| **全部 72 项仿真任务总平均（均值 ± 标准差）** | **74.4% ± 29.9%** | **59.8% ± 35.9%** | **+14.6%（相对 +24.2%）** |

### 2. 控制变量铁证：“换 3D 眼睛” vs “扩散决策器 + 极简编码细节”（核对自原文 Table II–VII）

| 控制实验组 | 对比方法 / 消融项 | 成功率指标 | 核心结论 |
| :--- | :--- | :---: | :--- |
| **同编码器跨策略**（Table II，10 任务均值） | **DP3** vs 2D DP vs `BCRNN` / `BCRNN+3D` vs `[IBC](/papers/ibc/)` / `IBC+3D` | **74.4%** vs 44.0% vs 9.8% / **14.5%** vs 5.0% / **10.4%** | 给 BCRNN/IBC 换上同款 DP3 点云编码器虽有提升，但远不及扩散骨干合力 |
| **5 示范三维空间外推**（MetaWorld Reach，1000 点测试） | **DP3** vs 2D DP vs [IBC](/papers/ibc/) vs BC-RNN | **415 / 1000** vs 327 vs 285 vs 0 | 仅 5 个目标点，DP3 泛化至三维体空间，2D 策略仅覆盖二维切片 |
| **点云骨干拆解**（Table V & VI，6 高难任务均值） | **DP3 MLP** vs 原版 PointNet vs **去 T-Net+换 LN 的 PointNet** vs PointNet++ | **78.3%** vs 15.7% vs **72.3%** vs 2.2% | 剥离破坏绝对坐标的 T-Net 与小批次失稳的 BN 后，PointNet 暴涨 56.6 个点 |
| **关键工程开关**（Table IV & VII，6 任务均值） | 标准 DP3 (**78.3%**) vs 2D RGB-D (**34.7%**) vs **不裁剪背景 (45.3%)** vs **加颜色 (72.0%)** vs **预测噪声 $\boldsymbol{\epsilon}$ (67.0%)** | 见左列括号 | RGB-D 直接喂 2D CNN 甚至不如纯 RGB (40.7%)；**三维裁剪（+33.0%）是第一生命线** |

### 3. 4 项真机灵巧/操作评测与四维零样本泛化（核对自原文 Table VIII–XIV，每任务 40 条示范）

在 RealSense L515 单深度相机 + Allegro 22-DoF 灵巧手（**Roll-Up 卷橡皮泥 90%**、**Dumpling 包饺子 70%**、**Drill 握电钻 80%**）及 Franka 夹爪（**Pour 倒肉松 100%**）共 4 项真机任务上，DP3 平均成功率达 **85.0%**（2D RGB DP 仅 **35.0%** 且急停违规率高达 **32.5%**，DP3 全程**安全违规率为 0%**）。在额外四维分布外测试中（未见空间位置 **4/5**、换 5 种颜色 **5/5**、换 5 类日常实例 **5/5**、小幅移动视角 **3/3**），DP3 近乎全通，而加了颜色的 `DP3 w/ Color` 与 2D DP 在杂乱换色抓取中双双跌至接近 **0%**。

---

## 失效边界与工程代价

1. **强绑定相机外参标定与固定工作区裁剪盒 $\mathcal{B}$**：去掉三维裁剪成功率直掉 33 个百分点。这意味着相机相对机器人基座的 $[\mathbf{R} \mid \mathbf{t}]$ 必须预先精确标定且工作台包围盒手工划定；一旦用于无外部标定的移动底盘或人形机器人全身操作，固定基座裁剪框即刻失效（同团队后续通过 [iDP3](/papers/idp3/) 改用自中心相机系缓解）。
2. **“色盲”几何无法执行语义颜色/表面纹理判别任务**：丢弃 RGB 换取了极强的外观不变性，但面对“按指令拿红色药瓶而非同尺寸白色药瓶”或“看牛排表面焦化程度翻面”等依赖光学纹理的任务，纯三维坐标 $(X, Y, Z)$ 在物理信息上不可区分。
3. **消费级红外/激光深度相机在透明与高反光物体上的物理致盲**：面对透明玻璃器皿、亮面不锈钢叉勺或吸光黑绒表面，结构光与 LiDAR 深度图会产生大面积空洞和飞点伪影，直接破坏 FPS 点云拓扑。
4. **单视角背面遮挡与缺乏开放语言指令接口**：单相机看不到物体背面及灵巧手掌心自遮挡区域；同时 DP3 本身是单任务几何策略，不含语言编码器或跨任务语义规划能力。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇对应 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 第 2 节核心模型（注：站内扩散专题下另设姊妹卡片 [3D Diffusion Policy](/papers/3d-diffusion-policy/)，可与本篇在 VLA 谱系下的定位对照阅读）。
- **在 VLA 与三维具身策略谱系中的坐标**：
  - **上承二维扩散与灵巧模仿**：直接升级 [Diffusion Policy](/papers/diffusion-policy/) 的视觉前端，并与 [DexMV](/papers/dexmv/)、[DexCap](/papers/dexcap/) 共同构成少样本高自由度灵巧操作基线；
  - **横向对照三维 VLA**：DP3 证明了**不引入体素网格也能用极简点云实现毫秒级三维空间接地**。将这种显式三维几何位置编码与大视觉语言模型结合，正是同期及后续三维/空间 VLA——如基于点云世界模型的 [3D-VLA](/papers/3d-vla/) 与注入自中心三维位置编码的 [SpatialVLA](/papers/spatialvla/)——突破纯 2D VLA 深度盲区的核心演进方向。

---

## 原文信息

- **arXiv**：[2403.03954](https://arxiv.org/abs/2403.03954)（RSS 2024）
- **项目主页与开源代码**：[3d-diffusion-policy.github.io](https://3d-diffusion-policy.github.io) · [github.com/YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy)

```bibtex
@inproceedings{ze2024dp3,
  title     = {3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations},
  author    = {Ze, Yanjie and Zhang, Gu and Zhang, Kangning and Hu, Chenyuan and Wang, Muhan and Xu, Huazhe},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2024}
}
```
