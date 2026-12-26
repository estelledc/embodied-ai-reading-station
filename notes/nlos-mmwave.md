---
title: "mmNorm: Non-Line-of-Sight 3D Object Reconstruction via mmWave Surface Normal Estimation"
slug: nlos-mmwave
difficulty: ⭐⭐⭐⭐
status: deep-read
task: required
来源: papers/nlos-mmwave/paper.md
venue: MobiSys 2025
authors: "Dodds, Boroushaki, Zhou, Adib (MIT)"
generated_at: 2026-06-25
era: frontier
num: 10
topic: rf
year: 2023
---

# mmNorm：基于毫米波表面法向场反演的非视距三维物体精确重建

## 一句话总结（TL;DR）

**mmNorm**（ACM MobiSys 2025）打破了商用 $77\text{ GHz}$ 毫米波雷达受限于 $4\text{ GHz}$ 法规带宽导致传统反向投影成像距离分辨率卡死在 $\sim 4\text{ cm}$ 的物理瓶颈：不依赖任何黑盒神经网络脑补，直接利用毫米波在物体表面的**镜面反射几何约束**，通过**相干复投影滤波估计三维表面法向量场 $\to$ 相对有向距离场（RSDF）离散线积分反演等值曲面族 $\to$ 前向电磁反射仿真寻优**，在机械臂带动单颗商用雷达隔着封口纸箱/遮挡扫描 60+ 件 YCB 日常物体的 $110+$ 组实测中，将三维重建 **F-Score 从最优基线的 $78\\%$ 大幅推高至 $96\\%$**。

---

## 场景与核心痛点

在仓储拆零拣选与家庭整理任务中，机器人经常需要定位并抓取被装在闭合瓦楞纸箱内、藏在布帘后方或压在杂物堆底下的日常工具与器皿（**非视距 Non-Line-of-Sight, NLOS**）。光学 RGB-D 相机与激光雷达无法穿透不透明纸箱；商用 $77\text{ GHz}$ 毫米波雷达虽能低损耗穿透纸板、织物与薄塑料，但把传统雷达三维成像（如近场反向投影 Backprojection 或距离迁移算法 RMA）直接用于机械臂抓取时，重建出的三维点云会**严重膨胀变形至真实物体体积的两倍左右**，连马克杯的杯把在哪都分不清。

这道精度天花板来自无线电频谱法规对带宽的硬约束：商用 $77 \sim 81\text{ GHz}$ 毫米波雷达的最大可用扫频带宽 $B \le 4\text{ GHz}$，因此 FMCW 物理距离分辨率上限被锁死在：

$$\Delta R = \frac{c}{2 B} = \frac{3 \times 10^8\text{ m/s}}{2 \times 4 \times 10^9\text{ Hz}} = 3.75\text{ cm} \approx 4\text{ cm}$$

传统方法对反向投影后的三维体素功率直接卡阈值提取占据点云，导致所有真实薄表面在深度方向上都被涂抹成约 $4\text{ cm}$ 厚的模糊肥壳——足够检测几米宽的汽车，却远达不到夹爪捏取工具手柄所需的**亚厘米级几何精度**。

---

## 方法拆解

mmNorm 的核心物理洞察在于：根据电磁散射瑞利粗糙度判据，当表面起伏高度 $\Delta h < \frac{\lambda}{8 \cos\theta_i}$ 时电磁波发生镜面反射；在 $77\text{ GHz}$（$\lambda \approx 3.89\text{ mm}$）下阈值 $\frac{\lambda}{8} \approx 0.49\text{ mm}$，因此绝大多数日常物体表面对毫米波而言都是**光滑镜面**——**空间某点处的表面法向量必然精确指向合成孔径中接收到该点最强镜面回波的雷达位置**！

围绕这一纯物理逆问题，mmNorm 构建了三步确定性几何反演流水线（核对原文 Section 2–4，Eq. 1–11）：

```
UR5e 机械臂携带 TI IWR1443Boost 扫过被遮挡物体上方二维合成孔径 {p_j ∈ R^3}_{j=1}^A
   │ 采集宽带 FMCW 基带复信号 h_j(t)
   ▼
[步骤 1: 相干复投影滤波估计法向场 (§2.2)]
   对体素 v_i 构造指向各雷达点的候选单位向量 u_{i,j} ──► 计算单站点双程相位补偿复响应 I_j(v_i) 在全孔径相干和 S(v_i) 上的复平面投影权重 w_{i,j} ──► 加权矢量和得单位法向场 n̂_i
   ▼
[步骤 2: 连通区分割与 RSDF 离散线积分反演 (§3.2)]
   高功率连通区拆分多曲率组件 (如杯筒 vs 杯把) ──► 选锚点 v_0 置 0，沿体素路径累加梯度内积 f^R(v_i) = Σ (n̂_k · d_k) ──► 将未知曲面降维为单标量等值面偏置 C_n
   ▼
[步骤 3: 前向电磁反射仿真寻优 (§4)]
   对候选偏置 C 提取零水平集曲面 ──► 镜面射线追踪模拟自由空间路径损耗回波 ĥ_j(t, C) ──► 匹配实测回波锁定最优精确三维表面
```

### 1. 相干复投影滤波与三维表面法向量场投票（Section 2.2，Eq. 1–6）

对于待重建三维网格内的任意体素 $\mathbf{v} _ i \in \mathbb{R}^3$ 与合成孔径上的第 $j$ 个雷达坐标 $\mathbf{p} _ j \in \mathbb{R}^3$（$j = 1, \dots, A$），首先构造由体素指向该雷达天线的候选单位法向量：

$$\mathbf{u} _ {i, j} = \frac{\mathbf{p} _ j - \mathbf{v} _ i}{\lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2}$$

![mmWave 表面法向估计三步几何机制：(a) 构造指向合成孔径各采样点的候选法向；(b) 由相干复投影滤波赋权投票；(c) 矢量加权求和收敛至真实曲面法向（远离法向的振荡分量正负相消）](../papers/nlos-mmwave/images/img_014.jpg)

怎么知道哪个雷达位置 $\mathbf{p} _ j$ 真正收到了来自 $\mathbf{v} _ i$ 的同相镜面反射？对第 $j$ 个雷达点在单个 FMCW Chirp 内的 $T$ 个时间采样点（瞬时波长 $\lambda_t$，复基带接收信号 $h_j(t)$），按双程传播距离 $2\lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2$ 做宽带匹配相关得到单站点复体素值 $I_j(\mathbf{v} _ i)$，并累加全孔径复响应 $S(\mathbf{v} _ i)$：

$$I_j(\mathbf{v} _ i) = \sum _ {t=1}^{T} h_j(t) \exp\left(j 2\pi \frac{2 \lVert \mathbf{p} _ j - \mathbf{v} _ i \rVert_2}{\lambda_t}\right), \quad S(\mathbf{v} _ i) = \sum _ {j=1}^{A} I_j(\mathbf{v} _ i)$$

![相干复投影滤波流程：在 I/Q 复平面上计算单雷达点复向量向全孔径总和复向量的标量投影，剥离非镜面方向噪声](../papers/nlos-mmwave/images/img_015.jpg)

在 I/Q 复平面上，正好位于真实法线方向的雷达点回波与总和向量 $S(\mathbf{v} _ i)$ 同相，投影幅值极大；偏离法线方向的雷达点相位随位置快速旋转。mmNorm 取 $I_j(\mathbf{v} _ i)$ 在 $S(\mathbf{v} _ i)$ 方向上的**有符号标量投影**作为投票权重 $w _ {i, j}$，合成归一化表面法向量估计 $\hat{\mathbf{n}} _ i$：

$$w _ {i, j} = \frac{\operatorname{Re}\lbrace I_j(\mathbf{v} _ i) \rbrace \operatorname{Re}\lbrace S(\mathbf{v} _ i) \rbrace + \operatorname{Im}\lbrace I_j(\mathbf{v} _ i) \rbrace \operatorname{Im}\lbrace S(\mathbf{v} _ i) \rbrace}{|S(\mathbf{v} _ i)|}, \quad \hat{\mathbf{n}} _ i = \frac{\sum _ {j=1}^{A} w _ {i, j} \mathbf{u} _ {i, j}}{\left\lVert \sum _ {j=1}^{A} w _ {i, j} \mathbf{u} _ {i, j} \right\rVert_2}$$

该设计兼具两项鲁棒性质：① 远离真实法向的旁瓣区权重 $w _ {i,j}$ 正负交替振荡，空间矢量求和时自动抵消；② 对带方向性漫散射（围绕镜面角对称展宽）的木质/石膏表面，法向两侧对称雷达点的加权向量相加仍精确指向中心法线，且逐体素在孔径维度内部做相对比较，天然对物体不同部位材质反射率不均匀免疫。

### 2. 连通分量拆分与相对有向距离场（RSDF）积分反演（Section 3，Eq. 7–9）

由微分几何可知，有向距离场（SDF）$f(\mathbf{v})$ 的空间梯度等于表面单位法向 $\nabla f(\mathbf{v}) = \mathbf{n}(\mathbf{v})$。然而直接对法向量场求反演面临**无穷多平行等值面歧义**：相差任意常数平移的一簇“洋葱皮”曲面全都与同一组法向量处处垂直。

![表面积分常数歧义：同一三维法向量场（绿箭头）同时垂直于真实黑色表面以及红、紫等多层平行偏移伪表面](../papers/nlos-mmwave/images/img_019.jpg)

同时，复杂物体（如带细把手的马克杯或锅铲）常存在部分过渡曲面的法向偏出上方扫描孔径之外，造成局部法向场断联。mmNorm 先对粗毫米波能量图做二值阈值连通域分割，把不连续的高反射区拆成独立的曲面组件（原文 Section 3.2.1）；在每个连通组件内部选起始参考体素 $\mathbf{v} _ 0$ 置零 $f^R(\mathbf{v} _ 0) = 0$，沿连接 $\mathbf{v} _ 0$ 到任意体素 $\mathbf{v} _ i$ 的体素路径 $P$（步进向量 $\mathbf{d} _ k = \mathbf{v} _ k - \mathbf{v} _ {k-1}$，用动态规划求解）执行离散路径线积分，得到**相对有向距离场（Relative SDF, RSDF）**：

$$f^R(\mathbf{v} _ i) = \sum _ {k \in P} \left( \hat{\mathbf{n}} _ k \cdot \mathbf{d} _ k \right) + f^R(\mathbf{v} _ 0), \quad f(\mathbf{v} _ i) = f^R(\mathbf{v} _ i) - C$$

![横放马克杯真机 NLOS 分段反演示意：先按高回波功率拆出杯筒与杯把两个独立连通区，各自线积分构建平滑 RSDF 等值面族](../papers/nlos-mmwave/images/img_017.jpg)

这一步把原本要在三维体素空间搜索整张未知曲面的病态高维问题，精确压缩为**每个连通组件只需确定唯一一个标量偏移常数 $C_n$**！

### 3. 结构等值面前向电磁优化（Section 4，Eq. 11）

为选出真实表面对应的偏移常数向量 $\mathbf{C} = (C_1, \dots, C_M)$，系统对每组候选等值面 $\lbrace \mathbf{v} : f_n^R(\mathbf{v}) = C_n \rbrace$ 用标准射线追踪找出面向第 $j$ 个雷达点的镜面反射点集合 $R_n(C_n)$（对应双程距离 $d_r(C_n)$），按自由空间电磁路径损耗公式正向合成预测基带回波：

$$\hat{h} _ j(t, \mathbf{C}) = \sum _ {n=1}^{M} \sum _ {r \in R_n(C_n)} \frac{1}{d_r(C_n)} \exp\left(-j 2\pi \frac{d_r(C_n)}{\lambda_t}\right)$$

最小化全孔径所有采样点的模拟回波 $\hat{h} _ j(t, \mathbf{C})$ 与真实雷达测量回波 $h_j(t)$ 之间的代价残差，即唯一锁定真实物体的三维表面（以同机无遮挡视距下采集的 RGB-D 点云作为评测真值基准）。

---

## 关键实验与消融

作者将单颗商用 **TI IWR1443Boost**（$77 \sim 81\text{ GHz}$）固定在 **UR5e 6-DoF 机械臂**末端，在目标上方移动扫描构建二维平面合成孔径，跨越 **60 余件 YCB 标准机器人操作物体**（覆盖金属、塑料、木材、陶瓷等多种材质及多材质拼接工具）开展了 **110+ 组**视距（LOS）与非视距（NLOS，隔着封口纸箱、织物遮挡）真机实验：

![在 60+ 件 YCB 日常物体上的三维重建 F-Score 分布对比：mmNorm 整体达 96%，大幅超越最优毫米波反向投影基线（78%）](../papers/nlos-mmwave/images/img_051.jpg)

| 评测指标 | 最优传统毫米波反向投影基线 | **mmNorm（本文）** | 物理与机械臂操作意义 |
|---------|--------------------------|-------------------|-------------------|
| **整体三维重建精度（3D F-Score $\uparrow$）** | $78\\%$ | **$96\\%$** | 直接跨过机械臂盲抓对杯柄、凹槽、工具握持点几何规划的可用门槛 |
| **相对尺寸位移误差 $< 5\\%$ 的高精度点占比 $\uparrow$** | $44\\%$ | **$85\\%$** | 成功剥离 $4\text{ GHz}$ 带宽固有的 $\sim 4\text{ cm}$ 深度模糊肥壳，曲面紧贴真值 |
| **训练数据依赖度** | 零训练（纯信号处理） | **零神经网络训练（纯几何物理反演）** | 对未见新类别物体无任何训练集分布外（OOD）泛化退化风险 |

---

## 失效边界与工程代价

![mmNorm 三类物理几何失效边界示意：深凹空腔多次内反射、表面法向完全偏出上方扫描孔径张角、以及超锐利折角处的法向跳变](../papers/nlos-mmwave/images/img_011.jpg)

1. **孔径法向可见锥硬边界（Aperture Normal Cone Limit）**：由镜面反射定律决定，只有**表面法向量指向二维合成孔径扫描平面张角内部**的曲面区域才能把能量弹回雷达。竖直陡峭侧壁或物体底面的法向完全偏出上方孔径，雷达收不到任何一次反射回波，无法凭空恢复（若需完整 $360^\circ$ 闭合网格，需机械臂环绕侧面补扫或级联 [3DShape2VecSet](/papers/3dshape2vecset/) / [Wave-Former](/papers/wave-former/) 等学习型三维形状补全先验）。
2. **深凹空腔多径干扰与锐棱过渡平滑**：碗杯深内腔会发生二次/三次腔内弹跳多径，破坏单次镜面反射假设；两平面正交相接的极锐利棱边处法向不连续，离散线积分会产生轻微圆角过渡。
3. **机械臂孔径扫描耗时与遮挡材质限制**：依赖机械臂在空间物理移动采集数百个孔径网格点，单次扫描耗时数秒至十余秒，仅适用于**静态隐蔽物体**重建；且毫米波无法穿透金属箱体、厚混凝土承重墙或高含水量介质。

---

## 技术谱系与导读关联

- **非视距三维感知双路线对照**：mmNorm 代表**纯电磁几何精确反演路线**（零训练泛化强，但只重建法向可见面）；而 [3DRIMR](/papers/3drimr/) 与 [Wave-Former](/papers/wave-former/) 代表**深度学习三维补全路线**（能靠形状先验脑补背面闭合物体，但受限于训练类别分布）。
- **具身导读连接**：FMCW 带宽分辨率推导、瑞利镜面粗糙度判据详见 [Ch19: 射频感知](../guide/ch19-rf-perception.md)；重建出的有向距离场（SDF）可直接对接 [Ch18: 多模态生态](../guide/ch18-multimodal.md) 中的三维抓取规划器。

---

## 原文信息

- **标题**：Non-Line-of-Sight 3D Object Reconstruction via mmWave Surface Normal Estimation (mmNorm)
- **作者**：Laura Dodds, Tara Boroushaki, Kaichen Zhou, Fadel Adib（MIT Signal Kinetics Group & Cartesian Systems）
- **发表会议**：ACM MobiSys 2025（23rd Annual International Conference on Mobile Systems, Applications and Services）
- **DOI / 开源代码**：`https://doi.org/10.1145/3711875.3729138` | `https://github.com/signalkinetics/mmNorm`
