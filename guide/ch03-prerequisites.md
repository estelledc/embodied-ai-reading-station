# Ch03: 数学与系统前置底盘——刚体变换、相机投影、损失函数与马尔可夫决策

> Part 1: 导读总纲与数学底盘
> 前置章节：[Ch02: 阅读路线图——按技术问题定制的三条选读路径](ch02-reading-paths.md)
> 后续章节：[Ch04: 11 个主题全景图——具身智能全栈分层与数据流](ch04-landscape.md)

---

## 1. 为什么先打通这四块数学底盘？

读具身智能论文或复现开源代码时，真正卡住读者的往往不是复杂的网络名字，而是横跨**机器人几何、计算机视觉、生成式建模与强化学习**的四套基础语言：

1. **三维刚体变换 $SO(3)$ 与 $SE(3)$**：论文说输出 7 维动作 $[\Delta x, \Delta y, \Delta z, \Delta \phi, \Delta \theta, \Delta \psi, g]$，不理解旋转矩阵、欧拉角万向节死锁、四元数双倍覆盖和齐次变换矩阵，就分不清动作是在基座坐标系还是夹爪坐标系下执行；
2. **针孔相机内外参投影**：不理解内参矩阵 $\mathbf{K}$ 和外参矩阵 $\mathbf{T} _{cw}$，就看不懂 RGB-D 图像怎样反投影成 3D 点云（[3D Diffusion Policy](/papers/3d-diffusion-policy/)），也看不懂 [MLA](/papers/mla/) 怎样用纯几何投影对齐图像 patch 与三维点；
3. **四类核心策略损失函数**：不亲手算一遍交叉熵（Cross-Entropy）、均方误差/平均绝对误差（MSE/L1）、扩散去噪损失（DDPM）与条件流匹配（Flow Matching），就无法从根上理解为什么传统行为克隆会“左右取平均撞墙”，以及 [RT-2](/papers/rt-2/)、[Diffusion Policy](/papers/diffusion-policy/)、[π0](/papers/pi0/) 各自用什么数学机制绕开了这个坑；
4. **马尔可夫决策过程（MDP）与 Transformer 张量流**：不理清折扣回报 $G_t$ 与价值函数 $V^\pi(s), Q^\pi(s,a)$，就看不懂 [SayCan](/papers/saycan/) 的物理可行性分数从哪来，以及 [Ch15](ch15-world-models.md)–[Ch16](ch16-rl-basics.md) 的策略优化目标在优化什么。

本章直接把这四块底盘展开成**标准公式 + 逐项物理含义 + 最小可手算算例 + 真实工程踩坑点**。若还需补充基础微积分、线性代数视频课程或符号速查，可同步查阅站内 [前置补课资源地图](/learn/prerequisites/) 与 [数学符号速查](/learn/math-primer/)。

---

## 2. 三维空间刚体变换：$SO(3)$、四元数与 $SE(3)$

机械臂基座（Base Frame $\lbrace B\rbrace$）、腕部相机（Camera Frame $\lbrace C\rbrace$）、夹爪末端（End-Effector Frame $\lbrace E\rbrace$）和桌上的水杯（Object Frame $\lbrace O\rbrace$）各自带着一个三维直角坐标系。机器人要抓到水杯，第一步就是把它们统一到同一个坐标系下计算。

### 2.1 旋转矩阵与特殊正交群 $SO(3)$

在三维空间中，把一个刚体绕原点旋转（不拉伸、不压扁、不变成镜子里的反像），可以用一个 $3 \times 3$ 实矩阵 $\mathbf{R} \in \mathbb{R}^{3 \times 3}$ 描述。所有合法三维旋转矩阵构成的集合称为**特殊正交群 $SO(3)$**：

$$SO(3) = \left\lbrace  \mathbf{R} \in \mathbb{R}^{3 \times 3} \;\middle|\; \mathbf{R}^\top \mathbf{R} = \mathbf{I}_3,\; \det(\mathbf{R}) = +1 \right\rbrace $$

公式里两项约束的物理意义非常直白：
- $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_3$（正交性）：矩阵 $\mathbf{R}$ 的三列分别是旋转后新坐标系 $X, Y, Z$ 轴在原坐标系下的单位方向向量；三列长度都为 $1$ 且两两垂直（6 个等式约束，把 9 个矩阵元素自由度压到 $9 - 6 = 3$ 个自由度），同时带来一个极好用的计算性质——**旋转矩阵的逆直接等于它的转置**，$\mathbf{R}^{-1} = \mathbf{R}^\top$；
- $\det(\mathbf{R}) = +1$（右手系保向）：排除了行列式为 $-1$ 的镜像反射（物理刚体不可能把自己翻成左手系镜像）。

例如，绕 $Z$ 轴逆时针旋转角度 $\psi$（偏航角 Yaw）的旋转矩阵为：

$$\mathbf{R}_z(\psi) = \begin{bmatrix} \cos\psi & -\sin\psi & 0 \cr \sin\psi & \cos\psi & 0 \cr 0 & 0 & 1 \end{bmatrix}$$

### 2.2 欧拉角、单位四元数与 6D 连续旋转：工程踩坑重灾区

$3 \times 3$ 旋转矩阵有 9 个数却只有 3 个自由度，带正交约束很难直接作为神经网络的无约束输出。因此具身论文与仿真器常用另外三种紧凑表示，各有明确的适用区间与陷阱：

1. **欧拉角 $(\phi, \theta, \psi)$（Roll-Pitch-Yaw，3 维）**
   把任意旋转拆成绕三个坐标轴依次旋转的复合（如 $\mathbf{R} = \mathbf{R}_z(\psi)\mathbf{R}_y(\theta)\mathbf{R}_x(\phi)$）。[RT-1](/papers/rt-1/)、[RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/) 的单步末端微小旋转增量普遍采用 3 维欧拉角。
   - **失效边界**：一是**旋转轴顺序敏感**（绕固定外轴 `xyz` 与绕随动内轴 `ZYX` 矩阵乘法顺序相反，跨库混用会导致机械臂朝反方向拧腕）；二是当俯仰角 $\theta = \pm 90^\circ$ 时发生**万向节死锁（Gimbal Lock）**，第一轴与第三轴重合，瞬间丢失一个旋转自由度；三是在 $\pm \pi$ 边界处数值跳变（$-179^\circ$ 与 $+179^\circ$ 物理上只差 $2^\circ$，L2 距离却高达 $358^\circ$）。

2. **单位四元数 $\mathbf{q} = (w, x, y, z)^\top \in \mathbb{R}^4$（满足 $\lVert \mathbf{q} \rVert_2 = 1$）**
   根据欧拉旋转定理，任何三维旋转等价于绕某个单位轴 $\mathbf{u} = (u_x, u_y, u_z)^\top$（$\lVert \mathbf{u} \rVert_2 = 1$）旋转角 $\alpha$。单位四元数将其编码为 4 个数：

   $$\mathbf{q} = \begin{bmatrix} w \cr x \cr y \cr z \end{bmatrix} = \begin{bmatrix} \cos(\alpha / 2) \cr u_x \sin(\alpha / 2) \cr u_y \sin(\alpha / 2) \cr u_z \sin(\alpha / 2) \end{bmatrix}, \qquad w^2 + x^2 + y^2 + z^2 = 1$$

   MuJoCo、Isaac Lab、ROS TF 树的底层刚体姿态全部用单位四元数存储，彻底消除了万向节死锁。
   - **两大工程陷阱**：
     - **分量顺序不一致**：MuJoCo 与 Eigen 构造函数习惯标量在前 `(w, x, y, z)`，而 SciPy `Rotation.as_quat()`、ROS `geometry_msgs` 与部分 PyBullet 接口采用标量在后 `(x, y, z, w)`——不查文档直接喂进去会让夹爪姿态瞬间翻转 $180^\circ$；
     - **双倍覆盖（Double Cover，$\mathbf{q}$ 与 $-\mathbf{q}$ 等价）**：把旋转轴取反 $-\mathbf{u}$、旋转角改成 $2\pi - \alpha$，物理姿态完全不变，但半角正余弦全部变号，即 $-\mathbf{q}$ 与 $\mathbf{q}$ 表示同一个三维旋转！如果直接对未强制统一半球（如强制 $w \ge 0$）的四元数做 MSE 回归损失，网络会在 $\mathbf{q}$ 和 $-\mathbf{q}$ 之间剧烈震荡。

3. **6D 连续旋转表示（Zhou et al., CVPR 2019）**
   为了给神经网络提供全局连续、无奇异点且无双倍覆盖歧义的回归目标，[Diffusion Policy](/papers/diffusion-policy/)、[UMI](/papers/umi/) 等现代策略普遍让网络输出 6 个无约束实数 $(\mathbf{a}_1, \mathbf{a}_2) \in \mathbb{R}^3 \times \mathbb{R}^3$，再通过两步 Gram-Schmidt 正交化确定性地还原出合法旋转矩阵 $\mathbf{R} = [\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3] \in SO(3)$：

   $$\mathbf{b}_1 = \frac{\mathbf{a}_1}{\lVert \mathbf{a}_1 \rVert_2}, \qquad \mathbf{b}_2 = \frac{\mathbf{a}_2 - (\mathbf{b}_1^\top \mathbf{a}_2)\mathbf{b}_1}{\lVert \mathbf{a}_2 - (\mathbf{b}_1^\top \mathbf{a}_2)\mathbf{b}_1 \rVert_2}, \qquad \mathbf{b}_3 = \mathbf{b}_1 \times \mathbf{b}_2$$

### 2.3 齐次变换矩阵与特殊欧氏群 $SE(3)$

刚体运动既包含旋转 $\mathbf{R} \in SO(3)$，也包含三维平移 $\mathbf{t} \in \mathbb{R}^3$。如果分开写，$\mathbf{p}_b = \mathbf{R} _{be} \mathbf{p}_e + \mathbf{t} _{be}$，连续串接三四个坐标系（基座→大臂→手腕→相机→物体）时加法与乘法混杂极易写错。

引入**齐次坐标**——在三维点末尾补一个 $1$ 变成四维列向量 $\tilde{\mathbf{p}} = [x, y, z, 1]^\top$——就能把旋转和平移打包进一个 $4 \times 4$ 矩阵 $\mathbf{T} \in SE(3)$（特殊欧氏群）：

$$\mathbf{T} _{be} = \begin{bmatrix} \mathbf{R} _{be} & \mathbf{t} _{be} \cr \mathbf{0}^\top & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 4}, \qquad \tilde{\mathbf{p}}_b = \mathbf{T} _{be} \tilde{\mathbf{p}}_e$$

其中下标约定“左目标、右来源且相邻消去”：$\mathbf{T} _{bo} = \mathbf{T} _{bc} \mathbf{T} _{co}$ 直接把相机系 $\lbrace C\rbrace$ 看到的目标位姿 $\mathbf{T} _{co}$ 乘到基座系 $\lbrace B\rbrace$ 下！其逆变换无需调用通用矩阵求逆，直接利用 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}$ 写出解析解：

$$\mathbf{T} _{eb} = \mathbf{T} _{be}^{-1} = \begin{bmatrix} \mathbf{R} _{be}^\top & -\mathbf{R} _{be}^\top \mathbf{t} _{be} \cr \mathbf{0}^\top & 1 \end{bmatrix}$$

### 2.4 最小手算算例：末端系增量 vs 基座系增量

设机械臂当前夹爪坐标系 $\lbrace E\rbrace$ 原点位于基座坐标系 $\lbrace B\rbrace$ 下的 $\mathbf{t} _{be} = (0.40, 0.10, 0.30)^\top\text{ m}$，且夹爪绕基座 $Z$ 轴逆时针转了 $\psi = 90^\circ$（此时 $\cos 90^\circ = 0, \sin 90^\circ = 1$）。

1. **写出单位四元数与齐次矩阵**：
   绕轴 $\mathbf{u} = (0, 0, 1)^\top$ 转 $\alpha = 90^\circ$，半角 $\alpha / 2 = 45^\circ$，对应四元数 $\mathbf{q} = (\cos 45^\circ, 0, 0, \sin 45^\circ)^\top = (\frac{\sqrt{2}}{2}, 0, 0, \frac{\sqrt{2}}{2})^\top$，核对模长平方 $(\frac{\sqrt{2}}{2})^2 + (\frac{\sqrt{2}}{2})^2 = 0.5 + 0.5 = 1$。
   齐次变换矩阵为：

   $$\mathbf{T} _{be} = \begin{bmatrix} 0 & -1 & 0 & 0.40 \cr 1 & 0 & 0 & 0.10 \cr 0 & 0 & 1 & 0.30 \cr 0 & 0 & 0 & 1 \end{bmatrix}$$

2. **手算末端动作增量转换**：
   假设策略网络输出的是**定义在当前夹爪自身坐标系 $\lbrace E\rbrace$ 下**的位移增量 $\Delta \mathbf{p}_e = (0.05, 0.00, -0.02)^\top\text{ m}$（即沿着夹爪手指朝前伸 $5\text{ cm}$、向下降 $2\text{ cm}$）。换算成基座坐标系 $\lbrace B\rbrace$ 下的新目标位置 $\tilde{\mathbf{p}}_b^{\text{new}} = \mathbf{T} _{be} [0.05, 0.00, -0.02, 1]^\top$：
   - 第 1 行（$x_b$）：$0 \times 0.05 + (-1) \times 0.00 + 0 \times (-0.02) + 0.40 = 0.40\text{ m}$
   - 第 2 行（$y_b$）：$1 \times 0.05 + 0 \times 0.00 + 0 \times (-0.02) + 0.10 = 0.15\text{ m}$
   - 第 3 行（$z_b$）：$0 \times 0.05 + 0 \times 0.00 + 1 \times (-0.02) + 0.30 = 0.28\text{ m}$

   看清结果：因为夹爪已经转了 $90^\circ$，夹爪自己的 $+X_e$ 方向其实是基座的 $+Y_b$ 方向！如果你误把策略输出的末端系增量 $\Delta \mathbf{p}_e$ 当成基座系增量直接加到 $\mathbf{t} _{be}$ 上，算出来的坐标就会变成 $(0.45, 0.10, 0.28)^\top\text{ m}$——方向整整偏了 $90^\circ$。这就是复现开源 VLA 时必须第一眼核对动作坐标系约定的原因。

---

## 3. 针孔相机内外参投影与 2D→3D 点云反投影

摄像头拍到的是一张二维像素网格，机械臂运动在三维米制空间。连接两者的桥梁是**相机外参（Extrinsics）**与**相机内参（Intrinsics）**。

### 3.1 投影正模型：从世界三维点 $(X_w, Y_w, Z_w)$ 到像素 $(u, v)$

采用标准光学相机坐标系 $\lbrace C\rbrace$：光心为原点，光轴朝正前方为 $+Z_c$，图像向右为 $+X_c$，图像向下为 $+Y_c$。

1. **外参刚体变换（世界/基座系 $\lbrace W\rbrace \to$ 相机系 $\lbrace C\rbrace$）**：
   已知相机外参 $(\mathbf{R} _{cw}, \mathbf{t} _{cw})$，空间点 $\mathbf{p}_w = (X_w, Y_w, Z_w)^\top$ 在相机系下的三维坐标为：

   $$\begin{bmatrix} X_c \cr Y_c \cr Z_c \end{bmatrix} = \mathbf{R} _{cw} \begin{bmatrix} X_w \cr Y_w \cr Z_w \end{bmatrix} + \mathbf{t} _{cw}$$

2. **内参透视投影（三维相机系 $\lbrace C\rbrace \to$ 二维像素平面 $(u, v)$）**：
   根据相似三角形透视规律，离镜头越远（$Z_c$ 越大），物体在成像平面上越小：

   $$Z_c \begin{bmatrix} u \cr v \cr 1 \end{bmatrix} = \mathbf{K} \begin{bmatrix} X_c \cr Y_c \cr Z_c \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \cr 0 & f_y & c_y \cr 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} X_c \cr Y_c \cr Z_c \end{bmatrix}$$

   展开即得每个像素坐标的计算式：

   $$u = f_x \frac{X_c}{Z_c} + c_x, \qquad v = f_y \frac{Y_c}{Z_c} + c_y$$

   其中 $f_x, f_y$ 是以像素为单位的等效焦距，$(c_x, c_y)$ 是光轴穿过图像平面的主点像素坐标（通常接近图像宽高的一半），$Z_c > 0$ 是点到相机平面的垂直深度（单位：米）。

### 3.2 RGB-D 反投影：从像素 $(u, v)$ + 深度 $d$ 还原三维点云

从上式一眼能看出纯 2D RGB 图像的先天缺陷：把 $(X_c, Y_c, Z_c)$ 同时放大 2 倍，比值 $X_c / Z_c$ 和 $Y_c / Z_c$ 完全不变，投影在同一个像素 $(u, v)$ 上——**单目相机丢失了绝对深度尺度 $Z_c$**。

当机器人配备深度相机（如 RealSense D435）在像素 $(u, v)$ 处测得深度值 $d = Z_c$ 时，把上面两个等式反解出来，即可将整张深度图逐像素反投影为三维点云 $\mathbf{p}_c$，再左乘相机在基座系下的外参矩阵 $\mathbf{T} _{bc}$ 转回机械臂基座空间：

$$X_c = \frac{(u - c_x) \cdot d}{f_x}, \qquad Y_c = \frac{(v - c_y) \cdot d}{f_y}, \qquad Z_c = d, \qquad \tilde{\mathbf{p}}_b = \mathbf{T} _{bc} \tilde{\mathbf{p}}_c$$

这就是 [3D Diffusion Policy](/papers/3d-diffusion-policy/) 生成机械臂工作空间裁剪点云、以及 [VoxPoser](/papers/voxposer/) 构建三维体素价值地图的第一步代码。

### 3.3 最小手算算例与标定误差放大账本

设一台分辨率 $640 \times 480$ 的 RGB-D 相机，标定内参为 $f_x = f_y = 600\text{ px}$，主点 $(c_x, c_y) = (320, 240)\text{ px}$。检测网络定位到桌上一只红色马克杯把手中心在像素 $(u, v) = (440, 180)$，该像素深度读数 $d = 0.50\text{ m}$。

- **手算相机系三维坐标**：
  - $X_c = \dfrac{(440 - 320) \times 0.50}{600} = \dfrac{120 \times 0.50}{600} = +0.10\text{ m}$（光轴右侧 $10\text{ cm}$）
  - $Y_c = \dfrac{(180 - 240) \times 0.50}{600} = \dfrac{-60 \times 0.50}{600} = -0.05\text{ m}$（光轴上方 $5\text{ cm}$，因为 $+Y_c$ 朝下）
  - $Z_c = 0.50\text{ m}$（正前方 $50\text{ cm}$）

- **算一笔外参松动的工程代价**：假设固定在支架上的第三视角相机被不小心碰歪了仅仅 $\Delta \theta = 2^\circ$（约 $0.0349\text{ rad}$）而未重做手眼标定（Hand-Eye Calibration）。对于距离镜头 $L = 0.80\text{ m}$ 的目标物体，变换回机械臂基座系的位置横向偏差高达：

  $$\Delta x \approx L \cdot \Delta \theta = 0.80 \times 0.0349 \approx 0.028\text{ m} = 2.8\text{ cm}$$

  杯柄厚度只有 $1\text{ cm}$，$2.8\text{ cm}$ 的标定漂移足以让依赖精确外参的模块化抓取或几何投影方法彻底抓空。而手腕相机随夹爪逼近目标（$L \to 0.08\text{ m}$）时，同样的角度误差只产生 $2.8\text{ mm}$ 相对偏差——这就是真机精细操作几乎标配腕部相机的几何根源。

---

## 4. 具身策略的四类核心损失函数与多峰分布手算对比

给定观测条件 $o_t$（图像 + 语言 + 本体状态），神经网络该用什么数学目标去拟合专家动作 $\mathbf{a}$？整个具身策略演进史几乎都围绕下面四个损失函数的优劣权衡展开。

### 4.1 离散动作 Token 交叉熵损失（Cross-Entropy，RT-1 / RT-2 / OpenVLA）

把每一维连续动作 $a \in [a_{\min}, a_{\max}]$（如按训练集 1%–99% 分位数截断后的位移增量）均匀切成 $B = 256$ 个离散区间（bin），真实动作落在第 $y \in \lbrace 1, \dots, B\rbrace$ 格。模型最后一层输出 $B$ 个未归一化打分（logits）$\mathbf{z} = (z_1, \dots, z_B)$，经 Softmax 转为概率分布 $p_k = \dfrac{e^{z_k}}{\sum_{m=1}^B e^{z_m}}$，交叉熵损失只惩罚真实那一格的预测概率不够接近 1：

$$\mathcal{L} _{\text{CE}} = -\sum_{k=1}^{B} \mathbb{I}[k = y] \log p_k = -\log p_y$$

- **优势**：直接复用大语言模型原本预测下一个词的分类头与交叉熵代码；因为输出的是完整 256 格直方图概率，天然能同时给“左绕（第 40 格）”和“右绕（第 216 格）”赋予双峰高概率，不会折中。
- **固有短板**：一是量化分辨率受限（区间 $[-1, 1]$ 切 256 档，最小刻度 $\Delta = 2 / 255 \approx 0.0078$）；二是标准交叉熵丢失了数字的远近度量——若真实标签在第 $100$ 格，模型把高概率猜在第 $101$ 格（物理上只偏了一丝）与猜在第 $250$ 格（物理上彻底反向），只要真实格概率 $p_{100}$ 相同，交叉熵罚分完全一样。

### 4.2 连续回归损失（MSE / L1）与“模态平均撞墙”手算证明

让网络直接输出连续实数向量 $\hat{\mathbf{a}} \in \mathbb{R}^D$，用均方误差（MSE，$L_2^2$）或平均绝对误差（MAE，$L_1$）监督：

$$\mathcal{L} _{\text{MSE}}(\hat{\mathbf{a}}, \mathbf{a}) = \frac{1}{D} \sum_{j=1}^{D} (\hat{a}_j - a_j)^2, \qquad \mathcal{L} _{\text{L1}}(\hat{\mathbf{a}}, \mathbf{a}) = \frac{1}{D} \sum_{j=1}^{D} |\hat{a}_j - a_j|$$

**最小手算算例（为什么多解演示下 MSE 必撞墙）**：
设机器人面前正中央 $a = 0$ 处立着一根柱子。人类采集了 100 条避障演示：50 条向左打方向 $a^{(1)} = -1.0$，50 条向右打方向 $a^{(2)} = +1.0$。由于两批演示对应的初始图像一模一样，确定性网络只能针对同一张图输出单一数值 $\hat{a}$。此时训练集上的期望 MSE 损失为：

$$L(\hat{a}) = 0.5 \cdot (\hat{a} - (-1.0))^2 + 0.5 \cdot (\hat{a} - 1.0)^2 = \hat{a}^2 + 1$$

对 $\hat{a}$ 求导令其为 $0$：$\dfrac{d L}{d \hat{a}} = 2\hat{a} = 0 \implies \hat{a}^{\ast} = 0$。
网络拼命优化收敛到的全局理论最优解 $\hat{a}^{\ast} = 0$，恰恰是概率密度为零、直直撞上柱子的死路！这就是模仿学习中著名的**模态平均（Mode Averaging）**病理。（注：当细粒度语言指令如“从柱子左边绕过去”或极短时窗本体状态已经消除了多解歧义、条件动作分布退化为单峰时，像 [OpenVLA-OFT](/papers/openvla-oft/) 那样采用并行 $L_1$ 回归反而极快且准；但在无歧义约束的多峰任务上必须引入生成式建模。）

### 4.3 条件扩散去噪（DDPM）与条件流匹配（Flow Matching）

生成式策略的核心思想是：**不让网络直接从观测 $o_t$ 一步猜出唯一动作，而是让网络学习一个把标准高斯随机噪声 $\mathbf{a}^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 逐步推向真实动作分布的“方向场”**。

1. **条件扩散去噪损失（[Diffusion Policy](/papers/diffusion-policy/) / [MLA](/papers/mla/)）**：
   前向按噪声进度表 $\bar{\alpha}_k \in (0, 1)$ 把干净动作块 $\mathbf{x}_0$ 与高斯白噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 混合成含噪动作 $\mathbf{x}_k = \sqrt{\bar{\alpha}_k}\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_k}\boldsymbol{\epsilon}$，训练网络 $\boldsymbol{\epsilon} _\theta$ 还原混入的那团噪声：

   $$\mathcal{L} _{\text{DDPM}}(\theta) = \mathbb{E} _{k, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _\theta(\mathbf{x}_k, k, o_t) \right\rVert_2^2 \right]$$

2. **条件流匹配损失（Conditional Flow Matching，[π0](/papers/pi0/) / [FlowPolicy](/papers/flow-policy/)）**：
   比扩散更直截了当——在纯高斯噪声起点 $\mathbf{a}^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$（对应 $\tau = 0$）和真实专家动作块终点 $\mathbf{a}^{(1)}$（对应 $\tau = 1$）之间拉一条**直线插值轨迹**：

   $$\mathbf{a}^{(\tau)} = \tau \mathbf{a}^{(1)} + (1 - \tau) \mathbf{a}^{(0)}, \qquad \tau \in [0, 1]$$

   对虚拟时间 $\tau$ 求导，这条直线上的恒定运动速度就是 $\mathbf{u} = \dfrac{d \mathbf{a}^{(\tau)}}{d\tau} = \mathbf{a}^{(1)} - \mathbf{a}^{(0)}$。训练网络 $\mathbf{v} _\theta$ 直接拟合这个速度向量：

   $$\mathcal{L} _{\text{CFM}}(\theta) = \mathbb{E} _{\tau, \mathbf{a}^{(0)}, \mathbf{a}^{(1)}} \left[ \left\lVert \mathbf{v} _\theta(\mathbf{a}^{(\tau)}, \tau, o_t) - (\mathbf{a}^{(1)} - \mathbf{a}^{(0)}) \right\rVert_2^2 \right]$$

   **最小手算算例（流匹配如何分流双峰）**：
   回到左绕 $-1.0$、右绕 $+1.0$ 的避障场景。
   - **训练某一步**：抽到右绕样本 $a^{(1)} = +1.0$，采到初始噪声 $a^{(0)} = -0.2$，在中间时刻 $\tau = 0.5$ 处，插值位置为 $a^{(0.5)} = 0.5 \times 1.0 + 0.5 \times (-0.2) = +0.4$，监督网络在 $(\tau=0.5, a=+0.4)$ 处输出向右推进的速度 $u = 1.0 - (-0.2) = +1.2$。同理，在负半轴 $(\tau=0.5, a=-0.4)$ 附近占主导的都是左绕样本 $a^{(1)} = -1.0$，网络学到的速度朝左（负值）。分岔只发生在起点 $\tau \approx 0$；一旦过了中段，正负半轴的速度场各奔东西，互不拉扯。
   - **推理 10 步欧拉积分**：部署时随机抽一个初始噪声 $a^{(0)}$，设步长 $\delta = 0.1$，循环 10 次更新 $a^{(\tau + \delta)} = a^{(\tau)} + \delta \cdot v_\theta(a^{(\tau)}, \tau, o_t)$。若初始噪声抽到 $+0.3$，10 步积分稳稳推到 $+1.0$（右绕）；若抽到 $-0.4$，稳稳推到 $-1.0$（左绕）——每次采样都完整落入一个合法模态，绝不会停在 $0$ 处撞柱子。

---

## 5. 马尔可夫决策过程（MDP）与具身模型标准张量流

### 5.1 MDP 核心量与 SayCan 可供性的等价推导

序贯决策问题标准形式化为五元组 $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$（在部分可观测场景下再加观测空间 $\mathcal{O}$ 与观测概率 $\Omega(o_t \mid s_t)$）：
- $s_t \in \mathcal{S}$：时刻 $t$ 的环境状态；$a_t \in \mathcal{A}$：智能体执行的动作；
- $P(s_{t+1} \mid s_t, a_t)$：动力学转移概率；$r_t = R(s_t, a_t)$：单步标量奖励；
- $\gamma \in [0, 1)$：折扣因子（越接近 1 越看重长远奖励）。

从时刻 $t$ 起算的**折扣累积回报（Discounted Return）** $G_t$，以及策略 $\pi(a \mid s)$ 下的**状态价值函数 $V^\pi(s)$** 与**动作价值函数 $Q^\pi(s, a)$** 定义为：

$$G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}, \qquad V^\pi(s) = \mathbb{E} _\pi \left[ G_t \mid s_t = s \right], \qquad Q^\pi(s, a) = \mathbb{E} _\pi \left[ G_t \mid s_t = s, a_t = a \right]$$

**最小手算算例（价值函数为什么能直接充当物理可行率）**：
在机器人底层技能（如 $\pi = \text{“拿起海绵”}$）中，奖励常设为稀疏 0/1 终止奖励：抓起海绵的那一步给 $r = 1$ 并结束该技能回合，其余中间步 $r = 0$，失败超时全过程 $r = 0$。取 $\gamma = 0.99$。
假设在当前台面状态 $s_0$ 下，执行该技能有 $80\%$ 的概率在第 $10$ 步成功抓起海绵（即 $r_0 = \dots = r_8 = 0, r_9 = 1$），有 $20\%$ 的概率滑脱失败（全程 $G_0 = 0$）。那么当前状态的价值函数精确等于：

$$V^\pi(s_0) = 0.80 \times (\gamma^9 \cdot 1) + 0.20 \times 0 = 0.80 \times 0.99^9 \approx 0.80 \times 0.9135 = 0.731$$

当 $\gamma \to 1$ 时，$V^\pi(s_0) \to 0.80$——在稀疏成功奖励设定下，**强化学习训练出来的价值函数 $V^\pi(s_0)$ 在数值上就是“从当前物理状态 $s_0$ 出发成功完成技能 $\pi$ 的概率”**！记住这个推导，读 [Ch05](ch05-two-paradigms.md) 和 [Ch10](ch10-planning.md) 中 [SayCan](/papers/saycan/) 的核心公式 $P(\text{say}) \times V^\pi(s)$ 时便一目了然。

### 5.2 Transformer 缩放点积注意力与具身多模态张量维度表

现代 VLA 模型把图像块、点云簇、语言指令和本体状态统一映射成 $d_{\text{model}}$ 维的 token 向量，拼成总长度为 $L$ 的序列 $\mathbf{X} \in \mathbb{R}^{B \times L \times d_{\text{model}}}$（$B$ 为批大小），送入自注意力层交互：

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left( \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} \right) \mathbf{V}$$

跟一遍矩阵形状就能看清它的算力瓶颈：$\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 的形状均为 $[B, L, d_k]$，中间注意力权重矩阵 $\mathbf{Q}\mathbf{K}^\top$ 的形状是 $[B, L, L]$——**计算量和显存随总 token 数 $L$ 呈二次方 $\mathcal{O}(L^2)$ 增长**。

算一笔真实 VLA 的 token 长度账本：

| 输入/输出通道 | 原始传感器数据形状 | Token 化变换方式 | 进入 LLM 的张量形状 | Token 数量占比示例 |
|--------------|------------------|-----------------|-------------------|------------------|
| **双视角 RGB 图像** | `[B, 2, 3, 224, 224]` | 按 $14 \times 14$ 像素切 patch（每张 $16 \times 16$）+ MLP | `[B, 512, 4096]` | 512 个（占大头！） |
| **3D 点云**（如 MLA） | `[B, 1024, 3]` | 三级 FPS 最远点采样 + KNN 局部聚合 | `[B, 256, 4096]` | 256 个 |
| **语音波形**（如 VLAS） | 16 kHz 波形 $\to$ `[B, 80, 3000]` 梅尔谱 | Whisper 编码得 1500 帧 $\to$ 5:1 时间折叠压缩 | `[B, 300, 4096]` | 300 个（不压则爆炸） |
| **语言指令** | 英文字符串 `"pick up the red cup"` | BPE 分词器查嵌入表 | `[B, 12, 4096]` | ~10–30 个 |
| **本体状态与触觉** | 关节角 `[B, 7]` / 指尖力 `[B, 12]` | 单层/双层线性投影或离散化 | `[B, 1~2, 4096]` | 1–2 个 |
| **输出动作块** | 连续关节增量或末端位姿增量 | 256-bin 词表解码或动作专家流匹配生成 | `[B, T_p, D_a]`（如 `[B, 50, 14]`） | 7–50+ 步 |

看清这张表，就能立刻明白后续前沿论文的工程动机：为什么单帧双相机已经占掉 512 个 token，一旦直接输入 10 帧历史视频（$5120$ 个 token），注意力计算量会暴涨 $100$ 倍，迫使 [RT-1](/papers/rt-1/) 引入 TokenLearner 压缩、[π0](/papers/pi0/) 用 KV Cache 冻结图像与本体前缀、以及 2026 年的 [AC²-VLA](/papers/ac2-vla/) 按动作上下文动态裁剪计算量。

---

## 6. 本章小结

1. **$SO(3)/SE(3)$ 空间变换**：旋转矩阵满足 $\mathbf{R}^\top\mathbf{R}=\mathbf{I}, \det(\mathbf{R})=+1$；写代码必须警惕欧拉角旋转顺序与万向节死锁、四元数的 `(w,x,y,z)` vs `(x,y,z,w)` 顺序及 $\pm\mathbf{q}$ 双倍覆盖、以及动作增量究竟定义在基座系还是末端夹爪系。
2. **相机投影与反投影**：$u = f_x X_c/Z_c + c_x, v = f_y Y_c/Z_c + c_y$；单目缺深度尺度 $Z_c$，RGB-D 反投影依赖精确手眼外参 $\mathbf{T} _{bc}$，腕部相机通过缩短工作距离 $L$ 在几何上显著抑制角度标定误差。
3. **四类策略损失**：256-bin 交叉熵复用 LLM 词表且支持多峰，但受量化步长与无序惩罚限制；MSE/L1 连续回归在多解演示下会落入零概率均值死区；DDPM 去噪与条件流匹配（CFM）通过学习从高斯噪声指向数据流形的速度/噪声场，兼顾了连续无限精度与多模态分流。
4. **MDP 与张量账本**：稀疏成功奖励下 $V^\pi(s)$ 在 $\gamma \to 1$ 时等价于物理执行成功率；自注意力 $\mathcal{O}(L^2)$ 复杂度决定了多视角、长历史与多模态 VLA 必须严控视觉/语音 token 长度。

打牢这四块底盘后，下一章我们进入 Part 2，拉开整套具身智能系统的 11 大模块全栈架构与数据流全景。

---

> 导读目录：[README.md](README.md)
> 上一章：[Ch02: 阅读路线图——按技术问题定制的三条选读路径](ch02-reading-paths.md)
> 下一章：[Ch04: 11 个主题全景图——具身智能全栈分层与数据流](ch04-landscape.md)

<!-- papers: rt-1, rt-2, openvla, openvla-oft, saycan, diffusion-policy, 3d-diffusion-policy, pi0, flow-policy, voxposer, mla, vlas, umi, ac2-vla -->
