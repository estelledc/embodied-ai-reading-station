---
title: 'EquiBot: SIM(3)-Equivariant Diffusion Policy'
slug: equibot
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2407.01479'
venue: CoRL
year: 2024
era: classic
num: 41
generated_at: 2026-07-01T00:00:00.000Z
---

# EquiBot：将 SIM(3) 相似变换等变性焊进扩散策略架构

## 核心贡献（TL;DR）

常规 2D/3D 扩散策略（如 [Diffusion Policy](/papers/diffusion-policy/)、[DP3](/papers/3d-diffusion-policy/)）靠全连接层或普通卷积处理空间坐标：训练时杯子摆在桌面左侧朝北，测试时把杯子挪到右侧、旋转 $90^\circ$ 并换成大一号的保温杯，输入点云数值全变，网络在只有十几条示教时直接输出失控动作。

**EquiBot**（Yang et al., CoRL 2024）将三维相似变换群 **$\mathrm{SIM}(3) = \mathbb{R}^3 \rtimes (\mathbb{R}^+ \times \mathrm{SO}(3))$（三维平移 + 均匀缩放 + 三维旋转）等变性**硬编码进点云编码器与扩散去噪器全链路：用点云质心中心化与尺度归一化剥离平移与缩放，再用 **Vector Neurons（向量神经元）** 改造 PointNet++ 与条件 1D U-Net 严格保持 $\mathrm{SO}(3)$ 旋转等变。仅凭每任务 **5 分钟（15 条）** 人类演示，EquiBot 在物体发生分布外（OOD）位移、旋转与尺寸变化时的真机移动/双臂操作成功率达 **70%–80%**（普通点云 Diffusion Policy 在同设定下为 **0/10**）。

---

## 场景与核心痛点

### 1. 为什么数据增强救不了小样本 3D 模仿学习？

设机器人观测到的场景物体点云为 $\mathbf{P} \in \mathbb{R}^{N \times 3}$。在现实家庭中，同一个“把衣服叠好放进行李箱”任务会遭遇三类几何变换：
1. **平移（Translation，$\mathbf{t} \in \mathbb{R}^3$）**：行李箱在桌面上挪动了 $0.4 \text{m}$；
2. **旋转（Rotation，$\mathbf{R} \in \mathrm{SO}(3)$）**：行李箱朝向转了 $120^\circ$；
3. **均匀缩放（Uniform Scaling，$s \in \mathbb{R}^+$）**：20 寸登机箱换成了 26 寸托运箱。

三者合起来构成相似变换 $g = (s, \mathbf{R}, \mathbf{t}) \in \mathrm{SIM}(3)$，把任意三维点 $\mathbf{x} \in \mathbb{R}^3$ 映射为 $g \cdot \mathbf{x} = s \mathbf{R} \mathbf{x} + \mathbf{t}$。物理直觉上，当场景与机械臂初始位姿整体经历相似变换 $g$ 时，最优末端动作轨迹也应当严格跟着做相同的相似变换（位置目标 $s \mathbf{R} \mathbf{a} _ {\text{pos}} + \mathbf{t}$、姿态目标 $\mathbf{R} \mathbf{a} _ {\text{rot}}$、夹爪开合度 $a _ {\text{grip}}$ 保持不变）。

- **普通 MLP/CNN + 数据增强的死穴**：在 $\mathrm{SIM}(3)$ 的 7 维连续变换空间上靠随机增强覆盖组合爆炸，不仅使训练收敛慢数倍，而且一旦测试尺度 $s$ 超出增强上下界立刻失效；
- **确定性等变回归网络（如 EquivAct）的死穴**：虽有 $\mathrm{SIM}(3)$ 等变结构，但直接用 MSE 回归单步动作，遇到多峰示教（如推 T 形块可左绕也可右绕）时输出多峰均值而失败。

EquiBot 的核心目标就是**把严格的 $\mathrm{SIM}(3)$ 几何等变性与扩散模型的多峰分布生成能力无损结合**。

---

## 方法拆解

### 1. 哪些量随 $\mathrm{SIM}(3)$ 变换，哪些量保持不变？

要把整个扩散去噪网络做成 $\mathrm{SIM}(3)$ 等变，必须先把输入观测和输出动作按几何变换性质拆分成**向量特征（Vector，维度 $\mathbb{R}^{C \times 3}$，随旋转 $\mathbf{R}$ 左乘）**与**标量特征（Scalar，维度 $\mathbb{R}^{C'}$，对变换完全不变）**：

| 模块与变量 | 符号与张量维度 | 经历 $g = (s, \mathbf{R}, \mathbf{t})$ 时的正确变换规律 |
| :--- | :--- | :--- |
| 场景点云坐标 | $\mathbf{P} \in \mathbb{R}^{N \times 3}$ | $s \mathbf{P} \mathbf{R}^\top + \mathbf{1}\mathbf{t}^\top$（每个点 $s \mathbf{R} \mathbf{p} _ i + \mathbf{t}$） |
| 末端位置与线速度 | $\mathbf{x} _ {\text{eef}}, \mathbf{v} _ {\text{eef}} \in \mathbb{R}^3$ | 位置：$s \mathbf{R} \mathbf{x} _ {\text{eef}} + \mathbf{t}$；速度：$s \mathbf{R} \mathbf{v} _ {\text{eef}}$（平移不变） |
| 末端姿态（6D 连续旋转） | $\mathbf{R} _ {\text{eef}} = [\mathbf{r} _ 1, \mathbf{r} _ 2] \in \mathbb{R}^{2 \times 3}$ | $[\mathbf{R}\mathbf{r} _ 1, \mathbf{R}\mathbf{r} _ 2]$（纯方向向量，对平移 $\mathbf{t}$ 与缩放 $s$ 不变！） |
| 夹爪开合状态 / 动作 | $q _ {\text{grip}}, a _ {\text{grip}} \in \mathbb{R}^1$ | 标量，对 $(s, \mathbf{R}, \mathbf{t})$ **完全不变（Invariant）** |

注意这里为何必须用 **Zhou et al. 6D 连续旋转表示**（取旋转矩阵前两列 $\mathbf{r} _ 1, \mathbf{r} _ 2 \in \mathbb{R}^3$，推理后经 Gram-Schmidt 正交化恢复 $\mathrm{SO}(3)$）而不能用欧拉角或四元数：欧拉角和四元数在外部左乘 $\mathbf{R}$ 时不是 $\mathbb{R}^3$ 向量的线性变换，只有旋转矩阵的列向量天然满足 $g \cdot \mathbf{r} _ j = \mathbf{R} \mathbf{r} _ j$，能直接喂进向量神经元！

### 2. 质心与尺度剥离 + Vector Neurons $\mathrm{SO}(3)$ 等变扩散链

EquiBot 采用“**先标准化剥离平移与尺度 → 纯 $\mathrm{SO}(3)$ 等变去噪 → 输出逆变换还原尺度与平移**”的三明治流水线：

```text
输入点云 P [N,3] + 本体状态 + 带噪动作草稿 A^k [T_p, D_a]
  │
  ├─► 1. SIM(3)→SO(3) 标准化：由编码器提取等变质心 Θ_c ∈ ℝ³ 与不变尺度标量 Θ_s ∈ ℝ⁺
  │      点云与位置动作统一变换为 p̃_i = (p_i - Θ_c) / Θ_s ，消除平移 t 与缩放 s
  │
  ├─► 2. VN-PointNet++ 点云编码：用 Vector Neurons 线性层 + 范数门控 ReLU 提取
  │      SO(3) 等变特征 Z_vec ∈ ℝ^{C×3} 与 SO(3) 不变标量特征 Z_inv ∈ ℝ^C
  │
  ├─► 3. SO(3) 等变 1D U-Net 去噪器：对向量通道（位置/速度/6D旋转列）用 VN-Conv1d + VN-FiLM
  │      预测等变噪声 ε_vec；对标量通道（夹爪开合）用不变特征预测 ε_inv
  │
  └─► 4. 逆变换还原：位置输出 a_pos = Θ_s · ã_pos + Θ_c，姿态正交化恢复 SO(3)
```

#### 核心算子：Vector Neurons（向量神经元）为何能严格保旋转等变？

普通神经元存一个标量激活 $z \in \mathbb{R}$，一旦过逐元素 $\mathrm{ReLU}(z)$ 就会破坏旋转关系（因为旋转会改变各坐标轴正负号）。Vector Neurons 把每个神经元升级为一个**三维几何向量 $\mathbf{v} _ c \in \mathbb{R}^3$**，特征矩阵形如 $\mathbf{V} \in \mathbb{R}^{C \times 3}$：
1. **等变线性层**：权重矩阵 $\mathbf{W} \in \mathbb{R}^{C' \times C}$ 只在**通道维**做线性组合：
   $$f _ {\text{lin}}(\mathbf{V}) = \mathbf{W} \mathbf{V} \in \mathbb{R}^{C' \times 3}$$
   当输入点云旋转 $\mathbf{R} \in \mathrm{SO}(3)$（右乘 $\mathbf{R}^\top$）时，$\mathbf{W}(\mathbf{V}\mathbf{R}^\top) = (\mathbf{W}\mathbf{V})\mathbf{R}^\top$，线性组合与三维旋转严格可交换！
2. **等变非线性激活（VN-ReLU）**：学习另一组查询方向 $\mathbf{q} _ c = (\mathbf{U}\mathbf{V}) _ c \in \mathbb{R}^3$，按向量 $\mathbf{v} _ c$ 在方向 $\mathbf{q} _ c$ 上的内积符号做半空间截断投影：
   $$\text{VN-ReLU}(\mathbf{v} _ c) = \begin{cases} \mathbf{v} _ c, & \text{if } \langle \mathbf{v} _ c, \mathbf{q} _ c \rangle \ge 0 \cr \mathbf{v} _ c - \left\langle \mathbf{v} _ c, \frac{\mathbf{q} _ c}{\Vert \mathbf{q} _ c \Vert _ 2} \right\rangle \frac{\mathbf{q} _ c}{\Vert \mathbf{q} _ c \Vert _ 2}, & \text{otherwise} \end{cases}$$
   因为两个向量同时旋转 $\mathbf{R}$ 时内积 $\langle \mathbf{R}\mathbf{v} _ c, \mathbf{R}\mathbf{q} _ c \rangle = \langle \mathbf{v} _ c, \mathbf{q} _ c \rangle$ 与范数完全不变，投影后的向量恰好等于原投影结果旋转 $\mathbf{R}$！
3. **提取 $\mathrm{SO}(3)$ 不变标量（供夹爪与时间步 FiLM 使用）**：对两个等变向量矩阵做逐通道内积或取 L2 范数 $z _ {\text{inv}, c} = \Vert \mathbf{v} _ c \Vert _ 2$，旋转矩阵正交抵消（$\Vert \mathbf{R}\mathbf{v} _ c \Vert _ 2 = \Vert \mathbf{v} _ c \Vert _ 2$），天然得到严格不变的标量特征。

### 3. 扩散分布等变定理与最小手算算例

为什么去噪网络 $\epsilon _ {\theta}$ 等变，最终采出来的动作分布就一定等变？只需两个条件：
1. **先验噪声各向同性**：初始高斯白噪声 $\boldsymbol{\epsilon}^K \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 对任意正交旋转满足 $\mathbf{R}\boldsymbol{\epsilon}^K \stackrel{d}{=} \boldsymbol{\epsilon}^K$（分布旋转不变）；
2. **噪声预测算子等变**：对归一化后的任意旋转 $\mathbf{R}$，$\epsilon _ {\theta}(\mathbf{R} \tilde{\mathbf{A}}^k, k, \mathbf{R} \tilde{\mathbf{O}}) = \mathbf{R}   \epsilon _ {\theta}(\tilde{\mathbf{A}}^k, k, \tilde{\mathbf{O}})$。

每一步 DDPM 去噪都是 $\tilde{\mathbf{A}}^k$ 与 $\epsilon _ {\theta}$ 的线性组合加各向同性高斯噪声，归纳即得 $\tilde{\mathbf{A}}^0$ 严格旋转等变，最后乘回尺度 $\Theta_s$ 并加回质心 $\Theta_c$，整条扩散采样链就满足严格的 $\mathrm{SIM}(3)$ 分布等变：
$$\pi _ {\theta}(g \cdot \mathbf{A}^0 \mid g \cdot \mathbf{O}) = \pi _ {\theta}(\mathbf{A}^0 \mid \mathbf{O}), \quad \forall g \in \mathrm{SIM}(3)$$

**最小手算算例**（平面 $90^\circ$ 旋转 + $2$ 倍放大 + 平移）：
- **训练见过的场景**：杯子质心在 $\Theta_c = (1, 0, 0)$，尺度（点到质心平均距离）$\Theta_s = 0.1 \text{m}$，标准化后去噪器在局部系下学到抓取相对位移 $\tilde{\mathbf{a}} _ {\text{pos}} = (0, 1, 0)$，还原为世界系抓取点 $\mathbf{a} _ {\text{pos}} = 0.1 \times (0, 1, 0) + (1, 0, 0) = (1.0, 0.1, 0.0) \text{m}$。
- **测试未见过的 OOD 场景**：换成一个 $2$ 倍大的杯子（$s = 2$），绕 $z$ 轴逆时针转 $90^\circ$（$\mathbf{R} _ z(90^\circ)(x, y, z) = (-y, x, z)$），并挪到桌面另一头平移 $\mathbf{t} = (0.5, 0.5, 0)$。
  1. 新点云质心自动变为 $\Theta'_c = 2 \cdot \mathbf{R} _ z(90^\circ)(1, 0, 0) + (0.5, 0.5, 0) = (0.5, 2.5, 0)$，新尺度变为 $\Theta'_s = 2 \times 0.1 = 0.2 \text{m}$；
  2. 减质心除尺度后，归一化点云满足 $\tilde{\mathbf{P}}' = \mathbf{R} _ z(90^\circ) \tilde{\mathbf{P}}$（平移和 $2$ 倍缩放已被完全消掉！）；
  3. $\mathrm{SO}(3)$ 等变去噪器无需见过该姿态，直接输出旋转后的局部动作 $\tilde{\mathbf{a}}' _ {\text{pos}} = \mathbf{R} _ z(90^\circ)(0, 1, 0) = (-1, 0, 0)$；
  4. 逆变换还原：$\mathbf{a}' _ {\text{pos}} = 0.2 \times (-1, 0, 0) + (0.5, 2.5, 0) = (0.3, 2.5, 0.0) \text{m}$，**零误差命中新大杯子旋转后的把手位置**。

---

## 关键实验与消融

论文在 6 个仿真任务（Push-T、Box Closing、Cloth Folding、Object Covering、Robomimic Can & Square）与 6 个真实世界单/双移动机械臂任务（仅用 **5 分钟 / 15 条演示** 训练，测试 OOD 新物体、任意平移旋转及跨尺寸泛化）上评测了 EquiBot（来源：arXiv:2407.01479 Section 4 & Table 1）：

### 1. 真实世界移动与双臂操作 OOD 泛化结果（Table 1，每任务 10 次真机评估）

| 真机任务 | 评估分布外（OOD）扰动条件 | 点云 Diffusion Policy 基线 | EquiBot（本文） |
| :--- | :--- | :---: | :---: |
| **Luggage Packing（衣物装入行李箱）** | 新衣物 + 随机平移与旋转 | 0 / 10 (0%) | **7 / 10 (70%)** |
| **Luggage Closing（合上行李箱盖）** | 未见过的新尺寸/外观行李箱 | 0 / 10 (0%) | **3 / 10 (30%)** |
| **Bimanual Folding（双臂协同叠衣服）** | 新款式衣物（T 恤/短裤/长浴巾）+ 平移旋转 | 0 / 10 (0%) | **8 / 10 (80%)** |
| **Bimanual Make Bed（双臂铺床单被子）** | 新床品材质尺寸 + 位姿扰动 | 0 / 10 (0%) | **8 / 10 (80%)** |

*(注：在 Laundry Door Closing 与 Push Chair 任务以及额外 6 类未知衣物泛化测试中，普通点云 DP 在位移/旋转扰动下普遍跌至 0/10，而 EquiBot 稳定保持 6/10–8/10 成功率。)*

### 2. 仿真消融核心结论（Section 4.1）

- **多峰任务对比确定性等变策略（EquivAct）**：在经典双模态任务 `Push-T` 上，确定性 $\mathrm{SIM}(3)$ 回归基线 EquivAct 因左右路径模态平均而严重失效，而 EquiBot 同时保留了扩散模型的多峰采样能力与几何等变性；
- **数据效率（100 → 50 → 25 条演示）**：在 Robomimic `Can` 与 `Square` 精密装配中，当演示数砍到 25 条时，普通 DP 与 `DP + 随机旋转缩放增强` 成功率断崖式下跌，EquiBot 依靠架构级对称性归纳偏置在小样本区优势最显著。

---

## 失效边界与工程代价

1. **物理世界并非严格 $\mathrm{SIM}(3)$ 对称（重力方向与非均匀缩放破坏对称性）**：
   - **重力破坏完整 $\mathrm{SO}(3)$ 对称**：倒水时杯子绕竖直轴（$\mathrm{SO}(2)$ 航向角）旋转 $90^\circ$ 动作理应跟着转，但若把杯子在三维空间里“上下颠倒”旋转 $180^\circ$，水已经洒光了！因此在受重力主导的任务中，必须把重力单位向量 $\mathbf{g} = (0, 0, -1)^\top$ 作为额外三维向量特征喂入网络，将对称群从完整 $\mathrm{SO}(3)$ 软性收窄到绕重力轴的 $\mathrm{SO}(2)$；
   - **非各向同性缩放（Non-uniform Scale）**：$\mathrm{SIM}(3)$ 只处理长宽高按同一比例 $s$ 放大的物体；若马克杯高度拉长 $3$ 倍变成细长香槟杯而直径不变，单一标量尺度 $\Theta_s$ 会失配。
2. **强依赖干净的前景物体点云分割**：质心 $\Theta_c$ 和尺度 $\Theta_s$ 是从点云算出来的。如果点云里混入了大片杂乱桌面背景或墙壁且未做工作空间裁剪/语义分割，背景点会严重拖偏 $\Theta_c$ 和 $\Theta_s$，直接破坏平移与缩放不变性（这也是后来 [iDP3](/papers/idp3/) 选择放弃全局分割、改用自我中心稠密点云的原因）。
3. **Vector Neurons 计算与内存开销约为普通层的 3 倍**：每个通道携带 3 维向量并需维护等变查询投影分支，在同隐藏通道数下训练与推理延迟高于标量 PointNet / DP3。

---

## 技术谱系与导读关联

- **前序基石**：[Diffusion Policy](/papers/diffusion-policy/)（提供动作分块条件扩散框架）+ [3D Diffusion Policy (DP3)](/papers/3d-diffusion-policy/)（引入单视角 3D 点云条件，但无旋转/缩放等变性）+ Vector Neurons（Deng et al., ICCV 2021，提供 $\mathrm{SO}(3)$ 等变神经元原语）。
- **横向对比**：与专做平面桌面 $\mathrm{SO}(2)$ 等变的 Equivariant Diffusion Policy（Wang et al., CoRL 2024）相比，EquiBot 将对称群从平面刚体旋转扩展到了完整三维空间含均匀尺度的 $\mathrm{SIM}(3)$，更适配三维空间移动双臂操作。
- **导读定位**：属于 **[Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)** 的“几何归纳偏置增强”支线——当无法像 [π₀](/papers/pi0/) 那样堆上万小时数据时，把物理对称性写进网络结构是 15 条演示就能跨位姿泛化的最高效手段。

---

## 文献信息

```bibtex
@inproceedings{yang2024equibot,
  title     = {EquiBot: SIM(3)-Equivariant Diffusion Policy for Generalizable and Data Efficient Learning},
  author    = {Jingyun Yang and Zi-ang Cao and Congyue Deng and Rika Antonova and Shuran Song and Jeannette Bohg},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2407.01479}
}
```

- **arXiv**：[2407.01479](https://arxiv.org/abs/2407.01479)
- **项目主页**：`https://equibot.github.io`
