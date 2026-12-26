---
title: "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT/ALOHA)"
slug: act-aloha
topic: imitation
difficulty: ⭐⭐⭐
status: deep-read
task: optional
来源: "https://arxiv.org/abs/2304.13705"
venue: RSS
year: 2023
era: classic
num: 51
generated_at: 2026-07-01
---

# ACT / ALOHA：低成本双臂主从遥操与动作分块策略

## 核心贡献（TL;DR）

Zhao 等人（RSS 2023）提出一套总成本约 2 万美元的开源双臂关节空间主从遥操硬件 **ALOHA** 与离线模仿学习算法 **ACT（Action Chunking with Transformers）**：
1. **硬件与隐式柔顺采数**：用轻量化主臂 WidowX 250 直接关节映射驱动从臂 ViperX 300（$50\text{ Hz}$，$14$ 自由度），避开 6 轴机械臂逆运动学奇异点；用**从臂实测角作状态观测、主臂指令角作动作标签**，借底层 PID 跟踪误差实现无力传感器的隐式施力。
2. **动作分块 + CVAE 潜变量 + 时序集成**：单次前向解码未来 $k = 100$ 步（$2.0\text{ 秒}$）绝对关节序列，将闭环有效视界压缩 $100$ 倍；训练期用 CVAE 潜变量 $z$ 吸收人类示范的多模态随机方差，推理期固定 $z = \mathbf{0}$ 配合指数加权时序集成消除抖动。仅凭每任务 50–100 条示范（10–20 分钟有效数据），在插弹簧电池、撬调料杯盖、拉密封袋等真实双臂毫米级任务上取得 $84\\%\text{--}96\\%$ 成功率。

---

## 场景与核心痛点

精细双臂操作（如把电池推进带反向弹簧的遥控器卡槽、拉合半透明保鲜袋滑扣、单指撬开塑料调料盒盖）同时卡在**采数硬件**与**离线策略学习**两道门槛上：

1. **末端笛卡尔遥操在奇异点失控且硬件昂贵**：工业级双臂力反馈遥操台（如 Shadow 双臂系统）造价超过 40 万美元；即便使用双台 Franka 配合 VR 手柄做任务空间（Task-space）末端位姿映射，6 自由度无冗余机械臂在精细翻转手腕时极易撞上雅可比矩阵奇异点（Inverse Kinematics 解跳变或锁死），且缺乏物理阻尼限制操作员手速。
2. **单步行为克隆（BC）遭遇 $\mathcal{O}(T^2 \epsilon)$ 复合误差与非马尔可夫死锁**：在 $50\text{ Hz}$ 控制频率下，一条 10 秒轨迹长达 $T = 500$ 步。单步策略 $\pi(a_t \mid o_t)$ 每步偏离 1 毫米就会把下一帧推入未见状态分布（OOD）；更致命的是，人类在穿孔对位前常在空中悬停 $0.3\text{--}0.5\text{ 秒}$，同一帧静态画面在训练集里既对应“继续静止”又对应“下一帧前推”，单步马尔可夫映射极易卡死在悬停位。
3. **人类多模态示范导致确定性回归坍缩**：面对同一桌面状态，人类 50 次演示的交接点与速度各不相同。直接最小化均方误差（MSE）会迫使网络输出多条合法轨迹的算术均值，导致双臂在空中错位抓空或相撞；而在线纠偏算法（[DAgger](/papers/dagger/)）又无法让人类专家在 $50\text{ Hz}$、14 维关节空间对失控轨迹做实时反事实标注。

---

## 方法拆解

<!-- paper-figures:begin -->

![ALOHA 硬件全局视图、透明手指防滑夹爪与剪刀式握把特写及 ViperX 从臂参数](../papers/act-aloha/images/img_000.jpg)

![ACT 的 CVAE 训练期风格编码器（左）与多视角 Transformer 动作块解码器（右）](../papers/act-aloha/images/img_001.jpg)

![纯开环动作分块（上）与每步重查询的指数加权时序集成（下）对比](../papers/act-aloha/images/img_002.jpg)

<!-- paper-figures:end -->

### 1. ALOHA 主从关节直连与“主臂位置即隐式力控”

ALOHA（A Low-cost Open-source Hardware System for Bimanual Teleoperation）桌面工作区宽 $50\text{ cm}$，由 2 主 2 从共 4 台 Dynamixel 舵机机械臂与 4 路 $480 \times 640$ RGB 相机（顶视、前视旋转 $90^{\circ}$ 扩充纵向视野、左右腕部近景，Logitech C922x，$50\text{ Hz}$ 同步采集）组成：

| 子系统 | 硬件选型与机械改造 | 自由度与精度规格 | 设计目的 |
| --- | --- | --- | --- |
| **主臂（Leader）** | $2 \times$ WidowX 250（单价约 3300 美元）+ 3D 打印剪刀手柄 + 橡皮筋重力配重 | 单臂 6 轴 + 连续开合手柄（共 14 维） | 轻惯量易回驱，支持 $> 30$ 分钟连续遥操不酸手 |
| **从臂（Follower）** | $2 \times$ ViperX 300 6-DoF（单价约 5600 美元）+ 镂空透明手指与防滑带 | 臂展 $750\text{ mm}$、重复精度 $1\text{ mm}$、负载 $750\text{ g}$ | 关节角 $1:1$ 同步跟踪主臂，免 IK 奇异点，薄边可撬盖且不挡腕部视线 |

**输入观测与监督标签的不对称设计**：在时刻 $t$，记从臂编码器读数为 $q_t^{\text{follower}} \in \mathbb{R}^{14}$，操作员手握主臂的编码器读数为 $q_t^{\text{leader}} \in \mathbb{R}^{14}$。训练数据集记录的观测本体状态为 $\bar{o} _ t = (I_t^{1:4}, q_t^{\text{follower}})$，但**监督动作标签取主臂绝对关节角 $a_t^{\ast } = q_t^{\text{leader}}$**（而非从臂角或帧间增量 $\Delta q$）：

$$\tau_t^{\text{PID}} = K_p \big(q_t^{\text{leader}} - q_t^{\text{follower}}\big) - K_d \dot{q} _ t^{\text{follower}}$$

当从臂手指夹住硬质电池或压住遥控器外壳受阻时，$q_t^{\text{follower}}$ 物理停滞，操作员为了增大夹持力会把主臂手柄继续向内捏紧一个偏差量 $\Delta q = q_t^{\text{leader}} - q_t^{\text{follower}}$。策略直接拟合 $q_t^{\text{leader}}$，等价于让底层位置伺服电机复现了刚度接触力矩，无需安装六维力/力矩传感器即可完成过盈插拔。

### 2. ACT 条件变分自编码器（CVAE）张量流与 L1 重建损失

ACT（参数量约 $80\text{M}$）将“当前观测到未来 $k = 100$ 步动作块”建模为条件生成问题，包含一个仅在训练阶段启用、不吃图像的轻量风格编码器 $q _ {\phi}$ 与主策略解码器 $\pi _ {\theta}$：

```text
【训练期专用】CVAE 风格编码器 q_φ (4 层 BERT 式 Transformer, hidden=512, heads=8):
  [CLS] [1,512] + Proj(q_t^follower) [1,512] + Proj(a_{t:t+k}) + PosEmb [100,512]
       ──► 序列 [102, 512] ──► 取第 0 位 [CLS] 线性映射 ──► μ_z, log σ_z^2 ∈ R^{32}
       ──► 重参数化采样 z = μ_z + σ_z ⊙ ε   (推理期彻底丢弃 q_φ, 硬设 z = 0 ∈ R^{32}!)
                                  │
                                  ▼
【训练 + 推理主干】CVAE 策略解码器 π_θ (~80M 参数, 单步推理 ~10 ms):
  4 路图像 [4, 480, 640, 3] ──► 共享/独立 ResNet-18 ──► [4, 15, 20, 512] + 2D 正弦位置编码
       ──► 展平视觉序列 [1200, 512] ⊕ Proj(q_t^follower) [1, 512] ⊕ Proj(z) [1, 512]
       ──► 拼接成 [1202, 512] ──► 4 层 Transformer Encoder ──► 记忆特征 Memory [1202, 512]
       ──► k=100 个固定正弦位置查询 Query [100, 512] ──► 7 层 Transformer Decoder (FFN=3200)
       ──► 线性输出头 MLP ──► 未来绝对关节动作块 â_{t:t+k} ∈ R^{100 × 14}
```

**原文 Algorithm 1 的精确损失函数（L1 重建 + KL 正则）**：注意许多二手解读误将重建项写成 MSE，**ACT 原文 Section IV-C 明确使用 L1 损失（绝对值误差）而非 L2/MSE**，搭配权重 $\beta = 10$（Table III）的对角高斯先验 KL 散度：

$$\mathcal{L} _ {\text{ACT}}(\theta, \phi) = \frac{1}{k} \sum _ {\tau = 0}^{k - 1} \big\Vert \hat{a} _ {t + \tau} - a _ {t + \tau}^{\ast } \big\Vert _ {1} + \beta   D _ {\text{KL}}\Big(q _ {\phi}\big(z \mid a _ {t:t+k}^{\ast }, q_t^{\text{follower}}\big)  \Big\Vert  \mathcal{N}(\mathbf{0}, \mathbf{I})\Big)$$

其中 32 维对角高斯分布的 KL 项具有解析闭式：

$$D _ {\text{KL}} = \frac{1}{2} \sum _ {j = 1}^{32} \Big(\mu _ {\phi, j}^{2} + \sigma _ {\phi, j}^{2} - 1 - \ln \sigma _ {\phi, j}^{2}\Big)$$

**两处关键机制设计原因**：
- **为什么用 L1 替代 MSE**：当预测误差 $|\hat{a} - a^{\ast }| = 0.01\text{ rad}$ 时，L2 梯度 $2(\hat{a} - a^{\ast }) = 0.02$ 随误差趋零而线性衰减，倾向把快速闭合夹爪的折线抹圆；L1 梯度 $\text{sign}(\hat{a} - a^{\ast }) = \pm 1$ 在微小残差区依然保持恒定纠偏力度，显著提高毫米级对位锐度。
- **为什么推理期必须锁死 $z = \mathbf{0}$ 而非随机采样 $z \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$**：训练期 $z$ 充当“风格汇（Style Sink）”，把同一观测下“偏左交接”与“偏右交接”的方差从解码器 $\pi _ {\theta}$ 中剥离（使解码器只学确定性映射）。推理期每帧（每 $20\text{ ms}$）都会重跑一次网络并把重叠块加权平均；若在 $t$ 与 $t+1$ 两帧独立随机抽样 $z_t \neq z _ {t+1}$，相邻两帧吐出的左右两条分支轨迹一经时序平均又会坍缩回中间碰撞轨迹并引发剧烈高频抖动。固定 $z = \mathbf{0}$（标准正态先验的概率密度峰值点）使每帧输出严格锁定在同一条最高似然主模态上。

### 3. 时序集成（Temporal Ensembling）与最小手算算例

若每 $k = 100$ 步才查询一次策略，长达 $2\text{ 秒}$ 处于开环盲走且块交界处会产生关节速度跳变。ACT 在每个控制步 $t$ 都执行一次推理（耗时约 $10\text{ ms} < 20\text{ ms}$ 周期），使任一时刻 $t$ 同时积累来自过去 $M$ 次（稳态 $M = k = 100$）推理对该时刻动作的预测队列 $\big[\hat{A} _ t[0], \hat{A} _ t[1], \dots, \hat{A} _ t[M - 1]\big]$。

按原文 Section IV-B 与官方实现，队列按**先进先出（FIFO）**排序——**索引 $i = 0$ 对应最早生成的最旧预测**，索引 $i = M - 1$ 对应当前步 $t$ 刚算出的最新预测，指数衰减权重定义为（原文默认 $m = 0.01$）：

$$w_i = \exp(-m \cdot i), \quad i \in \lbrace 0, 1, \dots, M - 1 \rbrace, \qquad a_t^{\text{exec}} = \frac{\sum _ {i = 0}^{M - 1} w_i   \hat{A} _ t[i]}{\sum _ {i = 0}^{M - 1} w_i}$$

**千万注意索引方向**：$w_0 = \exp(0) = 1.0$ 赋给的是**最旧预测**而非最新预测！这并非笔误，而是为了维护已启动动作块的动量连续性，防止单帧图像噪声引发当前步突变；新观测则通过完全主导远期步（如 $t + 99$ 步仅有当前块覆盖）随时间推进平滑接管轨迹。$m$ 越小，新旧权重越接近，响应新观测越快。

#### 最小手算算例（取窗口 $k = 4$，衰减系数 $m = 0.5$）

考察右臂肩关节在时刻 $t = 3$ 的下发目标角合成。此前 $t = 0, 1, 2, 3$ 四次推理对“物理时刻 $3$”这一拍给出的预测值按从旧到新排列如下：
1. $i = 0$（$t = 0$ 时预测的第 $4$ 步，**最旧**）：$\hat{A} _ 3[0] = 20.0^{\circ}$，权重 $w_0 = \exp(-0.5 \times 0) = 1.000$；
2. $i = 1$（$t = 1$ 时预测的第 $3$ 步）：$\hat{A} _ 3[1] = 20.5^{\circ}$，权重 $w_1 = \exp(-0.5 \times 1) \approx 0.607$；
3. $i = 2$（$t = 2$ 时预测的第 $2$ 步）：$\hat{A} _ 3[2] = 21.0^{\circ}$，权重 $w_2 = \exp(-0.5 \times 2) \approx 0.368$；
4. $i = 3$（$t = 3$ 当前帧刚预测的第 $1$ 步，**最新**，假设物体刚发生微移）：$\hat{A} _ 3[3] = 23.0^{\circ}$，权重 $w_3 = \exp(-0.5 \times 3) \approx 0.223$。

归一化分母 $\sum _ {i = 0}^{3} w_i = 1.000 + 0.607 + 0.368 + 0.223 = 2.198$，最终下发给底层 PID 的关节指令为：

$$a_3^{\text{exec}} = \frac{1.000 \times 20.0 + 0.607 \times 20.5 + 0.368 \times 21.0 + 0.223 \times 23.0}{2.198} = \frac{20.000 + 12.444 + 7.728 + 5.129}{2.198} \approx 20.61^{\circ}$$

区别于“对相邻时间步 $a _ {t-1}, a_t$ 做滑动平均”（会人为削平轨迹峰值造成系统性幅值偏置），Temporal Ensembling 聚合的是**针对同一绝对时刻 $t = 3$ 的多次独立估计**，在不削平目标幅值的前提下滤除了单帧抖动，但也让最新帧 $23.0^{\circ}$ 在当拍仅占 $0.223 / 2.198 \approx 10.1\\%$ 的权重。

---

## 关键实验与消融

评测涵盖 2 项 MuJoCo 双臂仿真任务与 6 项 ALOHA 真实任务（每任务仅 **50 条人类示范**，Thread Velcro 为 100 条；单卡 RTX 2080 Ti 训练约 5 小时；测试时目标物体沿 $15\text{ cm}$ 区间随机摆放）。对比基线包括单步 `BC-ConvMLP`、[BeT](/papers/bet/)（$k$-means 离散桶 + 残差）、[RT-1](/papers/rt-1/)（离散动作词元）与非参数最近邻检索 `VINN`。

### 1. 主实验最终阶段成功率（原文 Table I & Table II，单位：%）

| 方法 | Sim: Cube Transfer (人类数据) | Sim: Bimanual Insertion (人类数据) | Real: Slide Ziploc (拉密封袋) | Real: Slot Battery (装弹簧电池) | Real: Open Cup (撬杯盖) | Real: Thread Velcro (穿魔术贴) | Real: Prep Tape (裁贴胶带) | Real: Put On Shoe (穿鞋粘扣) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BC-ConvMLP | 17 | 0 | 1 | 0 | — | — | — | — |
| [BeT](/papers/bet/) | 51 | 1 | 4 | 0 | 0 | 0 | 0 | 0 |
| [RT-1](/papers/rt-1/) | 33 | 0 | 0 | 0 | — | — | — | — |
| VINN | 9 | 0 | 1 | 0 | — | — | — | — |
| **ACT（本文）** | **90** | **50** | **88** | **96** | **84** | **20** | **64** | **92** |

### 2. 三大核心机制消融与高频遥操用户实验（原文 Figure 6 & Section III）

- **分块长度 $k$ 消融（Figure 6a，4 设定均值）**：$k = 1$（退化为单步 BC）平均成功率仅 **$1\\%$**；随块长增至 $k = 100$（$2\text{ 秒}$）单调攀升至 **$44\\%$**；继续拉长至 $k = 200$ 或 $400$ 时性能回落，证明过长动作块会因视觉反馈修正太慢而退化为脆弱开环。
- **CVAE 潜变量消融（Figure 6c）**：在确定性脚本合成数据上，有无 CVAE 性能几乎持平；但在充满随机多模态偏好的**人类遥操数据**上，**完整 ACT 成功率达 $35.3\\%$，移除 CVAE（$\beta = 0$ 无潜变量）直接跌至 $2\\%$**。
- **时序集成消融（Figure 6b）**：无需重训直接为 ACT 带来 **$+3.3\\%$** 增益、为 BC-ConvMLP 带来 $+4\\%$ 增益，但对非参数检索基线 VINN 反而有害（不同近邻片段直接加权平均会破坏物理一致性）。
- **$50\text{ Hz}$ 高频控制必要性**：用户对比实验显示，将遥操频率从 $50\text{ Hz}$ 降至 $5\text{ Hz}$ 会导致人类穿魔术贴耗时从 $20\text{ s}$ 暴增至 $33\text{ s}$（变慢 **$62\\%$**，$p < 0.001$），证明高频视觉-运动闭环是采集精细接触示范的硬前提。

---

## 失效边界与工程代价

1. **低对比度细小柔性体视觉瓶颈**：`Thread Velcro` 第 1 阶段抓起成功率达 $92\\%$，但最终穿入仅 $3\text{ mm} \times 25\text{ mm}$ 窄环跌至 **$20\\%$**——黑色魔术贴在黑色桌面上仅占极少像素，$480 \times 640$ 网络摄像头无法分辨几毫米的悬空弯曲；论文同时诚实披露**撕糖果包装（Unwrap Candy，50 条示范 10 次测试全败）**因透明封口接缝视觉不可见而彻底失败。
2. **平行夹爪自由度与舵机扭矩上限**：Dynamixel 舵机最大负载仅 $750\text{ g}$，面对拧紧的瓶盖、拉开铝制易拉罐拉环、单手压旋儿童安全药瓶盖（需三指独立力矩协同）或揭开胶带卷起始边等指甲级高切向力任务无能为力。
3. **突发扰动的时序滞后与一代硬件磨损**：指数加权赋给旧预测最高权重，当外部突然撞击移动目标物体时存在数百毫秒相位滞后；此外一代 ALOHA 依赖橡皮筋平衡重力与剪刀式夹爪连杆（开启力达 $14.68\text{ N}$），数小时高强度采数易引发操作员手部疲劳与打印件磨损（后由 [ALOHA 2](/papers/aloha-2/) 专门重构）。
4. **单任务专精无跨任务泛化**：每个任务需独立训练一个 $80\text{M}$ 参数模型，缺乏语言指令条件或跨场景零样本迁移能力。

---

## 技术谱系与导读关联

- **教程主线锚点**：本篇是 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 第 2 节的核心拆解对象，承接第 1 节 [DAgger](/papers/dagger/) 的 $\mathcal{O}(T^2 \epsilon)$ 复合误差理论。
- **横向多模态路线对照**：ACT 用“CVAE 潜变量 + L1 分块回归（单次前向 $10\text{ ms}$）”解多模态；同期 [Diffusion Policy](/papers/diffusion-policy/)（见 [Ch13](../guide/ch13-diffusion-policy.md)）用多步条件去噪拟合任意多峰动作块分布，表达力更强但推理算力更高；[BeT](/papers/bet/) 与 [VQ-BeT](/papers/vq-bet/) 则走离散动作码本 + 残差路线。
- **纵向演进**：硬件与数据侧直接衍生出增强耐用度与仿真对齐的 [ALOHA 2](/papers/aloha-2/)、加装差速底盘与静态数据混训的 [Mobile ALOHA](/papers/mobile-aloha/)、移植到双足全身控制的 [HumanPlus](/papers/humanplus/)；而动作分块（Action Chunking）与 L1/流匹配连续专家更成为 [$\pi_0$](/papers/pi0/)、[SmolVLA](/papers/smolvla/) 与 OpenVLA-OFT（见 [Ch12](../guide/ch12-openvla-vlas-mla.md)）的标准输出头范式。

---

## 原文信息

```bibtex
@inproceedings{zhao2023act,
  title     = {Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
  author    = {Tony Z. Zhao and Vikash Kumar and Sergey Levine and Chelsea Finn},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2304.13705}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2304.13705](https://arxiv.org/abs/2304.13705)
- **开源硬件 BOM / CAD 与 ACT 代码**：[https://tonyzhaozh.github.io/aloha](https://tonyzhaozh.github.io/aloha)
