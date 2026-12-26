---
title: "AnyTeleop"
slug: anyteleop
topic: imitation
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2307.04577"
venue: CoRL
year: 2023
era: classic
num: 52
generated_at: 2026-07-01
---

# AnyTeleop：免训练跨构型纯视觉机械臂-灵巧手通用遥操作系统

## 核心贡献（TL;DR）

Qin 等人（RSS 2023，arXiv:2307.04577）针对多指灵巧手遥操作系统“一套代码死绑一款硬件与固定相机棚、换机械手必须重训重定向网络”的碎片化困境，构建了模块化通用视觉遥操作底座 **AnyTeleop**：
1. **免外参标定的多相机裸手追踪融合**：仅靠 1 至多个消费级 RGB 或 RGB-D 摄像头，利用前 $N = 50$ 帧人手自然相对旋转自动对齐多相机 $SO(3)$ 外参，并首创以 **SMPL-X 手部形状参数偏差**作为免标注自遮挡置信度判据，动态切换最优视角。
2. **零训练 URDF 运动学重定向 + CuRobo 避碰规划**：将“人手关键点 $\to$ 异构机械手关节角”建模为带捏合向量与时间平滑项的实时非线性约束优化，新灵巧手仅需传入 URDF 即可零样本适配；手臂端由 GPU 并行规划器 **CuRobo** 将 $25\text{ Hz}$ 手腕笛卡尔目标插值为 $120\text{ Hz}$ 无自碰撞关节轨迹。在真机 xArm6 + Allegro 10 项基准上以 **8 胜 2 平**击败为该硬件专门训练的 `Telekinesis`，并在 SAPIEN 臂手模仿学习与跨地域多人网页协同操作中全面验证。

---

## 场景与核心痛点

多指灵巧手（如 16 自由度 Allegro、22 自由度 Shadow Hand）能完成平行夹爪做不到的捏薄杯壁、转魔方与工具使用，但为其大规模采集模仿学习示范面临三道工程高墙：

1. **穿戴式外骨骼与光学动捕棚成本高且侵入性强**：数据手套、力反馈外骨骼或十余台红外相机的光学动捕棚动辄数万至数十万美元，穿戴标定繁琐，难以推广到多实验室分布式采数。
2. **既有纯视觉遥操（如 DexPilot、Telekinesis）与单一硬件强耦合**：前人常为特定机械手专门采集配对数据训练神经网络重定向器（Neural Retargeting）或学习的自碰撞分类器。一旦将末端从四指 Allegro 换成五指 Shadow Hand 或三爪 D'Claw，或将机械臂从 KUKA 换成 Franka，全套映射模型与碰撞网络全部失效，必须推倒重训。
3. **单视角手指自遮挡与浮空手向“臂+手”迁移的自碰撞灾难**：人手翻转操作时手指极易互相遮挡导致单目关键点跳变；同时许多仿真采数只录“浮空灵巧手（Floating Hand）”，事后硬接机械臂逆运动学极易引发前臂撞桌面或腕指自碰撞，污染下游行为克隆训练集。

---

## 方法拆解

AnyTeleop 采用服务器-客户端解耦与 Docker 容器化架构，将遥操流水线切分为接口严格解耦的四大免训练几何/优化模块，并配套基于 MeshCat + Three.js 的浏览器同步可视化端：

```text
 1~K 路 RGB / RGB-D 相机帧 (25Hz)
        │
        ▼ [模块 1: 裸手姿态检测 (~26ms @ RTX 3090)]
 MediaPipe 提取手腕局部系 21 个 3D 关键点 + 手腕全局 6D 位姿 (RGB-D 走深度 PnP；纯 RGB 走弱透视尺度预测)
        │
        ▼ [模块 2: 免标定多相机融合 (~1ms)]
 前 N=50 帧张手运动求解相机间相对旋转 R_{c1←c2} ∈ SO(3) + SMPL-X 手形参数误差 ||β_t - β_ref||_2 选最高置信度视角
        │
        ├───► 手指关键点向量集 {v_i^h(t)} ──► [模块 3: 免学习时空平滑运动学重定向 (~9ms)]
        │                                     传入任意灵巧手 URDF ──► 求解约束非线性优化 ──► 机械手关节角 q_t^hand
        │
        └───► 手腕 6D 目标位姿 T_t^wrist (25Hz) ──► [模块 4: CuRobo GPU 并行避碰运动生成 (~8ms)]
                                                    关节限位 + 自碰撞/桌面几何查询 ──► 120Hz 平滑机械臂关节轨迹 q_t^arm
```

### 1. 兼容单目 RGB 与多视角 RGB-D 的免标定手部追踪

- **局部手指 + 全局手腕解耦估计**：对每路图像先用轻量级 **MediaPipe Hands** 实时回归手腕局部坐标系下的 21 个手指关节 3D 坐标与 2D 像素投影。若有深度图（RGB-D），直接反查关键点深度并用 **PnP（Perspective-n-Point）** 解算手腕精确 6D 位姿；若仅有普通网络摄像头（纯 RGB），手腕旋转仍由局部关键点几何解析求得，3D 平移则借鉴 FrankMocap 预测弱透视投影缩放因子结合相机内参恢复。
- **以人手为天然标定物的多相机 $SO(3)$ 自动对齐与置信度门控**：多相机防遮挡通常需要繁琐的棋盘格标定。AnyTeleop 观察到纯 RGB 下绝对位置虽有尺度噪声，但**相邻帧间的手腕相对旋转与相对位移高度一致**。操作员只需在启动前 $N = 50$ 帧张开手掌自然晃动，系统即在 $SO(3)$ 流形上对齐各相机间的相对朝向，并将前 50 帧估计出的 **SMPL-X 手部骨骼形状参数均值 $\bar{\boldsymbol{\beta}}$** 存为操作员固有解剖指纹。运行期第 $c$ 路相机在时刻 $t$ 的追踪误差代理指标定义为：

$$e_t^{(c)} = \big\Vert \boldsymbol{\beta} _ t^{(c)} - \bar{\boldsymbol{\beta}} \big\Vert _ {2}, \qquad c^{\ast }(t) = \arg\min _ {c \in \lbrace 1, \dots, K \rbrace} e_t^{(c)}$$

因为同一个人的真实手掌骨长在采数过程中恒定不变，一旦某视角发生严重手指自遮挡，网络回归出的形状参数 $\boldsymbol{\beta} _ t^{(c)}$ 就会剧烈偏离参考指纹 $\bar{\boldsymbol{\beta}}$（与姿态崩坏高度共现）。系统每帧仅采纳 $e_t^{(c)}$ 最小相机的帧间相对运动增量积分更新全局手腕轨迹，零外部标定板即完成多视角无缝切换。

### 2. 时空平滑运动学重定向能量优化公式与捏合算例

由于人手与机械手（如四指无小指、尺寸大 $1.3$ 倍的 Allegro，或三指对称的 D'Claw）骨骼拓扑完全不同，直接拷贝关节欧拉角会导致指尖在空中错开、根本捏不住薄壁纸杯。AnyTeleop 将第 $t$ 帧机械手关节角 $q_t \in \mathbb{R}^{d_h}$ 的求解构造为基于目标机器人 **URDF 正向运动学（Forward Kinematics, FK）** 的实时非线性优化问题：

$$\min _ {q_t \in \mathbb{R}^{d_h}}   E(q_t) = \sum _ {i = 1}^{M} \Big\Vert \alpha_i   \mathbf{v} _ {i}^{h}(t) - \mathbf{v} _ {i}^{r}(q_t) \Big\Vert _ {2}^{2} + \gamma   \big\Vert q_t - q _ {t - 1} \big\Vert _ {2}^{2} \qquad \text{s.t. } q _ {\min} \le q_t \le q _ {\max}$$

公式各物理项含义如下：
1. **任务空间关键向量集 $\lbrace \mathbf{v} _ i \rbrace _ {i=1}^{M}$**：不仅包含“手掌根部指向各指尖”的张开姿态向量，还借鉴 DexPilot 显式纳入**“拇指指尖指向食指/中指/无名指指尖”的相对捏合向量** $\mathbf{v} _ {\text{pinch}} = \mathbf{p} _ {\text{finger}} - \mathbf{p} _ {\text{thumb}}$；$\mathbf{v} _ {i}^{r}(q_t) = \text{FK} _ {i}(q_t)$ 由机械手 URDF 运动学链实时求值与求雅可比梯度。
2. **尺度与闭合缩放因子 $\alpha_i$**：对掌-指向量取形态比例常数（如 Allegro 比人手大，取 $\alpha \approx 1.25$）；对拇-食捏合向量，当人手两指尖距离小于捏合阈值（如 $< 20\text{ mm}$）时将目标距离平滑压向零接触，确保人手轻捏即触发机械手指尖严密闭合，克服神经网络回归的毫米级残余缝隙。
3. **时序平滑正则项 $\gamma \Vert q_t - q _ {t-1} \Vert _ 2^2$**：以第 $t-1$ 帧解 $q _ {t-1}$ 作热启动（Warm-start）并惩罚帧间关节角跳变，既抑制单帧视觉关键点抖动，又防止多解运动学链在相邻帧间发生构型翻转，单步求解耗时仅约 **$9\text{ ms}$**。

#### 最小手算算例（薄壁纸杯捏取时的双指闭合优化）

简化考察单自由度拇-食对捏角 $q_t \in [0, 1.50]\text{ rad}$，设机械手指尖间距正向运动学为线性近似 $v^r(q) = 0.12 - 0.08 q$（单位：$\text{m}$，$q = 1.50\text{ rad}$ 时两指完全贴合 $v^r = 0$），上一帧关节角 $q _ {t-1} = 1.20\text{ rad}$（间距 $24\text{ mm}$），平滑权重取 $\gamma = 0.0016$，形态缩放 $\alpha = 1.0$。

当前帧操作员捏住纸杯壁，人手拇-食间距测得 $v^h(t) = 0.004\text{ m}$（$4\text{ mm}$）。代入目标函数对 $q_t$ 求导令 $\frac{\mathrm{d}E}{\mathrm{d}q_t} = 0$：

$$E(q_t) = \big(0.004 - (0.12 - 0.08 q_t)\big)^2 + 0.0016 (q_t - 1.20)^2 = (0.08 q_t - 0.116)^2 + 0.0016 (q_t - 1.20)^2$$

$$\frac{1}{2}\frac{\mathrm{d}E}{\mathrm{d}q_t} = 0.08(0.08 q_t - 0.116) + 0.0016(q_t - 1.20) = (0.0064 + 0.0016) q_t - (0.00928 + 0.00192) = 0$$

解得 $q_t^{\ast } = \frac{0.01120}{0.0080} = \mathbf{1.40\text{ rad}} \in [0, 1.50]$，对应机械手指尖间距从上一帧 $24\text{ mm}$ 平滑收紧至 $0.12 - 0.08 \times 1.40 = \mathbf{8\text{ mm}}$（若下一帧维持 $v^h = 4\text{ mm}$，则继续收敛至 $1.44\text{ rad} \to 4.8\text{ mm}$ 夹紧杯壁且无高频震颤）。相比之下，在固定数据集上训练的 MLP 重定向器在接触边界常留有 $10\text{--}15\text{ mm}$ 回归偏置，导致纸杯滑落。

### 3. CuRobo 跨频避碰运动生成（$25\text{ Hz} \to 120\text{ Hz}$）

视觉端受限于相机帧率仅输出 $25\text{ Hz}$ 离散手腕目标位姿，直接喂给机械臂底层阻抗控制器会引发严重顿挫与自撞。模块 4 引入 NVIDIA **CuRobo** GPU 并行几何轨迹优化器，基于机械臂+灵巧手整体碰撞球包络与桌面高度约束，在 $8\text{ ms}$ 内将 $25\text{ Hz}$ 稀疏末端位姿实时规划为 **$120\text{ Hz}$ 连续无自碰撞、无撞桌的关节空间轨迹**，直接淘汰了 DexPilot 中容易陷入局部势场震荡的黎曼运动策略（RMP）。

---

## 关键实验与消融

AnyTeleop 在跨越 4 款机械臂（xArm6、Franka、Kinova、UR5）与 5 款异构灵巧手（Allegro、Shadow、Schunk SVH、Ability、D'Claw）的真机与 SAPIEN / IsaacGym 仿真平台上完成了四组定量验证。

### 1. 真机遥操对比专用系统 Telekinesis（xArm6 + Allegro，每项 10 次测试成功率）

| 评测任务 | **AnyTeleop（免训练通用）** | Telekinesis（针对该硬件专训） | 评测任务 | **AnyTeleop（免训练通用）** | Telekinesis（针对该硬件专训） |
| --- | :---: | :---: | --- | :---: | :---: |
| Pickup Box Object | **$1.0$** | $0.9$ | **Two Cup Stacking（双杯叠放）** | **$0.7$** | $0.3$ |
| Pickup Fabric Toy | **$1.0$** | $0.9$ | Pouring Cubes onto Plate | **$0.7$** | $0.7$ |
| Box Rotation | **$0.6$** | $0.6$ | Cup Into Plate | **$1.0$** | $0.8$ |
| Scissor Pickup（抓剪刀） | **$0.8$** | $0.7$ | Open Drawer | **$1.0$** | $0.9$ |
| **Cup Stack（薄壁叠杯）** | **$0.9$** | $0.6$ | **Open Drawer & Pickup** | **$0.9$** | $0.6$ |

**核心结论**：通用免训练的 AnyTeleop 在 **8/10 项任务上胜出、2/10 持平**；优势最悬殊的恰好是需要拇-食指尖毫米级精确捏合薄塑料杯壁的 `Two Cup Stacking`（**$70\\%$ vs $30\\%$**）与长行程开抽屉取物（**$90\\%$ vs $60\\%$**），直接印证了捏合向量约束优化相比神经网络近似的精度优势。

### 2. 下游模仿学习数据质量验证与相机/延迟消融

- **SAPIEN 臂手（Arm-Hand）模仿学习成功率（原文 Table III，单位：%）**：用不同方式采集相同数量示范训练同一 BC 策略，在全自由度臂手联合任务上，AnyTeleop 数据训出策略全面碾压强化学习（RL）与“浮空手采数后硬转机械臂”基线——**Relocate：$70.0 \pm 9.8\\%$**（vs 基线 $40.3\\%$ / RL $33.7\\%$）、**Open Door：$79.7 \pm 15.5\\%$**（vs 基线 $51.3\\%$ / RL $34.7\\%$）、**Flip Mug：$53.7 \pm 24.0\\%$**（vs 基线 $36.0\\%$ / RL $31.0\\%$）。根因在于 CuRobo 从源头根除了示范轨迹中的机械臂自碰撞与速度毛刺。
- **相机配置分级消融（IsaacGym 灵巧手弹钢琴）**：单目纯 RGB 即可跑通（平均耗时 $109\text{ s}$，错音率 $28.1\\%$）；升级为单 RGB-D 深度 PnP 后提速至 $87\text{ s}$、错音率降至 $21.8\\%$；**双 RGB-D 自动外参融合**进一步将耗时压至 **$74\text{ s}$、错音率砍半至 $12.5\\%$**。
- **单机实时耗时剖析（RTX 3090 台式机 / RTX 2070 笔记本）**：手部检测 $26\text{ ms} / 34\text{ ms}$、多相机融合 $1\text{ ms} / 1\text{ ms}$、重定向优化 $9\text{ ms} / 10\text{ ms}$、CuRobo 规划 $8\text{ ms} / 11\text{ ms}$，端到端稳定支撑 $25\text{ Hz}$ 视觉追踪与远程跨地域浏览器双人双臂交接协同。

---

## 失效边界与工程代价

1. **高速挥手运动模糊触发追踪断连保护**：当操作员手部快速挥动超出普通摄像头曝光与 MediaPipe 追踪上限时，关键点会瞬间丢失，系统被迫触发安全暂停并等待手掌重入视野重对齐，无法像 [UMI](/papers/umi/) 那样采集高速动态抛掷动作。
2. **单目纯 RGB 深度尺度漂移与重度遮挡盲区**：无深度传感器时靠弱透视网络估算的 Z 轴前后距离存在数厘米波动，无法胜任毫米级插孔；当手掌与单相机光轴完全垂直或被大物体完全遮挡时，必须额外部署多台 RGB-D 相机才能维持稳定（而穿戴式电磁手套 [DexCap](/papers/dexcap/) 完全不受视觉遮挡影响）。
3. **纯视觉零力觉反馈导致易碎物过捏或滑脱**：操作员只能靠肉眼看屏幕或真机判断接触，手指没有任何物理反作用力感，在捏取软海绵、握剪刀剪硬纸或压紧盒盖等力敏感任务上极易施力失准。
4. **非拟人异构爪需人工定义语义指尖映射且满频规划吃独立 GPU**：适配三爪 D'Claw 等非五指拓扑时仍需人工编写关键点对应配置文件；若要在单机同时跑满多路 GPU 手部检测与 $120\text{ Hz}$ CuRobo 避碰，算力竞争会导致降频，工程部署需将视觉服务器与实时运动控制机分拆。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 数据采集工具链，以及 [Ch17: 物理仿真与 Sim-to-Real](../guide/ch17-sim-to-real.md) 中 SAPIEN / IsaacGym 跨现实统一采数接口。
- **多指灵巧采数演进线**：AnyTeleop 继承改进了 DexPilot（将专属标定棚与 RMP 升级为免标定多相机 + CuRobo 通用架构）；同团队一作 Yuzhe Qin 此前开创了从人类裸手视频学习的 [DexMV](/papers/dexmv/)，而 Stanford 团队随后用“电磁手套 + 手背 SLAM 相机背心”提出了彻底免疫视觉遮挡且无需真机在场的便携系统 [DexCap](/papers/dexcap/)；全身人形侧则由 [HumanPlus](/papers/humanplus/) 将单目 RGB 姿态重定向推进到了 33 自由度双足机器人上。

---

## 原文信息

```bibtex
@inproceedings{qin2023anyteleop,
  title     = {AnyTeleop: A General Vision-Based Dexterous Robot Arm-Hand Teleoperation System},
  author    = {Yuzhe Qin and Wei Yang and Binghao Huang and Karl Van Wyk and Hao Su and Xiaolong Wang and Yu-Wei Chao and Dieter Fox},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2307.04577}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2307.04577](https://arxiv.org/abs/2307.04577)
- **开源重定向库（dex-retargeting）与项目主页**：[https://yzqin.github.io/anyteleop/](https://yzqin.github.io/anyteleop/)
