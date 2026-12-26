---
title: ALOHA 2
slug: aloha-2
topic: imitation
difficulty: ⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2405.02292'
venue: Tech Report
year: 2024
era: frontier
num: 56
generated_at: 2026-07-01T00:00:00.000Z
---

# ALOHA 2：面向大规模双臂数据采集的低成本遥操硬件重构与仿真辨识

## 核心贡献（TL;DR）

Google DeepMind 与 Stanford 联合团队（arXiv:2405.02292，2024）针对一代 [ALOHA](/papers/act-aloha/) 在跨实验室舰队级（Fleet-scale）连续采数中暴露的握持疲劳、机械磨损、卷帘快门模糊与外参不一致四大工程瓶颈，完成了全栈硬件重构与仿真对齐：
1. **微型直线导轨平行夹爪**：淘汰一代高摩擦剪刀连杆，主臂夹爪开启阻力从 **$14.68\text{ N}$ 骤降至 $0.84\text{ N}$**（降幅达 $94.3\\%$），从臂碳纤维尼龙手指最大闭合夹持力从 **$12.8\text{ N}$ 翻倍至 $27.9\text{ N}$**，同时显著降低主从跟随滞后。
2. **龙门悬臂被动重力补偿**：用 $20 \times 20\text{ mm}$ 铝型材顶架悬挂可调弹簧拉索平衡器（Hanging Retractors）替代易老化断裂的橡皮筋，支撑操作员每天数小时无疲劳连续录制。
3. **全局快门近距 RGB-D 视觉与刚性标定支架**：将 4 路消费级卷帘快门网络摄像头全面升级为紧凑型 **Intel RealSense D405** 全局快门立体深度相机（$848 \times 480$ @ $50\text{ Hz}$），配套标准化刚性支架确保多机台数据可直接池化混训，并开源经**系统辨识（System Identification）**对齐动力学的官方 MuJoCo Menagerie 仿真模型。

---

## 场景与核心痛点

当机器人学习从“单实验室为单个任务采集 50 条示范（约 15 分钟）”推进到“训练通用双臂基础模型所需的数万至数十万条高质量轨迹（每天多班次连续运行 6–8 小时）”时，一代 [ALOHA](/papers/act-aloha/) 研究原型暴露出四个阻碍规模化吞吐的硬伤：

1. **主臂夹爪回驱阻力过大导致手部快速疲劳**：一代主臂采用 3D 打印“手柄 + 剪刀交叉连杆（Scissor Mechanism）”耦合舵机齿轮，静摩擦与机械传动损耗导致操作员每次张开手指需克服高达 **$14.68\text{ N}$（约 $1.5\text{ kg}$ 重物）**的阻力。连续捏合半小时后拇指与虎口肌肉严重酸痛，单班次有效采数吞吐急剧下滑。
2. **从臂夹持力不足与机械回程间隙**：一代从臂最大指尖夹持力仅 **$12.8\text{ N}$**，在拧紧瓶盖、拔插紧配连接器或提拉较重厨具时容易打滑；且剪刀连杆磨损后产生毫米级空程（Backlash），使主臂微小捏合无法转化为从臂的精细力控。
3. **橡皮筋配重蠕变断裂与跨机台相机外参漂移**：一代靠绑在连杆上的乳胶橡皮筋抵消主臂自重，数天内就会疲劳松弛甚至崩断；同时 4 路 Logitech C922x 采用卷帘快门（Rolling Shutter）且支架柔性大，快速挥臂时产生果冻伪影，不同机台组装出的相机视角偏差数厘米与数度，导致多台机器采集的数据合并训练时策略分布冲突。
4. **缺乏与真机动力学对齐的开源物理仿真器**：一代没有经过关节摩擦与电机增益辨识的物理仿真模型，算法调参与合成数据生成必须在真机上硬磨硬件寿命。

---

## 方法拆解

ALOHA 2 保持“$2 \times$ WidowX 250 主臂 + $2 \times$ ViperX 300 6-DoF 从臂（约 2 万美元量级 BOM）+ $50\text{ Hz}$ 关节空间 $1:1$ 直连映射”的同构控制拓扑不变，对夹爪传动、重力平衡框架、多视角感知栈与仿真系统辨识四个子系统进行了彻底重设计：

```text
【操作员主端 Leader (2 × WidowX 250)】                  【工作端 Follower (2 × ViperX 300)】
 顶置铝型材龙门架 + 可调弹簧拉索平衡器                    20×20mm 刚性基准框架 + 固定外参顶视/仰视支架
        │ (被动恒张力卸载主臂自重, 零高频电机抖动)                 │
        ▼                                                         ▼
 直线导轨平行握把 (开启阻力 14.68N ──► 0.84N)             碳纤维尼龙直线导轨夹爪 (夹持力 12.8N ──► 27.9N)
        │                                                         │
        └─── 50Hz 关节编码器 q_t^leader (14 维) ──► 底层 PID 伺服 ──► 从臂关节 q_t^follower (14 维)
                                                                  │
             4 × Intel RealSense D405 全局快门 RGB-D (顶视 + 虫眼仰视 + 左右腕部, 848×480 @ 50Hz)
                                                                  │
                                                                  ▼
             ROS 2 标准化时间同步录制管线 ◄───► 系统辨识对齐的 MuJoCo Menagerie 物理仿真模型
```

### 1. 微型直线导轨（Linear Rail）平行夹爪与力传递改善

ALOHA 2 彻底砍掉了主从两端的四连杆剪刀滑块机构，改为**工业微型滚珠直线导轨 + 齿形带/滑轮（Belt-and-Pulley）直驱结构**：
- **主端人体工学减阻**：操作员手指直接推动沿精密金属导轨平移的符合手掌解剖曲率的指环滑块，消除了剪刀铰链处的侧向卡滞力矩（Binding Torque），使主端开启驱动力从 **$14.68\text{ N}$ 降至 $0.84\text{ N}$**（仅相当于轻按机械键盘按键的力度）。
- **从端高刚度顺应手指**：从端夹爪采用 3D 打印**碳纤维增强尼龙（Carbon-Fiber Nylon）**一体成型并贴覆高耐磨防滑胶带，在保持指尖适当结构柔顺性（防止刚性碰撞撞碎玻璃器皿）的同时大幅减少传动力损失，使指尖最大闭合力从 **$12.8\text{ N}$ 提升至 $27.9\text{ N}$**（增幅 $+118\\%$），传动摩擦降低还同步缩短了从臂夹爪跟随主臂快速开合的相位延迟。

### 2. 龙门悬臂被动重力补偿（Passive Gravity Compensation）与力矩算例

为什么不用电机主动输出反向重力矩（软件主动重力补偿）？因为低成本 Dynamixel 舵机在高减速比齿轮箱下做力矩透传会产生明显的齿槽顿挫感与高频热噪声，且长期通电发热会导致扭矩衰减。

ALOHA 2 在主臂上方搭建了独立的 $20 \times 20\text{ mm}$ 工业铝型材悬臂龙门架，利用商用现货**可调弹簧卷收平衡器（Adjustable Hanging Retractors，类似工厂悬挂气动工具的恒力拉索器）**通过柔性吊绳向上提拉主臂肘/腕连杆重心。设主臂在关节角 $q \in \mathbb{R}^6$ 下的重力雅可比力矩为 $G(q)$、悬索向上拉力向量为 $\mathbf{F} _ {\text{ret}}(q)$、悬索挂载点雅可比矩阵为 $J _ {\text{ret}}(q)$、关节静摩擦与阻尼力矩为 $\tau _ {\text{fric}}(\dot{q})$，操作员手腕实际承受的负载力矩为：

$$\tau _ {\text{human}}(q, \dot{q}) = G(q) - J _ {\text{ret}}^{\top}(q) \mathbf{F} _ {\text{ret}}(q) + \tau _ {\text{fric}}(\dot{q})$$

#### 最小手算算例（主臂前伸工况与连续采数做功对比）

以主臂前伸水平作业姿态为例：前臂加夹爪等效质量 $m _ {\text{eff}} \approx 0.65\text{ kg}$，质心距肩俯仰轴力臂 $L_c = 0.25\text{ m}$，重力加速度 $g = 9.8\text{ m/s}^2$：
1. **无配重静态重力矩**：$G _ {\text{shoulder}} = m _ {\text{eff}}   g   L_c = 0.65 \times 9.8 \times 0.25 \approx 1.59\text{ N}\cdot\text{m}$；
2. **一代橡皮筋老化失配**：初始调至补偿 $80\\%$（即 $1.27\text{ N}\cdot\text{m}$），但乳胶经数千次拉伸发生应力松弛后拉力衰减约 $35\\%$，残余补偿仅 $0.83\text{ N}\cdot\text{m}$，操作员需持续手托 $1.59 - 0.83 = 0.76\text{ N}\cdot\text{m}$ 悬臂力矩；
3. **ALOHA 2 悬吊卷收器 + 新夹爪单次抓取做功**：金属卷簧平衡器在工作行程内维持近似恒定拉力 $F _ {\text{ret}} \approx 6.0\text{ N}$（挂载点力臂 $0.25\text{ m}$，提供 $1.50\text{ N}\cdot\text{m}$ 稳定向上力矩），残余悬臂力矩压至 $< 0.10\text{ N}\cdot\text{m}$。再看手指捏合做功：设单次开合行程 $\Delta d = 0.04\text{ m}$，每条示范开合 5 次，连续采集 $200$ 条示范（共 $1000$ 次开合），一代操作员单手拇指累积机械做功 $W_1 = 1000 \times 14.68\text{ N} \times 0.04\text{ m} = 587.2\text{ J}$；ALOHA 2 降至 $W_2 = 1000 \times 0.84\text{ N} \times 0.04\text{ m} = 33.6\text{ J}$——**手指肌肉累积机械负担直降 $94.3\\%$**，且全程无外框遮挡桌面侧方视线。

### 3. Intel RealSense D405 全局快门视觉栈与标准化机架

ALOHA 2 将 4 路相机（顶视 Overhead、桌前仰视 Worm's-eye、左右手腕 Left/Right Wrist）全部替换为专为亚毫米至近距检测设计的 **Intel RealSense D405**：
- **消除卷帘畸变与近距失焦**：D405 采用**全局快门（Global Shutter）**立体图像传感器，最佳深度测量范围恰为 **$7\text{--}50\text{ cm}$**（手腕相机距指尖仅约 $10\text{--}15\text{ cm}$，普通深度相机如 D435 在 $< 30\text{ cm}$ 会跌入深度盲区），以 **$848 \times 480$ 分辨率、$50\text{ Hz}$** 同步输出对齐的 RGB 与亚毫米级立体深度流。
- **紧凑体积避碰与跨机台外参锁定**：D405 本体仅 $42 \times 42 \times 23\text{ mm}$、重 $60\text{ g}$，搭配定制低剖面腕部支架，彻底解决了旧款宽体 Logitech 摄像头在双臂交叉穿孔或探入狭窄容器时互相磕碰的问题；顶视与仰视相机锁死在 CNC/铝型材刚性定位槽上，保证 10 台以上 ALOHA 2 组成采集阵列时像素坐标系高度一致。

### 4. 系统辨识（System Identification）对齐的 MuJoCo 仿真模型

为打通 Sim-to-Real 预验证闭环，团队构建了精确复刻几何网格、碰撞体与 D405 相机内参/视场角的官方 **MuJoCo Menagerie** 模型，并通过真机激励轨迹拟合出物理动力学参数。在 MuJoCo 关节空间动力学方程中：

$$\big(M(q) + \text{diag}(\mathbf{I} _ {\text{arm}})\big)\ddot{q} + C(q, \dot{q})\dot{q} + G(q) + \mathbf{B}\dot{q} + \boldsymbol{\tau} _ {\text{loss}}(\dot{q}) = K_p \big(q^{\text{cmd}} - q\big) - K_d \dot{q}$$

团队在真机各关节采集阶跃与正弦扫频轨迹，通过最小化仿真轨迹 $q^{\text{sim}} _ {1:T}$ 与真机编码器轨迹 $q^{\text{real}} _ {1:T}$ 的序列残差，联合辨识出等效转子转动惯量（Armature $\mathbf{I} _ {\text{arm}}$）、关节粘性阻尼系数 $\mathbf{B}$、库仑干摩擦损耗 $\boldsymbol{\tau} _ {\text{loss}}$ 以及比例-微分增益 $(K_p, K_d)$，使同一套 [ACT](/papers/act-aloha/) 或 [Diffusion Policy](/papers/diffusion-policy/) 控制器在仿真与真机之间具备一致的过冲与稳态跟踪特性。

---

## 关键实验与消融

作为面向社区规模化数据基建的硬件与系统技术报告，论文围绕**主从力学指标、机械耐久度与高难度精细接触任务实测**给出了一代与二代的核心对照：

### 1. ALOHA 1 vs ALOHA 2 核心工程参数对照表

| 工程指标 | ALOHA 1 (RSS 2023) | ALOHA 2 (2024 Tech Report) | 工程收益与物理实质 |
| --- | --- | --- | --- |
| **主臂夹爪开启驱动力** | **$14.68\text{ N}$** | **$0.84\text{ N}$** | 降阻 **$17.5\times$**，根治操作员连续采数数小时的手指痉挛疲劳 |
| **从臂指尖最大夹持力** | **$12.8\text{ N}$** | **$27.9\text{ N}$** | 夹持力提升 **$2.18\times$**，解锁重物提拉、紧配拔插与拧盖 |
| **夹爪传动与材料** | PLA 打印剪刀四连杆 | **微型金属直线导轨 + 碳纤维尼龙** | 消除铰链空程（Backlash）与零件高频断裂，降低跟随延迟 |
| **主臂重力平衡方案** | 连杆绑扎乳胶橡皮筋 | **铝型材顶架 + 可调弹簧悬挂平衡器** | 消除弹性老化漂移，支持全天候多班次免维护舰队运行 |
| **多视角相机规格** | $4 \times$ Logitech C922x（卷帘 RGB，$640 \times 480$） | **$4 \times$ RealSense D405（全局快门 RGB-D，$848 \times 480$）** | 消除高速运动模糊，补齐 $7\text{--}50\text{ cm}$ 近距深度并缩小腕部防撞体积 |
| **软件与物理仿真栈** | ROS 1 脚本，无对齐物理仿真 | **ROS 2 ($50\text{ Hz}$) + 系统辨识 MuJoCo 模型** | 标准化跨实验室数据合并，支持仿真预训练与算法快速迭代 |

### 2. 新增高难度精细双臂任务与舰队级吞吐验证

依托 $27.9\text{ N}$ 夹持力、无空程导轨与 D405 近距高清视野，ALOHA 2 在真机遥操与策略学习评测中成功跑通了一代硬件极易打滑或遮挡失败的复杂任务群：
- **大负载与高摩擦接触**：拧开紧固塑料瓶盖、拔插工业卡扣、双臂倾倒液体与重锅搬运（不再因 $12.8\text{ N}$ 夹持上限脱手）；
- **亚毫米级软硬协同操作**：旋开并盖紧隐形眼镜护理盒、捆扎金属扭结线（Twist Tie）、拉合悬空衣物拉链、精细拼装乐高积木与穿针引线；
- **舰队级持续采集稳定性**：在 Google DeepMind 与合作高校部署的多机台采集阵列上，ALOHA 2 支撑非专家采集员进行单班次数小时的连续高吞吐示范录制而无需频繁停机更换断裂连杆或重绑橡皮筋，直接成为后续 ALOHA Unleashed 与 [$\pi_0$](/papers/pi0/) 等大规模双臂基础模型的标准主力采数台。

---

## 失效边界与工程代价

1. **固定桌面工作空间与 $750\text{ g}$ 臂体额定负载上限**：从臂仍沿用 ViperX 300 的 Dynamixel 舵机本体，整臂连续额定有效载荷依然受限于 $750\text{ g}\text{--}1\text{ kg}$ 量级（指尖夹得紧不等于肩肘舵机抬得起几公斤重物），且无移动底盘，无法覆盖跨房间家务（需配合 [Mobile ALOHA](/papers/mobile-aloha/)）。
2. **纯位置映射仍缺高频显式六维力环与多指自由度**：平行双指导轨夹爪虽有碳纤维尼龙被动柔顺与主从位置差隐式力控，但面对需要指内滚动（In-hand Reorientation，如单手转魔方、使用剪刀剪复杂曲线）的灵巧操作，仍受限于 1-DoF 平行开合几何（需转向 [AnyTeleop](/papers/anyteleop/) 或 [DexCap](/papers/dexcap/) 多指路线）。
3. **整机约 2 万美元门槛与场地固定绑定**：相比 [UMI](/papers/umi/)（371 美元手持夹爪即可出门进千家万户厨房采数），ALOHA 2 每一路并行采集都必须独占一整套 4 机械臂铝型材台架（占地约 $1.2\text{ m} \times 0.8\text{ m}$），难以低成本扩展到野外非结构化真实家庭环境。
4. **MuJoCo 接触仿真的残余物理鸿沟**：系统辨识精准对齐了自由空间与轻接触下的关节轨迹，但对于拉链齿啮合、柔性布料摩擦与流体动力学，刚体仿真与真机之间仍存在显著 Sim-to-Real 差距。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md) 第 2 节硬件基建演进，以及 [Ch21: 具身数据集与基准](../guide/ch21-datasets.md) 中标准化真机采数平台设计。
- **同族演进对照**：一代 [ACT / ALOHA](/papers/act-aloha/) 验证了“低成本同构关节映射 + 动作分块”可行；[Mobile ALOHA](/papers/mobile-aloha/) 向纵向加装差速移动底盘扩展空间范围；**ALOHA 2** 则向横向深耕人体工学、夹持刚度、D405 全局快门与跨机台标准化，把研究原型打磨成支撑 [$\pi_0$](/papers/pi0/) 级基础模型的工业化采数母机。
- **异构路线互补**：与免机器人在场的 [UMI](/papers/umi/)（便携野外采数）和单臂大规模泛化数据集 [DROID](/papers/droid/)（7.6 万条 Franka 轨迹）共同构成现代机器人模仿学习的三大主流真机数据供给范式。

---

## 原文信息

```bibtex
@techreport{aloha2team2024,
  title       = {ALOHA 2: An Enhanced Low-Cost Hardware for Bimanual Teleoperation},
  author      = {Aldaco, Jorge and Armstrong, Travis and Baruch, Robert and Bingham, Jeff and Chan, Sanky and Draper, Kenneth and Dwibedi, Debidatta and Finn, Chelsea and Florence, Pete and Goodrich, Spencer and others},
  institution = {Google DeepMind and Stanford University},
  year        = {2024},
  note        = {arXiv:2405.02292},
  url         = {https://arxiv.org/abs/2405.02292}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2405.02292](https://arxiv.org/abs/2405.02292)
- **开源 CAD / BOM / 装配手册与 MuJoCo 模型**：[https://aloha-2.github.io](https://aloha-2.github.io)
