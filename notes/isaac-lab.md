---
title: Isaac Lab
slug: isaac-lab
topic: sim
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2511.04831'
venue: arXiv
year: 2025
era: frontier
num: 107
generated_at: 2026-07-01T00:00:00.000Z
---

# Isaac Lab：基于 OpenUSD 与 GPU 张量直通的多模态机器人学习统一框架

## 一句话总结（TL;DR）

Isaac Lab（arXiv:2511.04831）打通了 Isaac Gym 的零 CPU 拷贝 PhysX 5 GPU 张量动力学与 Isaac Sim 的 OpenUSD 场景及平铺批量光线追踪渲染（Tiled Rendering），提供模块化 Manager-based 与极致性能 Direct 双工作流，并内置通信延迟与电机转矩-转速饱和执行器模型，支撑四足、人形与灵巧手百万级 SPS 训练及零样本真机部署。

## 场景与核心痛点

2021 年发布的 [Isaac Gym](/papers/isaac-gym/) 彻底改写了强化学习控制的速度上限——把数千个机器人的刚体动力学与 PyTorch 策略网络同时锁在一块 GPU 显存里，单卡几分钟就能训好四足机器狗盲走。然而，随着具身智能从“纯本体盲走”迈向“带多路 RGB-D 相机、激光雷达与触觉的多模态全身移动操作”，前代架构暴露出三道严重割裂的工程鸿沟：

1. **高速物理与高保真感知长期分家**：Isaac Gym 自带的简易光栅化查看器既不支持基于物理的光线追踪材质（PBR）、软阴影与复杂室内铰接场景合成，也缺乏丰富的激光雷达与接触力传感器；反过来，功能完备的 Omniverse Isaac Sim 早期以工业数字孪生与单实例 ROS 仿真为中心，每次步进频繁经过 Python 与 CPU 侧的 USD 场景图遍历，吞吐掉回百帧级，根本喂不饱强化学习。
2. **多环境并行相机在几十路时直接爆显存（OOM）**：在视觉策略或师生蒸馏（Teacher-Student Visual Distillation）训练中，如果按传统图形接口为每个并行环境单独分配一个独立的 USD 相机视口缓冲（Render Product），显存与渲染管线状态开销随环境数线性暴增——实测超过约 **48 个并行相机环境**即触发显存溢出崩溃，无法与动辄 4,096 环境的 GPU 物理引擎对齐。
3. **理想 PD 力矩假设导致真机高频震颤翻车**：物理引擎默认把关节当成无延迟、无摩擦、无限功率的理想比例-微分（PD）弹簧。但在真实硬件（如 ANYmal 四足、Unitree H1/G1 人形或 Allegro 灵巧手）上，EtherCAT/CAN 总线存在 $5\text{ ms} \sim 20\text{ ms}$ 传输延迟，减速器有静摩擦死区，直流无刷电机在高速摆腿时会受反电动势限制出现严重的转矩衰减——忽略这些非线性硬件特性的仿真策略一上真机就会激发剧烈高频自激振荡。

Isaac Lab（由早期 Orbit 框架全面重构升级而来）正是为了在同一套开源底座里把**“OpenUSD 复杂场景合成 + 零 CPU 拷贝百万 SPS 物理 + 千路并行 GPU 平铺相机渲染 + 高保真执行器硬件建模”**彻底捏合在一起。

## 方法拆解

Isaac Lab 构建在 NVIDIA Omniverse、PhysX 5 与 Warp 核函数之上，核心数据流从头到尾驻留在 GPU 显存张量中：

```text
[OpenUSD 统一资产层: URDF/MJCF 导入 → 单个主模板 Prim ──(GridCloner 显存实例化克隆)──► N_env 个并行环境]
        │
        ▼
┌─────────────────── 双模式环境编排层 (按研究阶段自由选型) ───────────────────┐
│ • Manager-based 工作流: Observation / Action / Reward / Event(域随机化) 解耦 │
│ • Direct 工作流: 单类融合 JIT 张量算子直写奖励与重置 (较模块化仅快约 ~3.5%)   │
└───────────────────┬─────────────────────────────────────────────────────────┘
                    │ 期望动作张量 a_t ∈ R^{N_env × n_a} (全程驻留 cuda:0)
                    ▼
┌─────────────────── 多速率 GPU 物理与传感器异步直通管线 ─────────────────────┐
│ ① 执行器动力学层 (每物理子步 Δt_phys, 如 200~1000 Hz):                      │
│     动作环形延迟缓冲 (Delayed PD) + 四象限电机转矩-转速饱和裁剪 + 齿轮摩擦  │
│ ② PhysX 5 GPU 张量内核: 零 CPU 拷贝原地更新广义坐标 (q, dq) 与接触力张量 F_c│
│ ③ 异构传感器降采样调度 (每隔 d 个物理步唤醒一次, 如相机 30 Hz):             │
│     • TiledCamera: N_env 路视口拼成单张大帧缓冲纹理一次 RTX 光追/光栅化出图 │
│     • NVIDIA Warp Ray-Caster: 纯 GPU 网格射线投射秒级生成数千路地形高程/LiDAR│
└───────────────────┬─────────────────────────────────────────────────────────┘
                    │ 观测与奖励 CUDA 张量零拷贝直喂 RSL-RL / SKRL / RL-Games
                    ▼
          [单机多卡 / 多节点 DDP 线性扩展 ──► 零样本真机部署]
```

### 1. OpenUSD 显存克隆与零 CPU 拷贝 PhysX 5 张量直通

为兼顾复杂场景资产互通与并行速度，Isaac Lab 采用 **OpenUSD** 作为唯一场景中间表示（原生支持从 URDF、MJCF 导入机器人与铰接家具），但在初始化阶段通过 **`GridCloner` 显存级实例化克隆**：只在内存中解析一次机器人的几何网格与材质拓扑，随后在 GPU 物理与渲染空间内复制出 $N _ {\text{env}}$（如 $4,096$ 或 $16,384$）份独立状态槽位。

进入训练循环后，Python 层完全退出逐环境循环，直接持有指向 PhysX 5 CUDA 显存缓冲区的 PyTorch 张量视图（Zero-Copy Tensor Views）：
- 根节点全局位姿与速度张量：`[N_env, 13]`（三维位置、四元数姿态、线速度、角速度）；
- 关节广义位置与速度张量：`[N_env, n_q]` 与 `[N_env, n_v]`；
- 刚体净接触力张量：`[N_env, n_bodies, 3]`（用于检测足端触地或违规碰撞）。

策略网络推理出的动作张量在 GPU 上原地写回 PhysX 执行器缓冲，全程**零 PCIe 主机-设备数据搬运**。同时支持**多速率异步仿真（Multi-Rate Simulation）**：设底层物理积分频率为 $f _ {\text{phys}} = 200\text{ Hz}$（步长 $5\text{ ms}$），控制策略按降采样倍数 $d _ {\text{ctrl}} = 4$ 以 $50\text{ Hz}$ 决策，IMU 按 $200\text{ Hz}$ 采样，而重负载的 RGB-D 相机按 $d _ {\text{cam}} = 8$ 以 $25\text{ Hz}$ 刷新，彻底杜绝低频重传感器拖慢高频刚体接触积分。

### 2. 平铺批量渲染（Tiled Rendering）与显存吞吐账本

为什么传统 USD 相机开到 48 个环境就崩溃，而 Isaac Lab 的 **`TiledCamera`** 能在单卡上跑通上千个并行视觉环境？

传统管线为每个环境单独创建独立的渲染上下文、交换链、光线追踪加速结构视图与后处理缓冲，不仅产生 $N _ {\text{env}}$ 次重复的 CPU 渲染指令提交（Draw Call Overhead），每套独立管线的固定显存底座还会迅速耗尽 24 GB 至 48 GB 显存。

`TiledCamera` 利用 Omniverse RTX 原生平铺接口，将 $N _ {\text{env}} = R \cdot C$ 个独立位姿与内参的子相机，在显存中拼成**唯一一张超大主帧缓冲纹理（Master Framebuffer Render Product）**，分辨率为 $(R \cdot H) \times (C \cdot W)$。GPU 渲染器只需执行**单次批量渲染遍历（Single Render Pass，可自由切换高速光栅化或照片级 RTX 路径追踪）**，随后在 CUDA 显存内做一次零拷贝张量步长重排（View / Permute），即可直接切出形状为 `[N_env, H, W, C_ch]` 的 PyTorch 视觉观测张量；对于不需要颜色纹理的激光雷达与足式地形高程图，则进一步提供基于 **NVIDIA Warp** 编写的纯 CUDA 射线投射器（`RayCaster`），在数千并行环境下依然保持数十万 SPS。

**最小手算账本（TiledCamera 显存占用与多速率渲染算力节省核算）**：
假设在单张 24 GB 显存工作站显卡上并行训练 $N _ {\text{env}} = 1024$ 台带腕部 RGB-D 相机的机械臂，单相机分辨率设为 $H \times W = 128 \times 128$，输出 4 通道（RGB `uint8` 占 3 字节 + Depth `float32` 占 4 字节，或统一转为 `float32` 共 4 通道 × 4 字节 = 16 字节/像素）：
1. **平铺主纹理尺寸与纯观测张量显存账**：取平铺网格 $R = 32, C = 32$（$32 \cdot 32 = 1024$），单张主纹理像素尺寸仅为 $(32 \cdot 128) \times (32 \cdot 128) = 4096 \times 4096$（恰为现代 GPU 硬件光栅器最擅长处理的单个 4K 级纹理！）。单帧全部 1,024 路 `float32` RGB-D 张量的净显存占用为：

$$M _ {\text{obs}} = N _ {\text{env}} \cdot H \cdot W \cdot 16\text{ B} = 1024 \cdot 128 \cdot 128 \cdot 16\text{ B} = 268,435,456\text{ B} = 256\text{ MiB}$$

仅占 24 GB 显存的 **1.04%**！对比传统独立视口每路动辄数百 MB 管线上下文开销（48 路即突破 20 GB OOM），平铺单纹理彻底打消了固定管线开销。
2. **多速率调度渲染调用削减账**：若物理引擎为防止薄壁穿模运行在 $f _ {\text{phys}} = 240\text{ Hz}$，而真实工业相机帧率为 $f _ {\text{cam}} = 30\text{ Hz}$（降采样因子 $d = \frac{240}{30} = 8$）。开启多速率异步调度后，每推进 8 个物理积分步才触发 1 次 4K 平铺纹理渲染，直接砍掉 **87.5%** 的无效像素着色开销，同时让策略天然适应真实相机相对关节编码器的异步采样延迟。

### 3. Manager-based 与 Direct 双工作流设计

针对机器人社区长期争论的“代码高复用模块化”与“单文件极致速度”之争，Isaac Lab 同时提供两套互操作范式：
- **`ManagerBasedRLEnv`（管理器模块化工作流）**：将马尔可夫决策过程（MDP）拆解为独立强类型管理器——`ObservationManager`（自动拼接噪声注入与多模态归一化）、`ActionManager`（映射关节位置/速度/逆运动学增量）、`RewardManager`（分项记录各奖励权重诊断日志）、`TerminationManager` 以及 **`EventManager`**（统一接管回合重置随机化 `reset`、训练期定时外力推搡 `interval` 与启动期物理质量摩擦扰动 `startup`）。换用不同型号四足或人形机器人时，只需替换机器人配置项即可复用整套崎岖地形与域随机化代码。
- **`DirectRLEnv` / `DirectMARLEnv`（直通紧凑工作流）**：延续 [Isaac Gym](/papers/isaac-gym/) 风格，在单个环境类内把重置、观测与奖励写成融合的 PyTorch `@torch.jit.script` 或 Warp 函数，省去管理器多层 Python 字典分发与细碎 CUDA 核函数启动开销，适合追求极限吞吐的超轻量单任务或多智能体博弈。

### 4. 高保真非线性执行器模型（延迟 PD + 直流电机转矩-转速饱和）

为了消除 Sim-to-Real 控制鸿沟，Isaac Lab 将关节驱动从物理引擎内置的理想弹簧抽象为可插拔的 **`ActuatorBase`** 模块，覆盖三层真实硬件非线性：

1. **离散通信环形延迟缓冲（Delayed PD）**：设总线与驱动板往返延迟跨越 $k _ {d} \in [k _ {\min}, k _ {\max}]$ 个物理子步（每个回合随机采样以做延迟域随机化），第 $t$ 步实际送入电机控制器的指令不是当前策略输出 $\mathbf{q} _ {t} ^ {\text{des}}$，而是历史缓冲 $\mathbf{q} _ {t - k _ {d}} ^ {\text{des}}$：

$$\boldsymbol{\tau} _ {t} ^ {\text{raw}} = \mathbf{K} _ {p} \odot \left( \mathbf{q} _ {t - k _ {d}} ^ {\text{des}} - \mathbf{q} _ {t} \right) + \mathbf{K} _ {d} \odot \left( \dot{\mathbf{q}} _ {t - k _ {d}} ^ {\text{des}} - \dot{\mathbf{q}} _ {t} \right) + \boldsymbol{\tau} _ {t - k _ {d}} ^ {\text{ff}}$$

2. **四象限直流无刷电机转矩-转速包络裁剪（DC Motor Torque-Speed Curve）**：真实准直驱关节电机在低速区受最大绕组电流限制（峰值堵转力矩 $\tau _ {\max}$），一旦关节角速度 $|\dot{q}|$ 越过拐点转速 $\dot{q} _ {\text{corner}}$，反电动势抵消母线电压，可用输出上限随转速升高线性跌落至空载极速 $\dot{q} _ {\max}$ 处的零力矩。以同向加速象限（$\dot{q} > 0$）为例，动态力矩上限 $\tau _ {\text{lim}}(\dot{q})$ 为：

$$\tau _ {\text{lim}}(\dot{q}) = \tau _ {\max} \cdot \text{clip}\left( \frac{\dot{q} _ {\max} - \dot{q}}{\dot{q} _ {\max} - \dot{q} _ {\text{corner}}}, \, 0, \, 1 \right)$$

再经电机最大持续力矩限幅与减速器库仑静摩擦 + 粘滞阻尼损耗 $\tau _ {\text{fric}} = \mu _ {c} \tanh(\beta \dot{q}) + \mu _ {v} \dot{q}$ 扣减后，才是最终施加给连杆的真实物理力矩 $\boldsymbol{\tau} _ {t} ^ {\text{applied}} = \text{clip}(\boldsymbol{\tau} _ {t} ^ {\text{raw}}, -\boldsymbol{\tau} _ {\text{lim}}, \boldsymbol{\tau} _ {\text{lim}}) - \boldsymbol{\tau} _ {\text{fric}}$。

**最小手算对比（为何理想 PD 策略在真机高速迈腿时会摔倒）**：
取某人形机器人髋俯仰准直驱电机参数：峰值力矩 $\tau _ {\max} = 60\text{ N}\cdot\text{m}$，拐点角速度 $\dot{q} _ {\text{corner}} = 8\text{ rad/s}$，空载最高转速 $\dot{q} _ {\max} = 20\text{ rad/s}$，比例增益 $K _ {p} = 80\text{ N}\cdot\text{m/rad}$。
当机器人在跑步摆腿瞬间角速度达到 $\dot{q} = 17\text{ rad/s}$，策略试图下发偏差为 $0.75\text{ rad}$ 的大跨步指令：
- **理想 PD 仿真器**会直接输出 $\tau = 80 \cdot 0.75 = 60\text{ N}\cdot\text{m}$ 的满额推力，让策略误以为高速下依然拥有巨大加速余量；
- **真实电机与 Isaac Lab `DCMotor` 模型**算出的物理可用上限仅为 $\tau _ {\text{lim}}(17) = 60 \cdot \frac{20 - 17}{20 - 8} = 60 \cdot 0.25 = 15\text{ N}\cdot\text{m}$（**缩水了 75%！**），再叠加 $15\text{ ms}$（$200\text{ Hz}$ 下 $k _ {d} = 3$ 步）的总线延迟，理想 PD 训出的激进策略在真机上一迈腿就会因力矩严重亏空而踏空跪地，而在带 `DCMotor` + `DelayedPD` 模型中训练的策略会自动学会提前在低速高扭矩区间发力摆腿。

## 关键实验与消融

### 1. 大规模状态与多卡并行吞吐基准（原论文 Section 4.1）

作者在工作站与数据中心 GPU（涵盖 NVIDIA L40、GeForce RTX 5090 及 8 × RTX Pro 6000 多卡集群）上评测了完整强化学习训练闭环（含物理步进 + 观测奖励计算 + PPO 网络前向反向更新）的吞吐表现：

| 评测任务 / 实验维度 | 硬件与并行环境规模 | 实测训练吞吐 / 性能结论 | 关键工程归因 |
| :--- | :--- | :---: | :--- |
| **Franka 机械臂开抽屉（`Franka-Cabinet`）** | 8 × RTX Pro 6000（16,384 并行环境） | **突破 1,600,000 FPS（160 万 SPS）** | 全广义坐标铰接张量驻留显存 + 多卡 DDP 近线性扩展 |
| **灵巧手-臂协同抓取（`DextrAH` 教师策略）** | 8 × RTX Pro 6000（16,384 并行环境） | **突破 900,000 FPS（90 万 SPS）** | 复杂多指接触力学下仍维持近百万步/秒采样 |
| **`Direct` vs `Manager-based` 工作流对比** | 单卡 `ANYmal` 崎岖地形四足行走 | `Direct` 仅比 `Manager` **快约 3.5%** | CUDA 图与向量化管理器将模块化抽象损耗压至可忽略水平 |
| **1 卡至 32 卡分布式扩展曲线** | `ANYmal` 运动控制与机械臂操作 | **1 至 32 GPU 近似线性吞吐加速** | 每卡独立运行本地 PhysX 实例，仅在 PPO 梯度步执行 All-Reduce |

这一结果给出了清晰的工程选型依据：在绝大多数接触复杂或带外部传感器的机器人任务中，物理与渲染占主导，`Manager-based` 带来的约 3.5% 调度开销完全值得换取高度解耦的代码复用；仅在超轻量级纯算术状态控制任务上才需退回 `Direct` 模式压榨极限帧率。

### 2. TiledCamera 批量视觉渲染扩展与多本体真机部署（Section 4.2 & Section 5）

- **并行相机显存墙突破（Section 4.2 / Figure 17）**：对比原生独立 USD 相机（Naive USD Camera）与 `TiledCamera` 随并行环境数增长的曲线，原生独立相机在扩展至 **48 个并行环境以上时直接触发 OOM 显存崩溃**；而 `TiledCamera` 通过单帧缓冲平铺合并，在单张 GPU 上平稳扩展至**数千个并行视觉环境**，使端到端 RGB-D 视觉强化学习与在线师生视觉蒸馏（如 `DextrAH-G` 灵巧手纯深度/彩色视觉抓取）无需落盘离线数据集即可一气呵成。
- **跨构型零样本真机迁移（Sim-to-Real 验证）**：论文在多类高动态真实硬件上验证了执行器建模与传感器随机化的必要性：
  - **四足与双足人形全身运动（[ANYmal](/papers/anymal/) 系列、Unitree H1 / G1 等）**：结合 Warp `RayCaster` 高程图感知、执行器通信延迟缓冲、质量质心扰动与定时随机外力推搡，单卡分钟至十几分钟内训出的策略可零样本部署真机，稳定跨越楼梯、碎石与突发踢踹；对比消融证实，去掉执行器延迟与电机饱和曲线的理想 PD 策略在真机硬件上普遍出现高频关节抖动甚至失稳摔倒。
  - **多指灵巧手-臂操作（Allegro Hand / Shadow Hand）**：依托 GPU 大规模接触采样与 `TiledCamera` 深度噪声仿真，策略从仿真特权教师平滑蒸馏至纯腕部/第三视角相机学生网络，在真实桌面杂物中完成任意姿态物体的连续灵巧抓握与手内重定向。

## 失效边界与工程代价

1. **深度绑定 NVIDIA 软硬件闭环与高启动开销**：Isaac Lab 底层强依赖 NVIDIA GPU（CUDA）、专有 Omniverse Kit 运行时与 PhysX 5 内核，既无法在 AMD GPU、Apple Silicon Mac 或 Google TPU 上原生加速运行，容器镜像体积也高达十余 GB，每次冷启动初始化 Omniverse 扩展插件往往需要 **10 至 30 秒**，在轻量级笔记本快速调试体验上不如一句 `pip install` 即可秒级启动的 [MuJoCo Playground](/papers/mujoco-playground/)。
2. **光线追踪高画质模式下的吞吐断崖**：虽然支持一键从光栅化切换至 RTX 路径追踪（Path Tracing）以缩小真实相机反光与阴影的视觉域鸿沟，但开启多弹射光线追踪后，千环境视觉渲染速率会比纯状态仿真慢 **一至两个数量级**，实战中通常仍需采用“高吞吐物理训特权教师 + 较低并发平铺渲染蒸馏视觉学生”的两阶段折中。
3. **非凸细碎接触与高刚度软体的求解器近似误差**：为保证上万个环境在 GPU 线程束（Warp）中步调一致不阻塞，PhysX 5 采用固定迭代次数的并行时间步求解器（TGS）。在极小公差的精密轴孔装配（如毫米级齿轮啮合、拧紧细牙螺丝）中，凸分解近似与有限求解迭代仍会出现微穿模或接触弹跳；同时在多物理场软体、布料与流固耦合任务集规模上，开源开箱即用的家务任务广度尚不及专攻千项家务的 [BEHAVIOR-1K](/papers/behavior-1k/)。
4. **OpenUSD 资产转换坑点多**：社区现存的开源 URDF 模型转入 OpenUSD 时，常因碰撞过滤组（Collision Filtering）、关节驱动刚度单位换算或父子坐标系惯量对齐不当出现初态自锁炸飞，资产清洗门槛依然存在（参见 [具身 3D 生成综述](/papers/embodied-3d-generation-survey/)）。

## 技术谱系与导读关联

- **纵向直系演进**：[Isaac Gym](/papers/isaac-gym/)（2021，开创 GPU 张量直通并行 RL，但渲染弱、架构封闭）$\to$ Orbit（2023，初步嫁接 Isaac Sim 模块化接口）$\to$ **Isaac Lab**（2025，融合 OpenUSD、`TiledCamera`、`Manager/Direct` 双工作流与精细电机模型，正式成为 NVIDIA 机器人学习统一主力底座）。
- **同代 GPU 并行仿真双雄对标**：与 Google DeepMind 阵营基于 JAX/MJX + Madrona 批量渲染打造的 [MuJoCo Playground](/papers/mujoco-playground/) 形成最直接的技术路线对照——Isaac Lab 胜在 OpenUSD 工业级复杂多房间场景、RTX 光线追踪与大规模多卡分布式（160 万 FPS）生态；MuJoCo Playground 胜在纯开源轻量级安装、广义坐标软接触解析精度与 JAX 自动微分兼容性。
- **专精领域平台互补**：同一 Omniverse / PhysX 5 地基向千项人类家务语义与流体柔体基准延伸的代表是 [BEHAVIOR-1K](/papers/behavior-1k/)；若专注三维点云跨拓扑家具泛化榜单，可结合同样推进了 GPU 并行渲染的 [ManiSkill](/papers/maniskill/)（ManiSkill3 / [SAPIEN](/papers/sapien/)）对照阅读。
- **导读衔接**：执行器建模、域随机化与虚实迁移完整工程清单见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；并行 PPO 采样与策略优化基础见 [Ch16：强化学习基础](../guide/ch16-rl-basics.md)；按机器人构型选仿真器参考 [Ch22：任务指南](../guide/ch22-task-guide.md)。

## 原文信息

- **标题**：Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning
- **作者**：Mayank Mittal, Pascal Roth, James Tigue, Antoine Richard, Octi Zhang, Peter Du, Antonio Serrano-Muñoz, Xinjie Yao, René Zurbrügg, Nikita Rudin, Lukasz Wawrzyniak 等（NVIDIA、ETH Zürich、University of Toronto 等多机构联合团队）
- **发表渠道**：arXiv 技术报告（2025）
- **论文链接**：[arXiv:2511.04831](https://arxiv.org/abs/2511.04831)
- **开源仓库与文档**：[https://isaac-sim.github.io/IsaacLab/](https://isaac-sim.github.io/IsaacLab/)

```bibtex
@article{mittal2025isaaclab,
  title   = {Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning},
  author  = {Mittal, Mayank and Roth, Pascal and Tigue, James and Richard, Antoine and Zhang, Octi and others},
  journal = {arXiv preprint arXiv:2511.04831},
  year    = {2025},
  url     = {https://arxiv.org/abs/2511.04831}
}
```
