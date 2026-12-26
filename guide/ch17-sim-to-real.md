# Ch17: Sim-to-Real——仿真训练与真机部署

> Part 4: 训练与部署基建
> 前置章节：[Ch16: 强化学习基础——PPO / SAC / Reward Shaping](ch16-rl-basics.md)
> 后续章节：[Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet](ch18-multimodal.md)
> [返回目录](README.md)

---

## 17.1 为什么仿真高分策略一上真机就失控？拆解三层现实鸿沟

在 [Ch16](ch16-rl-basics.md) 中我们算过一笔账：用 PPO 从零训练一个连续控制策略往往需要 $10^7 \sim 10^9$ 步交互，只有在物理仿真器里才能在几十分钟内跑完。但如果你在默认参数的仿真器里把四足行走或机械臂抓取训练到 $99\\%$ 成功率，直接把权重拷到真机上运行，最常见的现场画面只有三种：**高频剧烈抖振触发电机过流保护、脚底打滑直接劈叉摔倒、或者夹爪悬在物体旁边空抓**。

仿真器不是真实物理世界的无损镜像，而是为了在微秒级时间内解出微分代数方程而做出的数值近似。**仿真到现实鸿沟（Sim-to-Real Gap）**集中在三个具体的物理层面上：

1. **执行器与低层动力学鸿沟（Actuation & Dynamics Gap）**：
   - 理想仿真器默认“这一帧发出的目标力矩 $\tau _ {\text{cmd}}$ 在下一微秒就精确施加在连杆上”；而真实准直驱电机（QDD）和谐波减速器存在 $5 \sim 25\text{ ms}$ 的总线通信与滤波延迟、齿轮齿隙（Backlash）、静摩擦死区（Stiction Deadzone）、绕组温升导致的转矩常数 $K_t$ 热衰减，以及高速反电动势引起的力矩饱和（Torque-Speed Saturation）。
   - 若仿真里未建模通信延迟，策略就会学出超高增益的瞬时反馈动作；一上真机，迟到 $15\text{ ms}$ 的反馈相位滞后直接把负反馈变成正反馈自激振荡。
2. **非光滑接触与柔性形变鸿沟（Contact & Deformability Gap）**：
   - 真实橡胶脚垫、硅胶指尖、地毯和纸盒在挤压下都是连续弹塑性体，面接触区域内同时存在粘着区与微滑移区（Stribeck 曲线与各向异性摩擦）；而主流刚体仿真器把物体简化为多面体点接触，用单一标量库仑摩擦系数 $\mu$ 近似，极易出现“仿真里靠两个顶点卡死就能拎起瓶子，真机上一碰就滑脱”的伪可行解。
3. **传感器观测鸿沟（Perception Gap）**：
   - 仿真 RGB 渲染缺乏真实CMOS感光噪声、动态范围过曝与快速运动模糊；而双目/结构光深度相机（如 RealSense D435）在遇到透明塑料瓶、黑色吸光橡胶或金属高光倒角时，深度图会出现大片 `0` 值空洞与边缘飞点（Flying Pixels），仿真里的干净 Z-Buffer 深度图对此毫无准备。

要跨过这三道坎，现代机器人工程建立了一套标准化流水线：**高吞吐刚体接触仿真（MuJoCo / Isaac Gym） $\to$ 物理分布域随机化（Domain Randomization） $\to$ 特权信息蒸馏与在线运动适应（Asymmetric Actor-Critic / RMA） $\to$ 现实对齐评测（System Identification / SimplerEnv）**。

---

## 17.2 刚体接触求解与 GPU 并行仿真：MuJoCo vs. Isaac Gym

### 17.2.1 多刚体动力学与接触互补难题

含 $n_v$ 个自由度的多刚体系统在广义坐标 $q$ 与广义速度 $v$ 下的连续时间欧拉-拉格朗日动力学方程为：

$$M(q)\dot{v} + c(q, v) = \tau + J_c(q)^{\top} f_c$$

其中 $M(q) \in \mathbb{R}^{n_v \times n_v}$ 为对称正定惯量矩阵，$c(q, v) \in \mathbb{R}^{n_v}$ 包含科里奥利力、离心力与重力项，$\tau \in \mathbb{R}^{n_v}$ 为关节驱动广义力，$J_c(q) \in \mathbb{R}^{3 n_c \times n_v}$ 为 $n_c$ 个接触点处的接触雅可比矩阵（把关节速度映射到接触局部坐标系的法向与切向相对速度 $v_c = J_c v$），$f_c \in \mathbb{R}^{3 n_c}$ 为待求解的接触反力。

物理接触之所以难解，是因为刚体不可穿透与库仑干摩擦引入了**非光滑非线性互补条件（NCP）**：
- **法向互补约束**：两物体法向间距 $\phi(q) \ge 0$，法向支撑力 $f_n \ge 0$，且不接触时无支撑力：

$$0 \le \phi(q) \perp f_n \ge 0$$

- **切向库仑摩擦锥（Friction Cone）与最大耗散原理**：切向摩擦力合力不超过最大静摩擦阈值 $\mathcal{K} _ \mu = \lbrace (f_n, f_t) : \lVert f_t \rVert_2 \le \mu f_n \rbrace$，且发生滑动（$\lVert v_t \rVert_2 > 0$）时摩擦力方向严格与相对滑动速度反向：$f_t = -\mu f_n \frac{v_t}{\lVert v_t \rVert_2}$。

直接硬解上述离散化 NCP（或把圆锥切成多面棱锥近似为线性互补问题 LCP）面临两大痛点：**NP-hard 组合搜索开销**，以及刚体干摩擦固有的 **Painlevé 悖论**（某些高摩擦倾角下精确刚体方程无解或存在多个不连续跳变解），而且对硬接触分支求逆动力学时往往无解。

### 17.2.2 MuJoCo 的凸优化软接触松弛机制

**MuJoCo（Multi-Joint dynamics with Contact，Todorov, ICRA 2014）** 之所以成为机械臂操作与控制理论研究的基准引擎，核心在于它放弃了“绝对无限刚度”的执念，在接触对偶空间将 NCP 松弛为一个**严格凸的圆锥/二次规划问题（Convex QCQP）**。

记无约束外力引起的自由接触加速度为 $a_0 = J_c M^{-1}(\tau - c) + \dot{J} _ c v$，接触空间表观逆惯量矩阵（Delassus 算子）为 $A = J_c M^{-1} J_c^{\top}$。施加接触力 $f_c$ 后的实际接触帧加速度为 $a_c = a_0 + A f_c$。MuJoCo 引入两项工程设计：
1. **弹簧-阻尼参考加速度 $a _ {\text{ref}}$**：当发生微小穿透（$\phi < 0$）时，指定一个把穿透柔和推回表面的目标恢复加速度 $a _ {\text{ref}} = -b v_c - k \phi$（在 XML 中由 `solref = (timeconst, dampratio)` 参数化时间常数 $\tau_c$ 与阻尼比 $\zeta$）；
2. **对角正则化柔度矩阵 $R \succ 0$**：由接触阻抗参数 `solimp` 决定（阻抗 $d \in (0, 1)$ 越接近 $1$，接触越硬，$R$ 越接近 $0$），使 $A + R$ 恒严格对称正定。

于是每一步接触力求解等价于在精确椭圆/圆形摩擦锥 $\mathcal{K} = \prod _ {i=1}^{n_c} \mathcal{K} _ {\mu_i}$ 上求解如下**唯一全局最优解**的严格凸优化：

$$\min _ {f_c \in \mathcal{K}} \; \frac{1}{2} f_c^{\top} \left( A + R \right) f_c + f_c^{\top} \left( a_0 - a _ {\text{ref}} \right)$$

当无摩擦或完全粘着（未触碰摩擦锥边界）时，直接求导令梯度为零即得闭式线性方程组 $\left(A + R\right) f_c = a _ {\text{ref}} - a_0$，即实际接触加速度满足 $a_c - a _ {\text{ref}} = -R f_c$：当 $R \to 0$ 时还原为硬约束 $a_c = a _ {\text{ref}}$；当 $R > 0$ 时允许与负载成正比的微米级弹性变形，既消除了多点冗余接触时的力分配不定性（比如桌子四条腿同时着地时的静不定问题），又让正向与逆向动力学处处连续可微。

**最小手算算例：MuJoCo 软接触反力与“海绵穿模”边界**
设单自由度夹爪指尖（有效质量 $m = 0.5\text{ kg}$，故 $A = 1/m = 2.0\text{ kg}^{-1}$）以向下速度 $v_c = -0.10\text{ m/s}$ 压入刚性桌面，当前穿透深度为 $\phi = -0.5\text{ mm} = -5 \times 10^{-4}\text{ m}$，外加向下驱动自由加速度 $a_0 = -10.0\text{ m/s}^2$。
- 取默认临界阻尼配置 `solref = (0.02, 1.0)`（即时间常数 $\tau_c = 0.02\text{ s}$，阻尼比 $\zeta = 1.0$）：
  等效刚度系数 $k \approx \frac{1}{d _ {\text{imp}} \tau_c^2}$、阻尼系数 $b = \frac{2}{\tau_c} = 100\text{ s}^{-1}$。取阻抗 $d _ {\text{imp}} = 0.95$，则 $k \approx \frac{1}{0.95 \times 0.0004} \approx 2631.6\text{ s}^{-2}$，正则项 $R = \frac{1 - d _ {\text{imp}}}{d _ {\text{imp}}} A = \frac{0.05}{0.95} \times 2.0 \approx 0.1053\text{ kg}^{-1}$。
- 参考恢复加速度：
  $$a _ {\text{ref}} = -b v_c - k \phi = -100 \times (-0.10) - 2631.6 \times (-5 \times 10^{-4}) = +10.0 + 1.3158 = +11.3158\text{ m/s}^2$$
- 解出法向接触支撑力：
  $$f_n = \frac{a _ {\text{ref}} - a_0}{A + R} = \frac{11.3158 - (-10.0)}{2.0 + 0.1053} = \frac{21.3158}{2.1053} \approx 10.125\text{ N} > 0$$
- **工程调参警示**：若为了在大步长（如 $\Delta t = 10\text{ ms}$）下数值不发散而把 `solref` 时间常数盲目调大到 $\tau_c = 0.2\text{ s}$ 或把阻抗 $d _ {\text{imp}}$ 降到 $0.5$，正则项 $R$ 暴涨至 $2.0$，接触力瞬间腰斩，刚性钢块在仿真里会像踩在厚海绵上一样深陷穿模（Spongy Contact）——策略在仿真里学会“大力挤进物体表面 $5\text{ mm}$ 卡住提起来”，到真机刚性表面上立刻打滑失败。精密接触仿真要求物理积分步长 $\Delta t _ {\text{sim}} \le 2\text{ ms}$（控制周期 $20 \sim 50\text{ ms}$ 内做 $10 \sim 25$ 次物理子步 `substeps`），并保证 $\tau_c \ge 2 \Delta t _ {\text{sim}}$。

### 17.2.3 Isaac Gym / Isaac Lab 的全 GPU 张量直通流水线

传统强化学习训练采用异构分离架构：**多核 CPU 跑物理引擎（MuJoCo / PyBullet） $\leftrightarrow$ PCIe 总线逐帧拷贝状态与动作数组 $\leftrightarrow$ GPU 跑 PyTorch 策略与价值网络**。哪怕动用 $64$ 核 CPU 进程池，每秒总采样步数通常也卡在 $10^4\text{ FPS}$ 量级，且大量时间耗在 Python 进程序列化与 CPU-GPU 内存搬运上。

**Isaac Gym**（Makoviychuk et al., NeurIPS 2021, 核对本地原文 `papers/isaac-gym/paper.md`）及新一代开源模块化框架 **Isaac Lab**（基于 Isaac Sim / PhysX 5）彻底砍掉了 CPU 中转环路：将刚体碰撞检测、TGS（Temporal Gauss-Seidel）接触冲量求解器、关节状态积分与 PyTorch 神经网络**全部驻留在同一张 GPU 显存中**，通过零拷贝 `Tensor API` 把物理引擎底层显存指针直接包装成 PyTorch 张量（例如 `dof_state` 形状为 `(N_envs, N_dofs, 2)`，`root_states` 形状为 `(N_envs, 13)`）。

核对 `papers/isaac-gym/paper.md`（Section 1 & Section 5）在**单张 NVIDIA A100 GPU** 上的实测突破：

| 机器人与任务环境 | 单卡并行环境数 $N _ {\text{envs}}$ | 物理与策略总吞吐（FPS） | 单卡收敛墙钟时间 | 传统 CPU+GPU 集群对比基线 |
|----------------|-------------------------------|-----------------------|----------------|-------------------------|
| **Ant 四足虫奔跑** | $8,192$（PPO horizon $16$） | $\sim 6.0 \times 10^5\text{ steps/s}$ | **$20\text{ s}$** | 单机 CPU MuJoCo 需数十分钟 |
| **ANYmal 四足机器人复杂地形行走** | $4,096$ | $> 1.5 \times 10^5\text{ steps/s}$ | **$< 2\text{ min}$** | CPU 并行训练通常需数小时，训练结果直接零样本迁移真机 |
| **Shadow Hand 24-DoF 灵巧手转魔方**（无 DR 基础版） | $8,192 \sim 16,384$ | $> 1.0 \times 10^5\text{ steps/s}$ | **$35\text{ min}$** | — |
| **Shadow Hand 复现 OpenAI 全套 DR + 非对称 LSTM**（容差 $0.4\text{ rad}$ 连续 $37$ 次成功） | $16,384$ | 全显存零 CPU 瓶颈 | 平均 **$6\text{ h}$**（最佳种子 **$2.5\text{ h}$**） | OpenAI (2019) 用 **$384 \times 16$ 核 CPU 集群 + $8$ 张 V100** 耗时 **$17 \sim 30\text{ h}$** |

除 Isaac Lab 外，近年 **MuJoCo XLA (MJX) / MuJoCo Playground** 也将完整 MuJoCo 凸接触求解器用 JAX/Warp 重写搬上了 GPU；**SAPIEN / ManiSkill3** 在 GPU 并行物理之上补齐了高吞吐并行光栅化/光线追踪渲染与上千件带铰链家具（抽屉、微波炉、门把手）资产；**Habitat 3.0** 则专注于室内三维扫描场景的高帧率移动导航与人机协作仿真。

---

## 17.3 域随机化（Domain Randomization）参数分布设计与系统辨识

既然无法把单套仿真参数调到与真机分毫不差，**域随机化（Domain Randomization, DR，Tobin et al., IROS 2017；Peng et al., ICRA 2018）** 反其道而行之：将单一确定性仿真环境扩展为由物理与视觉域参数向量 $\xi \in \Xi$ 参数化的 **MDP 分布族 $p(\xi)$**，每个回合重置（或每隔固定步数）重新采样一组 $\xi$，求解期望鲁棒回报最大化：

$$\theta^{\ast} = \arg\max _ \theta \; \mathbb{E} _ {\xi \sim p(\xi)} \left[ \mathbb{E} _ {\tau \sim \pi _ \theta, \, P _ \xi} \left[ \sum _ {t=0}^{T-1} \gamma^t R(s_t, a_t) \right] \right]$$

只要真实机器人的物理特性 $\xi _ {\text{real}}$ 落在训练支撑集 $\text{supp}(p(\xi))$ 的高密度区域内，真机在策略眼里就只是“又一个似曾相识的随机训练样本”。

### 17.3.1 物理参数概率分布设计规范（Uniform vs. Log-Uniform）

新手写 DR 最容易犯的数学错误是把所有倍率因子一律写成线性均匀分布 `Uniform[a, b]`。核对 `papers/isaac-gym/paper.md` Appendix A.4.1 **Table 18**（Shadow Hand 真机级物理随机化配置表），不同物理量必须严格匹配对应的概率分布形态：

| 物理参数类别 | Isaac Gym Table 18 设定范围 | 分布类型 | 为什么这样选？（物理与统计机理） |
|------------|---------------------------|---------|-------------------------------|
| **几何尺寸**（物体边长） | 乘法缩放 $\text{Uniform}([0.95, 1.05])$ | 线性均匀 | 加工与视觉测量公差围绕标称值对称小幅波动（$\pm 5\\%$） |
| **连杆与物体质量** | 乘法缩放 $\text{Uniform}([0.5, 1.5])$ | 线性均匀 | 负载增减在标称质量 $\pm 50\\%$ 线性区间变化 |
| **表面摩擦系数 $\mu$** | 乘法缩放 $\text{Uniform}([0.7, 1.3])$ | 线性均匀 | 接触切向反力 $f_t \le \mu f_n$ 对 $\mu$ 呈一阶线性依赖 |
| **关节阻尼系数 $K_d$** | 乘法缩放 **$\text{LogUniform}([0.3, 3.0])$** | **对数均匀** | 跨数量级倍率参数！对数空间对称才能保证“缩小 $3.3$ 倍”与“放大 $3$ 倍”等概率采样 |
| **执行器比例增益 $K_p$** | 乘法缩放 **$\text{LogUniform}([0.75, 1.5])$** | **对数均匀** | 刚度增益决定谐振频率 $\omega_n \propto \sqrt{K_p}$，按比例倍数做对数均匀最合理 |
| **关节零位/限位偏置** | 加法偏置 $\mathcal{N}(0, \, 0.15^2)\text{ rad}$ | 零均值高斯 | 编码器标定零点漂移服从独立小幅对称误差 |
| **重力向量各轴微扰** | 加法偏置 $\mathcal{N}(0, \, 0.4^2)\text{ m/s}^2$ | 零均值高斯 | 等效模拟基座安装倾斜角误差（$0.4 / 9.81 \approx 2.3^\circ$ 倾角标准差） |
| **未建模动力学随机外力** | 触发率 $p \sim \text{LogUniform}[0.1\\%, 10\\%]$，加速度标准差 $1\text{ m/s}^2$，每 $50\text{ ms}$ 按 $0.99$ 衰减 | 脉冲高斯过程 | 迫使策略具备抗突发滑移、线缆拉扯与未知接触扰动的恢复闭环 |

**手算算例：为什么阻尼缩放 $[0.3, 3.0]$ 不能用线性 `Uniform`？**
- 若错误采用线性均匀分布 $\xi \sim \text{Uniform}[0.3, 3.0]$（总区间长度 $2.7$）：采样到欠阻尼侧 $\xi \in [0.3, 1.0]$ 的概率仅为 $\frac{1.0 - 0.3}{3.0 - 0.3} = \frac{0.7}{2.7} \approx 25.9\\%$，而高达 $74.1\\%$ 的训练时间都泡在迟钝的过阻尼环境 $\xi \in (1.0, 3.0]$ 里，期望均值 $\mathbb{E}[\xi] = 1.65 \gg 1$！策略上真机遇到低阻尼灵活关节极易振荡发散。
- 改用对数均匀分布 $\ln \xi \sim \text{Uniform}[\ln 0.3, \ln 3.0] = [-1.204, +1.099]$（总对数长度 $2.303$）：采样落在欠阻尼 $\xi < 1$（即 $\ln \xi < 0$）的概率为 $\frac{1.204}{2.303} \approx 52.3\\%$，与过阻尼侧 $\xi > 1$（$47.7\\%$）几乎严格对半平衡，几何均值 $\exp(\mathbb{E}[\ln \xi]) = \sqrt{0.3 \times 3.0} \approx 0.949 \approx 1$。
- 此外，真机部署**必加通信与执行延迟随机化**：维护一个长度为 $k \in \lbrace 1, 2, 3 \rbrace$ 步的环形动作队列，把策略在 $t$ 步算出的动作延迟 $10 \sim 30\text{ ms}$ 再喂给物理求解器，并在观测上叠加相关偏置噪声（回合内恒定的零漂）与步级高斯白噪声。

### 17.3.2 域随机化的保守边界与 Real-to-Sim 系统辨识（SimplerEnv）

域随机化不是“范围拉得越宽越好”。当随机化区间无限撑大（例如摩擦系数设成 $[0.05, 5.0]$、质量设成 $[0.05, 20.0]\text{ kg}$），无记忆单帧策略 $\pi(a_t \mid o_t)$ 被迫寻找对最极端恶劣情况都不翻车的**最坏情况极小极大解（Minimax Conservative Policy）**：机械臂不敢快速移动、四足机器人永远迈着僵硬的小碎步，甚至导致训练完全无法收敛。

工程上的标准解法是**“先做系统辨识（System Identification）收窄中心，再做适度 DR 兜底方差”**：
1. 在真机上发送一组扫频正弦轨迹或阶跃位置指令，记录真实的关节跟踪曲线 $(q _ {\text{real}}(t), \dot{q} _ {\text{real}}(t))$，用 CMA-ES 或梯度优化拟合仿真器的电机电枢惯量 `armature`、阻尼 `damping`、库仑干摩擦 `frictionloss` 与控制延迟 $\Delta t _ {\text{delay}}$，先把标称误差压到 $10\\%$ 以内，再叠加 $\pm 20\\% \sim 30\\%$ 的 DR。
2. **SimplerEnv（Li et al., CoRL 2024）** 更进一步证明了这种 **Real-to-Sim 对齐对 VLA 评测的价值**：它无需照片级光线追踪，仅通过“绿幕真实背景纹理贴图（Visual Matching） + 真机末端阶跃响应 PD 参数系统辨识”，就在 Google Robot 与 WidowX 仿真中复现出与数千次昂贵真机测试高度一致的模型性能排序（皮尔逊相关系数 $r > 0.9$），让研究者无需真机即可可靠评测 RT-1、Octo 与 OpenVLA 的策略改动。

---

## 17.4 特权信息蒸馏与在线运动适应：RMA 两阶段架构

如果环境参数（如冰面 vs 橡胶地垫、空载 vs 背负 $5\text{ kg}$ 重物）确实跨度极大，怎样才能让机器人**不退化成保守小碎步，而是在走上冰面的零点几秒内立刻识破摩擦变化并切换步态**？

答案是利用**特权信息（Privileged Information）**——诸如精确地面摩擦系数、外部推力矢量、接触点法向反力、负载精确质量与质心偏移等物理量，真机上没有传感器能直接读出，但在仿真器的内存张量里全部是现成的零噪声真值！

### 17.4.1 单阶段非对称 Actor-Critic vs. 两阶段 RMA 在线适应

利用特权信息有两条递进路径：
- **非对称 Actor-Critic（Pinto et al., RSS 2018）**：单阶段训练。Critic 价值网络额外拼入特权向量 $e_t$ 计算低方差优势 $V _ \psi(o_t, e_t)$，而 Actor 仅接收真机可获取的本体/视觉观测 $\pi _ \theta(a_t \mid o_t)$（若配 LSTM/GRU 循环层，也能隐式从历史观测推断环境属性，但端到端联合训练带长历史的 RL 极慢且不稳定）。
- **RMA（Rapid Motor Adaptation，Kumar et al., RSS 2021, arXiv:2107.04034）**：将“学最优条件控制律”与“从历史响应辨识环境隐变量”干净解耦为两阶段，成为当代四足（Unitree A1 / Go1 / ANYmal）与人形机器人 Sim-to-Real 的工业标准模板。

### 17.4.2 RMA 两阶段张量维度与潜外参向量 $z_t$ 推演

以 12 自由度四足机器人（如 Unitree A1，每条腿髋横滚、髋俯仰、膝关节 3 个电机）为例，单步可部署本体状态 $x_t \in \mathbb{R}^{30}$（$12$ 维关节角 $q_t$ + $12$ 维关节角速度 $\dot{q} _ t$ + 机身 IMU 横滚/俯仰角与角速度 + 足端二值接触估计），输出动作 $a_t \in \mathbb{R}^{12}$（送入底层电机高带宽 PD 控制器的目标关节角偏置）：

```
【阶段一：仿真 PPO 强化学习（特权全开，极速收敛）】
  特权环境参数 e_t ∈ R^17 ──► 环境因子编码器 μ (MLP) ──► 潜外参向量 z_t ∈ R^8
  (质量/质心/摩擦/电机强度/地形等)                              │
                                                               ▼
  当前本体状态 x_t ∈ R^30 + 上一动作 a_{t-1} ∈ R^12 ──────► 基础策略 π (MLP) ──► 动作 a_t ∈ R^12

【阶段二：仿真监督回归（冻结 π 与 μ，无需 RL 梯度）】
  过去 50 步历史轨迹 (x_{t-49:t}, a_{t-50:t-1}) ∈ R^{50 × 42}
          │
          ▼
  适应模块 φ (1D-CNN 时序卷积) ──► 预测潜向量 ẑ_t ∈ R^8  ◄── MSE 损失对齐 ── z_t = sg(μ(e_t))

【真机零样本部署：砍掉 e_t 与 μ，双频异步闭环】
  50 步本体-动作环形缓冲区 ──(10~50 Hz)──► φ ──► ẑ_t ──(100 Hz)──► π(x_t, a_{t-1}, ẑ_t) ──► 电机 PD (1 kHz)
```

各阶段精确数学定义与张量流如下：

1. **阶段一（Base Policy + Environmental Factor Encoder）**：
   仿真器每回合随机化 **$17$ 维特权环境向量 $e_t \in \mathbb{R}^{17}$**（包含机身附加质量、质心三维偏移、12 电机扭矩缩放强度、地面摩擦系数、局部地形倾角等）。MLP 环境编码器 $\mu$ 将其非线性压缩为 **$8$ 维潜外参向量（Extrinsics Vector）**：

$$z_t = \mu _ \eta(e_t) \in \mathbb{R}^8$$

   基础策略 $\pi _ \theta$ 接收拼接向量 $[x_t; \, a _ {t-1}; \, z_t] \in \mathbb{R}^{30 + 12 + 8 = 50}$，输出 $12$ 维目标关节位置增量：

$$a_t = \pi _ \theta(x_t, a _ {t-1}, z_t) \in \mathbb{R}^{12}$$

   用 PPO 端到端同时更新 $(\theta, \eta)$。为何不让 $\pi _ \theta$ 直接吃 $17$ 维 $e_t$，而要先压成 $8$ 维瓶颈 $z_t$？因为不同物理参数对运动控制的影响存在冗余耦合（例如“机身变重 $20\\%$”与“电机整体输出力矩衰减 $17\\%$”所需的补偿关节增量几乎同构），压缩到 $8$ 维低维流形能剔除与控制无关的不可辨识分量，防止阶段二强迫学生去猜根本猜不出来的独立分量。

2. **阶段二（Adaptation Module 在策略监督蒸馏）**：
   冻结阶段一训好的 $\pi _ \theta$ 与 $\mu _ \eta$。在同样开启域随机化的仿真环境中，**用学生自己的预测潜向量 $\hat{z} _ t$ 驱动 $\pi _ \theta(x_t, a _ {t-1}, \hat{z} _ t)$ 采集在策略轨迹**（即 DAgger 式展开，覆盖 $\hat{z} _ t$ 预测不准时的过渡状态），训练时序 1D-CNN 适应模块 $\phi _ \omega$ 从过去 **$H = 50$ 步**（在 $50\text{--}100\text{ Hz}$ 下对应过去 $0.5\text{--}1.0\text{ s}$）的状态-动作历史矩阵 $H_t \in \mathbb{R}^{50 \times 42}$ 直接回归教师潜向量：

$$\hat{z} _ t = \phi _ \omega\left(x _ {t-H+1:t}, \, a _ {t-H:t-1}\right) \in \mathbb{R}^8, \quad \mathcal{L} _ {\text{RMA}}(\omega) = \mathbb{E} \left\lVert \hat{z} _ t - \text{sg}\left(\mu _ \eta(e_t)\right) \right\rVert_2^2$$

   这里的物理可辨识性原理其实就是**隐式在线系统辨识**：如果上一刻发出动作 $a _ {t-1}$ 要求右前腿向后蹬地，在粗糙水泥地上机身前移且膝角按预期收敛，而在涂油滑板上足端瞬间向后空滑（关节角速度 $\dot{q} _ t$ 异常飙升而 IMU 前向加速度为零），$50$ 步滑动窗口内的 $(a _ {t-k}, x _ {t-k+1})$ 动力学残差就唯一暴露了当前摩擦与负载所处的潜空间坐标 $z_t$。

3. **可运行 PyTorch 核心结构（RMA 双阶段模块）**：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnvFactorEncoder(nn.Module):
    """阶段一教师编码器 μ: e_t (B, 17) -> z_t (B, 8)"""

    def __init__(self, priv_dim: int = 17, latent_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(priv_dim, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, e_t: torch.Tensor) -> torch.Tensor:
        return self.net(e_t)


class RMABasePolicy(nn.Module):
    """基础运动策略 π: [x_t (30), a_{t-1} (12), z_t (8)] -> a_t (12)"""

    def __init__(self, obs_dim: int = 30, act_dim: int = 12, latent_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim + latent_dim, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x_t: torch.Tensor, prev_a: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, prev_a, z_t], dim=-1))


class AdaptationModule1DCNN(nn.Module):
    """阶段二在线适应模块 φ: 50 步历史 (B, 50, 42) -> z_hat_t (B, 8)"""

    def __init__(self, step_dim: int = 42, latent_dim: int = 8):
        super().__init__()
        self.step_proj = nn.Sequential(nn.Linear(step_dim, 32), nn.ELU())
        # 沿时间维 (B, C=32, T=50) 做三层步长卷积压缩 50 -> 22 -> 9 -> 3
        self.tconv = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=8, stride=2), nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2), nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2), nn.ELU(),
        )
        self.head = nn.Linear(32 * 3, latent_dim)

    def forward(self, history_seq: torch.Tensor) -> torch.Tensor:
        # history_seq: (B, 50, 42)
        feat = self.step_proj(history_seq).transpose(1, 2)  # (B, 32, 50)
        conv_out = self.tconv(feat).flatten(start_dim=1)    # (B, 96)
        return self.head(conv_out)                          # (B, 8)


def rma_phase2_distill_step(adapter: AdaptationModule1DCNN,
                            frozen_encoder: EnvFactorEncoder,
                            history_batch: torch.Tensor,
                            priv_batch: torch.Tensor) -> torch.Tensor:
    """阶段二单步蒸馏损失：教师 μ 停止梯度，仅更新适应模块 φ"""
    with torch.no_grad():
        target_z = frozen_encoder(priv_batch)
    pred_z = adapter(history_batch)
    return F.mse_loss(pred_z, target_z)
```

**RMA 的失效边界**：RMA 有一个严格的前提——**特权信息必须在历史本体轨迹中具有动力学可观测性（Observability）**。例如“前方 $0.5\text{ m}$ 处即将出现一个还没有踩上去的台阶或深坑”，在脚掌真正踩空之前，纯关节编码器和 IMU 的过去 $50$ 步历史里包含的信息量为零！如果在阶段一把这个“未来地形真值”塞进 $e_t$，教师策略能提前抬腿跨过去，但阶段二学生 $\phi$ 根本无法从历史关节角猜出前方有坑，真机必踩空摔倒。遇到前方几何障碍，必须在适应模块中额外接入前向深度相机或高程图特征（如 Legged Locomotion in Challenging Terrains 中的视觉-本体联合蒸馏）。

---

## 17.5 摩擦与柔性物体的 Sim-to-Real 硬边界

尽管“GPU 并行仿真 + 域随机化 + RMA”已经彻底攻克了四足与双足机器人的全身平衡行走，但在**精细灵巧操作（Dexterous & Contact-Rich Manipulation）**中，纯仿真路线仍面临三块啃不动的硬骨头：

1. **微米级过盈配合与各向异性切向摩擦**：
   拧紧细牙螺丝、插拔紧配 Type-C 接口或拉开密封袋滑扣（见 [Ch15](ch15-world-models.md) Cosmos Policy 实验）时，公差在 $0.1 \sim 0.5\text{ mm}$ 量级。一旦姿态偏斜 $1^\circ$ 发生两点楔死（Jamming & Wedging），真实摩擦反力对表面粗糙度、油污甚至局部弹性微变形极其敏感。多面体网格碰撞近似与软接触松弛在这里产生的接触法向偏差足以彻底颠倒“顺滑滑入”与“死锁卡死”的物理分支，导致纯仿真策略迁移成功率暴跌。
2. **柔性物体、薄壳布料与颗粒/流体介质**：
   折叠柔软 T 恤（无穷维薄壳自碰撞）、揉面团（弹塑性大变形）、舀散装糖果或倾倒粘稠液体，需要有限元法（FEM）、质点弹簧或物质点法（MPM）求解。这类连续介质仿真不仅单帧计算量比刚体高出 $10^2 \sim 10^3$ 倍，而且织物弯曲刚度、层间静摩擦系数与空气阻尼极难做精确的 Real-to-Sim 标定，极易在折叠多层布料时发生自穿模（Self-Penetration）崩溃。
3. **高分辨率触觉与剪切力场的仿真缺失**：
   人类插钥匙入锁孔、摸黑扣纽扣主要依赖指尖皮肤对切向剪切力与局部边缘曲率的触觉闭环，而不是靠眼睛盯住毫米级缝隙。要在仿真中实时逼真模拟光学触觉传感器（如 GelSight 硅胶垫与任意粗糙表面的接触弹性形变场 + 内部三色散射光度渲染），算力开销远超刚体动力学本身。

这也解释了当前具身智能的两条主流分野：**足式全身控制**坚定走“Isaac Lab 大规模仿真 PPO + 域随机化 + 特权适应”；而**接触丰富的灵巧操作**则越来越多转向“真机多模态高质遥操作采集（见 [Ch14](ch14-imitation-learning.md)、[Ch21](ch21-datasets.md)） + 视觉/三维/触觉/听觉多感官融合表征”。下一章起，我们就进入 Part 5 感知模态扩展，看机器人如何跳出单一 2D RGB 镜头，把三维几何、触觉、听觉、IMU 与射频信号融进统一的决策空间。

---

> 前置章节：[Ch16: 强化学习基础——PPO / SAC / Reward Shaping](ch16-rl-basics.md)
> 后续章节：[Ch18: 多模态生态——ImageBind / AnyMAL / 3DShape2VecSet](ch18-multimodal.md)
> [返回目录](README.md)

<!-- papers: isaac-gym, isaac-lab, habitat, habitat-2, habitat-3, sapien, maniskill, robocasa, procthor, behavior-1k, rlbench, meta-world, simpler-env, mujoco-playground, gr-2, cosmos-policy, daydreamer, unisim, idp3 -->
