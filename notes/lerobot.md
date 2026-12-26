---
title: "LeRobot: An Open-Source Library for End-to-End Robot Learning"
slug: lerobot
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2602.22818"
venue: ICLR
year: 2026
era: frontier
num: 157
generated_at: 2026-07-13
---

# LeRobot：打通平价主从硬件、Parquet+MP4 流式数据集与异步 VLA 推理的开源全栈框架

## 一句话总结（TL;DR）

Hugging Face 推出的 **LeRobot** 将碎片化的机器人学习工具链纵向整合为统一的 PyTorch / Hub 原生架构：向下通过标准 `Robot` 接口原生驱动百欧元级 3D 打印主从机械臂（如单臂约 225 欧元的 SO-100/101 与 Koch-v1.1），中间用 **`Parquet + MP4 (AV1/H.264)` 时间戳延迟索引** 的 `LeRobotDataset` v2/v3 取代臃肿的单体 HDF5（实现百倍级视觉存储与网络流式带宽压缩），向上统一封装 `ACT`、`Diffusion Policy`、`TD-MPC`、`VQ-BeT`、`π0` 与 `SmolVLA` 并配套边缘-云端解耦的异步推理栈。

---

## 场景与核心痛点

当机器人学习从实验室算法验证迈向社区可复现的端到端训练与真机部署时，研究者往往把 $80\%$ 的工程时间消耗在四处断裂的“胶水层”上：

1. **硬件准入门槛与驱动碎片化**：传统双臂遥操作平台（如原版 [ALOHA](/papers/act-aloha/) 物料成本约 2.1 万欧元）或工业臂超出了个人研究者与中小教学团队的预算；且不同舵机总线（Dynamixel、Feetech、CAN）、工业控制器与相机 SDK（RealSense、UVC、ZED）各自维护私有通信循环，每换一台机械臂就要重写整套采集与部署脚本。
2. **单体巨型 HDF5 / TFRecord 格式的存储与随机 I/O 灾难**：传统操作框架（如 [robomimic](/papers/robomimic/) 或早期 ALOHA）习惯把多视角图像张量与关节浮点数打包进几十甚至上百 GB 的单体 HDF5 文件。未做帧间运动补偿编码的图像迅速撑爆本地磁盘，训练期跨 episode 随机采样触发剧烈的磁盘随机寻道，且无法在云端按需流式拉取（必须先在本地预留数 TB 空间完整下载解压）。
3. **异构策略家族的数据契约割裂**：[ACT](/papers/act-aloha/) 吃单帧多相机输出未来 $100$ 步动作块，[Diffusion Policy](/papers/diffusion-policy/) 吃过去 $2$ 帧历史输出 $16$ 步去噪序列，[π0](/papers/pi0/) 与 [SmolVLA](/papers/smolvla/) 还要融合自然语言指令与跨本体状态归一化统计——缺乏统一的“时间戳相对窗口（delta timestamps）”抽象时，每套模型都得各自硬编码一套 DataLoader。
4. **大模型高延迟推理阻塞高频电机控制环**：十亿参数级 VLA 或多步扩散策略在消费级硬件上单次前向推理耗时达 $100 \sim 600\text{ ms}$，若与底层 $30 \sim 50\text{ Hz}$（周期 $20 \sim 33\text{ ms}$）的位置伺服循环同步串行跑在同一进程内，机械臂每执行完一段就会陷入明显的周期性卡顿（Command Starvation）。

LeRobot 的系统工程目标是：**在硬件驱动、数据集存储协议、多范式策略接口与跨设备异步推理四个层面上建立统一标准，让机器人数据与策略能像 NLP/CV 模型一样在 Hugging Face Hub 上一键流式加载、微调、评测与真机闭环回流。**

---

## 方法拆解

### 1. 纵向一体化四层架构与平价主从遥操作硬件

LeRobot 将端到端机器人学习拆解为严格解耦又共享统一数据契约的四层流水线：

```
[第 1 层: 统一硬件与遥操作抽象 (Robot / Teleoperator / Camera)]
  • 平价主从臂: SO-100/101 (Feetech 舵机, 单臂~225欧元) | Koch-v1.1 (Dynamixel, ~670欧元)
  • 移动与人形: LeKiwi 移动底盘臂 (~230欧元) | HopeJR-Arm (~500欧元) | ALOHA (~21,000欧元)
  │  主臂 (Leader) 关节编码器实时映射 ──► 从臂 (Follower) 同步执行 + 多路相机硬件/软件时间戳采样
  ▼
[第 2 层: LeRobotDataset v2/v3 云原生存储与流式索引]
  ├─ Apache Parquet 列式分片表: 存 episode_index, timestamp (s), q_t, a_t, task_index (常驻内存/极速检索)
  └─ MP4 帧间编码视频分片 (AV1 / H.264): 存多视角视觉流，训练采样时按 delta_timestamps 延迟解码目标 GOP
     (支持 StreamingLeRobotDataset 远端 IterableDataset 零全量下载边流式拉取边训练)
  │
  ▼
[第 3 层: 统一 PyTorch 策略与仿真评测接口 (lerobot-train / lerobot-eval)]
  • 模仿与生成式策略: ACT | Diffusion Policy | VQ-BeT
  • 世界模型与强化学习: TD-MPC
  • 视觉-语言-动作大模型: π0 (3.5B) | SmolVLA (450M)  ◄── 统一归一化缓冲与 LIBERO / PushT / Meta-World 评测
  │
  ▼
[第 4 层: 边缘-算力解耦异步推理与 DAgger 回流栈 (lerobot-rollout)]
  RobotClient (边缘端 30~50Hz 电机环 + 本地动作队列) ◄══ gRPC/网络流 ══► PolicyServer (远端 GPU 异步预测下一动作块)
  └─ 失败时人工随时接管纠正 (DAgger / Sentry 模式) ──► 纠偏轨迹直写新 LeRobotDataset 进入下一轮微调
```

在硬件侧，LeRobot 大幅推广了开源 3D 打印结构件配合串行总线智能舵机的**主从同构遥操作（Leader-Follower）**：操作员手握拆掉负载减速比或卸除力矩锁定的轻量主臂（Leader Arm），主臂各关节磁编码器以高频读取角度并直接映射给从臂（Follower Arm）对应舵机，无需昂贵的光学动捕或复杂的逆运动学奇异点求解即可直观采集双臂精细动作。

### 2. `LeRobotDataset` v2/v3：`Parquet + MP4` 时间戳延迟索引与存储压缩账本

为彻底淘汰单体巨型 HDF5，LeRobotDataset 将低维高频标量与高维高冗余像素物理分离，并在 v3 版本中进一步将大量碎片化的单 episode 小文件合并为固定体积上限的分片块（Chunked Parquet + Concatenated MP4），兼顾文件系统元数据健康与云端流式读取：

1. **Parquet 结构化时序表 + `meta/` 全局统计**：每行对应一个采样帧 $i$，紧凑存储浮点时间戳 $t _ i$（秒）、本体关节状态 $\mathbf{s} _ i \in \mathbb{R}^{d _ s}$、控制动作 $\mathbf{a} _ i \in \mathbb{R}^{d _ a}$、所属轨迹号及自然语言任务索引；`meta/stats.json` 预存各维度的均值、标准差与分位数，供不同策略自动挂载高斯标准化或 $[-1, 1]$ 极值归一化层。
2. **`delta_timestamps` 时序窗口动态对齐**：策略只需声明自己需要的相对时间偏移字典（例如视觉观测取 $\Delta \boldsymbol{\tau} _ {\text{obs}} = [-0.10, 0.00]\text{ s}$，动作序列取 $\Delta \boldsymbol{\tau} _ {\text{act}} = [0.00, 0.02, \dots, 0.98]\text{ s}$）。DataLoader 在采样锚点帧 $t _ i$ 时，直接在内存 Parquet 索引中按满足 $|t _ j - (t _ i + \Delta \tau)| \le \epsilon _ {\text{tol}}$ 检索出目标帧行号，仅针对命中的视觉时间戳调用 `torchcodec` 定位对应 MP4 视频的局部图像组（GOP）做即时解码。

**最小存储体积与 I/O 带宽手算算例（巨型 HDF5 vs `Parquet + MP4`）**：
考察一套典型的双臂 $4$ 相机真机数据集：$N _ {\text{cam}} = 4$ 路 RGB 相机、分辨率 $640 \times 480 \times 3$（`uint8`）、采集频率 $f = 50\text{ Hz}$、共 $1,000$ 条轨迹、每条时长 $20\text{ s}$（总计 $N _ {\text{frames}} = 10^6$ 个时间步，每路累计视频时长 $20,000\text{ s} \approx 5.56\text{ 小时}$），每步另含 $14$ 维关节状态与 $14$ 维动作（共 $28$ 个 `float32`）：
- **传统未压缩张量 HDF5 体积**：单时间步 $4$ 路原始像素字节数为：

$$B _ {\text{step}} = 4 \times 640 \times 480 \times 3 = 3,686,400\text{ B} \approx 3.686\text{ MB}$$

  乘以 $10^6$ 步后，仅视觉张量就高达 **$3.686 \times 10^{12}\text{ B} \approx 3.69\text{ TB}$**！（即便在 HDF5 内逐帧存独立 JPEG 图像，因无法消除相邻 $20\text{ ms}$ 静态桌面背景的帧间冗余，总体积仍高达约 $200 \sim 320\text{ GB}$）。
- **`LeRobotDataset`（Parquet + AV1/H.264 MP4）体积**：桌面机械臂背景大部分静止，经 H.264 或 AV1 帧间运动补偿压缩后，单路 $640 \times 480 @ 50\text{ Hz}$ 保持高保真画质的典型码率仅约 $R _ v = 2.0\text{ Mbps} = 0.25\text{ MB/s}$。$4$ 路相机合计 $1.0\text{ MB/s}$，在 $20,000\text{ s}$ 总时长下的全部 MP4 视频体积为：

$$V _ {\text{MP4}} = 4 \times 0.25\text{ MB/s} \times 20,000\text{ s} = 20,000\text{ MB} = \mathbf{20.0\text{ GB}}$$

  而 $10^6$ 行 $\times 32$ 列 `float32`（含时间戳与索引）的 Parquet 数值表原始大小仅 $128\text{ MB}$，经列式压缩后不足 **$0.06\text{ GB}$**。总数据集体积从 $3.69\text{ TB}$ 骤降至 **$20.06\text{ GB}$**，**压缩比高达 $\frac{3686}{20.06} \approx 183.7 \times$**（较逐帧 JPEG HDF5 亦缩减 $10 \times$ 以上），使研究者无需下载数 TB 文件即可直接通过 `StreamingLeRobotDataset` 从云端边拉边训。

### 3. 边缘-云端解耦异步推理栈与防断流阈值条件

针对高参数量模型（如 [π0](/papers/pi0/)、[SmolVLA](/papers/smolvla/)）单次推理延迟 $\tau _ {\text{inf}}$ 远大于底层电机伺服周期 $\Delta t _ c$ 的部署瓶颈，LeRobot 将控制端 `RobotClient` 与算力端 `PolicyServer` 拆为异步双线程/跨机架构：

- `PolicyServer` 在远端 GPU 上每次输出长度为 $H$ 的未来动作块 $\hat{\mathbf{A}} _ t = (\hat{\mathbf{a}} _ {t}, \hat{\mathbf{a}} _ {t+1}, \dots, \hat{\mathbf{a}} _ {t+H-1})$；
- `RobotClient` 在本地维护先进先出动作队列，以严格周期 $\Delta t _ c$ 弹出动作发往舵机总线；一旦监测到队列内剩余未消费动作步数 $q _ {\text{rem}}$ 跌破水位阈值 $s _ {\text{min}}$，立即将最新多模态观测异步推给服务端请求下一块动作，同时继续消费队列余量不阻塞电机。

为保证动作队列永不排空（零饥饿卡顿），触发水位 $s _ {\text{min}}$、控制周期 $\Delta t _ c$、单次模型推理耗时 $\tau _ {\text{inf}}$ 与双程网络传输耗时 $\tau _ {\text{net}}$ 必须满足无断流不等式：

$$s _ {\text{min}} \cdot \Delta t _ c \ge \tau _ {\text{inf}} + \tau _ {\text{net}} \implies s _ {\text{min}} \ge \left\lceil \frac{\tau _ {\text{inf}} + \tau _ {\text{net}}}{\Delta t _ c} \right\rceil$$

**最小数值算例**：在 RTX 4090 上运行 $\pi _ 0$（实测单次推理 $\tau _ {\text{inf}} \approx 209.4\text{ ms}$），局域网传输观测与返回动作耗时 $\tau _ {\text{net}} \approx 15.0\text{ ms}$，从臂控制频率为 $30\text{ Hz}$（$\Delta t _ c = 33.3\text{ ms}$）。代入上式得 $s _ {\text{min}} \ge \lceil \frac{224.4}{33.3} \rceil = \mathbf{7}$ 步。因此对于动作块长 $H = 50$ 的 $\pi _ 0$，只需在队列还剩 $8 \sim 10$ 步动作时提前异步发起下一次观测推理，并在新块到达时对重叠区间做加权平滑替换，即可在 $209\text{ ms}$ 的大模型推理延迟下维持 $30\text{ Hz}$ 丝滑连续运动。

---

## 关键实验与消融

论文（`arXiv:2602.22818`）没有局限于单一算法刷分，而是对开源机器人生态最核心的**硬件物料成本（BOM）**、**主流策略峰值内存占用**与**跨算力平台推理延迟**给出了系统的实测基准表。

### 1. 原生集成开源机器人硬件平台物料成本对比（原文 Table 1）

| 硬件平台 | 本体构型与驱动方案 | 单套 / 双臂物料成本（BOM） | 适用研究场景 |
| :--- | :--- | :---: | :--- |
| **SO-100 / SO-101** | 3D 打印结构 + Feetech 串行总线舵机主从臂 | **约 225 欧元**（双臂约 **550 欧元**） | 极低门槛个人/课堂真机模仿学习入门与大规模众包采数 |
| **LeKiwi** | 全向轮移动底盘 + 低成本机械臂 | **约 230 欧元** | 室内低成本移动操作（Mobile Manipulation） |
| **HopeJR-Arm** | 开源人形机械臂与多自由度灵巧手 | **约 500 欧元** | 灵巧手遥操作与仿人上肢交互 |
| **Koch-v1.1** | 3D 打印结构 + Dynamixel 高精舵机主从臂 | **约 670 欧元**（双臂约 **1346 欧元**） | 更高控制刚度与寿命的桌面双臂精细操作 |
| **ALOHA** | ViperX / WidowX 商用舵机臂双臂台架 | **约 21,000 欧元** | 工业/实验室级高负载双臂精细装配基线 |

### 2. 跨算力后端策略峰值内存与单次推理延迟实测（原文 Table 2 & Table 3）

评测在 `FP32` 全精度下统计预热后 $100$ 次前向传播的峰值内存与延迟均值 $\pm$ 标准差（扩散与流匹配模型统一取 $10$ 步去噪采样，单次推理硬超时上限设为 $5000\text{ ms}$，括号内百分比代表触发超时的样本比例）：

| 策略模型 | 参数量 | MacBook M1 (CPU) 内存 / 延迟 | MacBook M1 (MPS) 内存 / 延迟 | RTX 4090 内存 / 延迟 | NVIDIA A100 内存 / 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT** | $52\text{M}$ | $817.4\text{ MB}$ / $182.31 \pm 40.82\text{ ms}$ | $462\text{ MB}$ / $42.67 \pm 10.09\text{ ms}$ | **$211.24\text{ MB}$** / **$5.01 \pm 0.06\text{ ms}$** | $211.24\text{ MB}$ / $13.77 \pm 0.45\text{ ms}$ |
| **Diffusion Policy** | $263\text{M}$ | $1.22\text{ GB}$ / $3453.84\text{ ms}$ *(100%)* | $224\text{ MB}$ / $369.79 \pm 0.19\text{ ms}$ | $1.12\text{ GB}$ / $613.89 \pm 10.17\text{ ms}$ | $1.12\text{ GB}$ / *超时或未单列* |
| **SmolVLA** | $450\text{M}$ | $1.69\text{ GB}$ / $2028.46\text{ ms}$ *(2%)* | $555\text{ MB}$ / $721.83 \pm 57.75\text{ ms}$ | $1.75\text{ GB}$ / **$99.24 \pm 1.20\text{ ms}$** | $1.75\text{ GB}$ / $278.83 \pm 1.89\text{ ms}$ |
| **$\pi _ 0$ (Pi-zero)** | $3.5\text{B}$ | $4.13\text{ GB}$ / *100% 超时 (>5s)* | *OOM 或 100% 超时 (>5s)* | **$13.32\text{ GB}$** / **$209.38 \pm 2.76\text{ ms}$** | $13.32\text{ GB}$ / $568.98 \pm 2.94\text{ ms}$ |

关键工程洞察：
1. **轻量级任务专用模型 vs 通用 VLA 的量级鸿沟**：$52\text{M}$ 参数的 [ACT](/papers/act-aloha/) 在 RTX 4090 上单次前向仅需 **$5.01\text{ ms}$**（峰值显存仅 $211\text{ MB}$），即便在无独显的 MacBook M1 MPS 上也仅需 $42.7\text{ ms}$，完全支持边缘本地同步闭环；而 $3.5\text{B}$ 的 [$\pi _ 0$](/papers/pi0/) 显存暴涨 $63$ 倍至 $13.32\text{ GB}$，在笔记本端 $100\%$ 超时，必须走远端 GPU `PolicyServer` 异步流式部署。
2. **SmolVLA 的甜点定位**：$450\text{M}$ 参数的 [SmolVLA](/papers/smolvla/) 将 RTX 4090 显存压在 $1.75\text{ GB}$、推理延迟压进 **$99.2\text{ ms}$**，在保留视觉语言预训练泛化能力的同时比 $\pi _ 0$ 提速逾一倍。
3. **为什么单样本推理 RTX 4090 比数据中心卡 A100 快 $2.7$ 倍？** 真机在线控制每次仅推理 `batch_size = 1` 的单帧观测，此时 GPU 远未填满并行流处理器，瓶颈落在**内核启动开销与单核 Boost 时钟频率**上（RTX 4090 加速频率达 $2.52\text{ GHz}$，显著高于 A100 的 $1.41\text{ GHz}$），这一实测提醒真机部署台架应优先选用高频消费级显卡而非盲目堆叠大显存低频训练卡。

---

## 失效边界与工程代价

1. **MP4 帧间编码对高频随机采样的 CPU 解码反噬**：虽然 MP4 将磁盘体积压缩了百倍以上，但训练 DataLoader 随机抽取某一步 $t _ i$ 时，解码器必须从该片段最近的前置关键帧（I-frame）开始顺序解码到目标 P/B 帧。若视频编码时把关键帧间隔（GOP size）设得过大（如 $> 50 \sim 100$ 帧），多进程随机读取会迅速打满宿主机 CPU 软解算力，反而令 GPU 陷入等数据的饥饿状态（工程上需将 GOP 控制在 $2 \sim 15$ 帧或开启 GPU 硬件解码）。
2. **百欧元级舵机臂的物理精度天花板**：SO-100 等 3D 打印结构配低价串行总线舵机存在数毫米级塑料形变、齿轮回差与长时运行温漂，且无原生关节力矩传感器（只能靠舵机电流粗略折算负载），无法胜任高速高刚度工业装配或精密力阻抗控制，其采集的数据向高刚度工业臂直接跨本体迁移时也存在显著动力学失配。
3. **异步动作块对突发环境扰动的响应滞后**：异步推理依靠缓存未来 $H$ 步动作块换取流畅度，但在新块尚未算完的 $100 \sim 200\text{ ms}$ 窗口内，底层电机实质上处于开环回放旧计划状态；若外部目标物体在此时发生突发滑落或人为移动，策略无法在当前毫秒内即时反应。
4. **多仿真器生态与 Python 版本分裂代价**：机器人评测基准（如 [LIBERO](/papers/libero/)、[RoboCasa](/papers/robocasa/)、Meta-World）各自锁定不同年代的 MuJoCo、OpenGL 与 Python 版本（如新版 LeRobot 要求 `Python >= 3.12` 与 `PyTorch >= 2.7`，而大量遗留仿真环境绑死在 Python 3.8–3.10），实践中仍需按 feature extras 严格拆分虚拟环境。

---

## 技术谱系与导读关联

- **数据格式演进脉络**：**robomimic / ALOHA 单体 HDF5**（本地高速顺序读写，但不支持云端流式切片且视觉体积膨胀）与 **Google RLDS / TFRecord**（[Open X-Embodiment](/papers/open-x-embodiment/) 采用，强依赖 TensorFlow 生态） $\to$ **`LeRobotDataset` Parquet + MP4**（原生拥抱 PyTorch + Hugging Face Hub 生态，成为 2025–2026 年开源社区共享真机轨迹的事实标准）。
- **导读与站内论文联动**：本篇是串联本站导读 [Ch21：数据集全景](../guide/ch21-datasets.md)、[Ch12：开源 VLA 与轻量化演进](../guide/ch12-openvla-vlas-mla.md) 与 [Ch22：具身操作实战指南](../guide/ch22-task-guide.md) 的核心工程枢纽：
  - 库内集成的三大经典模仿策略原理详见 [ACT-ALOHA](/papers/act-aloha/)、[Diffusion Policy](/papers/diffusion-policy/) 与 [VQ-BeT](/papers/vq-bet/)；
  - 库内原生支持的流匹配 VLA 大模型与轻量异步 VLA 详见 [$\pi _ 0$](/papers/pi0/) 与 [SmolVLA](/papers/smolvla/)；
  - 若关注面向人形机器人与 3DGS 数字孪生镜像评测的另一套开源研发平台，可横向对照 [RealMirror](/papers/realmirror/)。

---

## 原文信息

- **标题**：LeRobot: An Open-Source Library for End-to-End Robot Learning
- **作者**：Remi Cadene, Simon Alibert, Francesco Capuano, Michel Aractingi, Adil Zouitine, Pepijn Kooijmans, Jade Choghari, Martino Russi, Caroline Pascal, Steven Palma, Mustafa Shukor, Jess Moss, Alexander Soare, Dana Aubakirova, Quentin Lhoest, Quentin Gallouedec, Thomas Wolf
- **会议**：The Fourteenth International Conference on Learning Representations (ICLR), 2026
- **链接**：[arXiv:2602.22818](https://arxiv.org/abs/2602.22818) · [OpenReview](https://openreview.net/forum?id=CiZMMAFQR3) · [GitHub 仓库](https://github.com/huggingface/lerobot)

```bibtex
@inproceedings{cadene2026lerobot,
  title     = {LeRobot: An Open-Source Library for End-to-End Robot Learning},
  author    = {Cadene, Remi and Alibert, Simon and Capuano, Francesco and Aractingi, Michel and Zouitine, Adil and Kooijmans, Pepijn and Choghari, Jade and Russi, Martino and Pascal, Caroline and Palma, Steven and Shukor, Mustafa and Moss, Jess and Soare, Alexander and Aubakirova, Dana and Lhoest, Quentin and Gallouedec, Quentin and Wolf, Thomas},
  booktitle = {The Fourteenth International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
