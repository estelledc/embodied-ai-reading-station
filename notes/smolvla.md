---
title: SmolVLA
slug: smolvla
topic: imitation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2506.01844'
venue: arXiv
year: 2025
era: frontier
num: 61
generated_at: 2026-07-01T00:00:00.000Z
---

# SmolVLA：450M 轻量级视觉-语言-流匹配动作专家与异步推理栈

## 核心贡献（TL;DR）

Hugging Face [LeRobot](/papers/lerobot/) 团队（Shukor 等人，arXiv:2506.01844，2025 年 6 月）针对主流视觉-语言-动作模型（VLA）动辄 3B–7B 参数、依赖闭源商业数据与多卡数据中心集群、在廉价机械臂上同步推理严重卡顿的痛点，推出总参数仅 **450M** 的全开源轻量模型 **SmolVLA**：
1. **三项极致架构瘦身 + 100M 流匹配动作专家**：基于 `SmolVLM-2` 底座，通过 **Pixel-Shuffle 将单帧视觉词元暴力压缩至 64 个**、**层裁剪跳过（Layer Skipping）直接截掉 VLM 顶层一半解码层**，再通过交叉-自注意力交替结构驱动一个 **约 100M 参数的条件流匹配（Flow Matching）连续动作块专家**，单张消费级 GPU（如 RTX 4090）即可完成训练，甚至可在笔记本/CPU 端运行推理。
2. **100% 社区公开数据预训练 + 客户端-服务器异步推理栈**：严格仅在 Hugging Face Hub 上人工清洗的 **487 个社区开源数据集（约 1000 万帧，聚焦 SO-100 等百美元级机械臂，零私有数据）** 上预训练；配套基于队列余量阈值 $g$ 的**异步推理架构**，将真机 SO-100 抓放单周期耗时从 **$13.75\text{ s}$ 砍至 $9.70\text{ s}$（提速约 $30\\%$）**、固定 60 秒窗口任务吞吐翻倍（9 次 $\to$ 19 次），并在 [LIBERO](/papers/libero/) 仿真四套件上取得 **$87.3\\%$ 平均成功率**，以 $1/15$ 的体积匹敌甚至反超 7B 规模的 [OpenVLA](/papers/openvla/)。

---

## 场景与核心痛点

以 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)（7B）与 [$\pi_0$](/papers/pi0/)（3.3B）为代表的大型 VLA 虽然展现了跨任务指令泛化，但在面向高校普通实验室与开源硬件开发者落地时卡在三堵高墙上：

1. **视觉词元爆炸与全层大模型前向压垮消费级硬件**：高分辨率多视角图像（如腕部 + 顶视 + 侧视 3 路相机）若按常规 VLM 分块切片（Image Tiling），每步会产生上千个视觉 Token，穿过 28–32 层数十亿参数 LLM 的注意力计算需要 16GB–24GB 以上推理显存与数百毫秒延迟，百美元级开源臂（如 SO-100）配套的家用电脑根本带不动。
2. **同步阻塞式推理（Synchronous Rollout Stall）造成机械臂周期性“脑死亡停顿”**：传统动作分块部署中，机器人执行完手头 $n$ 步动作队列后必须原地刹停，拍图上传、等待大模型跑完前向与多步去噪/流匹配积分，拿到新块后再重新加速启动——不仅拖慢总完工时间近三分之一，急停急启还会震落夹爪边缘的不稳定物体。
3. **社区众包公开数据极度杂乱（相机命名不一、指令空白或含糊）**：LeRobot Hub 上虽有数千份玩家上传的真机轨迹，但普遍存在“多机位顺序混乱”“语言任务描述写成 `task_1` 或空字符串”“控制频率与归一化尺度各自为政”等脏数据问题，未经系统清洗直接混训反而劣化表征。

---

## 方法拆解

SmolVLA（总计约 **450M** 参数，其中裁剪后的多模态感知主干约 350M、连续动作生成专家约 **100M**）由紧凑感知编码、交替注意力流匹配动作头、社区数据标准化管线与异步队列推理协议四部分咬合而成：

```text
【多模态输入】 K 路 RGB 相机帧 + 自然语言任务指令 l + 本体状态向量 s_t (线性投影为 1 个 State Token)
        │
        ▼ [1. SmolVLM-2 瘦身主干 (~350M)]
 SigLIP 视觉编码 ──► 2×2 Pixel-Shuffle 空间折叠压缩 ──► 每路相机仅保留 64 个 Visual Tokens (禁掉多图切片!)
 拼接 [Visual (64×K) | Text Tokens | State (1)] ──► 仅运行 SmolLM2 前 N_L 层 (Layer Skipping 砍掉顶层一半层数!)
        │ 输出浅中层多模态 Key/Value 记忆特征 H_VLM
        ▼
【2. 100M 条件流匹配动作专家 (Flow Matching Action Expert)】
 高斯噪声块 A^0 ~ N(0, I) ∈ R^{n × d_a} (块长 n=50) + 流时间步 τ ∈ [0, 1]
        ──► 奇数层 Cross-Attention (查询 H_VLM 视觉语言状态) / 偶数层 Causal Self-Attention (块内时序平滑)
        ──► 预测直线速度场 v_θ(A^τ, τ | H_VLM) ──► K=10 步欧拉积分 ──► 连续动作块 Â_{t:t+50} ∈ R^{50 × d_a}

【3. 异步解耦推理栈 (RobotClient ◄──网络/进程异步──► GPU PolicyServer)】
 RobotClient 按 30Hz 连续消费本地队列 Q ──► 一旦余量比例 |Q|/n ≤ 阈值 g (如 0.7) 立即后台发最新观测请求新块
        ──► 机器人在等待 ~100ms 推理期间不停机继续走完剩余队列 ──► 新块到达后对时间重叠段加权融合无缝续接!
```

### 1. SmolVLM-2 主干的两把手术刀：Pixel-Shuffle 64 词元压缩与层跳过

1. **Pixel-Shuffle 视觉词元降维**：放弃 `SmolVLM-2` 原本为文档 OCR 设计的昂贵高清子图切片（Image Tiling），单帧图像过 SigLIP ViT 提取网格特征图（如 $16 \times 16$ 或 $24 \times 24$ 补丁）后，直接做空间到通道的重排下采样（**Pixel-Shuffle / Space-to-Depth**：将相邻 $s \times s$ 空间块的通道拼在一起再用线性层降维），把**每路相机画面严格压至仅 $64$ 个视觉 Token**。即便同时接入 3 路相机，视觉总长也不过 $192$ 个 Token，使自注意力 $O(L^2)$ 算力开销暴降一个数量级且不丢全局空间方位。
2. **LLM 顶层裁剪跳过（Layer Skipping）**：语言大模型顶层参数主要服务于开放域长文本语法生成，而机器人低层控制在网络前半段早已完成“红色方块在哪 + 机械爪该往哪移”的空间语义接地。SmolVLA 直接**截断跳过 `SmolLM2` 解码器的后半部分高层（仅保留前 $N_L \approx L/2$ 层）**，将第 $N_L$ 层输出的键值状态 $\mathbf{H} _ {\text{VLM}}$ 送给动作专家——仅此一招即砍掉近一半主干推理延迟与显存占用，且实验证明任务成功率不降反稳。

### 2. 100M 交替注意力流匹配（Conditional Flow Matching）动作专家

动作专家是一个宽度更窄（约 $100\text{M}$ 参数）的独立 Transformer，采用**交替注意力拓扑（Interleaved Attention）**：奇数层做 **Cross-Attention**（以 $n = 50$ 个动作词元为 Query，去读取 VLM 主干提取的视觉-语言-本体特征 $\mathbf{H} _ {\text{VLM}}$ 的 Key/Value），偶数层在 $n$ 个动作词元内部做 **Self-Attention**（保障未来 $50$ 步关节轨迹的加速度连续平滑）。

训练目标采用比多步扩散路径更平直的**条件流匹配（Conditional Flow Matching, CFM / Rectified Flow，同源见 [$\pi_0$](/papers/pi0/)）**：设真值连续动作块为 $\mathbf{A} ^ 1 = a _ {t:t+n} \in \mathbb{R}^{n \times d_a}$，标准高斯先验噪声为 $\mathbf{A} ^ 0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，在流时间 $\tau \sim \mathcal{U}(0, 1)$ 处构造直线线性插值点 $\mathbf{A} ^ {\tau}$ 并回归恒定目标速度向量 $(\mathbf{A} ^ 1 - \mathbf{A} ^ 0)$：

$$\mathbf{A} ^ {\tau} = \tau   \mathbf{A} ^ {1} + (1 - \tau)   \mathbf{A} ^ {0}, \qquad \mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {\tau, \mathbf{A} ^ 0, \mathbf{A} ^ 1} \Big\Vert \mathbf{v} _ {\theta}\big(\mathbf{A} ^ {\tau}, \tau \mid \mathbf{H} _ {\text{VLM}}(\mathbf{o} _ t, \ell, s_t)\big) - \big(\mathbf{A} ^ {1} - \mathbf{A} ^ {0}\big) \Big\Vert _ {2}^{2}$$

推理期从随机噪声 $\hat{\mathbf{A}} ^ 0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，沿学到的直线速度场仅需执行 $K = 10$ 步显式欧拉积分（步长 $\Delta\tau = 1/K = 0.1$）即可一步到位生成平滑连续动作块：

$$\hat{\mathbf{A}} ^ {\tau + \Delta\tau} = \hat{\mathbf{A}} ^ {\tau} + \Delta\tau \cdot \mathbf{v} _ {\theta}\big(\hat{\mathbf{A}} ^ {\tau}, \tau \mid \mathbf{H} _ {\text{VLM}}\big), \qquad \tau \in \lbrace 0, 0.1, \dots, 0.9 \rbrace$$

（由于 $\mathbf{H} _ {\text{VLM}}$ 在同一时间步内固定不变，VLM 主干在每轮推理中**只需前向计算 1 次**，后面 10 步欧拉积分仅在极轻量的 100M 动作专家上循环，算力极省）。

### 3. 异步推理栈队列机制与延迟/吞吐手算算例

SmolVLA 将部署运行时拆解为运行在机器人树莓派/工控机上的轻量 `RobotClient`（以固定周期 $\Delta t$ 驱动舵机，维护待执行动作队列 $Q$，最大容量为块长 $n$）与运行在局域网/云端 GPU 上的 `PolicyServer`（单次接收观测 + VLM 前向 + 10 步流匹配 + 网络往返总耗时记为 $T _ {\text{inf}}$）。引入**队列触发比例阈值 $g \in [0, 1]$**（`chunk_size_threshold`）：
- **$g = 0$（退化为传统同步阻塞模式）**：客户端必须把 $n$ 步动作全部耗尽（$|Q| = 0$）才停机拍图请求新块，机器人每走完 $n \Delta t$ 就要原地死等 $T _ {\text{inf}}$；
- **$0 < g < 1$（异步无停顿流水线，典型值 $g = 0.7$）**：每当客户端消费完 $(1 - g)n$ 步、队列剩余步数满足 $\frac{|Q|}{n} \le g$ 且后台无在途请求时，立即在时刻 $t _ {\text{req}}$ 异步抓取最新观测发往服务器，同时电机**零停顿**继续消费队列里剩下的 $g \cdot n$ 步缓冲动作！只要剩余缓冲可支撑时间满足不饥饿条件：

$$g \cdot n \cdot \Delta t > T _ {\text{inf}}$$

新动作块就会在旧队列耗尽前提前抵达客户端；客户端按绝对时间戳对齐新旧两块的重叠区间（滤除传输期间已过期的头部 $\lceil T _ {\text{inf}} / \Delta t \rceil$ 步并对重叠步做平滑融合），实现无限连续丝滑控制。

#### 最小手算算例（$30\text{ Hz}$ SO-100 真机同步停顿 vs $g = 0.7$ 异步流水线）

设机械臂控制频率为 $30\text{ Hz}$（单步周期 $\Delta t = 33.3\text{ ms}$），动作块长 $n = 50$ 步（单块满长 $50 \times 33.3\text{ ms} = 1665\text{ ms}$），设跨局域网图像序列化 + SmolVLA 推理往返总延迟 $T _ {\text{inf}} = 233\text{ ms}$（约合 $\lceil 233 / 33.3 \rceil = \mathbf{7}$ 个控制步）：
1. **不饥饿校验与重规划刷新率（取 $g = 0.7$）**：客户端每执行 $(1 - 0.7) \times 50 = \mathbf{15}$ 步（即每 $15 \times 33.3 \approx \mathbf{500\text{ ms}}$，$2\text{ Hz}$ 视觉闭环刷新率），队列余量降至 $|Q| = 35$ 步（剩余缓冲时长 $35 \times 33.3 = \mathbf{1166\text{ ms}} \gg T _ {\text{inf}} = 233\text{ ms}$，安全富余近 $5$ 倍！），立即后台异步触发新推理。
2. **新块到达时的时间戳裁剪**：$233\text{ ms}$ 后新块返回客户端时，电机在等待期间又往前不停顿地走了 $7$ 步（旧队列还剩 $35 - 7 = 28$ 步）。客户端直接裁掉新块开头对应这 $233\text{ ms}$ 的前 $7$ 个过期动作步，从新块第 $8$ 步起与旧队列剩余步融合更新——**全程电机零毫秒空闲停顿**，同时视觉反馈滞后被控制在 $0.5\text{ s}$ 以内（若走完 50 步才同步更新，不仅盲走 $1.67\text{ s}$，还要原地死停 $233\text{ ms}$）。
3. **对应原文真机吞吐实测**：在 SO-100 真实积木抓放任务中（含多段接近、对准、闭合、搬运停顿累积），这一异步掩蔽机制直接将单次完工作业周期从同步模式的 **$13.75\text{ s}$ 压缩至 $9.70\text{ s}$（提速 $29.5\\%$）**，在 60 秒限时连续压力测试中完成的任务总轮数从 **9 轮飙升至 19 轮（吞吐量达 $2.11\times$）**！

### 4. 纯社区公开数据清洗管线（487 个 LeRobot 数据集）

团队从 Hugging Face Hub 筛选出 **487 个开源社区数据集（约 1000 万帧轨迹，以百美元级 3D 打印机械臂 SO-100 为主力，彻底不掺任何大厂闭源私有数据）**，执行两项标准化治理：① 人工/规则统一混乱的多相机视角键名（映射为标准顶视、腕视、侧视槽位）；② 针对大量空白或无意义的原始文本标签，调用现成 VLM 自动观看视频帧**批量重写清晰的自然语言动作指令**，让社区草根数据首次具备训练通用 VLA 的指令对齐质量。

---

## 关键实验与消融

SmolVLA 在标准多任务仿真套件（[LIBERO](/papers/libero/)、[Meta-World](/papers/meta-world/) MT50）及真实低成本机械臂（SO-100 / SO-101）上，与参数量大出 7–15 倍的 [OpenVLA](/papers/openvla/)（7B）、[$\pi_0$](/papers/pi0/)（3.3B）及 Octo、[ACT](/papers/act-aloha/) 进行了全面对照。

### 1. 仿真多任务基准成功率（原文 Table 2，单位：%）

| 模型与参数规模 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | **LIBERO 四项平均** | **Meta-World (MT50 平均)** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Octo-Base (~93M) | 78.9 | 85.7 | 84.6 | 51.1 | 75.1 | — |
| [OpenVLA](/papers/openvla/) (7B，大 $15.5\times$) | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | — |
| **SmolVLA（0.45B · 本文）** | **$90.0$** | **$96.0$** | **$92.0$** | **$71.0$** | **$87.3$** | **$57.3$** |

**仿真看点**：凭借连续流匹配动作块专家（避免了 OpenVLA 逐维 256 桶离散自回归的量化抖动）与 487 个社区真机集预训练迁移，仅 0.45B 的 SmolVLA 在 LIBERO 四大子集上全面反超 7B 原版 OpenVLA 逾 **$+10.8$ 个百分点**（尤其在最难的 10 任务长程组合 `LIBERO-Long` 上以 **$71.0\\%$ vs $53.7\\%$** 大幅胜出）。

### 2. 真机 SO-100 机械臂同步（Sync）vs 异步（Async）推理实测对照

| 推理栈运行模式 | Pick-Place 抓放成功率 | Stacking 叠块成功率 | Sorting 分类成功率 | **三项平均成功率** | Pick-Place 单次耗时 | **60 秒限时总完工轮数** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Synchronous（同步阻塞）** | $75\\%$ | **$90\\%$** | **$70\\%$** | **$78.3\\%$** | $13.75\text{ s}$ | $9$ 轮 |
| **Asynchronous（异步流水线）** | **$80\\%$** | **$90\\%$** | $50\\%$ | $73.3\\%$ | **$9.70\text{ s}$（快 $29.5\\%$）** | **$19$ 轮（吞吐 $2.11\times$）** |

---

## 失效边界与工程代价

1. **异步推理在多分支精细决策点的“陈旧观测代价（Stale Observation）”**：注意上表中 `Sorting（按颜色多目标分类）` 从同步 $70\\%$ 掉到了异步 **$50\\%$**！根因正是异步流水线的固有物理折中——当 $g = 0.7$ 提前触发后台推理时，新动作块是基于 **$200\text{ ms}$ 前夹爪尚未完全靠近目标时的旧视角画面**算出来的；对于单目标抓放与叠块毫无影响，但在多物体紧邻需要贴近看清再变向的分类节点，过早锁定的动作块会引发选错分支或微偏。
2. **450M 小主干的开放世界零样本语义与长程规划天花板**：砍掉顶层一半 LLM 层且仅在以 SO-100 桌面抓放为主的社区集上预训练，使 SmolVLA 在复杂空间逻辑推理、未见异构大工业臂零样本迁移与超长程容错上，上限仍不及千卡训练的 [$\pi_0$](/papers/pi0/)（3.3B）；此外后续评测发现若关闭仿真器“一触即停”的 Oracle 终止判定，缺乏显式停止头的策略在达成目标后可能继续多余微动导致回退。
3. **百美元级 SO-100 硬件的齿隙与标定一致性约束**：廉价舵机本身的回程间隙（数毫米）与不同社区玩家随手摆放的摄像头角度差异，仍是制约“下载权重零微调直接跑”成功率的头号物理瓶颈（通常仍建议在本地机位采 20–50 条数据做轻量微调）。

---

## 技术谱系与导读关联

- **教程主线锚点**：横跨 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（轻量级 VLA 降本架构与异步部署工程）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（$\pi_0$ 同族直线条件流匹配动作专家）与 [Ch22: 动手实践任务指南](../guide/ch22-task-guide.md)（[LeRobot](/papers/lerobot/) + SO-100 真机闭环实战标准基线）。
- **“把 VLA 做小做快”三条技术路线横向坐标**：
  - [TinyVLA](/papers/tinyvla/)：缩小 VLM 主干 + 挂载多步 DDPM/DDIM 扩散动作头；
  - [RoboMamba](/papers/robomamba/)：将平方复杂度 Transformer 主干整体替换为线性复杂度状态空间模型 Mamba；
  - **SmolVLA**：保留成熟开源 VLM 生态，靠 **Pixel-Shuffle 64 词元 + 截断半数 LLM 层 + 10 步直线 Flow Matching 专家 + 客户端-服务器异步推理栈 + 100% 社区开源数据**，给出了当前消费级单卡可训可跑的最完整开源工程闭环。

---

## 原文信息

```bibtex
@article{shukor2025smolvla,
  title   = {SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics},
  author  = {Mustafa Shukor and Dana Aubakirova and Francesco Capuano and Pepijn Kooijmans and Steven Palma and Adil Zouitine and Michel Aractingi and Caroline Pascal and Martino Russi and Andres Marafioti and Simon Alibert and Matthieu Cord and Thomas Wolf and Remi Cadene},
  journal = {arXiv preprint arXiv:2506.01844},
  year    = {2025},
  url     = {https://arxiv.org/abs/2506.01844}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2506.01844](https://arxiv.org/abs/2506.01844)
- **Hugging Face 官方技术博客与开源权重（LeRobot）**：[https://huggingface.co/blog/smolvla](https://huggingface.co/blog/smolvla)
