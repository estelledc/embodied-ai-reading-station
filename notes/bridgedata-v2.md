---
title: "BridgeData V2"
slug: bridgedata-v2
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2308.12952"
venue: CoRL
year: 2023
era: frontier
num: 106
generated_at: 2026-07-01
---

# BridgeData V2：面向跨机构泛化与多范式策略学习的低成本大规模真机操作数据集

## 一句话总结（TL;DR）

BridgeData V2 基于整套造价约 4000 美元的商用公开 WidowX 250 $6\text{-DoF}$ 桌面机械臂，在 $24$ 个厨房与桌面环境中采集了 $60,096$ 条 $5\text{ Hz}$ 末端笛卡尔增量轨迹（含 $50,365$ 条人类 VR 遥操作示范与 $9,731$ 条随机化脚本抓放次优数据），配齐目标图像与众包自然语言双条件标注，并在同一份数据上系统跑通 GCBC、D-GCBC、ACT、CRL、LCBC 与 RT-1 六类异构离线学习方法，实证了技能多样性正迁移与跨实验室零样本部署能力。

---

## 场景与核心痛点

模仿学习与离线强化学习要复刻视觉与语言领域的规模化泛化路径，前提是拥有一份“第三方实验室买得起同款硬件、拿过来训完在自家桌面上就能动”的公共真机数据集。在 BridgeData V2 之前，机器人操作数据集普遍卡在四类结构性断层上：

1. **私有昂贵硬件阻断跨机构复现**：[RT-1](/papers/rt-1/)（$13\text{ 万}$ 轨迹）与 BC-Z（$2.6\text{ 万}$ 轨迹）依赖科技公司定制的非卖品移动机械臂，外部高校既无法购置同构本体做零样本评测，也无法按统一动作空间补采本地微调数据。
2. **“单场景绑死单任务”造成初始画面泄密（Task Leakage）**：许多多任务数据集在环境 A 只采“开抽屉”、在环境 B 只采“抓杯子”。多任务策略只需看首帧背景纹理就能直接猜出当前该干什么，完全绕过任务指令输入——一旦部署时换一句新指令，策略立即失效。
3. **单一学习范式偏置**：纯专家遥操作数据集缺乏失败与边界探索样本，导致依赖状态覆盖度与对比负样本的离线强化学习（Offline RL）难以发挥；而仅给目标图像或仅给固定编号的数据集又无法同时支撑视觉目标条件与开放词表语言条件模型。
4. **环境与技能覆盖过窄**：前作 BridgeData（原版）仅有 $7,200$ 条轨迹、$4$ 类技能与 $12$ 个玩具厨房环境，面对未见过的物体几何、新相机机位或跨实验室光照偏移时泛化迅速坍塌。

BridgeData V2 的设计目标正是把数据集打造为**跨方法、跨机构的公共真机底座**：采用两周内可全球商购拼装的低成本机械臂，在同一场景内混采十余种无复位连续交互技能，同时供给专家轨迹与次优脚本轨迹，并用 $6$ 种代表性算法完成跨机构零样本交叉检验。

---

## 方法拆解

### 1. 低成本硬件栈、相机阵列与 $5\text{ Hz}$ 动作空间契约

整套采集工作站物料总成本**约 4000 美元**（其中 Trossen Robotics **WidowX 250 6-DoF** 机械臂本体约 2500 美元，配二指平行夹爪，全部零件公开可购）。多视角感知与控制链路统一规范如下：

- **四相机多视角视觉流（原始录制 $640 \times 480$ RGB）**：
  1. $1$ 颗固定安装在“过肩视角（over-the-shoulder）”的 RGB-D 相机（作为下游策略训练的主标准视角，确保完整覆盖机械臂工作台面）；
  2. $2$ 颗外参机位每 $50$ 条轨迹随机挪动重摆的第三视角 RGB 相机（提供多视角不变性训练素材）；
  3. $1$ 颗刚性固连在夹爪上方的腕部（wrist）RGB 相机。
- **$5\text{ Hz}$ 末端笛卡尔相对增量动作空间**：操作员使用 Meta Quest VR 手柄以控制频率 $f _ c = 5\text{ Hz}$（步长周期 $\Delta t = 200\text{ ms}$）进行位姿映射遥操作。每个时间步 $t$ 记录的 $7$ 维动作向量定义为当前末端坐标系到下一目标位姿的相对变换增量：

$$\mathbf{a} _ t = [\Delta x _ t, \Delta y _ t, \Delta z _ t, \Delta \alpha _ t, \Delta \beta _ t, \Delta \gamma _ t, g _ t]^{\top} \in \mathbb{R}^{7}$$

其中 $(\Delta x _ t, \Delta y _ t, \Delta z _ t) \in \mathbb{R}^{3}$ 为三维笛卡尔平移增量（单位：米），$(\Delta \alpha _ t, \Delta \beta _ t, \Delta \gamma _ t) \in \mathbb{R}^{3}$ 为滚转、俯仰、偏航欧拉角增量（单位：弧度），$g _ t \in \lbrace 0, 1 \rbrace$（或连续归一化至 $[0, 1]$）表征夹爪闭合与张开指令。

```
[硬件平台: WidowX 250 6-DoF (~4000 美元整套) + 过肩 RGB-D + 2×随机位姿 RGB + 腕部 RGB]
  │  640×480 @ 5 Hz 采样, a_t ∈ R^7 (6D 末端笛卡尔增量 + 1D 夹爪)
  ├──► 路径 A (83.8%, 50,365 条): 人类 VR 遥操作 — 同一场景任意可行技能连续做、轨迹间不复位
  │                               每 50 条随机更换物体集 / 挪动相机外参 / 平移工作台相对位姿
  └──► 路径 B (16.2%,  9,731 条): 高度随机化脚本抓放策略 — 自主高频运行，含大量次优与失败接触样本
  │
  ▼  汇总为 60,096 条轨迹 (24 个厨房/水槽/微波炉/桌面环境, 13 类技能, 100+ 物体)
[双模态事后任务条件构造]
  ├─ 目标图像条件 (Goal-Conditioned): 直接取轨迹终止帧 I_T 作为视觉目标 g = I_T
  └─ 自然语言条件 (Language-Conditioned): 众包回放标注开放词表指令 l (重点描述被移物体的终态位置)
  │
  ▼  统一观测裁剪 (默认过肩视角 128×128，RT-1 用 320×256 + 6 帧历史) 喂入 6 种离线算法
  ├─ 目标图组: GCBC (ResNet-34 回归) | D-GCBC (DDPM 扩散头) | ACT (CVAE 动作分块) | CRL (对比离线 RL)
  └─ 语言指令组: LCBC (MUSE + FiLM ResNet) | RT-1 (EfficientNet + TokenLearner + 256-bin 离散动作)
```

### 2. 防任务泄密的“无复位自由采集”与混合数据设计

BridgeData V2 在数据分布构造上引入三项针对性机制：

1. **同场景多分支任务消歧（破除初始观测捷径）**：采集员面对摆有餐具、果蔬、抹布、抽屉与水槽的厨房台面时，**不按固定剧本逐项摆拍，也不在两条轨迹之间复位桌面**，而是从当前终态直接发起下一个任意物理可行的操作（涵盖抓放、推、扫、擦拭、折叠布料、开门关抽屉、旋转阀门、翻转锅具、堆叠积木等 $13$ 类技能）；每采满 $50$ 条轨迹强制更换台面物体、随机扰动相机机位与工作区相对底座的位置。
2. **专家示范 + 脚本次优数据的互补配比**：除 $50,365$ 条高质量人类示范外，团队部署了高度随机化的启发式抓放脚本自动采集 $9,731$ 条轨迹。脚本轨迹经常出现抓取偏心、滑脱或放置失败，对纯行为克隆属于可选过滤噪声，但为离线强化学习提供了宝贵的反事实负样本与更宽的状态-动作支撑集。
3. **事后众包语言标注分离采集阻塞**：若让操作员每采一条就停下敲键盘写标签，采集吞吐会腰斩。BridgeData V2 全程无中断连采，事后将视频分发至众包平台补写自然语言指令 $l$，并要求标注员显式写清被移动物体的最终落点（如 *"put the carrot into the silver pot"*），天然构造出同一初始帧 $I _ 0$ 对应多条不同目标指令的多对多映射。

**最小信息论与控制步长手算算例**：
- **初始画面任务条件熵核算**：设初始画面为 $I _ 0$，待执行任务为随机变量 $T$。在“一景一任务”旧数据集中，$T$ 是 $I _ 0$ 的确定性函数，条件熵 $H(T \mid I _ 0) = 0\text{ bit}$，策略令语言分支权重为零即可达到最低训练损失；而在 BridgeData V2 的同一厨房台面上，假设平均存在 $M = 8$ 种等概率可执行操作（拿胡萝卜进锅、关抽屉、拿抹布擦台面、翻正汤锅等），给定首帧画面后剩余的任务不确定度为：

$$H(T \mid I _ 0) = \log _ 2 M = \log _ 2 8 = 3.0\text{ bits}$$

  策略必须从目标图像 $I _ T$ 或语言指令 $l$ 中提取至少 $3.0\text{ bits}$ 的条件互信息 $I(T; l \mid I _ 0)$ 才能压低动作预测误差，从源头杜绝“盲猜式假多任务策略”。
- **$5\text{ Hz}$ 控制频率的序列长度与动态边界核算**：一条典型时长 $T _ {\text{dur}} = 9\text{ s}$ 的开关微波炉轨迹，在 $f _ c = 5\text{ Hz}$ 下仅含 $N = T _ {\text{dur}} \cdot f _ c = 45$ 个决策步（若用 $50\text{ Hz}$ 则长达 $450$ 步），将模仿学习的复合误差链缩短了 $10$ 倍；但单步采样间隔 $\Delta t = 0.2\text{ s}$ 意味着若目标物体以 $v = 0.4\text{ m/s}$ 滚动，两次观测间物体已滑过 $v \cdot \Delta t = 8.0\text{ cm}$（超过 WidowX 夹爪有效容差），从物理上界定了该数据集专攻**准静态桌面操作**而非高速动态捕获。

### 3. 六种异构离线学习基线的统一建模对比

为验证数据的算法中立性，论文在同一批轨迹上对齐评测了 $6$ 种代表不同归纳偏置的离线算法：
- **GCBC**（Goal-Conditioned BC）：将当前帧与目标帧沿通道拼接为 $128 \times 128 \times 6$ 送入 ResNet-34，经 MLP 输出单峰高斯分布 $\mathcal{N}(\boldsymbol{\mu} _ \theta(I _ t, I _ T), \boldsymbol{\Sigma})$ 最大化对数似然。
- **D-GCBC**（Diffusion GCBC）：保留 ResNet-34 视觉编码，将动作头替换为条件去噪扩散概率模型（DDPM，参考 [Diffusion Policy](/papers/diffusion-policy/)），通过多步迭代去噪 $\boldsymbol{\epsilon} _ \theta(\mathbf{a} _ t^{(k)}, k \mid I _ t, I _ T)$ 拟合人类遥操的多峰动作分布。
- **ACT**（Action Chunking with Transformers，参考 [ACT-ALOHA](/papers/act-aloha/)）：采用条件变分自编码器（CVAE）+ Transformer 一次预测未来动作块 $\mathbf{a} _ {t:t+H}$，抑制单步马尔可夫抖动。
- **CRL**（Contrastive RL）：离线目标条件强化学习基线，用对比表征内积 $\phi(I _ t, \mathbf{a} _ t)^{\top} \psi(I _ T)$ 逼近未来状态可达概率，再以策略梯度向高价值动作更新。
- **LCBC** 与 **RT-1**：语言条件组中，LCBC 用冻结 MUSE 句向量经 FiLM 仿射层调制 $128 \times 128$ ResNet-34；[RT-1](/papers/rt-1/) 则输入 $6$ 帧 $320 \times 256$ 历史图像，经 EfficientNet-B3 + FiLM + TokenLearner 压缩后由 Transformer 自回归输出 $256\text{-bin}$ 离散化动作 token。

---

## 关键实验与消融

### 1. 真机操作数据集全景定位（原文 Table 1）

| 数据集 | 总轨迹数 | 技能类别 | 真实环境数 | 语言标注 | 数据开源 | 机器人本体公开可购 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BridgeData（原版）** | $7,200$ | $4$ | $12$ | 是 | 是 | 是（WidowX 250） |
| **BC-Z** | $25,877$ | $3$ | $1$ | 是 | 是 | 否（Google 私有臂） |
| **RT-1** | $130,000$ | $2 \sim 6$ | $3$ | 是 | 否 | 否（Everyday Robots） |
| **RoboSet** | $98,500$ | $6$ | $11$ | 是 | 是 | 是（Franka Panda） |
| **BridgeData V2** | **$60,096$** | **$13$** | **$24$** | **是** | **是** | **是（整套约 4000 美元）** |

### 2. 六种离线算法在同分布、未见泛化与跨机构零样本评测中的真实对比

原文分别在采集本部的见过任务（Seen Tasks）、未见物体与新环境（Unseen Objects/Environments，每任务 $10$ 次真机试验平均），以及**跨机构零样本迁移（Lab 1 伯克利 $\to$ Lab 2 异地高校独立搭建的同款 WidowX 工作台，光照、相机安装偏差与桌面物体实例全变）**上进行了真机闭环评测：

| 方法 | 任务条件模态 | 视觉输入与动作头特征 | 见过任务成功率 | 未见物体/环境成功率 | 跨机构 Lab 1 $\to$ Lab 2（零样本） |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GCBC** | 目标图像 $I _ T$ | $128^2$ 单帧 + 单峰高斯 MLP | **$0.49$** | **$0.60$** | $0.30 \to 0.13$ |
| **D-GCBC** | 目标图像 $I _ T$ | $128^2$ 单帧 + DDPM 扩散头 | **$0.49$** | $0.55$ | $0.23 \to 0.13$ |
| **ACT** | 目标图像 $I _ T$ | $128^2$ 单帧 + CVAE 动作分块 | $0.41$ | $0.28$ | — |
| **CRL** | 目标图像 $I _ T$ | $128^2$ 单帧 + 对比离线 RL | $0.42$ | $0.52$ | $0.13 \to 0.20$ |
| **LCBC** | 自然语言 $l$ | $128^2$ 单帧 + MUSE FiLM | $0.23$ | $0.08$ | — |
| **RT-1** | 自然语言 $l$ | $320 \times 256 \times 6$ 帧 + $256\text{-bin}$ 离散头 | **$0.49$** | $0.50$ | **$0.47 \to 0.40$** |

核心实验拆解：
1. **开放词表视觉接地（Grounding）鸿沟**：在未见物体上，目标图方法 GCBC 达到 $0.60$（目标帧直接画出了新物体该摆去哪，无需认识新名词），而从零在机器人数据上做图文绑定的 LCBC 暴跌至 **$0.08$**；RT-1 凭借更高分辨率（$320 \times 256$）、$6$ 帧历史消歧与离散分类动作头将未见泛化稳在 $0.50$，并在跨机构 Lab 2 零样本评测中仅从 $0.47$ 轻微降至 **$0.40$**（同期目标图方法因异地实验室临时拍摄的目标图存在视角与朝向歧义，跌至 $0.13 \sim 0.20$）。
2. **技能多样性正迁移消融（$0.30 \to 0.65$）**：控制总训练轨迹数几乎一致，仅在 $3$ 类抓放相关技能（约 $28,000$ 条）上训练的模型，面对未见抓放任务（$20$ 次试验）成功率仅为 **$0.30$**；而改用涵盖折叠、擦拭、开门等全部 $13$ 类技能（约 $27,000$ 条）混合训练后，未见抓放成功率翻倍跃升至 **$0.65$**——证实异构技能之间共享了空间对准、遮挡感知与夹爪姿态控制等底层表征。
3. **模型容量与数据量双重扩展律（Scaling Law）**：将 GCBC/LCBC 骨干从小型浅层网络逐步扩增至大模型、以及将训练子集从 $25\%$ 扩至 $100\%$ 时，见过与未见任务成功率均呈单调上升且未现饱和拐点。

---

## 失效边界与工程代价

1. **低成本舵机机械臂的精度上限与无力觉盲区**：WidowX 250 采用消费级 Dynamixel 舵机，连杆挠度与齿轮回差导致末端重复定位误差在数毫米至厘米级，且不具备六维力/力矩传感器或高分辨率触觉反馈，完全不适用于精密轴孔插装（peg-in-hole）、拧紧螺纹或恒力刮擦等接触力敏感任务（此类场景需转向 [RH20T](/papers/rh20t/)）。
2. **$5\text{ Hz}$ 采样率锁死准静态任务域**：每 $200\text{ ms}$ 下发一次指令无法支撑抛接、快速拨挡或双臂高频精细协同（如 [ACT-ALOHA](/papers/act-aloha/) 所需的 $50\text{ Hz}$ 伺服环）。
3. **无互联网多模态预训练时语言泛化脆弱**：LCBC 在新物体上跌至 $0.08$ 的实验直接证明，仅靠 $6\text{ 万}$ 条机器人轨迹内部的众包字幕不足以支撑开放世界名词接地，必须结合大规模图文预训练 VLM（如后续把 BridgeData V2 作为核心微调语料的 [RT-2](/papers/rt-2/) 与 [OpenVLA](/papers/openvla/)）。
4. **单本体与单采集中心偏置**：尽管覆盖 $24$ 个布置环境，全部原始数据均由单一机构在同款 $6\text{-DoF}$ 小臂展机械臂上采集，工作空间半径与相机俯角分布仍比跨洲分布式采集的 [DROID](/papers/droid/) 集中；此外混入的 $16.2\%$ 脚本失败轨迹若不加筛选直接喂给纯行为克隆，会拉低动作精度。

---

## 技术谱系与导读关联

- **直接演进链**：**BridgeData（Ebert et al., RSS 2022，$7.2\text{k}$ 轨迹）** $\to$ **BridgeData V2（CoRL 2023，$60.1\text{k}$ 轨迹 + 双条件 + $6$ 算法跨机构验证）** $\to$ 汇入 **[Open X-Embodiment](/papers/open-x-embodiment/)**、**[Octo](/papers/octo/)** 与 **[OpenVLA](/papers/openvla/)** 成为开源 VLA 社区使用率最高的核心真机评估基准（同时也催生了专门在仿真中镜像复刻 WidowX Bridge 台面做高相关性策略评测的 **[SIMPLER](/papers/simpler-env/)**）。
- **导读与同主题对照**：对应本站导读 [Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch14：模仿学习](../guide/ch14-imitation-learning.md)：
  - 与同为单本体真机大数据的 [DROID](/papers/droid/)（$18$ 台工业级 Franka Panda 跨 $564$ 个真实家庭/办公场景、$15\text{ Hz}$）相比，BridgeData V2 以约十分之一的硬件门槛换取了中小实验室直接购买同款 WidowX 真机复现的能力；
  - 与仿真长程语言基准 [CALVIN](/papers/calvin/)、[LIBERO](/papers/libero/) 对照阅读，可清晰辨析真机异地相机/光照偏移与仿真可控分布偏移在评测侧重点上的互补关系。

---

## 原文信息

- **标题**：BridgeData V2: A Dataset for Robot Learning at Scale
- **作者**：Homer Walke, Kevin Black, Abraham Lee, Moo Jin Kim, Max Du, Chongyi Zheng, Tony Zhao, Philippe Hansen-Estruch, Quan Vuong, Andre He, Vivek Myers, Kuan Fang, Chelsea Finn, Sergey Levine
- **会议**：Conference on Robot Learning (CoRL), 2023
- **链接**：[arXiv:2308.12952](https://arxiv.org/abs/2308.12952) · [项目主页](https://rail-berkeley.github.io/bridgedata/)

```bibtex
@inproceedings{walke2023bridgedatav2,
  title     = {BridgeData V2: A Dataset for Robot Learning at Scale},
  author    = {Walke, Homer and Black, Kevin and Lee, Abraham and Kim, Moo Jin and Du, Max and Zheng, Chongyi and Zhao, Tony and Hansen-Estruch, Philippe and Vuong, Quan and He, Andre and Myers, Vivek and Fang, Kuan and Finn, Chelsea and Levine, Sergey},
  booktitle = {Proceedings of the Conference on Robot Learning (CoRL)},
  year      = {2023}
}
```
