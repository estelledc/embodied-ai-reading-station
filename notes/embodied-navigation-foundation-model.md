---
title: "Embodied Navigation Foundation Model"
slug: embodied-navigation-foundation-model
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2509.12129"
venue: arXiv
year: 2025
era: frontier
num: 182
generated_at: 2026-07-14
---

# NavFoM：横跨四类移动本体与四大导航任务族的具身导航基座模型

## 一句话总结（TL;DR）

北京大学 EPIC 实验室联合银河通用（Galbot）、智源研究院等团队（Jiazhao Zhang、Zhizheng Zhang、He Wang 等人，arXiv:2509.12129，2025 年 9 月）针对具身导航领域长期按“单一任务 + 单一底盘 + 固定相机配置”割裂建模、且长时程多视角视频帧迅速撑爆大模型上下文预算的瓶颈，推出跨本体跨任务具身导航基座模型 **NavFoM（Embodied Navigation Foundation Model）**：
1. **统一时空视角标识（TVI Tokens）+ 预算感知遗忘曲线采样（BATS）**：基于 `DINOv2` + [SigLIP](/papers/siglip/) 双视觉编码与 **Qwen2-7B** 语言主干，设计 **Temporal-Viewpoint Indicator（TVI）词元**显式注入每帧观测的采集时刻与相机安装方位角，消除多机位与跨本体视角混淆；提出受人类遗忘曲线启发的 **Budget-Aware Temporal Sampling（BATS）**，在线数值求解指数衰减率 $k$，将任意长时程多相机历史严格锁定在固定词元预算 $B _ {\text{token}}$ 内。
2. **800 万导航样本统一预训练与零微调跨任务泛化**：在覆盖**四足机器狗、无人机（UAV）、轮式机器人与自动驾驶汽车**四大本体及 **VLN 语言导航、开放词汇找物（ObjectNav）、主动目标跟踪、自动驾驶**四大任务族的 **800 万条导航样本**（源自 1270 万处理实例管线）上统一训练；无需任务专门微调，在 **7 个公开基准**达到 SOTA 或强竞争水平（如 `VLN-CE RxR` 多视角成功率从 $56.3\%$ 跃升至 **$64.4\%$**，`HM3D-OVON` 零样本以 **$45.2\%$** 反超此前微调 SOTA $43.6\%$），并部署至人形、四足、无人机与轮式四类真机。

---

## 场景与核心痛点

机械臂操作领域早已涌现出 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)、[$\pi_0$](/papers/pi0/) 等基于 [Open X-Embodiment](/papers/open-x-embodiment/) 跨本体混训的通用操作基座；然而在“让机器人在三维物理空间中移动”的**具身导航（Embodied Navigation）**领域，模型长期被困在三个结构性孤岛里：

1. **任务定义与本体运动学高度割裂**：室内按自然语言走走廊（VLN-CE `R2R`/`RxR`）、去陌生房间找“灭火器”（ObjectNav `HM3D-OVON`）、紧跟移动行人（主动跟踪 `EVT-Bench`）、无人机三维飞行（`OpenUAV`）与城市道路驾驶（`nuScenes`/`NAVSIM`）各自拥有互不兼容的网络结构。一旦机器人从单前视相机的轮式底盘换成环视 4 相机的四足狗或三维机动无人机，视野高度、相机外参夹角与输出动作空间全变，旧模型只能推倒重训。
2. **原始视觉词元缺失“何时看、朝哪看”的时空几何坐标**：把多路相机跨越几百步的历史视频帧送进普通 VLM 时，ViT 切出的图像补丁（Patch Tokens）只编码画面纹理，完全不自带相机偏航/俯仰安装角与物理时间戳——模型根本分不清“画面里的那扇门”是 $2$ 秒前正前方相机拍到的，还是 $30$ 秒前左后方侧视相机扫过的，极易在十字走廊原地打转。
3. **长时程多视角视频流引爆上下文长度与板载推理延迟**：导航天然是部分可观测长序列决策（POMDP）。若机器人搭载 4 路相机持续行走数百步，视觉词元总数会以数万级线性膨胀，令 7B Transformer 的 $O(L^{2})$ 注意力计算与 KV 缓存瞬间失控；反之若粗暴采用“只保留最近 $K$ 帧”的滑动窗口截断，机器人又会彻底忘掉出发初期路过的关键路标（如“先路过厨房吧台，看到尽头书架后折返第二个房间”）。

---

## 方法拆解

NavFoM 将所有移动导航与具身空间问答统一建模为“给定多视角历史视频流与语言目标，在严格词元预算下预测未来连续空间轨迹点（Waypoints）或文本响应”的序列生成问题：

```text
【异构多源输入】 跨本体 (四足/无人机/轮式/汽车) N_cam 路第一视角历史视频流 {I_{t,v}}_{t=1..T} + 语言指令/目标描述 l
        │
        ▼ [1. 双视觉编码与空间压缩]
 DINOv2 (细粒度几何深度线索) + SigLIP (开放词汇语义对齐) ──► 特征融合与网格池化压缩 (每帧每视角 M_tok 个视觉词元)
        │
        ▼ [2. BATS 预算感知遗忘曲线采样 (严格控制总视觉词元 ≤ B_token)]
 按 P(t) = (1 - ε)·exp(k(t - T)/T) + ε 在线求解衰减率 k (Brent 法)
 ──► 当前帧 t=T 以 P(T)=1.0 全保留保障实时避障；近期帧高密采样；远期帧保留下界 ε=0.1 锚定早期全局路标!
        │
        ▼ [3. TVI 时空-视角指示词元注入 (Temporal-Viewpoint Indicator Tokens)]
 为每个保留的帧-视角块前置结构化 TVI Token: [Base 标识 ⊕ φ_time(t) 连续时间戳编码 ⊕ φ_angle(yaw, pitch) 相机视角编码]
        │
        ▼ [4. Qwen2-7B 统一多模态主干 + 双输出头]
 拼接 [采样的 (TVI + 视觉词元) 序列 | 语言指令词元] ──► Qwen2-7B 自回归/因果注意力推理
        ├──► 语言输出头 (Autoregressive Text Head)   ──► 空间场景问答 / 视频理解响应
        └──► 统一轨迹规划头 (Trajectory Planning Head) ──► 预测机器人本体坐标系下未来连续导航轨迹点 {(x_i, y_i, z_i, θ_i)}
```

### 1. 时空-视角指示词元（Temporal-Viewpoint Indicator, TVI Tokens）

为了在同一个 `Qwen2-7B` 主干里兼容单前视相机、三路广角相机乃至四路环视相机（如前 $0^{\circ}$、左 $+90^{\circ}$、右 $-90^{\circ}$、后 $180^{\circ}$）以及不同采样帧率，NavFoM 摒弃了写死相机槽位编号的做法，为每一组被保留的第 $t$ 时刻第 $v$ 路相机视觉特征块 $\mathbf{V} _ {t, v} \in \mathbb{R}^{M _ {\text{tok}} \times D}$ 构造显式的 **TVI 指示词元** $\mathbf{e} _ {\text{TVI}}(t, v) \in \mathbb{R}^{D}$：

$$\mathbf{e} _ {\text{TVI}}(t, v) = \mathbf{e} _ {\text{base}} + \phi _ {\text{time}}(t) + \phi _ {\text{angle}}\big(\psi _ {v}, \theta _ {v}\big)$$

其中 $\mathbf{e} _ {\text{base}}$ 为可学习基础模态锚点，$\phi _ {\text{time}}(t)$ 将该帧相对出发或当前时刻的物理时间偏移映射为连续傅里叶/MLP 嵌入，$\phi _ {\text{angle}}(\psi _ {v}, \theta _ {v})$ 将第 $v$ 路相机相对机器人本体前向坐标系的偏航角 $\psi _ {v}$ 与俯仰角 $\theta _ {v}$ 编码进同一隐空间（对于纯单帧图像 QA 任务仅激活基础组件，对于单视角视频 QA 激活时间组件，对于多相机具身导航同时激活时间与三维视角组件）。这样一来，无论测试时机器人挂载几颗相机、装在什么角度，主干都能直接从 $\mathbf{e} _ {\text{TVI}}$ 读出每块像素在自我中心时空坐标系中的确切方位。

### 2. 预算感知时序采样（BATS）：遗忘曲线与在线预算求根

设机器人当前行进至第 $T$ 个时间步，共挂载 $N _ {\text{cam}}$ 路相机，每路相机单帧压缩后产生 $M _ {\text{tok}}$ 个视觉（含 TVI）词元。若全量塞入上下文，视觉总词元数 $L _ {\text{raw}}(T) = T \cdot N _ {\text{cam}} \cdot M _ {\text{tok}}$ 会随时间无上限膨胀。NavFoM 提出 **BATS（Budget-Aware Temporal Sampling）**，设定硬性推理词元上限 $B _ {\text{token}}$（例如单相机取 $B = 1600$、四相机取 $B _ {\text{token}} = 2048$）：
- 当早期历史尚未超标（$L _ {\text{raw}}(T) \le B _ {\text{token}}$）时，100% 保留全部历史观测；
- 一旦 $L _ {\text{raw}}(T) > B _ {\text{token}}$，模仿艾宾浩斯人类记忆遗忘曲线，将历史时刻 $t \in \lbrace 1, 2, \dots, T \rbrace$ 的帧保留采样概率 $P(t)$ 定义为带非零记忆底数 $\epsilon \in (0, 1)$（原文典型值 $\epsilon = 0.1$）的指数衰减函数：

$$P(t) = (1 - \epsilon) \exp\left(\frac{k (t - T)}{T}\right) + \epsilon, \qquad k > 0$$

其中每一项的物理职责极为清晰：
1. **当前最新帧强制无损（$t = T$）**：代入 $t = T$ 得 $\exp(0) = 1 \implies P(T) = (1 - \epsilon) + \epsilon = \mathbf{1.0}$，确保当前时刻所有相机的画面 100% 进入模型，绝不因采样漏掉眼前刚冒出来的障碍物或房门；
2. **远期路标保底不归零（$t \ll T$）**：即便步数 $T$ 极大、指数项趋近于 $0$，最早期帧的保留概率依然有严格正下界 $P(t) > \epsilon = 0.1$，以稀疏锚点形式留住出发走廊与早期途经房间的全局拓扑记忆；
3. **严格服从预算的在线求根（Brent's Method）**：衰减速率 $k > 0$ 不是写死的超参数，而是在每个时间步 $T$ 根据总期望词元预算方程（可用一维数值求根算法 Brent 法在微秒级精确解出唯一正根 $k^{\ast}$）动态自适应调节：

$$N _ {\text{cam}} \cdot M _ {\text{tok}} \sum _ {t=1}^{T} \left[ (1 - \epsilon) \exp\left(\frac{k (t - T)}{T}\right) + \epsilon \right] = B _ {\text{token}}$$

#### 最小手算算例（四相机机器狗走到第 $T = 50$ 步时 BATS 如何把 $12{,}800$ 词元压进 $2048$ 预算）

设一台环视四足机器狗搭载 $N _ {\text{cam}} = 4$ 路相机，每路单帧压缩为 $M _ {\text{tok}} = 64$ 个词元（即每个完整时间步占 $4 \times 64 = \mathbf{256}$ 个词元），部署显存与实时延迟锁定的总视觉词元预算为 $B _ {\text{token}} = \mathbf{2048}$（恰好容纳 **8 个等效完整时间步**），取记忆保底下界 $\epsilon = 0.1$。当机器狗行进到第 $T = 50$ 步时：
1. **未压缩原始开销**：$L _ {\text{raw}}(50) = 50 \times 256 = \mathbf{12{,}800}$ 个视觉词元，超出预算 **$6.25$ 倍**，直接推理会导致注意力计算量暴增约 $6.25^{2} \approx 39$ 倍！
2. **手算求解预算衰减率 $k$**：用积分近似离散求和 $\sum _ {t=1}^{T} P(t) \approx \epsilon T + (1 - \epsilon) \int _ {0}^{T} \exp\big(\frac{k(t - T)}{T}\big) \mathrm{d}t = \epsilon T + (1 - \epsilon) \frac{T}{k} (1 - e^{-k})$。要求总保留等效步数等于 $B _ {\text{token}} / 256 = 8.0$ 步，代入 $T = 50, \epsilon = 0.1$：
   $$0.1 \times 50 + 0.9 \times \frac{50}{k} (1 - e^{-k}) = 8.0 \implies 5.0 + \frac{45}{k} (1 - e^{-k}) = 8.0 \implies \frac{45}{k} \approx 3.0 \implies k^{\ast} \approx \mathbf{15.0}$$
3. **逐时段采样密度检验（代入 $k^{\ast} = 15.0$）**：
   - **当前时刻 $t = 50$**：$P(50) = 0.9 e^{0} + 0.1 = \mathbf{1.000}$（眼前 4 路环视画面 $256$ 个词元悉数保留，局部避障零盲区）；
   - **刚转过弯的 $t = 48$（2 步前）**：$P(48) = 0.9 \exp(-15 \times 2 / 50) + 0.1 = 0.9 e^{-0.6} + 0.1 \approx \mathbf{0.594}$（近六成高密保留，维持局部连续运动感知）；
   - **半程历史 $t = 25$**：$P(25) = 0.9 e^{-7.5} + 0.1 \approx \mathbf{0.1005}$；
   - **出发起点 $t = 2$**：$P(2) = 0.9 e^{-14.4} + 0.1 \approx \mathbf{0.1000}$（维持 $10\%$ 稀疏抽帧，前 $40$ 步历史共稳定抽出约 $4$ 个锚点帧，刚好记住所穿过的客厅与楼梯口），而传给 `Qwen2-7B` 的视觉序列总长始终纹丝不动地钉死在 **$2048$ 个词元**！

### 3. 跨本体轨迹输出与 800 万/1270 万多源数据管线

为抹平四足步态、轮式差速、汽车阿克曼转向与无人机旋翼底层电机接口的异构性，NavFoM 的统一轨迹规划头不在关节扭矩层纠缠，而是直接在**机器人自我中心三维局部坐标系**下预测未来连续航路点轨迹序列（二维地面本体聚焦平面位姿 $(x, y, \theta)$，三维无人机扩展高度维 $z$），再交由各本体自带的成熟底层跟踪控制器（如 MPC / PID / 强化学习步态控制器）转换为关节或电机指令。在数据侧，团队收集并清洗了总计 **1270 万条多模态处理实例**（涵盖多视角视频 QA 与空间理解），从中提炼出 **800 万条标准化跨任务导航样本**（整合室内 VLN、[Habitat](/papers/habitat/) `HM3D-OVON`、主动目标跟踪、`OpenUAV` 无人机航迹与 `nuScenes`/`NAVSIM` 自动驾驶轨迹）开展单一权重联合预训练。

---

## 关键实验与消融

NavFoM 使用**同一套预训练权重（不做针对单个下游基准的专门微调）**，在跨越四大导航任务族的 **7 个公开权威基准**（涵盖 `VLN-CE R2R`、`VLN-CE RxR`、`HM3D-OVON`、`EVT-Bench`、`OpenUAV`、`nuScenes` / `NAVSIM` 等）以及**人形机器人、四足机器狗、无人机与轮式机器人**四类真实物理硬件上完成了系统评测。

### 1. 代表性公开基准核心指标对照（原文评测表汇总）

| 导航任务族与公开基准 | 观测/评测设定 | 先前代表基线 / 专用微调 SOTA | **NavFoM（统一基座模型）** | 关键突破意义 |
| --- | :---: | :---: | :---: | --- |
| **连续环境语言导航 `VLN-CE RxR`** (Val-Unseen) | 多相机环视（Multi-View） | $56.3\%$ SR | **$64.4\%$ SR（$+8.1\text{ pp}$）** | TVI 指示词元彻底释放了多视角环视相机的空间消歧增益 |
| **连续环境语言导航 `VLN-CE RxR`** (Val-Unseen) | 单前视相机（Single-View） | $51.8\%$ SR | **$57.4\%$ SR（$+5.6\text{ pp}$）** | 证明同一权重退化至单相机配置时依然大幅领先单视角基线 |
| **开放词汇目标找物 `HM3D-OVON`** (Val-Unseen) | **零样本（Zero-Shot）** vs 微调基线 | $43.6\%$ SR（此前**有监督微调** SOTA） | **$45.2\%$ SR（零样本直测！）** | 首次以零样本通用导航基座反超针对该数据集专门微调的专家模型 |
| **主动跟踪 / 无人机 / 自动驾驶**（`EVT-Bench` / `OpenUAV` / `NAVSIM` 等） | 跨本体统一轨迹预测 | 各赛道任务专用模型 | **全线达到 SOTA 或强竞争性能** | 验证了地面室内、低空三维与城市道路共享空间运动先验的可行性 |

### 2. TVI 与 BATS 关键消融结论

1. **去掉 TVI 视角与时间标识**：在多相机输入或跨相机配置迁移时，若剥离 TVI 词元仅按序列顺序硬拼视觉特征，模型在转弯路口极易混淆侧视与前视画面方位，多相机相对单相机的成功率增益大幅缩水甚至倒退。
2. **BATS 对比均匀抽帧（Uniform Sampling）与滑窗截断（Sliding Window）**：在固定词元预算（如 $B = 1600$ 或 $B _ {\text{token}} = 2048$）约束下，滑窗截断在长路径后半程丢失早期指令路标导致迷路，均匀抽帧又稀释了脚下最近几秒的近场避障分辨率；BATS 凭借“近期满帧 + 远期 $\epsilon$ 保底”的指数曲线在长程成功率与恒定推理延迟之间取得了显著更优的帕累托前沿。

---

## 失效边界与工程代价

1. **BATS 极限长时程下的“底数饱和退化”与瞬时线索漏采风险**：注意手算公式中的一个硬数学约束——当行进步数 $T$ 增长到使保底项满足 $\epsilon \cdot T \cdot N _ {\text{cam}} \cdot M _ {\text{tok}} \ge B _ {\text{token}}$ 时（例如上述算例中 $\epsilon = 0.1$，一旦 $T \ge 80$ 步，光保底项 $0.1 \times 80 \times 256 = 2048$ 就已吃满全部预算！），指数项被迫压缩至零或必须进一步调低 $\epsilon$，此时远期历史退化为极稀疏随机抽样；若某个关键线索（如门牌号“302”）只在 60 步前的一帧画面里一闪而过，随机丢帧会导致不可逆的记忆丢失，尚不具备显式三维拓扑地图或语义场景图（Scene Graph）的永久精确检索能力。
2. **7B 多模态主干对微型无人机等低功耗边缘平台的算力挤压**：`DINOv2` + `SigLIP` + `Qwen2-7B` 组合虽控制住了词元预算 $B _ {\text{token}}$，但模型本体权重仍需约 14GB–16GB（FP16/BF16）或 5GB–8GB（量化后）显存；在载重仅数百克的小型无人机或低功耗家庭服务底盘上很难纯靠机载芯片跑满高频推理，真机实验往往依赖局域网图传卸载至边缘工作站 GPU，受限于无线链路抖动。
3. **几何航路点输出与复杂接触动力学/动态人群社交规范的解耦断层**：NavFoM 输出的是纯运动学局部航路点轨迹 $(x, y, z, \theta)$，本身不感知地面湿滑摩擦系数、无人机阵风扰动、透明落地玻璃反光盲区或医院走廊里行人的社交礼让心理——一旦底层跟踪控制器在楼梯暗坎或拥挤人流中出现较大跟踪偏差，高层视觉轨迹预测仍可能发生擦碰或死锁。

---

## 技术谱系与导读关联

- **教程主线锚点**：填补了本站从“固定桌面机械臂操作”迈向“三维空间全本体移动”的关键拼图，关联 [Ch04: 具身智能全景地图](../guide/ch04-landscape.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（多模态基座向导航轨迹预测的延伸）以及 [Ch17: Sim-to-Real 虚实迁移](../guide/ch17-sim-to-real.md)（从 [Habitat](/papers/habitat/) / [Habitat 3.0](/papers/habitat-3/) 仿真大规模预训练迁往四类物理真机）。
- **横向相关工作坐标**：
  - 对比操作侧跨本体先驱 [Open X-Embodiment](/papers/open-x-embodiment/) / [Octo](/papers/octo/) / [$\pi_0$](/papers/pi0/)：后三者统一的是不同机械臂的末端夹爪轨迹，NavFoM 则首次在 **800 万导航样本**规模上把四足、无人机、轮式与自动驾驶汽车统一进同一套多相机时空架构；
  - 对比 [Navigation World Models](/papers/navigation-world-models/)：后者通过生成未来第一视角视频帧来做路径想象与规划（推理计算昂贵），NavFoM 则通过 **TVI + BATS** 直接将受控预算的历史多视角特征端到端映射为连续轨迹点，更契合实时闭环部署；
  - 对比 [移动服务机器人基础模型综述](/papers/mobile-service-robot-foundation-survey/)、[RoboNeuron](/papers/roboneuron/) 与 [Toward Embodied AGI](/papers/embodied-agi-road-ahead/)：NavFoM 为移动服务机器人提供了接近 L3“跨任务跨本体条件泛化”的导航大脑原型，工程落地时恰好可通过 [RoboNeuron](/papers/roboneuron/) 的常驻 `Complex Path` 接入底层 ROS 2 局部避障与底盘控制器。

---

## 原文信息

```bibtex
@article{zhang2025navfom,
  title   = {Embodied Navigation Foundation Model},
  author  = {Zhang, Jiazhao and Li, Anqi and Qi, Yunpeng and Li, Minghan and Liu, Jiahang and Wang, Shaoan and Liu, Haoran and Zhou, Gengze and Wu, Yuze and Li, Xingxing and Fan, Yuxin and Li, Wenjun and Chen, Zhibo and Gao, Fei and Wu, Qi and Zhang, Zhizheng and Wang, He},
  journal = {arXiv preprint arXiv:2509.12129},
  year    = {2025},
  url     = {https://arxiv.org/abs/2509.12129}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2509.12129](https://arxiv.org/abs/2509.12129)
- **项目主页**：[https://pku-epic.github.io/NavFoM-Web/](https://pku-epic.github.io/NavFoM-Web/)
