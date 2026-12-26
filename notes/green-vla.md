---
title: "Green-VLA: Staged Vision-Language-Action Model for Generalist Robots"
slug: green-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2602.00919"
venue: arXiv
year: 2026
era: frontier
num: 171
generated_at: 2026-07-14
---

# Green-VLA：面向 32-DoF 人形与多本体真机落地的五阶段课程及推理期引导栈

## 一句话总结（TL;DR）

Sber Robotics Center 团队（Apanasevich 等人，arXiv:2602.00919，2026 年 2 月）针对纯模仿学习 VLA 在走向上半身 **32 自由度（DoF）人形机器人（Green Humanoid）** 与双臂真机长程作业时面临的“数据源速度/质量参差不齐、行为克隆在接触边缘饱和且耗时拖沓、完成任务后不知何时停机”三大工程瓶颈，构建了基于 `PaliGemma-3B` 底座的 4B 全栈通用策略 **Green-VLA**：
1. **L0 → L1 → R0 → R1 → R2 五阶段风险解耦训练课程 + DataQA 光流重采样**：将网页物理接地（L1，逾 $2400$ 万样本）、跨本体机器人预训练（R0，约 **$3,000$ 小时**示范在 $48 \times \text{H100}$ 上训练超 $10^5$ 步，配套 **DataQA** 质量过滤与基于光流的跨数据集运动速度归一化，将 $48$ 小时原始人形遥操作扩增为 $167$ 小时高质量训练流）、目标本体精调（R1）与 **强化学习策略对齐（R2）** 逐级解耦，突破纯行为克隆的长程恢复与效率天花板。
2. **固定语义掩码动作空间 + 推理期三重安全增强（进度终止 + OOD 检测 + JPM 引导）**：在流匹配控制器外层集成任务进度/结束预测、分布外（OOD）风险监测及**联合三维目标预测引导（Joint-Prediction-based Guidance, JPM）**，在真实双臂 ALOHA 桌面清理基准上，仅 `Green-VLA (R0)` 即取得 **$69.5\\%$** 首件成功率与 **$1\text{分}35\text{秒}$** 平均完工耗时，成功率接近 [$\pi_0$](/papers/pi0/)（$35.6\\%$，$2\text{分}59\text{秒}$）与 `AgiBot GO-1`（$38.4\\%$，$3\text{分}57\text{秒}$）的**两倍，且作业速度快出近一倍**。

---

## 场景与核心痛点

把实验室论文里的 3B–7B VLA 真正搬上带双灵巧手、双臂、躯干与主动头部的 **32-DoF 人形机器人**做连续货架分拣或桌面清理时，单纯靠“堆更多模仿学习轨迹”无法解决三个真机落地死穴：

1. **多源遥操作数据的“慢动作污染”与质量良莠不齐**：公开数据集与不同人类操作员采集的遥操作轨迹存在巨大速度断层——新手在接近细小螺丝刀时反复犹豫停顿、画面失焦模糊，若不加区分直接按固定物理采样间隔混训，策略会把人类的“犹豫慢动作和原地呆滞”一并学成平均速度场，导致真机干活慢如蜗牛且容易卡死在局部零速度鞍点。
2. **高自由度跨形态（单臂 7-DoF $\leftrightarrow$ 双臂 14-DoF $\leftrightarrow$ 人形上半身 32-DoF）动作对齐难**：人形机器人不仅有双臂手腕，还有躯干俯仰、颈部云台视角追踪与多指手关节；如何让 3,000 小时普通单/双臂夹爪数据真正帮到只有几十小时数据的 32-DoF 人形本体，必须有一套不丢失物理通道语义的掩码统一接口。
3. **纯行为克隆（BC）缺乏失败自恢复、不知何时停机且抓不准未见长尾商品**：离线模仿轨迹几乎全是“一次抓准”的顺风局，一旦真机夹爪轻微滑脱，纯 BC 策略便陷入训练未见的分布外状态而呆立或乱挥；同时常规 VLA 缺少显式的“子任务已完成（Episode-End）”信号与三维空间目标锚点，面对超市货架上从未见过的新包装商品容易抓偏或完成后反复多余触碰。

---

## 方法拆解

Green-VLA（总参数约 **4B**，采用 **PaliGemma-3B** 视觉语言骨干耦合条件流匹配连续动作专家）是一套贯穿“**数据清洗变速 → 五阶段课程训练 → 推理期闭环引导与安全护栏**”的完整机器人基础模型工程体系：

```text
【一、DataQA 数据治理与光流时间重采样管线】
  原始异构轨迹 (~3,000h 机器人数据 + 48h Green 人形原始采集)
    ──► DataQA 多维质检 (剔除运动抖动不平滑、图像运动模糊、状态零方差静止帧)
    ──► 基于光流幅值的时间重采样 (Optical-Flow Temporal Resampling: 统一异构采集员快慢节奏，人形有效数据扩至 167h!)
    ──► 统一语义槽位动作空间 A ∈ R^{H × D_uni} (配本体有效自由度掩码 M_e + 控制类型/频率提示)

【二、五阶段风险隔离训练课程 (L0 ──► L1 ──► R0 ──► R1 ──► R2)】
  L0: PaliGemma-3B 基础 VLM 权重
   ▼
  L1: 物理空间多模态接地预训练 (>24M 非机器人图文/空间可供性/三维指代样本)
   ▼
  R0: 跨本体通用机器人预训练 (~3,000h 多机器人轨迹 + >24M 多模态混训，48×H100 跑超 10^5 步)
   ▼
  R1: 目标本体专项 SFT 适配 (如针对 32-DoF Green 人形机器人躯干+双臂+灵巧手运动学精调)
   ▼
  R2: 强化学习策略对齐 (RL Policy Alignment: 优化长程成功率、滑脱失败重抓恢复与完工周期耗时!)

【三、真机推理期闭环控制护栏】
  高层 Task Planner 拆分子任务 ──► Green-VLA 主策略 + JPM (3D 目标联合预测引导流匹配去噪方向)
                               ──► 实时输出 Episode-Progress 终止信号 + OOD 异常检测告警
```

### 1. DataQA 质检、光流时间重采样与统一掩码动作空间

在喂入模型前，Green-VLA 对数千小时异构轨迹做两道关键物理预处理：
1. **DataQA 自动质量过滤**：联合计算关节轨迹高阶差分平滑度（滤除电机剧烈抽搐）、视频帧拉普拉斯清晰度（滤除严重运动模糊）、视觉场景多样性及状态方差（切除长段无意义静止帧）。
2. **基于视觉光流的时间重采样（Optical-Flow-Based Temporal Resampling）**：不同数据集甚至同一采集员早晚班的操作快慢可相差 $2\sim 3$ 倍。管线统计相邻帧间画面有效运动区域的平均光流位移幅值 $\bar{f} _ t = \frac{1}{\lvert \Omega \rvert}\sum _ {p \in \Omega} \lVert \mathbf{u} _ t(p) \rVert _ 2$，将画面几乎不动的拖沓慢帧抽稀加速、将高速运动段插值加密，使所有轨迹在“每控制步对应的物理视觉推进量”上对齐，并通过多倍率速度重采样与重定向把 **48 小时原始 Green 人形机器人采集数据扩展为 167 小时高质量有效训练轨迹**。
3. **固定语义槽位与掩码流匹配损失（Masked Unified Action Loss）**：定义覆盖移动底盘、躯干、双臂末端/关节、双夹爪/多指手及头部云台的统一固定语义布局向量 $\mathbf{a} \in \mathbb{R}^{D _ {\text{uni}}}$。对于仅拥有部分自由度的具体本体 $e$（如双臂 ALOHA $14\text{D}$ 或上半身 $32\text{-DoF}$ Green 人形），通过本体二值掩码矩阵 $\mathbf{M} _ e \in \lbrace 0, 1 \rbrace^{H \times D _ {\text{uni}}}$ 仅在真实物理存在的通道上回传条件流匹配速度场梯度：

$$\mathcal{L} _ {\text{R0/R1}}(\theta) = \mathbb{E} _ {e, \tau, \mathbf{A} ^ 0, \mathbf{A} ^ 1} \left[ \frac{1}{\lVert \mathbf{M} _ e \rVert _ 1} \Big\lVert \mathbf{M} _ {e} \odot \Big(\mathbf{v} _ {\theta}\big(\mathbf{A} ^ {\tau}, \tau \mid \mathbf{o} _ t, \ell, c _ e\big) - \big(\mathbf{A} ^ {1} - \mathbf{A} ^ {0}\big)\Big) \Big\rVert _ {2}^{2} \right]$$

其中 $c _ e$ 为控制类型（笛卡尔/关节）与频率提示词，确保“左臂手腕前伸”无论在单臂台架、ALOHA 还是 Green 人形上永远对齐到同一组固定语义神经元，杜绝通道串位。

### 2. 五阶段渐进课程（L0–L1–R0–R1–R2）与推理期 JPM 三维引导

为什么不把所有数据混成一锅端到端训到底，而要拆成 **L0/L1/R0/R1/R2** 五个阶段？因为每一阶段解决的是完全不同性质的误差源：
- **L0 $\to$ L1（从通用看图说话到物理三维接地）**：基于 `PaliGemma-3B`（L0），在超过 **2400 万条**非机器人网页与三维空间接地多模态样本上完成 L1 预训练，植入物体可供性、空间遮挡与三维相对方位先验；
- **R0（跨本体规模化运动先验）**：混合约 **3,000 小时**多源机器人操作轨迹与 $>24\text{M}$ 多模态样本（保留通用视觉语言不遗忘），在 **$48 \times \text{H100}$** 集群上训练超 **$10^5$ 优化步**，练出能直接泛化多平台的通用基座 `Green-VLA (R0)`；
- **R1 $\to$ R2（从目标身体模仿到强化学习闭环提速与自恢复）**：先用 R1 SFT 精细对齐目标平台（如 32-DoF Green 人形上半身逆运动学与灵巧手接触特性），再在 **R2 阶段引入强化学习策略对齐（RL Policy Alignment）**——针对任务成功与否、失败滑脱后的二次重抓恢复（Recovery）以及动作链总步数（惩罚无谓徘徊）施加奖励优化，打破纯模仿学习“不会纠错、越走越慢”的上限。

在**真机推理运行期**，高层任务规划器（Task Planner）将复杂用户指令拆分为原子子任务流，底层 Green-VLA 控制器额外激活三项实时护栏：
1. **联合预测引导（Joint-Prediction-based Guidance, JPM）**：模型在生成动作块的同时联合预测目标物体的三维交互点/关节目标估计 $\hat{\mathbf{y}} _ {\text{target}}$，并在流匹配欧拉积分去噪步中用该显式目标残差修正速度场方向，大幅提升对超市货架上**未见新商品（Unseen Objects）**的首次抓取命中率；
2. **回合进度预测（Episode-Progress Prediction）**：实时输出当前子任务完成进度标量 $\hat{p} _ t \in [0, 1]$，一旦 $\hat{p} _ t \ge \tau _ {\text{end}}$ 立即干净利落地切换至下一子任务，消除传统 VLA 放好物体后仍在原地抽搐碰倒物体的顽疾；
3. **分布外（OOD）异常检测**：实时监测观测特征与正常执行流形的偏离度，遇到突发人为干扰或严重滑脱时触发安全接管或重规划。

### 3. 最小数值算例（光流速度归一化与真机桌面清理周期效率账本）

结合原文双臂 ALOHA 真机桌面连续清理实验（Table 2）算清“为什么同样做流匹配 VLA，Green-VLA 能比 $\pi_0$ 快出近一倍且成功率翻番”：
1. **光流重采样消除拖沓慢帧**：假设原始数据集中某新手采集员把胶带抓进收纳盒耗时 $12.0\text{ s}$（其中前 $4.0\text{ s}$ 悬停犹豫，画面平均光流 $\bar{f} _ t < 0.3\text{ px/frame}$；后 $8.0\text{ s}$ 正常移动，$\bar{f} _ t \approx 4.5\text{ px/frame}$）。若原样训练，模型在起始位学到的期望速度场为 $(0 \times 4 + v _ {\text{norm}} \times 8) / 12 = 0.67 v _ {\text{norm}}$ 且方差极大；经 DataQA 静止帧裁剪与光流匀速化重采样后，整条有效示范被压缩为紧凑连贯的 $7.5\text{ s}$ 满速平滑轨迹。
2. **真机连续作业时间与有效吞吐率手算（对照原文 Table 2）**：
   - 在真实双臂 ALOHA 清理桌面杂物任务中，[$\pi_0$](/papers/pi0/) 首件物品成功率为 **$35.6\\%$**，平均单轮耗时 $2\text{m }59\text{s} = \mathbf{179\text{ s}}$；`AgiBot GO-1` 首件成功率为 **$38.4\\%$**，平均单轮耗时 $3\text{m }57\text{s} = \mathbf{237\text{ s}}$；
   - **`Green-VLA (R0)`** 首件成功率达 **$69.5\\%$**，平均单轮耗时仅 $1\text{m }35\text{s} = \mathbf{95\text{ s}}$！
   - 折算**单位时间期望有效成功吞吐量（Expected Successful Picks per Hour，$\text{SR} \times \frac{3600}{T _ {\text{avg}}}$）**：
     - $\pi_0$：$0.356 \times (3600 / 179) \approx \mathbf{7.16\text{ 次成功/小时}}$；
     - `AgiBot GO-1`：$0.384 \times (3600 / 237) \approx \mathbf{5.83\text{ 次成功/小时}}$；
     - **`Green-VLA (R0)`**：$0.695 \times (3600 / 95) \approx \mathbf{26.34\text{ 次成功/小时}}$——综合有效作业产率达到 $\pi_0$ 的 **$3.68$ 倍**、GO-1 的 **$4.52$ 倍**！这就是“DataQA 光流提速 + 进度预测果断收尾 + JPM 一次抓准减少空抓重试”叠加后的真实工程复利。

---

## 关键实验与消融

Green-VLA 横跨标准仿真基准（[CALVIN](/papers/calvin/)、Bridge WidowX）、双臂 **ALOHA 真机桌面清理**以及 **32-DoF Green 人形机器人实体货架拣选与家务部署**进行了验证。

### 1. 真机双臂 ALOHA 复杂桌面清理横向对比（原文 Table 2）

| 参评通用 VLA 基座 | 胶带 (`Tape`) SR | 钳子 (`Pliers`) SR | 螺丝刀 (`Screwdrivers`) SR | **首件清理成功率 (`First Item SR`)** | **平均完工总耗时 (`Avg. Time`)** |
| --- | :---: | :---: | :---: | :---: | :---: |
| [$\pi_0$](/papers/pi0/) (3.3B Flow 基线) | — | — | — | $35.6\\%$ | $2\text{m }59\text{s}\ (179\text{ s})$ |
| `AgiBot GO-1` | — | — | — | $38.4\\%$ | $3\text{m }57\text{s}\ (237\text{ s})$ |
| **`Green-VLA (R0)`（4B · 本文预训练基座）** | **$83.1\\%$** | **$63.7\\%$** | **$52.1\\%$** | **$69.5\\%$** | **$1\text{m }35\text{s}\ (95\text{ s})$** |

**细项物理难度洞察**：注意在同一 `Green-VLA (R0)` 下，宽厚易抓的胶带卷（`Tape`）高达 **$83.1\\%$**，中等厚度的钳子（`Pliers`）为 **$63.7\\%$**，而贴紧桌面、直径极细且对夹爪俯仰高度毫米级敏感的螺丝刀（`Screwdrivers`）降至 **$52.1\\%$**——诚实反映了细扁贴地金属工具依然是纯视觉夹爪控制的物理硬骨头。

### 2. R1/R2 阶段对齐与 JPM 推理引导增益

在 32-DoF Green 人形机器人真机评测与长程任务消融中，论文进一步证实：
- 从 R0 经 R1 推进到 **R2（RL 策略对齐）** 后，长程连续多物品分拣的**中途滑脱恢复成功率与指令严格遵从度显著攀升**，同时进一步压缩了多余试探动作链长度；
- 开启 **JPM 联合三维目标引导** 与 **Episode-Progress 终止预测** 后，面对货架上训练未见的新包装零售商品（电商分拣场景），首次伸手对准精度与子任务切换稳定性明显优于无引导纯流匹配采样。

---

## 失效边界与工程代价

1. **五阶段全流水线训练与真机 RL 的重资产门槛**：复刻完整 R0 阶段需要约 $3,000$ 小时清洗后的多机器人轨迹与 **$48 \times \text{H100}$ 训练超 $10^5$ 步**，而 R2 强化学习对齐阶段高度依赖目标真机（如 Sber 自研的 32-DoF Green 人形硬件）闭环交互采样与安全保护工装，中小型高校实验室难以从头全量复现整套五阶段权重。
2. **DataQA 强过滤潜在的“长尾纠错样本误杀”风险**：DataQA 按轨迹平滑度与速度方差筛除“犹疑抖动帧”虽然大幅提升了常规抓取的干脆度，但人类在遇到意外卡阻时的精细试探与微调解卡动作在统计上恰恰表现为低速高频波动，过度清洗可能削弱极端卡死工况下的柔顺解卡先验（需靠 R2 阶段 RL 重新补回）。
3. **仅限 32-DoF 上半身双臂灵巧操作，尚未闭环双足动态行走全身平衡**：论文中的 Green 人形机器人聚焦于 32-DoF 上半身（头部、躯干、双臂与手部）及移动底盘/站立作业，尚未将高动态双足步态抗冲击控制与双臂大负载扰动整合进单一端到端毫秒级力矩环（全身快慢异步耦合参见 [DuoCore-FS](/papers/fast-slow-vla/)）。

---

## 技术谱系与导读关联

- **教程主线锚点**：横跨 [Ch04: 具身智能技术版图](../guide/ch04-landscape.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（工业级 VLA 训练工程管线）、[Ch16: 强化学习基础](../guide/ch16-rl-basics.md)（R2 阶段用 RL 突破模仿学习天花板，可与 [DPPO](/papers/dppo/) 互参）及 [Ch17: Sim-to-Real 与真机部署](../guide/ch17-sim-to-real.md)。
- **工业级多阶段通用 VLA 技术报告横向对照**：
  - [$\pi_0$](/papers/pi0/) / [$\pi _ {0.5}$](/papers/pi05/)：同样采用 `PaliGemma-3B + Flow-Matching` 底座与“跨本体预训练 + 下游高质量后训练”两级配方；
  - [Qwen-VLA](/papers/qwen-vla/)：侧重把操作、室内导航与第一视角人手视频收进同一 DiT 模型；
  - **Green-VLA（本文）**：最突出的贡献在于**真机工业落地全链路细节的透明拆解**——把最影响真机体感却常被学术论文略过的 **DataQA 脏数据剔除、光流跨采集员变速对齐、R2 强化学习提速纠错、Episode-Progress 停机判据与 JPM 未见物体引导** 完整闭环到了 32-DoF 人形机器人上。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2602.00919](https://arxiv.org/abs/2602.00919)
- **PDF 链接**：[https://arxiv.org/pdf/2602.00919](https://arxiv.org/pdf/2602.00919)

```bibtex
@article{apanasevich2026greenvla,
  title   = {Green-VLA: Staged Vision-Language-Action Model for Generalist Robots},
  author  = {I. Apanasevich and Mikhail Artemyev and Ruslan Babakian and Polina Fedotova and Denis Grankin and E. Kupryashin and A. Misailidi and D. Nerus and A. Nutalapati and Gennady Sidorov and others},
  journal = {arXiv preprint arXiv:2602.00919},
  year    = {2026},
  url     = {https://arxiv.org/abs/2602.00919}
}
```
