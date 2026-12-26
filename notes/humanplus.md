---
title: "HumanPlus"
slug: humanplus
topic: imitation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2406.10454"
venue: CoRL
year: 2024
era: frontier
num: 58
generated_at: 2026-07-01
---

# HumanPlus：单目全身影子遥操与双目视觉前向动力学人形模仿学习

## 核心贡献（TL;DR）

Fu 等人（CoRL 2024，arXiv:2406.10454）在 33 自由度成人尺寸双足人形机器人（改装 Unitree H1：$19\text{ DoF}$ 躯干双腿双臂 + $2 \times 6\text{ DoF}$ 因时灵巧手 + $2 \times 1\text{ DoF}$ 定制手腕）上，打通了低成本“全身实时影子遥操采数 $\to$ 少样本视觉自主模仿”全栈闭环：
1. **50 美元单目 RGB 影子跟随接口 + IsaacGym 低层全身 RL 跟踪器**：在仿真中用 40 小时 AMASS 人类动捕库训练任务无关的 $50\text{ Hz}$ **Humanoid Shadowing Transformer** 并零样本迁移真机（横向抗推力达 $70\text{--}100\text{ N}$，抗扰恢复快至 $1.2\text{ s}$）；采数时仅靠 1 个普通 RGB 摄像头运行 `WHAM` + `HaMeR` 实时提取操作员全身与手指姿态，单人站在旁边做动作即可驱动人形机器人同步跟做并录制头部双目第一视角数据。
2. **高层双目模仿策略 HIT（Humanoid Imitation Transformer）**：将 [ACT](/papers/act-aloha/) 改造为仅解码器（Decoder-only）结构，在预测未来 $k = 50$ 步全身目标姿态的同时，**强制附加未来双目图像特征的前向动力学 L2 预测损失**，根治高维全身模仿中“偷懒过拟合本体关节角、无视视觉画面”的顽疾。仅凭 **25–40 条示范**，在穿鞋系带起身行走（$60\\%$ vs ACT $0\\%$）、打字（$80\\%$）、叠卫衣（$100\\%$）、仓库卸货（$90\\%$）等 6 项真机全身任务上全面跑通。

---

## 场景与核心痛点

把桌面双臂（[ALOHA](/papers/act-aloha/)）或轮式双臂（[Mobile ALOHA](/papers/mobile-aloha/)）的成功配方搬到双足人形机器人上，立刻撞上三道耦合难题：

1. **高重心双足倒立摆动态失稳**：身高 $180\text{ cm}$ 的人形机器人弯腰探手抓地上鞋子或双手从货架搬下重箱时，全身质心（CoM）剧烈前移；传统“下半身只训走路控制器 + 上半身独立做位置遥操”一旦大幅挥臂弯腰就会瞬间倾覆摔倒。
2. **传统全身遥操设备昂贵笨重且需多人协同**：动捕服、光学动捕棚或外骨骼动辄数万美元；而若将主从机械臂（约 7050 美元）或 VR 手柄（约 250 美元）嫁接到人形上，不仅因 H1 单臂仅 $4+1\text{ DoF}$ 频繁触发逆运动学奇异点卡死，还需要 **2–3 名操作员**分别管手和管躯干移动，根本没法自然做出“坐着穿好鞋再站起来往前走”的连贯动作。
3. **高维本体状态引发严重“本体感觉捷径过拟合（Proprioception Overfitting）”**：33 自由度全身关节角序列自带极强的时序自相关性。直接套用标准行为克隆或 [ACT](/papers/act-aloha/) 训练时，网络发现“只盯着上一拍 33 维关节角外推下一拍”就能把训练损失压得很低，从而**彻底无视头部摄像头画面**——真机测试时机器人抓起鞋子后不管鞋有没有套上脚，就在原地死循环空做系鞋带动作（成功率 $0\\%$）。

---

## 方法拆解

HumanPlus 采用频率逐级升高的**三层异步解耦控制栈**（高层视觉决策 $25\text{ Hz} \to$ 低层全身平衡跟踪 $50\text{ Hz} \to$ 底层关节 PD 力矩伺服 $1000\text{ Hz}$），采数期与自主部署期共享同一个低层平衡“小脑”：

```text
【阶段一：单人单目影子遥操采数 (Shadowing, 硬件成本 ~50 美元)】
 旁立操作员全身动作 ──► 单路外部 RGB 相机 ──┬─► WHAM (RTX 4090 @ 25fps) ──► SMPL-X 身体姿态 ──┐
                                            └─► HaMeR (RTX 4090 @ 10fps) ─► MANO 手指关节角 ──┼─► 欧拉角运动学重定向 g_t^target (33 维)
                                                                                              │
                                   ┌──────────────────────────────────────────────────────────┘
                                   ▼ (录制机器人头部双目 Kiyo Pro RGB 图像 I_t^{L,R} + 本体状态 s_t)
【阶段二：高层双目视觉模仿策略 HIT (自主期替代人类影子输入, 机载 25Hz)】
 头部双目 RGB (下倾 50°, 基线 160mm) ──► ResNet 视觉特征 φ_t^{L,R} ⊕ 本体 s_t ⊕ 50 个位置查询 Token
        ──► Decoder-only Transformer (HIT) ──┬─► 未来 k=50 步全身目标姿态序列 ĝ_{t+1:t+50} (L1 动作损失)
                                             └─► 预测未来双目视觉特征 φ̂^{L,R} (L2 前向动力学辅助损失, 推理期丢弃)
                                   │
                                   ▼ 异步下发身体目标姿态 (坐姿时直通 PD, 站姿/行走经低层 RL 维持动态平衡)
【常驻小脑：低层全身强化学习跟踪器 Humanoid Shadowing Transformer (50Hz ──► 1000Hz PD)】
 最近 8 步历史 [根部横滚/俯仰/角速度, 19 维关节角 q & 速度 q̇, 上步动作, 目标速度/姿态]
        ──► Causal Decoder-only Transformer (IsaacGym + 40h AMASS PPO 训练)
        ──► 19 维身体关节位置设定值 q_t^set (+ 14 维手腕手指直通设定值)
        ──► 1000Hz 底层 PD 控制器 τ = K_p (q^set - q) - K_d q̇ ──► Unitree H1 (腿部峰值扭矩 360 N·m)
```

### 1. 低层全身 RL 影子控制器（IsaacGym 训练与奖励结构）

为了让同一个低层控制器通吃蹲起、弯腰、跳跃、行走与搬运而无需逐任务重调奖励，团队在 [IsaacGym](/papers/isaac-gym/) 大规模并行物理仿真器中，将 **AMASS 动捕数据集**（40 小时、逾 $11,000$ 段真人动作，先过滤穿模废片）从 SMPL-X 球关节直接按对应自由度欧拉角重定向到 H1 的 19 个身体旋转关节上。

低层策略 $\pi _ {\text{low}}$ 为上下文窗口长度 $H _ {\text{ctx}} = 8$ 的因果 Decoder-only Transformer（使网络能从最近 $160\text{ ms}$ 的关节响应滞后中隐式辨识地面摩擦与手部负载质量，配合质量、摩擦、电机强度与通信延迟的**域随机化**实现零样本 Sim-to-Real）。在每个 $50\text{ Hz}$ 周期，输入本体观测 $\mathbf{o} _ t^{\text{prop}}$ 与目标运动指令 $\mathbf{g} _ t$（含目标线速度 $v _ {x,y}^{\ast }$、目标横滚/俯仰/偏航角速度与 19 维目标关节角 $q^{\ast }$），输出 19 维关节位置目标 $q_t^{\text{set}}$，交由 $1000\text{ Hz}$ PD 环转化为关节力矩 $\boldsymbol{\tau} _ t = K_p(q_t^{\text{set}} - q_t) - K_d \dot{q} _ t$。PPO 强化学习总奖励函数由**全身姿态/速度跟踪项**与**物理平滑防滑惩罚项**构成：

$$r_t = w _ {\text{pose}} \exp\big(-\alpha_q \Vert q_t - q_t^{\ast } \Vert _ 2^2\big) + w _ {\text{vel}} \exp\big(-\alpha_v \Vert \mathbf{v} _ t - \mathbf{v} _ t^{\ast } \Vert _ 2^2\big) + w _ {\text{ori}} \exp\big(-\alpha_o \Vert \boldsymbol{\Omega} _ t - \boldsymbol{\Omega} _ t^{\ast } \Vert _ 2^2\big) + r _ {\text{alive}} - \Big(w _ {\tau}\Vert \boldsymbol{\tau} _ t \Vert _ 2^2 + w _ {\ddot{q}}\Vert \ddot{q} _ t \Vert _ 2^2 + w _ {\text{slip}}\Vert \mathbf{v} _ {t}^{\text{foot,xy}} \Vert _ {2}^{2} \cdot \mathbb{I} _ {\text{contact}}\Big)$$

指数核跟踪项保证在物理不可行的人类极端姿势下梯度有界不爆炸（以“不摔倒 $r _ {\text{alive}}$”为最高优先级妥协跟踪精度），而足端接触打滑惩罚项 $\mathbb{I} _ {\text{contact}}\Vert \mathbf{v} _ t^{\text{foot,xy}} \Vert _ 2^2$ 与关节加速度惩罚项消除真机高频跺脚震颤。**工程特例处理**：当机器人坐在椅子上穿鞋时，臀部大面积非刚性接触在仿真中难以精确建模且无需倒立摆平衡，系统直接将高层目标关节角旁路送入底层 PD 控制器；一旦起身离座则无缝切回 RL 平衡策略。

### 2. 高层双目 HIT 架构与前向动力学特征正则损失

高层 **HIT（Humanoid Imitation Transformer）** 接收头部大倾角（下倾 $50^{\circ}$ 以兼顾胸前双手与脚面，基线间距 $160\text{ mm}$ 提供双目视差深度线索）左右两路 RGB 图像 $I_t^{L}, I_t^{R}$ 与 33 维全身本体状态 $s_t$。不同于 [ACT](/papers/act-aloha/) 的“Encoder-Decoder + CVAE 潜变量”双塔设计，HIT 精简为单一 **因果 Decoder-only Transformer**：将左右图经 ResNet 主干提取的视觉特征词元 $\boldsymbol{\phi} _ t^{L}, \boldsymbol{\phi} _ t^{R}$、本体词元 $s_t$ 以及 $k = 50$ 个固定位置动作查询词元拼接成单序列，一次前向同时在动作查询位解码出未来 $50$ 步（$2.0\text{ 秒}$）全身目标姿态 $\hat{a} _ {t+1:t+k} \in \mathbb{R}^{50 \times 33}$，并在**输入视觉词元对应的输出头位置直接预测未来时刻的双目图像特征 $\hat{\boldsymbol{\phi}} _ {t+\Delta}^{L, R}$**！

HIT 的联合训练损失为 **L1 动作分块重建损失**与 **L2 未来视觉特征前向动力学损失**之和：

$$\mathcal{L} _ {\text{HIT}}(\theta) = \frac{1}{k} \sum _ {\tau = 1}^{k} \big\Vert \hat{a} _ {t + \tau} - a _ {t + \tau}^{\ast } \big\Vert _ {1} + \lambda _ {\text{fwd}} \sum _ {c \in \lbrace L, R \rbrace} \Big\Vert \hat{\boldsymbol{\phi}} _ {t + \Delta}^{(c)} - \operatorname{sg}\Big(\phi _ {\text{ResNet}}\big(I _ {t + \Delta}^{(c)}\big)\Big) \Big\Vert _ {2}^{2}$$

（其中 $\operatorname{sg}(\cdot)$ 为停止梯度算子或以目标帧特征为监督锚点，推理部署时直接丢弃视觉预测头，零额外推理耗时）。

#### 为什么这一项辅助损失能救活穿鞋与打字任务？（梯度路由与多率同步算例）

考察“弯腰抓鞋套上右脚”子步骤（总示范仅 40 条）：
1. **无前向视觉损失（标准 ACT）的梯度短路**：训练初期，33 维本体状态 $s_t$ 是干净低维浮点数，而双目图像高维且背景多变。自注意力层迅速把动作查询词元对图像词元的注意力权重压近 $0$、全押在 $s_t$ 上即可将训练 L1 动作误差降到极低；测试时鞋子摆放偏左 $4\text{ cm}$，策略因“不看图”仍按平均关节轨迹抓空并在原地死锁重试。
2. **加入 $\lambda _ {\text{fwd}}$ L2 特征损失后的强制视觉绑定**：模型若想准确预测 $1\text{--}2\text{ 秒}$ 后双目画面特征 $\boldsymbol{\phi} _ {t+\Delta}^{L,R}$（鞋子是否已套在脚尖上、键盘屏幕上是否多出一个字母 `A`），就**必须在共享的 Transformer 中间层深入融合当前双目视差几何与即将执行的动作语义**，切断了纯靠本体感觉背诵的捷径。
3. **三层跨频时间步换算**：在 $1.0\text{ 秒}$ 墙钟时间内，高层 HIT（$25\text{ Hz}$，周期 $40\text{ ms}$）推理 $25$ 次，每次吐出未来 $k = 50$ 步（覆盖 $2.0\text{ s}$）的目标姿态；低层 RL 跟踪器（$50\text{ Hz}$，周期 $20\text{ ms}$）每收到一次高层更新执行 $2$ 步平衡微调（共跑 $50$ 步）；底层电机 PD 环（$1000\text{ Hz}$，周期 $1\text{ ms}$）则针对每拍低层设定值高速执行 $20$ 次力矩闭环（共跑 $1000$ 次）——哪怕高层视觉推理偶发 $15\text{ ms}$ 抖动，低层 $50\text{ Hz}/1000\text{ Hz}$ 环依然死死稳住重心不晃。

---

## 关键实验与消融

全部实验在改装 33-DoF Unitree H1 真机上完成，分三组验证高层自主策略、低层抗扰平衡能力与影子遥操采数效率。

### 1. 真机自主全身操作成功率对比（原文 Table 5，每任务 10 次测试，单位：%）

| 真实全身任务（仅用示范条数） | **HIT（本文 · 双目+前向预测）** | HIT-Monocular（单目无视差） | [ACT](/papers/act-aloha/)（无前向视觉损失） | Open-loop（开环轨迹回放） |
| --- | :---: | :---: | :---: | :---: |
| **Fold Sweatshirt** 双手叠卫衣（40 条） | **$100$** | $40$ | $100$ | $0$ |
| **Rearrange Objects** 抓放整理杂物（30 条） | **$90$** | $70$ | $50$ | $0$ |
| **Typing "AI"** 精细敲击实体键盘（30 条） | **$80$** | $40$ | $0$ | $60$ |
| **Greeting Another Robot** 识别招手互动（30 条） | **$90$** | $80$ | $90$ | $0$ |
| **Warehouse Unloading** 货架搬箱转身卸货（25 条） | **$90$** | $80$ | $90$ | $0$ |
| **Wearing A Shoe & Walking** 坐穿鞋系带起身走（40 条） | **$60$** | **$0$** | **$0$** | $0$ |

**消融诊断**：在长达 10 个连续子步骤（翻鞋、拾鞋、套脚、按实、理带、系扣、起立、迈步，单条长约 $50\text{ 秒}$）的旗舰任务 `Wearing A Shoe & Walking` 上，**移除双目立体视差（单目 $0\\%$）或移除前向视觉特征预测（ACT $0\\%$）均导致全军覆没**；单目版在叠卫衣时也因算不准桌面深度导致手指猛砸桌面（从 $100\\%$ 跌至 $40\\%$）。

### 2. 低层全身 RL 控制器 vs 宇树 H1 出厂默认控制器（真机实测）

| 物理指标 / 全身机动能力 | **HumanPlus 低层 Shadowing 控制器** | Unitree H1 出厂默认控制器 |
| --- | :---: | :---: |
| **前后方向最大抗推力（前 / 后）** | **$32\text{ N} / 44\text{ N}$** | $24\text{ N} / 36\text{ N}$ |
| **左右横向最大抗推力（左 / 右）** | **$70\text{ N} / 100\text{ N}$** | $40\text{ N} / 40\text{ N}$ |
| **受外力冲击后恢复静止时间** | **$1.2\text{ s}$**（原地微调即稳，不毁手头操作） | $15.0\text{ s}$（连续踏步乱晃长达 15 秒） |
| **最低深蹲高度 / 原地起跳高度 / 坐姿起立** | **$0.44\text{ m}$** / **$0.35\text{ m}$** / **支持 $\checkmark$** | $0.85\text{ m}$（蹲不下）/ $0\text{ m}$ / 不支持 $\times$ |

### 3. 遥操采数系统 6 人用户研究（Rearrange 任务）

单摄像头 **HumanPlus 影子遥操**硬件成本仅 **50 美元**、仅需 **1 名操作员**即可同时控制全身 33 自由度，平均单次任务耗时最短（**$5.20\text{ s}$**）、站立稳定率 **$100\\%$**；对比主从双臂 ALOHA 嫁接方案（7050 美元，需 2–3 人配合，耗时 $7.15\text{ s}$）、Meta Quest VR（250 美元，需 2 人且频繁卡在 5-DoF 手臂 IK 奇异位形，耗时 $8.87\text{ s}$）与 3 人上手硬掰关节的动觉示教（耗时 $6.60\text{ s}$，站立稳定率掉至 $90.5\\%$）全面占优。

---

## 失效边界与工程代价

1. **欠驱动单臂（$4+1\text{ DoF}$）与单轴脚踝的运动学死角**：Unitree H1 原生每条手臂加上定制单轴手腕总共只有 **5 个自由度**（小于任意空间刚体位姿所需的 6-DoF），脚踝更只有 1 个俯仰自由度（无横滚自由度）。直接拷贝人类 SMPL-X 关节角导致大量需要翻腕斜插或单腿侧倾平衡的人类灵巧动作在几何上不可达。
2. **头部相机焊死无颈部云台，极易丢失手部视野**：两颗 Kiyo Pro 摄像头以固定 $50^{\circ}$ 倾角刚性锁在头顶，没有颈部俯仰/偏航舵机——机器人既不能转头看身侧货架，双手抬高或贴近身体根部时也会直接掉出双目视野盲区。
3. **外部单目影子接口惧怕遮挡且无任何力觉回传**：采数期 `WHAM` / `HaMeR` 要求操作员站在外部相机无遮挡视线内（不能转身背对相机或被大型家具挡住），且操作员在空气中空手比划，感受不到机器人手指捏到物体时的真实接触阻力。
4. **缺乏全局里程计与长距离跨房间导航**：当前仅覆盖原地操作与起身向前走几步的短距移动，长时间行走存在双足漂移且无 SLAM 全局避障规划。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md)（全身动作分块与防本体捷径正则）与 [Ch17: 物理仿真与 Sim-to-Real](../guide/ch17-sim-to-real.md)（[IsaacGym](/papers/isaac-gym/) 大规模并行 PPO + 域随机化零样本上真机）。
- **斯坦福 ALOHA 三部曲收束**：从固定桌面双臂 [ACT / ALOHA](/papers/act-aloha/)（2023）$\to$ 轮式差速移动双臂 [Mobile ALOHA](/papers/mobile-aloha/)（2024 初）$\to$ 33 自由度双足人形 **HumanPlus**（2024 夏），清晰展现了“低成本直觉遥操采数 + 动作分块 Transformer 少样本克隆”范式向全自由度通用形态的扩张，并与同期 OmniH2O、ExBody 等工作共同确立了人形机器人“底层 RL 保平衡 + 高层视觉 IL 做操作”的标准双层架构。

---

## 原文信息

```bibtex
@inproceedings{fu2024humanplus,
  title     = {HumanPlus: Humanoid Shadowing and Imitation from Humans},
  author    = {Zipeng Fu and Qingqing Zhao and Qi Wu and Gordon Wetzstein and Chelsea Finn},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2406.10454}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2406.10454](https://arxiv.org/abs/2406.10454)
- **开源硬件手腕 CAD / 低层 RL 与 HIT 训练代码**：[https://humanoid-ai.github.io](https://humanoid-ai.github.io)
