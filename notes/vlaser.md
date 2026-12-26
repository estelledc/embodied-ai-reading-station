---
title: "Vlaser: Vision-Language-Action Model with Synergistic Embodied Reasoning"
slug: vlaser
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2510.11027"
venue: arXiv
year: 2025
era: frontier
num: 167
generated_at: 2026-07-14
---

# Vlaser：用 600 万具身推理数据引擎打通上游 VLM 推理与下游 VLA 闭环控制

## 一句话总结（TL;DR）

上海 AI 实验室联合上海交大、中科大、清华、浙大等团队（Yang 等人，arXiv:2510.11027，2025 年 10 月）揭示并系统填补了具身智能中的一条关键断层——**“上游 VLM 推理榜单高分，并不天然转化为下游 VLA 机械臂控制高成功率”**，为此推出协同具身推理模型 **Vlaser（2B / 8B）** 与配套数据引擎 **Vlaser-6M**：
1. **四路物理锚定数据引擎（Vlaser-6M）**：从 `SA-1B`（精筛 $30$ 万高质量二维交互接地样本）、`ScanNet / ScanNet++ / ARKitScenes`（$10$ 万三维空间几何感知问答）、[Habitat](/papers/habitat/)（多步长程规划轨迹）以及 **$200$ 万条 [SimplerEnv](/papers/simpler-env/) 机器人域内状态-动作多模态问答**构建 $600$ 万规模训练混合，对 `InternVL3-2B/8B` 全参数微调后，12 项具身推理平均分从 **$15.2 / 22.3$ 跃升至 $45.3 / 51.3$**。
2. **推理数据流与动作控制的精细耦合规律**：在挂载条件流匹配（Flow-Matching）动作专家做闭环控制微调时，论文通过逐路数据流剥离实验证明不同操作场景吃不同的上游推理能力——在 **SimplerEnv WidowX** 上 `Vlaser-QA` 将平均成功率推至 **$64.6\\%$**（超越 [$\pi_0$](/papers/pi0/) 的 $54.9\\%$ 与 [SpatialVLA](/papers/spatialvla/) 的 $42.7\\%$）；在 **Google Robot** 上 `Vlaser-Grounding` 分别取得 **$73.6\\%$**（Visual Matching）与 **$58.3\\%$**（Variant Aggregation）的高分。

---

## 场景与核心痛点

当前社区普遍采用“先找一颗通用视觉语言大模型（VLM），再接动作头微调成 VLA”的两阶段流水线，但在实践中频繁遭遇“高分低能”怪象：

1. **互联网图文推理与机器人第一视角运动学严重域失配**：通用 VLM（如原版 [InternVL](/papers/internvl/) 或 Qwen-VL）擅长看高清网络摄影图回答百科推理题，但在面对低分辨率腕部/俯视机器人相机时，既答不出“夹爪尖端距离红色方块左边缘还有几厘米”，也分不清“抽屉当前处于半开还是卡死状态”。论文实证指出：许多通用 Embodied VQA 榜单上的分数提升，与下游闭环抓取成功率之间**不存在稳定正相关**。
2. **高层符号规划与底层连续伺服缺乏中间语义桥梁**：独立做具身问答的模型（如 [PaLM-E](/papers/palm-e/) 早期形态）往往只测离线多选题，而端到端 VLA（如 [OpenVLA](/papers/openvla/)）一旦直接拿纯动作轨迹做监督微调，又会迅速冲刷掉语言主干原本的空间指代与状态自检能力。
3. **不清楚“究竟哪一类具身推理数据真正喂肥了哪一类物理动作”**：二维像素指点（2D Grounding）、三维深度方位估计（3D Spatial Perception）、多步子目标拆解（Task Planning）与机器人操作域内问答（In-Domain Robot QA）混合在一起时，缺乏同底座下的严格解耦消融，导致数据采集盲目堆量。

---

## 方法拆解

Vlaser 由“**Vlaser-6M 四流协同数据合成引擎 → InternVL3 全参数具身推理微调 → 条件流匹配动作专家闭环适配**”三层架构组成：

```text
【阶段一：Vlaser-6M 四流协同具身推理数据引擎 (~6,000,000 样本)】
  ├─ 1. 2D 具身交互接地 (SA-1B 1M 候选精筛 ──► 300k 高质量物体/部件点框接地 QA)
  ├─ 2. 3D 空间几何感知 (ScanNet / ScanNet++ / ARKitScenes RGB-D 真值反推 ──► 100k 距离/尺寸/相对方位 QA)
  ├─ 3. 长程任务规划流 (Habitat 仿真导航与交互 Rollouts ──► 显式状态转移与失败重规划链路)
  └─ 4. 机器人域内对齐流 (SimplerEnv WidowX + Google Robot 轨迹提取 ──► 2,000,000 域内可供性/下一步动作 QA)
          │
          ▼ [阶段二：全参数监督微调 (Vision Tower + MLP Projector + LLM 全部放开更新)]
  初始化底座 InternVL3-2B / 8B ──► 训练产出具身推理基座 Vlaser-2B / Vlaser-8B (及单流变体 Vlaser-QA / Grounding / Spatial)
          │
          ▼ [阶段三：下游 VLA 条件流匹配动作专家微调]
  当前帧图像 o_t + 语言指令 l + 本体状态向量 s_t ──► Vlaser 多模态主干提取空间-语义上下文 H_t
  带噪动作块 A^τ ∈ R^{H × d_a} (块长 H=4) + 流时间 τ ──► Flow-Matching Action Expert 预测速度场 v_θ
          ──► K=10 步欧拉积分生成 4 步连续动作块 ──► 滚动闭环仅执行前 E=2 步 (Receding-Horizon 2/4)!
```

### 1. Vlaser-6M 四条具身推理数据流的构造与物理分工

为把互联网语义真正锚定到机器人作业工作空间，Vlaser-6M 按从泛化视觉几何到机器人域内动作的四级梯度组织数据（见原文方法与 Appendix A.2）：
1. **二维精细接地流（Embodied Grounding，$300\text{k}$ 精选样本）**：从 `SA-1B` 分割库先采样 $100$ 万候选掩码，剔除背景杂波与碎片区域，精筛出 **$300\text{k}$** 高质量可交互物体及功能部件（如锅柄、抽屉把手、瓶盖）的边界框/中心点坐标指代问答，直接训练视觉塔与投影器的像素级定位分辨率。
2. **三维空间感知流（3D Spatial Perception，$100\text{k}$ 样本）**：利用 `ScanNet`、`ScanNet++` 与 `ARKitScenes` 室内三维重建真值点云与相机内参，自动计算物体间的真实米制欧氏距离、三维包围盒物理尺寸、前后遮挡与相机系左右方位，生成 **$100\text{k}$** 定量三维空间问答，修补纯 2D VLM 缺乏深度尺度感（Scale Ambiguity）的短板。
3. **具身规划推理流（Embodied Task Planning）**：基于 [Habitat](/papers/habitat/) 室内交互环境采集多步执行轨迹，将“高层总目标 → 当前视觉状态核查 → 下一原子子目标（或异常恢复分支）”结构化为多轮视觉规划轨迹。
4. **机器人域内桥接流（In-Domain VLA QA，$2\text{M}$ 样本）**：这是消除域断层的核心抓手——直接从 [SimplerEnv](/papers/simpler-env/)（涵盖 WidowX 与 Google Robot 双平台）示范轨迹中抽取 **$200$ 万条**紧贴机械臂视角的问答对（例如询问夹爪与目标物的相对移动方向、当前接触阶段及下一步运动原语），让 VLM 在未接连续动作头之前，其内部注意力就已经聚焦在机械臂夹爪与目标接触点上。

在阶段二训练中，Vlaser 基于 `InternVL3-2B` 与 `InternVL3-8B` **同时解冻视觉编码器（Vision Tower）、跨模态 MLP 投影器与语言大模型全部参数**优化自回归交叉熵损失 $\mathcal{L} _ {\text{SFT}}$，因为锁死通用视觉塔会阻碍低层特征适配机器人近景手眼视角。

### 2. 条件流匹配动作专家与滚动时域（Receding-Horizon）闭环控制

进入阶段三下游机器人控制微调时，模型在 Vlaser 多模态隐藏表征 $\mathbf{H} _ t = f _ {\text{Vlaser}}(o _ t, \ell)$ 之后接入一个**条件流匹配动作专家（Flow-Matching Action Expert）**，同时融合当前低维本体关节/末端状态 $s _ t$。

设未来 $H$ 步真值连续动作块为 $\mathbf{A} ^ 1 = \mathbf{a} _ {t:t+H} \in \mathbb{R}^{H \times d _ a}$（单臂 $d _ a = 7$），先验高斯噪声为 $\mathbf{A} ^ 0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$。在流时间 $\tau \sim \mathcal{U}(0, 1)$ 下构造直线插值状态 $\mathbf{A} ^ \tau = \tau \mathbf{A} ^ 1 + (1 - \tau)\mathbf{A} ^ 0$，最小化速度场回归损失：

$$\mathcal{L} _ {\text{FM}}(\theta, \psi) = \mathbb{E} _ {\tau, \mathbf{A} ^ 0, \mathbf{A} ^ 1} \Big\lVert \mathbf{v} _ {\psi}\big(\mathbf{A} ^ {\tau}, \tau \mid f _ {\theta}(o _ t, \ell), s _ t\big) - \big(\mathbf{A} ^ {1} - \mathbf{A} ^ {0}\big) \Big\rVert _ {2}^{2}$$

根据原文 Table 5 与附录实现细节，Vlaser 采用紧凑的**短块预测 + 半块滚动重规划（Receding-Horizon Execution）**配置：
- **预测动作块长度 $H = 4$**，**单次流匹配欧拉积分步数 $K = 10$**（步长 $\Delta\tau = 0.1$）；
- **实际执行步数 $E = 2$**：每次推理生成未来 $4$ 步平滑动作 $[\hat{\mathbf{a}} _ t, \hat{\mathbf{a}} _ {t+1}, \hat{\mathbf{a}} _ {t+2}, \hat{\mathbf{a}} _ {t+3}]$，机械臂仅执行前 **$2$** 步便立即重新采图跑下一轮推理，丢弃尾部第 $3, 4$ 步。

### 3. 最小数值算例（$H=4, E=2$ 滚动重规划滞后 vs 视野平衡账本）

为什么预测 $4$ 步却只执行 $2$ 步，而不干脆设成 $H = 2, E = 2$ 或 $H = 4, E = 4$？用 [SimplerEnv](/papers/simpler-env/) 标准 $5\text{ Hz}$ 控制周期（单步 $\Delta t = 200\text{ ms}$）算一笔直观物理账：
1. **对比 $H = 4, E = 4$（整块盲走）**：若把 $4$ 步全部走完才重新看图，视觉闭环盲区长达 $4 \times 200\text{ ms} = \mathbf{800\text{ ms}}$。在夹爪逼近易滚动易拉罐或细茄子的最后 $3\text{ cm}$ 阶段，$0.8\text{ s}$ 无视觉纠偏极易因轻微擦碰推偏目标导致抓空。
2. **对比 $H = 2, E = 2$（短视截断）**：虽然每 $400\text{ ms}$ 刷新一次视觉，但训练监督窗口仅覆盖 $0.4\text{ s}$，流匹配专家在生成第 $2$ 步末端速度时缺乏第 $3, 4$ 步的减速收尾几何约束，相邻两块衔接处容易产生加速度跳变（Jerk）。
3. **Vlaser 的 $H = 4, E = 2$ 折中收益**：训练期用 $4 \times 200\text{ ms} = \mathbf{800\text{ ms}}$ 视野约束整段“接近—减速—对准”轨迹曲率（单个块张量仅 $4 \times 7 = 28$ 个浮点数，$K = 10$ 步去噪极快）；执行期每 $2 \times 200\text{ ms} = \mathbf{400\text{ ms}}$（$2.5\text{ Hz}$ 视觉重规划率）用最新画面刷新轨迹，既保留了 $0.8\text{ s}$ 前瞻平滑先验，又将开环视觉滞后硬砍了一半！

---

## 关键实验与消融

论文先在 12 个主流具身视觉语言推理基准上验证上游能力跃升，再在 [SimplerEnv](/papers/simpler-env/) 的 **WidowX** 与 **Google Robot**（含 `Visual Matching` 严格匹配真实布景与 `Variant Aggregation` 光照/纹理/背景大幅扰动两套协议）上剥离各条推理数据流对闭环动作的实际贡献。

### 1. 上游具身推理能力跃迁（原文 Table 1，12 项具身推理基准平均分）

| 模型规模量级 | 原始通用 VLM 底座 (`InternVL3`) | **经 Vlaser-6M 微调后 (`Vlaser`)** | 绝对提升幅度 |
| --- | :---: | :---: | :---: |
| **2B 轻量级** | `InternVL3-2B`: $15.2$ | **`Vlaser-2B`: $45.3$** | **$+30.1$ 分（近 $3\times$）** |
| **8B 标准级** | `InternVL3-8B`: $22.3$ | **`Vlaser-8B`: $51.3$** | **$+29.0$ 分（$2.3\times$）** |

### 2. 下游闭环操作控制与上游数据流解耦消融（原文 Tables 2 & 3，单位：%）

| 模型 / 上游推理数据流初始化变体 | **SimplerEnv WidowX 四任务平均** | **Google Robot (Visual Matching 平均)** | **Google Robot (Variant Aggregation 平均)** |
| --- | :---: | :---: | :---: |
| [SpatialVLA](/papers/spatialvla/) | $42.7$ | — | — |
| [$\pi_0$](/papers/pi0/) (3.3B Flow 基线) | $54.9$ | — | — |
| `Vlaser`（全混合基础权重直接微调） | $43.2$ | — | — |
| **`Vlaser-QA`（强化域内具身问答流微调）** | **$64.6$** | — | — |
| **`Vlaser-Grounding`（强化像素空间接地流微调）** | — | **$73.6$** | **$58.3$** |

**核心实验洞察（打破“笼统刷推理榜”迷思）**：
- 在 **WidowX**（含叠方块、把胡萝卜放盘子、把勺子放毛巾等需要区分多物体语义与放置关系的操作）上，全混合 `Vlaser` 基础版平均为 $43.2\\%$，而强化域内状态/可供性问答的 **`Vlaser-QA` 一举飙升至 $64.6\\%$（反超 $\pi_0$ 近 $+9.7$ 个百分点）**；
- 在 **Google Robot**（含推拉抽屉、移动罐头等外观纹理多变、对抓取接触点像素偏移极敏感的操作）上，强化二维交互框点定位的 **`Vlaser-Grounding` 取得 $73.6\\%$（VM）与 $58.3\\%$（VA）的强悍鲁棒性**。这证明**上游预训练的数据配比必须与下游控制瓶颈（语义关系消歧 vs 精细几何定位）精准咬合**，胡乱堆砌无关通用推理题反而会稀释控制增益。

---

## 失效边界与工程代价

1. **缺乏大规模实体真机硬件闭环与接触动力学验证**：论文闭环动作实验主要建立在高保真仿真器 [SimplerEnv](/papers/simpler-env/)（WidowX / Google Robot）上，对于真实物理机械臂的电机传动齿隙、柔性线缆遮挡及真实碰撞摩擦恢复尚缺充分实测证据。
2. **上游 VLM 与下游 VLA 仍需两阶段分开微调**：Vlaser 本质是先训出一颗更懂物理空间的 VLM 初始化底座，再挂载随机初始化的 Flow-Matching 动作专家做下游监督微调，**不具备未经动作微调的零样本直接控臂能力**；且微调动作专家时若不保留部分推理语料混训，上游辛苦学到的问答输出能力仍会发生退化（对比 [InstructVLA](/papers/instructvla/)）。
3. **重度依赖 $200$ 万条域内合成问答（SimplerEnv QA）**：`Vlaser-6M` 中占比三分之一的 $2\text{M}$ 样本直接衍生自目标评测环境（SimplerEnv）的数据分布；当迁移到全新形态的工业双臂或灵巧手平台时，仍需重新构建目标域多模态问答流水线。

---

## 技术谱系与导读关联

- **教程主线锚点**：串联 [Ch09: BLIP-2 与 LLaVA 多模态底座](../guide/ch09-blip2-llava.md)、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md) 与 [Ch17: Sim-to-Real](../guide/ch17-sim-to-real.md)（利用 [SimplerEnv](/papers/simpler-env/) 作为可复现的推理—控制传递效率探针）。
- **“具身推理 VLM 与动作 VLA 如何结合”谱系对照**：
  - [MiMo-Embodied](/papers/mimo-embodied/)：专注跨室内具身与自动驾驶的高层纯文本推理（17+12 基准），**不接连续动作头**；
  - [SpatialVLA](/papers/spatialvla/)：在输入特征端显式注入 3D 空间位置编码（Ego3D）增强空间感知；
  - [InstructVLA](/papers/instructvla/)：聚焦如何在动作微调期保住 VLM 原有指令推理不遗忘；
  - **Vlaser（本文）**：从**上游 $600$ 万分流数据引擎对下游流匹配策略的因果贡献拆解**切入，用扎实消融回答了“到底喂哪种推理数据才能真正涨机械臂成功率”。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2510.11027](https://arxiv.org/abs/2510.11027)
- **PDF 链接**：[https://arxiv.org/pdf/2510.11027](https://arxiv.org/pdf/2510.11027)

```bibtex
@article{yang2025vlaser,
  title   = {Vlaser: Vision-Language-Action Model with Synergistic Embodied Reasoning},
  author  = {Ganlin Yang and Tianyi Zhang and Haoran Hao and Weiyun Wang and Yibin Liu and Dehui Wang and Guanzhou Chen and Zijian Cai and Junting Chen and Weijie Su and Wengang Zhou and Yu Qiao and Jifeng Dai and Jiangmiao Pang and Gen Luo and Wenhai Wang and Yao Mu and Zhi Hou},
  journal = {arXiv preprint arXiv:2510.11027},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.11027}
}
```
