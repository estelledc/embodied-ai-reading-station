---
title: "MiMo-Embodied: X-Embodied Foundation Model Technical Report"
slug: mimo-embodied
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2511.16518"
venue: arXiv
year: 2025
era: frontier
num: 183
generated_at: 2026-07-15
---

# MiMo-Embodied：打通室内具身智能与室外自动驾驶的四阶段跨本体推理基座

## 一句话总结（TL;DR）

小米具身智能与小米汽车团队（Hao 等人，arXiv:2511.16518，2025 年 11 月）针对室内机器人操作/导航与室外自动驾驶长期各自独立训练视觉语言模型、无法共享物理空间几何与行动因果先验的割裂现状，基于 `MiMo-VL-7B-SFT-2508`（70 亿参数）推出跨本体视觉语言推理基座 **MiMo-Embodied（7B）**：
1. **四阶段渐进课程 + 免价值网络规则驱动 GRPO**：不把尺度悬殊的桌面抓杯图片与城市道路视频粗暴混成一锅，而是按“**Stage 1 室内具身 SFT → Stage 2 自动驾驶 SFT → Stage 3 结构化思维链（CoT）SFT → Stage 4 确定性规则奖励驱动的 GRPO 强化微调**”四步递进（用客观题精确匹配、空间定位框/掩码 IoU 与格式合规检查直接计算组内相对优势，绕开外部奖励模型骗分漏洞）。
2. **29 项跨领域基准全面正迁移（17 具身 + 12 驾驶）**：在合计覆盖逾 $34,249$ 个场景帧、$127,187$ 对问答的 **17 个室内具身基准**（如 `RoboAfford-Eval` **$78.67$**、`Where2Place` **$63.9 / 46.75$**）、**12 个自动驾驶基准**（如长尾角案例 `CODA-LM` **$58.55$**、`nuScenes-QA` **$56.71$**、`LingoQA` **$69.90$**）与 8 个通用视觉基准上证明室内可供性理解与室外动态交通因果推理能彼此正向增强；但工程上须严格明确其定位为**输出纯离散文本与二维图像坐标的高层认知推理 VLM，不含底层连续电机/转向控车策略头**。

---

## 场景与核心痛点

在物理世界中行动的两大主力智能体——**室内服务/操作机器人**与**室外自动驾驶汽车**——在高层认知层面其实高度同构：都需要从多帧第一视角相机画面中解算三维相对距离与遮挡（空间感知）、判断哪些区域可通行或可抓取（物理可供性 Affordance）、预测周围动态交互对象的下一步状态，并在安全规则约束下拆解行动计划。然而两套技术栈在合并训练时面临三道现实阻碍：

1. **单域专用模型重复造轮子且泛化脆弱**：室内机器人数据集场景碎、样本少，训出的模型往往懂静态物体名称却缺乏动态避让因果意识；而室外自动驾驶问答数据强于动态博弈与交通规则，却对近景精细部件交互不敏感。各自单独微调 VLM 无法复用对方昂贵标注的物理世界常识。
2. **跨尺度暴力混训引发格式串扰与负迁移**：室内机械臂聚焦 $0.3\text{ m}\sim 2\text{ m}$ 桌面毫米/厘米级抓放点坐标，自动驾驶则覆盖 $5\text{ m}\sim 150\text{ m}$ 多车道高速运动与红绿灯路权判断。若不做阶段化解耦直接混合做单轮 SFT，截然不同的视觉透视尺度、风险偏好和输出句式会让共享语言层互相拉扯。
3. **复杂多步规划中的“跳步幻觉”与外部奖励模型失真**：直接让 VLM 给驾驶决策或多步家务规划吐最终选项，容易绕过关键视觉证据瞎猜；而若在 RL 阶段使用神经网络奖励模型（Neural Reward Model）给长思维链打分，策略极易学会写出辞藻通顺却违背画面几何事实的“漂亮废话（Reward Hacking）”。

---

## 方法拆解

MiMo-Embodied 以 **MiMo-VL-7B-SFT-2508**（原生支持高分辨率图像与多帧视频输入的 7B 视觉语言底座）为起点，保持**纯离散文本序列输出接口**（原生支持先在 `<think>...</think>` 内展开显式推理再于 `\boxed{}` 给出结论的 `think` 模式，以及低延迟直出结论的 `no-think` 模式），通过四阶段递进训练将室内外两大物理域收束进同一组 7B 权重：

```text
【多模态输入接口】 单帧/多视角 RGB 图像 或 时序视频帧序列  +  自然语言任务指令 / 规划查询 q
          │  (经 MiMo-VL 视觉编码器提取 Patch Tokens + MLP 投影对齐至 7B LLM 隐藏空间)
          ▼
【四阶段跨本体渐进训练流水线 (初始化自 MiMo-VL-7B-SFT-2508)】
  Stage 1 [室内具身知识 SFT]  ──► 注入三大室内能力: 可供性指点 (Affordance) + 高层任务分解 + 室内 3D 空间关系 (含通用图文防遗忘)
          │
          ▼
  Stage 2 [自动驾驶知识 SFT]  ──► 注入三大驾驶能力: 道路环境感知 + 交通参与者状态预测 + 驾驶行为规划问答 (因果与安全规则对齐)
          │
          ▼
  Stage 3 [结构化思维链 CoT SFT] ──► 用高质量合成推理链监督 <think>视觉证据 → 空间/动态约束 → 行动推导</think> + \boxed{答案}
          │
          ▼
  Stage 4 [免 Critic 规则验证 GRPO 强化微调]
          对查询 q 采样 G 条候选回答 {y_1, ..., y_G} ──► 确定性程序规则验证器打标量分 R_i:
            • 多选/状态判断: Exact Match (0/1)    • 可供性/定位: 2D Box IoU 或 Point-in-Mask (0~1)    • 语法: 标签闭合合规分
          ──► 组内标准化优势 A_i + 截断策略比更新 + KL 正则防崩溃 ──► 产出 MiMo-Embodied-7B!
```

### 1. 前三阶段监督微调课程：从双域能力铺底到显式因果链（Stage 1–3）

为让室内近景几何与室外远景动态有序融合而不打架，前三阶段按先感知接地、后逻辑串联的顺序优化标准自回归交叉熵损失 $\mathcal{L} _ {\text{SFT}}(\theta) = -\sum _ {t=1}^{T} \log \pi _ \theta(y _ t \mid I, q, y _ {<t})$：
1. **Stage 1（室内具身能力底座 + 通用视觉保底）**：围绕室内具身三大能力支柱构建高质量指令集——① **可供性预测（Affordance Prediction）**：输出像素级归一化二维抓取点 $(x, y)$ 或可放置空域坐标（如“桌面上哪块空白区域能稳妥放下水杯且不碰倒花瓶”）；② **高层任务规划（High-Level Task Planning）**：将“把热牛奶放进冰箱前先做什么”拆解为满足物理前置条件的原子动作序列；③ **空间理解（Spatial Understanding & Navigation）**：解算相机系/物体中心系下的前后左右方位、米制距离估算及长程导航目标定位（如 $\text{NavA}^3$），并混入通用图文语料守住基础 OCR 与常识识别。
2. **Stage 2（室外自动驾驶动态与规则注入）**：在模型已具备三维空间拓扑感知的基础上，引入室外行车单帧/多帧视频问答数据，覆盖三大驾驶能力族——① **环境感知（Environmental Perception）**：关键交通标志、车道线与障碍物识别；② **状态预测（Status Prediction）**：横穿行人意图、前车加减速与切入轨迹趋势判断；③ **驾驶规划问答（Driving Planning & Knowledge QA）**：在施工占道、无保护左转、鬼探头等长尾场景下推导合规安全的纵向加减速与横向变道决策。
3. **Stage 3（合成思维链 CoT 结构化微调）**：针对跨领域复杂难题构造高质量结构化推理轨迹（Generated Rationales），强制模型在给出最终 `\boxed{}` 答案前，先显式写出“画面关键实体定位 → 物理可交互性/运动冲突核查 → 候选行动排除”的中间逻辑链，抑制跨模态多步跳步猜题。

### 2. 第四阶段：确定性规则奖励驱动的组相对策略优化（Rule-Based GRPO）

在 Stage 3 学会写出完整推理格式后，**Stage 4** 引入无需独立训练 7B 价值网络（Critic-Free，节省近一半强化学习显存）的 **GRPO（Group Relative Policy Optimization）** 进一步压实推理忠实度与边界精度。

针对每个多模态查询 $q = (I, \text{prompt})$，从旧策略 $\pi _ {\theta _ {\text{old}}}$ 并行采样一组 $G$ 条含思维链的候选文本序列 $\lbrace y _ 1, y _ 2, \dots, y _ G \rbrace$。**完全不依赖易被文字套路欺骗的神经网络奖励模型**，全部由确定性程序规则验证器（Deterministic Rule Verifiers）直接核算每条输出的总奖励 $R _ i = r _ {\text{acc}}(y _ i, y ^ {\ast}) + \alpha \, r _ {\text{fmt}}(y _ i)$：
- **客观多选与离散状态规划题**：提取 `\boxed{}` 内预测项与真值比对，给精确匹配二值奖励 $r _ {\text{acc}} \in \lbrace 0, 1 \rbrace$；
- **二维空间框定位与可供性区域指点题**：解析文本输出的归一化边界框 $\hat{b} _ i$ 计算与真值框的交并比 $\text{IoU}(\hat{b} _ i, b ^ {\ast}) \in [0, 1]$，或判定预测交互点 $\hat{p} _ i = (\hat{u}, \hat{v})$ 是否精确落入真值可供性分割掩码 $\mathcal{M} ^ {\ast}$ 内部（Point-in-Mask，$r _ {\text{acc}} = \mathbb{I}[\hat{p} _ i \in \mathcal{M} ^ {\ast}]$）；
- **结构化格式合规奖励 $r _ {\text{fmt}}$**：严格校验 `<think>...</think>` 与 `\boxed{...}` 闭合语法完整性。

随后直接在同组 $G$ 条样本内部计算去均值归一化的**组相对优势（Group-Normalized Advantage）** $A _ i$：

$$A _ {i} = \frac{R _ {i} - \text{mean}\big(\lbrace R _ 1, \dots, R _ G \rbrace\big)}{\text{std}\big(\lbrace R _ 1, \dots, R _ G \rbrace\big) + \varepsilon}$$

并最大化带参考策略 $\pi _ {\text{ref}}$（Stage 3 checkpoint）KL 散度锚定的 PPO 风格截断目标函数（记词元/序列概率比 $r _ i(\theta) = \frac{\pi _ \theta(y _ i \mid q)}{\pi _ {\theta _ {\text{old}}}(y _ i \mid q)}$）：

$$\mathcal{J} _ {\text{GRPO}}(\theta) = \mathbb{E} _ {q,\, \lbrace y _ i \rbrace _ {i=1}^{G} \sim \pi _ {\theta _ {\text{old}}}} \left[ \frac{1}{G} \sum _ {i=1}^{G} \min\Big( r _ {i}(\theta) A _ {i},\ \text{clip}\big(r _ {i}(\theta), 1 - \epsilon, 1 + \epsilon\big) A _ {i} \Big) - \beta \, D _ {\text{KL}}\big(\pi _ {\theta} \ \Vert \ \pi _ {\text{ref}}\big) \right]$$

### 3. 最小数值算例（可供性定位 + 格式双规则下的 GRPO 组内优势手算）

以室内可供性空间指点任务（例如在 `Where2Place` 杂乱厨房台面上输出能平稳放下马克杯的二维归一化坐标框，设准确率满分 $1.0$、格式合规分 $\alpha = 0.2$，总分上限 $1.20$，每组采样 $G = 4$ 条候选回答）直观演示 GRPO 如何精准奖优罚劣：
- 候选 $y _ 1$：推理清晰、标签闭合合规（$+0.20$），预测放置框与真值安全空域 $\text{IoU} = 0.80 \implies R _ 1 = \mathbf{1.00}$；
- 候选 $y _ 2$：推理通顺、标签合规（$+0.20$），但把框画在了桌沿悬空处，$\text{IoU} = 0.10 \implies R _ 2 = \mathbf{0.30}$（若用纯语言奖励模型很容易被其流利解释骗走高分，但几何规则验证器无情打出低分！）；
- 候选 $y _ 3$：预测框较准 $\text{IoU} = 0.70$，但漏写了闭合标签导致下游控制解析器报错（格式分 $0$）$\implies R _ 3 = \mathbf{0.70}$；
- 候选 $y _ 4$：看错参考物且漏标签，$\text{IoU} = 0.00 \implies R _ 4 = \mathbf{0.00}$。

计算该组统计量（取 $\varepsilon = 10^{-6}$）：
1. **组均值**：$\mu _ R = (1.00 + 0.30 + 0.70 + 0.00) / 4 = \mathbf{0.50}$；
2. **组标准差**：$\sigma _ R = \sqrt{\frac{(0.50)^2 + (-0.20)^2 + (0.20)^2 + (-0.50)^2}{4}} = \sqrt{\frac{0.25 + 0.04 + 0.04 + 0.25}{4}} = \sqrt{0.145} \approx \mathbf{0.3808}$；
3. **四条候选的归一化相对优势 $A _ i$**：
   - $A _ 1 = (1.00 - 0.50) / 0.3808 = \mathbf{+1.313}$（强正梯度拉高“几何框准 + 语法严密”路径）；
   - $A _ 3 = (0.70 - 0.50) / 0.3808 = \mathbf{+0.525}$（弱正梯度保留有效几何定位倾向）；
   - $A _ 2 = (0.30 - 0.50) / 0.3808 = \mathbf{-0.525}$（**负优势直接压制“推理废话漂亮但坐标画歪”的幻觉样本**）；
   - $A _ 4 = (0.00 - 0.50) / 0.3808 = \mathbf{-1.313}$（强负梯度淘汰完全错误路径）。
全程无需任何额外 Critic 神经网络，即可同时把几何定位精度与机器可解析格式压实。

---

## 关键实验与消融

技术报告在 **17 个具身智能基准 + 12 个自动驾驶基准 + 8 个通用视觉理解基准**（总计评测逾 **$34,249$ 个场景帧、$127,187$ 对问答**）上将 `MiMo-Embodied-7B` 与顶级闭源商业模型（如 GPT-4o）、主流同级开源多模态模型（如 Qwen2.5-VL-7B）以及各领域专用微调模型并排评测。

### 1. 跨室内具身与室外自动驾驶代表性基准表现（原文主实验表汇总）

| 物理领域 | 能力子维度（基准总数） | 代表性评测基准 | **MiMo-Embodied (7B) 成绩** | 核心验证结论 |
| --- | --- | --- | :---: | --- |
| **室内具身智能**<br>（共 **17** 个基准） | 可供性预测 (Affordance) | `RoboAfford-Eval` | **$78.67$** | 像素级可抓取部位与功能部件定位领先开源/闭源对比基线 |
| | 空间放置指点 (Placement) | `Where2Place` (按子集协议) | **$63.90 \ / \ 46.75$** | 精准识别杂乱台面无碰撞空闲放置区 |
| | 任务规划与空间理解 | 涵盖长程规划、3D 空间方位与 $\text{NavA}^3$ 等 | **全面刷榜同级 7B** | 多步家务前置条件推理与三维视角转换显著增强 |
| **室外自动驾驶**<br>（共 **12** 个基准） | 长尾角案例场景理解 | `CODA-LM` (Corner Cases) | **$58.55$** | 对异形障碍物、突发道路施工等罕见风险具备强因果识别 |
| | 环视三维场景问答 | `nuScenes-QA` | **$56.71$** | 多车相对方位、计数与运动状态问答准确 |
| | 驾驶行为规划与解释 | `LingoQA` (Action & Justification) | **$69.90$** | 兼顾驾驶决策合理性与视觉因果推理解释 |
| **通用视觉保底** | **8** 个通用多模态基准 | 常规 OCR / 图表 / 综合 VQA | **保持不退化甚至微涨** | 四阶段渐进课程避免了专用微调常见的通用智商坍缩 |

### 2. 跨领域双向正迁移与阶段化消融启示

原文跨阶段对比证实了两条核心规律：
1. **室内具身与室外驾驶确有双向正迁移**：经历 Stage 1 室内三维空间与可供性打底的模型，在进入 Stage 2 自动驾驶微调后，对车辆盲区、近距行人相对位置及可通行空隙的判断优于纯驾驶微调基线；反之自动驾驶的强因果风险约束也反哺了室内高层任务规划的严谨度。
2. **Stage 3 CoT + Stage 4 GRPO 显著拉开复杂规划差距**：单靠前两阶段直接吐短答案在简单感知题上尚可，但在多步任务分解、三维视角变换和长尾驾驶风险决策上，显式 `<think>` 链配合规则奖励 GRPO 带来了决定性的后半程跃升。

---

## 失效边界与工程代价

1. **硬定位边界：它是“高层认知大脑（Embodied VLM）”，绝非“底层闭环控制器（VLA Policy）”**！阅读本报告最忌讳把“12 个自动驾驶规划基准高分 + 17 个具身基准高分”误读为“这颗 7B 模型已经能直接控车上路和驱动机械臂抓杯子”：
   - 它的输出全部是**离散文本或 2D 归一化像素点框字符串**，**完全没有挂载连续动作流匹配/扩散专家头**，不能输出 $50\text{ Hz}$ 机械臂关节力矩或实车连续方向盘转角/纵向加速度轨迹；
   - 其 12 个驾驶基准（DriveLM、CODA-LM、LingoQA、nuScenes-QA 等）考的是**离线开环场景看图问答与行为解释**（如选出“应减速礼让行人”），**并未在 NAVSIM 或 CARLA Bench2Drive 等闭环仿真器中验证连续轨迹跟踪与碰撞率**。
2. **显式长思维链（`<think>` 模式）的秒级自回归延迟墙**：在开启 `think` 模式逐词生成数百个推理文本词元时，7B 模型单次问答延迟通常在数秒量级，只能作为机器人系统中的**低频高层任务编排器/可供性锚点提取器**（例如配合底层高频伺服策略或中间件使用，参见 [DuoCore-FS](/papers/fast-slow-vla/) 与 [RoboNeuron](/papers/roboneuron/)），绝不能直接串进毫秒级实时安全控制环。
3. **开源复现边界**：官方 GitHub 仓库（`XiaomiMiMo/MiMo-Embodied`）与 Hugging Face 模型卡已完整开源 7B 权重与 29 项基准评测脚本，但**未公开四阶段混合训练源码与内部清洗配比数据集**。

---

## 技术谱系与导读关联

- **教程主线锚点**：衔接 [Ch05: 分层模块化 vs 端到端两大范式](../guide/ch05-two-paradigms.md)（作为高层视觉规划与可供性大脑的代表底座）、[Ch09: BLIP-2 与 LLaVA 多模态底座](../guide/ch09-blip2-llava.md) 及 [Ch10: 具身任务规划](../guide/ch10-planning.md)。
- **跨本体/跨领域具身基座横向坐标**：
  - 对比 [PaLM-E](/papers/palm-e/)：PaLM-E 开创了将机器人传感器状态注入超大语言模型做高层规划的先河（闭源 562B），而 **MiMo-Embodied** 在轻量开源 **7B** 量级上首次用**四阶段课程 + 规则验证 GRPO** 系统打通了**室内具身机器人与室外自动驾驶**两大物理域的双向正迁移；
  - 对比 [Qwen-VLA](/papers/qwen-vla/) 与 [NavFoM](/papers/embodied-navigation-foundation-model/)：后两者直接挂载连续动作/路点解码头做到底层轨迹闭环控制，而 MiMo-Embodied 专注把**高层三维感知、可供性指点与因果规划推理**做到极致；
  - 对比 [Vlaser](/papers/vlaser/)：Vlaser 进一步追问了“把这类强具身推理 VLM 接上流匹配动作头后，哪些推理能力能真正转化成闭环抓取成功率”，两者一前一后恰好构成从高层推理基座到闭环控制策略的完整对照。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2511.16518](https://arxiv.org/abs/2511.16518)
- **PDF 链接**：[https://arxiv.org/pdf/2511.16518](https://arxiv.org/pdf/2511.16518)
- **官方开源权重与评测仓库**：[https://github.com/XiaomiMiMo/MiMo-Embodied](https://github.com/XiaomiMiMo/MiMo-Embodied)

```bibtex
@article{hao2025mimoembodied,
  title   = {MiMo-Embodied: X-Embodied Foundation Model Technical Report},
  author  = {Xiaoshuai Hao and Lei Zhou and Zhijian Huang and Zhiwen Hou and Yingbo Tang and Lingfeng Zhang and Guang Li and Zheng Lu and Shuhuai Ren and Xianhui Meng and others},
  journal = {arXiv preprint arXiv:2511.16518},
  year    = {2025},
  url     = {https://arxiv.org/abs/2511.16518}
}
```
