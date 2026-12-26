---
title: "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control"
slug: rt-2
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: papers/rt-2/paper.md
venue: CoRL
year: 2023
era: classic
num: 112
generated_at: 2026-06-25
---

# RT-2：将互联网知识迁移至机器人闭环控制的视觉-语言-动作模型

## 一句话总结（TL;DR）

**RT-2**（Brohan et al., CoRL 2023）正式提出 **视觉-语言-动作模型（Vision-Language-Action, VLA）** 命名与零架构改动范式：将机器人单步 8 维控制指令（终止位 + 6-DoF 末端增量 + 夹爪开合）逐维量化为 256 档整数并**直接编码为大语言模型词表中的文本/罕见词元序列**，使互联网图文预训练的巨型视觉语言模型（**PaLI-X 55B** 与 **PaLM-E 12B**）无需增设任何专用动作头，仅靠**网页 VQA 数据与机器人轨迹联合微调（Co-Fine-Tuning）**及推理期 **Logit 词表屏蔽**，即可通过多 TPU 云端服务以 $1\text{--}5\text{ Hz}$ 直接驱动真实机械臂。在超 $6000$ 次真机闭环评测中，RT-2 将未见物体/背景/环境的平均泛化成功率从 [RT-1](/papers/rt-1/) 的 **32% 翻倍至 62%**，并在符号识别、算术推理、名人指代等零样本涌现任务上达到 **60%**（RT-1 仅 **17%**），同时支持在输出动作词元前自回归生成自然语言**具身思维链（Chain-of-Thought）**。

---

## 场景与核心痛点

当用户对办公厨房机器人发出包含开放世界常识或间接推理的指令——例如“我累了，拿一罐能提神的饮料”（需识别桌上的红牛而非矿泉水）、“把香蕉放到 $2 + 1$ 计算结果对应的数字卡片旁”或“找一个能临时当锤子砸钉子的重物”（需挑选桌面石块）——前代具身系统面临根本性的“脑手割裂”：

1. **纯机器人控制网络（如 [RT-1](/papers/rt-1/)、BC-Z）缺乏开放语义常识**：全世界带标注的真机遥操轨迹仅十万至百万量级，比互联网图文语料（如 WebLI 10 亿图文对）小 4 个数量级。从机器人数据中学出的 $35\text{M}$ 模型没见过名人肖像、多语种标识或算术关系，一旦跳出训练集中的 17 种厨房物品名词便彻底失灵。
2. **分层模块化管道（如 [SayCan](/papers/saycan/)、早期 [PaLM-E](/papers/palm-e/)、MOO）受限于窄带宽文本/坐标瓶颈**：上层 VLM 仅负责输出预定义技能文本（`"pick(sponge)"`）或二维目标像素点，底层动作执行仍交给无互联网先验的小策略。文本接口抹去了物体朝向、材质软硬、抓取避障几何等连续视觉细节；一旦任务需要的语义交互无法被拆解进预设原子技能清单，系统即刻卡死。
3. **直接在小规模机器人轨迹上微调巨型 VLM 会触发严重灾难性遗忘**：若把 $55\text{B}$ 预训练 VLM 单纯放在 13 万条狭窄厨房轨迹上全参微调，模型会迅速遗忘预训练阶段习得的细粒度视觉概念与逻辑推理能力（论文实测 $55\text{B}$ 仅微调比联合微调在未见泛化上直掉 **11 个百分点**）。

---

## 方法拆解

<!-- paper-figures:begin -->

![Figure 1：RT-2 将动作序列化为文本词元并与互联网 VQA 联合微调的端到端框架](../papers/rt-2/images/img_000.jpg)

*Figure 1（论文原图）：左列将互联网多语种 VQA 与机器人 6-DoF 增量动作统一表示为整数文本回答串；中列对 ViT + 大语言模型主干执行联合微调；右列在推理期反量化词元串（如 `"132 114 128 5 25 156"`）以闭环完成常识抓取。*

![Figure 2：真机分布外（OOD）泛化评测的三大核心维度](../papers/rt-2/images/img_001.jpg)

*Figure 2（论文原图）：依次评测（a）未见物体类别与形态、（b）花色桌布与杂乱未见背景、（c）真实厨房水槽与办公工位等全新物理环境。*

![Figure 3：RT-2 具身思维链（Chain-of-Thought）“先生成自然语言规划、再接动作词元”真机实例](../papers/rt-2/images/img_002.jpg)

*Figure 3（论文原图）：面对“我需要砸钉子，桌上什么物体能派上用场”等间接指令，模型在同一次自回归解码中先输出 `Plan / Prediction: Rocks.`，紧接着输出 8 个离散动作词元驱动夹爪抓取石块。*
<!-- paper-figures:end -->

### 1. 零架构改动的张量流与双底座词表映射

RT-2 验证了两种截然不同的巨型 VLM 主干：**RT-2-PaLI-X**（ViT-22B 视觉编码器 + $32\text{B}$ UL2 编码器-解码器语言模型，总参数 **$55\text{B}$**，另有 **$5\text{B}$** 轻量版）与 **RT-2-PaLM-E**（ViT-4B + $8\text{B}$ PaLM 仅解码器语言模型，总参数 **$12\text{B}$**）。单步控制闭环的完整数据流如下：

```text
机载 RGB 相机单帧图像 I_t: [320, 256, 3] (或 PaLI-X 高分块输入)
  │  预训练 ViT 切块编码 + 线性/跨模态投影
  ▼
视觉词元序列 V_t: [N_vis, d_model] ────────────────────────────┐
                                                               ├─► 拼接多模态上下文 X_t: [N_vis + N_txt, d_model]
VQA 格式化提示词: "Q: what action should the robot take        │
                   to <task>? A:" ──► 分词器 ──► [N_txt, d_model] ┘
                                                               │
                                                               ▼
            巨型 VLM 主干 (PaLI-X 55B / 5B 或 PaLM-E 12B, 零新增动作头参数!)
                                                               │
  ┌────────────────────────────────────────────────────────────┴───────────────────────────────────┐
  ▼ 标准直接控制模式 (8 步自回归解码 + 动作词表 Logit Masking)                                       ▼ 具身思维链模式 (CoT)
依次自回归生成 8 个合法动作词元串:                                                    先自由生成自然语言规划:
  "b_term  b_Δx  b_Δy  b_Δz  b_Δrx  b_Δry  b_Δrz  b_grip"                             "Plan: pick rocks. Action: 1 129..."
  (例: "1 128 91 241 5 101 127 217", b_term ∈ {0,1}, 其余 7 维 ∈ {0..255})                       │
  └────────────────────────────────────────────────────────────┬───────────────────────────────────┘
                                                               ▼
云端多 TPU 服务通过网络发回 8 个整数 ──► 机载本地查表反量化为连续增量 (Δp ∈ R^3, Δr ∈ R^3, g ∈ R, term) ──► 1~5 Hz 闭环控制
```

为避免改动预训练 VLM 的输出嵌入矩阵 $\mathbf{W} _ {\text{vocab}}$，RT-2 针对两类分词器设计了不同的动作词元绑定策略（原文 Section 3.1）：
- **PaLI-X（直接复用整数词元）**：PaLI-X 词表原生将 $0 \sim 999$ 的每个整数编码为独立单字符/数字词元，因此量化桶编号 $b \in \lbrace 0, \dots, 255 \rbrace$ 直接映射为对应的数字文本词元，序列以空格分隔组成长度 $L _ {a} = 8$ 的字符串。
- **PaLM-E（符号微调 Symbol Tuning 覆写生僻词元）**：标准 SentencePiece 分词器会把多位数拆成不等长子词（如 `241` 拆成 2 个子词），破坏固定步长。RT-2 直接选取词表中**词频最低的 256 个生僻词元** $\mathcal{V} _ {\text{act}} = \lbrace v _ {0}, v _ {1}, \dots, v _ {255} \rbrace$ 强行重定义为 $0 \sim 255$ 动作档位（后续 [OpenVLA](/papers/openvla/) 直接继承了这一生僻词覆写技巧）。

### 2. 核心数学公式：联合微调目标、Logit 屏蔽与反量化

**（1）网页图文与机器人轨迹联合微调（Co-Fine-Tuning）目标**

记互联网多模态问答/字幕数据分布为 $\mathcal{D} _ {\text{web}}$，序列化为文本问答对的机器人轨迹分布为 $\mathcal{D} _ {\text{robot}}$。每个训练 mini-batch 按固定采样权重 $\eta \in (0, 1)$（PaLI-X 取 **$\eta = 0.50$**，PaLM-E 取 **$\eta = 0.66$**）混合两域样本，统一最小化自回归下一个词元负对数似然（原文 Section 3.2）：

$$\mathcal{L} _ {\text{RT-2}}(\theta) = \eta \, \mathbb{E} _ {(\mathbf{I}, \mathbf{q}, \mathbf{y}^{\text{act}}) \sim \mathcal{D} _ {\text{robot}}} \left[ - \sum _ {j = 1}^{L _ {a}} \ln p _ {\theta}\big(y _ {j}^{\text{act}} \mid \mathbf{I}, \mathbf{q}, \mathbf{y} _ {< j}^{\text{act}}\big) \right] + (1 - \eta) \, \mathbb{E} _ {(\mathbf{I}, \mathbf{q}, \mathbf{y}^{\text{web}}) \sim \mathcal{D} _ {\text{web}}} \left[ - \sum _ {j = 1}^{L _ {w}} \ln p _ {\theta}\big(y _ {j}^{\text{web}} \mid \mathbf{I}, \mathbf{q}, \mathbf{y} _ {< j}^{\text{web}}\big) \right]$$

注意损失只对回答前缀 `"A:"` 之后的目标词元计算。$(1 - \eta)$ 项充当在线知识锚点，阻止梯度把 ViT 与 LLM 内部已对齐的开放世界视觉-语义流形冲刷坍缩。

**（2）推理期输出词表约束（Vocabulary Logit Masking）**

当模型处于真机控制推理（非 VQA 评测）时，为杜绝模型吐出自然语言闲聊词导致底层控制器解析崩溃，在解码每个动作槽位 $j \in \lbrace 1, \dots, 8 \rbrace$ 时对全词表对数几率向量 $\mathbf{z} _ {j} \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ 施加硬掩码：

$$\tilde{z} _ {j, v} = z _ {j, v} \quad (\forall v \in \mathcal{V} _ {\text{act}}(j)), \qquad \tilde{z} _ {j, v} = -\infty \quad (\forall v \notin \mathcal{V} _ {\text{act}}(j))$$

$$\hat{y} _ {j}^{\text{act}} = \arg\max _ {v \in \mathcal{V}} \frac{\exp(\tilde{z} _ {j, v})}{\sum _ {u \in \mathcal{V}} \exp(\tilde{z} _ {j, u})}$$

其中第 $1$ 槽位合法集 $\mathcal{V} _ {\text{act}}(1)$ 仅含终止与继续 $2$ 个词元，第 $2 \sim 8$ 槽位合法集为 $256$ 个动作档位词元。

### 3. 最小手算算例：8 词元编解码误差核算与思维链延迟税

1. **连续增量 $\leftrightarrow$ 8 词元串双向手算**：
   - 设单步平移增量满量程为 $[-0.05, +0.05]\text{ m}$，旋转增量满量程为 $[-15^{\circ}, +15^{\circ}]$，夹爪闭合度为 $[0, 1]$。
   - 某步专家动作为：未终止（`term = 1` 表示继续执行，对应字符串首词元 `1`），末端向 $+x$ 前移 $0.015\text{ m}$、向 $-y$ 侧移 $-0.0145\text{ m}$、向 $+z$ 抬高 $0.0443\text{ m}$，绕三轴旋转 $(-13.82^{\circ}, -3.12^{\circ}, -0.06^{\circ})$，夹爪闭合至 $0.851$。
   - 量化公式 $b = \text{round}\big(255 \cdot (a - a _ {\min}) / (a _ {\max} - a _ {\min})\big)$ 逐项计算：
     - $b _ {\Delta x} = \text{round}\big(255 \cdot (0.015 - (-0.05)) / 0.10\big) = \text{round}(165.75) = \mathbf{166}$；
     - 反量化还原 $\widehat{\Delta x} = -0.05 + (166 / 255) \times 0.10 \approx \mathbf{+0.01510\text{ m}}$，**单步位置量化误差仅 $0.10\text{ mm}$**；
     - $b _ {\Delta r _ {x}} = \text{round}\big(255 \cdot (-13.82 - (-15)) / 30\big) = \text{round}(10.03) = \mathbf{10}$，反量化得 $-13.824^{\circ}$；
     - $b _ {\text{grip}} = \text{round}(255 \times 0.851) = \mathbf{217}$。最终拼接为 `A: 1 166 91 240 10 101 127 217` 送入交叉熵训练。
2. **自回归步数与思维链（CoT）频率衰减账本**：
   - 不同于 [RT-1](/papers/rt-1/) 的 11 维并行单次输出，RT-2 必须做 **$8$ 步串行自回归解码**。在多 TPU 云端集群上，`RT-2-PaLI-X-5B` 控制频率约 **$5\text{ Hz}$（$200\text{ ms}$/周期）**，而 `RT-2-PaLI-X-55B` 降至 **$1\text{--}3\text{ Hz}$（$330\text{--}1000\text{ ms}$/周期）**。
   - 若开启具身思维链（如先生成 `"Plan: pick rxbar chocolate. Action:"` 共约 $12\text{--}25$ 个文本词元，再生成 $8$ 个动作词元），总自回归步数膨胀至 $20\text{--}33$ 步，单次决策延迟拉长 $2.5\text{--}4\times$，等效控制频率跌破 **$0.3\text{--}1.0\text{ Hz}$**，因此 CoT 仅适合首帧或关键阶段决策，无法每帧常驻开启。

---

## 关键实验与消融

### 1. 真机已见任务与三大分布外（OOD）泛化主表（核对自原文 Table 4，6000+ 次真机试验，单位：%）

机器人训练数据沿用 RT-1 的 13 台 Everyday Robots 办公厨房数据集（约 13 万条轨迹），在 280 余项未见物体、背景与真实新环境任务上与预训练视觉表征（R3M、VC-1）、模块化开放词汇基线（MOO）及 [RT-1](/papers/rt-1/) 对比：

| 模型 | 参数规模 | 已见任务 | 未见物体 (Easy / Hard) | 未见背景 (Easy / Hard) | 未见环境 (Easy / Hard) | **未见任务总平均** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| R3M（冻结预训练表征 + BC） | ~35M | 45 | 32 / 14 | 13 / 9 | 0 / 2 | 12 |
| VC-1（具身视觉 MAE 预训练） | ~100M | 63 | 34 / 10 | 13 / 3 | 0 / 0 | 10 |
| [RT-1](/papers/rt-1/)（纯机器人数据端到端） | 35M | 92 | 31 / 43 | 71 / 9 | 26 / 14 | 32 |
| MOO（VLM 目标框掩码 + 低层策略） | ~1B+35M | 75 | 58 / 48 | 38 / 41 | 19 / 3 | 35 |
| **RT-2-PaLM-E-12B（本文）** | 12B | **93** | **84** / **76** | 75 / **71** | 36 / 33 | **62** |
| **RT-2-PaLI-X-55B（本文）** | 55B | 91 | 70 / 62 | **96** / 48 | **63** / **35** | **62** |

同时在开源 **Language-Table** 桌面推块仿真基准（原文 Table 1，采用 `RT-2-PaLI-3B` 以 $5\text{ Hz}$ 运行，动作编码为 `"-10..+10"` 二维笛卡尔增量文本）上，RT-2 取得 **90 ± 10%** 成功率，大幅超越 LAVA（77 ± 4%）、RT-1（74 ± 13%）与 BC-Zero（72 ± 3%）。

### 2. 零样本网页知识涌现能力评测（核对自原文 Table 5，单位：%）

专门考察机器人训练集中**零出现**的三大常识推理类别（符号理解、算术/商标/营养与多语种推理、名人面孔识别）：

| 模型 | 符号理解均值（3 子集） | 逻辑/多语种/商标推理均值（4 子集） | 名人识别均值（Celebrities / CelebA） | **涌现能力总均值** |
| :--- | :---: | :---: | :---: | :---: |
| VC-1 | 11 | 10 | 13（20 / 7） | 11 |
| [RT-1](/papers/rt-1/) | 16 | 16 | 20（20 / 20） | 17 |
| **RT-2-PaLM-E-12B** | 36 | 43（其中 **Math 算术达 35%**，高于 PaLI-X 的 25%） | 43（33 / 53） | 40 |
| **RT-2-PaLI-X-55B** | **82**（Symbol 1/3 达 **93%**） | **46**（营养常识 48%，多语种/颜色 **58%**） | **53**（53 / 53） | **60** |

注意两款底座的能力分化直接映射了其预训练语料构成：PaLI-X 吃过海量 WebLI 图文对，视觉符号与人脸识别碾压全场；PaLM-E 语言底座含更多数学与代码语料，在算术推理子项（`2 + 1 = 3`）上反而反超 $4.5\times$ 参数量的 PaLI-X-55B（**35% vs 25%**）。

### 3. 模型规模与联合微调消融（核对自原文 Table 6，RT-2-PaLI-X 系列，单位：%）

| 模型规模 | 训练策略 | 未见物体 (Easy / Hard) | 未见背景 (Easy / Hard) | 未见环境 (Easy / Hard) | **泛化总均值** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **5B** | **从零随机初始化训练**（Scratch） | 0 / 10 | 46 / 0 | 0 / 0 | **9** |
| **5B** | **仅机器人数据微调**（Fine-Tuning） | 24 / 38 | **79** / **50** | 36 / 23 | **42** |
| **5B** | **网页 + 机器人联合微调**（Co-FT） | **60** / 38 | 67 / 29 | **44** / **24** | **44** |
| **55B** | **仅机器人数据微调**（Fine-Tuning） | 60 / **62** | 75 / 38 | 52 / 27 | **52** |
| **55B** | **网页 + 机器人联合微调**（Co-FT） | **70** / **62** | **96** / **48** | **63** / **35** | **63** |

两组铁证：① 失去互联网预训练权重的 5B 大架子（9%）远不如 $35\text{M}$ 的 RT-1（32%），证明 VLA 的泛化红利来自预训练语义先验而非单纯堆参数；② **模型越大，联合微调防遗忘的边际收益越显著**（5B 上 Co-FT 仅 $+2\%$，而 55B 上高达 **$+11\%$**，因大容量底座存储的丰富世界知识在纯机器人微调中损失最惨重）。

---

## 失效边界与工程代价

1. **语义泛化绝不等于物理运动技能泛化（关键反例）**：互联网图文能教会模型“哪块是石头、谁是泰勒·斯威夫特”，但**完全无法衍生出机器人演示集中未覆盖的新物理动作拓扑**。在同团队后续 [RT-Trajectory](/papers/rt-trajectory/) 的 7 项全新运动模式评测（叠毛巾、推转椅等）中，RT-2 成功率仅 **11.1%**，甚至低于小模型 RT-1 的 16.7%——巨型语言先验面对陌生运动学路径时帮不上任何忙。
2. **云端多 TPU 推理延迟墙与断网脆弱性**：$55\text{B}$ 自回归生成 8 个词元仅能维持 **$1\text{--}3\text{ Hz}$**，且强依赖高带宽低抖动局域网连接云端集群；不仅无法胜任 $20\text{--}50\text{ Hz}$ 双臂灵巧接触操作，一旦网络抖动超百毫秒还会造成闭环控制相位滞后。
3. **交叉熵损失无视动作桶的度量序关系**：把 `128` 与 `129` 当作词表中毫无关联的两个独立类别符号做 Softmax 分类，意味着预测偏离 1 格（误差 $0.4\text{ mm}$）与偏离 120 格（反向猛冲 $4.7\text{ cm}$）在未命中真值桶时承受相同的对数似然梯度结构，且单步无分块导致轨迹存在离散量化抖动。
4. **完全闭源与高昂算力门槛**：PaLI-X、PaLM-E 权重及内部 13 万条校准部署栈均不公开，直接推动了社区用 7B 开源底座复现并超越它的 [OpenVLA](/papers/openvla/)。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是 [Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](../guide/ch11-rt1-rt2.md) 的后半章核心，将 [Ch09: BLIP-2 / LLaVA](../guide/ch09-blip2-llava.md) 的多模态大图文底座与 [RT-1](/papers/rt-1/) 的离散动作控制合流，正式开启 VLA 主赛道。
- **前后演化坐标**：
  - **直接前驱**：用端到端动作词元取代了 [PaLM-E](/papers/palm-e/) 与 [SayCan](/papers/saycan/) 的“高层文本规划 + 低层独立控制器”双层管道；
  - **跨形态扩展与开源替代**：同团队随后将 RT-2 扩展至跨 22 种机器人的 `RT-2-X`（见 [Open X-Embodiment](/papers/open-x-embodiment/)）；[OpenVLA](/papers/openvla/)（见 [Ch12](../guide/ch12-openvla-vlas-mla.md)）以 $1/7$ 参数量（7B）配合 DINOv2+SigLIP 双视觉编码器与 97 万条精选轨迹在真机上反超 RT-2-X；
  - **突破慢速自回归与离散瓶颈**：[OpenVLA-OFT](/papers/openvla-oft/)、[CogACT](/papers/cogact/)、[$\pi _ {0}$](/papers/pi0/) 进一步拆掉逐词元自回归解码，改用并行连续分块回归或流匹配/扩散动作专家，将 VLA 控制帧率推向 $25\text{--}100\text{ Hz}$。

---

## 原文信息

- **arXiv**：[2307.15818](https://arxiv.org/abs/2307.15818)（CoRL 2023）
- **项目主页**：[robotics-transformer2.github.io](https://robotics-transformer2.github.io)

```bibtex
@inproceedings{brohan2023rt2,
  title     = {RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control},
  author    = {Brohan, Anthony and Brown, Noah and Carbajal, Justice and Chebotar, Yevgen and Chen, Xi and Choromanski, Krzysztof and Ding, Tianli and Driess, Danny and Dubey, Avinava and Finn, Chelsea and Florence, Pete and others},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2023}
}
```
