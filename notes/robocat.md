---
title: "RoboCat"
slug: robocat
topic: imitation
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2306.11706"
venue: TMLR
year: 2023
era: classic
num: 55
generated_at: 2026-07-01
---

# RoboCat：VQ-GAN 视觉目标条件跨构型 Transformer 与自举重训飞轮

## 核心贡献（TL;DR）

Google DeepMind 团队（Bousmalis 等 39 位作者，TMLR 2023，arXiv:2306.11706）提出首个在真实多机械臂硬件上跑通**“少样本微调 $\to$ 真机自主采数 $\to$ 自举重训下一代基座”**闭环的通用视觉操作智能体 **RoboCat（1.18B 参数）**：
1. **VQ-GAN 视觉词元预测 + 跨构型统一序列建模**：以一张**视觉目标图像（Goal Image）**定义任意操作任务，用冻结的 VQ-GAN 将摄像头画面编码为 $8 \times 8 = 64$ 个离散视觉词元，连同不同维度本体状态与动作（1024 桶均匀离散化）拼入单一因果 Decision Transformer；**在预测动作词元之前强制先自回归预测下一帧的 64 个视觉词元**，使动作空间完全异构的多种机械臂（7-DoF Sawyer、7-DoF Panda、14-DoF 三指灵巧手 KUKA）得以在共享视觉动力学表征上深度迁移。
2. **真机自我改进飞轮（Self-Improvement Loop）**：面对全新任务或从未见过的新机械臂，仅需 **100–1000 条人类遥操示范**微调出专精分支模型，再让其在无人干预下自主试做约 **10,000 次**筛出成功轨迹回灌重训主干。跨越 **253 项任务**的迭代实测表明：在同样仅给 500 条示范的新任务上，经自举扩充后的最终代 RoboCat 平均成功率从初代受限模型 `RoboCat-lim` 的 **$36\\%$ 翻倍跃升至 $74\\%$**，并在预训练从未见过的 **14-DoF KUKA 三指精密 NIST-i 拔插齿轮任务上取得 $86\\%$ 真机成功率**。

---

## 场景与核心痛点

语言与视觉大模型靠抓取全网数万亿现成图文实现涌现，但通用机器人基础模型面临三道截然不同的物理壁垒：

1. **异构机械臂接口碎片化（Cross-Embodiment Fragmentation）**：不同实验室与产线的机械臂自由度、末端执行器（二指平行爪 vs 三指多关节手）、控制频率及相机分辨率各不相同。传统“一任务一机体一网络”导致在 Franka Panda 上辛苦攒下的百万条抓放经验无法迁移给一台新接入的 14 自由度 KUKA 灵巧臂。
2. **纯人类遥操采数的线性人力死结**：真机遥操慢且昂贵，若每扩展一个新技能都永远依赖人类专家采集数万条轨迹，机器人数据集规模永远无法追上互联网多模态语料。
3. **语言指令对精确几何状态描述模糊，且纯动作克隆浪费跨机体无动作/异构动作的视觉动力学信息**：对精密装配（如将红蓝绿积木搭成特定角度的金字塔或将特定尺寸齿轮套上轴销），一句话远不如**直接给一张任务完成态的目标照片 $I_g$** 判据清晰；而若 Transformer 只在末尾动作位算交叉熵，当不同机器人的动作向量长度从 5 维跳变到 14 维时，主干网络极难对齐它们的底层物理因果规律。

---

## 方法拆解

RoboCat 继承 Gato 的“万物皆离散 Token”因果 Decoder-only Transformer 架构（主力模型 **1.18B 参数**，另设 364M 消融版），将“跨构型离线序列预训练”与“少样本微调-自主生成数据飞轮”合为一体：

```text
【1. 异构多模态统一词元化 (Tokenization)】
 ├─ 视觉目标图 I_g & 当前相机图 I_t ──► 冻结预训练 VQ-GAN 编码器 ──► 8×8 = 64 个离散视觉码本 Token/帧
 ├─ 本体连续状态向量 s_t ∈ R^{d_s} (关节角/末端位姿/指距，不同机器人长度 d_s 不同) ──► 逐维 1024 桶均匀离散化
 └─ 连续控制动作向量 a_t ∈ [-1, 1]^{d_a} (笛卡尔速度+夹爪: Sawyer 5维 / Panda 7维 / KUKA 三指 14维) ─► 逐维 1024 桶

【2. 单步因果序列排布与“未来帧视觉词元 + 动作词元”联合自回归】
 [Goal 64 tokens] ──► ... ──► [当前视觉 o_t (64)] ──► [本体 s_t (d_s)] ──► [动作 a_t (d_a)] ──► [下一帧视觉 o_{t+1} (64)]
  (关键机制：不仅监督动作位 a_t，同时对下一拍 64 个 VQ-GAN 视觉 Token 算交叉熵，充当跨机体共享世界模型！)

【3. 四步自我改进数据飞轮 (Self-Improvement Flywheel)】
 第 G 代通用基座 RoboCat_G ──(新任务/新机械臂 100~1000 条人类遥操微调)──► 专精派生智能体 Spin-off Agent
        ▲                                                                            │
        │ (合并原库 + 全部新人类示范 + 自生成成功轨迹，从头重训第 G+1 代更强基座)        ▼ (仿真/真机自主运行 ~10,000 回合)
        └────────────── 预训练成功分类器 / 奖励判据自动筛选成功轨迹 D_self ◄───────────┘
```

### 1. VQ-GAN 视觉分词与可变维度动作序列协议

为在同一上下文窗口内无缝混装不同自由度的机器人轨迹，RoboCat 设计了无填充浪费的变长扁平词元流协议：
- **冻结 VQ-GAN 图像分词器**：预训练一个码本容量为 $V _ {\text{img}}$（如 4096 词表）的 VQ-GAN 自编码器并全程冻结，将每帧输入 RGB 画面（如 Sawyer 的 $128 \times 128$ 或 Panda/KUKA 的高宽比裁剪画面）映射为 **$8 \times 8 = 64$ 个离散整数词元** $\mathbf{u} _ t \in \lbrace 1, \dots, V _ {\text{img}} \rbrace^{64}$。Episode 最开头固定前置一张任务完成态的目标图像词元块 $\mathbf{u} _ {g} \in \lbrace 1, \dots, V _ {\text{img}} \rbrace^{64}$。
- **本体与动作 1024 桶标量量化**：各机器人的本体观测浮点数 $s_t \in \mathbb{R}^{d_s}$ 与归一化连续笛卡尔/关节速度动作 $a_t \in [-1, 1]^{d_a}$ 按各自物理上下界线性离散化为 **$B = 1024$ 个均匀区间桶**，映射到与视觉词表互不重叠的整数动作词元区间（并在每个时间步插入分隔符词元标记动作段起止，使网络自动获知当前控制的是 5 维 Sawyer、7 维 Panda 还是 14 维 KUKA）。

### 2. 联合未来视觉词元与动作预测损失（Cross-Embodiment World-Model Regularization）

设单条轨迹词元序列包含开头目标图 $\mathbf{u} _ g$ 及最近上下文窗口内的历史步 $\lbrace (\mathbf{u} _ t, \mathbf{s} _ t, \mathbf{a} _ t) \rbrace _ {t=1}^{H}$。RoboCat 的自回归极大似然训练损失**同时覆盖离散动作词元与下一时刻的 64 个 VQ-GAN 视觉观测词元**（不对低维本体状态 $\mathbf{s} _ t$ 算预测损失）：

$$\mathcal{L} _ {\text{RoboCat}}(\theta) = -\sum _ {t = 1}^{H} \Bigg( \underbrace{\sum _ {j = 1}^{d_a} \ln p _ {\theta}\big(a _ {t, j} \mid \mathbf{u} _ g, \mathbf{h} _ {\le t}, a _ {t, < j}\big)} _ {\text{当前机体 } d_a \text{ 维动作自回归交叉熵}} + \lambda _ {\text{obs}} \underbrace{\sum _ {m = 1}^{64} \ln p _ {\theta}\big(u _ {t + 1, m} \mid \mathbf{u} _ g, \mathbf{h} _ {\le t}, \mathbf{a} _ t, u _ {t + 1, < m}\big)} _ {\text{执行动作后下一帧 64 个 VQ-GAN 视觉词元预测}} \Bigg)$$

其中 $\mathbf{h} _ {\le t} = (\mathbf{u} _ {1:t}, \mathbf{s} _ {1:t}, \mathbf{a} _ {1:t-1})$，推理执行期算完 $d_a$ 个动作词元即立刻反量化下发给机器人电机，**完全跳过后面 64 个未来视觉词元的解码，零额外控制延迟**！

**为什么预测下一帧 VQ-GAN 词元是跨构型少样本迁移的胜负手？**
14 自由度 KUKA 三指手与 5 自由度 Sawyer 二指爪的动作词元槽位与物理轴定义毫无交集；但“三根手指推歪积木导致积木在下一帧视觉画面里向右倾倒”的 64 个 VQ-GAN 词元转移规律，与 Sawyer 推积木完全共享同一套物理视觉语法！辅助损失 $\lambda _ {\text{obs}}$ 强迫 1.18B 主干成为一个隐式多机体视觉世界模型（与后来 [HumanPlus](/papers/humanplus/) HIT 预测未来 ResNet 特征异曲同工），消融实验证实去掉未来视觉词元预测会严重拉低新机械臂的少样本微调成功率。

#### 最小手算算例（跨构型序列词元账本与推理跳步开销）

对比同一 1.18B 模型处理 5 维动作 Sawyer（本体 $d_s = 12$）与未见 14 维动作 KUKA 三指灵巧臂（本体 $d_s = 35$），取历史上下文步数 $H = 4$ 步外加前置目标图 1 张：
1. **单序列总词元长度**：
   - Sawyer 单步占 $64\text{ (图)} + 12\text{ (本体)} + 5\text{ (动作)} = 81$ 个 Token，含目标图总长 $64 + 4 \times 81 = \mathbf{388}$ 个 Token；
   - KUKA 单步占 $64 + 35 + 14 = 113$ 个 Token，含目标图总长 $64 + 4 \times 113 = \mathbf{516}$ 个 Token——无需修改任何嵌入矩阵形状即可混装进同一批次（如序列上限 $1024$）并行训练。
2. **训练监督密度 vs 推理实时开销**：在 KUKA 单步 $113$ 个词元中，若只训动作仅监督 $14$ 个位置（有效梯度密度仅 $12.4\\%$）；加上下一帧 $64$ 个 VQ-GAN 词元后，每步有效监督位增至 $14 + 64 = \mathbf{78}$ 个（提升 **$5.57$ 倍**）；而真机 $10\text{--}20\text{ Hz}$ 闭环推理时，KV-Cache 前向消化当前帧 $64 + 35 = 99$ 个观测词元后，仅需自回归解码 **$14$ 步**即输出完整 14 维连续控制量，省掉了 $64 / (14 + 64) = \mathbf{82.1\\%}$ 的冗余自回归生成步。

### 3. 四步自我改进飞轮（Self-Improvement Loop）

面对全新任务或新机器人形态 $\tau^{\ast }$，RoboCat 按以下 4 步将少量人力放大 10–20 倍：
1. **人工冷启动采集**：操作员通过 VR/SpaceMouse 为新任务仅采集 $N _ {\text{demo}} \in [100, 1000]$ 条遥操示范，同时采集少量正负状态样本校准一个视觉成功检测分类器（Success Detector，仿真任务直接读环境真值奖励）；
2. **专精微调（Fine-tuning）**：在 $N _ {\text{demo}}$ 条示范上微调当前通用基座 $\text{RoboCat} _ G$，得到该任务专属派生策略 $\pi _ {\tau^{\ast }}^{\text{spin-off}}$；
3. **大规模无人自实践采数（Self-Practice）**：将 $\pi _ {\tau^{\ast }}^{\text{spin-off}}$ 部署上真机（或仿真阵列）自动连续运行约 $10,000$ 个回合，仅保留被成功检测器判定达成目标图 $I_g$ 的轨迹构成自生成数据集 $\mathcal{D} _ {\text{self}}$；
4. **全量汇聚重训下一代基座**：将人工示范与海量多样化的 $\mathcal{D} _ {\text{self}}$ 并入主训练池（最终汇聚跨越 **253 项任务**——240 项预训练任务 + 13 项保留微调评测任务、数百万条仿真与三大真机轨迹），训练出泛化先验与少样本适应效率同步跃升的下一代通用基座 $\text{RoboCat} _ {G+1}$。

---

## 关键实验与消融

论文在跨越 **Rethink Sawyer（7-DoF 二指）**、**Franka Emika Panda（7-DoF 二指）** 与 **KUKA（14-DoF 臂 + 定制三指灵巧手）** 三套真实物理平台及配套 MuJoCo 仿真基准上，完成了工业级规模的跨任务迁移与代际自我进化验证（涵盖 NIST-i 工业精密齿轮拔插、YCB 蔬果抓举、RGB 积木搭塔与倒金字塔、形状插槽等高难任务）。

### 1. 代际自我改进与跨构型少样本微调核心实绩

| 实验对比维度 | 训练/微调配置 | 基线或初代模型成功率 | **最终代 RoboCat (1.18B) 成功率** | 核心实证结论 |
| --- | --- | :---: | :---: | --- |
| **代际自举进化跃升**（未见新任务微调平均） | 仅给 **500 条示范**微调 | 初代受限基座 `RoboCat-lim`：**$36\\%$** | **经自生成飞轮迭代后：$74\\%$** | **成功率翻倍（$+38\text{ pp}$）**：训练池越多样，学新技能越省数据 |
| **未见 14-DoF 新构型迁移**（真机 KUKA 三指拔插 NIST-i 齿轮） | 预训练零 KUKA 数据，给 **1000 条示范**微调 | 从零单训视觉基础模型（如预训练 ResNet/ViT BC）：显著落后或抓空 | **$86\\%$** | 证明 VQ-GAN 世界模型先验能跨越完全陌生的 14 维灵巧动作接口 |
| **100 vs 1000 少样本数据效率** | 未见积木搭塔 / YCB 抓举 / 拔齿轮 | 从零单任务策略在 $\le 500$ 条时普遍 $< 20\\%\text{--}30\\%$ | **100 条即可起步，500–1000 条稳定达 $70\\%\text{--}90\\%+$** | 将真机新技能冷启动门槛压低一个数量级 |
| **分布内与组合零样本泛化** | 仅换目标图片 $I_g$（零微调） | — | **支持跨物体位置/颜色组合零样本执行** | 视觉目标条件天然统一异构任务指令 |

### 2. 关键消融发现

- **自生成轨迹质量与多样性红利**：专精派生模型自主跑出的成功轨迹 $\mathcal{D} _ {\text{self}}$ 并非人类示范的机械克隆，而是包含了大量“中途轻微碰歪再自行纠偏救回”的边界状态分布（天然起到了自动版 [DAgger](/papers/dagger/) 扩充状态覆盖域的作用），回灌主干后不仅提升了该任务本身，还正向迁移加速了后续全新任务的适应。
- **模型规模与未来视觉词元预测**：1.18B 主模型在任务池扩大至 240 项后显著拉开与 364M 小模型的差距（小模型出现多任务容量饱和欠拟合）；移除下一帧 64 个 VQ-GAN 词元预测头导致跨新机械臂（如迁往 KUKA 三指手）时的少样本微调成功率大幅跳水。

---

## 失效边界与工程代价

1. **单张静态目标图无法表达“过程约束与力道语义”**：Visual Goal $I_g$ 只规定了“最后一帧画面长什么样”，无法传达“把杯子晃三下再放下”“轻拿鸡蛋别捏碎”或“顺时针拧半圈再逆时针退回”等过程性指令，且每次部署新场景都必须先人工摆拍一张完成态照片（不如自然语言 VLA 即口下令便捷）。
2. **自举飞轮高度依赖可靠的自动化成功检测器与安全无人值守复位**：真机自主跑 10,000 回合的前提是环境能自动复位（如围栏桌面内不会把齿轮甩到地板外摔坏）且成功分类器极少误判假阳性（False Positives）；一旦把错误停机的废轨迹大量误筛进 $\mathcal{D} _ {\text{self}}$，循环重训会引发模型退化（Model Collapse）。
3. **1.18B 全量重训算力高昂且 1024 桶逐维自回归推理受限**：每次把自生成数据并入百万级总库重训下一代 RoboCat 需要大规模 TPU 集群；且 14 维动作逐个 Token 串行自回归解码不如动作分块流匹配（如 [$\pi_0$](/papers/pi0/)、[SmolVLA](/papers/smolvla/)）高频平滑。

---

## 技术谱系与导读关联

- **教程主线锚点**：对应 [Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI](../guide/ch14-imitation-learning.md)（用机器自主试做飞轮突破纯人类采数天花板）以及 [Ch11: RT-1 与 RT-2](../guide/ch11-rt1-rt2.md) 离散词元化通用多任务操作智能体演进线。
- **技术脉络坐标**：RoboCat 上承 DeepMind Gato（把游戏与控制的万能 Token 化收敛深耕到真实跨构型机械臂），横向上与同期 Google Brain 走“自然语言指令 + VLM 语义迁移”的 [RT-1](/papers/rt-1/) / [RT-2](/papers/rt-2/) 互为镜像，其多机体数据池化经验更是直接汇入随后的全球跨构型联合数据集 [Open X-Embodiment](/papers/open-x-embodiment/)（见 [Ch21](../guide/ch21-datasets.md)）。

---

## 原文信息

```bibtex
@article{bousmalis2023robocat,
  title   = {RoboCat: A Self-Improving Generalist Agent for Robotic Manipulation},
  author  = {Konstantinos Bousmalis and Giulia Vezzani and Dushyant Rao and Coline Devin and Alex X. Lee and Maria Bauza and Todor Davchev and Yuxiang Zhou and Agrim Gupta and Akhil Raju and others},
  journal = {Transactions on Machine Learning Research (TMLR)},
  year    = {2023},
  url     = {https://arxiv.org/abs/2306.11706}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2306.11706](https://arxiv.org/abs/2306.11706)
- **DeepMind 官方技术博客**：[https://deepmind.google/discover/blog/robocat-a-self-improving-robotic-agent/](https://deepmind.google/discover/blog/robocat-a-self-improving-robotic-agent/)
