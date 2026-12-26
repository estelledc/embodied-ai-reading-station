---
title: "DiT-Policy"
slug: dit-policy
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2410.10088"
venue: ICRA
year: 2025
era: frontier
num: 42
generated_at: 2026-07-01
---

# DiT-Block Policy：基于 adaLN-Zero 与独立视觉分词的可扩展机器人扩散 Transformer

## 核心贡献（TL;DR）

**DiT-Block Policy**（论文原题 *The Ingredients for Robotic Diffusion Transformers*，Dasari et al., ICRA 2025, `arXiv:2410.10088`）系统定位并攻克了高容量 Transformer 作为扩散策略去噪骨干时**极易训练崩溃**的核心工程瓶颈：用**零初始化自适应层归一化（adaLN-Zero）**彻底替换原版扩散 Transformer 中梯度不稳的解码器交叉注意力（Cross-Attention），并配合**每路相机独立的 FiLM 语言调制 ResNet-26 视觉分词器**与本体状态逐维随机丢弃（Observation Dropout）。无需针对单任务精细调参，这套约 115M 参数的统一架构在双臂 ALOHA 1500+ 步长程灵巧任务（如双手握刀切寿司）上取得 **60% ± 9%** 平均成功率（原版交叉注意力扩散 Transformer 为 **0%**，1D U-Net 版为 **42%**，[ACT](/papers/act-aloha/) 为 **33%**），在单臂 DROID Franka 上领先 ACT **+20%**，并开源了首个大规模语言标注双臂操作数据集 **BiPlay**（7,023 片段 / 9.7 小时）。

---

## 场景与核心痛点

当研究者试图将单任务模仿学习推向吃大规模异构多任务数据的通用策略时，遇到了一个刺手的架构悖论：**扩散模型擅长表达多峰连续动作，Transformer 擅长随数据规模扩展容量，但把两者直接拼在一起却在真机上彻底训崩**：

1. **朴素交叉注意力扩散 Transformer 真机全线归零**：原版 [Diffusion Policy](/papers/diffusion-policy/) 曾给出一个基于 minGPT 交叉注意力的 Transformer 去噪变体，但作者本人就指出其对学习率极度敏感、极难收敛；Dasari 等人在双臂 ALOHA 真机上实测该基线发现，10 步 DDIM 采样下其在所有任务上的成功率均为 **`0%`**（去噪轨迹高频发散抖动，甚至触发硬件急停）。业界被迫退回好调的 **1D 时序卷积 U-Net**——但 CNN U-Net 不仅存在低通滤波平滑高频动作的缺陷，在喂入大规模多场景预训练数据（如 BiPlay）时容量很快饱和，扩展性远逊于 Transformer。
2. **多相机与本体状态捷径过拟合（Modality Shortcut Overfitting）**：双臂精细操作通常同时挂载顶视全局相机、双腕部近景相机以及 14 维本体关节角。若使用单一共享视觉编码器或无正则地喂入高采样率关节角，高容量 Transformer 极易走捷径“只盯着上一帧本体关节角外推 + 扫一眼全局相机”，在部署期完全无视腕部近景相机——一旦目标偏移几毫米或被手爪遮挡，毫米级插接（如拔笔帽、切寿司）立即失败。

---

## 方法拆解

DiT-Block Policy 的核心诊断非常干脆：**扩散 Transformer 训不稳并非 Transformer 或 DDPM 本身的宿命，而是“解码器靠 Cross-Attention 动态检索观测条件”这条梯度路径在跨越 100 个噪声尺度的扩散目标下极度脆弱**。

### 1. 整体计算图与张量数据流（~115M 参数配置）

以双臂 ALOHA（$V$ 路相机图像 + 自然语言指令 $g$ + 14 维关节本体状态 $\mathbf{q} _ {t}$，预测大动作块 $H = 100$ 步；单臂 Franka 取 $H = 20$，$15\text{ Hz}$ 关节/笛卡尔增量控制）为例：

```text
多视角相机 I_t^(1)...I_t^(V) ──► 每路独立专属 ResNet-26 编码器 (保留密集空间特征 token, 绝不跨视角共享权重!)
                                      ▲
自然语言目标 g ──► 预训练 DistilBERT ──┴──► FiLM 仿射注入各 ResNet 层 (让语言从底层决定“去画面哪里找目标”)
                                      │
本体关节状态 q_t: [B, D_q] ──► 逐维观测随机丢弃 (Per-dim Observation Dropout, 斩断本体状态自回归捷径)
                                      │
                                      ▼ 拼接多模态词元 + 可学习位置编码
                     Octo 风格 Block Attention 编码器 ──► 上下文记忆序列 E = [e^(1)...e^(L)]: [B, L, d]
                                                               │
                                   沿序列维全局均值池化 + 扩散步正弦嵌入 ψ(k): c = (1/L)∑ e^(j) + ψ(k): [B, d]
                                                               │
带噪动作块 A_t^k: [B, H=100, D_a] + 位置编码 ──► 线性投影 Y^(0): [B, 100, d]
  │
  ▼ 堆叠 N 层 adaLN-Zero DiT 解码块 (全程无 Cross-Attention! 条件 c 经零初始化 MLP 调制每层归一化与残差门控)
预测噪声 ε_θ(A_t^k, k, o_t, g): [B, 100, D_a]
  │
  ▼ 训练: K=100 步余弦调度 DDPM MSE 损失; 推理: 10 步确定性 DDIM 去噪 + 重叠块时序集成 (Temporal Ensembling)
平滑连续控制指令 a_t: [B, D_a]
```

### 2. 核心数学公式：adaLN-Zero 解码块与时序集成

**（1）条件 DDPM 训练目标**

给定观测 $\mathbf{o} _ {t}$、语言目标 $g$ 与长度为 $H$ 的干净专家动作块 $\mathbf{A} _ {t}^{0} \in \mathbb{R}^{H \times D _ {a}}$，按余弦噪声调度（$K = 100$）抽取时间步 $k$ 与高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 合成带噪动作块 $\mathbf{A} _ {t}^{k} = \sqrt{\bar{\alpha} _ {k}} \mathbf{A} _ {t}^{0} + \sqrt{1 - \bar{\alpha} _ {k}} \boldsymbol{\epsilon}$，最小化噪声预测均方误差：

$$\mathcal{L} _ {\text{DiT}}(\theta) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\mathbf{o} _ {t}, g, \mathbf{A} _ {t}^{0})} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\mathbf{A} _ {t}^{k}, k, \mathbf{o} _ {t}, g\right) \Big\Vert _ {2}^{2}$$

**（2）adaLN-Zero 条件调制与恒等跳连方程（借鉴 Peebles & Xie, DiT）**

设编码器输出的 $L$ 个多模态上下文词元为 $\mathbf{E} = [\mathbf{e}^{(1)}, \dots, \mathbf{e}^{(L)}] \in \mathbb{R}^{L \times d}$，先沿词元维求均值并与扩散时间步嵌入 $\psi(k) \in \mathbb{R}^{d}$ 相加，得到全局条件向量：

$$\mathbf{c} = \frac{1}{L} \sum _ {j=1}^{L} \mathbf{e}^{(j)} + \psi(k) \in \mathbb{R}^{d}$$

在第 $l$ 个 DiT 解码块内部，用一层**权重与偏置全部初始化为 $0$ 的线性投影**从 $\mathbf{c}$ 一次性回归出 6 组逐通道调制参数 $(\boldsymbol{\gamma} _ {1}, \boldsymbol{\beta} _ {1}, \boldsymbol{\alpha} _ {1}, \boldsymbol{\gamma} _ {2}, \boldsymbol{\beta} _ {2}, \boldsymbol{\alpha} _ {2}) = \mathbf{W} _ {\text{zero}} \sigma(\mathbf{c}) + \mathbf{b} _ {\text{zero}}$（每项维度均为 $\mathbb{R}^{d}$）。定义无可学习仿射参数的标准化层 $\text{LN}(\mathbf{Y}) = (\mathbf{Y} - \mu(\mathbf{Y})) / \sigma(\mathbf{Y})$，自适应层归一化调制与双残差子层更新写为：

$$\text{adaLN}(\mathbf{Y}, \boldsymbol{\gamma}, \boldsymbol{\beta}) = \big(\mathbf{1} + \boldsymbol{\gamma}\big) \odot \text{LN}(\mathbf{Y}) + \boldsymbol{\beta}$$

$$\mathbf{Y}' = \mathbf{Y} + \boldsymbol{\alpha} _ {1} \odot \text{SelfAttn}\big(\text{adaLN}(\mathbf{Y}, \boldsymbol{\gamma} _ {1}, \boldsymbol{\beta} _ {1})\big), \qquad \mathbf{Y}'' = \mathbf{Y}' + \boldsymbol{\alpha} _ {2} \odot \text{FFN}\big(\text{adaLN}(\mathbf{Y}', \boldsymbol{\gamma} _ {2}, \boldsymbol{\beta} _ {2})\big)$$

注意动作词元序列 $\mathbf{Y} \in \mathbb{R}^{H \times d}$ 在解码器中只做**动作块内部双向自注意力（Self-Attention）**，不再与编码器记忆 $\mathbf{E}$ 做交叉注意力。

**（3）大视野重叠块时序集成（Temporal Ensembling）**

推理期每步用 10 步 DDIM 预测未来 $H = 100$ 步完整轨迹，使得当前物理时刻 $t$ 同时被过去连续多次预测块 $\lbrace \hat{\mathbf{A}} _ {t-i}[i] \rbrace _ {i=0}^{m _ {\max}}$ 覆盖，按指数衰减权重 $w _ {i} = \exp(-m \cdot i)$ 加权融合下发：

$$\hat{\mathbf{a}} _ {t} = \frac{\sum _ {i} \exp(-m \cdot i)   \hat{\mathbf{A}} _ {t-i}[i]}{\sum _ {i} \exp(-m \cdot i)}$$

### 3. 最小手算算例：为什么零初始化门控让深层扩散梯度在第 0 步稳如磐石

对比 $N = 12$ 层解码器在训练第 0 步（随机初始化尚未学习）的前向与雅可比矩阵性质：
- **朴素 Cross-Attention 解码器**：每层注意力权重 $A _ {ij} = \text{softmax}(\mathbf{q} _ {i}^{\top}\mathbf{k} _ {j} / \sqrt{d})$ 在初始化时近似均匀随机噪声，同时混合随机初始化的 $\mathbf{W} _ {V}\mathbf{E}$。对于扩散步 $k=1$（几乎干净的动作 $\mathbf{A} _ {t}^{1} \approx \mathbf{A} _ {t}^{0} + 0.01\boldsymbol{\epsilon}$）与 $k=100$（纯白噪声 $\mathbf{A} _ {t}^{100} \approx \boldsymbol{\epsilon}$），两者的输入信噪比相差 $10^{4}$ 倍，穿过 12 层未校准的交叉注意力残差叠加后，激活方差逐层膨胀，反向梯度在 softmax 饱和区与多噪声尺度间剧烈冲突，直接导致真机收敛失败（`0%`）。
- **adaLN-Zero 解码器**：在训练第 0 步，由于 $\mathbf{W} _ {\text{zero}} = \mathbf{0}, \mathbf{b} _ {\text{zero}} = \mathbf{0}$，必有 $\boldsymbol{\gamma} _ {1} = \boldsymbol{\beta} _ {1} = \boldsymbol{\alpha} _ {1} = \boldsymbol{\gamma} _ {2} = \boldsymbol{\beta} _ {2} = \boldsymbol{\alpha} _ {2} = \mathbf{0}$。代入上式逐项验算：
  1. $\text{adaLN}(\mathbf{Y}, \mathbf{0}, \mathbf{0}) = (\mathbf{1} + \mathbf{0}) \odot \text{LN}(\mathbf{Y}) + \mathbf{0} = \text{LN}(\mathbf{Y})$；
  2. $\mathbf{Y}' = \mathbf{Y} + \mathbf{0} \odot \text{SelfAttn}(\text{LN}(\mathbf{Y})) = \mathbf{Y}$；
  3. $\mathbf{Y}'' = \mathbf{Y}' + \mathbf{0} \odot \text{FFN}(\text{LN}(\mathbf{Y}')) = \mathbf{Y}$！
- **结论**：无论堆叠 $N = 6$ 层还是 $N = 24$ 层，第 0 步整座解码器严格退化为**精确恒等映射 $\mathbf{Y}^{(N)} = \mathbf{Y}^{(0)}$**，跨层雅可比矩阵 $\frac{\partial \mathbf{Y}^{(N)}}{\partial \mathbf{Y}^{(0)}} = \mathbf{I}$（条件数恒等于 $1$）！同时对门控系数 $\boldsymbol{\alpha} _ {1}$ 的一阶偏导 $\frac{\partial \mathbf{Y}'}{\partial \boldsymbol{\alpha} _ {1}} = \text{SelfAttn}(\text{LN}(\mathbf{Y})) \neq \mathbf{0}$ 保持非零畅通，网络得以从最平稳的恒等起点按需逐层“拧开”条件调制旋钮——单这一项零初始化在真机消融中就白捡了 **+12% 至 +20%** 的成功率。

---

## 关键实验与消融

论文同步构建了双臂开放场景数据集 **BiPlay**（Table I：包含 **7,023 个语言标注片段、总时长 9.7 小时、覆盖 326 个独立场景与 200+ 类双臂交互任务**），并在双臂 ALOHA、单臂 DROID Franka FR3 及 Robomimic 仿真基准上完成了严格消融。

### 1. 双臂 ALOHA 真机长程灵巧操作对比（核对自原文 Table II）

三个评测任务均采集 100+ 条专属示教，其中 **Sushi Cut** 是长达 **1500+ 控制步（约 2 分钟）** 的超高难序列任务（把寿司卷摆上砧板 $\to$ 单手拿刀 $\to$ 双手交接稳固握刀 $\to$ 连续毫米级切下四段寿司）：

| 策略架构 | Pick Place (含 / 无 BiPlay) | Pen Uncap (含 / 无 BiPlay) | Sushi Cut (含 / 无 BiPlay) | **ALOHA 总平均 (含 BiPlay)** | **ALOHA 总平均 (无 BiPlay)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DP Transformer（朴素交叉注意力）** | 0% / 0% | 0% / 0% | 0% / 0% | 0% ± 0% | 0% ± 0% |
| **[ACT](/papers/act-aloha/)** | — | — | — | 33% ± 8% | 37% ± 8% |
| **[Diffusion Policy](/papers/diffusion-policy/)（1D U-Net）** | — | — | — | 42% ± 9% | 30% ± 9% |
| **DiT-Block Policy（本文）** | **50%** / **37.5%** | **100%** / **90%** | **29%** / **13%** | **60% ± 9%** | **51% ± 9%** |

关键结论：
- **架构决定生死**：同样是扩散 Transformer，朴素交叉注意力真机全崩为 `0%`，换成 DiT-Block 后直接跃升至 **`60%`**；
- **真正的数据规模扩展性（Scaling）**：混入 BiPlay 杂耍数据协同训练后，非生成式的 ACT 因多峰数据干扰反而从 `37%` 倒退至 `33%`，而 DiT-Block Policy 稳步上涨 **+9 个百分点**（其中高难 *Sushi Cut* 翻倍从 `13%` 涨至 **`29%`**，比最强基线高出近 20 个百分点）。

### 2. 条件注入块与视觉分词器消融（核对自原文 Table III & Table IV）

| 消融组 | 变体配置 | 参数量 / DDIM 步数 | Pick Place | Pen Uncap | 核心诊断结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **解码块设计**（Table III） | **adaLN-Zero（本文完整版）** | 115M / **10 步** | **50% ± 12%** | **100% ± 0%** | 10 步极速采样即满血稳定收敛 |
| | 去掉零初始化（adaLN w/o Zero） | 115M / 10 步 | 38% ± 11% | 80% ± 13% | 初期随机调制扰动损失 12%–20% 性能 |
| | 标准 Cross-Attention | ~115M / 10 步 | 0% | 0% | 少步采样彻底发散崩溃 |
| | 标准 Cross-Attention（慢采样） | ~115M / **100 步** | 38% ± 15% | 70% ± 11% | 推理慢 10 倍仍显著落后 adaLN-Zero |
| | In-Context 拼接自注意力 | ~115M / 100 步 | 0% | 0% | 条件与带噪动作序列直接混拼无法收敛 |
| **视觉分词器**（Table IV） | **每路独立 ResNet-26（本文）** | **115M** / 10 步 | **50% ± 12%** | **100% ± 0%** | CNN 局部平移等变归纳偏置在小样本下不可替代 |
| | 纯 ViT 卷积 Patch Stem | 85M / 10 步 | 0% | 0% | 几百条机器人示教完全喂不饱无先验 ViT 分词 |
| | 扩容补偿纯 ViT Stem | **150M** / 10 步 | 13% ± 8% | 20% ± 13% | **盲目堆大 Transformer 参数补不回丢失的 CNN 空间先验** |

跨机体迁移方面，在单臂 **DROID Franka FR3**（单外部相机存在局部遮挡、笛卡尔速度空间控制，执行 *Toasting* 烤面包与 *Wiping* 擦桌任务）上，同一套超参的 DiT-Block Policy 平均领先 ACT **+20%**、领先 DP U-Net **+35%**；在 Robomimic 四项仿真任务上零专属调参取得 **88.5%** 平均成功率（Lift `100%`、Can `98%`、Square `84%`、Tool Hang `72%`）。

---

## 失效边界与工程代价

1. **全局词元均值池化（`tokenmean`）导致细粒度空间特征压缩瓶颈**：在进入 adaLN-Zero 前，模型将编码器输出的全部多视角空间词元取了全局平均 $\frac{1}{L}\sum \mathbf{e}^{(j)}$ 压成单一一维向量 $\mathbf{c}$。在桌面仅有两三个目标物时 FiLM 语言预筛选足以应付，但面对高密度杂物堆叠且需同时追踪多个局部接触点的复杂场景，单向量瓶颈会丢失精细空间拓扑（这也是后续 RDT-1B 与 [$\pi _ {0}$](/papers/pi0/) 改用分层/共享自注意力 KV Cache 的原因）。
2. **时序集成（Temporal Ensembling）与对称多峰采样的潜在冲突**：论文在拔笔帽、插接等近似单峰的精密子阶段上启用 $H = 100$ 重叠块指数加权平均取得了极佳平滑度；但正如 [Ch13 导读](../guide/ch13-diffusion-policy.md) 所揭示，若任务存在左右对称等概率绕障分支，直接对相邻周期独立去噪出的不同模态轨迹求加权平均会产生跨模态折中风险。
3. **超长程累积误差与单任务百条示教门槛**：即便有 BiPlay 预混训练，2 分钟毫米级双臂切寿司（*Sushi Cut*）成功率仍停留在 **29%**（任意一刀切偏或交接打滑即连锁失败）；同时每个下游任务仍需 100+ 条真机演示与 250K 步迭代训练，推理端 10 步串行 DDIM 也尚未突破单步毫秒级极限。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇补齐了 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md) 从单任务小卷积网络迈向大规模基础模型最关键的**骨干架构桥梁**。
- **技术演进坐标**：
  - **直接填坑**：彻底修复了 [Diffusion Policy](/papers/diffusion-policy/) 遗留的“Transformer 去噪版真机难训”顽疾，同时引入 [ACT-ALOHA](/papers/act-aloha/) 的大动作块（$H = 100$）与 [Octo](/papers/octo/) 的多模态分块编码器；
  - **与大规模扩散/流匹配 VLA 的关系**：同期 ALOHA Unleashed 靠 2.6 万条海量轨迹硬训交叉注意力扩散，而 DiT-Block Policy 证明选对 adaLN-Zero 调制归纳偏置能省下数倍数据与调参成本；这套“动作解码块用自适应归一化注入流时间步、保护视觉语义特征”的配方直接启发了 [RDT-1B](/papers/rdt-1b/)、[CogACT](/papers/cogact/) 与 [$\pi _ {0}$](/papers/pi0/) 动作专家结构。

### 原文与开源链接

- **arXiv**：[2410.10088](https://arxiv.org/abs/2410.10088)（ICRA 2025）
- **项目主页与代码**：[dit-policy.github.io](https://dit-policy.github.io) · [github.com/SudeepDasari/dit-policy](https://github.com/SudeepDasari/dit-policy)

```bibtex
@inproceedings{dasari2025ingredients,
  title     = {The Ingredients for Robotic Diffusion Transformers},
  author    = {Dasari, Sudeep and Mees, Oier and Zhao, Sebastian and Srirama, Mohan Kumar and Levine, Sergey},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025}
}
```
