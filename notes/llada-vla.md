---
title: "LLaDA-VLA: Vision Language Diffusion Action Models"
slug: llada-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2509.06932"
venue: arXiv
year: 2025
era: frontier
num: 165
generated_at: 2026-07-14
---

# LLaDA-VLA：基于掩码扩散视觉语言底座的并行迭代动作生成

## 一句话总结（TL;DR）

中国科学技术大学与 Dexmal 团队（Wen 等人，arXiv:2509.06932，2025 年 9 月）针对传统自回归 VLA（如 [OpenVLA](/papers/openvla/)）必须按“从左到右”因果顺序逐个生成动作词元、前缀误差不可逆且无法建模同一时刻多自由度双向耦合的痛点，首次基于预训练**掩码扩散视觉语言模型（d-VLM，具体为 LLaDA-V + SigLIP-2）**构建了 **LLaDA-VLA**：
1. **局部特殊词元分类（Localized Special-Token Classification, LSC）**：砍掉原扩散语言模型在十余万全量文本词表上的冗余分类头，仅在离散动作特殊词元子词表 $\mathcal{V} _ a$ 上切片计算掩码交叉熵，大幅消除向机器人控制域微调时的梯度稀释。
2. **分层动作结构化解码（Hierarchical Action-Structured Decoding, HAD）**：推理期从全 `[MASK]` 动作块出发，经 $10$ 轮“并行预测—置信度筛选—低置信重掩码”迭代去噪，先汇总动作步级（Action-level）置信度锁定高确定性时间步，再按词元级（Token-level）置信度细分保留各自由度，在 [SimplerEnv](/papers/simpler-env/) 取得 **$55.5\\%$** 平均成功率（OpenVLA 仅 $4.2\\%$）、在 [CALVIN](/papers/calvin/) 取得 **$4.01$** 平均连续完成长度，并在真实 WidowX 分布外（OOD）测试中以 **$40\\%$** 平均成功率大幅领先 [$\pi_0$](/papers/pi0/) 达 **$+25$ 个百分点**。

---

## 场景与核心痛点

将预训练视觉语言大模型改造成机器人策略时，主流架构长期陷在“单向自回归”与“外挂连续扩散头”的两难抉择中：

1. **自回归因果掩码违背多自由度动作的双向时空耦合**：机械臂一段 $K$ 步动作块（每步含末端平移 $\Delta x, \Delta y, \Delta z$、旋转 $\Delta r, \Delta p, \Delta y$ 与夹爪开合 $g$ 共 $D = 7$ 个自由度）并不是左到右的英文句子——同一控制步的平移与旋转必须同步协调，未来第 $K$ 步的目标接触姿态也反过来约束第 $1$ 步的起手轨迹。自回归解码强行施加单向因果掩码（$a _ 1 \to a _ 2 \to \dots \to a _ {KD}$），既让前面词元看不见后续轨迹锚点，又使首步微小的采样偏差永久锁死、无法回撤重修。
2. **外挂连续扩散专家割裂了统一词元接口**：像 [CogACT](/papers/cogact/) 或 [$\pi_0$](/papers/pi0/) 那样在 VLM 旁额外拼一个随机初始化的连续扩散/流匹配网络，虽然拿回了双向去噪能力，但打断了离散词元的端到端交叉熵统一接口，需要更大规模机器人轨迹从头对齐外挂头。
3. **直接套用原生掩码扩散语言模型（d-LLM / d-VLM）遭遇全词表分布坍缩**：以 `LLaDA` / `LLaDA-V` 为代表的掩码扩散多模态模型天生具备**全序列双向注意力 + 多步重掩码纠错**能力，但如果直接在其 $12$ 万余个文本词元的全量词表 $\mathcal{V}$ 上做机器人微调（往往仅训 $3$ 个 epoch），Softmax 分母中超过 $99.8\\%$ 的无关文本词元会严重稀释有限示范轨迹的监督梯度；同时常规无结构随机重掩码会把同一步内的 $7$ 个关节维度拆得支离破碎，引发轨迹高频抖动。

---

## 方法拆解

LLaDA-VLA 直接继承开源掩码扩散视觉语言底座 **LLaDA-V**（视觉编码采用 `SigLIP-2`），在不外接任何异构连续网络的纯离散词元框架内，通过 **LSC 局部词表掩码训练** 与 **HAD 双层置信度重掩码解码** 完成从全掩码到平滑动作块的并行生成：

```text
【多模态条件前缀 (推理全程固定不掩码)】
  RGB 图像帧 I_t ──► SigLIP-2 视觉编码 + MLP 投影 ──► 视觉词元序列 V_t
  自然语言指令 l ──► 文本分词嵌入 ──────────────────► 语言词元序列 L_t

【双向掩码扩散主干：LLaDA-V (无单向因果锁，全局双向 Self-Attention)】
  输入拼接序列: [ V_t | L_t | 动作块词元序列 X^(s) ∈ {V_a ∪ [MASK]}^{K × 7} ] (如 K=5, D=7 ──► 35 个动作位)
          │
          ├─► 训练期 [1. LSC 局部特殊词元分类]:
          │     采样掩码率 m ~ U(0, 1)，随机将动作块子集替换为 [MASK]
          │     仅截取动作子词表 V_a (|V_a| = V_a 桶) 的输出 Logits 做局部 Softmax 交叉熵!
          │
          └─► 推理期 [2. HAD 分层动作结构化解码 (共 S=10 轮迭代，从全 [MASK] X^(0) 起步)]:
                第 s 轮双向并行预测所有 [MASK] 位的局部动作分布 p_θ(· | V_t, L_t, X^(s))
                ──► 先算每步动作级平均置信度 C_k = (1/7) ∑_{d=1}^7 c_{k,d}，优先选中高把握时间步 k
                ──► 再在步内按词元级置信度 c_{k,d} 锁定最确信自由度，其余低把握位置重设为 [MASK] 进入第 s+1 轮!
                ──► S=10 轮全部揭晓 ──► 反量化还原连续控制块 Â_{t:t+K} ∈ R^{K × 7}
```

### 1. 动作块特殊词元化与局部特殊词元分类（LSC）

设机器人在时刻 $t$ 需预测未来 $K$ 个连续控制步的动作块 $\mathbf{A} _ t = [\mathbf{a} _ t, \mathbf{a} _ {t+1}, \dots, \mathbf{a} _ {t+K-1}] \in \mathbb{R}^{K \times D}$，其中单步动作维度 $D = 7$（3 维末端位置、3 维欧拉旋转角、1 维夹爪开度）。将每个连续标量按分位数离散化为 $V _ a$ 个箱（bin），映射为词表中专设的动作特殊词元集合 $\mathcal{V} _ a \subset \mathcal{V}$（满足 $\lvert \mathcal{V} _ a \rvert = V _ a \ll \lvert \mathcal{V} \rvert$），从而把动作块展平为长度为 $N = K \cdot D$ 的离散词元序列 $\mathbf{x} ^ 0 = (x _ {1,1}^0, \dots, x _ {K,D}^0) \in \mathcal{V} _ a^N$。

在训练前向加噪过程中，连续采样掩码时间/比例 $m \sim \mathcal{U}(0, 1)$，仅对动作段 $\mathbf{x} ^ 0$ 中的每个位置以概率 $m$ 独立替换为吸收态掩码符号 `[MASK]`（视觉与文本前缀 $\mathbf{c} = (V _ t, L _ t)$ 始终保持完整可见），得到部分掩码序列 $\mathbf{x} ^ m$。

为彻底消除十万级文本词表对动作微调的干扰，**LSC（Localized Special-Token Classification）** 在最后一层线性分类头输出全词表向量 $\mathbf{z} _ {k,d} \in \mathbb{R}^{\lvert \mathcal{V} \rvert}$ 后，**仅切片提取属于动作子词表 $\mathcal{V} _ a$ 的那 $V _ a$ 个通道**计算局部归一化概率：

$$p _ {\theta}\big(y \mid \mathbf{c}, \mathbf{x} ^ {m}\big) _ {k,d} = \frac{\exp\big(z _ {k,d}[y]\big)}{\sum _ {v \in \mathcal{V} _ a} \exp\big(z _ {k,d}[v]\big)}, \qquad \forall y \in \mathcal{V} _ a$$

对应的掩码扩散训练目标仅在被置为 `[MASK]` 的动作索引集合 $\mathcal{M}(\mathbf{x} ^ m) = \lbrace (k, d) \mid x _ {k,d}^m = \texttt{[MASK]} \rbrace$ 上计算加权交叉熵损失（带 $1/m$ 连续时间 ELBO 权重）：

$$\mathcal{L} _ {\text{LSC}}(\theta) = \mathbb{E} _ {m \sim \mathcal{U}(0,1),\, \mathbf{x} ^ m \sim q(\cdot \mid \mathbf{x} ^ 0, m)} \left[ -\frac{1}{m \cdot K D} \sum _ {(k,d) \in \mathcal{M}(\mathbf{x} ^ m)} \log p _ {\theta}\big(x _ {k,d}^{0} \mid \mathbf{c}, \mathbf{x} ^ {m}\big) _ {k,d} \right]$$

这一步保证了反向传播中 $100\\%$ 的概率质量梯度都集中在有效控制桶之间的相对精细排序上，使模型在下游仅需 **3 个 epoch** 微调即可快速收敛。

### 2. 分层动作结构化解码（HAD：Action-Level + Token-Level 双级揭示）

若推理期直接沿用文本扩散模型的全局平坦 Top-$k$ 重掩码（把 $K \times 7$ 个位置完全打散按单点置信度挑前几名保留），很容易出现“第 $1$ 步只揭晓了 $\Delta z$，第 $4$ 步只揭晓了 $\Delta x$，没有任何一个时间步形成完整空间锚点”的碎片化伪影。

为此，**HAD（Hierarchical Action-Structured Decoding）** 显式利用动作块的 `(时间步 k, 自由度 d)` 二维物理拓扑，在总共 $S$ 轮迭代（原文默认 $S = 10$ 轮；对于 $K = 5$ 的块，平均每个动作步分配 $S / K = 2$ 轮细化）中执行由粗到细的双层筛选：
1. **并行初猜与词元置信度提取**：在第 $s \in \lbrace 1, \dots, S \rbrace$ 轮，对当前仍处于 `[MASK]` 的位置取贪心或采样预测 $\hat{x} _ {k,d} = \arg\max _ {v \in \mathcal{V} _ a} p _ \theta(v \mid \mathbf{c}, \mathbf{x} ^ {(s-1)}) _ {k,d}$，并记录其词元级置信度 $c _ {k,d} = p _ \theta(\hat{x} _ {k,d} \mid \mathbf{c}, \mathbf{x} ^ {(s-1)}) _ {k,d}$。
2. **第一层（动作步级门控）**：对每个尚未完全锁定的时间步 $k \in \lbrace 1, \dots, K \rbrace$，聚合该步内部 $D = 7$ 个自由度的整体把握度，计算**动作级置信度（Action-Level Confidence）**：

$$C _ {k} = \frac{1}{D} \sum _ {d=1}^{D} c _ {k,d}$$

优先挑出 $C _ k$ 最高的候选时间步（例如夹爪刚起步接近目标或末端悬停闭合这类几何约束最明确的关键帧），先为整段轨迹立下可靠的“时空路标”。
3. **第二层（步内自由度细化与重掩码）**：在被选中的高置信时间步内部，再按词元级置信度 $c _ {k,d}$ 从高到低排序——例如第一小轮先锁定把握最大的平移与夹爪状态（如 $4$ 个自由度），将把握偏低的精细姿态角（剩余 $3$ 个自由度）及未选中时间步重新打回 `[MASK]`；下一轮双向注意力即可借助刚锁定的空间平移锚点，高精度推算出与之匹配的腕部旋转角！

### 3. 最小数值算例（LSC 词表降维收益与 $K=5, S=10$ 双层解码推演）

用原文真机配置参数走一遍具体数字账本：
- **LSC 分类头梯度信噪比对比**：设基础扩散语言模型全词表 $\lvert \mathcal{V} \rvert = 126,464$，动作离散桶数 $V _ a = 256$。初始化微调初期若对全词表做均匀近似 Softmax，正确动作桶仅分得 $1 / 126464 \approx 7.9 \times 10^{-6}$ 的概率质量，初始交叉熵高达 $\ln(126464) \approx \mathbf{11.75\text{ nats}}$（其中绝大部分梯度耗费在压制十几万个无关英文单词上）；改用 LSC 局部切片后，初始分类熵降至 $\ln(256) = \mathbf{5.55\text{ nats}}$，无效词表干扰项被 $100\\%$ 物理切除。
- **HAD 解码单步走查（取 $K = 5$ 步动作块，$D = 7$，总长 $N = 35$ 个词元，总迭代 $S = 10$ 轮，每轮净锁定约 $35 / 10 = 3.5$ 个词元，即每个动作步用 $2$ 轮锁定 $4 + 3 = 7$ 个维度）**：
  - $s = 0$ 时初始化 $35$ 个全 `[MASK]`。第 $1$ 轮双向预测后，假设 $5$ 个时间步的平均动作置信度分别为 $C _ 1 = \mathbf{0.84}$，$C _ 2 = 0.61$，$C _ 3 = 0.55$，$C _ 4 = 0.58$，$C _ 5 = 0.72$。
  - **第一层先选最高置信步 $k = 1$**（$C _ 1 = 0.84$）。查看 $k = 1$ 内部 $7$ 个自由度的词元置信度：$c _ {1,\Delta x} = 0.95, c _ {1,\Delta y} = 0.93, c _ {1,\Delta z} = 0.91, c _ {1,g} = 0.97$，而三个欧拉角仅为 $0.72, 0.70, 0.70$。
  - **第二层先永久锁定前 $4$ 个高把握维度**（`[x=142, y=128, z=110, MASK, MASK, MASK, g=255]`），其余 $31$ 个位置全部重掩码进入第 $2$ 轮。
  - 第 $2$ 轮前向时，模型在双向注意力中**已经看见了第 $1$ 步确定的三维位移与夹爪闭合指令**，原本模糊的三个欧拉角置信度跃升至 $>0.92$ 并顺势锁定，完整闭合第 $1$ 步动作；随后第 $3\sim 10$ 轮依次攻克次高把握的 $k = 5$（终点锚点）与中间过渡步 $k = 2, 4, 3$——**全程无需按时间先后死板排队，先把两端关键帧钉死再双向插值补齐中间轨迹**！

---

## 关键实验与消融

LLaDA-VLA 在短程视觉匹配基准 [SimplerEnv](/papers/simpler-env/)、五步连续长程语言操作基准 [CALVIN](/papers/calvin/)（`ABC→D` 零样本环境迁移协议）以及真实 **WidowX** 机械臂（分布内 In-Domain 与分布外 OOD，每项任务 10 次真机试验）上进行了系统验证。

### 1. 仿真与真机核心基准横向对比（原文 Tables 1–4）

| 评测平台与任务集 | 核心评价指标 | 自回归 / 连续流匹配代表基线 | **LLaDA-VLA（本文）** | 核心突破解读 |
| --- | --- | --- | :---: | --- |
| **[SimplerEnv](/papers/simpler-env/)** | 多任务平均成功率 (%) | [OpenVLA](/papers/openvla/) (7B AR): $4.2\\%$ | **$55.5\\%$** | 在仅 3-epoch 适配下，较自回归 OpenVLA 跨越式提升 **$+51.3$ 个百分点**（Table 1） |
| **[CALVIN](/papers/calvin/) (`ABC→D`)** | 连续完成 $1 / 2 / 3 / 4 / 5$ 子任务 (%) | 主流 AR / 扩散策略基线显著衰减 | **$95.6 / 87.8 / 79.5 / 73.9 / 64.5$** | **平均连续完成长度 Avg. Len 达 $4.01$**（第 5 步仍守住 $64.5\\%$，Table 2） |
| **真机 WidowX (In-Domain)** | 4 项桌面操作平均成功率 (%) | 同设置对比基线 | **$58.0\\%$** | 真机动作块 $K=5$、$S=10$ 步扩散稳定闭环（Table 3） |
| **真机 WidowX (OOD 泛化)** | 未见干扰/对象变化平均成功率 (%) | [$\pi_0$](/papers/pi0/) (3.3B Flow): $15.0\\%$ | **$40.0\\%$** | **较连续流匹配基座 $\pi_0$ 平均高出 $+25.0$ 个百分点**（Table 4） |

### 2. LSC 与 HAD 核心组件消融启示

原文消融实验表明：**去掉 LSC（退回全词表分类）**会导致有限轮次微调下动作词元概率收敛缓慢、成功率大幅滑坡；**去掉 HAD（退回无结构平坦随机/单层重掩码）**会破坏同一时间步内平移与旋转自由度的几何协同，尤其在 [CALVIN](/papers/calvin/) 第 $3\sim 5$ 步连续长程操作中引发累积姿态偏移。

---

## 失效边界与工程代价

1. **多轮全主干前向带来的实时推理延迟硬约束**：注意它与外挂轻量动作专家（如 [SmolVLA](/papers/smolvla/) 或 [Qwen-VLA](/papers/qwen-vla/) 主干只跑 1 次、小专家跑 10 次）的本质成本差异——LLaDA-VLA 将动作词元直接放在主扩散 VLM 序列内部，且掩码扩散主干采用**全局双向注意力（无法像自回归前缀那样无损固定单向 KV Cache）**，因此 $S = 10$ 轮去噪意味着数十亿参数的 d-VLM 主干在每个动作块周期内需重复前向计算，对高频（$>20\text{ Hz}$）伺服控制构成明显算力与延迟压力。
2. **离散分箱量化精度天花板**：动作最终仍受限于 $V _ a$ 个离散桶的量化步长；在亚毫米级插销装配或柔顺接触力控制中，离散词元的台阶效应不及连续流匹配精细。
3. **真机统计样本量与底座生态绑定**：真机实验每项任务为 $10$ 次试验（统计方差较宽）；且当前方法深度绑定 `LLaDA-V` 这一特定掩码扩散多模态底座，而在开源社区中成熟的 d-VLM 基座数量远少于主流自回归 VLM（如 Qwen-VL / InternVL）。

---

## 技术谱系与导读关联

- **教程主线锚点**：紧扣 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（离散动作词元化范式演进）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（从连续高斯去噪走向离散掩码吸收态扩散）与 [Ch17: Sim-to-Real](../guide/ch17-sim-to-real.md)（SimplerEnv 与 WidowX 真机迁移对齐）。
- **“摆脱从左到右自回归瓶颈”三条前沿分支对比**：
  - [$\pi_0$](/papers/pi0/) / [CogACT](/papers/cogact/)：保留自回归 VLM 主干，**外挂独立连续流匹配/扩散动作头**；
  - [Discrete Diffusion VLA](/papers/discrete-diffusion-vla/)：直接把**标准自回归 VLM（OpenVLA/Prismatic-7B）改造为动作段双向注意力**做离散掩码扩散与二次重掩码纠错；
  - **LLaDA-VLA（本文）**：直接以**原生预训练掩码扩散视觉语言模型（LLaDA-V）**为起点，通过 LSC 局部子词表切片与 HAD“先选动作步、再选自由度”双层结构化解码，打通了 d-VLM 到机器人控制的原生迁移路径。

---

## 原文信息

- **arXiv 原文**：[https://arxiv.org/abs/2509.06932](https://arxiv.org/abs/2509.06932)
- **PDF 链接**：[https://arxiv.org/pdf/2509.06932](https://arxiv.org/pdf/2509.06932)

```bibtex
@article{wen2025lladavla,
  title   = {LLaDA-VLA: Vision Language Diffusion Action Models},
  author  = {Yuqing Wen and Hebei Li and Kefan Gu and Yucheng Zhao and Tiancai Wang and Xiaoyan Sun},
  journal = {arXiv preprint arXiv:2509.06932},
  year    = {2025},
  url     = {https://arxiv.org/abs/2509.06932}
}
```
