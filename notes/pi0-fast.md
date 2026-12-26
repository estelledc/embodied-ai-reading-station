---
title: 'FAST: Efficient Action Tokenization for VLA'
slug: pi0-fast
topic: diffusion-policy
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2501.09747'
venue: RSS
year: 2025
era: frontier
num: 46
generated_at: 2026-07-01T00:00:00.000Z
---

# FAST (π0-FAST)：基于离散余弦变换与 BPE 频域压缩的高频自回归动作分词器

## 核心贡献（TL;DR）

**FAST（Frequency-space Action Sequence Tokenization）**（Pertsch et al., Physical Intelligence, RSS 2025, `arXiv:2501.09747`）找出了纯自回归视觉-语言-动作模型（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）在高频灵巧操作上全线溃败的真正病根——逐时刻逐维分桶（Naive Binning）在 $50\text{ Hz}$ 采样下产生极长且高度重复的词元序列，使自回归交叉熵退化为“无脑复读上一帧”的平凡捷径。FAST 借鉴信号压缩原理，通过 **分位数归一化 → 逐维一维离散余弦变换（DCT） → 缩放取整量化（$\gamma = 10$） → 低频优先展平 → 字节对编码（BPE，$|\mathcal{V}| = 1024$）** 五步确定性可逆流水线，将双臂 $50\text{ Hz}$ 叠衣服的每秒 700 个原始动作词元无损结构化压缩至 **53 个词元（压缩率 $13.2\times$）**。作者进一步在 100 万条跨机体真机轨迹上预训练出开箱即用的通用分词器 **FAST+**；将其接入 3B VLM 构建的纯自回归 **$\pi _ {0}$-FAST** 在 1 万小时机器人数据上不仅首次在高频灵巧操作上追平连续流匹配版 [$\pi _ {0}$](/papers/pi0/)，还将**大规模预训练速度提升了最高 5 倍**。

---

## 场景与核心痛点

端到端通用机器人大模型（VLA）长期分裂为两大动作生成阵营：**连续扩散/流匹配派**（如 [$\pi _ {0}$](/papers/pi0/)、[RDT-1B](/papers/rdt-1b/)）与**离散自回归词元派**（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）。自回归派能 100% 复用大语言模型单次前向交叉熵训练生态且天然支持图文动作交错推理，但一碰到 **$20\text{--}50\text{ Hz}$ 高频采集的双臂灵巧任务（如叠柔软 T 恤、收拾凌乱餐桌）** 就彻底瘫痪（任务进度接近 **`0%`**）。论文通过严密的信息论诊断指出，罪魁祸首不是自回归 Transformer 本身，而是沿用了多年的**逐维逐时刻 256 桶均匀离散化（Per-Dimension Per-Timestep Binning）**：

1. **序列长度随控制频率线性爆炸**：以双臂 ALOHA（$D _ {a} = 14$ 自由度）执行 $50\text{ Hz}$ 控制为例，预测 1 秒钟动作块（$H = 50$ 步）按传统逐维分格需吐出 $H \times D _ {a} = 50 \times 14 = \mathbf{700}$ 个离散词元！若采样率升至 $100\text{ Hz}$ 则高达 1400 个词元，直接拖垮注意力窗口与推理预算。
2. **相邻帧高度自相关诱发“自回归复读捷径坍缩”（Copy-Shortcut Collapse）**：物理机械臂具有惯性，在 $\Delta t = 20\text{ ms}$（$50\text{ Hz}$）的极短间隔内，平滑关节轨迹的变化量往往小于 1 个量化桶刻度，即 $a _ {t+1, d} = a _ {t, d}$ 恒成立的概率极高。在 Teacher-Forcing 下一个词元预测（Next-Token Prediction）训练中，给定真实前缀 $a _ {1:t}$，模型只需学会**“原样照抄上一时刻同维度的桶编号”**就能把训练交叉熵损失刷到接近零——视觉图像与语言指令的条件互信息被彻底边缘化，一旦上真机闭环自回归滚动，机械臂便僵在原地不动或无限匀速漂移。

---

## 方法拆解

FAST 不引入任何需要梯度训练的脆弱神经网络自编码器（如 VQ-VAE），而是用纯解析信号变换加统计无损字典压缩，一步消除时间维冗余。整个分词器仅含**两个超参数**（缩放系数 $\gamma = 10$ 与 BPE 词表大小 $|\mathcal{V}| = 1024$），且在所有数据集上固定不变。

### 1. FAST 编码与解码双向可逆张量流水线

以双臂 ALOHA 1 秒动作块 $\mathbf{A} \in \mathbb{R}^{H \times D _ {a}}$（$H = 50, D _ {a} = 14$）为例：

```text
【FAST 动作分词编码（Continuous Chunk → Compact Discrete Tokens）】
原始连续动作块 A: [H=50, D_a=14] (共 700 个浮点数)
  │  ① 分位数归一化: 按各维 1% 与 99% 分位数线性映射并截断至 [-1, 1]
  ▼
归一化动作块 Ã: [50, 14]
  │  ② 逐自由度独立 1D 离散余弦变换 (DCT-II): 沿时间轴 H=50 转换至频域 (能量高度集中在前几个低频波!)
  ▼
连续频域系数矩阵 C: [50, 14] (低频行 k=0..3 幅值显著，高频行 k>=10 几乎全接近 0.00)
  │  ③ 缩放与四舍五入取整量化: Ĉ_{k,d} = round(γ · C_{k,d}), 固定取 γ = 10
  ▼
稀疏整数频域矩阵 Ĉ ∈ Z^{50 × 14} (所有 |C_{k,d}| < 0.05 的高频微扰全部坍缩为精确整数 0!)
  │  ④ 低频优先按行展平 (Column/Frequency-First Flattening): 先排所有关节的 k=0 直流项，再排 k=1...最后排高频 0
  ▼
一维稀疏整数串 s ∈ Z^{700} (头部是紧凑全局轨迹形状，尾部是成百上千个连续排列的 0, 0, 0, ...)
  │  ⑤ BPE 字节对无损压缩 (词表 |V| = 1024): 将高频共现系数对与长串连续零合并为单词元 ID
  ▼
高信息密度动作词元串 w = [w_1, ..., w_L]: L ≈ 53 个 token! (压缩 13.2 倍，直接映射进 PaliGemma 词表自回归训练)

【FAST 逆向解码（Autoregressive Tokens → Continuous Motor Trajectory）】
VLM 吐出 ~53 个词元 w ─BPE 展开─► 700 整数串 ─重排 [50,14] 并除以 γ=10─► 逆变换 IDCT-II ─反归一化─► Â: [50, 14]
```

### 2. 核心数学公式：DCT 频域能量集中、量化稀疏化与低频优先重排

**（1）抗离群值分位数归一化**

为确保不同物理量纲（弧度制关节角、米制末端位移、归一化夹爪开度）在统一缩放因子 $\gamma$ 下拥有相同的量化分辨率，利用训练集第 $d$ 维的 $1\\%$ 与 $99\\%$ 经验分位数 $(q _ {0.01, d}, q _ {0.99, d})$ 将输入动作映射至 $[-1, 1]$：

$$\tilde{A} _ {t, d} = \text{clip}\left( 2 \cdot \frac{A _ {t, d} - q _ {0.01, d}}{q _ {0.99, d} - q _ {0.01, d}} - 1,   -1,   1 \right)$$

**（2）逐维正交离散余弦变换（DCT-II）与取整量化**

对每个动作维度 $d \in \lbrace 1, \dots, D _ {a} \rbrace$ 的长度为 $H$ 的时间序列独立施加一维正交 **DCT-II** 变换，计算第 $k \in \lbrace 0, 1, \dots, H - 1 \rbrace$ 阶频率系数 $C _ {k, d}$（与傅里叶变换 DFT 相比，实数余弦基无周期首尾跳变伪影，能量压缩率更高）：

$$C _ {k, d} = \alpha _ {k} \sum _ {t=0}^{H-1} \tilde{A} _ {t, d} \cos\left( \frac{\pi}{H}\left(t + \frac{1}{2}\right) k \right), \qquad \alpha _ {0} = \sqrt{\frac{1}{H}}, \quad \alpha _ {k} = \sqrt{\frac{2}{H}}   (k \ge 1)$$

乘以全局缩放系数 $\gamma = 10$ 后四舍五入取整：

$$\hat{C} _ {k, d} = \text{round}\left( \gamma \cdot C _ {k, d} \right) \in \mathbb{Z}$$

任何绝对值满足 $|C _ {k, d}| < \frac{1}{2\gamma} = 0.05$ 的高频抖动与传感器底噪都会被精确归零（$\hat{C} _ {k, d} = 0$）。解码时执行精确逆变换（IDCT-II，即正交矩阵转置）：

$$\hat{\tilde{A}} _ {t, d} = \sum _ {k=0}^{H-1} \alpha _ {k} \left(\frac{\hat{C} _ {k, d}}{\gamma}\right) \cos\left( \frac{\pi}{H}\left(t + \frac{1}{2}\right) k \right)$$

**（3）为什么必须按“低频优先（Frequency-First）”交错展平再跑 BPE？**

展平矩阵 $\hat{\mathbf{C}} \in \mathbb{Z}^{H \times D _ {a}}$ 有两种顺序：按关节逐列展平，或**按频率阶数从低到高跨所有关节展平**：

$$\mathbf{s} = \big[ \underbrace{\hat{C} _ {0, 1}, \dots, \hat{C} _ {0, D _ {a}}} _ {k=0 \text{ 全关节均值/起点}},   \underbrace{\hat{C} _ {1, 1}, \dots, \hat{C} _ {1, D _ {a}}} _ {k=1 \text{ 全关节主斜率}},   \dots,   \underbrace{\hat{C} _ {H-1, 1}, \dots, \hat{C} _ {H-1, D _ {a}}} _ {k=H-1 \text{ 尾部全零区}} \big]$$

低频优先排列一石二鸟：
1. **契合因果自回归先粗后细的生成因果律**：自回归解码器必须从左到右逐词生成。把所有关节的 $k=0, 1$ 低频主分量排在最前面，迫使 VLA 先结合视觉与语言全局敲定整条手臂 1 秒内的宏观运动方向，再微调局部高频细节，彻底斩断了时域分格的“局部抄上一帧”捷径；
2. **最大化尾部零游程（Zero Run-Length）的 BPE 合并效率**：所有关节在高频段 $k \ge 8$ 的系数几乎全是 `0`，低频优先把分散在 14 个关节末尾的零全部聚拢在序列后半段拼成一整条连续几百个 `0` 的长链，词表 $|\mathcal{V}| = 1024$ 的 BPE 仅需 **1–2 个合并词元**就能一次性吞掉上百个高频零！

### 3. 最小手算算例：4 步平滑斜坡信号的 DCT 量化压缩与重建误差验算

取单关节 $H = 4$ 个连续时间步的典型平滑推进轨迹 $\tilde{\mathbf{a}} = [0.20, 0.24, 0.30, 0.34]^{\top}$（若用传统 $[-1, 1]$ 256 桶均匀分格，桶宽 $2/256 \approx 0.0078$，输出 `[154, 159, 166, 172]` 共 4 个强自相关词元）。代入 $H = 4$ 的正交 DCT-II 公式（$\alpha _ {0} = \sqrt{1/4} = 0.5$，$\alpha _ {k \ge 1} = \sqrt{2/4} \approx 0.7071$）逐项手算：

- **$k = 0$（直流均值项）**：
  $$C _ {0} = 0.5 \times (0.20 + 0.24 + 0.30 + 0.34) = 0.5 \times 1.08 = \mathbf{+0.540}$$
- **$k = 1$（一阶单调斜率项，角度为 $\frac{\pi}{8}, \frac{3\pi}{8}, \frac{5\pi}{8}, \frac{7\pi}{8}$，余弦值 $\pm 0.9239, \pm 0.3827$）**：
  $$C _ {1} = 0.7071 \times \big[ (0.20 - 0.34) \times 0.9239 + (0.24 - 0.30) \times 0.3827 \big] = 0.7071 \times (-0.1293 - 0.0230) \approx \mathbf{-0.108}$$
- **$k = 2$（二阶对称曲率项，角度 $\frac{\pi}{4}, \frac{3\pi}{4}, \frac{5\pi}{4}, \frac{7\pi}{4}$，余弦值 $\pm 0.7071$）**：
  $$C _ {2} = 0.7071 \times 0.7071 \times (0.20 - 0.24 - 0.30 + 0.34) = 0.5 \times 0.00 = \mathbf{0.000}$$
- **$k = 3$（三阶高频微扰项）**：
  $$C _ {3} = 0.7071 \times \big[ (0.20 - 0.34) \times 0.3827 - (0.24 - 0.30) \times 0.9239 \big] = 0.7071 \times (-0.0536 + 0.0554) \approx \mathbf{+0.001}$$

**缩放取整（$\gamma = 10$）与逆变换重建核验**：
1. 乘以 $\gamma = 10$ 取整：$\hat{\mathbf{C}} = \text{round}([5.40, -1.08, 0.00, 0.01]) = \mathbf{[5, -1, 0, 0]}$ —— 后两项高频系数直接归零（50% 稀疏度，在 $H = 50$ 时归零比例超过 85%）！
2. 除以 $10$ 得 $[0.50, -0.10, 0, 0]$，代回 IDCT-II 重建连续轨迹：
   - $\hat{\tilde{a}} _ {0} = 0.5(0.50) + 0.7071(-0.10)(0.9239) = 0.25 - 0.065 = \mathbf{0.185}$；
   - $\hat{\tilde{a}} _ {1} = 0.25 + 0.7071(-0.10)(0.3827) = \mathbf{0.223}$；
   - $\hat{\tilde{a}} _ {2} = 0.25 - 0.027 = \mathbf{0.277}$；
   - $\hat{\tilde{a}} _ {3} = 0.25 + 0.065 = \mathbf{0.315}$。
3. 重建序列 $[0.185, 0.223, 0.277, 0.315]$ 完美保留了单步 $+0.045$ 的推进速度斜率，最大绝对误差仅 $0.025$（约 $1\\%$ 量程），而信息已被浓缩进仅 2 个非零低频整数 `[5, -1]` 中。

---

## 关键实验与消融

作者首先在包含 **100 万条真实机器人动作片段**（跨单双臂、关节角与末端位姿、$5\text{--}50\text{ Hz}$ 不同控制频率）的大规模集合上训练出通用黑盒分词器 **FAST+**，随后将其嫁接到 PaliGemma-3B VLM 主干上训练纯自回归通用策略 **$\pi _ {0}$-FAST**（最高扩展至 **10,000 小时 / 约 9.03 亿时间步**真机操作数据）。

### 1. 跨控制频率数据集的词元压缩率实测（核对自原文压缩对比表，1 秒动作块）

| 数据集 / 真机任务 | 机器人自由度与控制频率 | 传统 256-Bin 逐格词元数 / 块 | **FAST 压缩后词元数 / 块** | **词元序列压缩比** |
| :--- | :---: | :---: | :---: | :---: |
| **[BridgeData V2](/papers/bridgedata-v2/)** | 单臂 7-DoF @ **5 Hz** | 35 | **20** | $1.75\times$ |
| **[DROID](/papers/droid/)** | 单臂 7-DoF @ **15 Hz** | 105 | **29** | $3.62\times$ |
| **Table Bussing（真机收餐桌）** | 单臂 7-DoF @ **20 Hz** | 140 | **28** | $5.00\times$ |
| **T-Shirt Folding（双臂叠 T 恤）** | 双臂 14-DoF @ **50 Hz** | **700** | **53**（每臂约 26.5 个） | **$13.21\times$** |

极具启发性的物理规律：**无论底层电机采样频率从 $5\text{ Hz}$ 翻十倍到 $50\text{ Hz}$，人类操纵物理机械臂在 1 秒钟内蕴含的真实运动自由度带宽基本恒定**——FAST 精准剥离了高频过采样冗余，使所有数据集统一收敛到**每条手臂每秒约 26–30 个词元**！

### 2. $\pi _ {0}$-FAST 对标连续扩散/流匹配 $\pi _ {0}$ 与传统分词基线

1. **攻克高频灵巧任务的“生死线”**：在 $20\text{ Hz}$ 收拾餐桌、$50\text{ Hz}$ 双臂叠柔软衣物、杂货装袋、烤面包机取吐司等 7 项高复杂度真机灵巧任务及 **LIBERO** 基准上，传统 256-bin 分格自回归 VLA 在高频任务上**几乎完全失败（接近 0 分）**，且优于需要独立预训练自编码器的 VQ-VAE 动作分词基线；而采用 **FAST+** 的自回归 **$\pi _ {0}$-FAST 在任务成功率与完成进度上全面追平了连续流匹配版 [$\pi _ {0}$](/papers/pi0/)**。
2. **最高 $5\times$ 的大规模训练算力节省**：在扩展至 1 万小时多机体数据预训练时，连续扩散/流匹配模型需要对同一样本反复采样不同噪声时间步 $\tau \in [0, 1]$ 才能覆盖整条积分速度场；而 $\pi _ {0}$-FAST 在单次前向传播中即可通过因果掩码并行监督全部 $\sim 53$ 个压缩频域词元，**收敛到同等策略性能所需的训练 GPU 小时数最多减少至连续版 $\pi _ {0}$ 的 $1/5$（提速达 $5\times$）**。
3. **DROID 零样本野外泛化与开箱即用性**：在完全未见过的真实厨房/办公环境 **DROID** 开放自然语言指令真机评测中，$\pi _ {0}$-FAST 的零样本指令跟随成功率显著超越 OpenVLA 等传统分桶模型并与流匹配 $\pi _ {0}$ 持平；同时消融证实通用黑盒 **FAST+** 与在各单一数据集上专门拟合的专属 FAST 分词器性能几乎无异。

---

## 失效边界与工程代价

1. **“训练快 5 倍，但真机推理反而慢 10 倍”的自回归解码延迟悖论**：这是工程选型时最容易踩坑的硬边界！训练期自回归享有 Teacher-Forcing 全序列并行红利（快 $5\times$）；但在**真机部署推理期**，$\pi _ {0}$-FAST 必须让 **整座 3B 参数的 PaliGemma 主干串行自回归解码 30–53 步**——在单张 RTX 4090 上生成 1 秒动作块耗时约 **`750 ms`**！相比之下，连续流匹配版 [$\pi _ {0}$](/papers/pi0/) 靠 KV Cache 只刷 1 次 3B 主干（`46 ms`），随后 10 步欧拉积分只在窄 300M 动作专家上跑（`27 ms`），总延迟仅 **`73 ms`**（快一个数量级）。这一巨大推理温差正是后续 Physical Intelligence 在 **[$\pi _ {0.5}$](/papers/pi05/)** 中采取**“预训练期用 FAST 词元做快速多模态知识吸收，推理期切换回轻量流匹配动作专家做 70ms 极速输出”**混合架构的直接原因。
2. **阶跃跳变动作的吉布斯振铃（Gibbs Phenomenon）与高频截断损失**：DCT 余弦基对平滑轨迹（位置/关节角曲线）压缩极佳，但面对二值夹爪在某一帧的瞬时开关跳变（Step Function）或高频冲击接触力指令，阶跃信号频谱会铺满整个高频段；经 $\gamma = 10$ 取整砍掉 $|C _ {k, d}| < 0.05$ 的高频尾部后，IDCT 重建会在阶跃点前后产生轻微过冲振铃或使开关边沿变钝。
3. **变长 BPE 解码越界容错开销**：由于 BPE 将不同数量的数字合并为单词元，每段动作块对应的词元长度 $L$ 是动态变化的。当自回归采样在分布外场景偶发幻觉、解码展开后的整数个数不等于精确的 $H \times D _ {a}$ 时，工程端必须额外部署零填充（Zero-Padding）或截断兜底逻辑以防逆矩阵维度崩溃。

---

## 技术谱系与导读关联

- **对应导读章节**：本篇是理解 [Ch12: 端到端 VLA (II)](../guide/ch12-openvla-vlas-mla.md)（离散自回归词元派）与 [Ch13: 扩散策略——Diffusion Policy / 3D-DP / $\pi _ {0}$](../guide/ch13-diffusion-policy.md)（连续扩散/流匹配派）两大范式从对立走向大一统的**核心枢纽文献**。
- **在 Physical Intelligence ($\pi$ 系列) 与动作分词谱系中的坐标**：
  - **直接演进链**：[RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/)（256-bin 朴素时域分格，高频失效） $\longrightarrow$ **[$\pi _ {0}$](/papers/pi0/)**（放弃离散化，改用 3B VLM + 300M 连续流匹配专家攻克 $50\text{ Hz}$ 灵巧控制） $\longrightarrow$ **$\pi _ {0}$-FAST（本篇）**（用 DCT+BPE 频域分词救活纯自回归路线，训练提速 $5\times$） $\longrightarrow$ **[$\pi _ {0.5}$](/papers/pi05/)**（兼收 FAST 离散词元快训梯度与 Flow Matching 专家极速推理之长）；
  - **对比神经网络动作量化器（[VQ-BeT](/papers/vq-bet/) / [Discrete Policy](/papers/discrete-policy/)）**：VQ-VAE 类方法需要针对特定机器人数据集预先训练编码-解码网络且受码本坍缩困扰；FAST+ 纯靠解析正交余弦变换 + 统计 BPE，零梯度训练即可跨机体、跨采样频率作通用黑盒插件。

### 原文与开源链接

- **arXiv**：[2501.09747](https://arxiv.org/abs/2501.09747)（RSS 2025）
- **官方开源分词器权重（HuggingFace / OpenPI）**：`physical-intelligence/fast`（可直接 `AutoProcessor.from_pretrained("physical-intelligence/fast")` 调用 FAST+）

```bibtex
@inproceedings{pertsch2025fast,
  title     = {FAST: Efficient Action Tokenization for Vision-Language-Action Models},
  author    = {Pertsch, Karl and Stachowicz, Kyle and Ichter, Brian and Driess, Danny and Nair, Suraj and Vuong, Quan and Mees, Oier and Finn, Chelsea and Levine, Sergey},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2025}
}
```
