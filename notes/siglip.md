---
title: Sigmoid Loss for Language Image Pre-Training
slug: siglip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2303.15343'
venue: ICCV
year: 2023
era: classic
num: 136
generated_at: 2026-07-01T00:00:00.000Z
---

# SigLIP: Sigmoid Loss for Language Image Pre-Training

## 核心贡献（TL;DR）

SigLIP 将 [CLIP](/papers/clip/) 图文预训练中的“全批次双向 Softmax 对比损失”替换为**逐对独立的二元 Sigmoid 交叉熵损失**，把每个图像-文本对 $(I _ i, T _ j)$ 直接当作“匹配（$+1$）/ 不匹配（$-1$）”的独立二分类题，彻底去掉了跨整个批次求归一化分母的全局耦合。

- **解耦 Batch Size 与损失定义**：引入负偏置初始化（$b _ 0 = -10, t _ 0 = 10$）校准 $1 : (|B|-1)$ 的正负样本先验失衡，在中小批量（$|B| < 16\text{k}$）下精度显著优于 Softmax InfoNCE。
- **分块环形通信省掉 `all-gather`**：分布式训练无须在单卡物化 $|B| \times |B|$ 全局相似度矩阵，通过设备间环形交换特征块（Chunked Permute），将单卡峰值相似度显存从 $O(|B|^2)$ 降至 $O((|B|/D)^2)$——仅用 **4 张 TPUv4 芯片训练 2 天**即可训出 ImageNet 零样本 **84.5%** 的 `SigLiT-g/14`，同时首次将对比学习批量扫描至 **100 万（1M）** 并证实 **32k 批量即达性能饱和点**。
- **新一代开源多模态默认视觉塔**：充分训练的 `SigLIP-SO400M/14@384px`（仅 400M 参数）在 ImageNet 零样本达 **83.2%**、ObjectNet 达 **82.9%**，反超 50 亿参数的 [EVA-CLIP](/papers/eva-clip/)-E/14+，成为 PaliGemma、[LLaVA-OneVision](/papers/llava-onevision/) 与 [OpenVLA](/papers/openvla/) 等具身模型的标准视觉编码器。

---

## 场景与核心痛点

以 [CLIP](/papers/clip/) 和 ALIGN 为代表的标准图文预训练依赖双向 Softmax InfoNCE 损失。设全局小批量为 $B = \lbrace (I _ 1, T _ 1), \dots, (I _ {|B|}, T _ {|B|}) \rbrace$，归一化后的图像向量与文本向量分别为 $\mathbf{x} _ {i} = \frac{f(I _ i)}{\lVert f(I _ i) \rVert _ {2}}$ 与 $\mathbf{y} _ {j} = \frac{g(T _ j)}{\lVert g(T _ j) \rVert _ {2}}$，传统 Softmax 目标为（论文 Section 3.1）：

$$\mathcal{L} _ {\text{Softmax}} = -\frac{1}{2|B|} \sum _ {i=1}^{|B|} \left( \log \frac{\exp(t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {i})}{\sum _ {j=1}^{|B|} \exp(t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {j})} + \log \frac{\exp(t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {i})}{\sum _ {j=1}^{|B|} \exp(t \, \mathbf{x} _ {j}^{\top} \mathbf{y} _ {i})} \right)$$

这套全局归一化形式在分布式工程上背着三个沉重包袱：

1. **高昂的全局通信与 $O(|B|^2)$ 显存开销**：为了算出分母 $\sum _ {j=1}^{|B|} \exp(t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {j})$，数据并行中的每张加速卡必须通过 `all-gather` 收集所有 $D$ 张卡上的全部图像与文本嵌入，并在内存中构造完整的 $|B| \times |B|$ 相似度矩阵。
2. **非对称双遍扫描与数值溢出风险**：因为行方向（图找文）和列方向（文找图）的分母不同，Softmax 必须在行、列各做一次全局规约；且为防止 $\exp(\cdot)$ 数值上溢，每次计算前还需额外遍历全行/全列求最大值 $\max _ j (t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {j})$ 做减法稳定化。
3. **小批量退化与超大批量梯度尖峰**：当硬件受限只能跑 $|B| \le 4\text{k}\text{–}8\text{k}$ 时，Softmax 分母负样本不足，表征质量明显下滑；而把 $|B|$ 推高到数万以上时，Transformer 极易出现梯度范数尖峰导致训练发散。

---

## 方法拆解

### 1. 逐对 Sigmoid 损失与可学习负偏置校准（Section 3.2, Algorithm 1）

SigLIP 将 $|B| \times |B|$ 个图文组合拆成彼此完全独立的二元分类项。定义配对标签 $z _ {i,j} \in \lbrace +1, -1 \rbrace$：当 $i = j$（正样本配对）时 $z _ {i,i} = +1$；当 $i \neq j$（负样本组合）时 $z _ {i,j} = -1$。

对任意一对归一化特征 $(\mathbf{x} _ {i}, \mathbf{y} _ {j}) \in \mathbb{R}^{d} \times \mathbb{R}^{d}$，引入两个全局可学习标量参数——对数温度 $t'$（实际温度 $t = \exp(t')$）与**标量偏置 $b \in \mathbb{R}$**，计算二分类 logit：

$$s _ {i,j} = t \, (\mathbf{x} _ {i}^{\top} \mathbf{y} _ {j}) + b, \qquad t = \exp(t')$$

全批次损失是对所有 $|B|^2$ 个独立二元交叉熵求和，再按样本数 $|B|$ 归一化（对应论文 Algorithm 1 第 9–11 行 `logits = dot(zimg, ztxt.T) * t + b; l = -sum(log_sigmoid(labels * logits)) / n`）：

$$\mathcal{L} _ {\text{SigLIP}} = -\frac{1}{|B|} \sum _ {i=1}^{|B|} \sum _ {j=1}^{|B|} \log \sigma(z _ {i,j} \, s _ {i,j}) = \frac{1}{|B|} \sum _ {i=1}^{|B|} \sum _ {j=1}^{|B|} \log \Big( 1 + \exp\big( -z _ {i,j} (t \, \mathbf{x} _ {i}^{\top} \mathbf{y} _ {j} + b) \big) \Big)$$

其中 $\sigma(u) = \frac{1}{1 + e^{-u}}$。注意该式天然关于图像与文本完全对称，只需单遍计算，没有任何跨样本求和分母。

#### 最小可跟算例：为什么必须设初始偏置 $b _ 0 = -10$（而不是 $0$）？

在一个标准训练批次 $|B| = 16384$ 中，对角线正样本只有 $|B| = 16384$ 对，而非对角线负样本高达 $|B|(|B| - 1) \approx 2.684 \times 10^{8}$ 对，**正负样本比例悬殊至 $1 : 16383$**。训练第 0 步时，随机或预训练初始化的跨模态向量近似正交，内积 $\mathbf{x} _ {i}^{\top} \mathbf{y} _ {j} \approx 0$：

- **错误初始化（不加偏置或设 $b _ 0 = 0, t _ 0 = 10$）**：此时所有图文对的 $s _ {i,j} \approx 0$，模型对每一对都输出 $\sigma(0) = 0.5$（即“默认猜 50% 概率配对”），单对损失为 $\log(1 + e^{0}) = \ln 2 \approx 0.6931$。按 $1/|B|$ 归一化后，每条样本承受的**正样本损失仅 $0.6931$**，而承受的**负样本总损失高达 $16383 \times 0.6931 \approx 11355.8$**！第一步反向传播就会产生巨幅梯度冲击，强迫整个网络先把所有输出死死压向负无穷，严重破坏预训练主干特征（论文 Table 4 实测 $b _ 0=0, t'=0$ 时 ImageNet 零样本狂掉 $9.3$ 个百分点）。
- **校准先验初始化（论文默认 $b _ 0 = -10, t' _ 0 = \ln 10 \implies t _ 0 = 10$）**：此时初始 logit $s _ {i,j} \approx -10$，模型默认预测匹配概率 $\sigma(-10) \approx 4.54 \times 10^{-5}$，贴近 $1/16384 \approx 6.1 \times 10^{-5}$ 的真实先验。再算单行损失贡献：
  - $1$ 个正样本（$z _ {i,i} = +1$）：$\log(1 + e^{-(+1)(-10)}) = \log(1 + e^{10}) \approx 10.000$；
  - $16383$ 个负样本（$z _ {i,j} = -1$）：单对损失为 $\log(1 + e^{-(-1)(-10)}) = \log(1 + e^{-10}) \approx 4.54 \times 10^{-5}$，整行累加为 $16383 \times 4.54 \times 10^{-5} \approx \mathbf{0.744}$。
  正负样本的初始损失被精准拉回到同一量级（$10.0$ vs $0.744$），优化器从第一步起就能平稳聚焦于拉近真配对与挖掘难负例。

### 2. 分块环形传递（Chunked Implementation）与显存复杂度（Section 3.3, Figure 1）

由于 $\mathcal{L} _ {\text{SigLIP}}$ 是 $|B|^2$ 个独立项的简单加和，分布式计算完全可以按设备分块拆解。设共有 $D$ 张加速卡，每张卡本地批大小为 $b = |B| / D$：

```text
假设全局批量 |B| = 32768, 分布在 D = 32 张加速卡上 (每卡本地批量 b = 1024, 嵌入维 d = 768)

[Step 0: 本地编码]
  卡 d_i 常驻本地图像块 X^{(d_i)} ∈ R^{1024 × 768}，并持有当前文本块 Y_curr ← Y^{(d_i)} ∈ R^{1024 × 768}

[Step 1..D: D 轮环形接力 (Ring Collective Permute)]
  For step = 0 to D - 1:
    1. 计算当前 1024 × 1024 局部块 logits: S_chunk = t · (X^{(d_i)} Y_curr^T) + b   [仅占 1024² × 4B ≈ 4.19 MB!]
       (仅当 step == 0 时对角线标签 z = +1，其余位置及后续 step 全部标签 z = -1)
    2. 累加局部标量损失: L_local += sum( log(1 + exp(-Z_chunk ⊙ S_chunk)) )
    3. 环形移位文本块: 卡 d_i 将 Y_curr 发给邻居卡 (d_i + 1) mod D，同时接收上一张卡发来的文本块

[Step D+1: 全局标量规约]
  跨 D 张卡做一次标量求和 L = (1 / |B|) · CrossDeviceSum(L_local)
```

对应的分块求和公式为：

$$\mathcal{L} _ {\text{SigLIP}} = -\frac{1}{|B|} \sum _ {d _ i=1}^{D} \sum _ {d _ j=1}^{D} \sum _ {i = b(d _ i - 1) + 1}^{b d _ i} \sum _ {j = b(d _ j - 1) + 1}^{b d _ j} \log \sigma(z _ {i,j} \, s _ {i,j})$$

**显存与通信账本**：若像传统 Softmax 那样在单卡物化完整 $|B| \times |B|$ FP32 矩阵，$|B| = 32768$ 时需 $32768^2 \times 4\text{ B} \approx \mathbf{4.29\text{ GB}}$，若扩到 $|B| = 10^6$ 则需 $4\text{ TB}$（直接爆显存）；而采用分块环形实现，任意时刻单卡仅物化一个 $b \times b$ 方块（$b=1024$ 时仅 **4.19 MB**，缩小 $1024\times$），且 $D$ 次点对点环形 `collective permute` 实测比两次全局 `all-gather` 更快，使团队得以在普通规模集群上把对比学习的批量推到 **100 万（1M）**。

### 3. 大批量与微调稳定化三项配套技巧（Section 4.3–4.7）

1. **降低二阶动量系数 $\beta _ 2 = 0.95$**（Section 4.7, Figure 5）：大批量训练 Transformer 时偶发梯度范数尖峰 $\lVert \nabla _ w \mathcal{L} \rVert$；默认 Adam/Adafactor 的 $\beta _ 2 = 0.999$ 对历史方差记忆太长，导致尖峰引发巨幅参数跳变，改设 $\beta _ 2 = 0.95$ 后能快速吸收尖峰恢复平稳。
2. **微调预训练视觉主干时关闭其权重衰减（Weight Decay）**（Section 4.5, Figure 4）：当解锁预训练 ViT（如 `ViT-AugReg-B/16`）做 SigLIP 对齐时，对视觉主干使用 $0.1\times$ 学习率倍率并**将预训练权重的 Weight Decay 设为 0**（仅对随机初始化的文本塔施加 Weight Decay），避免了预训练视觉特征在微调初期迅速退化。
3. **多语言大词表的瓶颈嵌入分解（Bottlenecked Token Embedding）**（Section 4.3）：100+ 语言的 `mSigLIP` 需要 $N = 250\text{k}$ 词表，常规 $N \times W$ 查找表（$W=768$）参数与显存开销过大；将其低秩分解为 $N \times K$ 矩阵乘 $K \times W$ 投影（取 $K = 96 \ll 768$），词表参数压缩 $8\times$，而 ImageNet 零样本精度仅轻微波动约 $0.5\\%$。

---

## 关键实验与消融

论文在两套设置上全面验证了 Sigmoid 损失：**SigLiT**（沿用 LiT 冻结预训练视觉塔、仅训文本塔，在 18B 样本上扫描极端批量）与 **SigLIP / mSigLIP**（双塔端到端在 WebLI 英文及 100 语言集上训练）。

### 1. 小算力高效率训练与批量饱和定律（Table 1, Table 2 & Figure 2）

- **极低硬件门槛（Table 1）**：使用 **4 张 TPUv4 芯片**，`SigLiT` 冻结公开 `ViT-B/8` 仅训 **1 天**（$|B|=32\text{k}$）即达 **79.8%** ImageNet 零样本准确率；换用冻结 `ViT-g/14` 在 **4 张 TPUv4 上训 2 天**（$|B|=20\text{k}$）即达 **84.5%**。双塔从头随机初始化训练的 `SigLIP-B/16` 在 32 张 TPUv4 上训 5 天（$|B|=32\text{k}$）达 **73.4%**，远省于原版 CLIP（256 核 TPUv3 级算力训 10 天）。
- **1k 到 1M 批量扫描颠覆“批量越大越好”迷思（Figure 2 & Table 2）**：
  - 当 $|B| < 16\text{k}$ 时，Sigmoid 损失在 SigLiT 与 SigLIP 上均大幅领先 Softmax；固定 4 张 TPUv4 时，Base 版 SigLIP 单步可装下 $|B|=4096$，而 Softmax CLIP 仅能装下 $2048$。
  - 当 $|B|$ 从 $512$ 一直推到 **1,048,576（1M）** 时，两种损失均在 **$|B| = 32\text{k}$ 左右完全饱和**（SigLiT 在 256k 触顶 **84.7%** 后微降；SigLIP 在 32k 触顶，扩至 307k 反而双双掉点）。在 100 语言的 `mSigLIP`（Table 2，训练 30B 样本）上同样如此：$|B|=32\text{k}$ 时 ImageNet 零样本 **73.2%**、XM3600 跨 36 语言检索平均 R@1 达 **34.9%**（以 Base 规模超越此前 40 亿参数 `ViT-e` LiT 的 28.5%），继续把批量拉大到 240k 时跨语言检索反而跌至 **32.7%**。

### 2. 偏置 $b$ 与温度 $t'$ 初始化消融（Section 4.9, Table 4）

在 `SigLIP-B/16`（$|B| = 8\text{k}$，900M 训练样本）上对比不同初始化对零样本精度的影响：

| 偏置初始化 $b _ 0$ | 对数温度初始化 $t' _ 0$（即 $t _ 0$） | ImageNet 0-shot | Oxford-IIIT Pet 0-shot | CIFAR-100 0-shot |
| :---: | :---: | :---: | :---: | :---: |
| 无偏置项 (`n/a`) | $\log 10$ ($t _ 0 = 10$) | 62.0% | 81.8% | 59.9% |
| **$-10$（论文默认）** | **$\log 10$ ($t _ 0 = 10$)** | **63.0%** | **82.4%** | **61.0%** |
| $-10$ | $\log 1$ ($t _ 0 = 1$) | 61.0% | 80.0% | 60.4% |
| $0$ | $\log 10$ ($t _ 0 = 10$) | 61.7% | 79.9% | 59.0% |
| $0$ | $\log 1$ ($t _ 0 = 1$) | 53.7% | 73.2% | 53.8% |

数据直接印证了前文算例：不设负偏置（$b _ 0 = 0$）在小初始温度下引发剧烈早期过校正，ImageNet 零样本直接跌去 **9.3 个百分点**；同时 Section 4.10（Figure 7）人为注入图像噪声、文本乱码与批次打乱实验表明，随着脏数据比例升高，Sigmoid 损失的抗噪退化能力始终优于 Softmax。

### 3. 充分训练公开模型横向对比（Section 4.6, Table 3）

在 WebLI 上以 $|B|=32\text{k}$ 充分训练 40B 样本 + 目标分辨率精调 5B 样本后，公开权重的横向对比如下：

| 模型 | 视觉主干（参数量级） | 图像块数 `#Patches` | ImageNet-1K | ObjectNet | COCO I→T R@1 | COCO T→I R@1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| OpenAI CLIP | ViT-B/16 (86M) | 196 ($224^2$) | 68.3% | 55.3% | 52.4% | 33.1% |
| EVA-CLIP | ViT-B/16 (86M) | 196 ($224^2$) | 74.7% | 62.3% | 58.7% | 42.2% |
| **SigLIP** | **ViT-B/16 (86M)** | **196 ($224^2$)** | **76.2%** | **70.7%** | **64.4%** | **47.2%** |
| **SigLIP** | **ViT-B/16 (86M)** | **576 ($384^2$)** | **78.6%** | **73.8%** | **67.5%** | **49.7%** |
| EVA-CLIP | ViT-L/14 (304M) | 576 ($336^2$) | 80.4% | 78.4% | 64.1% | 47.9% |
| **SigLIP** | **ViT-L/16 (304M)** | **576 ($384^2$)** | **82.1%** | **81.0%** | **70.6%** | **52.7%** |
| EVA-CLIP | ViT-E/14+ (4.4B 视觉塔) | 256 ($224^2$) | 82.0% | 79.6% | 68.8% | 51.1% |
| **SigLIP** | **SoViT-400m/14 (400M)** | **729 ($384^2$)** | **83.2%** | **82.9%** | **70.2%** | **52.0%** |

`SigLIP-SO400M/14`（采用形状优化的 400M ViT，$384 \times 384$ 输入切出 $27 \times 27 = 729$ 个 patch）以不到十分之一的视觉主干参数击败了 50 亿总参的 `EVA-CLIP-E/14+`，这正是下游多模态与具身社区大规模切换至 `SigLIP-SO400M` 的直接工程依据。

---

## 失效边界与工程代价

1. **高语义对齐不等于精细空间几何表征**：SigLIP 依然使用多头注意力池化（MAP head）将整张图汇聚为单个全局向量与短文本（WebLI 预训练仅保留 16–64 个文本 token）做全局对比。在具身机械臂抓取与装配场景中，单靠 SigLIP 特征难以提供亚厘米级的三维几何边缘、部件局部对应（part correspondence）与深度遮挡边界。因此在 [OpenVLA](/papers/openvla/) 等具身基座中，工程上往往将 **SigLIP（提供高层语义与语言对齐）与 DINOv2（提供稠密局部空间几何）在通道维拼接融合**，而不是单用 SigLIP。
2. **高分辨率视觉 Token 膨胀拖慢机器人闭环频率**：最强档 `SigLIP-SO400M/14@384px` 单张图输出 $27 \times 27 = \mathbf{729}$ 个视觉 patch token。若具身策略同时输入第三视角相机 + 双手腕部相机（3 路图像）外加 2 帧历史观测，仅视觉 token 就暴涨至 $6 \times 729 = 4374$ 个，送入 7B LLM 自注意力后单步推理延迟会超过数百毫秒（控制频率跌破 $2\text{–}5\text{ Hz}$），必须搭配 Pixel Unshuffle、池化或重采样压缩器才能满足实时控制预算。
3. **超参数耦合敏感且仍吃百亿样本规模**：Sigmoid 损失消除了对超大 Batch 的硬件依赖，但并未减少对总训练曝光量（40B seen examples，WebLI 私有百亿级语料）的需求；在小规模领域数据上从头或微调训练时，若漏设负偏置 $b _ 0 = -10$、$\beta _ 2 = 0.95$ 或忘记关掉预训练视觉塔的 Weight Decay，极易复现早期梯度失衡或预训练表征退化（后续 Google 在 `SigLIP 2` 中才进一步加入自蒸馏、掩码预测与定位损失补齐稠密特征短板）。

---

## 技术谱系与导读关联

- **直接前作与平行路线**：在 [CLIP](/papers/clip/) 与 LiT 的基础上，从**损失函数解耦**切入降低对比预训练门槛；与同期主打“MIM 预训练初始化 + LAMB + FLIP 掩码加速”的 [EVA-CLIP](/papers/eva-clip/)、主打“token 级最大相似度细粒度交互”的 [FILIP](/papers/filip/) 构成三条正交的 CLIP 升级路线。
- **下游多模态与具身主干**：`SigLIP-SO400M/14` 已被选为 [LLaVA-OneVision](/papers/llava-onevision/)、[Idefics2](/papers/idefics-2/)、[DeepSeek-VL](/papers/deepseek-vl/)（混合编码器语义支路）等主流开源 VLM 的核心视觉塔；在具身智能主线中，[OpenVLA](/papers/openvla/)、$\pi _ 0$（[pi0](/papers/pi0/)，基于 PaliGemma 的 SigLIP 视觉主干）以及 [RoboMamba](/papers/robomamba/) 均直接构建在 SigLIP 视觉编码器之上。
- **导读位置**：对应本站导读 **[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](../guide/ch08-clip.md)** 的现代演进节，往下直接衔接 **[Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 与 **[Ch12: OpenVLA 与开源具身基座](../guide/ch12-openvla-vlas-mla.md)**。

---

## 原文信息

- **论文标题**：Sigmoid Loss for Language Image Pre-Training
- **作者**：Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer（Google DeepMind, Zürich）
- **发表会议**：ICCV 2023
- **论文与代码**：[arXiv:2303.15343](https://arxiv.org/abs/2303.15343) · [github.com/google-research/big_vision](https://github.com/google-research/big_vision)

```bibtex
@inproceedings{zhai2023sigmoid,
  title     = {Sigmoid Loss for Language Image Pre-Training},
  author    = {Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {11975--11986},
  year      = {2023}
}
```
