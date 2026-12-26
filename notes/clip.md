---
title: "Learning Transferable Visual Models From Natural Language Supervision"
slug: clip
topic: vlm-foundation
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/clip/paper.md
venue: ICML
year: 2021
era: founder
num: 124
generated_at: 2026-06-25
---

# CLIP: Learning Transferable Visual Models From Natural Language Supervision

## 核心贡献（TL;DR）

CLIP（Contrastive Language-Image Pre-training）放弃了传统视觉模型“人工标注固定类别 + 训练闭集分类头”的路线，直接在互联网收集的 4 亿对图文数据（WIT）上用**双塔对称对比损失（InfoNCE）**联合训练图像编码器与文本编码器。训练完成后，文本编码器只需将任意新类别的自然语言描述映射为特征向量，即可直接充当零样本线性分类器的权重矩阵。

- **预测任务从“逐词生成”改为“批内图文对比”**：在相同图文数据上，对比目标比自回归逐词预测图像描述（Captioning）达到同等零样本分类精度的训练效率高出约 $12\times$（论文 Section 2.3，Figure 2）。
- **开放词表零样本迁移（Zero-Shot Transfer）**：最强版本 `ViT-L/14@336px` 在未见过任何一张 ImageNet 训练图的情况下，拿到 **76.2%** 的 ImageNet Top-1 准确率，追平全量有监督训练的 ResNet-50，并在 27 个评测集中的 16 个上超越 ResNet-50 线性探针基线。
- **高抗偏移的通用视觉底座**：在 ImageNet-R、ImageNet-A、ObjectNet 等自然分布偏移基准上显著降低精度崩塌，成为后续多模态大模型（Flamingo、LLaVA）与具身机器人模型（CLIPort、RT-2、OpenVLA）的核心视觉表征地基。

---

## 场景与核心痛点

2021 年之前，主流计算机视觉系统依赖 ImageNet、JFT-300M 等固定标签集做有监督训练，在走向开放物理世界时卡在两道硬门槛上：

1. **闭集分类头锁死语义空间**：传统骨干网络末端接一个维度固定的权重矩阵 $\mathbf{W} \in \mathbb{R}^{K \times d}$（例如 ImageNet 的 $K=1000$）。一旦机器人或感知系统需要识别第 $1001$ 类物体（如“带蓝色杯盖的保温杯”或“散落的螺丝刀”），原有的 $K$ 维 Softmax 输出层完全无法表达该概念，只能重新采集数千张标注样本并重训分类头。
2. **早期自然语言监督的计算效率太低**：在 CLIP 之前，VirTex、ICMLM 等工作尝试让视觉骨干连接 Transformer 解码器，逐词自回归预测图像的配文（alt-text）。然而互联网原始配文充斥着相机型号、拍摄心情、网页符号等弱相关噪声；强迫模型逐字拟合精确词序会把大量算力消耗在语言噪声上。论文 Section 2.3（Figure 2）通过严格对照实验证明：用 Transformer 逐词预测图像描述，在 ImageNet 零样本精度上的收敛速度比简单词袋（Bag-of-Words）预测还慢 **$3\times$**；而将训练目标切换为“只需在当前批次 $N$ 个候选中认出配对文本”的对比学习后，收敛效率在词袋基线上又提升了 **$4\times$**（合计提速 **$12\times$**）。

早期的 Visual N-Grams（Li et al., 2017）虽尝试过开放词表零样本迁移，但受限于词表规模（14 万视觉 n-gram）与训练架构，在 ImageNet 上仅有 **11.5%** 准确率；Mahajan et al.（2018）在数亿张 Instagram 图上预测固定数量的 hashtag，本质仍退化回闭集多标签分类。CLIP 的突破在于同时走通了**“4 亿均衡采样的开放图文对 WIT + 超大批次双塔对称对比学习”**这条工程路径。

---

## 方法拆解

### 1. WIT 数据集均衡采样与双塔架构

为避免互联网高频词（如 `photo`、`dog`、`cat`）淹没长尾视觉概念，作者从英文维基百科高频词（出现 $\ge 100$ 次）、高点互信息（PMI）双词短语、高浏览量维基词条与 WordNet 同义词集中构建了 **50 万个搜索查询词（queries）**，并对每个查询词设置最多保留 **2 万对**图文的上限，最终清洗得到 **4 亿对**图文数据集 **WIT（WebImageText）**。

模型采用严格解耦的双塔编码器（Dual Encoder），图像与文本在编码阶段没有任何跨模态注意力交互，仅在顶层共享嵌入空间做内积：

```text
输入批次 (N = 32768 对图文)
 ├── 图像张量 I ∈ R^{N × 3 × H × W} (H=W=224, 微调版 336)
 │     └── 视觉编码器 f_img (改良 ResNet-50..RN50x64 或 ViT-B/32, B/16, L/14)
 │           └── 视觉主干特征 I_f ∈ R^{N × d_i} (ViT-L/14: d_i = 1024)
 │                 └── 线性投影 W_i ∈ R^{d_i × d_e} + L2 归一化 ──► u_i ∈ R^{d_e} (||u_i||_2 = 1)
 │
 └── 文本序列 T ∈ Z^{N × L} (BPE 词表 49152, L ≤ 76 + [SOS]/[EOS])
       └── 文本编码器 f_txt (12 层因果掩码 Transformer, 宽 d_t = 512, 8 头, 63M 参数)
             └── 取序列末尾 [EOS] 激活 T_f ∈ R^{N × d_t}
                   └── 线性投影 W_t ∈ R^{d_t × d_e} + L2 归一化 ──► v_j ∈ R^{d_e} (||v_j||_2 = 1)

共享嵌入空间 (ViT-B: d_e = 512; ViT-L/14: d_e = 768)
 └── 跨卡分片计算相似度矩阵 S ∈ R^{N × N}, S_{i,j} = exp(τ) · (u_i^T v_j)
       ├── 按行 Softmax 交叉熵 L_{I→T}（每张图在 N 段文本中找正样本 i）
       └── 按列 Softmax 交叉熵 L_{T→I}（每段文本在 N 张图中找正样本 i）
```

架构上的三个关键工程细节（Section 2.4）：
- **视觉侧**：ResNet 系列将全局平均池化替换为 Transformer 风格的多头注意力池化（Attention Pooling），并引入抗锯齿模糊池化（anti-aliased blur pooling）；ViT 系列在图像块（patch）线性嵌入后、拼接 `[CLS]` 与位置编码前额外增加一层 LayerNorm。最强配置 `ViT-L/14@336px`（24 层、隐藏维 1024、307M 参数）先在 $224 \times 224$ 分辨率（$16 \times 16 = 256$ 个 patch）预训练 32 个 epoch，再双线性插值位置编码，在 $336 \times 336$ 分辨率（$24 \times 24 = 576$ 个 patch）额外精调 1 个 epoch。
- **文本侧**：采用 12 层、隐藏维 512、8 注意力头的因果掩码（autoregressive mask）Transformer，字节级 BPE 词表大小 49,152，上下文窗口固定截断在 **76 个正文 token**（加上首尾 `[SOS]` 与 `[EOS]` 共 78/77 位），取顶层 `[EOS]` 位置的隐藏状态作为整句表征。
- **线性投影替代非线性 MLP 头**：不同于 SimCLR 依赖“Linear + ReLU + Linear”非线性投影头，CLIP 实测在多模态对比任务中单层无偏置线性投影 $\mathbf{W} _ {i}, \mathbf{W} _ {t}$ 与非线性投影效果持平，直接采用单层线性映射。

### 2. 对称对比损失（Symmetric InfoNCE）与温度缩放

设一个全局批次包含 $N$ 对图文 $\lbrace (I _ i, T _ i) \rbrace _ {i=1}^{N}$。记视觉编码与线性投影后的向量为 $\tilde{\mathbf{u}} _ {i} = \mathbf{W} _ {i}^{\top} f _ {\text{img}}(I _ i) \in \mathbb{R}^{d _ e}$，文本编码与线性投影后的向量为 $\tilde{\mathbf{v}} _ {j} = \mathbf{W} _ {t}^{\top} f _ {\text{txt}}(T _ j) \in \mathbb{R}^{d _ e}$。先对两者做 $\ell _ 2$ 归一化投射到单位超球面：

$$\mathbf{u} _ {i} = \frac{\tilde{\mathbf{u}} _ {i}}{\lVert \tilde{\mathbf{u}} _ {i} \rVert _ {2}}, \qquad \mathbf{v} _ {j} = \frac{\tilde{\mathbf{v}} _ {j}}{\lVert \tilde{\mathbf{v}} _ {j} \rVert _ {2}}$$

第 $i$ 张图像与第 $j$ 段文本的缩放对数几率（logit）定义为：

$$s _ {i,j} = \exp(\tau) \cdot (\mathbf{u} _ {i}^{\top} \mathbf{v} _ {j})$$

其中 $\mathbf{u} _ {i}^{\top} \mathbf{v} _ {j} \in [-1, 1]$ 是余弦相似度，$\tau \in \mathbb{R}$ 是直接作为标量网络参数训练的**对数逆温度参数**（初始化为 $\tau _ 0 = \log(1 / 0.07) \approx 2.659$，即初始放大倍数 $\exp(\tau _ 0) \approx 14.29$；训练中对 $\exp(\tau)$ 施加硬上限 $\le 100$ 以防止梯度数值爆炸）。

批次内对角线上的 $N$ 对 $(I _ i, T _ i)$ 为正样本，非对角线上的 $N^2 - N$ 对 $(I _ i, T _ j) _ {j \neq i}$ 全部视为负样本。图像到文本（$\text{I}\to\text{T}$）与文本到图像（$\text{T}\to\text{I}$）两个方向的多分类交叉熵损失求平均，得到总目标函数：

$$\mathcal{L} _ {\text{I}\to\text{T}} = -\frac{1}{N} \sum _ {i=1}^{N} \log \frac{\exp(s _ {i,i})}{\sum _ {j=1}^{N} \exp(s _ {i,j})}, \qquad \mathcal{L} _ {\text{T}\to\text{I}} = -\frac{1}{N} \sum _ {j=1}^{N} \log \frac{\exp(s _ {j,j})}{\sum _ {i=1}^{N} \exp(s _ {i,j})}$$

$$\mathcal{L} _ {\text{CLIP}} = \frac{1}{2} \left( \mathcal{L} _ {\text{I}\to\text{T}} + \mathcal{L} _ {\text{T}\to\text{I}} \right)$$

#### 最小可跟算例：为什么没有温度系数 $\exp(\tau)$ 会导致对比学习失效？

取最小批次 $N = 2$，假设第 1 张图的归一化特征与两段文本的余弦相似度分别为正样本 $\mathbf{u} _ {1}^{\top} \mathbf{v} _ {1} = 0.80$、负样本 $\mathbf{u} _ {1}^{\top} \mathbf{v} _ {2} = 0.20$：

1. **若不乘温度放大（即 $\exp(\tau) = 1$）**：由于单位向量点积被锁死在 $[-1, 1]$ 内，送入 Softmax 后的正样本预测概率仅为
   $$p _ {1,1} = \frac{e^{0.80}}{e^{0.80} + e^{0.20}} = \frac{2.2255}{2.2255 + 1.2214} \approx 0.6457$$
   即便极端理想情况下正样本完全重合（$+1$）、负样本完全反向（$-1$），在 $N = 32768$ 的大批次下正样本最高概率也只有 $\frac{e^{1}}{e^{1} + 32767 \cdot e^{-1}} \approx 0.00022$，模型永远无法让正样本概率逼近 $1$。
2. **引入可学习放大倍数（设当前学到 $\exp(\tau) = 20$）**：正负样本的 logits 被拉开为 $s _ {1,1} = 16.0$ 与 $s _ {1,2} = 4.0$，此时
   $$p _ {1,1} = \frac{e^{16.0}}{e^{16.0} + e^{4.0}} = \frac{1}{1 + e^{-12.0}} \approx 0.999994$$
   已拉开的简单负样本梯度 $(p _ {1,2} \approx 6 \times 10^{-6})$ 迅速衰减为零；而一旦批次里出现难负样本（例如余弦相似度高达 $0.78$，对应 $s _ {1,k} = 15.6$），其指数项 $e^{15.6}$ 立即与 $e^{16.0}$ 同量级竞争，把反向传播梯度精准集中到尚未区分开的细粒度混淆样本上。

### 3. 零样本推理与提示模板集成（Prompt Ensembling）

![CLIP 零样本分类推理流：将类别名填入文本模板经 Text Encoder 编码为分类权重向量，与 Image Encoder 提取的测试图特征做内积排序](../papers/clip/images/img_000.jpg)

推理阶段无需任何下游训练样本，文本编码器实质上充当了一个**按自然语言指令即时合成线性分类器权重的超网络（Hypernetwork）**。给定包含 $K$ 个类别名 $\lbrace c _ 1, \dots, c _ K \rbrace$ 的下游任务与 $M$ 个提示模板 $\lbrace \text{tpl} _ {m}(\cdot) \rbrace _ {m=1}^{M}$（例如 ImageNet 使用 $M=80$ 个覆盖不同画质、尺度与媒介的模板，如 `"a photo of a {label}."`、`"a bad photo of the {label}."`、`"a close-up photo of a {label}."`）：

1. **离线合成并缓存分类矩阵**：对每个类别 $k \in \lbrace 1, \dots, K \rbrace$，将 $M$ 个模板句分别过文本编码器并做 $\ell _ 2$ 归一化，在嵌入空间求均值后再次归一化，得到该类的原型权重向量：
   $$\bar{\mathbf{w}} _ {k} = \sum _ {m=1}^{M} \frac{\tilde{\mathbf{v}}(\text{tpl} _ {m}(c _ k))}{\lVert \tilde{\mathbf{v}}(\text{tpl} _ {m}(c _ k)) \rVert _ {2}}, \qquad \mathbf{w} _ {k} = \frac{\bar{\mathbf{w}} _ {k}}{\lVert \bar{\mathbf{w}} _ {k} \rVert _ {2}} \in \mathbb{R}^{d _ e}$$
   将 $K$ 个向量按行堆叠，即构成零样本分类权重矩阵 $\mathbf{W} _ {\text{zs}} \in \mathbb{R}^{K \times d _ e}$（以 ImageNet + `ViT-L/14` 为例，$\mathbf{W} _ {\text{zs}} \in \mathbb{R}^{1000 \times 768}$，仅占约 $3\text{ MB}$ 显存，只需预计算一次）。
2. **在线单塔前向**：新输入图像 $I$ 只需走一次视觉编码器得到 $\mathbf{u} \in \mathbb{R}^{d _ e}$，直接通过一次矩阵-向量乘法预测类别：
   $$\hat{y} = \arg\max _ {k \in \lbrace 1, \dots, K \rbrace} (\mathbf{W} _ {\text{zs}} \mathbf{u}) _ {k}$$

为什么直接喂裸单词 `"{label}"` 不好？因为 WIT 预训练文本几乎全是完整描述句，且裸词存在多义性歧义（例如 `crane` 既指鹤又指起重机，`boxer` 既指拳师犬又指拳击手）。改成 `"a photo of a {label}, a type of pet."` 既对齐了预训练文本分布，又消除了词义歧义。

---

## 关键实验与消融

CLIP 在超过 30 个视觉基准上系统评测了零样本迁移、表征线性探针与自然分布偏移鲁棒性（训练配置：全局 batch size $32768$，32 epochs 共过 128 亿图文样本；`RN50x64` 在 592 张 V100 上训 18 天，`ViT-L/14` 在 256 张 V100 上训 12 天）。

### 1. 零样本分类与线性探针主结果（Section 3.1–3.2, Table 1 & Figure 10）

| 模型 / 评测设定 | 预训练数据 | ImageNet Top-1 | 27 数据集胜出数（对比有监督 RN50） | 核心结论 |
| :--- | :--- | :---: | :---: | :--- |
| Visual N-Grams (Li et al., 2017) | YFCC100M (100M) | 11.5% | — | 早期开放 n-gram 零样本路线精度过低 |
| 有监督 ResNet-50（闭集训练） | ImageNet-1K (1.28M) | 76.2% | 基准线 | 仅能识别 ImageNet 1000 类，换任务须重训特征头 |
| **CLIP ViT-B/32（Zero-Shot）** | WIT (400M) | 63.2% | — | 轻量双塔零样本基线 |
| **CLIP ViT-L/14@224px（Zero-Shot）** | WIT (400M) | 75.3% | — | 缩小 patch 至 $14 \times 14$ 显著提升细粒度特征 |
| **CLIP ViT-L/14@336px（Zero-Shot）** | WIT (400M) | **76.2%** | **16 / 27 胜出** | 零训练样本追平有监督 RN50（Top-5 达 95.0%） |
| **CLIP ViT-L/14@336px（Linear Probe）** | WIT (400M) | **85.4%** | **21 / 27 刷新 SOTA** | 冻结主干只训线性层，超越 BiT-M 与 Noisy Student |

![CLIP ResNet 系列随算力（GFLOPs）增长的对数线性误差下降规律（论文 Scaling 实验曲线）](../papers/clip/images/img_001.jpg)

提示工程消融（Figure 4）：在 ImageNet 零样本分类中，仅将裸类名改为 `"A photo of a {label}."` 即提升 $+1.3\\%$；结合 80 个上下文模板在嵌入空间做集成（Prompt Ensembling），相比无提示基线合计提升近 **5 个百分点**，在算力缩放曲线上等价于节省了约 **$4\times$** 的预训练计算量。

### 2. 自然分布偏移鲁棒性（Section 3.3, Figure 13）

![CLIP 零样本模型与 ImageNet 有监督 ResNet-101 在 6 个分布偏移数据集上的准确率对比：ImageNet 同为 76.2%，在 ImageNet-R (+51.2%) 与 ImageNet-A (+74.4%) 上大幅抗退化](../papers/clip/images/img_005.jpg)

有监督模型常走“背景纹理与拍摄构图捷径”，一旦图像风格变为素描、卡通、遮挡或家庭杂乱视角就会崩盘。在标准 ImageNet 验证集上同样拿到 **76.2%** 的 `Zero-Shot CLIP (ViT-L/14@336px)` 与 `有监督 ResNet-101`，在 5 个分布外（OOD）测试集上呈现断层差距：

| 测试基准 | 偏移类型 | 有监督 ResNet-101 | Zero-Shot CLIP | 绝对差值 $\Delta$ |
| :--- | :--- | :---: | :---: | :---: |
| **ImageNet val** | 源分布 | 76.2% | 76.2% | 0.0% |
| **ImageNetV2** | 重新采集同分布样本 | 64.3% | **70.1%** | +5.8% |
| **ImageNet-R** | 艺术渲染 / 卡通 / 刺绣 | 37.7% | **88.9%** | **+51.2%** |
| **ObjectNet** | 家庭杂乱背景与非常规视角 | 32.6% | **72.3%** | **+39.7%** |
| **ImageNet Sketch** | 黑白手绘素描 | 25.2% | **60.2%** | **+35.0%** |
| **ImageNet-A** | 自然对抗难例 | 2.7% | **77.1%** | **+74.4%** |

同时论文 Figure 14 揭示了一个重要现象：如果把 CLIP 在 ImageNet 训练集上做有监督微调或拟合线性分类器，虽然源域 ImageNet 准确率涨到 85.4%，但它在上述分布偏移数据集上的**有效鲁棒性（Effective Robustness）反而比零样本版本略有回落**——对特定数据集做监督适配会重新引入该数据集的分布偏置。

---

## 失效边界与工程代价

CLIP 论文第 5、7 节坦诚剖析了双塔全局对比范式的硬伤，这些边界在具身机器人（Embodied AI）下游落地时尤为突出：

1. **空间方位、属性绑定与计数失明（“词袋化”表征）**：InfoNCE 损失只要求整图向量 $\mathbf{u}$ 与整句向量 $\mathbf{v}$ 靠近。互联网图文中很少需要区分“红方块在蓝杯子左边”与“蓝方块在红杯子左边”，导致全局池化后的 CLIP 特征近似退化为无序视觉概念集合（Bag-of-Concepts）。在机器人桌面抓取与放置任务中，直接用全局 CLIP 特征做条件控制极易发生**属性张冠李戴**与**左右/上下空间关系颠倒**；在论文测试的 `CLEVRCounts`（物体计数）与 `KITTI Distance`（前车距离估计）上，零样本 CLIP 表现接近随机猜测的简单基线。
2. **缺乏像素/区域级细粒度定位，且受限于低分辨率与短文本截断**：标准输入 $224 \times 224$（或 $336 \times 336$）经 patch 14 切分后，小物体与密集文字严重混叠；文本端硬上限 **76 个正文 token**（实际有效注意力集中在前 20 个 token 左右，详见 [Long-CLIP](/papers/long-clip/)），无法编码长程多步操作指令。因此具身操纵模型（如 CLIPort）必须额外并联一条高分辨率空间全卷积流（Spatial Stream）来补足“在哪里操作（Where）”，只用冻结 CLIP 提供“操作什么语义（What）”。
3. **真实分布外（True OOD）脆弱性**：在手写数字 `MNIST` 上，零样本 CLIP 准确率仅有 **88%**，甚至不如在原始像素上跑逻辑回归。原因在于 WIT 互联网照片中几乎只有印刷体数字而罕见白底黑字手写体——海量预训练并未消除深度学习的分布外泛化瓶颈，只是把“分布内”的边界撑大了；在工业内窥镜、卫星遥感（EuroSAT）、病理切片（PatchCamelyon）与红外/深度传感器图上同样会出现显著掉点。
4. **超大 Batch 显存与跨卡通信包袱**：InfoNCE 的梯度质量高度依赖批内负样本数 $N - 1$（$N = 32768$）。分布式训练时必须在所有 GPU 间执行 `all-gather` 汇总全局嵌入并维护 $N \times N$ 相似度归一化分母，单次从头训练需数百张高端 GPU，中小团队难以直接复现，这也直接催生了后续改用逐对 Sigmoid 损失的 [SigLIP](/papers/siglip/) 与引入 MIM 预训练热启动的 [EVA-CLIP](/papers/eva-clip/)。

---

## 技术谱系与导读关联

- **上游脉络**：继承了 GPT-2/GPT-3 的“大规模无任务特定预训练 + 自然语言提示零样本迁移”路线，以及 ConVIRT、InfoNCE / SimCLR 的对比表征学习框架。
- **同族演进（本站平行笔记）**：
  - 改损失函数解耦大 Batch：[SigLIP](/papers/siglip/) 用逐对二元交叉熵替代全局 Softmax，既能在 4 张芯片上训练，也成为 OpenVLA 等现代 VLA 的主力视觉塔。
  - 改训练配方与初始化：[EVA-CLIP](/papers/eva-clip/) 用掩码图像建模（MIM）初始化 + LAMB 优化器 + FLIP 50% 随机丢块把十亿级视觉塔训练成本砍掉大半。
  - 改交互粒度与文本长度：[FILIP](/papers/filip/) 将全局点积细化为图像 patch 与文本 token 的逐词最大相似度延迟交互；[Long-CLIP](/papers/long-clip/) 将有效文本窗口扩展至 248 token。
- **下游多模态与具身辐射**：[BLIP](/papers/blip/)、[BLIP-2](/papers/blip-2/)、[Flamingo](/papers/flamingo/)、[LLaVA](/papers/llava/) 与 [Qwen-VL](/papers/qwen-vl/) 均以 CLIP/OpenCLIP/EVA-CLIP 预训练的 ViT 作为“眼睛”，再通过交叉注意力或线性/MLP 投影器接入大语言模型生成文本；在机器人路线中，[RT-2](/papers/rt-2/) 与 [OpenVLA](/papers/openvla/) 进一步把这一“视觉编码 → 语言空间对齐”主干延伸至动作 token 输出。
- **导读位置**：对应本站导读 **[Ch08: VLM 地基 (I)——CLIP，教 AI 同时认图和认字](../guide/ch08-clip.md)**，是理解 **[Ch09: 从 BLIP-2 到 LLaVA](../guide/ch09-blip2-llava.md)** 与 **[Ch11–Ch12: VLA 具身策略](../guide/ch11-rt1-rt2.md)** 的第一块必修基石。

---

## 原文信息

- **论文标题**：Learning Transferable Visual Models From Natural Language Supervision
- **作者**：Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever（OpenAI）
- **发表会议**：ICML 2021
- **论文与代码**：[arXiv:2103.00020](https://arxiv.org/abs/2103.00020) · [github.com/openai/CLIP](https://github.com/openai/CLIP) · 本地全文快照 `papers/clip/paper.md`

```bibtex
@inproceedings{radford2021learning,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle={International Conference on Machine Learning (ICML)},
  pages={8748--8763},
  year={2021},
  organization={PMLR}
}
```
