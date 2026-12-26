---
title: OneLLM
slug: onellm
topic: multimodal
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2312.03700'
venue: CVPR
year: 2024
era: classic
num: 69
generated_at: 2026-07-01T00:00:00.000Z
---

# OneLLM: One Framework to Align All Modalities with Language

## 一句话总结（TL;DR）

OneLLM 彻底抛弃了“为每种传感器单独维护一套重型专用编码器与专属投影头”的拼装路线，仅用**极轻量卷积切片器 + 全模态共享的单一冻结 CLIP-ViT 通用编码器 + 内置 $K = 3$ 软路由专家混合的万能投影模块（UPM）**，通过“先图像打底、再渐进扩展”的课程策略，将**图像、视频、音频、3D 点云、深度图、法线图、IMU 运动流与大脑 fMRI 信号**八种模态统一对齐进 **LLaMA-2-7B** 语言空间。

---

## 场景与核心痛点

当一个多模态系统从实验室的“看图聊天”走向复杂具身智能体或脑机/穿戴交互终端时，接入的传感器种类会迅速膨胀到三维点云（激光/深度相机）、表面法线（几何朝向）、双耳音频、连续视频、6 轴 IMU 乃至功能性磁共振脑信号（fMRI）。

在 OneLLM 之前，哪怕是主打多模态接入的 [ImageBind](/papers/imagebind/) 或 [AnyMAL](/papers/anymal/)，在系统架构上仍然卡在两个深层瓶颈里：

1. **“一模态一专网”的编码器与投影头膨胀**：AnyMAL 为了接 4 种模态，必须在显存里同时维护 CLIP ViT-G（图像）、InternVideo（视频）、CLAP（音频）、IMU2CLIP（惯导）四套截然不同的预训练编码器和四套独立对齐器。每增加第 $M + 1$ 种传感器（例如大脑 fMRI 或稠密法线图），首先得祈祷社区里有人已经训好过对应的 `fMRI2CLIP` 大编码器——一旦没有现成的文本预对齐编码器，整条流水线就寸步难行，参数量与维护复杂度随模态数线性恶化。
2. **极度稀缺模态孤立训练必过拟合，无法借力富数据模态**：互联网图文对有数十亿条，而 3D 物体描述（Cap3D/Objaverse）只有数十万条，人体自然场景大脑 fMRI 扫描（NSD 数据集）更是只有区区数千至上万条高噪样本。如果给每种模态各自配独立的投影网络分开训练，fMRI 和 IMU 的投影层根本吃不饱数据，完全无法复用在海量图像-文本对上已经磨合好的“特征空间 $\to$ LLM 词空间”翻译几何结构。

OneLLM 给出的工程破局非常干脆：**既然预训练 ViT 本质上是一个强悍的通用序列关系提取器，那就让八种模态仅在最前端过一层极薄的 1D/2D 卷积切成同维词元，全部共用同一个冻结的 CLIP ViT-L/14 编码器，再共用同一个带动态软路由的 MoE 万能投影模块（UPM），让冷门传感器直接骑在图像铺好的高速公路上接入大模型。**

---

## 方法拆解

### 1. 轻切片 + 共享通用编码器 + 软路由 MoE 万能投影模块（UPM）

OneLLM 全系统基于 **LLaMA-2-7B**（隐藏维 $d _ {\text{LLM}} = 4096$），前端感知到词嵌入空间的映射由三个紧密衔接的模块构成：

```text
8 种异构原始信号                  1. 极轻模态切片器         2. 共享通用编码器            3. 万能投影模块 UPM (~606M)
  ├─ 图像 [3×224×224]        ──► 2D Conv (14×14) ──┐
  ├─ 视频 [T×3×224×224]      ──► 2D Conv + 时序池化─┤
  ├─ 音频 [128×T 梅尔频谱]    ──► 2D Conv (16×16) ──┤
  ├─ 深度/法线 [3×224×224]   ──► 2D Conv (14×14) ──┼─► F_m^(0) [L_m×1024] ──► [全程冻结 CLIP ViT-L/14]
  ├─ 3D 点云 [P×6 XYZ+RGB]   ──► 1D Conv / 点块投影┤                            (24层共享 Transformer)
  ├─ IMU 惯导 [6×2000 时序]  ──► 1D 多尺度卷积    ──┤                                     │
  └─ 大脑 fMRI [V 维体素向量] ──► 1D 线性分块切片  ──┘                                     ▼
                                                                              编码特征 F_m [L_m × 1024]
                                                                                         │
                     专属可学习模态词元 M_m [N_q × 1024] (身份标签 + 定长瓶颈摘要) ─────────┤ 拼接 [(N_q + L_m) × 1024]
                                                                                         ▼
                                                                     ┌───────────────────────────────────────┐
                                                                     │ UPM 多层软路由专家混合块 (K = 3 专家)   │
                                                                     │ Soft Router w = Softmax(W_r x)        │
                                                                     │ y = w_1·E_1(x) + w_2·E_2(x) + w_3·E_3 │
                                                                     └───────────────────┬───────────────────┘
                                                                                         │ 仅截取前 N_q 个模态词元输出 + 线性投射
                                                                                         ▼
                                                                     定长语言前缀 Z_m [N_q × 4096] ──► LLaMA-2-7B ──► 文本回答
```

各模块的精确张量维度与数学机制如下：

**（1）轻量模态专属切片器（Modality-Specific Tokenizers）**

把八种维度截然不同的原始传感器数组统一拉成宽度 $D = 1024$（与 CLIP ViT-L/14 内部隐藏维严格一致）的初始词元序列 $\mathbf{F} _ {m} ^ {(0)} \in \mathbb{R} ^ {L _ {m} \times 1024}$：
- **二维空间/频谱类（图像、视频帧、深度图、法线图、音频梅尔谱）**：直接用单层步长卷积（如 $14 \times 14$ 核切 $224 \times 224$ 图像得 $L _ {\text{img}} = 256$ 个词元；深度图转伪三通道或法线图同理；音频转二维梅尔频谱后用步长二维卷积切片）。
- **三维与一维非视觉类（点云、IMU、fMRI）**：3D 点云（如 $8192$ 个点）经 FPS + KNN 局部点簇聚合与极薄卷积压成点块词元；Ego4D 的 $6 \times 2000$ 惯导信号与 NSD 的一维高维大脑皮层 fMRI 体素向量分别通过轻量 1D 卷积层切分成长度为 $L _ {m}$、维度为 $1024$ 的序列，并加上各自可学习的位置编码。

**（2）全模态共享冻结通用编码器（Universal Encoder）**

所有八种模态切片后的 $\mathbf{F} _ {m} ^ {(0)} \in \mathbb{R} ^ {L _ {m} \times 1024}$ **不走任何独立骨干，全部送入同一个全程冻结的预训练 CLIP ViT-L/14**（$24$ 层 Transformer，$16$ 头，宽度 $1024$），输出高阶上下文特征 $\mathbf{F} _ {m} = \Phi _ {\text{ViT}}(\mathbf{F} _ {m} ^ {(0)}) \in \mathbb{R} ^ {L _ {m} \times 1024}$。这一步利用了预训练 ViT 自注意力层跨领域通用的序列局部-全局模式提取能力（与 Lu et al. *Frozen Pretrained Transformers as Universal Computation Engines* 同源），把八模态的骨干参数开销瞬间压成常数 $O(1)$。

**（3）万能投影模块（UPM）：可学习模态词元 + $K = 3$ 动态软路由 MoE**

不同模态的词元序列长度 $L _ {m}$ 相差悬殊（单图 $256$，多帧视频上千，音频/fMRI 各异），且统一编码器出来的特征仍带有模态统计偏移。如果只放一个死板的单路 Q-Former，八种模态会在同一组权重里剧烈梯度打架；如果放八个独立投影器，冷门模态又蹭不到图像预训练红利。UPM 用两个设计同时化解这两个矛盾：

1. **可学习模态词元（Modality Tokens，$\mathbf{M} _ {m} \in \mathbb{R} ^ {N _ {q} \times 1024}$）**：为第 $m$ 种模态分配固定数量 $N _ {q}$ 个可学习查询向量，拼接到编码特征前方组成 $\mathbf{X} _ {m} ^ {(0)} = [\mathbf{M} _ {m}; \mathbf{F} _ {m}] \in \mathbb{R} ^ {(N _ {q} + L _ {m}) \times 1024}$。它一箭双雕：一方面充当**显式模态身份开关**提示后续路由器当前来的是音频还是点云；另一方面在自注意力交互后**只截取前 $N _ {q}$ 个位置的输出**经线性层 $\mathbb{R} ^ {1024 \times 4096}$ 送进 LLaMA-2-7B，把任意变长输入 $L _ {m}$ 统一蒸馏成定长 $N _ {q}$ 个语言空间前缀词元 $\mathbf{Z} _ {m} \in \mathbb{R} ^ {N _ {q} \times 4096}$（对于多帧视频则逐帧提取再池化拼接）。
2. **动态软路由投影专家混合（Soft-Routed Projection Experts）**：在 UPM 的每一层中，并排放置 $K$ 个结构相同的 Transformer 投影专家子网 $\lbrace E _ {1}, \dots, E _ {K} \rbrace$（消融实验确定 **$K = 3$、总参数量 $606\text{M}$** 为性价比甜区）以及一个轻量线性软路由器 $W _ {r} \in \mathbb{R} ^ {K \times 1024}$。对于序列中第 $j$ 个输入词元向量 $\mathbf{x} _ {j} \in \mathbb{R} ^ {1024}$，路由器计算全部 $K$ 个专家的连续 Softmax 权重并做凸组合输出：

$$w _ {j, k} = \frac{\exp(\mathbf{r} _ {k} ^ {\top} \mathbf{x} _ {j})}{\sum _ {l = 1} ^ {K} \exp(\mathbf{r} _ {l} ^ {\top} \mathbf{x} _ {j})}, \quad \mathbf{y} _ {j} = \sum _ {k = 1} ^ {K} w _ {j, k} \cdot E _ {k}(\mathbf{x} _ {j})$$

其中 $\mathbf{r} _ {k} ^ {\top}$ 为路由矩阵 $W _ {r}$ 的第 $k$ 行。注意这里刻意采用**稠密软路由（Soft Router）**而非稀疏 Top-1 硬路由（Sparse Router）：所有 $K = 3$ 个专家在阶段一都先用海量图文对预训练成熟，当阶段二、阶段三接入点云或 fMRI 时，每个词元都能按连续比例平滑混调三个已成熟的图像投影专家，彻底规避了稀疏 MoE 常见的路由坍缩与冷门模态梯度断流。

### 2. 三阶段渐进式对齐课程与 200 万多模态指令微调

如果第一天就把 $10 ^ {7}$ 级图像和 $10 ^ {3}$ 级 fMRI 混在一个池子里从头训，小模态要么被彻底淹没，要么过采样几千倍立刻死记硬背。OneLLM 设计了严密的渐进对齐流水线：

```text
Stage I-1 (修通主干高速路)：仅喂海量【图像-文本】对 ──► 训练图像切片器 + UPM (全部 K=3 专家与路由器)，冻结 CLIP 与 LLaMA-2
       │
       ▼ (此时 K=3 个投影专家已彻底掌握“1024维特征 → 4096维 LLaMA 词嵌入”的通用几何映射)
Stage I-2 (扩展中规模模态)：并入【视频 + 音频 + 3D 点云 + 深度/法线】配对描述 + 少量图像防遗忘回放
       │
       ▼
Stage I-3 (冷门传感器搭便车)：并入极稀缺【Ego4D IMU + NSD 大脑 fMRI】配对描述，只调轻切片器、模态词元与软路由混配比例
       │
       ▼
Stage II  (全模态统一指令微调)：构建 200 万条覆盖全部 8 模态的 QA/Caption 指令集，联合微调 UPM + LLaMA-2 (LoRA / 解冻)
```

全流程统一优化标准下一词元交叉熵 $\mathcal{L} = - \sum _ {t = 1} ^ {T} \log p _ {\theta}(s _ {t} \mid \mathbf{Z} _ {m}, s _ {< t})$，无需为任何传感器单独设计对比或重构辅助损失。

### 3. 最小手算算例：软路由（Soft Router）相对固定均值与硬路由的表达力差异

结合原论文 Table 7b 的消融数据，我们用一组 $K = 3$ 专家的玩具数值走一遍单步前向，看清为什么把动态软路由退化成固定权重（Constant Router，$w _ {k} \equiv 1 / 3$）会导致 NoCaps 字幕暴跌 **$6.0$ 个 CIDEr 点**（$115.8 \to 109.8$）、VQAv2 跌 **$3.9$ 个百分点**（$71.6\% \to 67.7\%$）：

设在 $2$ 维简化特征切片上，经图像预训练分化出的三个专家对某输入词元 $\mathbf{x}$ 的投影输出分别为：
- $E _ {1}(\mathbf{x}) = [2.0, \; 0.0] ^ {\top}$（擅长高频空间纹理与边缘）；
- $E _ {2}(\mathbf{x}) = [0.0, \; 2.0] ^ {\top}$（擅长三维几何轮廓与深度结构）；
- $E _ {3}(\mathbf{x}) = [-1.0, \; 1.0] ^ {\top}$（擅长时序波动与抽象语义汇总）。

当接入一个 **3D 点云词元** $\mathbf{x} _ {\text{pc}}$（拼接了点云模态词元偏置）时，软路由器打分 logits 为 $W _ {r} \mathbf{x} _ {\text{pc}} = [0.0, \; \ln 8, \; \ln 1] ^ {\top} = [0.0, \; 2.0794, \; 0.0] ^ {\top}$：
1. **计算 Soft Router 权重与输出**：
   $$\sum _ {l = 1} ^ {3} \exp(z _ {l}) = e ^ {0} + e ^ {\ln 8} + e ^ {0} = 1 + 8 + 1 = 10 \implies \mathbf{w} = [0.1, \; 0.8, \; 0.1] ^ {\top}$$
   $$\mathbf{y} _ {\text{soft}} = 0.1 \begin{bmatrix} 2.0 \\ 0.0 \end{bmatrix} + 0.8 \begin{bmatrix} 0.0 \\ 2.0 \end{bmatrix} + 0.1 \begin{bmatrix} -1.0 \\ 1.0 \end{bmatrix} = \begin{bmatrix} 0.10 \\ 1.70 \end{bmatrix}$$
   主轴精准落在几何专家 $E _ {2}$ 上（$1.70$），同时保留了 $10\%$ 的 $E _ {1}$ 与 $E _ {3}$ 细节补偿，且三个专家全部有非零反向梯度 $\frac{\partial \mathcal{L}}{\partial E _ {k}} = w _ {k} \frac{\partial \mathcal{L}}{\partial \mathbf{y}}$。
2. **退化为 Constant Router（$w _ {k} = 1 / 3$）**：
   $$\mathbf{y} _ {\text{const}} = \frac{1}{3} \begin{bmatrix} 2.0 + 0.0 - 1.0 \\ 0.0 + 2.0 + 1.0 \end{bmatrix} = \begin{bmatrix} 0.33 \\ 1.00 \end{bmatrix}$$
   原本不适配点云的纹理专家 $E _ {1}$ 强行掺入 $1 / 3$ 噪声，把有效几何分量从 $1.70$ 冲淡到 $1.00$，反向传播还逼着所有专家去拟合所有模态的平均妥协解。
3. **退化为 Top-1 Sparse Router**：只选 $\arg\max$ 专家 $E _ {2}$，输出 $[0.0, \; 2.0] ^ {\top}$，$E _ {1}, E _ {3}$ 梯度截断为 $0$，丢失跨专家细微组合能力（实测 NoCaps 掉 $3.0$ 点至 $112.8$）。

---

## 关键实验与消融

所有实验指标引自 CVPR 2024 原论文（arXiv:2312.03700）Table 1–7，均由**同一套权重的 OneLLM-7B** 测得。

### 1. 八大模态全线定量表现汇总（Table 1–6 & §4.2）

| 模态类别 | 核心评测基准与指标 | 既有专用/多模态基线对照 | OneLLM-7B (同一套统一模型) |
| :--- | :--- | :--- | :---: |
| **图像-文本** (Table 1) | VQAv2 / GQA / OKVQA / TextVQA / ScienceQA / VizWiz | 追平或超越同规模多模态通才模型（如 PandaGPT、ImageBind-LLM） | **71.6% / 59.5% / 58.9% / 63.4% / 60.0% / 45.9%** |
| **视频-文本** (Table 2) | NextQA / How2QA / MSVD-QA (Acc) / VATEX (CIDEr) | 超越 Video-LLaMA、ChatBridge 等多分支视频 LLM | **57.3% / 65.7% / 56.5% / 43.8 CIDEr** |
| **音频 & 音视频** (Table 3, 4) | Clotho 字幕 (CIDEr) / Clotho-AQA / MUSIC-AVQA / AVSD | 大幅领先 ImageBind-LLM 与 Macaw-LLM | **29.1 CIDEr / 57.9% / 47.6% / 74.5 CIDEr** |
| **3D 点云** (Table 5, Objaverse) | 3D 物体字幕 BLEU-1 / ROUGE-L / METEOR & GPT-4 分类率 | PointLLM-7B (专用点云 LLM): 8.0 / 11.1 / 15.2 / **47.5%**；InstructBLIP-7B: 11.2 / 13.9 / 14.9 / 38.5% | **42.2 / 45.3 / 20.3**（字幕全面碾压） / **44.5%** |
| **深度 / 法线图** (Table 6) | NYUv2 / SUN RGB-D 室内几何场景分类 (Acc %) | [ImageBind](/papers/imagebind/) 零样本: 31.4% (NYUv2) / 29.8% (SUN) | **36.2%** (+4.8 pt) / **35.1%** (+5.3 pt) |
| **稀缺 IMU & 大脑 fMRI** | Ego4D IMU 动作描述 (2K 测试集) / NSD 大脑信号解码描述 | 无专用预训练大编码器直接搭便车接入 | IMU: **24.9 CIDEr / 19.5 ROUGE-L**；fMRI: **31.7 CIDEr / 25.1 ROUGE-L** |

### 2. 万能投影模块（UPM）核心消融（Table 7）

在控制相同训练数据子集下，在图像（NoCaps CIDEr、VQAv2）、音频（ClothoQA）与视频（MSVDQA）四项基准上检验 UPM 组件设计：

| 消融实验组 | 具体配置 | UPM 参数量 | NoCaps (CIDEr) | VQAv2 (Acc) | ClothoQA (Acc) | MSVDQA (Acc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **专家数量 $K$** | $K = 1$ 单路大投影器（同参数加宽加深） | 616M | **114.9** | 71.6 | **58.8** | 56.0 |
| **专家数量 $K$** | **$K = 3$ 专家混合（默认配置）** | **606M** | 114.6 | **71.7** | 58.2 | **56.7** |
| **专家数量 $K$** | $K = 5$ 专家混合 | 611M | 114.6 | **71.7** | 58.2 | **56.7** |
| **路由机制** | Constant Router（固定等权相加） | 606M | 109.8 (-6.0) | 67.7 (-3.9) | 56.2 (-1.2) | 55.3 (-1.5) |
| **路由机制** | Sparse Router（离散 Top-1 硬选择） | 606M | 112.8 (-3.0) | 71.1 (-0.5) | 56.7 (-0.7) | 55.7 (-1.1) |
| **路由机制** | **Soft Router（连续动态加权，默认）** | **606M** | **115.8** | **71.6** | **57.4** | **56.8** |

---

## 失效边界与工程代价

1. **冻结视觉 CLIP 骨干对非二维栅格信号的结构性偏置**：让 1D 脑电/fMRI 体素向量、6 轴 IMU 时序流与无序 3D 点云强行通过一个在二维自然照片上训出来的冻结 CLIP ViT-L/14，虽然能跑通语义描述，但二维视觉注意力的归纳偏置并不匹配三维旋转等变性或高频惯导动力学。例如在 Ego4D IMU 描述上，OneLLM-7B（24.9 CIDEr）明显低于使用了专用对比预训练 `IMU2CLIP` + 70B 主干的 [AnyMAL](/papers/anymal/)（52.5 CIDEr）；在 Objaverse 点云分类上（44.5%）也略逊于带专用点云骨干的 PointLLM-7B（47.5%）。
2. **软路由 MoE 并未节省单次推理 FLOPs**：不同于稀疏 MoE（每次只激活 1 个专家省算力），OneLLM 的 Soft Router 对每个输入词元都要**完整跑完 $K = 3$ 个投影专家的全部前向计算**再加权求和（约 $606\text{M}$ 参数全激活），加上前置 $300\text{M}$ 的 CLIP ViT-L/14，感知前端就要吃掉近 $1\text{B}$ 稠密计算量。
3. **定长模态词元瓶颈限制长时序与超高分辨率定位**：不论输入是一段长视频还是精细三维扫描，经过 UPM 后都被 $N _ {q}$ 个模态摘要词元截断压缩，只适合场景级问答与字幕生成，无法直接输出毫米级三维抓取位姿或逐帧密集时间戳。
4. **冷门模态的上限仍被真实物理配对数据锁死**：渐进对齐只能帮 NSD fMRI 解决“怎么说通顺人话”的解码接口问题，受限于单被试核磁扫描极高的数据噪声与个体大脑解剖差异，跨被试零样本脑信号解码距离实用依然遥远。

---

## 技术谱系与导读关联

- **直接前序演化链**：
  - [ImageBind](/papers/imagebind/) 证明了六种模态可以靠图像中介绑进同一个 $1024$ 维向量空间，但缺 LLM 对话层且每模态一个独立编码器；
  - [AnyMAL](/papers/anymal/) 接上了 70B LLaMA-2 对话推理，但依然保留了“一模态一专用预对齐编码器 + 一专属投影器”的沉重动物园；
  - **OneLLM** 把编码器和投影器彻底收敛成**单一冻结 ViT + 单一软路由 MoE 投影器**，把新增第 $9$ 种传感器的架构改动压到了“写一个几万参数的 1D/2D 卷积头 + 几个模态词元”。
- **与具身 VLA 轻量化路线的呼应**：OneLLM“砍掉外挂异构专用编码器、靠共享 Transformer 处理原始切片”的思路，在机器人操作领域被进一步推向极致——[MLA](/papers/mla/) 连前置冻结 CLIP-ViT 和 UPM 都一并砍掉，直接把 RGB、3D 点云与触觉切片塞进 LLaMA-2 自身的前 8 层做几何对比对齐。
- **导读定位**：对应导读 [Ch18: 多模态生态](../guide/ch18-multimodal.md) 中“从多编码器拼装走向统一多模态骨干与动态路由对齐”的代表节点。

---

## 原文信息

- **论文标题**：OneLLM: One Framework to Align All Modalities with Language
- **作者**：Jiaming Han, Kaixiong Gong, Yiyuan Zhang, Jiaqi Wang, Kaipeng Zhang, Dahua Lin, Yu Qiao, Peng Gao, Xiangyu Yue（上海人工智能实验室 & 香港中文大学 MMLab）
- **发表会议**：CVPR 2024（arXiv:2312.03700）
- **代码与权重**：https://github.com/csuhan/OneLLM

```bibtex
@inproceedings{han2024onellm,
  title     = {{OneLLM}: One Framework to Align All Modalities with Language},
  author    = {Han, Jiaming and Gong, Kaixiong and Zhang, Yiyuan and Wang, Jiaqi and Zhang, Kaipeng and Lin, Dahua and Qiao, Yu and Gao, Peng and Yue, Xiangyu},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {26584--26595},
  year      = {2024},
  url       = {https://arxiv.org/abs/2312.03700}
}
```
