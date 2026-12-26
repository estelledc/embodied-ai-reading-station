---
title: "AnyMAL: An Efficient and Scalable Any-Modality Augmented Language Model"
slug: anymal
topic: multimodal
difficulty: ⭐⭐⭐
status: deep-read
来源: papers/anymal/paper.md
venue: EACL
year: 2023
era: classic
num: 66
generated_at: 2026-07-01
---

# AnyMAL: An Efficient and Scalable Any-Modality Augmented Language Model

## 一句话总结（TL;DR）

Meta 提出的 **AnyMAL** 在全程冻结开源旗舰大模型 **LLaMA-2-70B-chat** 的前提下，选用已具备文本对比先验的编码器（CLIP、CLAP、InternVideo、IMU2CLIP）配合轻量投影层将**图像、视频、音频、6 轴 IMU 运动传感器**统一映射为 $32\text{–}64$ 个词空间伪词元，通过 **4/8-bit 主干量化实现单张 80GB A100 训练 70B 模态对齐器**，并在人工采集的 **60K 多模态指令集（MM-IT）** + 开源合成 150K 数据上做 LoRA 微调，打通多传感器交错输入的复杂推理。

---

## 场景与核心痛点

可穿戴智能眼镜（如 Meta Ray-Ban）与移动机器人在真实环境中同时产生第一视角画面、环境音频与惯性测量单元（IMU 加速度计 + 陀螺仪）时序流。用户发出的指令往往跨越多个感官且要求深层世界知识推理——例如同步传入一张海湾大桥风景照与一段手腕骑行 IMU 波形，要求系统“结合我当前的运动状态和眼前景色写一段社交动态，并推荐附近的安全路线”（见原论文图 1 右侧）。

在 AnyMAL 之前，把开源多模态大模型推向 **70B 参数规模 + 多传感器覆盖**面临四道工程死锁：

1. **模态局限在静态单图**：[BLIP-2](/papers/blip-2/) 与 [LLaVA](/papers/llava/) 只接了 RGB 图像编码器，工业与具身设备标配的连续音频、视频流与 6 轴 IMU 运动信号被挡在门外；而 [ImageBind](/papers/imagebind/) 虽然绑齐了六种模态的 $1024$ 维全局检索向量，却没有接入自回归大语言模型做开放式问答推理。
2. **70B 级大模型多模态训练显存爆炸**：[Flamingo](/papers/flamingo/) 在 70B/80B 语言主干层间插入上百亿交叉注意力参数，[PaLM-E](/papers/palm-e/) 更是对 562B 闭源主干做全参微调。即便只冻住 70B 主干训输入投影层，常规 FP16 全精度前向与反向传梯度也必须依赖 FSDP 多卡分片，普通实验室根本训不起 $2$ 亿级图文对齐。
3. **视觉自监督特征与文本空间“排异”**：如果随便拿一个纯视觉自监督编码器（如 DINOv2）硬接线性层喂给冻结 LLM，由于其原始特征聚类按几何纹理而非语言概念排列，在冻结 LLM 上会出现灾难性的语义失明（原论文实测 TextVQA 暴跌至 $13.7\%$）。
4. **指令微调高度依赖闭源 GPT-4 蒸馏且任务肤浅**：早期开源 VLM 大量靠调用商业 ChatGPT/GPT-4 接口改写 COCO 短标题，不仅存在商业许可传染风险，而且生成的问题大多停留在“图里有几个人”的浅层识别，缺乏创意写作、跨模态因果推断等高阶指令。

![Figure 1：AnyMAL 多模态自由指令响应示例——统一处理静态图像穿搭建议与文学创作、环境音频情景推断、IMU 运动传感器状态感知，以及右下角“图像 + 骑行 IMU”交错输入的联合推理](../papers/anymal/images/img_000.jpg)

---

## 方法拆解

### 1. 预对齐编码器动物园与输入伪词元对齐架构

AnyMAL 严格坚持“**绝对不改 LLM 内部结构，一切异构传感器在词嵌入入口处统一翻译成定长前缀伪词元**”的架构契约（见下方原论文图 2）。

![Figure 2：AnyMAL 两阶段训练框架——(a) 模态对齐预训练阶段冻结 LLaMAv2 与各模态编码器，仅回传红色梯度箭头训练投影层；(b) 多模态指令微调（MM-IT）阶段在拼接系统指令与模态词元的同时挂载轻量 LoRA 模块](../papers/anymal/images/img_001.jpg)

四个接入模态的编码器选型、投影器结构与精确张量维度变换如下（以 LLaMA-2-70B-chat 为主干，词嵌入维 $d _ {\text{LLM}} = 8192$；13B 版为 $5120$）：

| 模态 $m$ | 冻结预对齐编码器 $g _ {m}(\cdot)$ | 为什么必须选它（文本先验） | 可训对齐投影器 $\text{Projection} _ {\theta}$ | 输出伪词元形状 $\mathbf{Z} _ {m}$ | 对齐预训练数据规模 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **图像** | CLIP **ViT-G/14** ($224 ^ {2}$) 或 ViT-L ($336 ^ {2}$) | 数十亿图文对比预对齐；纯视觉 DINOv2 对照组严重掉点 | **6 层 Perceiver Resampler**（含 $K = 64$ 个可学习潜查询） | $64 \times 8192$ | **200M**（CAT 清洗 + 人脸模糊后的 LAION-2B） |
| **视频** | **InternVideo**（采样 8 帧）或 4 帧 ViT-G | 视频-文本对比预训练骨干 | **4 层 Perceiver Resampler**（$K = 32$ 个潜查询） | $32 \times 8192$ | **28M**（HowTo100M 视频与 ASR 字幕对） |
| **音频** | **CLAP**（音频-文本对比模型） | 频谱特征已落入文本近邻语义簇 | **单层 Linear 线性映射** | $32 \times 8192$ | **2.2M**（AudioSet 2.1M + AudioCaps 46K + Clotho 5K） |
| **运动传感 (IMU)** | **IMU2CLIP**（6 轴加速度+陀螺仪） | 第一视角运动序列已对齐 Ego4D 文本空间 | **单层 Linear 线性映射** | $32 \times 8192$ | **528K**（Ego4D 同步 IMU 窗口与动作叙述） |

对于输出变长补丁序列 $\mathbf{F} _ {m} = g _ {m}(X _ {\text{mod}}) \in \mathbb{R} ^ {N _ {m} \times d _ {m}}$ 的视觉通道，Perceiver Resampler 初始化固定个数 $K$ 的可学习潜查询矩阵 $\mathbf{H} _ {\text{lat}} \in \mathbb{R} ^ {K \times d _ {\text{LLM}}}$，经 $L _ {r}$ 层交叉注意力（Query 为 $\mathbf{H} _ {\text{lat}}$，Key/Value 为 $\mathbf{F} _ {m}$ 与 $\mathbf{H} _ {\text{lat}}$ 拼接）提取定长伪词元序列（原论文式 2）：

$$\mathbf{Z} _ {\text{mod}} = \text{Projection} _ {\theta}\left( \mathbf{H} _ {\text{lat}}, \; g _ {m}(X _ {\text{mod}}) \right) \in \mathbb{R} ^ {K \times d _ {\text{LLM}}}$$

原论文 Figure 4 在 13B 模型上的超参扫描揭示了一个非常实用的规律：把视觉伪词元数从 $K = 64$ 翻四倍到 $256$、或把批大小从 $2048$ 暴力拉到 $16384$，预训练损失几乎没有改善；真正让收敛损失大幅跳降的是**将 Perceiver Resampler 深度从 $2$ 层加厚到 $6$ 层**——投影器自身的非线性重采样表达力远比堆词元数量划算。

### 2. 两阶段训练目标、量化单卡加速与交错拼贴推理

**（1）阶段一：4/8-bit 主干量化模态对齐预训练（§3.1）**

给定成对数据 $(X _ {\text{mod}}, X _ {\text{text}})$，将伪词元前缀 $\mathbf{Z} _ {\text{mod}}$ 与字幕文本词嵌入 $\mathbf{Z} _ {\text{text}} \in \mathbb{R} ^ {L \times d _ {\text{LLM}}}$ 沿序列维拼接，最大化文本下一词元自回归对数似然（原论文式 1）：

$$\log p(X _ {\text{text}} \mid X _ {\text{mod}}) = \sum _ {i = 1} ^ {L} \log p _ {\theta}\left( X _ {\text{text}} ^ {[i]} \mid \mathbf{Z} _ {\text{mod}}, \mathbf{Z} _ {\text{text}} ^ {[1 : i - 1]} \right)$$

此阶段冻结编码器 $g _ {m}$ 与 LLaMA-2，并对冻结的 LLaMA-2-70B 权重实施 **4-bit / 8-bit 量化驻留显存**，仅以高精度更新各模态投影器参数 $\theta$（图像分支有效批大小 $2048$，跑 $100\text{k}$ 步）。虽然量化主干在训练时的交叉熵损失数值比全精度 FSDP 略高一截，但对齐学出来的投影器在**推理阶段无缝切回 FP16 全精度 LLaMA-2-70B** 后，生成质量与全精度训练完全一致。

**（2）阶段二：严格多模态指令微调（MM-IT + LoRA，§3.2）**

为了让模型摆脱“只会复述短字幕”的惯性，团队构建了两部分完全不依赖闭源 GPT-4 的指令集：
- **60K 人工精标集**：基于 CC 授权公开图像/音视频，硬性规定标注员出的题目**不看多模态上下文绝无可能靠纯文本常识蒙对**（例如下方原论文表 1 实拍图：要求根据两只海鸥在餐桌边对峙展翅的具体姿态编写带角色对话的短篇故事，或读取传单上的电话号码）。
- **150K 全开源合成集**：直接用开源 **LLaMA-2-70B** 读取图像的多条描述、物体列表与边界框坐标自动合成复杂问答。

![Table 1 人工精标 MM-IT 样本配图：两只海鸥在户外空餐桌旁争夺剩餐（左鸟展翅张喙威慑、右鸟悬停犹豫），用于训练和评测严格绑定视觉细节的开放式创作指令](../papers/anymal/images/img_002.jpg)

微调输入拼为 `[<system> <instruction> <modality_tokens>]`，在继续更新投影器的同时，向 LLaMA-2 注意力层挂载 **LoRA 低秩矩阵**（秩 $r = 64$，缩放 $\alpha = 16$，批大小 $128$，学习率 $10 ^ {-5}$，仅训 $3000$ 步）。推理时，由于每种模态都独立投射到了同一个 $8192$ 维词嵌入空间，用户无需额外训练交错配对数据，即可直接按 `[Z_img, Z_imu, Z_text]` 任意拼贴多传感器前缀做零样本组合推理。

```text
[多传感器交错输入推理流]
  RGB 照片 ──► 冻结 CLIP ViT-G ──► 6层 Resampler ──► Z_img [64 × 8192] ─┐
  骑行 IMU ──► 冻结 IMU2CLIP   ──► 1层 Linear    ──► Z_imu [32 × 8192] ─┼─► 沿序列拼接 [96 + L_txt] × 8192
  用户提问 ──► LLaMA 分词嵌入   ───────────────────► Z_txt [L  × 8192] ─┘            │
                                                                                     ▼
                                                           FP16 全精度 LLaMA-2-70B (+ 可选 LoRA) ──► 联合推理文本回复
```

### 3. 最小手算显存账本：为什么量化冻结能让单张 80GB A100 训动 70B 大模型

常规认知里 70B 模型连单卡塞权重都塞不下，AnyMAL 是怎么在 **单张 80GB VRAM A100、batch size = 4** 下跑通阶段一对齐训练的？我们逐项核算显存（$1\text{ GB} \approx 10 ^ {9}\text{ Bytes}$）：

1. **传统 FP16 全参微调 vs FSDP 冻结主干**：
   - 若全参微调 70B（混合精度 AdamW：FP16 权重 $2\text{ B}$ + FP16 梯度 $2\text{ B}$ + FP32 主权重/一阶动量/二阶方差 $12\text{ B} = 16\text{ Bytes/param}$），仅静态状态就需要 $70 \times 16 = 1120\text{ GB}$，至少要 $16\text{–}32$ 张 80GB A100。
   - 即便冻结 70B 主干不存其梯度与优化器状态，单份 **FP16 权重本身就占 $70 \times 2 = 140\text{ GB} > 80\text{ GB}$**，单卡直接 OOM，被迫上多卡 FSDP 跨卡通信切分权重。
2. **AnyMAL 4-bit 量化冻结主干 + FP16/BF16 可训对齐器**：
   - **冻结 70B 主干权重（4-bit NF4/INT4）**：每参数占 $0.5\text{ Bytes}$，加上分块量化缩放因子（约 $0.03\text{ Bytes/param}$），主干静态显存骤降至：
     $$M _ {\text{LLM}} = 70 \times 10 ^ {9} \times 0.53\text{ B} \approx 37.1\text{ GB}$$
     且由于完全冻结，**主干梯度显存 $= 0\text{ GB}$，主干 Adam 优化器状态 $= 0\text{ GB}$**！
   - **冻结 CLIP ViT-G/14 编码器（约 $1.8\text{B}$ 参数，FP16）**：$1.8 \times 2 \approx 3.6\text{ GB}$（亦可预提特征落盘省去）。
   - **可训 6 层 Perceiver Resampler（隐藏维 $8192$，约 $0.5\text{B}$ 参数）**：含权重、梯度与 FP32 AdamW 状态（$16\text{ B/param}$）共占 $0.5 \times 16 = 8.0\text{ GB}$。
   - **前向/反向激活值（batch size $= 4$，总长 $L _ {\text{seq}} = 64 + 64 = 128$ 词元，开启梯度检查点 Activation Checkpointing）**：虽然梯度不更新 LLM 权重，但为了把 $\partial \mathcal{L} / \partial \mathbf{Z} _ {\text{mod}}$ 从第 80 层传回输入端投影器，仍需重算层间激活，短序列 $4 \times 128$ 下峰值激活与 CUDA 上下文仅占约 $15\text{–}20\text{ GB}$。
   - **总显存峰值**：$37.1 + 3.6 + 8.0 + 18.0 \approx 66.7\text{ GB} < 80\text{ GB}$！单卡无需任何跨机 FSDP 权重聚合通信，原论文实测在保持与 FSDP 相同吞吐率的同时**直接砍掉了 50% 的 GPU 卡数消耗**。

---

## 关键实验与消融

全部实验数据核对自本地原论文 `papers/anymal/paper.md` Table 2–6 与 Figure 3。

### 1. 零样本图像字幕、视觉问答与编码器选型消融（Table 2 & Table 4）

| 模型 | COCO 字幕 (CIDEr) | MM-IT 长描述 (CIDEr) | HatefulMemes (AUC) | VQAv2 (Acc %) | TextVQA (Acc %) | ScienceQA (Acc %) | VizWiz (Acc %) | OKVQA (Acc %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Flamingo-80B | 84.3 | — | 46.4 | 56.3 | 35.0 | — | 31.6 | **50.6** |
| BLIP-2 (FlanT5-XXL) | — | 2.9 | 52.0 | 65.0† | **44.1**\* | 64.5 | 29.4 | 45.9 |
| IDEFICS-80B | 91.8 | — | 60.6 | 60.0 | 30.9 | — | 36.0 | 45.2 |
| AnyMAL-13B (ViT-G) | **99.5** | 15.5 | 66.0 | 59.6 | 24.7 | 52.7 | 24.4 | 33.1 |
| AnyMAL-70B (**DINOv2** 无文本先验) | — | — | 65.6 | 59.2 | **13.7** (崩盘) | 64.7 | 23.6 | 41.4 |
| AnyMAL-70B (ViT-L, $336 ^ {2}$ 高分) | — | — | 68.2 | 62.0 | **35.4** | 67.2 | 32.2 | 41.2 |
| **AnyMAL-70B (ViT-G, $224 ^ {2}$)** | 95.9 | **15.7** | **69.1** | 64.2 | 32.9 | **70.8** | 33.8 | 42.6 |
| **AnyMAL-70B (MM-IT 微调版)** | — | — | 67.4 | **67.8**† | 32.5 | 67.6 | **41.3** | 46.1 |

*注：`*` 表示额外喂入了外部 OCR 识别文本；`†` 表示训练集包含 COCO 等同源域图像，非严格分布外零样本。*

**关键发现**：
1. **文本预对齐先验生死攸关**：把视觉编码器从 CLIP ViT-G 换成纯自监督 DINOv2 后，TextVQA 从 $32.9\%$ 暴跌到 **$13.7\%$**，VizWiz 跌去 $10.2$ 个百分点——冻结 LLM 无法靠薄薄几层投影器扭转未经语言对齐的视觉流形。
2. **字幕简短度惩罚与分辨率效应**：COCO 零样本字幕上 13B（**99.5**）反而高于 70B（95.9），原因是 LLaMA-70B 天生行文更详尽，被偏好短句的 CIDEr n-gram 惩罚（在鼓励细节的 MM-IT-Cap 上 70B 即以 15.7 胜出）；而在读图内小字的 TextVQA 上，分辨率更高的 ViT-L（$336 \times 336$，**35.4%**）反超参数更大但仅 $224 \times 224$ 的 ViT-G（32.9%）。

### 2. 音频、视频、IMU 跨传感器评测与人工盲测（Table 3, 5, 6 & §4.2）

| 模态与基准 | 指标 | 最强既有基线 | AnyMAL 结果 | 关键实验洞察 |
| :--- | :---: | :--- | :---: | :--- |
| **AudioCaps 音频字幕** (Table 5) | CIDEr / SPICE | ACT 67.9 / PANNs+BERT 17.2 | 7B: 70.4 $\to$ 13B: 72.1 $\to$ **70B: 77.8 / 23.0** | 随 LLM 规模单调大涨（+9.9 CIDEr），声学场景推理吃大模型常识 |
| **STAR 视频问答** (Table 6) | Top-1 Acc | BLIP-2 (4帧) 42.2% / Flamingo-80B 39.7% | AnyMAL-Video (8帧 InternVideo): 41.3% vs **AnyMAL-Image (4帧 ViT-G): 48.2%** | **4 帧强图像编码器全面击败 8 帧专用视频编码器**（HowTo100M ASR 字幕噪声太大拖累视频分支） |
| **Ego4D IMU 动作描述** | CIDEr / ROUGE-L | 首次定义该基准任务 | **52.5 CIDEr / 23.2 ROUGE-L** | 仅凭手腕/头部 6 轴加速度角速度即可推断“正在骑车”并回答如何安全刹车 |
| **MM-IT 1K 人工盲测** (Table 3 / Fig 3) | 回答准确率 / 相对真值胜率 | LLaVA: 51.7% / 34.4% 胜率；InstructBLIP: 46.3% / 16.7% 胜率 | 纯合成微调: 54.2% $\to$ **人工+合成 MM-IT: 58.0% / 41.1% 胜率** | 60K 人工精标带来 +3.8 pt 准确率跃升；但因鼓励简洁回答，细碎物体罗列分从 82.4% 降至 79.3% |

---

## 失效边界与工程代价

1. **软视觉接地（Soft Grounding）导致大模型语言先验压倒真实传感器**：由于 70B 主干在 200M 预训练期间完全冻结、MM-IT 阶段也只挂了轻量 LoRA，当画面出现反常识组合或细微计数冲突时，70B 强大的纯文本语言惯性极易盖过前缀那 $64$ 个伪词元，产生一本正经的视觉幻觉（作者在 §7 坦言彻底根治仍需解冻主干，但算力代价将飙升一个数量级）。
2. **$64$ 词元重采样瓶颈掐断密集 OCR 与小目标定位**：把整张图像无论多少细节一律压成 $64$ 个潜向量，空间高频信息严重有损，TextVQA 仅停留在 $32.5\%\text{–}35.4\%$，远低于专门引入高分辨率切片或外部 OCR 管道的系统。
3. **每加一种新模态仍需“预对齐编码器 + 专属投影器 + 百万级文本配对”三件套**：AnyMAL 并没有消灭异构编码器动物园——如果明天要给机器人接入触觉阵列或毫米波雷达，但世面上没有现成训好的 `Tactile2CLIP` 编码器，直接拿原始编码器硬接就会重演 DINOv2 在 TextVQA 上的崩盘。这一痛点直接催生了后续共享骨干的 [OneLLM](/papers/onellm/) 与无编码器内对齐的 [MLA](/papers/mla/)。
4. **多传感器交错输入缺乏定量基准且易受噪声模态干扰**：原论文 Table 11 的“图像 + IMU”交错输入仅展示了零样本定性案例，没有建立系统评测集；一旦交错喂入的两个传感器信号彼此矛盾（如静止画面配剧烈晃动 IMU），冻结注意力缺乏显式冲突仲裁训练。

---

## 技术谱系与导读关联

- **承前位置**：把 [ImageBind](/papers/imagebind/) / IMU2CLIP 的对比表示编码器、[Flamingo](/papers/flamingo/) 的 Perceiver Resampler、[OBELICS](/papers/obelics/) 代表的开源多模态语料生态，与 [LLaVA](/papers/llava/) 的“前缀投影 + 指令微调”范式合流，并用 QLoRA 量化技巧一举推上开源 70B 规模。
- **启后演进**：
  - 往**架构进一步收敛**方向走，[OneLLM](/papers/onellm/) 砍掉了“每模态各自找 CLIP/CLAP/IMU2CLIP 编码器”的繁琐前提，用单一冻结 CLIP-ViT + MoE 万能投影器统管八种模态；
  - 往**具身智能与机器人动作控制**方向走，AnyMAL 将连续物理传感器（IMU、音频）压缩成词嵌入前缀喂给冻结/微调大模型的做法，与 [PaLM-E](/papers/palm-e/)、[VLAS](/papers/vlas/)（语音前缀进 LLaVA 控机械臂）形成了从“多传感器语言推理”到“多传感器动作决策”的直接桥梁。
- **导读定位**：对应导读 [Ch18: 多模态生态](../guide/ch18-multimodal.md) §18.4 核心章节，并与 `imagebind` → `obelics` → `anymal` 组成多模态基础模型导读三连。

---

## 原文信息

- **论文标题**：AnyMAL: An Efficient and Scalable Any-Modality Augmented Language Model
- **作者**：Seungwhan Moon, Andrea Madotto, Zhaojiang Lin, Tushar Nagarajan, Matt Smith, Shashank Jain, Chun-Fu Yeh, Prakash Murugesan, Peyman Heidari, Yue Liu, Kavya Srinet, Babak Damavandi, Anuj Kumar（FAIR, Meta & Meta Reality Labs）
- **发表会议**：EACL 2024 Findings / EMNLP 2024 生态（arXiv:2309.16058，初版提交于 2023 年 9 月）
- **链接**：https://arxiv.org/abs/2309.16058

```bibtex
@article{moon2023anymal,
  title   = {Any{MAL}: An Efficient and Scalable Any-Modality Augmented Language Model},
  author  = {Moon, Seungwhan and Madotto, Andrea and Lin, Zhaojiang and Nagarajan, Tushar and Smith, Matt and Jain, Shashank and Yeh, Chun-Fu and Murugesan, Prakash and Heidari, Peyman and Liu, Yue and Srinet, Kavya and Damavandi, Babak and Kumar, Anuj},
  journal = {arXiv preprint arXiv:2309.16058},
  year    = {2023},
  url     = {https://arxiv.org/abs/2309.16058}
}
```
