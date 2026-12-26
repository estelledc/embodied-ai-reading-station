# Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展

> Part 3: 核心主线精读
> 前置章节：[Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](ch11-rt1-rt2.md)
> 后续章节：[Ch13: 扩散策略——Diffusion Policy / 3D-DP / π0，像擦噪声一样擦出动作](ch13-diffusion-policy.md)

---

[Ch11](ch11-rt1-rt2.md) 中的 RT-2 验证了预训练 VLM 向机器人控制迁移的威力，但也留下了三道阻碍落地的硬墙：
1. **完全闭源与高昂算力门槛**：55B 模型与内部数据完全封闭，需云端多 TPU 推理，且控制频率仅 $1\text{--}3\text{ Hz}$；
2. **指令模态单一**：只能读入键盘文本，若在前端串接独立语音识别（ASR）既引入级联转写误差，又抹掉了说话人声纹身份（无法分辨“拿**我的**杯子”究竟是谁在说）；
3. **缺失三维几何与接触触觉**：单靠二维 RGB 画面看不准遮挡深度与接触力（如盖章按压到底没有、白板擦紧贴板面没有），而传统“每加一种传感器就外挂一个重型编码器”又会拖慢推理并造成特征空间割裂。

本章沿着这三条技术演进脉络，深入拆解四项代表性工作：**OpenVLA**（7B 开源双视觉基座）及其高速改进版 **OpenVLA-OFT**、**VLAS**（原始语音直通 + 声纹检索增强），以及 **MLA**（融合 2D/3D 点云/触觉的无编码器对齐与未来关键帧预测）。

| 模型 | 发表时间 / 会议 | 针对的核心瓶颈 | 核心架构与算法机制 |
| --- | --- | --- | --- |
| **OpenVLA** | 2024.06 (CoRL 2024) | 55B 闭源、单编码器空间定位弱、难微调 | Prismatic-7B（**SigLIP + DINOv2** 通道拼接，解冻视觉）+ Llama-2-7B + 分位数 256-bin 词表覆写 + LoRA/4-bit 部署 |
| **OpenVLA-OFT** | 2025.02 (RSS 2025) | 串行自回归慢、单步抖动、256-bin 量化上限 | **双向掩码并行解码 + 动作分块（$H=8$）+ 连续 L1 回归动作头**，吞吐量提速 $26\times$ |
| **VLAS** | 2025.02 (ICLR 2025) | 外置 ASR 误差传递、丢失说话人身份 | Whisper 编码器 $5\times$ 时域压缩直通 LLM + **Voice RAG 声纹档案检索** + 三阶段语音指令微调 |
| **MLA** | 2025 (arXiv) | 多模态外挂编码器冗余、缺乏接触物理动力学推理 | **无外部编码器**（LLM 第 8 层相机投影位置引导 token 级对比学习）+ **训练期未来多感官关键帧生成** + 4 步 DDIM 动作头 |

---

## 1. OpenVLA 与 OpenVLA-OFT：7B 开源 VLA 如何击败 55B RT-2-X？

**OpenVLA**（*An Open-Source Vision-Language-Action Model*，Kim et al., CoRL 2024）由 Stanford、UC Berkeley 与 TRI 联合开源（以下架构、公式与全部评测表数据核对自 `papers/openvla/paper.md` Section 3–5 及 Appendix Table 4, 6）。

### 1.1 双流视觉拼接架构（Prismatic-7B）与张量维度流

OpenVLA 没有沿用标准单流 CLIP/SigLIP LLaVA，而是选用 **Prismatic-7B** 作为 VLM 底座。原因已在 [Ch08](ch08-clip.md) 点明：图文对比编码器擅长语义分类却丢失亚厘米级空间几何。OpenVLA 将输入图像同时喂入**两套互补的预训练 ViT**，并在**通道维（Channel-wise）**直接拼接每个空间网格块的特征：

```text
输入单帧 RGB 图像 I_t: [B, 3, 224, 224]
        ├──► SigLIP ViT-SO400M/14 (语义对齐特征) ──► Z_siglip: [B, 256, 1152] ┐
        │                                                                    ├─► 沿通道维拼接: [B, 256, 2176]
        └──► DINOv2 ViT-L/14      (自监督空间几何) ──► Z_dino  : [B, 256, 1024] ┘         (视觉主干共 ~600M 参数，全程解冻!)
                                                                                          │
                                                                                          ▼ 2 层 MLP Projector
                                                                                 H_v: [B, 256, 4096]
                                                                                          │
语言指令词元 X_lang: [B, M, 4096] ──────────────────────────────────► 序列拼接: [H_v ; X_lang] ∈ R^{B × (256+M) × 4096}
                                                                                          │
                                                                                          ▼
                                                                              Llama-2-7B 主干 (d = 4096)
                                                                                          │
                                                                                          ▼ 自回归解码 7 步 (仅在动作 token 上算交叉熵)
                                                                     7 个离散动作词元 (覆写词表最末 256 个低频 token: ID 31744..31999)
```

原文 Section 3.4 的四项关键消融结论打破了常规 VLM 的经验教条：
1. **双视觉编码器实测增益**：在 BridgeData V2 多物体语言指代任务上，LLaVA 比 IDEFICS-1 高 $+35\%$，而融合 `SigLIP + DINOv2` 的 Prismatic-7B 又在 LLaVA 基础上**进一步提升约 $+10\%$ 绝对成功率**；
2. **必须解冻视觉编码器**：训练通用 VLM 时通常冻结 ViT 以保泛化；但在 VLA 训练中，**锁死视觉编码器会导致真机操作性能大幅滑坡**——必须放开两套 ViT 随动作梯度共同微调，让其提炼出夹爪与目标边缘的精细空间位移特征；
3. **$224 \times 224$ vs $384 \times 384$ 分辨率**：$384\text{px}$ 使 patch 数量膨胀近 $3\times$、训练耗时增加 $3\times$，但在现有单视角机器人控制任务上并未带来成功率提升，故定型为 $224\text{px}$；
4. **高达 27 个 Epoch 的充分拟合**：不同于 LLM 预训练只跑 1–2 个 epoch，OpenVLA 在过滤整理后的 **970k 条 Open X-Embodiment（OXE）单臂第三视角轨迹**上用 64 张 A100 训练了 14 天（21,500 A100-hours，batch 2048，固定学习率 $2\times 10^{-5}$），持续跑满 **27 个 epoch** 直到训练集动作 token 预测准确率突破 **95%**，真机成功率才达到饱和。

### 1.2 分位数 256-Bin 量化与 Llama-2 词表尾部覆写

RT-2 直接取训练集动作的最大/最小值 $[a_{\min}, a_{\max}]$ 划定 256 个分桶边界。OpenVLA 发现开源社区众包的 OXE 数据集中混有传感器跳变或急停产生的极端离群值（Outliers）：哪怕只有一条离群动作把区间撑大 $5\times$，正常精细动作的有效刻度就会粗糙 $5\times$。

因此，OpenVLA 改取每个动作维度 $d \in \lbrace 1,\dots,7 \rbrace$ 在训练分布上的**第 1 百分位数 $q_{0.01}^{(d)}$ 与第 99 百分位数 $q_{0.99}^{(d)}$** 作为量化上下界（原文 Section 3.2）：

$$b_{d} = \text{clip}\left(\left\lfloor 256 \cdot \frac{a_d - q_{0.01}^{(d)}}{q_{0.99}^{(d)} - q_{0.01}^{(d)}} \right\rfloor, 0, 255\right)$$

同时，因为 Llama-2 的 SentencePiece 词表（总大小 $32,000$）只预留了 100 个特殊标记槽位（装不下 256 个动作桶），OpenVLA **没有扩充词表矩阵形状，而是直接覆写词表最末尾使用频率最低的 256 个生僻词元**（token ID `31744` 至 `31999`）来表示 `bin_0 .. bin_255`，仅在这 7 个输出动作位置上计算自回归交叉熵损失。

```python
import numpy as np

def openvla_quantize_action(action: np.ndarray, q01: np.ndarray, q99: np.ndarray, vocab_size: int = 32000) -> np.ndarray:
    """
    OpenVLA 真实分位数离散化与词表尾部映射 (核对自 papers/openvla/paper.md §3.2)
    action, q01, q99: shape [7] -> [dx, dy, dz, droll, dpitch, dyaw, gripper]
    """
    clipped = np.clip(action, q01, q99)
    norm_01 = (clipped - q01) / np.maximum(q99 - q01, 1e-8)   # 归一化至 [0, 1]
    bins = np.clip(np.floor(norm_01 * 256).astype(np.int64), 0, 255)
    token_ids = vocab_size - 256 + bins                       # 映射到 Llama-2 词表末尾 [31744..31999]
    return token_ids
```

### 1.3 原论文实验口径核查：区分 BridgeData V2（17 任务）与全量 29 任务

阅读和引用 OpenVLA 时极易混淆两组核心评测数字——必须严格按原文 **Table 4（WidowX BridgeData V2）** 与 **Table 6（Google Robot）** 区分统计分母：

| 评测平台与基准出处 | 任务数与总回合数（Rollouts） | RT-1-X (35M) | Octo (93M) | RT-2-X (55B, 闭源) | **OpenVLA (7B, 开源)** | OpenVLA 相对 RT-2-X 绝对增益 |
| --- | --- | --- | --- | --- | --- | --- |
| **WidowX · BridgeData V2**（原文 Table 4） | **17 个任务** × 10 次 = **170 回合** | $18.5 \pm 2.7\%$ | $20.0 \pm 2.6\%$ | $50.6 \pm 3.5\%$ | **$70.6 \pm 3.2\%$** | **$+20.0\%$** |
| **Google Robot**（原文 Table 6） | **12 个任务** × 5 次 = **60 回合** | $33.3 \pm 6.1\%$ | $26.7 \pm 5.8\%$ | $78.3 \pm 5.4\%$ | **$85.0 \pm 4.6\%$** | **$+6.7\%$** |
| **双平台汇总（全量评测）**（原文 Abstract & §1） | **共 29 个任务**（合计 **230 回合**） | $22.4\%$ | $21.7\%$ | $57.8\%$ | **$74.4\%$** | **$+16.5\%$**（按 230 回合加权：$\frac{170\times 20.0\% + 60\times 6.7\%}{230} = 16.53\%$） |

**客观解读这张表**：
- `70.6% vs 50.6%` 是 **BridgeData V2 17 个任务（170 回合）** 上的成绩，绝不是全部 29 个任务的均值；加上 Google Robot 12 个任务（`85.0% vs 78.3%`）后，跨 29 任务（230 回合）的整体绝对成功率提升恰好是摘要汇报的 **`+16.5%`**。
- **7B 凭什么赢了 55B？** 一是数据量与清洗（OpenVLA 训了 970k 轨迹并剔除了 Bridge 数据中的全零静止帧，而 RT-2-X 仅训了 350k 子集）；二是 `SigLIP + DINOv2` 解冻微调带来的空间定位精度。
- **55B 在哪一项仍反超 OpenVLA？** 在 BridgeData V2 的**纯语义泛化（Semantic Generalization）**子项（以及 Google Robot 的 `"Move Coke Can near Taylor Swift"`）上，**RT-2-X 依然优于 OpenVLA**（原文 Section 5.1 明确指出），因为 RT-2-X 做了互联网图文协同微调（Co-Fine-Tuning），而 OpenVLA 全程只在机器人轨迹上微调，损失了一部分互联网名人与生僻概念记忆。

### 1.4 消费级微调账本与 OpenVLA-OFT 的 26 倍提速配方

在下游新机器人（如实验室自建 Franka 机械臂，10–150 条示教）适配上，OpenVLA 原文 Section 5.3–5.4（Table 1 & Table 2）验证了极高性价比的部署参数：
- **LoRA 低秩微调（rank $r=32$）**：对线性层注入 $\Delta \mathbf{W} = \mathbf{B}\mathbf{A}$（仅训练 **1.4% 参数，约 111M**），单卡显存降至约 $15\text{--}16\text{ GB}$，下游成功率追平全参数微调（8×A100）；
- **推理精度与帧率**：`bfloat16` 无损占用 **15 GB** 显存，在单张 **RTX 4090** 上跑出 **$\sim 6\text{ Hz}$**；开启 **4-bit 量化（INT4/NF4）** 后显存压至约 **4–7 GB** 且真机成功率几乎无损（注：INT8 因部分算子反量化开销反而略慢于 BF16，INT4 兼顾省显存与满帧率）。

为彻底解决原版 $6\text{ Hz}$ 自回归串行瓶颈与 256-bin 精度限制，原班团队随后在 **OpenVLA-OFT**（*Optimized Fine-Tuning*，Kim et al., RSS 2025，arXiv:2502.19645）中给出三项正交手术：
1. **并行解码（Parallel Decoding）**：把因果下三角注意力掩码改为动作区间内的**双向全开注意力（Bidirectional Mask）**，输入 $H \times 7$ 个空白动作查询嵌入（Empty Action Query Embeddings），**单次前向传播同时输出整块动作**（从 $7H$ 次串行访存降为 $1$ 次）；
2. **动作分块（Action Chunking，$H=8$）**：单次预测未来 $8$ 步完整轨迹序列，消除逐帧独立决策的高频抖动；
3. **连续 L1 回归动作头（Continuous L1 Regression）**：彻底抛弃 256-bin 离散词元，用 MLP 头直接将最后一层动作隐藏态映射为连续实数动作 $\hat{\mathbf{a}} _ {t:t+H-1} \in \mathbb{R}^{H \times 7}$，直接最小化 $\mathcal{L} _ {1} = \Vert \hat{\mathbf{a}} - \mathbf{a}\Vert _ {1}$。

三项全开后，OpenVLA-OFT 在 LIBERO 四大仿真套件上的平均成功率从 **76.5% 跃升至 97.1%**，动作生成吞吐量提升 **$26\times$**（支持双臂 ALOHA $25\text{--}50\text{ Hz}$ 高频灵巧控制）。

---

## 2. VLAS：原始语音特征直通与 Voice RAG 声纹定制

真实人机交互中，人类习惯直接开口说话而非敲键盘。传统级联管线 `麦克风波形 → 外部 ASR 转文字 → 文本 VLA` 有两大硬伤：一是嘈杂环境下领域指令词（如零件名）的转写错误会不可逆地传给动作头；二是变成纯文本 `"Pick up my cup"` 后，**说话人声纹（Voiceprint）被彻底抹除**，模型无法区分家里究竟是谁在下令。

**VLAS**（*Vision-Language-Action Model with Speech Instructions for Customized Robot Manipulation*，Zhao et al., ICLR 2025，核对自 `papers/vlas/paper.md` Section 3–4 及 Table 1–4）在 LLaVA（CLIP ViT + Vicuna）骨架上实现了**免外部 ASR 的端到端语音控制与声纹个性化检索**。

### 2.1 语音张量 $5\times$ 降采样、Voice RAG 与拼接公式

```text
原始语音指令波形 s ──► STFT (80-bin 梅尔频谱, 补齐至 3000 帧): [B, 80, 3000]
        │
        ├──► 冻结 Whisper Encoder ──► [B, 1500, d_s] ──► 时域 5× 折叠重排: [B, 300, 5·d_s] ──► MLP_s ──► E_speech: [B, 300, 4096]
        │
        └──► 预训练声纹提取器 ──► 查外部用户档案库 RAG(s) ("说话人: Li, 拥有绿色杯子") ──► Tok_l ──► E_rag   : [B, L_r, 4096]

视觉观测图像 O (双视角拼接) ──► 冻结 CLIP ViT + MLP_v ──────────────────────────────────────────────────► E_vis   : [B, N_v, 4096]
                                                                                                                  │
             ┌────────────────────────────────────────────────────────────────────────────────────────────────────┘
             ▼ 三路嵌入在序列维拼接 (原文 Eq. 1)
   Emb(s, O) = concat( E_speech, E_rag, E_vis )  ──► Vicuna LLM 自回归输出 7 维离散动作 token [x, y, z, φ, θ, ψ, g] (覆写最末 256 词元)
```

三个关键模块的计算细节（原文 Section 3.1）：
1. **梅尔频谱与 $5\times$ 时域重排压缩**：原始音频经短时傅里叶变换（STFT）转为 80 通道梅尔频谱并定长补齐至 $3000$ 帧，过冻结的 **Whisper Encoder** 得到 $1500$ 个隐状态。若直接喂给 LLM，单段语音就占去 1500 个上下文槽位；VLAS 沿时间轴将每相邻 $5$ 帧折叠拼接为一个宽向量（长度 $1500 \to \mathbf{300}$），再经 $\text{MLP} _ s$ 投影至 LLM 隐藏维 $4096$。
2. **Voice RAG 声纹检索增强**：并行运行的预训练声纹识别模块从同一段原始波形 $s$ 中提取声纹嵌入向量作为检索键（Key），查询个人知识库返回关联背景文本 $\text{RAG}(s)$（例如物主归属关系或个人偏好），经文本分词器 $\text{Tok} _ l$ 转为词嵌入。
3. **联合条件自回归动作生成（原文 Eq. 1–3）**：
   $$\text{Emb}(s, \mathbf{O}) = \text{concat}\Big(\text{MLP} _ {s}\big(\text{Emb} _ {s}(s)\big), \text{Tok} _ {l}\big(\text{RAG}(s)\big), \text{MLP} _ {v}\big(\text{Emb} _ {v}(\mathbf{O})\big)\Big)$$
   $$p(\mathbf{a} \mid \text{Emb}(s, \mathbf{O})) = \prod_{i=1}^{7} p_{\theta}\big(a_i \mid \text{Emb}(s, \mathbf{O}), a_{< i}\big)$$
   其中 7 维末端动作 $[x, y, z, \phi, \theta, \psi, g]$ 同样均匀量化为 256 桶并复用 LLM 词表最不常用的 256 个 token。

### 2.2 三阶段渐进微调与原表实证（Table 1 & Table 2）

直接拿“语音波形 → 机械臂动作”端到端硬训极难收敛。VLAS 构造了 **185K 语音视觉问答集（SQA，覆盖 1,152 种音色）** 与 **194K CALVIN 语音指令集（CSI，覆盖 500 种音色）**，分三阶段解耦对齐（原文 Section 3.3）：
- **Stage I（粗粒度语音-文本对齐）**：在 LibriSpeech-360 上**只训练语音投影器 $\text{MLP} _ s$**（其余全冻），完成语音隐空间到词向量空间的映射；
- **Stage II（多模态语音问答微调 → 产出 `VLAS-Base`）**：混合 SQA + LLaVA VQA + LibriSpeech-100，冻结视觉与语音编码器，微调投影层与 LLM（在 LibriSpeech test-clean 上达到 **2.79% WER**，几乎追平专用 Whisper-large-v2 的 2.7%）；
- **Stage III（机器人操作微调）**：在 CSI 轨迹集上以 **50% 文本指令 + 50% 语音指令随机混训**，使最终策略同时兼容语音与文本输入。

**原表核心对照数据**：
- **标准长程操作基准 CALVIN（`ABCD → D`，原文 Table 1，无 RAG）**：在 39 种未见合成音色指令下，端到端 **VLAS** 的 5 步连续子任务平均完成长度达到 **3.70**（10 名真人录音测试仍达 **3.61**），显著击败外挂最强 Whisper-large-v2 转写的级联流水线 `VLA + ASR`（**3.13**）与 `RoboFlamingo + ASR`（**3.41**），消除了外部 ASR 对机器人控制短语不敏感造成的级联误差。
- **声纹定制化基准（物品归属 / 用户偏好 / 复合多阶段，原文 Table 2，39 种未见音色）**：
  - 纯文本 `VLA`（无声纹身份）：平均成功率仅 **19.2%**（面对多只杯子只能瞎蒙）；
  - 去掉检索模块的消融变体 `VLAS - Voice RAG`：平均成功率跌至 **16.0%**；
  - 完整 **VLAS（含 Voice RAG）**：在合成未见音色上高达 **86.5%**（其中单阶段复合任务达 100%），切换至真实人声录音仍保持 **78.6%**（并在真实 UR5 机械臂抓专属水杯实验中验证落地）。

---

## 3. MLA：无编码器多感官位置对比与未来关键帧生成

OpenVLA 与 VLAS 的感知仍停留在二维 RGB 画面上。但在**盖印章（需感知法向按压力）、擦白板（需贴合平面持续施力）、用锅铲铲起煎蛋放到面包上**这类接触密集（Contact-Rich）任务中，仅凭二维 RGB 既测不准深度间隙，也感知不到接触瞬间的力反馈。

如果按传统套路，给 RGB 配一个 SigLIP、给三维点云配一个大型预训练 3D Encoder、再给触觉配一个专用编码器，不仅推理延迟暴涨，而且这些独立编码器从未在机器人接触数据上与 LLM 联合预训练过，特征空间彼此割裂。**MLA**（*A Multisensory Language-Action Model for Multimodal Understanding and Forecasting in Robotic Manipulation*，Liu et al., 2025，以下模块、公式与消融全部核对自 `papers/mla/paper.md` Section III–IV 及 Figure 6 / Table I–II）提出了一套颠覆常规的方案：**砍掉所有笨重的外部模态专用预训练编码器，直接把 Llama-2-7B 的前 8 层改造成统一多感官感知器，并在后训练中逼迫模型预测未来的图像、点云与触觉关键帧**。

### 3.1 轻量多感官分词与第 8 层相机投影位置对比损失

MLA 只用极轻量的分词投影层把三种异构传感器原始信号直接打成与 Llama-2-7B 同维（$d_h = 4096$）的 token 序列（原文 Section III-B）：
1. **2D 图像分词器**：输入 RGB 图像 $I_t$，直接按 $14 \times 14$ 无重叠切块并投影为 $N_{\text{img}} = 256$ 个视觉 token $\mathbf{f}^{\text{img}} \in \mathbb{R}^{B \times 256 \times 4096}$；
2. **3D 点云分词器**：输入原始点云 $P_t \in \mathbb{R}^{B \times 1024 \times 3}$，仅经 3 个轻量的 `最远点采样（FPS）+ k 近邻聚合（kNN）+ 线性层` 模块，聚合成同样长度 $N_{\text{pc}} = 256$ 个局部三维几何 token $\mathbf{f}^{\text{pc}} \in \mathbb{R}^{B \times 256 \times 4096}$；
3. **指尖触觉分词器**：左右夹爪指尖各装一枚触觉传感器（如 Tashan TS-E-A），每枚提取 **6 个物理量**（法向力、切向力及切向力方向分量，双指共 12 维实数），经轻量 MLP 映射为 **1 个触觉 token** $\mathbf{f}^{\text{tac}} \in \mathbb{R}^{B \times 1 \times 4096}$（双臂设置则拼接两套 7-DoF 为 14-DoF 动作与对应触觉）。

**核心机制：物理相机投影引导的 Token 级对比对齐（原文 Section III-C）**

没有外部预训练视觉/点云编码器，LLM 怎么知道哪个点云簇、哪股指尖触觉力对应画面里的哪块像素？MLA 利用**标定好的相机内外参矩阵**建立精确的三维-二维空间对应关系：
- 对第 $i \in \lbrace 1,\dots,256 \rbrace$ 个点云局部簇，将其三维中心坐标反投影到第三视角二维图像平面，锁定它落入的那个二维图像 patch 索引 $j(i) \in \lbrace 1,\dots,256 \rbrace$，构成空间同位正样本对 $(\mathbf{f} _ {j(i)}^{\text{img}}, \mathbf{f} _ {i}^{\text{pc}})$；
- 对触觉 token $\mathbf{f}^{\text{tac}}$，直接读取机械臂正运动学（Robot State）算出夹爪指尖在世界坐标系下的三维位置，同样投影到图像平面锁定对应的二维 patch $j_{\text{tac}}$ 与最近点云簇 $i_{\text{tac}}$。

提取 **Llama-2-7B 第 8 层 Transformer Block** 输出的隐藏特征，施加三项位置引导的 token 级 InfoNCE 对比损失：

$$\mathcal{L} _ {\text{img-pc}} = -\frac{1}{256} \sum_{i=1}^{256} \log \frac{\exp\big(\langle \mathbf{f} _ {j(i)}^{\text{img}}, \mathbf{f} _ {i}^{\text{pc}} \rangle / \tau\big)}{\sum_{k=1}^{256} \exp\big(\langle \mathbf{f} _ {k}^{\text{img}}, \mathbf{f} _ {i}^{\text{pc}} \rangle / \tau\big)}$$

$$\mathcal{L} _ {\text{tac-img}} = -\log \frac{\exp\big(\langle \mathbf{f}^{\text{tac}}, \mathbf{f} _ {j_{\text{tac}}}^{\text{img}} \rangle / \tau\big)}{\sum_{k=1}^{256} \exp\big(\langle \mathbf{f}^{\text{tac}}, \mathbf{f} _ {k}^{\text{img}} \rangle / \tau\big)}, \qquad \mathcal{L} _ {\text{tac-pc}} = -\log \frac{\exp\big(\langle \mathbf{f}^{\text{tac}}, \mathbf{f} _ {i_{\text{tac}}}^{\text{pc}} \rangle / \tau\big)}{\sum_{k=1}^{256} \exp\big(\langle \mathbf{f}^{\text{tac}}, \mathbf{f} _ {k}^{\text{pc}} \rangle / \tau\big)}$$

$$\mathcal{L} _ {\text{contrastive}} = \mathcal{L} _ {\text{img-pc}} + \mathcal{L} _ {\text{tac-img}} + \mathcal{L} _ {\text{tac-pc}}$$

为什么偏偏卡在**第 8 层**而不是第 4 层或最后一层（第 32 层）？原文 Figure 6(b) 跨层消融（4 / 8 / 12 / 32 层）证明第 8 层效果最优：前 8 层正好留给网络把原始 patch/点云提炼成初步语义特征并完成空间对齐，而后面剩下的 24 层（第 9–32 层）则拥有充足的深度去专注物理动力学预测与动作去噪；若拖到第 32 层再做对比，末层隐藏态已被多任务目标拉扯定型，对齐收益微乎其微。

### 3.2 训练期未来多感官关键帧预测与三阶段损失演进

为了让策略理解接触过程中的物理因果（例如“铲子往下一压，触觉法向力会升高、点云会贴合桌面”），MLA 在训练序列末尾拼入扩散噪声动作 token（采用 DDPM 噪声预测损失 $\mathcal{L} _ {\text{diff}}$，推理时用 **4 步 DDIM** 快速采样动作序列 $a_{t:t+H}$），并在 LLM 最后一层隐藏态上挂载三个 **4 层轻量 Transformer 解码器**，联合预测**下一个动作转折关键帧（Next Keyframe，$t+N$，由关节速度显著变化点界定）**的三种模态状态（原文 Section III-D）：
1. **未来前景图像重建**：利用深度图剔除静态背景干扰，仅对前景区域算 $\mathcal{L} _ {\text{MSE}}^{\text{img}}$；
2. **未来三维点云重建**：用 FPS+kNN 划分为 $G$ 个局部点簇预测坐标 $\hat{P} _ {t+N} \in \mathbb{R}^{G \times M \times 3}$，以**倒角距离（Chamfer Distance）** $\mathcal{L} _ {\text{CD}}^{\text{pc}}$ 监督；
3. **未来触觉信号预测**：预测下一关键帧的接触力特征，以 $\mathcal{L} _ {\text{MSE}}^{\text{tac}}$ 监督。

整套三阶段训练总目标层层递进（原文 Section III-E）：
- **Stage 1 大规模预训练**（OXE + RoboMIND 共 $>570\text{K}$ 轨迹，仅含图文动作，预留点云/触觉槽位训 10 epochs）：$\mathcal{L} _ {\text{pre}} = \mathcal{L} _ {\text{diff}}$；
- **Stage 2 多感官监督微调 SFT**（每任务 200 条 Gello 采集的真机多感官示教，300 epochs）：$\mathcal{L} _ {\text{SFT}} = \mathcal{L} _ {\text{diff}} + \mathcal{L} _ {\text{contrastive}}$；
- **Stage 3 未来生成后训练 Post-Training**（同数据集 100 epochs）：$\mathcal{L} _ {\text{post}} = \mathcal{L} _ {\text{diff}} + \mathcal{L} _ {\text{contrastive}} + \mathcal{L} _ {\text{future}}$。

**关键工程优势**：那三个 4 层未来预测解码器**只在训练期开启反向传播塑造 LLM 隐状态，真机推理时直接丢弃**——因此推理阶段带来**零额外延迟开销**！

### 3.3 MLA 原表实证与核心消融（Figure 3, Figure 6, Table I–II）

1. **真机单臂与双臂接触密集任务（原文 Figure 3，每任务 15 次测试）**：在单臂 4 任务（盖印章、白板擦字、盘子入架、锅铲铲煎蛋放面包）与双臂 2 任务（舀爆米花入碗、掀锅盖夹玉米）上，MLA 平均成功率超越最强 2D 流匹配 VLA **$\pi_0$ 达 $+12\%$**，超越 3D VLA **SpatialVLA 达 $+24\%$**；在未见干扰背景泛化测试（Table II，铲煎蛋任务）中，$\pi_0$ 成功率从 47% 跌至 25%（相对跌幅 $-47\%$），MLA 仍稳在 40%（相对跌幅仅 $-25\%$）。
2. **RLBench 10 任务仿真基准（原文 Table I，无触觉仅 2D+3D，每任务 20 次测试）**：MLA 取得 **81%** 平均成功率，大幅领先 **HybridVLA（66%）、$\pi_0$（65%）、DreamVLA*（65%）、SpatialVLA（46%）、UP-VLA（42%）与 OpenVLA（40%）**。
3. **四组一锤定音的消融数字（原文 Section IV-B & Figure 6）**：
   - **重型外部编码器反而有害**：强行塞回传统预训练 2D + 3D 专用编码器，不仅拖慢推理，准确率反而**下降 $-7\%$**；
   - **Token 级位置对齐 vs 整图级对比对齐**：用相机投影做精确 patch-点簇配对（Ex5），比“同一时间步算正样本、不同时间步算负样本”的粗粒度整帧对比（Ex4）**高出 $+7\%$**；
   - **预测未来关键帧 vs 预测相邻下一帧**：预测关键帧成功率为 **70%**，而预测紧邻下一帧仅为 **64%**（相差 $+6\%$），因为相邻帧与当前帧高度雷同，模型靠“原地复制”就能刷低重建误差，学不到真正的物理状态跃迁；
   - 砍掉未来图像、未来点云或未来触觉中的任意一项生成监督，接触任务成功率均出现明显回落。

---

## 4. 三代扩展路线的工程权衡与失效边界

把 OpenVLA（含 OFT）、VLAS、MLA 放在同一张工程坐标系下审视，每一条路线都有明确的适用前提与物理失效点：

1. **OpenVLA / OFT 的边界**：生态最成熟、单张消费级显卡即可用 LoRA 微调，是纯视觉操作任务的首选基线。但原版**单帧无历史输入**无法感知瞬时速度与遮挡记忆；纯 RGB 双编码器遇到**透明玻璃器皿、高反光金属表面或无视觉死角内的接触力突变**时依然束手无策。
2. **VLAS 的边界**：打通了声控与个性化指代，但面临**真实声学环境的鲁棒性挑战**——原文显示从合成未见音色切到安静室内真人语音时，定制任务成功率从 $86.5\%$ 降至 $78.6\%$（掉点约 $8\%$）；在强电机啸叫、多人重叠说话（鸡尾酒会效应）或需要毫秒级急停（受语音端点检测 VAD 窗口延迟限制）的工业现场，仍需底层硬件安全急停兜底。
3. **MLA 的边界**：性能最强，但**吃严苛的硬件标定前提**——第 8 层的 token 级位置对比完全依赖**深度相机与机械臂基座之间高精度的内外参标定（Extrinsic/Intrinsic Calibration）**。一旦真机运行中相机支架受震动偏移几毫米，3D 点簇与指尖投影就会对齐到错误的 2D 像素块上，把正样本变成误导梯度；同时指尖触觉传感器存在橡胶表皮磨损漂移与跨型号数据不兼容问题，难以直接复用无触觉的互联网规模历史数据。

最后请注意一个贯穿本章的信号：无论是 **OpenVLA-OFT 的连续动作块**，还是 **MLA 放弃离散词元改用 4 步 DDIM 扩散动作头**，前沿 VLA 正在集体从“256-bin 自回归分类”转向**连续动作序列生成**。为什么直接预测连续轨迹时不能简单用均方误差（MSE）？扩散模型（Diffusion Policy）与流匹配（Flow Matching / $\pi_0$）究竟在数学上解决了什么本质难题？这正是下一章的核心主题。

---

> 前置章节：[Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token](ch11-rt1-rt2.md)
> 后续章节：[Ch13: 扩散策略——Diffusion Policy / 3D-DP / π0，像擦噪声一样擦出动作](ch13-diffusion-policy.md)
> [返回目录](README.md)

<!-- papers: openvla, openvla-oft, vlas, mla, rt-1, rt-2, siglip, llava, clip, octo, tinyvla, smolvla, spatialvla, tracevla -->
