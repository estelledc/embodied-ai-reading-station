---
title: "VLAS: VLA Model With Speech Instructions"
slug: vlas
difficulty: ⭐⭐⭐
status: deep-read
task: required
来源: papers/vlas/paper.md
generated_at: 2026-06-25
era: frontier
num: 5
topic: multimodal
year: 2025
venue: ICLR
---

# VLAS: Vision-Language-Action Model with Speech Instructions for Customized Robot Manipulation

## 一句话总结（TL;DR）

VLAS 甩掉了传统“外挂 ASR 语音转文字 + 纯文本 VLA”的级联套路，在 **LLaVA-v1.5-7B** 基座上通过 **Whisper 帧编码器 + $5$ 倍时序堆叠下采样**将原始语音声波直通语言模型空间，并首创**以说话人声纹向量为检索钥匙的 Voice RAG** 调取用户专属偏好档案，在个性化操作基准上将成功率从纯文本 VLA 的 **19.2% 拉升至 86.5%（4.5 倍）**，在 [CALVIN](/papers/calvin/) 长程语音指令任务上以 **3.70** 击败外挂 Whisper-large-v2 级联基线（3.13）。

---

## 场景与核心痛点

厨房吧台上并排摆着绿、红、粉三只水杯。男主人走过来说一句：“帮我拿一下我的杯子（`Please pick up my cup`）”；半分钟后女主人进门也说了完全相同的六个英文单词。人类保姆一听嗓音就知道是谁在说话，顺手拿起绿杯或红杯；但现有的视觉-语言-动作模型（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）却会当场抓瞎。

此前把语音接入机器人操作策略只有“前置外挂自动语音识别（`Speech → ASR → Text → VLA`）”一条常规管线，它在真实家庭具身场景下有三个硬伤：

1. **转写瓶颈彻底抹杀副语言身份与声纹线索**：不管谁开口，经过 ASR 转成纯文本字符串 `"Please pick up my cup"` 后，声波里携带的说话人声纹（Voiceprint）、情绪急缓与重音指代全部归零。下游 VLA 面对没有任何身份指向的代词 `"my"`，只能按先验随机蒙一只杯子（原论文实测纯文本 VLA 在物品归属任务上成功率仅 **17.9%**）。
2. **专用操作词汇转写误差单向放大**：通用 ASR（哪怕是 Whisper-large-v2）对机器人工作台上的冷门部件词与短促祈使句并不敏感，一旦把 `"slide the pink block"` 听错一个词，下游 VLA 没有回看原始声学特征的机会，整条五步长程任务链直接断掉。
3. **双大模型串联拖慢闭环控制频率**：在机器人边缘显卡上同时常驻一套 1.5B 参数的 Whisper 完整编解码器与一套 7B 参数的 VLA，既吃双份显存又叠加了自回归出字延迟。

![Figure 1b：VLAS 真机个性化抓取场景——面对指代模糊的语音指令“Please pick up my cup”，系统直接从原始语音识别说话人身份并精准抓取其专属水杯](../papers/vlas/images/img_001.jpg)

---

## 方法拆解

### 1. 语音直通编码、Voice RAG 声纹检索与 256-bin 动作块架构

VLAS 以开源视觉语言模型 **[LLaVA-1.5](/papers/llava-1-5/)（CLIP ViT-L/14 + Vicuna-7B，隐藏维 $d = 4096$）** 为主干，砍掉外部 ASR 文本解码器，将**连续声学特征、声纹检索档案、双视角相机画面**三路词元在 Vicuna-7B 词嵌入入口处无缝拼接，直接自回归吐出机械臂动作词元：

```text
原始语音波形 s (16kHz, ≤30s)
   ├──► [STFT → 80×3000 梅尔谱] ──► [冻结 Whisper Encoder] ──► [1500 × d_s] (50Hz)
   │                                                               │ 沿时间轴每 k=5 帧拼接重塑
   │                                                               ▼
   │                                                        [300 × 5d_s] (10Hz) ──► [可训 MLP_s] ──► E_speech [300 × 4096]
   │
   └──► [预训练声纹提取器 f_spk] ──► 声纹向量 v_spk ──► 查外部用户档案库 RAG(s) ──► [文本分词器 Tok_l] ──► E_rag [L_r × 4096]
                                                     ("这是李四，拥有绿杯，偏好放抽屉")
静态相机 + 手腕相机拼接图 O ──► [冻结 CLIP ViT-L/14] ──────────────────────────► [可训 MLP_v] ──► E_vis [N_v × 4096]
                                                                                                         │
                                        三路词元拼接 Emb(s, O) = concat(E_speech, E_rag, E_vis) ──────────┘
                                                                        │
                                                                        ▼
                                                 [Vicuna-7B 自回归解码器] ──► 一次吐出 r=5 步 × 7 维 = 35 个离散动作词元
                                                                        │
                                                                        ▼
                                                     反量化回连续 ΔPose [x,y,z,ϕ,θ,ψ,g] 驱动机械臂闭环执行 (2.50 Hz)
```

各支路的精确张量变换与公式定义如下（核对自本地原文 `papers/vlas/paper.md` §3.1 式 1–3）：

**（1）Whisper 频谱编码与 $5$ 倍帧堆叠压缩（Speech Branch）**

原始语音信号 $s$ 经短时傅里叶变换（STFT，帧移 $10\text{ ms}$）提取 $80$ 通道对数梅尔频谱图，并统一填充/截断至固定 $3000$ 帧（对应 $30\text{ s}$ 窗口），即 $\mathbf{S} \in \mathbb{R} ^ {80 \times 3000}$。

![Figure 2 局部：VLAS 语音前端将原始声波转换为 80 通道二维梅尔频谱图后再交由 Whisper 编码器提取连续隐藏表征](../papers/vlas/images/img_026.jpg)

送入**冻结的 [Whisper](/papers/whisper/) 编码器** $\text{Emb} _ {s}(\cdot)$（前端含步长为 $2$ 的一维卷积），输出长度为 $1500$（$50\text{ Hz}$）、通道维为 $d _ {s}$ 的隐藏序列 $\mathbf{U} \in \mathbb{R} ^ {1500 \times d _ {s}}$。若直接把 $1500$ 个音频词元塞进 Vicuna-7B，单步推理延迟会严重超标。论文没有引入复杂的重采样交叉注意力，而是直接沿时间轴做**无参帧堆叠重塑（Temporal Reshape，$k = 5$）**：将每 $5$ 个相邻时间步的向量在特征维首尾拼成一个 $5 d _ {s}$ 维宽向量：

$$\tilde{\mathbf{u}} _ {m} = \text{concat}\left( \mathbf{u} _ {5 m - 4}, \mathbf{u} _ {5 m - 3}, \mathbf{u} _ {5 m - 2}, \mathbf{u} _ {5 m - 1}, \mathbf{u} _ {5 m} \right) \in \mathbb{R} ^ {5 d _ {s}}, \quad m = 1, \dots, 300$$

再经过可训练双层感知机 $\text{MLP} _ {s} : \mathbb{R} ^ {5 d _ {s}} \to \mathbb{R} ^ {4096}$，无损折叠为 **$300$ 个 $4096$ 维语音词元**（帧率降至 $10\text{ Hz}$）。

**（2）Voice RAG 声纹钥匙检索（以声辨人外挂记忆）**

并行地，原始语音 $s$ 送入现成预训练声纹识别模块提取说话人嵌入向量 $\mathbf{v} _ {\text{spk}} = f _ {\text{spk}}(s)$，与外部键值档案库 $\mathcal{K} = \lbrace (\mathbf{k} _ {u}, \text{Profile} _ {u}) \rbrace$ 中的注册声纹算余弦相似度 $\arg\max _ {u} \frac{\mathbf{v} _ {\text{spk}} ^ {\top} \mathbf{k} _ {u}}{\lVert \mathbf{v} _ {\text{spk}} \rVert _ {2} \lVert \mathbf{k} _ {u} \rVert _ {2}}$，取出对应的纯文本个人背景卡片 $\text{RAG}(s)$（例如 `"This is Li's voice. He owns a green cup and likes putting objects in the drawer."`），直接用 Vicuna 文本分词嵌入层 $\text{Tok} _ {l}(\cdot)$ 编码为背景词元。这种设计把**新用户注册成本降为零训练**：家里多来一位客人，只需录一段音、在外部文本字典里手写一行偏好即可生效。

**（3）多模态前缀汇合与 $r = 5$ 多步离散动作块生成**

双视角相机图像（第三人称静态相机 + 机械臂手腕相机拼接为 $\mathbf{O}$）经冻结 CLIP ViT 与 $\text{MLP} _ {v}$ 编码后，三路词元按式（1）拼接为联合上下文前缀：

$$\text{Emb}(s, \mathbf{O}) = \text{concat}\left( \text{MLP} _ {s}(\text{Emb} _ {s}(s)), \; \text{Tok} _ {l}(\text{RAG}(s)), \; \text{MLP} _ {v}(\text{Emb} _ {v}(\mathbf{O})) \right)$$

单步机械臂动作定义为 $7$ 维连续向量 $\mathbf{a} _ {t} = [x, y, z, \phi, \theta, \psi, g]$（末端笛卡尔位置增量/坐标、三轴欧拉角旋转与夹爪开合态）。沿用 [OpenVLA](/papers/openvla/) 方案，将每一维连续区间均匀量化为 $256$ 个离散桶（bins），直接征用 Vicuna 词表中**使用频率最低的 $256$ 个冷门词元**充当动作词元。为了摊薄 $300$ 个新增语音词元带来的前缀注意力耗时，VLAS 一次自回归连续预测未来 **$r = 5$ 步动作块**（共 $N = 7 r = 35$ 个动作词元）：

$$p(\mathbf{a} \mid \text{Emb}(s, \mathbf{O})) = \prod _ {i = 1} ^ {7 r} p _ {\theta}\left( a _ {i} \mid \text{Emb}(s, \mathbf{O}), a _ {< i} \right)$$

### 2. 多说话人合成数据引擎（SQA / CSI）与三阶段课程训练

真实机器人轨迹库（如 CALVIN）只有文本指令没有真人语音。团队采用基于 LibriTTS 训好的多说话人 **ESPnet VITS TTS 模型**（支持 $2000+$ 种声线）低成本批量造出了两套语音多模态数据集（见下方原论文图 3 与图 4）：
- **SQA（Speech Question Answering，185K 条）**：从 LLaVA 多轮图文对话集中采样单轮问题，随机抽取 **$1,152$ 种不同嗓音**合成为语音提问，保留原图与文本答案；
- **CSI（CALVIN with Speech Instructions，194K 条音频）**：将 CALVIN 环境的 $389$ 条操作指令用 **$500$ 种不同嗓音**逐一合成，训练时将原始 `((Image, Text), Action)` 样本按 **$50\%$ 概率随机替换为合成语音指令**，确保训出的策略同时听得懂人声和文字。

![Figure 3：SQA（185K 图-语音问答，覆盖 1152 种音色）与 CSI（23K 轨迹配 194K 语音指令，覆盖 500 种音色）的自动化多声线 TTS 合成流水线](../papers/vlas/images/img_037.jpg)

![Figure 4 局部：多说话人声学波形差异示意——不同年龄与性别说话人的基频包络与声纹特征被直接保留在原始音频流中供模型提取](../papers/vlas/images/img_042.jpg)

训练严格按“先对暗号、再练视听问答、最后上机械臂”拆成三阶段（Adam 优化器，3% 余弦预热，FlashAttention-2，BF16 精度）：

| 训练阶段 | 训练目标与核心产出 | 训练数据混合 | 解冻更新模块（其余全冻） | 硬件、学习率与轮数 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage I：语音对齐** | 纯语音听写（ASR），打通 $\text{MLP} _ {s}$ 到词嵌入空间 | LibriSpeech `train-clean-360` | **仅更新语音投影层 $\text{MLP} _ {s}$** | **单张 A100**（单卡优于多卡同步），$\text{lr} = 10 ^ {-3}$，$5$ epochs |
| **Stage II：语音视觉问答** | 看图听语音答文本，产出通用底座 **VLAS-Base** | SQA (185K) + LLaVA (665K) + LibriSpeech-100 | $\text{MLP} _ {s} + \text{MLP} _ {v} + \text{Vicuna-7B}$ | $8 \times \text{A100}$，$\text{lr} = 2 \times 10 ^ {-5}$，$1$ epoch |
| **Stage III：机器人操作微调** | 双视角图 + 语音/文本 (+ RAG) $\to 35$ 维动作词元 | CSI（50% 语音 + 50% 文本轨迹） | $\text{MLP} _ {s} + \text{MLP} _ {v} + \text{Vicuna-7B}$ | $8 \times \text{A100}$，$\text{lr} = 2 \times 10 ^ {-5}$，$1$ epoch |

### 3. 最小手算账本：$5$ 倍帧堆叠省掉多少算力 & 动作块步长 $r$ 的闭环控制频率方程

1. **$k = 5$ 时序帧堆叠的序列与注意力压缩账**：
   - 双视角拼接图像经 CLIP ViT-L/14 产生 $N _ {v} = 576$ 个视觉词元，Voice RAG 个人档案约 $L _ {r} \approx 30$ 个文本词元。
   - 若不压缩 Whisper 输出（$1500$ 帧），单次 Prefill 上下文长度高达 $L _ {\text{raw}} = 1500 + 30 + 576 = 2106$ 个 token；经 $k = 5$ 重塑压成 $300$ 个语音词元后，Prefill 长度骤降至 $L _ {\text{comp}} = 300 + 30 + 576 = 906$ 个 token：
     $$\text{Prefill 自注意力计算量比例} = \left( \frac{906}{2106} \right) ^ {2} \approx 0.185 \text{（直接砍掉 } \mathbf{81.5\%} \text{ 的平方级注意力开销！）}$$
   - 若继续暴力压到 $k = 20$（仅剩 $75$ 个语音词元，每词元跨 $200\text{ ms}$ 吞并两个音节），音素边界就会糊成一团，导致指令识别崩盘，$k = 5$（每词元恰好覆盖 $100\text{ ms}$ 音节级窗口）正是无损听写（WER $2.79\%$）的物理极限甜区。
2. **动作块步长 $r$ 与等效控制频率 $f _ {\text{ctrl}}$ 核算**：
   设单次输入 Prefill 耗时为 $T _ {\text{pre}}$，Vicuna-7B 自回归每吐 1 个动作词元耗时为 $t _ {\text{dec}}$，一次预测 $r$ 步（共 $7 r$ 个 token）后机器人连续执行这 $r$ 步，则等效控制频率为：
   $$f _ {\text{ctrl}}(r) = \frac{r}{T _ {\text{pre}} + 7 r \cdot t _ {\text{dec}}}$$
   代入原论文 Table 9 / Table 10 实测锚点：当 $r = 1$（吐 $7$ 个 token）时 $f _ {\text{ctrl}}(1) = 1.17\text{ Hz}$（总耗时 $855\text{ ms}$/步，CALVIN 得分仅 **$2.02$**）；当切到 **$r = 5$**（吐 $35$ 个 token）时，高昂的 $906$-token 视觉语音 Prefill 耗时被 $5$ 步动作平摊，总耗时约 $2.00\text{ s}$ 管 $5$ 步，等效单步耗时压至 $400\text{ ms}$，频率翻倍至 **$2.50\text{ Hz}$**，且短时平滑轨迹让 CALVIN 得分跃升至 **$3.70$**！反之若贪快拉到 $r = 20$（吐 $140$ 个 token，$3.80\text{ Hz}$），长达 $5\text{–}8$ 秒开环不看新画面，一旦夹爪轻微打滑完全无法纠偏，CALVIN 得分直接暴跌至 **$0.70$**。

---

## 关键实验与消融

全部实验数据核对自本地原论文 `papers/vlas/paper.md` Table 1–6 与 Table 9–10。

### 1. CALVIN 长程五连子任务评测：直通语音 vs 外挂 ASR 级联（Table 1 & Table 6）

在 `ABCD → D` 未见环境划分上连续执行 5 个子任务指令（评测语音采用训练集未见过的 **39 种新合成音色**以及 **10 位真人现场录音**，满分为平均完成链长 `Avg. Len = 5.0`）：

| 模型与指令模态 | 第1步 (LH-1) | 第2步 (LH-2) | 第3步 (LH-3) | 第4步 (LH-4) | 第5步 (LH-5) | 平均完成链长 (Avg. Len ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RT-1（真值文本指令 `+`） | 84.4% | 61.7% | 43.8% | 32.3% | 22.7% | 2.45 |
| 微调版 OpenVLA（真值文本 `+`，仅单视角） | — | — | — | — | — | 0.34（缺手腕视角崩溃） |
| 基线 VLA（真值文本指令 `+`） | **95.5%** | **85.0%** | **74.9%** | **66.8%** | **58.2%** | **3.80** |
| **VLAS（真值文本指令 `+`）** | 94.5% | 84.4% | 73.6% | 64.6% | 56.6% | **3.74**（原文本能力零退化） |
| 基线 VLA + **外挂 Whisper-large-v2 ASR**（语音 `*`） | 88.7% | 74.1% | 61.0% | 49.2% | 40.2% | 3.13 |
| RoboFlamingo + **外挂 Whisper-large-v2 ASR**（语音 `*`） | 89.8% | 78.6% | 68.2% | 56.5% | 48.3% | 3.41 |
| **VLAS（39 种未见音色语音直通 `*`）** | **94.2%** | **84.0%** | **73.2%** | **64.3%** | **54.6%** | **3.70**（超越级联 **+0.57**） |
| **VLAS（10 位真人实录语音直通 `*`）** | 93.6% | 82.8% | 71.6% | 61.4% | 51.3% | **3.61** |

### 2. 个性化定制操作基准与 Voice RAG 消融（Table 2，39 种未见说话人）

涵盖三类必须靠说话人身份解耦的模糊语音指令：物品归属（`Ownership`，“拿我的杯子”）、操作偏好（`Preference`，同一指令不同人偏好放抽屉或架子）与双阶段复合任务（`Compound`）：

| 策略配置 | 物品归属 (Ownership) | 用户偏好 (Preference) | 单阶复合 (Compound) | 双阶复合 Stage-1 / Stage-2 | 全任务平均成功率 (Avg. ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 纯文本基线 `VLA+`（身份信息丢失） | 17.9% | 30.8% | 23.1% | 35.9% / 5.1% | 19.2% |
| **抽掉档案库 `VLAS* - RAG`** | 15.4% | 12.8% | 25.6% | 33.3% / 10.3% | **16.0%**（分布断流崩盘） |
| 给文本基线外接档案 `VLA+ + RAG` | **97.4%** | **84.6%** | 97.4% | 82.1% / 48.7% | 82.0% |
| **完整 `VLAS*`（未见合成语音 + Voice RAG）** | 94.7% | **84.6%** | **100.0%** | **100.0% / 66.7%** | **86.5%**（纯文本 **4.5 倍**） |
| **完整 `VLAS* (Real)`（10 位真人实录语音）** | 89.5% | 70.0% | **100.0%** | 90.0% / 55.0% | **78.6%** |

此外，在阶段二产出的通用多模态底座 **VLAS-Base** 评测中（Table 3 & Table 4）：VQAv2 达 **78.7%**（与原版 LLaVA-v1.5 的 78.8% 持平），ScienceQA 达 **72.2%**（反超 LLaVA 的 66.8%），同时在 LibriSpeech 纯语音识别上取得 **2.79% WER**，与专职语音霸主 Whisper-large-v2（**2.70% WER**）几乎零差距！

![Figure 7：UR5 真实机械臂个性化抓取连续执行序列——同一句语音指令下根据声纹检索结果走向桌面上对应主人的目标水杯](../papers/vlas/images/img_067.jpg)

---

## 失效边界与工程代价

1. **合成 TTS 训练导致的“真人语音 8 点滑坡”与强噪声脆弱性**：SQA 与 CSI 全部由干净无混响的 VITS 合成语音生成。切到 10 位安静环境下的真人录音时，定制任务平均成功率就从 **86.5% 掉到 78.6%（-7.9 个百分点）**，其中偏好任务更是掉了 $14.6$ 个百分点（$84.6\% \to 70.0\%$）。一旦进入抽油烟机轰鸣、多人同时插话、老人方言口音或感冒沙哑的真实家庭厨房，前端声纹匹配与 Whisper 特征会同时劣化；声纹一旦检索错人，下游机械臂就会百分之百自信地拿错别人的私人物品。
2. **对 RAG 上下文的强耦合依赖与冷启动盲区**：消融显示训练习惯了带档案的 VLAS 一旦在推理时抽掉 RAG，成功率（**16.0%**）甚至比从没见过 RAG 的普通 VLA（19.2%）还低；而面对第一次进门的陌生访客，外部声纹库查无此人时的拒识与主动追问机制（如反问“请问哪只杯子是您的？”）在当前端到端动作自回归框架中完全缺失。
3. **无跨步历史记忆（Markov 无状态决策）**：VLAS 每一步只看当前时刻画面与当前语音，没有跨时间步隐状态。在纯文本 CALVIN 上它（3.74）输给了挂载 LSTM 历史记忆头的 [RoboFlamingo](/papers/roboflamingo/)（4.09；去掉 LSTM 后 RoboFlamingo 暴跌至 ~1.0），遇到“把刚才打开又关上的那个抽屉再拉开”这类依赖动作历史的任务就会失忆。
4. **2.50 Hz 低频离散控制限制高动态与高精密接触操作**：7B 模型吃进 ~900 个词元前缀后自回归吐 35 个离散桶词元，2.50 Hz 控制率与 256-bin 空间量化（约毫米至厘米级台阶）应付慢速桌面抓放绰绰有余，但无法胜任高速动态接球或需要连续力反馈调节的擦拭/装配任务。

---

## 技术谱系与导读关联

- **上游继承**：将 [LLaVA-1.5](/papers/llava-1-5/) 的 MLP 视觉指令架构、[Whisper](/papers/whisper/) 的海量弱监督声学编码器，与 [RT-2](/papers/rt-2/) / [OpenVLA](/papers/openvla/) 的“256-bin 冷门词表动作离散化”合流；相比把语音也离散进词表且必须全参微调的 [AudioPaLM](/papers/audiopalm/)，VLAS 采用连续帧特征堆叠 + 分阶段对齐，既保住了原 VLM 视觉精度又免去了离散声学分词器训练。
- **横向互补与后续演进**：
  - 在**时间记忆维**，与带 LSTM 跨步记忆的 [RoboFlamingo](/papers/roboflamingo/) 完全正交可叠加；
  - 在**感官扩展与动作精度维**，VLAS 往 VLA 输入端加了“耳朵与声纹记忆”，而同在导读第 12 章的姊妹篇 **[MLA](/papers/mla/)** 则往输入端加了“3D 点云与指尖触觉”、砍掉了外挂编码器并换用连续扩散动作头；后续多模态具身底座 [VLASer](/papers/vlaser/) 等也延续了原生多感官指令直通控制器的方向。
- **导读定位**：对应导读 [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md) §4 核心精讲，并跨接 [Ch18: 多模态生态](../guide/ch18-multimodal.md) 与 [Ch20: 听觉](../guide/ch20-auditory.md)。

---

## 原文信息

- **论文标题**：VLAS: Vision-Language-Action Model with Speech Instructions for Customized Robot Manipulation
- **作者**：Wei Zhao, Pengxiang Ding, Min Zhang, Zhefei Gong, Shuanghao Bai, Han Zhao, Donglin Wang（西湖大学、浙江大学、西安交通大学）
- **发表会议**：ICLR 2025（arXiv:2502.13508）
- **开源代码与数据**：https://github.com/whichwhichgone/VLAS

```bibtex
@inproceedings{zhao2025vlas,
  title     = {{VLAS}: Vision-Language-Action Model with Speech Instructions for Customized Robot Manipulation},
  author    = {Zhao, Wei and Ding, Pengxiang and Zhang, Min and Gong, Zhefei and Bai, Shuanghao and Zhao, Han and Wang, Donglin},
  booktitle = {The Thirteenth International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2502.13508}
}
```
