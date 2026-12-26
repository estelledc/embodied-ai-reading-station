---
title: "NeuralAids: Wireless Hearables With Programmable Speech AI Accelerators"
slug: neuralaids
difficulty: ⭐⭐⭐
status: deep-read
task: required
来源: papers/neuralaids/paper.md
generated_at: 2026-06-25
era: classic
num: 12
topic: auditory
year: 2024
venue: MobiCom
---

# NeuralAids：基于可编程低功耗加速器的 71.6 mW 全片上实时语音增强无线助听器

## 一句话总结（TL;DR）

**NeuralAids**（ACM MobiCom 2025）首次在微型电池供电的耳后式无线助听器硬件（5 层刚柔结合堆叠 PCB，集成 nRF5340 BLE 与 **GreenWaves GAP9** 低功耗 RISC-V + NE16 加速器）上实现了**完全不依赖手机卸载的全片上流式深度语音降噪**：通过**4 倍频域压缩时频双路径网络 + 丢弃回看样本的非对称双窗重叠相加**将算法固有延迟锁死在 **$10.0\text{ ms}$**（前人端侧模型达 $25\text{ ms}$），并通过**首尾卷积层保留 `bfloat16` + 主干双路径层 `INT8` 可学习步长量化感知训练（LSQ-QAT）**挽救了全 INT8 量化导致的 $10.46\text{ dB}$ 音质雪崩，最终仅占用 **$298.8\text{ kB}$ 片上 SRAM**、在 **$5.54\text{ ms}$** 内处理完每 $6\text{ ms}$ 音频块，AI 加速器持续功耗仅 **$71.64\text{ mW}$**，取得 **$8.19\text{ dB}$ $\text{SI-SDRi}$**（较先前端侧 SOTA TinyDenoiser 提升 $+2.22\text{ dB}$）。

---

## 场景与核心痛点

实时深度语音增强模型（如 TF-GridNet、Conformer）在桌面 GPU 上早已能从嘈杂人声与环境噪声中剥离清晰人声，但此前所有可穿戴原型都不得不挂着有线耳机连手机或树莓派计算。为什么不能用蓝牙把麦克风音频传到智能手机上跑完神经网络再传回助听器？

![NeuralAids 耳后式无线助听器真机佩戴形态：主体挂于耳廓后方，通过细导管连接耳道受话器（RIC），全流式 AI 推理 100% 在耳上完成](../papers/neuralaids/images/img_001.jpg)

核对原文 Section 1 与 Section 2.2–2.3，耳上实时听觉增强面临**四道环环相扣的物理与微架构铁律**：

1. **亚 $20\text{ ms}$ 端到端音画/直达声同步红线（拒绝蓝牙卸载）**：助听器佩戴者的耳道并非完全声学密封，外界说话人的直达声波会穿过耳塞缝隙直接到达鼓膜；若耳机处理后的增强回放声滞后超过 $10 \sim 20\text{ ms}$，直达声与延迟增强声叠加会产生严重的金属空腔梳状滤波失真（Comb-Filtering），而蓝牙无线双向传输光协议栈缓冲与抖动就高达 $15 \sim 30\text{ ms}$。因此**算法固有延迟必须 $\le 10\text{ ms}$，每 $L_C = 6\text{ ms}$ 分块（$16\text{ kHz}$ 下 $96$ 个采样点）的硬件推理时间必须严格 $< 6.0\text{ ms}$**。
2. **$1.5\text{ MB}$ 片上 SRAM 内存墙**：超低功耗微加速器 GAP9 片上仅有 **$128\text{ KB}$ L1 + $1.5\text{ MB}$ L2 SRAM**。一旦模型参数与流式中间缓存超过 $1.5\text{ MB}$ 被迫频繁读写片外 Octal-SPI L3 闪存/RAM，I/O 功耗与延迟当场击穿预算。
3. **$< 100\text{ mW}$ 纽扣电池续航红线**：要在微型助听器电池（如 675 电池或微型纽扣电池组）上连续工作 $6$ 小时以上，神经网络加速器的平均功耗必须压在 **$100\text{ mW}$** 以内。
4. **整型 NPU 量化引起的深层语音网络崩塌**：GAP9 的专用张量引擎 **NE16** 仅支持最高 **8-bit 整型权重与 8/16-bit 整型激活**；但直接将多层时频循环降噪网络做全 INT8 训练后量化（PTQ），舍入误差经多层循环放大，输出信噪比甚至跌成负值（比不降噪的原噪声还差）。

---

## 方法拆解

NeuralAids 从**五层微型硬件栈、零回看延迟时频双路径流式网络、混合精度 LSQ-QAT 软硬协同**三个层面同时动刀（核对原文 Section 2.1–2.3）：

![NeuralAids 五层刚柔结合堆叠电路板硬件分解：PWR 电源管理板（4×75mAh CP1254 电池 + 1.8V 稳压）、BT 蓝牙板（nRF5340）、AI 加速板（6 层板搭载 370MHz GAP9）、PERIPH 外设板（I2S DAC 驱动耳道受话器）与 MIC 三麦柔性板](../papers/neuralaids/images/img_000.jpg)

```
TDK PDM 麦克风 ──► GAP9 SFU (64× CIC 抽取 48kHz ──► 下采样 16kHz, 每块 L_C = 6 ms = 96 采样点)
   │ 拼入回看 L_B=6ms + 当前 L_C=6ms + 前瞻 L_F=4ms = 16ms (256 点) 分析窗 ──► GAP9 集群 FFT
   ▼
[首层保护: RISC-V 9 核集群跑 BFLOAT16]  因果 2D Conv 提取高动态范围实虚部时频特征 X_i
   ▼
[主干卸载: NE16 硬件加速器跑 INT8 (B=6 个双路径块, 帧间复用 4 类历史缓存 h_i)]
   • 频域阶段: 4× 跨步卷积压缩频点序列长度 ──► 双向 GRU (替代昂贵串行 BiLSTM)
   • 时域阶段: 单向因果 LSTM (跨块传递隐状态)
   ▼
[末层保护: RISC-V 9 核集群跑 BFLOAT16]  因果 2D DeConv 重构增强复频谱 Y_i ──► 集群 IFFT
   ▼
[非对称双窗重叠相加]  直接丢弃前部 L_B=6ms 回看点 + 短合成窗 s[i] (算法延迟锁死 L_C+L_F = 10 ms!) ──► 48kHz I2S DAC ──► 耳道受话器
```

### 1. 轻量化时频双路径网络与四重流式状态缓存（Section 2.2.2）

模型以语音分离强基线 **TF-GridNet** 为蓝本（$B = 6$ 个双路径块，特征维 $D = 32$，隐层维 $H = 32$），做三项针对嵌入式实时性的关键改造：

![流式时频双路径增强网络架构与跨块历史缓存机制 h_i：复用历史 STFT 帧、双路径块历史输出、反卷积缓冲与时域因果 LSTM 隐状态，彻底消除流式滑窗重复计算](../papers/neuralaids/images/img_007.jpg)

1. **4 倍频域跨步压缩 + 双向 GRU 替代 BiLSTM**：原版 TF-GridNet 在每一帧的所有频点上逐个跑双向 LSTM，序列过长无法在 $6\text{ ms}$ 内算完；NeuralAids 先用跨步卷积将频域序列长度压缩 **$4\times$**，再将频域循环单元换为门控更精简的 **GRU**（时域分支保留因果单向 LSTM 维持长程噪声跟踪）。
2. **四分量跨帧状态缓存 $h_i$**：流式映射 $\hat{s} _ i, h_i = \mathcal{N}(x_i, h _ {i-1})$ 在片上 SRAM 持久化缓存 ① 首层因果 2D 卷积所需的历史 STFT 帧、② 双路径模块历史输出、③ 因果 2D 反卷积中间缓冲、④ 各层时域单向 LSTM 的 `(hidden, cell)` 状态，每 $6\text{ ms}$ 新块到达时仅做纯增量计算。

### 2. 非对称双窗重叠相加：白拿 $16\text{ ms}$ 频率分辨率却砍掉回看延迟（Section 2.2.2）

这是全系统最精妙的信号处理算例。要在 $6\text{ ms}$ 步进下看清人声基频谐波，STFT 分析窗在当前块 $L_C = 6\text{ ms}$ 前后各拼了回看 $L_B = 6\text{ ms}$ 与前瞻 $L_F = 4\text{ ms}$（总窗长 $16\text{ ms}$）：

![流式语音增强端到端延迟拆解与非对称双窗对比：(A) 总延迟 = 算法延迟 + 硬件计算延迟；(B) 传统对称窗重叠相加必须等待下一块的回看区输出，多付 L_B 延迟；(D) 非对称短合成窗在逆 DFT 后直接丢弃回看样本，把算法延迟锁死在 L_C + L_F = 10 ms](../papers/neuralaids/images/img_006.jpg)

- **传统对称窗陷阱（图 B）**：输入端等前瞻花掉 $L_F = 4\text{ ms}$；输出端做对称汉宁窗逆变换重叠相加（Overlap-Add）时，重构当前块 $y_i$ 必须叠加**下一块 $y _ {i+1}$ 的 $L_B$ 回看区输出**，导致输出端被迫再多等一个周期，算法延迟飙升至 $16 \sim 22\text{ ms}$。
- **非对称双窗破局（图 D）**：分析端采用全 $1$ 矩形窗吃满 $16\text{ ms}$ 上下文；逆 DFT 回到时域后**立即丢弃最前面的 $L_B = 6\text{ ms}$ 回看采样点**，仅在后部 $L_C + L_F = 10\text{ ms}$ 采样点上施加满足完美重构恒等式（当 $L_C > L_F$）的非对称短合成窗 $s[i]$：

$$s[i] = 1 \quad (i \in [L_F, \, L_C]), \qquad s[i] = \frac{1}{\lfloor (L_C + L_B)/L_C \rfloor + 1} \quad (i \notin [L_F, \, L_C])$$

由此在不损失半点频域上下文的前提下，使当前块输出彻底与下一块解耦，**算法固有延迟严格等于 $L_C + L_F = 6 + 4 = 10.0\text{ ms}$**！

### 3. 首尾 `bfloat16` + 主干 `INT8` 混合精度与 LSQ-QAT（Section 2.3）

统一仿射量化与反量化定义为：

$$Q(r) = \operatorname{round}\left(\frac{r}{S}\right) + Z, \quad \hat{r} = S \left(Q(r) - Z\right)$$

适配 GAP9 NE16 硬件特性，权重采用**逐通道对称 INT8 量化**（$Z = 0$），激活采用**逐张量非对称 INT8 量化**。作者定位出量化崩溃的病灶在于**首层输入 2D 卷积与末层输出 2D 反卷积**——这两层直接读写未压缩的高动态范围复数频谱，8-bit 截断会直接抹平微弱辅音并引入量化底噪。因此 NeuralAids 将**首尾两层保留为 `bfloat16` 放在 9 核 RISC-V 集群上执行**，将其余算力占比超 $90\\%$ 的 6 个双路径块量化为 `INT8` 跑在 NE16 上；并在 4 类真实双耳房间冲激响应（BRIR：CIPIC / RRBRIR / ASH / CATTRIR）+ WHAM! 噪声 + 动态头部转动仿真数据上，采用 **Straight-Through 梯度估计 + 可学习步长量化（LSQ，用任务梯度端到端优化缩放因子 $S$）** 进行 30 轮量化感知微调（QAT）。

---

## 关键实验与消融

核对原文 Section 2.1.3 **Table 1** 与 Section 3.1 **Table 2 & Table 3** 的完整音质、内存、时延与实测电流功耗账本（GAP9 运行在 $1.8\text{ V}, \, 370\text{ MHz}$）：

| 模型与量化配置 | 语音质量增益 $\text{SI-SDRi}$ (dB) | 片上 SRAM 占用 (kB) | 单块 $6\text{ ms}$ 硬件耗时 (ms) | AI 芯片实测功耗 (mW) | 实时性与工程结论 |
|--------------|----------------------------------|-------------------|-------------------------------|--------------------|----------------|
| **TinyDenoiser（基线，BFLOAT16）** | $6.30 \pm 3.52$ | — | 超时（非实时） | — | 模型容量小，音质上限受限 |
| **TinyDenoiser（基线，Mix QAT）** | $5.97 \pm 3.35$ | $1195.9$ | $0.58$ | $24.12$ | 虽快但吃掉 $1.2\text{ MB}$ SRAM，音质落后 $2.22\text{ dB}$ |
| **NeuralAids（全 BFLOAT16 浮点上界）** | **$8.76 \pm 3.41$** | — | $> 6.0$（超时） | — | 无法使用 NE16 硬件加速，违反 $6\text{ ms}$ 实时死线 |
| **NeuralAids（全网 INT8 PTQ）** | **$-1.70 \pm 7.50$** | $280.4$ | $5.19$ | $58.57$ | **暴跌 $10.46\text{ dB}$！深层循环量化噪声累积致彻底崩盘** |
| **NeuralAids（首尾 BF16 + 主干 INT8 Mix PTQ）** | $+0.90 \pm 5.40$ | $298.8$ | $5.54$ | $71.64$ | 护住首尾动态范围回升 $2.6\text{ dB}$，但无 QAT 仍不可用 |
| **NeuralAids（首尾 BF16 + 主干 INT8 Mix QAT）** | **$+8.19 \pm 3.38$** | **$298.8$** | **$5.54$** | **$71.64$** | **距浮点上界仅差 $0.57\text{ dB}$，内存仅占 TinyDenoiser 的 $1/4$！** |

![不同输入信噪比下全浮点模型与混合精度 LSQ-QAT 模型的输出 SI-SDR 对比曲线：QAT 在全噪声区间紧密贴合浮点上界](../papers/neuralaids/images/img_008.jpg)

**整机系统功耗与时延闭环核对**：
- **端到端总延迟**：$10.0\text{ ms}$（非对称双窗算法延迟）$+ \, 5.54\text{ ms}$（含数据类型转换、FFT、NPU 推理与 IFFT 的全链路硬件耗时）$= \mathbf{15.54\text{ ms} < 20\text{ ms}}$；
- **整机总功耗仅 $81.90\text{ mW}$**：除 GAP9 推理消耗 **$71.64\text{ mW}$** 外，外围器件常驻功耗合计仅 **$10.26\text{ mW}$**（Table 1：nRF5340 BLE 芯片 $6.75\text{ mW}$ + PDM 麦克风阵 $2.02\text{ mW}$ + $20\text{ dB}$ 增益耳道受话器放音 $1.49\text{ mW}$），纯靠合成空间化数据训练即零样本泛化至 6 个真实室内外移动场景，在 28 名受试者主观盲评中显著胜出。

---

## 失效边界与工程代价

1. **高信噪比干净输入下的微弱量化底噪天花板**：如原文 Figure 4 所示，当外部环境极其安静（输入 $\text{SI-SDR}$ 很高）时，环境背景噪声退去，INT8 激活固有的微小固定量化步长底噪占比显现，与全浮点模型的差距会比强噪环境下略大。
2. **单麦克风输入与短距离 BLE 天线吞吐限制**：尽管硬件柔性板上预留了 3 颗麦克风，本文当前部署的推理管线仅使用了单颗麦克风做单通道语音降噪（尚未开启多麦空间波束定向选择特定说话人）；且受耳后微型贴片天线尺寸限制，与手机/电脑做辅助 BLE 无线数据回传在距离超过 $3\text{ m}$ 后吞吐率会跌至 $200\text{ kbps}$ 以下。

---

## 技术谱系与导读关联

- **端侧听觉软硬协同标杆**：如果说 [Conv-TasNet](/papers/conv-tasnet/) 与 [Proactive Hearing](/papers/proactive-hearing/) 解决了“怎么在算法层分离语音与锁定伙伴”，NeuralAids 则打通了“怎么把高性能时频分离网络塞进 **$< 300\text{ kB}$ SRAM、$< 100\text{ mW}$、$< 16\text{ ms}$ 总延迟**的微型穿戴芯片”的最后一公里。
- **具身导读连接**：非对称双窗延迟算例、混合精度 QAT 与具身听觉系统对比详见 [Ch20: 听觉智能](../guide/ch20-auditory.md)。

---

## 原文信息

- **标题**：Wireless Hearables With Programmable Speech AI Accelerators (NeuralAids)
- **作者**：Malek Itani, Tuochao Chen, Arun Raghavan, Gavriel Kohlberg, Shyamnath Gollakota（University of Washington, CS & Otolaryngology）
- **发表会议**：ACM MobiCom 2025（31st Annual International Conference on Mobile Computing and Networking）
- **DOI**：`https://doi.org/10.1145/3680207.3765251`
