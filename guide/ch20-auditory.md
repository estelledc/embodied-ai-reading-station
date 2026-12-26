# Ch20: 听觉智能——Whisper / AudioLM / Proactive Hearing / NeuralAids / Acoustic Swarms

> Part 5: 感知模态扩展
> 前置章节：[Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP](ch19-rf-perception.md)
> 后续章节：[Ch21: 数据集全景——Open X-Embodiment / DROID / BridgeData V2 / LIBERO](ch21-datasets.md)
> [返回目录](README.md)

---

## 20.1 声学感知在具身系统中的独特物理位置

在机器人的全部感官中，空气声波（纵波机械振动，室温 $20^\circ\text{C}$ 下传播速度 $c_s \approx 343\text{ m/s}$）与光学、射频电磁波（$c \approx 3 \times 10^8\text{ m/s}$）相差近一百万倍的波速，反而带来了三项不可替代的工程红利：

1. **低速传播带来的亚厘米级时间测距与全向绕射**：光走 $1\text{ cm}$ 只需 $33\text{ ps}$，普通微控制器定时器根本测不准；而声波走 $1\text{ cm}$ 需要 **$29.15\text{ }\mu\text{s}$**——一颗几十美分的普通微控制器用 $62.5\text{ kHz}$ 音频采样时钟（单采样周期 $16\text{ }\mu\text{s}$），就能直接量出 **$5.5\text{ mm}$** 级别的到达时间差！同时，人声与环境音主要分布在 $100\text{ Hz} \sim 8\text{ kHz}$（波长 $\lambda \approx 3.43\text{ m} \sim 4.3\text{ cm}$），遇到桌椅、门框与人体能自然绕射传播，提供零盲区的 $360^\circ$ 被动预警。
2. **接触力学与内部状态的瞬态声学指纹**：卡扣插到位时 $2 \sim 6\text{ kHz}$ 的高频阻尼冲击脉冲、往不透明保温杯倒水时液柱上方空气腔谐振频率的连续上移、轴承早期点蚀的高频周期冲击，都是视觉与毫米波完全看不见的机械状态反馈。
3. **最自然但算力时延最苛刻的人机交互通道**：在多人嘈杂的真实房间（“鸡尾酒会难题 Cocktail Party Problem”）中，具身机器人与可穿戴听觉助手机器必须弄清“谁在跟我说话、他在哪、说了什么”，而且流式听觉增强的**端到端延迟必须压在 $10 \sim 20\text{ ms}$ 感知阈值以内**，端侧设备功耗往往受限于**几十毫瓦（mW）**。

本章先推演双耳空间听觉（ITD / ILD）与现代音频时频/离散编解码（Whisper / SoundStream / AudioLM / Conv-TasNet）的数学基础，再深入核对华盛顿大学（UW）移动智能团队的三项具身听觉系统代表作：**Proactive Hearing**（自语音锚定快慢双流主动对话提取）、**NeuralAids**（$71.6\text{ mW}$ 毫瓦级耳后无线 AI 助听器软硬协同设计）与 **Acoustic Swarms**（厘米级微型机器人自部署分布式声学阵列）。

---

## 20.2 空间声学几何与现代神经音频表征基础

### 20.2.1 双耳到达时间差（ITD）与双耳声级差（ILD）的互补物理模型

人类与双耳机器人仅凭左右两颗间距为 $d$ 的麦克风就能分辨声源方位角 $\theta \in [-\frac{\pi}{2}, +\frac{\pi}{2}]$（定义正前方中垂线为 $\theta = 0$，右侧为正），依靠的是瑞利勋爵提出的**双工空间听觉理论（Duplex Theory）**——低频靠时间/相位差，高频靠头影能量差：

1. **双耳到达时间差（Interaural Time Difference, ITD / TDoA）**：
   - 若两颗麦克风悬空无遮挡（自由场平面波近似），波程差为 $\Delta r = d \sin\theta$，到达时间差为：

$$\text{ITD} _ {\text{free}}(\theta) = \frac{d \sin\theta}{c_s}$$

   - 若两颗麦克风安装在半径为 $a = d / 2$ 的近似球形人头或机器人头部两侧，声波到达远侧耳必须沿球面弧线绕射（**Woodworth 球形头绕射公式**）：

$$\text{ITD} _ {\text{head}}(\theta) = \frac{a}{c_s} \left( |\theta| + \sin|\theta| \right) \cdot \operatorname{sign}(\theta), \quad \theta \in \left[-\frac{\pi}{2}, \, \frac{\pi}{2}\right]$$

   - **窄带空间相位混叠频率上限**：频率为 $f$ 的正弦声波在两麦间产生的相位差为 $\Delta \psi(f, \theta) = 2 \pi f \cdot \text{ITD}(\theta)$。为保证 $|\Delta \psi| \le \pi$ 不发生 $2\pi$ 整数倍缠绕歧义，自由场无混叠最高频率为：

$$f _ {\text{alias}} = \frac{1}{2 \cdot \max _ \theta |\text{ITD}(\theta)|} = \frac{c_s}{2 d}$$

2. **双耳声级差（Interaural Level Difference, ILD）**：
   当声波频率升高使得波长小于头部直径（$\lambda < 2a$，即 $f > \frac{c_s}{d}$）时，低频绕射效应减弱，头部对声波形成显著的**声影阻挡（Acoustic Head Shadow）**，远侧麦克风接收到的声压幅度明显低于近侧麦克风。记左右耳与头部散射相关的头相关传递函数（HRTF）频响分别为 $H_L(f, \theta)$ 与 $H_R(f, \theta)$，频点 $f$ 处的声级差（单位 $\text{dB}$）定义为：

$$\text{ILD}(f, \theta) = 20 \log _ {10} \frac{|H_R(f, \theta)|}{|H_L(f, \theta)|}$$

   在低频段（$f < 500\text{ Hz}$），声波轻松绕过头部，$|H_R| \approx |H_L|$，$\text{ILD} \approx 0\text{ dB}$ 几乎无方向分辨力，此时恰好由无混叠的 $\text{ITD}$ 主导；在高频段（$f > 1.5\text{ kHz}$），窄带相位虽已混叠，但 $\text{ILD}$ 高达 $5 \sim 20\text{ dB}$ 且随方位角单调剧变，配合宽带包络互相关即可全频段唯一锁定方位（俯仰角与前后锥歧义则由耳廓/外壳非对称腔体引入的高频谱凹口 Spectral Notch 消解）。

**最小手算算例：双耳机器人头部定位的微秒与频段账本**
设人形机器人头部两侧麦克风间距 $d = 0.18\text{ m}$（等效半径 $a = 0.09\text{ m}$），声速 $c_s = 343\text{ m/s}$，音频 ADC 采样率 $f_s = 48\text{ kHz}$（单采样间隔 $T_s = 20.83\text{ }\mu\text{s}$），声源位于右前方 $\theta = 30^\circ = \frac{\pi}{6}\text{ rad}$：
- 自由场平面波时差：$\text{ITD} _ {\text{free}} = \frac{0.18 \times \sin 30^\circ}{343} = \frac{0.09}{343} \approx \mathbf{262.4\text{ }\mu\text{s}}$（对应 $262.4 / 20.83 \approx 12.6$ 个离散采样点偏移）；
- 计入头部球面绕射后的真实时差：$\text{ITD} _ {\text{head}} = \frac{0.09}{343} \left(\frac{\pi}{6} + 0.5\right) = 2.624 \times 10^{-4} \times 1.0236 \approx \mathbf{268.6\text{ }\mu\text{s}}$（正侧方 $\theta = 90^\circ$ 时达到生理极值 $\frac{0.09}{343}(\frac{\pi}{2} + 1) \approx \mathbf{674.6\text{ }\mu\text{s}}$）；
- 窄带相位无混叠上限：$f _ {\text{alias}} = \frac{343}{2 \times 0.18} \approx \mathbf{952.8\text{ Hz}}$。这也是为什么工程上定位宽带人声从不单看某一个频点的相位，而是采用**广义互相关相位变换（GCC-PHAT）**或**可控响应功率（SRP-PHAT）**，将所有频点互功率谱做白化归一化后相干叠加：

$$R _ {\text{PHAT}}(\tau) = \int _ {-\infty}^{+\infty} \frac{X_1(f) X_2^{\ast}(f)}{\left| X_1(f) X_2^{\ast}(f) \right|} e^{j 2\pi f \tau} \, df$$

  白化分母抹平了语音共振峰幅度差异，只保留全频段一致的纯传播相位斜率，在混响房间内形成尖锐的直达波时延主峰。

### 20.2.2 从 Log-Mel、时域掩码到残差向量量化（Whisper / Conv-TasNet / SoundStream / AudioLM）

单通道或多通道波形进入深度网络主要有三条标准表征管线：

1. **短时傅里叶变换（STFT）+ 对数梅尔频谱（Whisper 语音识别底座）**：
   **Whisper**（Radford et al., ICML 2023）将输入音频统一重采样至 $16\text{ kHz}$，以 $25\text{ ms}$ 汉宁窗（$400$ 点）、$10\text{ ms}$ 帧移（$160$ 点）计算 STFT 功率谱，再通过按人耳非线性频率感知分布的 $80$（Large-v3 为 $128$）个三角形梅尔滤波器组对数压缩，一段 $30\text{ s}$ 语音被规整为形状 $(80, 3000)$ 的张量；经两层步长为 $2$ 的 1D 卷积下采样为 $1,500$ 个时间步特征送入 Encoder-Decoder Transformer，依托 **$68$ 万小时**互联网多语言多任务（转写、翻译、时间戳、静音检测）弱监督训练，具备极强的抗背景噪声语音指令理解力（在 [Ch12](ch12-openvla-vlas-mla.md) VLAS 中作为语音直通 VLA 的灵感基线）。

2. **极短窗可学习时域分离与 SI-SDR 度量（Conv-TasNet 语音分离底座）**：
   核对本地原文 `papers/conv-tasnet/paper.md`（Luo & Mesgarani, IEEE/ACM TASLP 2019）：传统频域语音分离只对混合 STFT 幅度谱乘实数掩码，然后直接借用**带噪混合信号的损坏相位**做逆变换，这既锁死了重建上限，又要求至少 $16 \sim 32\text{ ms}$ 长 STFT 窗才能看清男女声基频谐波（算法延迟过高）。
   **Conv-TasNet** 彻底抛弃 STFT，改用窗长仅 **$2\text{ ms}$**（$16\text{ kHz}$ 下仅 $32$ 个采样点，跨步 $1\text{ ms}$）的一维可学习线性卷积编码器提取非负过完备高维特征，用堆叠膨胀一维时序卷积网络（TCN）预测各说话人掩码，再经线性转置卷积直接解码回波形，并端到端最大化**尺度不变信噪失真比（Scale-Invariant Signal-to-Distortion Ratio, SI-SDR）**：

$$\mathbf{s} _ {\text{target}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\lVert \mathbf{s} \rVert_2^2} \mathbf{s}, \quad \mathbf{e} _ {\text{noise}} = \hat{\mathbf{s}} - \mathbf{s} _ {\text{target}}, \quad \text{SI-SDR}(\hat{\mathbf{s}}, \mathbf{s}) = 10 \log _ {10} \frac{\lVert \mathbf{s} _ {\text{target}} \rVert_2^2}{\lVert \mathbf{e} _ {\text{noise}} \rVert_2^2}\text{ (dB)}$$

   工程评测通常报告分离后输出与原始带噪输入之差，即 **SI-SDR 改善量（$\text{SI-SDRi} = \text{SI-SDR} _ {\text{out}} - \text{SI-SDR} _ {\text{in}}$）**：每提升 $+3\text{ dB}$ 意味着残留干扰噪声能量被削减一半，$+10\text{ dB}$ 意味着干扰能量被压低到原来的 $1/10$。

3. **残差向量量化神经编解码与双层离散生成（SoundStream & AudioLM）**：
   要像大语言模型预测离散文本 Token 一样原生生成连续高采样率音频（$24\text{ kHz}$ 每秒 $24,000$ 个采样点），必须先做高压缩率离散化。核对本地原文 `papers/soundstream/paper.md`（Zeghidour et al., 2021）及 Meta 后续开源版 **EnCodec**：
   - 全卷积编码器先将 $24\text{ kHz}$ 波形跨步下采样 $320$ 倍至 $75\text{ Hz}$ 连续帧向量 $\mathbf{z} _ t$；
   - 若用单层码本在 $6\text{ kbps}$ 码率下量化（每帧分配 $6000 / 75 = 80\text{ bits}$），码本大小高达 $2^{80} \approx 1.2 \times 10^{24}$，内存根本放不下！SoundStream 引入 **$N_q$ 层级联残差向量量化（Residual Vector Quantization, RVQ）**：每一层只用 $K = 1024$（即 $\log_2 1024 = 10\text{ bits}$）的小码本去量化上一层剩下的残差：

$$\mathbf{r} _ 0 = \mathbf{z} _ t, \quad \hat{\mathbf{z}} _ t^{(q)} = Q_q(\mathbf{r} _ {q-1}), \quad \mathbf{r} _ q = \mathbf{r} _ {q-1} - \hat{\mathbf{z}} _ t^{(q)} \quad (q = 1, \dots, N_q), \quad \hat{\mathbf{z}} _ t = \sum _ {q=1}^{N_q} \hat{\mathbf{z}} _ t^{(q)}$$

   - $N_q = 8$ 层码本仅需存储 $8 \times 1024 = 8,192$ 个向量，却能组合出 $(2^{10})^8 = 2^{80}$ 种精细波形表示！配合训练期随机截断层数的 **Quantizer Dropout**，单套权重支持 $3 \sim 18\text{ kbps}$ 任意动态码率切换，在 **$3\text{ kbps}$** 超低码率下的主观听感即超越传统 **$12\text{ kbps}$ Opus**。
   - **AudioLM**（Borsos et al., Google 2023）在此基础上发现：纯 RVQ 声学 Token 虽然保真，但缺乏长程语言逻辑（直接自回归续写几秒就会胡言乱语）；通过先用自监督 `w2v-BERT` 离散聚类生成**语义 Token**（规划话语词汇与句法），再条件分层生成 SoundStream 的**粗层声学 Token（$q=1..4$）$\to$ 细层声学 Token（$q=5..12$）**，同时实现了语义连贯与说话人音色/环境混响的一致延续。

---

## 20.3 Proactive Hearing：自语音锚定与快慢双流主动对话提取

把语音分离模型从离线服务器搬到真实嘈杂餐厅里的可穿戴眼镜、耳机或陪护机器人头上时，马上撞上一个比“怎么把所有声音拆开”更本质的意图难题：**周围同时有五六个人在说话，系统怎么知道用户此刻想听哪几个人，不想听哪几个人？**

### 20.3.1 被动点选的交互困境与实时注意力内存墙

核对本地原文 `papers/proactive-hearing/paper.md`（Hu, Itani, Chen & Gollakota, UW, *Proactive Hearing Assistants that Isolate Egocentric Conversations*，Section 1 & Section 3）：
- 现有定向助听方案全是**被动响应式（Reactive）**：要么逼用户掏出手机点击屏幕提前录入对话者的声纹样本，要么死板地只放大正前方 $\pm 15^\circ$ 锥角内的声音——一旦三个人围坐圆桌边吃边聊、用户转头看菜单，或者原本同桌聊天的熟人扭头去接隔壁桌的话茬，固定空间波束与静态声纹库就会立刻跟丢或把干扰对话灌进耳朵。
- 如果改用自注意力 Transformer 持续追踪长达数分钟的多人话轮转换（Turn-taking），流式音频要求每 **$10 \sim 20\text{ ms}$** 就吐出一块增强音频（蓝牙传输手机有 $10 \sim 30\text{ ms}$ 抖动，上云有 $100 \sim 200\text{ ms}$ 延迟，必须在本地端侧直出），分钟级细粒度块序列会让全自注意力的计算与内存按序列长度平方 $O(L^2)$ 爆炸，嵌入式芯片瞬间超时卡顿。

### 20.3.2 自语音锚定（Self-Speech Anchoring）与快慢双模型解耦架构

Proactive Hearing 用两个紧扣第一视角物理特性的设计解开了死结（原文 Section 3.2 & Figure 2）：

```
双耳第一视角麦克风流 (Left, Right)
   │
   ├──► 指向佩戴者嘴部流式波束成形 ──► 提取佩戴者自语音 (Self-Speech) ──┐
   │                                                                   ▼
   ├──(每 T = 1.0 s 慢分支)────► 慢速对话上下文模型 (Attention) ──► 对话伙伴状态嵌入 e_conv
   │                              (追踪话轮交替/低重叠互动规律)          │ (异步更新，滞后 1s 无阻塞)
   │                                                                   ▼
   └──(每 τ = 12.5 ms 快分支)──► 快速流式分离模型 (轻量 LSTM) ──────► 实时纯净对话伙伴语音输出
                                 (嵌入式端耗时 8.9 ms, 内存 86.3 MB)    (用户自己开口期间 VAD 自动静音)
```

1. **以佩戴者自语音作零操作意图锚点**：
   在第一视角双耳录音中，佩戴者自己开口说话的声压天然最强且空间方位固定在嘴部。前端流式波束成形器定向提取出佩戴者自语音——只要用户开口参与对话几秒钟，系统无需任何按键或声纹注册即自动激活，并根据人类对话的**话轮转换动力学（Turn-taking Cues：与佩戴者交替接话、极少长时间大段同时抢话重叠、停顿呼应紧密）**，自动锁定当前与佩戴者处于同一场对话中的 $1 \sim 2$ 位伙伴，并在某位伙伴中途脱离去跟旁人另起话题时动态将其剔除！
2. **快慢双流异步解耦（$\tau = 12.5\text{ ms}$ vs. $T = 1.0\text{ s}$）**：
   - **慢速对话嵌入模型（Slow Conversational Model，周期 $T = 1\text{ s}$）**：基于长上下文 Attention 网络，输入过去 $1\text{ s}$ 的单声道混合音频与波束成形提取的自语音，以粗时间粒度捕捉分钟级话轮互动关系，每秒更新一次紧凑的对话条件嵌入 $\mathbf{e} _ {\text{conv}}$。因为它允许滞后主音频流 $1\text{ s}$ 异步运行，完全不阻塞实时音频通路（在 Apple M2 芯片上每 $1\text{ s}$ 音频耗时 **$41.3\text{ ms}$**，峰值内存 **$591.47\text{ MB}$**，甚至可通过低速链路放在随身手机协处理器上算）。
   - **快速流式分离模型（Fast Streaming Model，周期 $\tau = 12.5\text{ ms}$）**：轻量级单声道因果 LSTM 分离网络，**既不运行沉重的长历史自注意力，也不等待波束成形器输出**，只吃当前最新到达的 **$12.5\text{ ms}$** 原始音频块与上一秒缓存好的 $\mathbf{e} _ {\text{conv}}$，直接输出增强后的对话伙伴语音（用户本人发声时段由本地 VAD 自动压低回放以免听到自己的延迟回声）。

### 20.3.3 实测实时性能与动态话轮泛化证据

核对原文 Section 1、Section 3.4 与 Section 4：
- **嵌入式端实时账本**：快速流式模型在低功耗嵌入式开发板 **Orange Pi 5B** 上处理每 **$12.5\text{ ms}$** 音频块平均仅耗时 **$8.9\text{ ms}$**（严格小于帧周期实时死线），流式推理峰值内存仅 **$86.33\text{ MB}$**；
- **跨语种与真机多人动态评测**：模型仅在空间化的英语/中文合成多方混合对话（Candor 850 小时 + RAMC 180 小时 + LibriTTS 时间戳重组，含 `Libri leaving` 中途换桌动态场景，并专门对熟人面对面聊天的静音/抢话重叠比例做扰动微调）上训练，零样本推广到未见日语双工对话集及 **$11$ 名受试者佩戴双耳硬件实地录制的 $6.8$ 小时 2–3 人动态对话**：对话伙伴选择准确率达 **$80\\% \sim 92\\%$**，误把干扰说话人当伙伴放大的混淆率仅 **$1.5\\% \sim 2.2\\%$**，目标伙伴语音 **$\text{SI-SDRi}$ 提升 $7.22 \sim 11.95\text{ dB}$**。
- **适用边界**：该机制显式建立在“佩戴者主动开口参与交谈”的前提之上；若用户全程一言不发只做被动旁听（例如坐在台下听讲座），缺乏自语音话轮锚点，系统便不会擅自猜测目标说话人。

---

## 20.4 NeuralAids：71.6 mW 毫瓦级无线助听器的软硬协同账本

Orange Pi 5B 或手机芯片的功耗仍在数瓦（$\text{W}$）量级，需要巴掌大的锂电池。如果把算力预算再砍掉两个数量级——**把整个流式深度语音增强神经网络塞进一颗挂在耳后、靠微型纽扣电池连续供电 6 小时以上的无线助听器/耳塞里**，系统该怎么设计？

核对本地原文 `papers/neuralaids/paper.md`（Itani, Chen, Raghavan, Kohlberg & Gollakota, UW, **ACM MobiCom 2025**, *Wireless Hearables With Programmable Speech AI Accelerators / NeuralAids*），这是一份把**算法延迟、片上 SRAM 内存、混合精度量化与毫瓦级硬件功耗**算到极致的标准范本。

### 20.4.1 耳上实时听觉 AI 的四道硬铁律

为什么不能用蓝牙把麦克风音频传给手机算完再传回耳机？因为真耳道不是完全密封的：外界说话人的直达原声会穿过耳塞缝隙直接震动鼓膜，如果增强后的耳机回放声比直达原声慢超过 **$10 \sim 20\text{ ms}$**，两路声音叠加会产生极难受的金属桶梳状滤波伪影（Comb-Filtering Effect）与口型音画不同步，而普通 BLE 双向无线链路光协议缓冲和重传抖动就吃掉 $15 \sim 30\text{ ms}$！因此流式推理必须 $100\\%$ 在耳上本地完成，并同时满足四条硬指标（原文 Section 1 & 2.2–2.3）：
1. **分块实时死线**：音频处理采样率 $16\text{ kHz}$，每块步进 $L_C = 6\text{ ms}$（$96$ 个采样点），单块完整硬件处理时间（含 FFT + NPU 推理 + IFFT）必须 **$< 6.0\text{ ms}$**；
2. **超低延迟预算**：算法固有延迟 **$\le 10\text{ ms}$**，加上硬件计算后的端到端总延迟 **$< 20\text{ ms}$**（前人端侧模型 TinyDenoiser 算法延迟达 $25\text{ ms}$，不合格）；
3. **片上内存红线**：AI 加速器 **GreenWaves GAP9** 片上仅有 **$128\text{ KB}$ L1 + $1.5\text{ MB}$ L2 SRAM**，模型权重与全部流式缓存必须彻底装进 $1.5\text{ MB}$ 以内（一旦溢出读写片外 Octal-SPI L3 RAM，功耗与延迟当场超标）；
4. **毫瓦级功耗红线**：整机神经网络持续运行功耗必须 **$< 100\text{ mW}$**。

### 20.4.2 非对称双窗 Overlap-Add：白拿回看频率分辨率却零额外延迟

NeuralAids 采用基于 TF-GridNet 裁剪改造的**时频双路径（Dual-Path Time-Frequency）流式架构**（原文 Section 2.2.2）：针对原版 TF-GridNet 频域双向 LSTM 逐频点串行扫描太慢的瓶颈，先用 **4 倍跨步卷积压缩频率维长度**，并把频域模块替换为更轻量的 **双向 GRU**（时域模块保持因果单向 LSTM，并在帧间持久化维护 STFT 历史帧、双路径输出、反卷积缓冲与 LSTM 隐状态共 4 项缓存 $h_i$ 杜绝重复计算）。

最精妙的信号处理设计在于**非对称双窗重叠相加（Dual-Window Overlap-Add，原文 Section 2.2.2 Figure 3B vs. 3D）**，我们手算一遍它的毫秒级延迟账本：
- 若直接对 $L_C = 6\text{ ms}$（$96$ 点）超短块做 FFT，频率分辨率高达 $166.7\text{ Hz}$，根本分不清人声谐波与噪声；为此必须在当前块 $L_C = 6\text{ ms}$ 两侧拼上过去已到达的**回看样本 $L_B = 6\text{ ms}$** 和未来即将到达的**前瞻样本 $L_F = 4\text{ ms}$**，组成总长 $L_B + L_C + L_F = 16\text{ ms}$（$256$ 点 FFT）的分析窗口。
- **传统对称窗的延迟陷阱**：前瞻 $L_F = 4\text{ ms}$ 必须在输入端硬等 $4\text{ ms}$；更隐蔽的是，常规对称汉宁窗做逆 DFT 重叠相加时，重构当前块 $y_i$ 需要叠加**下一块 $y _ {i+1}$ 的回看区输出**（原文 Figure 3B），迫使输出端再额外干等下一块走完（白白多加 $L_B = 6\text{ ms}$ 甚至整块周期延迟，总算法延迟飙到 $16 \sim 22\text{ ms}$）！
- **非对称双窗破局**：NeuralAids 在输入端用全 $1$ 矩形分析窗吃满 $16\text{ ms}$ 上下文做 DFT 与网络增强；但在逆 DFT 回到时域的瞬间，**直接丢弃前部 $L_B = 6\text{ ms}$ 回看采样点**，仅在剩余的 $L_C + L_F = 10\text{ ms}$ 区间上乘以满足完美重构条件（当 $L_C > L_F$）的非对称短合成窗 $s[i]$：

$$s[i] = 1 \quad (i \in [L_F, \, L_C]), \qquad s[i] = \frac{1}{\lfloor (L_C + L_B)/L_C \rfloor + 1} \quad (i \notin [L_F, \, L_C])$$

  如此一来，当前块输出完全不再依赖下一块的回看区——**白拿了 $16\text{ ms}$ 窗口的精细频率分辨率，却把算法固有延迟严格锁死在 $L_C + L_F = 6 + 4 = \mathbf{10.0\text{ ms}}$**！

### 20.4.3 首尾 BF16 + 主干 INT8 混合精度 QAT 与实测硬件总账本

NeuralAids 硬件由 5 块刚柔结合堆叠电路板组成（`PWR` 电源板含 $300\text{ mAh}$ 电池组与 $1.8\text{ V}$ 稳压、`BT` 板搭载 nRF5340 BLE SoC、`AI` 6 层板搭载 $370\text{ MHz}$ **GAP9**、`PERIPH` 板含超低功耗 I2S DAC 驱动耳道受话器、`MIC` 柔性板含 3 颗 PDM 麦克风）。GAP9 内部的 **NE16 硬件张量加速器**极省电，但**只支持 8-bit 整型权重与 8/16-bit 整型激活**；浮点运算只能退回旁边 9 核 RISC-V 集群软算，无法在 $6\text{ ms}$ 内跑完全网。

当作者尝试把训练好的浮点双路径网络直接量化上板时，观测到了极具警示意义的**深度时频网络量化雪崩效应**（核对原文 Section 2.3.3–3.1.3 **Table 2 & Table 3**）：

| 模型与量化策略 | 语音增强 $\text{SI-SDRi}$ (dB) | 片上内存占用 (kB) | 单块 $6\text{ ms}$ 硬件耗时 (ms) | GAP9 推理功耗 (mW) | 工程可行性判定 |
|--------------|------------------------------|-----------------|-------------------------------|------------------|--------------|
| **TinyDenoiser（基线，Mix QAT）** | $5.97 \pm 3.35$ | $1195.9$ | $0.58$ | $24.12$ | 能实时跑，但模型简单导致降噪上限低，且原版延迟 $25\text{ ms}$ |
| **NeuralAids（全 BFLOAT16）** | **$8.76 \pm 3.41$** | — | $> 6.0$（超时） | — | 音质最高，但无法用 NE16 加速，违反实时死线 |
| **NeuralAids（全 INT8 PTQ 训练后量化）** | **$-1.70 \pm 7.50$** | $280.4$ | $5.19$ | $58.57$ | **彻底崩盘（暴跌 $10.46\text{ dB}$，输出比原带噪语音还烂！）** |
| **NeuralAids（首尾 BF16 + 主干 INT8 Mix PTQ）** | $+0.90 \pm 5.40$ | $298.8$ | $5.54$ | $71.64$ | 保住首层 2D Conv 与末层 2D DeConv 动态范围，回血 $2.6\text{ dB}$ 仍不够用 |
| **NeuralAids（首尾 BF16 + 主干 INT8 Mix QAT）** | **$+8.19 \pm 3.38$** | **$298.8$** | **$5.54$** | **$71.64$** | **软硬协同最优解：距全浮点仅差 $0.57\text{ dB}$，全面达标！** |

看清这张表里的三条硬核工程经验：
1. **为什么首尾两层绝不能压成 INT8？** 首层 2D 卷积直接吃高动态范围的原始复频谱实虚部，末层 2D 转置卷积直接合成送往逆 FFT 的复频谱，这两处一旦截断成 256 个离散台阶（INT8），高频清辅音与静音底噪立刻产生刺耳的量化底噪；把首尾两层留在 RISC-V 集群跑 `bfloat16`、把占算力 $90\\%$ 以上的中间 6 个双路径主干块（每通道对称权重 INT8 + 每张量非对称激活 INT8）卸载到 NE16，内存仅微增 $18.4\text{ kB}$、耗时仅增 $0.35\text{ ms}$。
2. **深层循环网络必须配带可学习步长（LSQ）的量化感知训练（QAT）**：仅做 PTQ 校准无法消除 6 层级联双路径块里的非线性舍入误差累积；通过 Straight-Through 梯度与 LSQ 联合微调量化比例因子 $S$ 仅 30 个 epoch，就把混合精度模型从 $+0.90\text{ dB}$ 拉回 $+8.19\text{ dB}$（注：原文 Figure 4 同时指出一个真实边界——当输入本身已经非常干净、高输入 SI-SDR 时，微小固定量化底噪占比凸显，QAT 与浮点的微小差距会比极嘈杂环境下略明显）。
3. **整机毫瓦级能量与毫秒级时延闭环（原文 Table 1 & Table 3）**：
   - **总片上内存**：**$298.8\text{ kB}$**（仅占 GAP9 $1.5\text{ MB}$ L2 SRAM 的 $19.4\\%$，零片外内存访问）；
   - **端到端总延迟**：$10.0\text{ ms}$（非对称双窗算法延迟） $+ \, 5.54\text{ ms}$（GAP9 FFT + 推理 + IFFT 硬件耗时） $= \mathbf{15.54\text{ ms} < 20\text{ ms}}$；
   - **整机功耗拆解**：GAP9 持续流式推理功耗 **$71.64\text{ mW}$**，加上外围常驻电路 **$10.26\text{ mW}$**（nRF5340 BLE 芯片 $6.75\text{ mW}$ + 麦克风阵列 $2.02\text{ mW}$ + 耳道受话器 $20\text{ dB}$ 增益放音 $1.49\text{ mW}$），整机全速工作总功耗仅约 **$81.9\text{ mW}$**，在 28 名受试者的真实室内外盲测中主观音质显著优于原始音频与 TinyDenoiser。

---

## 20.5 Acoustic Swarms：厘米级微型机器人自部署分布式声学阵列

前面讨论的助听器与双耳头部都受制于一道物理天花板：**固定小孔径限制了空间分辨力**。根据阵列信号处理原理，要在混响严重的会议室或客厅里不仅分辨声源方向角，还要直接解算出**未知数量的多个同时说话人的二维绝对位置坐标 $(x, y)$** 并把每人的声音彻底剥离，需要几十厘米到一米以上的**大孔径分布式麦克风阵列**。一个直径仅 $10\text{ cm}$ 的集中式桌面圆麦（如智能音箱），在 5 人同时说话的混响房间里连“数清有几个人在说话”的召回率都会跌到 $54\\%$。

**Acoustic Swarms**（Itani et al., UW, *Nature Communications* 2023, 核对本地原文 `papers/acoustic-swarms/paper.md`）把被动麦克风变成了**主动具身群体**：无需天花板摄像头、无需投影仪或特殊桌面改造，让 $7$ 台边长仅 $3\text{ cm}$ 的微型轮式机器人从充电基站自主散开铺满整张桌面，靠互相鸣叫声学 Chirp 完成亚厘米级群体自定位，动态张开一张大孔径智能声学网！

### 20.5.1 3 厘米级硬件、无丢包蓝牙回传与低能耗自主散开/归巢

核对原文 *Robot hardware* 与 *Swarm dispersal* 章节：
- **微型硬件与能量预算**：每台机器人尺寸仅为 **$3.0 \times 2.6 \times 3.0\text{ cm}$**，搭载 Nordic nRF52840 BLE 微控制器、$2$ 颗 TDK PDM 麦克风、$1$ 颗微型扬声器、六轴陀螺仪+加速度计、两对朝向桌面的光电断路器（检测桌面悬崖边缘与基站轨道黑标点）以及 $3.7\text{ V}, 100\text{ mAh}$ 锂电池（底部引出两颗铝球接触基站 $6\text{ V}$ 导电槽充电，$2.5\text{ h}$ 充满）。
- **突破 $2\text{ Mbps}$ BLE 带宽墙**：$7$ 台机器人双麦以 $48\text{ kHz}$、$16\text{-bit}$ 同步录音，若传未压缩裸流总码率高达 $7 \times 2 \times 48000 \times 16 \approx 10.75\text{ Mbps}$，远超蓝牙低功耗物理上限（$2\text{ Mbps}$）；每台机器人在端侧 MCU 实时运行 **Opus 编解码器压缩至 $32\text{ kbps}$**，实现 $7$ 机并发零明显丢包无线流式回传。
- **无视觉散开与防坠落**：机器人先在基站蜿蜒轨道内通过轻微前后碰撞排清出站次序，随后留 $1$ 台在基站充当声学灯塔，其余机器人按等分角度向外直线散开（运动中每 $200\text{ ms}$ 发声学 Chirp 校正 IMU 航向漂移），利用光电断路器在高达 $18\text{ cm/s}$ 车速下刹停避开桌沿悬崖、用 IMU 碰撞检测避开桌面水杯杂物，最终铺满不同形状桌面最大可用孔径的 **$> 75\\%$**，整个散开过程平均仅消耗 **$22.3\text{ J}$（占电池总电量的 $1.7\\%$）**；任务结束或低电量时依靠 $5\text{ Hz}$ 基站声学信标与直线运动航向自标定机动自主排队归巢充电。

### 20.5.2 16 微秒无线同步与亚厘米级声学群体自定位

散开停稳后，阵列波束成形的前提是知道每台机器人在基站坐标系下的精确二维位置 $(x_m, y_m)$。Acoustic Swarms 设计了两步抗多径测距定位流水线（原文 *Acoustic swarm localization*）：
1. **$\le 16\text{ }\mu\text{s}$ 全局无线时钟同步与双麦抗多径 1D 测距**：通过无线时钟同步协议将所有机器人间的时钟偏差死死压在 $62.5\text{ kHz}$ 采样率的 **$1$ 个采样点（$16\text{ }\mu\text{s} \approx 5.5\text{ mm}$ 声程）以内**；发射机器人广播 $62.5\text{ kHz}$ 声学线性调频 Chirp，接收机器人融合自身板上两颗麦克风的直达波峰值解算飞行时间 $d _ {ij} = c_s \Delta t _ {ij}$。
2. **基站移动虚拟锚点破除旋转/翻转歧义**：若只测外部机器人两两之间的相对距离矩阵，重建出的二维坐标图可以绕质心任意整体旋转或镜像翻转！为此，留守基站的 $1$ 号机器人沿基站已知几何形状的轨道依次驶过所有黑色标定点并逐点鸣叫 Chirp，相当于在已知刚体坐标上生成一串**虚拟声学锚点**，随后外部机器人再轮流鸣叫互测全连接距离图并做鲁棒异常值剔除——即使桌面上摆满阻挡部分直达视线的杂物，群体二维自定位**中位误差仅 $0.37 \sim 0.38\text{ cm}$，含杂物遮挡的 90 分位误差仅 $1.3\text{ cm}$**！

### 20.5.3 “通过分离做定位，再通过定位消串音”的双向闭环架构

拿到所有机器人的厘米级坐标后，如何在强混响房间里**不预设说话人数 $S$**，同时定位并分离房间里任意 $2 \sim 5$ 个并发说话人？原文（*Speech separation and 2D localization*，Figure 5 & Figure 6）构建了一个双向互馈闭环：

```
7 台机器人分布式音频流 + 自定位坐标 (中位误差 0.38 cm)
   │
   ▼ [第 1 步：SRP-PHAT 物理粗剪枝]
剔除三维空间低声能区，将候选搜索体素压缩 446× (2人) ~ 208× (5人)
   │
   ▼ [第 2 步：以分离促定位 (2D Localization via Separation)]
按候选网格点的理论 TDoA 时移对齐各通道 ──► 由粗到细 U-Net + Transformer 分离网
(仅当候选点真有说话人时各麦波形同相输出高幅语音；聚类剔除混响镜像“幽灵说话人” → 确定人数 S 与坐标)
   │
   ▼ [第 3 步：以定位促分离 (Separation via 2D Localization)]
将 M 路音频分别对齐到 S 个检出位置 (S × M 路) ──► 瓶颈层交替执行：
   • 说话人内时序 Conformer 自注意力 (Intra-speaker)
   • 跨说话人通道 Transformer 自注意力 (Inter-speaker Attention, 主动对消混响串音!)
   ──► 输出 S 路高纯净独立语音流
```

注意训练中专门针对群体自定位残余误差做了一项关键鲁棒增强：训练分离网络时对各麦克风通道施加**最多 $\pm 4$ 个采样点（对应机器人间最大 $2.8\text{ cm}$ 位置误差）的随机时间抖动**，使网络对现实中 $1\text{ cm}$ 级的定位微差完全免疫。

核对原文实测性能（Figure 6）：
- 在**未知人数、2 至 5 人同时开口说话**的混响测试中，说话人计数精确率（Precision）与召回率（Recall）**双双超过 $89\\%$**（同等麦数的 $10\text{ cm}$ 集中式圆阵跌至 $71\\% / 54\\%$）；
- 房间内并发说话人的二维空间定位**中位误差仅 $9 \sim 10\text{ cm}$**（90 分位 $32 \sim 36\text{ cm}$；即便人为给机器人注入 $4\text{ cm}$ 极端自身位置误差，说话人定位中位误差仍保持在 $25.8\text{ cm}$）；
- 凭借跨说话人注意力对串音的精准抵消，在最难的 **5 人并发混响**场景下，语音分离 **$\text{SI-SDRi}$ 比传统时频神谕上界（Oracle Ideal Ratio Mask, IRM）还要高出 $+4.8\text{ dB}$**，全面超越单通道/传统多通道基线 Conv-TasNet 与 SepFormer。

---

## 20.6 具身听觉智能五大代表架构对照总结

| 系统 / 模型 | 核心任务定位 | 输入输出与关键时延/码率 | 核心创新机制 | 实测指标与部署边界 |
|-----------|------------|----------------------|------------|------------------|
| **Whisper** | 开放环境多语言语音转写与指令理解 | $16\text{ kHz} \to 80/128$-bin Log-Mel $\to$ 文本 Token（秒级块） | $68$ 万小时弱监督多任务 Encoder-Decoder Transformer | 抗稳态背景噪极强；多人同音强重叠（鸡尾酒会）时需前置分离前端 |
| **SoundStream / AudioLM** | 超低码率神经编解码与连续音频生成 | $24\text{ kHz}$ 波形 $\leftrightarrow$ 多层 RVQ 离散 Token（$3\text{--}18\text{ kbps}$） | **残差向量量化（RVQ）+ Quantizer Dropout**；语义与声学双层 Token 解耦 | $3\text{ kbps}$ 音质超 $12\text{ kbps}$ Opus；多层自回归生成延迟偏高 |
| **Proactive Hearing** | 第一视角穿戴主动提取多方对话伙伴 | 双耳流 $\to$ **快流 $\tau = 12.5\text{ ms}$（耗时 $8.9\text{ ms}$）** + 慢流 $T = 1\text{ s}$ | **佩戴者自语音波束锚定 + 话轮转换慢注意力与快 LSTM 解耦** | 动态对话伙伴识别准确率 $80\\%\text{--}92\\%$，提升 $7.22\text{--}11.95\text{ dB}$；要求用户主动开口参与交谈 |
| **NeuralAids** | 耳后纽扣电池级全片上流式语音降噪 | $16\text{ kHz}$，$L_C=6\text{ ms}$ 块，**算法延迟 $10\text{ ms}$，硬件推理 $5.54\text{ ms}$** | **GAP9 NE16 软硬协同：非对称双窗丢弃回看延迟 + 首尾 BF16/主干 INT8 LSQ-QAT** | 内存仅 **$298.8\text{ kB}$**，AI 功耗 **$71.64\text{ mW}$**，$\text{SI-SDRi}$ 达 **$8.19\text{ dB}$**（全 INT8 PTQ 为 $-1.70\text{ dB}$） |
| **Acoustic Swarms** | 微型机器人群体自散开分布式定位分离 | $7$ 台 $3\text{ cm}$ 机器人，$32\text{ kbps}$ Opus BLE 回传，$\le 16\text{ }\mu\text{s}$ 同步 | **基站虚拟锚点声学 Chirp 自定位 + SRP-PHAT 剪枝 + 跨说话人注意力消串音** | 机器人自定位中位误差 **$0.38\text{ cm}$**；5 人并发计数 $>89\\%$，定位 $9\text{--}10\text{ cm}$，超 Oracle IRM $+4.8\text{ dB}$ |

至此，我们已经走完了从视觉语言基座、动作生成策略、世界模型、强化学习与仿真迁移，到三维神经场、触觉、射频与听觉的全套具身技术模块。进入最后两章 Part 6，我们将横切审视喂养这一切具身基座模型的**大规模真实与仿真数据集全景及评测协议陷阱（[Ch21](ch21-datasets.md)）**，并手把手走通**从 MuJoCo 仿真闭环搭建、轨迹采集格式到开源 VLA 微调排错的完整工程实战（[Ch22](ch22-task-guide.md)）**。

---

> 前置章节：[Ch19: 射频感知——RF-Pose / milliMap / PanoRadar / RF-SLAM / mmCLIP](ch19-rf-perception.md)
> 后续章节：[Ch21: 数据集全景——Open X-Embodiment / DROID / BridgeData V2 / LIBERO](ch21-datasets.md)
> [返回目录](README.md)

<!-- papers: whisper, audiolm, soundstream, encodec, proactive-hearing, neuralaids, acoustic-swarms, conv-tasnet, dprnn, conformer, musiclm, audiopalm, seamless-m4t, meta-stylespeech, stable-audio, uss-weakly-labelled, wave-former -->
