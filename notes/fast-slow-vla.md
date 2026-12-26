---
title: "Asynchronous Fast-Slow Vision-Language-Action Policies for Whole-Body Robotic Manipulation"
slug: fast-slow-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2512.20188"
venue: arXiv
year: 2025
era: frontier
num: 174
generated_at: 2026-07-14
---

# DuoCore-FS：面向全身移动操作的异步快慢双系统 VLA 与跨时间尺度协同训练

## 一句话总结（TL;DR）

针对现有双系统 VLA 在高自由度全身机器人上“名义分快慢、实际推理同步死等”导致的控制频率塌缩，星尘智能（Astribot）团队（Zou 等人，arXiv:2512.20188，2025 年 12 月）提出真正异步并行的全身快慢双核架构 DuoCore-FS：

1. **1–3 Hz 慢语义核 + 隐表征桥接缓冲区 + 25–30 Hz 快全身扩散核**：慢通路由 3B 参数 VLM（基于 PaliGemma / $\pi_0\text{-FAST}$ 主干）配合专属**全身 RVQ-VAE 动作分词器**执行语义指令推理与粗粒度全身运动编码，非阻塞写入**隐表征缓冲区（Latent Representation Buffer）**；快通路无需等待慢通路刷新，直接以 **$25\text{–}30\text{ Hz}$** 高频读取最新缓存隐表征、实时多视角图像与 **25-DoF** 全身本体状态，通过扩散策略网络连续输出平滑全身动作块。
2. **跨时间尺度端到端协同训练（Cross-Timescale Co-Training）实测大幅提速提准**：训练期在快慢观测间随机注入异步时间差并允许梯度跨缓冲区端到端回传；在单张 RTX 4090 驱动的 Astribot S1 长程爆米花售卖台真机基准（1,780 条轨迹 / 10.22 小时）上，动作块生成频率达 **$32.3\text{ Hz}$（较同步 [$\pi_0$](/papers/pi0/) 的 $12.5\text{ Hz}$ 提速 $2.58\times$）**，域内总成功率达 **$90.0\%$**（vs $\pi_0$ $85.0\%$），**分布外（OOD）泛化成功率从 $\pi_0$ 的 $10.0\%$ 跃升至 $50.0\%$（$5\times$）**，稀有语言指令跟随成功率从 $14.3\%$ 提升至 **$42.9\%$（$3\times$）**。

---

## 场景与核心痛点

当视觉-语言-动作模型从固定桌面 7-DoF 单臂走向类似 **Astribot S1**（集成移动底盘/躯干腰部俯仰旋转、双 7-DoF 机械臂、夹爪与主动头部云台共 **25 个自由度**）的全身移动操作平台时，传统同步架构撞上三道系统级瓶颈：

1. **“伪双系统”同步锁步阻塞（Synchronous Lockstep Bottleneck）**：以 [$\pi_0$](/papers/pi0/) 为代表的 VLM + Action Expert 架构虽然在参数上划分了 3B VLM 与 300M 动作专家，但在线推理依然是**串行锁步**的——动作专家每次生成新动作块前，都必须原地死等 3B VLM 完成多路高清图像编码与前缀自注意力计算（单张消费级 RTX 4090 上把动作块刷新频率压低到约 $12.5\text{ Hz}$；一旦让 VLM 先自回归吐出思维链或离散动作词元，频率更会暴跌至 $1\text{–}3\text{ Hz}$）。
2. **全身 25-DoF 强耦合动力学与运动视角对高频闭环的刚性依赖**：全身操作中腰部弯折与头部云台旋转会让第一人称主相机视野发生大幅动态摇摆，且双臂递接、持勺深入爆米花机舀取并倾倒进纸杯等接触过程对惯性扰动极为敏感。若底层策略的闭环视觉-本体反馈率只有 $1\text{–}10\text{ Hz}$，机械臂在两次感知更新之间“盲走”上百毫秒，极易发生机身晃动顿挫、纸杯碰倒或颗粒物大量撒漏。
3. **FAST 等频域 BPE 分词器在 25-DoF 全身空间中的词元膨胀崩溃**：[$\pi_0\text{-FAST}$](/papers/pi0-fast/) 采用离散余弦变换（DCT）加字节对编码（BPE）压缩单臂轨迹；但扩展到 25-DoF 全身长时域轨迹后，多关节异构通道产生极长的变长 BPE 词元序列，不仅把自回归解码拖慢到无法闭环，单个 BPE Token 解码移位还会破坏整段 25 维矩阵的维度对齐，导致真机失稳。

---

## 方法拆解

DuoCore-FS 在运行期将快慢两条通路彻底拆入两个异步并发速率域，而在训练期通过**可微隐表征桥接缓冲区**与**跨时间尺度采样**保持端到端梯度合一：

```text
【慢速语义推理通路 (Slow Pathway, 1–3 Hz 异步后台线程)】
  滞后多视角图像 o_{t-δ} + 自然语言指令 l
        │
        ▼  [3B PaliGemma / π0-FAST 级 VLM 主干]
  自回归解码高层语义推理词元 + 全身 RVQ-VAE 离散动作码本词元 (位置 / 旋转 / 夹爪多流残差量化)
  同时抽取富含任务语义与粗动作意图的中间层隐状态张量 Z_slow(t-δ) ∈ R^{N_b × d}
        │
        ▼  (无锁原子覆写 Non-blocking Write, 慢线程算完一帧即刷新缓存，绝不阻塞快线程)
 ╔══════════════════════════════════════════════════════════════════════════════╗
 ║  隐表征桥接缓冲区 (Latent Representation Buffer / Bridge Buffer: 存最新 Z_slow) ║
 ╚══════════════════════════════════════╤═══════════════════════════════════════╝
                                        │ (无锁零等待读取 Non-blocking Read, 单帧慢表征可被快核连续复用 10–25 次!)
                                        ▼
【快速全身控制通路 (Fast Pathway, 25–30 Hz 实时前台线程，RTX 4090 实测 32.3 Hz)】
  当前时刻最新多视角图像 o_t + 实时 25-DoF 本体关节状态 q_t ∈ R^{25} + 缓存隐表征 Z_slow(t-δ)
        │
        ▼  [轻量 Transformer 扩散动作专家 (Diffusion / Flow Action Expert)]
  交叉注意力融合陈旧高层语义 Z_slow(t-δ) 与新鲜局部几何反馈 (o_t, q_t) ──► 多步去噪生成连续全身动作块 Â_t ∈ R^{H × 25}
        ▲
【训练期跨时间尺度端到端协同 (Cross-Timescale Co-Training)】
  随机采样快慢时间差 δ ~ P_lag([0, Δ_max]) 模拟真实异步滞后，快通路损失梯度经 Z_slow(t-δ) 直接端到端反传回 3B VLM!
```

### 1. 分流残差矢量量化全身动作分词器（Whole-Body RVQ-VAE Tokenizer）

为了让 3B 慢通路 VLM 既能通过自回归离散预测学透全身运动意图、又不被超长 BPE 序列拖垮解码耗时，DuoCore-FS 专门设计了面向 25-DoF 全身构型的 **RVQ-VAE（Residual Vector-Quantized VAE）分词器**：
- **运动学语义分流码本（Stream-Specific Parallel Codebooks）**：将全身轨迹块 $\mathbf{A} \in \mathbb{R}^{H \times 25}$ 按物理几何属性拆分为位置平移（Position）、姿态旋转（Rotation）与夹爪/躯干辅助自由度等独立子流，经时序卷积/注意力编码器下采样为固定长度的紧凑潜向量序列；
- **$D$ 级残差矢量量化（RVQ）**：对每个潜向量 $\mathbf{e} \in \mathbb{R}^{d_c}$ 依次通过 $D$ 级码本 $\lbrace \mathcal{C} ^ {(m)} \rbrace _ {m=1}^{D}$ 逐级逼近残差：

$$k _ {m} = \arg\min _ {k \in \lbrace 1, \dots, K \rbrace} \big\Vert \mathbf{r} ^ {(m-1)} - \mathbf{c} _ {k}^{(m)} \big\Vert _ {2}, \qquad \mathbf{r} ^ {(m)} = \mathbf{r} ^ {(m-1)} - \mathbf{c} _ {k_m}^{(m)}, \qquad \hat{\mathbf{e}} = \sum _ {m=1}^{D} \mathbf{c} _ {k_m}^{(m)}$$

其中初始残差 $\mathbf{r} ^ {(0)} = \mathbf{e}$。RVQ 带来了两大直接工程收益：① **词元序列定长且极短**，彻底根除了 FAST 分词器在 25-DoF 下序列长度抖动与语法错位崩溃问题，稳定保证慢系统维持 $1\text{–}3\text{ Hz}$ 刷新；② 迫使慢系统 VLM 在预测这些粗到细的 RVQ 词元时，把“下一步该伸左臂拿纸杯还是弯腰让右臂舀爆米花”的全身协同规划压进中间层隐表征 $\mathbf{Z} _ {\text{slow}}$ 中，供快系统直接消费。

### 2. 跨时间尺度采样与端到端联合训练（Cross-Timescale Co-Training）

为什么不能先按常规同步方式（快慢模块看同一帧 $\mathbf{o} _ t$）训练，部署时再直接改成异步缓存？因为同步训练出的快动作专家会产生严重的**“语义偷懒依赖”**——既然 $\mathbf{Z} _ {\text{slow}}(t)$ 包含当前毫秒级精确视觉几何，快专家就会忽略自身实时输入的 $(\mathbf{o} _ t, \mathbf{q} _ t)$；一旦上线异步运行，$\mathbf{Z} _ {\text{slow}}(t - \delta)$ 滞后了 $300\text{–}800\text{ ms}$，快专家仍照搬过时的空间偏移量，立刻抓空。

DuoCore-FS 在训练期直接显式模拟真实异步时差：对快系统的任意目标时刻 $t$，按真实部署延迟分布 $\mathcal{P} _ {\text{lag}}$ 随机采样慢系统滞后偏移量 $\delta \in [0, \Delta _ {\max}]$，将历史帧 $\mathbf{o} _ {t - \delta}$ 与指令 $\ell$ 送入慢系统提取桥接隐表征 $\mathbf{Z} _ {\text{slow}}(t - \delta) = \Phi _ {\text{slow}}(\mathbf{o} _ {t - \delta}, \ell)$，而将当前时刻新鲜观测 $(\mathbf{o} _ t, \mathbf{q} _ t)$ 送入快系统扩散 Transformer $\mathbf{v} _ {\psi}$，端到端联合最小化双核复合目标：

$$\mathcal{L} _ {\text{total}}(\theta, \psi) = \mathcal{L} _ {\text{CE}}\big(\Phi _ {\text{slow}}(\mathbf{o} _ {t-\delta}, \ell; \theta), \, \mathbf{y} _ {t-\delta}^{\text{reason+RVQ}}\big) + \lambda _ {\text{fast}} \, \mathbb{E} _ {\tau, \boldsymbol{\epsilon}, \delta} \Big\Vert \mathbf{v} _ {\psi}\big(\mathbf{A} _ {t}^{\tau}, \tau \mid \mathbf{o} _ {t}, \mathbf{q} _ {t}, \mathbf{Z} _ {\text{slow}}(t - \delta)\big) - \mathbf{u} _ {t}^{\text{target}} \Big\Vert _ {2}^{2}$$

式中各项物理职责极度清晰：
- 第一项 $\mathcal{L} _ {\text{CE}}$ 为慢系统 3B VLM 在时刻 $t - \delta$ 对高层子任务推理词元及 RVQ 全身动作词元的交叉熵监督；
- 第二项为快系统连续动作专家在噪声时间步 $\tau \in [0, 1]$ 对 $H$ 步 25-DoF 全身真值轨迹块 $\mathbf{A} _ t \in \mathbb{R}^{H \times 25}$ 的扩散/流速度场回归损失（目标向量 $\mathbf{u} _ t^{\text{target}}$）；
- 由于 $\mathbf{Z} _ {\text{slow}}(t - \delta)$ 保持全链路可微，快系统的连续控制误差梯度直接穿过时间差 $\delta$ 回传至 3B VLM，**自动逼出快慢职责解耦**：慢系统学会在 $\mathbf{Z} _ {\text{slow}}$ 中只编码在 $0.5\text{–}1.0\text{ s}$ 窗口内缓慢变化的**阶段语义与目标归属**，而快系统学会完全依靠新鲜的 $(\mathbf{o} _ t, \mathbf{q} _ t)$ 完成高频末端视觉伺服与全身平衡补偿！

### 3. 最小数值手算算例：单卡 RTX 4090 上 $12.5\text{ Hz} \to 32.3\text{ Hz}$ 异步流水与陈旧度账本

结合原文在单张 NVIDIA RTX 4090 上的实测频率做一组不跳步时序核算：
1. **同步锁步基线的频率天花板**：在同步 [$\pi_0$](/papers/pi0/) 架构下，每生成一轮全身动作块都必须串行跑完 3B VLM 多图前缀编码与动作专家去噪，单轮总耗时约为 $T _ {\text{sync}} = \frac{1000\text{ ms}}{12.5\text{ Hz}} = \mathbf{80.0\text{ ms}}$（控制刷新率被锁死在 **$12.5\text{ Hz}$**）；若再让 3B VLM 同步自回归解码一串推理与 RVQ 词元（设单轮慢推理解码耗时 $T _ {\text{slow}} = 500\text{ ms}$，即 $2.0\text{ Hz}$），串行总周期将恶化至 $500 + 31 = 531\text{ ms}$（频率塌缩至 **$1.88\text{ Hz}$**，全身控制彻底失稳）。
2. **DuoCore-FS 异步双线程并发节奏**：快通路（轻量视觉特征 + 25-DoF 本体 + 扩散专家）单轮动作块生成耗时仅需：

$$T _ {\text{fast}} = \frac{1000\text{ ms}}{32.3\text{ Hz}} \approx \mathbf{30.96\text{ ms}}$$

当后台慢线程花费 $T _ {\text{slow}} = 500\text{ ms}$ 基于 $t = 0\text{ ms}$ 抓取的画面计算新一帧语义表征 $\mathbf{Z} _ {\text{slow}} ^ {(1)}$ 时，前台快线程零毫秒停顿地基于缓冲区内已有的旧表征 $\mathbf{Z} _ {\text{slow}} ^ {(0)}$（采自 $t = -500\text{ ms}$）连续跑完了 $\lfloor 500 / 30.96 \rfloor = \mathbf{16}$ 轮完整的全身闭环控制更新！
3. **桥接缓冲区的真实语义年龄（Staleness Window）核算**：注意 $\mathbf{Z} _ {\text{slow}} ^ {(0)}$ 从 $t = -500\text{ ms}$ 拍图，到 $t = 0\text{ ms}$ 写入缓冲区，再被快线程一路复用到 $t = 495.4\text{ ms}$（第 16 轮快推理）才被 $\mathbf{Z} _ {\text{slow}} ^ {(1)}$ 替换——这意味着快线程读到的慢语义表征相对于当前物理世界的**真实观测滞后年龄 $\delta _ {\text{real}}$ 跨越了 $[500\text{ ms}, \, 995.4\text{ ms}]$ 区间**（平均滞后约 $748\text{ ms}$），而局部视觉与 25-DoF 关节反馈的滞后始终保持在 **$31\text{ ms}$** 以内！这组算术清晰揭示了：为什么训练期必须在 $\delta \in [0, 1\text{ s}]$ 范围做跨时间尺度随机延迟采样——否则模型上线面对近 $0.75\text{ s}$ 的语义年龄落差必然出现严重相位失配。

---

## 关键实验与消融

全部真机评估在 **Astribot S1**（25-DoF 移动双臂全身平台）商业级**长程爆米花售卖台（Popcorn Kiosk）**场景上展开。团队采集了 **1,780 条全身遥操作轨迹（总时长 $10.22$ 小时）**，涵盖取纸杯、转身握勺、伸入爆米花箱舀取、倾倒装杯、放回桌面以及按语音指令顺手关柜门等多个长程子阶段，并在**单张 NVIDIA RTX 4090** 上实测域内（In-Domain）、分布外位置/物体泛化（OOD）、人为突发干扰恢复（Anomaly Recovery）与语言指令跟随四维表现。

### Astribot S1 全身真机综合性能与消融对照（原文 Table 1–3）

| 策略架构 | 动作块推理频率 (RTX 4090) | 域内长程总成功率 (In-Domain) | 分布外泛化总成功率 (OOD) | 异常干扰恢复率 (Anomaly) | 语言指令跟随率 (关柜门子任务) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Slow-Only VLM Policy**（仅慢通路） | $1\text{–}3\text{ Hz}$ | $55.0\%$ | — | — | — |
| **[$\pi_0$](/papers/pi0/)（同步双模块基线）** | $12.5\text{ Hz}$ | $85.0\%$（$17/20$） | $10.0\%$ | $91.7\%$ | $14.3\%$ |
| **DuoCore-FS（异步快慢双核 · 本文）** | **$32.3\text{ Hz}$（$2.58\times$）** | **$90.0\%$（$18/20$）** | **$50.0\%$（$5.0\times$）** | **$95.8\%$** | **$42.9\%$（$3.0\times$）** |

**实验核心发现**：
1. **高频闭环决定全身动作物理下限**：仅靠慢通路 VLM 控制（`Slow-Only`）在域内长程舀爆米花任务上成功率暴跌至 **$55.0\%$**，低频指令更新引发机身晃动与舀勺倾洒；而 DuoCore-FS 将控制频率拉升至 **$32.3\text{ Hz}$**（比同步 $\pi_0$ 快 $2.58$ 倍），同时将域内长程全流程通关率推至 **$90.0\%$**（20 次连续真机长程测试成功 18 次），面对中途人为挪杯或打断的异常恢复率达 **$95.8\%$**。
2. **显式慢语义推理撑起 $5$ 倍 OOD 泛化与 $3$ 倍指令区分度**：同步 $\pi_0$ 直接将图像特征喂给流匹配头而不输出中间推理词元，遇到未见桌面摆放位置（OOD）时成功率跌至 **$10.0\%$**，在训练集中占比很小的“关柜门”语言分支任务上更是因模仿高频默认轨迹而仅有 **$14.3\%$** 成功率；DuoCore-FS 凭借后台慢通路自回归生成显式语义推理与 RVQ 动作词元，在不牺牲一毫秒前台控制频率的前提下，将 OOD 总成功率拉高至 **$50.0\%$**、语言指令跟随率提升至 **$42.9\%$**。
3. **全身分词器消融验证**：原文同时对比了将慢通路的 **RVQ-VAE** 替换为 [$\pi_0\text{-FAST}$](/papers/pi0-fast/) 的 DCT+BPE 分词器——在 25-DoF 全身设置下，FAST 产出的冗长词元串严重拖垮慢通路刷新周期并导致解码失稳失败，印证了定长分流 RVQ 码本在全身控制中的不可替代性。

---

## 失效边界与工程代价

1. **长尾语言指令受制于演示数据分布失衡（$42.9\%$ 仍未过半）**：尽管语言跟随成功率较 $\pi_0$ 翻了三倍，但在“关柜门”这类训练集中样本占比极低的稀有指令分支上，快系统扩散专家仍会在超过一半的测试中被占绝大多数的“舀爆米花默认轨迹先验”带偏，暴露出端到端模仿学习在长尾条件分支上的固有惯性。
2. **慢系统语义滞后窗口内的“高速执行错误意图”风险**：由于慢系统每 $0.3\text{–}1.0\text{ s}$ 才刷新一次桥接缓冲区，若慢系统在某一帧把目标认错，或者人类操作员在操作中途紧急喊停/临时改口，前台 $32.3\text{ Hz}$ 快系统在缓冲区尚未覆写前的 $10\text{–}30$ 个控制步内仍会极其丝滑、坚定地沿着旧语义意图继续挥臂运动，现场落地必须外挂独立的底层碰撞力矩与语音急停硬件安全链。
3. **单卡多线程 GPU 资源争抢与系统工程复杂度**：在同一张 RTX 4090 上同时跑 3B VLM 自回归解码线程与 $32.3\text{ Hz}$ 扩散去噪线程，必须精细隔离 CUDA Stream 优先级、无锁缓冲区读写与多相机硬件时间戳对齐，否则慢线程 Prefill 峰值会抢占快线程算力引起控制周期抖动；此外 RVQ-VAE 还引入了独立的前置分词器训练与码本维护成本。
4. **评测场景聚焦于单一爆米花售卖台**：$1,780$ 条轨迹集中在固定商业售卖亭的数类关联子任务上，跨开放家庭房间移动导航与非结构化百种异形物体的泛化边界仍有待更大规模多场景数据检验。

---

## 技术谱系与导读关联

- **教程主线锚点**：横跨 [Ch05: 分层模块化 vs 端到端两大范式](../guide/ch05-two-paradigms.md)（快慢双系统如何在异步解耦与端到端联训之间取长补短）、[Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md) 及 [Ch17: Sim-to-Real 与真机全身部署](../guide/ch17-sim-to-real.md)。
- **关联论文横向坐标**：
  - **[$\pi_0$](/papers/pi0/) & [$\pi_0\text{-FAST}$](/papers/pi0-fast/)**：DuoCore-FS 的直接基座前身；DuoCore-FS 用 **定长全身 RVQ-VAE** 取代了高维失稳的 FAST 分词，并用 **桥接缓冲区 + 跨时间尺度联训** 打破了 $\pi_0$ 的同步频率枷锁；
  - **[SmolVLA](/papers/smolvla/)**：同样采用异步推理隐藏大模型延迟，但 SmolVLA 是“单一 450M 策略客户端-服务器队列重叠流水线”，而 DuoCore-FS 是“3B 慢语义核 + 高频快扩散核通过隐表征缓冲区跨速率端到端联训”；
  - **[AC²-VLA](/papers/ac2-vla/)**：从单个模型内部按动作阶段跳层/删词元省 FLOPs，与 DuoCore-FS 的双核拆频互补；
  - **[VQ-BeT](/papers/vq-bet/) & [Green-VLA](/papers/green-vla/)**：前者开创了用残差矢量量化（RVQ）表达多模态连续动作的先河，后者则从五阶段课程与强化学习对齐切入人形/全身控制。

---

## 原文信息

```bibtex
@article{zou2025duocorefs,
  title   = {Asynchronous Fast-Slow Vision-Language-Action Policies for Whole-Body Robotic Manipulation},
  author  = {Zou, Teqiang and Zeng, Hongliang and Nong, Yuxuan and Li, Yifan and Liu, Kehui and Yang, Haotian and Ling, Xinyang and Li, Xin and Ma, Lianyang},
  journal = {arXiv preprint arXiv:2512.20188},
  year    = {2025},
  url     = {https://arxiv.org/abs/2512.20188}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2512.20188](https://arxiv.org/abs/2512.20188)
- **PDF 链接**：[https://arxiv.org/pdf/2512.20188](https://arxiv.org/pdf/2512.20188)
