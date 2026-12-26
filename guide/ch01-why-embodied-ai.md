# Ch01: 为什么需要具身智能——从离身大模型到物理闭环系统

> Part 1: 导读总纲与数学底盘
> 后续章节：[Ch02: 阅读路线图——按技术问题定制的三条选读路径](ch02-reading-paths.md)

---

## 1. 屏幕里的 AI 跨进物理世界时撞上了什么墙？

给多模态大模型看一张厨房台面的照片，输入指令“把左边那只装了半杯热水的瓷杯端到水槽边”，它可以在 1 秒内列出完整步骤：靠近水杯、对准杯柄、闭合夹爪、平稳平移、缓慢放下。但把同一个模型直接接到一台 7 自由度机械臂上时，系统往往在第一秒就失败——要么夹爪悬停在杯口上方 3 厘米抓空，要么侧向擦碰杯壁把热水撞翻，要么在握住杯柄后因手腕力矩突变触发急停。

问题不在于语言模型“听不懂人话”，而在于**离身智能（Disembodied AI，运行在纯数字符号或静态图像上的开环推理）**与**具身智能（Embodied AI，通过物理本体在真实动力学环境中执行感知-动作闭环控制的系统）**面对的是两套截然不同的数学与物理约束。

把这两套系统的底层差异拆开，具身智能必须正面解决以下四道可量化的物理硬约束。

---

## 2. 离身 AI vs 具身 AI：四道可量化的系统约束

| 维度 | 离身大模型（LLM / 静态 CV） | 具身机器人系统（Embodied AI） | 典型工程后果 |
|------|---------------------------|------------------------------|-------------|
| **状态可观测性** | 上下文完整可见（$\mathcal{O} = \mathcal{S}$） | 部分可观测 POMDP（$\mathcal{O} \neq \mathcal{S}$） | 机械手靠近目标时严重自遮挡；质量、重心、摩擦系数不可直接读出 |
| **环境动力学** | 静态数据集，无物理反作用 | 非平稳接触动力学，状态不可逆 | 差 $3\text{ mm}$ 下压即可在硬桌面产生逾 $10\text{ N}$ 冲击力，无法 `Ctrl+Z` 回滚 |
| **时间与频率** | 离线批处理或秒级交互即可 | 推理 $3\text{--}10\text{ Hz}$ vs 控制 $10\text{--}500\text{ Hz}$ | 百毫秒推理延迟期间机械臂已盲走数厘米，造成超调、震颤或碰撞 |
| **误差传播律** | 样本独立同分布（i.i.d.），单步误差独立 | 动作改变下一状态，复合误差 $\mathcal{O}(H^2\epsilon)$ | 单步 $1\%$ 微小偏差在 200 步闭环中滚雪球滑出训练分布 |

### 2.1 部分可观测马尔可夫决策过程（POMDP，$\mathcal{O} \neq \mathcal{S}$）

在棋类或纯文本推理中，模型拿到的 token 序列就是系统的完整真实状态 $s_t \in \mathcal{S}$。而在真实桌面操作中，物理世界的完整状态 $s_t$ 包括：所有物体的精确三维几何与 6D 位姿、杯内液体的晃动动量、桌面与物体之间的静摩擦系数 $\mu_s$、柔性电线或衣物的内部应力分布，以及机械臂传动机构的齿轮间隙。

传感器能采集到的只是局部带噪观测 $o_t \in \mathcal{O}$，例如一帧第三视角 RGB 图像 $I_t \in \mathbb{R}^{H \times W \times 3}$ 和关节编码器读数 $\mathbf{q}_t \in \mathbb{R}^d$。更棘手的是**动作诱发的感知退化**：当机械臂末端距目标物体还有 $30\text{ cm}$ 时，外部固定相机看得很清楚；当夹爪逼近到最需要毫米级精度的最后 $5\text{ cm}$ 时，机械手自身恰好挡住了目标物体。若不引入腕部相机（Wrist Camera）、三维点云、指尖力触觉或历史记忆信念估计 $b_t(s) = P(s_t = s \mid o_{1:t}, a_{1:t-1})$，单帧 2D 策略在接触前夕本质上是在“盲抓”。

### 2.2 非平稳接触动力学与不可逆物理代价

机械臂在自由空间（Free Space）挥动时，动力学由平滑的刚体拉格朗日方程主导，轨迹规划和跟踪都相对容易。真正的难点发生在**建立和维持物理接触（Contact-Rich Manipulation）**的瞬间——插拔连接器、拧瓶盖、用抹布擦白板、用铲子翻鸡蛋。

接触一旦发生，系统动力学在毫秒级发生非光滑跳变：夹爪与物体之间受库仑摩擦锥 $\lVert \mathbf{f}_t \rVert_2 \le \mu f_n$（切向摩擦力不超过摩擦系数乘以法向正压力）约束，稍越界就从静摩擦突变为滑动；刚体贴合时存在极高的接触刚度。用一组真实量级算一笔账：

- 设铝合金夹爪抓持硬质物体按压硬桌面，等效接触刚度约为 $k = 5000\text{ N/m}$（即每下压 $1\text{ mm}$ 产生 $5\text{ N}$ 反作用力）。
- 如果纯视觉策略的深度估计或动作离散化偏差了仅仅 $\Delta z = 3\text{ mm}$，且底层采用高刚度位置控制，法向接触力会瞬间飙升 $\Delta F = k \cdot \Delta z = 5000 \times 0.003 = 15\text{ N}$——足以压裂薄壁玻璃杯或触发协作机械臂的碰撞保护急停。

离身 LLM 答错一句话可以重新采样；物理世界没有撤回键，一次越界接触就会改变甚至损毁现场。

### 2.3 控制频率鸿沟：3–10 Hz 大模型推理 vs 10–500 Hz 实时伺服

机器人控制系统在时间轴上是严格分层的：

```text
高层语义规划 / 大参数量 VLM 自回归推理  :   1 –  10 Hz  (周期 100 – 1000 ms)
中层视觉运动策略 / 扩散或流匹配动作块   :  10 –  50 Hz  (周期  20 –  100 ms)
底层关节阻抗 / PID 力矩伺服控制环       : 200 – 1000 Hz (周期   1 –    5 ms)
```

把一个 70 亿参数（7B）的视觉-语言-动作模型（如 [OpenVLA](/papers/openvla/)）直接放进闭环：在单张 RTX 4090 上，模型每步自回归生成 7 个离散动作 token 耗时约 $\Delta t \approx 160\text{ ms}$（约 $6\text{ Hz}$）；若是 550 亿参数的 [RT-2](/papers/rt-2/)，云端 TPU 推理频率仅 $1\text{--}3\text{ Hz}$。

算一下这段推理延迟带来的空间盲区：假设机械臂末端正以常规作业速度 $v = 0.25\text{ m/s}$ 接近目标，在模型思考这 $\Delta t = 0.16\text{ s}$ 期间，末端已经沿旧指令惯性移动了：

$$\Delta d = v \cdot \Delta t = 0.25\text{ m/s} \times 0.16\text{ s} = 0.04\text{ m} = 4.0\text{ cm}$$

对于宽度仅 $8\text{ cm}$ 的平行夹爪和直径 $6\text{ cm}$ 的水杯，$4\text{ cm}$ 的感知滞后足以让实时纠偏彻底失效。如何跨越这道频率鸿沟——是通过**动作分块（Action Chunking，一次推理输出未来 50 步高频轨迹）**、**并行非自回归解码（如 [OpenVLA-OFT](/papers/openvla-oft/)）**，还是**快慢双系统异步解耦（如 [Fast-Slow VLA](/papers/fast-slow-vla/)）**——构成了 2023–2026 年具身架构演进的核心矛盾。

### 2.4 闭环分布偏移与复合误差雪崩 $\mathcal{O}(H^2 \epsilon)$

在图像分类中，第 1 张图猜错不会改变第 2 张图的像素分布。而在机器人控制中，当前时刻执行的动作 $a_t \sim \pi_\theta(\cdot \mid o_t)$ 直接通过环境动力学 $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ 决定下一时刻机器人看到什么。

假设我们用人类遥操作采集的专家轨迹训练一个行为克隆（Behavior Cloning, BC）策略 $\pi_\theta$，它在专家访问过的状态分布上单步预测失误率很低，仅为 $\epsilon$。但在真机闭环执行时，第 $t$ 步的微小偏差会把机械臂带到一个**人类专家从未走过的陌生状态**（因为专家从不犯错，训练集中没有“偏离轨道后如何拉回来”的样本）。一旦滑出训练分布流形，模型后续每步犯错的概率恶化为常数级 $\mathcal{O}(1)$。Ross 等人在 [DAgger](/papers/dagger/)（AISTATS 2011）中严格证明，在时程为 $H$ 步的任务上，纯离线模仿学习的期望累积步数损失上界按 $H^2$ 放大：

$$J(\pi_\theta) \le J(\pi^{\ast}) + H^2 \epsilon$$

代入具体数字看直觉：假设单步动作达标率高达 $99\%$（$\epsilon = 0.01$），在 $50\text{ Hz}$ 控制频率下执行一段仅 $4\text{ 秒}$ 的精细装配任务，总步数 $H = 50 \times 4 = 200$ 步。哪怕假设每步独立不恶化，全程零失误的概率也仅剩 $(1 - 0.01)^{200} \approx 13.4\%$；计入分布偏移后的雪崩效应，$H^2 \epsilon = 200^2 \times 0.01 = 400$，策略在后半程几乎必然失控。

---

## 3. 为什么具身智能在 2022–2026 年集中突破？

过去几十年里，自然语言/计算机视觉社区（擅长高层语义，不懂动力学接触）与经典机器人控制社区（精于运动学、刚体动力学与最优控制，但面对非结构化杂乱桌面缺乏开放语义理解）长期割裂。2022 年之后两条技术线得以合流，靠的是三块拼图同时跨过工程可用门槛。

### 3.1 互联网图文预训练表征成功迁移至机器人动作空间

2021 年 [CLIP](/papers/clip/) 用 4 亿图文对跑通双塔对比学习，把开放世界图像和自然语言拉进同一向量空间；2023 年 [LLaVA](/papers/llava/) 证明仅用简单线性/MLP 投影层就能把视觉编码器特征直接喂给大语言模型做多模态推理。

紧接着，机器人研究者找到了两条借力路径：
- **规划层借力**：[SayCan](/papers/saycan/)（2022）用语言模型给候选技能打语义有用分，乘以底层价值函数的物理可行分，首次在真实办公室厨房跑通长程自然语言指令；
- **策略层直通**：[RT-2](/papers/rt-2/)（2023）把机械臂末端 6 自由度位姿增量 + 夹爪开合离散化为 256 个档位（bin），直接映射成视觉-语言大模型词表里的 token，与网页视觉问答数据联合微调。结果在真机测试中，面对训练未见物体与需要常识推理的指令（如“拿起能当锤子用的东西”），成功率从纯机器人数据训练基线 [RT-1](/papers/rt-1/) 的 $17\%\text{--}32\%$ 跃升至 $60\%\text{--}62\%$。2024 年 [OpenVLA](/papers/openvla/) 用 7B 开源双视觉编码器架构（DINOv2 + SigLIP）在 BridgeData V2 真机基准上取得 $70.6\%$ 平均成功率，比闭源 55B 的 RT-2-X 高出 $20.0$ 个百分点，把端到端 VLA 变成了单卡可微调的开源基线。

### 3.2 生成式动作头与多感官架构突破“模态平均”与“单一视觉瓶颈”

针对传统回归损失在多解轨迹上取均值撞墙、以及离散 token 难以胜任高频接触操作的短板，[Diffusion Policy](/papers/diffusion-policy/)（2023）将条件扩散去噪引入策略输出，一次生成整段平滑连续动作块；[π0](/papers/pi0/)（2024）进一步把 3B 预训练 VLM 与 300M 流匹配（Flow Matching）动作专家结合，在单张 RTX 4090 上以 $73\text{ ms}$ 延迟输出 $50\text{ Hz}$ 连续动作序列，拿下了叠衣服、收拾餐桌等长达十余分钟的柔性精细操作。

与此同时，VLA 的输入模态也突破了“纯图片 + 纯文本”的窄口——这里需要特别厘清两条常被顾名思义误读的代表性技术路线：

- **[VLAS](/papers/vlas/)（ICLR 2025，原生语音指令 + 声纹检索 VLA）**：并非“小型语言模型 VLA”，它的字母 `S` 代表 **Speech（语音）**。传统级联方案“先用 ASR 语音转文字，再喂给文本 VLA”不仅会累积转写错误，还会彻底抹掉**说话人声纹**——当家里不同成员说同一句“帮我拿我的杯子”时，纯文本模型无法区分“我”是谁。VLAS 在 LLaVA（Vicuna-7B）基座上直接接入 Whisper 语音编码器，将 1500 帧音频特征按 5:1 时间压缩为 300 个语音 token 直通大模型，并设计 **Voice RAG** 用声纹向量检索外部个人偏好档案拼入上下文，在个性化操作基准上将成功率从纯文本 VLA 的 $19.2\%$ 拉升到 $86.5\%$（论文 Table 2）。
- **[MLA](/papers/mla/)（2024/2025，无外挂编码器多感官预测 VLA）**：并非“混合专家（MoE）效率模型”，它的全称是 **Multisensory Language-Action Model**，主攻擦白板、盖印章等光靠 2D 摄像头极易失败的接触密集任务。MLA 砍掉了臃肿的外挂 3D 编码器和触觉编码器（消融显示加装外挂编码器反而因表征空间错位掉点 $7\%$），把 2D RGB 图像块（256 token）、3D 点云 FPS+KNN 局部簇（256 token）和指尖 6 维力触觉读数（1 token）直接线性投影进 LLaMA-2 7B；在 LLM 第 8 层利用相机内外参做确定性 3D→2D 几何投影构造正负样本对进行跨模态 InfoNCE 对齐，并在训练阶段附加“预测未来关键帧的 RGB + 点云 Chamfer 距离 + 触觉力”三路辅助解码损失（推理时彻底卸除预测分支，零额外时延），配合 4 步 DDIM 扩散动作头，在真机接触任务上超越纯 2D 的 $\pi_0$ 达 $12$ 个百分点、超越外挂 3D 编码器的 [SpatialVLA](/papers/spatialvla/) 达 $24$ 个百分点。

### 3.3 跨构型真机数据集汇聚与 GPU 并行物理仿真成熟

模型规模化离不开数据与训练场：
- **真机数据侧**：[Open X-Embodiment](/papers/open-x-embodiment/)（2023）联合 22 家实验室汇总了 22 种机器人构型的逾 100 万条真实操作轨迹；[DROID](/papers/droid/)（2024）在 564 个真实生活与办公场景采集了 7.6 万条带标定外参的多视角遥操作轨迹；手持采集设备 [UMI](/papers/umi/)（2024）与开源框架 [LeRobot](/papers/lerobot/)（2026）则把野外高质量操作数据的采集门槛压到了消费级硬件水平。
- **物理仿真侧**：[Habitat](/papers/habitat/)、[Isaac Gym](/papers/isaac-gym/) / [Isaac Lab](/papers/isaac-lab/) 与 [MuJoCo Playground](/papers/mujoco-playground/) 实现了单张 GPU 并行运行数千个刚体接触环境，几小时即可跑完真机数年的强化学习交互样本；[SimplerEnv](/papers/simpler-env/)（2024）则通过系统辨识（SysID）与绿幕贴图对齐控制/视觉差距，让仿真器对开源 VLA 的打分排序与真机实测达到皮尔逊相关系数 $r = 0.924$（Table I），解决了无真机团队难以可信迭代策略的痛点。

---

## 4. 本站 202 篇论文与 11 大技术主题版图

本站收录的 **202 篇论文笔记**按系统职能划分为 **11 个技术主题**，与本教程 `Ch08`–`Ch22` 逐一咬合（各层之间的精确张量接口见 [Ch04: 11 个主题全景图](ch04-landscape.md)）：

| 编号 | 主题名称 | 收录篇数 | 解决的核心技术问题 | 代表作锚点 | 对应教程章节 |
|------|----------|---------|-------------------|-----------|------------|
| **I** | [VLM Foundation](/topics/vlm-foundation/)（视觉-语言基座） | 22 篇 | 如何把像素图像与开放自然语言对齐并接入大模型推理？ | CLIP, BLIP-2, LLaVA | [Ch08](ch08-clip.md), [Ch09](ch09-blip2-llava.md) |
| **II** | [High-Level Planning](/topics/planning/)（高层任务规划） | 14 篇 | 如何把长程复合指令拆解为物理现场可执行的子步骤与代码？ | SayCan, Code-as-Policies, Inner Monologue | [Ch10](ch10-planning.md) |
| **III** | [End-to-End VLA](/topics/vla/)（端到端视觉-语言-动作） | 44 篇 | 如何让单一多模态网络直出低延迟、跨构型的机械臂控制动作？ | RT-1, RT-2, OpenVLA, OpenVLA-OFT | [Ch11](ch11-rt1-rt2.md), [Ch12](ch12-openvla-vlas-mla.md) |
| **IV** | [Diffusion Policy](/topics/diffusion-policy/)（扩散策略与流匹配） | 16 篇 | 如何用迭代去噪或流向量场建模多峰连续动作分布，消除均值撞墙？ | Diffusion Policy, 3D-DP, π0, FAST, π0.5 | [Ch13](ch13-diffusion-policy.md) |
| **V** | [Imitation Learning](/topics/imitation/)（模仿学习与遥操作） | 15 篇 | 如何低成本采集人类演示轨迹，并抑制 $\mathcal{O}(H^2\epsilon)$ 闭环复合误差？ | DAgger, ACT (ALOHA), UMI, SmolVLA | [Ch14](ch14-imitation-learning.md) |
| **VI** | [World Model](/topics/world-model/)（世界模型与视频策略） | 16 篇 | 如何让智能体预测动作引发的未来状态/视频帧，在潜空间预演后果？ | World Models, Dreamer V3, Genie, Cosmos Policy | [Ch15](ch15-world-models.md) |
| **VII** | [Multimodal Ecology](/topics/multimodal/)（多模态与 3D/触觉） | 15 篇 | 如何融合 3D 点云、力触觉、深度与语音以攻克遮挡和接触密集操作？ | ImageBind, 3DShape2VecSet, VLAS, MLA, Sparsh | [Ch12](ch12-openvla-vlas-mla.md), [Ch18](ch18-multimodal.md) |
| **VIII** | [RF Perception](/topics/rf/)（射频感知与空间建图） | 16 篇 | 在黑暗、浓烟、非视线遮挡下如何用 WiFi/毫米波雷达定位建图与对齐语义？ | RF-Pose, milliMap, PanoRadar, RF-SLAM, mmCLIP | [Ch19](ch19-rf-perception.md) |
| **IX** | [Auditory & Acoustic](/topics/auditory/)（听觉智能与声学交互） | 15 篇 | 如何在强噪混响环境中实现低功耗端侧降噪、目标说话人提取与声学阵列定位？ | Whisper, AudioLM, Proactive Hearing, NeuralAids, Acoustic Swarms | [Ch20](ch20-auditory.md) |
| **X** | [Datasets & Benchmarks](/topics/dataset-eval/)（数据集与评测基准） | 16 篇 | 跨机器人轨迹如何标准化采集与混合？评测基准怎样防止刷分失真？ | Open X-Embodiment, DROID, BridgeData V2, LIBERO, LeRobot | [Ch21](ch21-datasets.md) |
| **XI** | [Simulation & Sim2Real](/topics/sim/)（强化学习与仿真迁移） | 13 篇 | 如何在并行物理引擎中训练 RL 策略，并跨越接触力学与视觉的真实迁移鸿沟？ | Habitat, Isaac Gym, Isaac Lab, SimplerEnv | [Ch16](ch16-rl-basics.md), [Ch17](ch17-sim-to-real.md), [Ch22](ch22-task-guide.md) |

---

## 5. 本章小结

1. **物理闭环的四大硬约束**：具身智能面对的是部分可观测（$\mathcal{O} \neq \mathcal{S}$）、毫秒级跳变且不可回滚的接触动力学、大模型推理（$3\text{--}10\text{ Hz}$）与底层伺服（$200\text{--}1000\text{ Hz}$）的频率鸿沟，以及随任务步数二次方放大的闭环复合误差 $\mathcal{O}(H^2 \epsilon)$。
2. **三股技术合流**：互联网 VLM 语义表征向动作空间迁移（CLIP → LLaVA → RT-2 → OpenVLA）、生成式连续动作块与原生多感官架构成熟（Diffusion Policy / $\pi_0$、直通语音与声纹检索的 VLAS、无编码器 2D+3D+触觉几何对齐预测的 MLA），以及百万级跨构型真机数据集（OXE/DROID）与高吞吐 GPU 物理仿真就位，共同促成了近五年的技术跃迁。
3. **全栈视角**：站内 202 篇论文分布在感知、认知规划、动作生成与数据仿真基建 11 个模块中。下一章给出三条按具体工程与研究问题切入的选读地图。

---

> 导读目录：[README.md](README.md)
> 下一章：[Ch02: 阅读路线图——按技术问题定制的三条选读路径](ch02-reading-paths.md)

<!-- papers: clip, llava, saycan, rt-1, rt-2, openvla, openvla-oft, vlas, mla, diffusion-policy, pi0, dagger, open-x-embodiment, droid, habitat, isaac-gym, simpler-env, cosmos-policy -->
