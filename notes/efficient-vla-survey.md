---
title: "A Survey on Efficient Vision-Language-Action Models"
slug: efficient-vla-survey
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2510.24795"
venue: arXiv
year: 2025
era: frontier
num: 177
generated_at: 2026-07-14
---

# Efficient VLA 综述：从模型架构、训练开销与数据采集拆解具身大模型的部署效率账本

## 一句话总结（TL;DR）

电子科技大学与特伦托大学联合团队（Zhaoshu Yu、Lianli Gao、Jingkuan Song、Nicu Sebe、Heng Tao Shen 等人，arXiv:2510.24795，2025 年 10 月）针对主流视觉-语言-动作模型（VLA）面临的**实时闭环延迟不兼容、训练算力门槛高企、真机轨迹采集极度昂贵**三大落地死结，构建了首份以全生命周期**效率（Efficiency）**为主轴的系统分类体系：
1. **模型-训练-数据三大效率支柱（Three-Pillar Taxonomy）**：将碎片化的加速与降本方法归纳为 **高效模型设计（Efficient Model Design：高效架构/非自回归并行解码/快慢分层 + 量化/层剪枝/视觉词元优化）**、**高效训练（Efficient Training：基于 DCT/BPE 或潜动作的动作空间压缩预训练 + 参数高效与强化后训练）** 以及 **高效数据采集（Efficient Data Collection：低成本人机采集硬件、仿真合成、互联网人类视频复用与自主探索）**。
2. **核心工程洞见**：VLA 的效率优化绝不能照搬纯文本 LLM 的“只砍 FLOPs 或参数量”——物理世界的接触连续性要求任何压缩必须在**推理延迟（ms）、有效闭环控制频率（Hz）、板载显存（GB）、训练卡时（GPU-Hours）与长程操作成功率（%）**五维耦合约束下同步权衡。

---

## 场景与核心痛点

将数十亿参数的多模态基础模型直接接入物理机械臂看似打通了“看图听话做动作”的通用闭环，但在迈向真实边缘机载部署与中小实验室普及的过程中，早中期代表作暴露出三组触目惊心的资源账单（原文 Section 1 引言核心论据）：

1. **实时闭环控制频率失配（Real-Time Incompatibility）**：灵巧机械臂在抓取滑动刚体、插拔连接器或抗外部推扰时，底层反应控制环通常要求亚秒级乃至 **$20\text{--}100\text{ Hz}$（周期 $10\text{--}50\text{ ms}$）** 的高频更新；而以 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)（7B）为代表的初代单体 VLA 每输出一步 $7\text{-DoF}$ 动作都要穿过数十层 Transformer 串行自回归解码 $7$ 个离散词元，单步延迟高达 $200\text{--}350\text{ ms}$（仅 **$3\text{--}5\text{ Hz}$**），导致机械臂在两次观测之间处于长距离“睁眼瞎”滑行或周期性急停卡顿。
2. **预训练与微调算力门槛过高（Prohibitive Compute Cost）**：原版 7B [OpenVLA](/papers/openvla/) 的预训练在 **64 卡集群上消耗了高达 $21{,}500$ A100 GPU 小时**；全参数微调不仅需要多张 80GB 数据中心级显卡，多视角高分辨率图像展开的上千个视觉 Token 还会令训练显存随帧数呈平方级爆炸，普通高校单卡消费级工作站根本无法复现与迭代。
3. **物理遥操作数据采集极度低效（Data Collection Bottleneck）**：与互联网上近乎免费无限的图文语料不同，每一条真实机器人轨迹都必须绑定物理硬件时间与人工遥操作员精力——例如 [$\pi_0$](/papers/pi0/) 为支撑跨本体泛化投入了**超过 $10{,}000$ 小时的真实机器人遥操作轨迹**。若不打破“纯靠真机人工示教堆规模”的线性成本曲线，长尾场景与新构型灵巧手永远无法低成本覆盖。

更关键的是，**直接照搬 LLM/VLM 的常规压缩手段在具身控制中极易翻车**：文本大模型剪枝或 INT4 量化后顶多出现个别措辞小瑕疵，而 VLA 视觉词元过度裁剪抹掉 $3\text{ mm}$ 边缘特征、或低比特量化引入周期性输出偏置，会在 $300$ 步物理接触积分中被指数级放大为抓空、撞桌甚至损坏夹爪。

---

## 方法拆解：分类体系与技术演进脉络

综述沿着 VLA 从“数据获取 $\to$ 模型训练 $\to$ 板载推理”的全生命周期，将现有高效化技术收敛为一棵三支柱、九分支的结构化分类树：

```text
                        Efficient Vision-Language-Action (VLA) 全生命周期分类体系
                                                │
       ┌────────────────────────────────────────┼────────────────────────────────────────┐
       ▼                                        ▼                                        ▼
【支柱一：Efficient Model Design】       【支柱二：Efficient Training】           【支柱三：Efficient Data Collection】
 (削减在线推理延迟与板载显存占用)         (降低预训练算力与下游样本复杂度)          (突破真机人工遥操作采集线性成本墙)
 ├── 1. 高效架构设计 (Architectures)      ├── 1. 高效预训练 (Pre-training)         ├── 1. 高效人机采集 (Human-in-the-Loop)
 │   ├─ 线性/高效注意力 (如 SARA-RT)      │   ├─ 频域/字节对动作压缩 (π0-FAST)     │   └─ 手持无本体采集器 (UMI / DexCap)
 │   ├─ 非 Transformer 主干 (RoboMamba)   │   └─ 视频无监督潜动作提取              ├── 2. 仿真与生成式合成 (Sim & Gen)
 │   ├─ 并行/流匹配动作解码               │      (villa-X / Universal Actions)     │   └─ 自动化场景与轨迹扩增
 │   │  (OpenVLA-OFT / SmolVLA)           └── 2. 高效后训练 (Post-training)        │      (GenSim / RoboCasa / UniSim)
 │   ├─ 轻量底座与稀疏 MoE                │   ├─ 参数高效微调 PEFT (LoRA / OFT)    ├── 3. 互联网与第一视角人类视频复用
 │   │  (TinyVLA / SmolVLA / HiMoE-VLA)   │   └─ 样本高效强化微调与自博弈          ├── 4. 机器人自主探索 (Self-Driven)
 │   └─ 快慢双系统分层 (DuoCore-FS)       │      (DPPO / 奖励加权微调)             └── 5. 视觉几何与语义数据增强
 └── 2. 模型压缩优化 (Compression)
     ├─ 低比特权重量化 (INT8/INT4/BitVLA)
     ├─ 静态与动态层跳过 (SmolVLA / AC²-VLA)
     └─ 视觉词元剪枝/合并/缓存 (FastV / Pixel-Shuffle / KV Cache 复用)
```

### 1. 支柱一：高效模型设计（从架构原生提速到动态自适应压缩）

1. **替换平方复杂度主干与串行解码瓶颈**：
   - **主干与注意力降维**：`SARA-RT` 将标准 Softmax 二次注意力线性化；[RoboMamba](/papers/robomamba/) 直接用线性时间复杂度的状态空间模型（Mamba，$O(L)$）替代 Transformer，大幅压低长多模态序列推理耗时；[TinyVLA](/papers/tinyvla/) 与 [SmolVLA](/papers/smolvla/)（450M）验证了亚十亿级紧凑 VLM 配合扩散/流匹配头即可在单卡上匹敌 7B 模型；[HiMoE-VLA](/papers/himoe-vla/) 则利用混合专家稀疏激活兼顾容量与单步 FLOPs。
   - **动作解码并行化与快慢系统解耦**：针对自回归逐维吐出 $D _ {a}$ 个动作 Token 的延迟大头，[OpenVLA-OFT](/papers/openvla-oft/) 改用双向注意力**一次前向并行解码整段动作块（Parallel Decoding + Action Chunking）**，彻底砍掉自回归串行循环；[DuoCore-FS](/papers/fast-slow-vla/) 等分层双系统则将耗时的语义推理留在低频慢系统（System-2，数赫兹），由极轻量的快系统（System-1，数十至上百赫兹）高频响应实时本体与局部视觉。
2. **面向具身冗余的三维模型压缩（Token / Layer / Bit-width）**：
   - 在多相机连续帧控制中，高达 $80\%$ 以上的计算耗费在背景静止像素对应的**视觉词元（Visual Tokens）**上。静态方案如 [SmolVLA](/papers/smolvla/) 用 `Pixel-Shuffle` 将每路相机硬压至 $64$ 词元并直接截断顶层半数 LLM 层；动态方案如 [AC²-VLA](/papers/ac2-vla/) 则引入**动作上下文路由器**——在机械臂大跨度自由移动段大胆复用历史 KV 缓存、高比例剪枝背景词元并跳过冗余深层，一旦夹爪逼近物体准备精细接触时立刻恢复高密度全层计算。

### 2. 支柱二与支柱三：压缩动作词表预训练与低成本异构数据源

- **把高频动作流压成紧凑词元加速训练收敛（支柱二）**：高频遥操作（如 $50\text{ Hz}$ 连续 $1\text{ s}$ 含 $50 \times 7 = 350$ 个高度平滑自相关的浮点数）若按逐时间步离散化，既拉长训练序列又破坏时序高频关联。[$\pi_0\text{-FAST}$](/papers/pi0-fast/) 引入**离散余弦变换（DCT）+ 字节对编码（BPE）**，把整段平滑动作曲线变换到频域后再压成寥寥数十个高信息密度词元，使自回归 VLA 训练收敛提速高达 **$5\times$**；另一路线（如 [Universal Actions](/papers/universal-actions/)、[villa-X](/papers/villa-x/)）通过逆动力学或 VQ-VAE 自编码器从海量**无动作标签视频**中提取离散潜动作（Latent Actions）做大规模预训练，再在下游仅用极少量真机示范完成动作头对齐。
- **打破人工遥操作硬件束缚（支柱三）**：手持式无机械臂夹爪 [UMI](/papers/umi/) 与动作捕捉手套 [DexCap](/papers/dexcap/) 让普通人在自然环境中徒手采集可零样本或少样本迁移至机械臂的高质量轨迹，彻底解绑采集阶段对昂贵机械臂本体的占用；配合 LLM 驱动的仿真任务自动生成（[GenSim](/papers/gensim/)、[RoboCasa](/papers/robocasa/)）与神经世界模型合成交互（[UniSim](/papers/unisim/)），用低边际成本合成轨迹填补真实长尾分布。

### 3. 解码范式延迟-控制频率耦合模型与定量手算账本

设机器人输入 $K$ 路相机图像（每路经编码保留 $N _ {v}$ 个视觉词元）与 $N _ {l}$ 个语言指令词元，机械臂自由度为 $D _ {a}$，动作分块步长为 $H$。对比三种主流 VLA 推理范式的**单轮推理总延迟 $T _ {\text{inf}}$**、**等效吞吐频率 $f _ {\text{eff}} = H / T _ {\text{inf}}$** 以及末端以线速度 $v _ {\text{arm}}$ 运动时在单轮推理等待期内的**开环盲走位移 $\Delta x _ {\text{blind}} = v _ {\text{arm}} \cdot T _ {\text{inf}}$**：
1. **单步自回归解码（如原版 [OpenVLA](/papers/openvla/)，$H = 1$）**：需跑 1 次视觉编码 $T _ {\text{vis}}(K N _ {v})$ + 1 次大模型预填充 $T _ {\text{prefill}}(K N _ {v} + N _ {l})$ + **$D _ {a}$ 次受显存带宽限制的串行自回归解码步** $D _ {a} \cdot T _ {\text{dec}}$：

$$T _ {\text{AR}} = T _ {\text{vis}}\big(K N _ {v}\big) + T _ {\text{prefill}}\big(K N _ {v} + N _ {l}\big) + D _ {a} \cdot T _ {\text{dec}}$$

2. **并行分块一次解码（如 [OpenVLA-OFT](/papers/openvla-oft/)，$H > 1$）**：填入 $H \cdot D _ {a}$（或 $H$ 个动作块槽位）空查询词元，通过双向注意力**仅跑 1 次大模型前向**即吐出未来 $H$ 步连续动作，完全消除了串行 $D _ {a} \cdot T _ {\text{dec}}$ 项：

$$T _ {\text{OFT}} = T _ {\text{vis}}\big(K N _ {v}\big) + T _ {\text{prefill}}\big(K N _ {v} + N _ {l} + H\big)$$

3. **词元压缩 + 裁剪主干 + $M$ 步轻量流匹配动作专家（如 [SmolVLA](/papers/smolvla/)，$N' _ {v} \ll N _ {v}$）**：瘦身主干仅前向计算 **1 次**，后续 $M$ 步欧拉积分只在小一个数量级的动作专家（单步耗时 $t _ {\text{exp}} \ll T _ {\text{dec}}$）上迭代：

$$T _ {\text{FM}} = T _ {\text{vis}}\big(K N' _ {v}\big) + \frac{1}{2} T _ {\text{prefill}}\big(K N' _ {v} + N _ {l}\big) + M \cdot t _ {\text{exp}}$$

#### 最小手算算例（单卡边缘 GPU 上三种 VLA 解码范式的延迟、吞吐与物理盲走距离对比）

取典型双机位桌面机械臂设置：$K = 2$ 路相机，$D _ {a} = 7$ 自由度，文本长 $N _ {l} = 24$，夹爪接近目标时的典型移动速度 $v _ {\text{arm}} = 0.25\text{ m/s}$（$250\text{ mm/s}$）。按单张消费级 24GB GPU 典型实测量级代入：
- **范式 A（7B 单步自回归 VLA，$N _ {v} = 256 /$路，$H = 1$）**：双路视觉编码 $T _ {\text{vis}}(512) = 22\text{ ms}$，$536$ 词元 7B 预填充 $T _ {\text{prefill}} = 48\text{ ms}$，串行吐 $7$ 个动作词元需 $7 \times 22\text{ ms} = 154\text{ ms}$ $\implies$ 单轮总耗时 $T _ {\text{AR}} = 22 + 48 + 154 = \mathbf{224\text{ ms}}$（控制频率仅 **$4.46\text{ Hz}$**）；在等待这 $224\text{ ms}$ 期间若不刹停，夹爪已开环盲走 $250 \times 0.224 = \mathbf{56.0\text{ mm}}$，足以直接撞翻杯子！
- **范式 B（7B 并行动作块解码 + 50% 词元剪枝，$N _ {v}: 256 \to 128$，$H = 8$）**：砍掉串行 $154\text{ ms}$ 解码大头，且输入词元减半至 $256 + 24 + 8 = 288$ 个，单次前向压缩至 $T _ {\text{OFT}} = 14 + 28 = \mathbf{42\text{ ms}}$；一次产出 $8$ 步动作使等效控制吞吐跃升至 $8 / 0.042 = \mathbf{190.5\text{ Hz}}$（即便每执行 $2$ 步就高频重规划一次，视觉闭环刷新率也达 **$23.8\text{ Hz}$**，盲走距离缩至 $\mathbf{10.5\text{ mm}}$）。
- **范式 C（450M 轻量底座 + 64 词元压缩 + 半层跳过 + $M = 10$ 步 100M 流匹配专家，$H = 50$）**：$T _ {\text{vis}}(128) = 6\text{ ms}$，半层小主干预填充 $9\text{ ms}$，$10$ 步轻量专家积分 $10 \times 1.8\text{ ms} = 18\text{ ms}$ $\implies$ 单轮总耗时 $T _ {\text{FM}} = \mathbf{33\text{ ms}}$（单次盲走仅 $\mathbf{8.25\text{ mm}}$，配合异步队列掩蔽可实现电机零毫秒停顿连续伺服）。

---

## 代表方法横向对比与工程账本

下表按本综述的三支柱坐标系，将站内已收录的代表性高效具身工作置于统一资源账本下横向对照：

| 代表工作 | 所属效率支柱与核心机制 | 参数规模 / 算力或数据节省锚点 | 在线推理与控制频率特征 | 隐性工程代价与能力折中边界 |
| --- | --- | --- | --- | --- |
| **[OpenVLA](/papers/openvla/)** (基线坐标) | 初代 7B 自回归离散词元 VLA | 预训练耗 **$21{,}500$ A100 卡时**（64 卡） | 串行吐 $7$ 词元，约 $3\text{--}5\text{ Hz}$ | 显存带宽受限严重，无分块时轨迹易量化抖动 |
| **[OpenVLA-OFT](/papers/openvla-oft/)** | 支柱一 + 二：双向并行解码 + 连续 L1 动作块 + LoRA 微调 | 保持 7B 主干，单轮消去 $D _ a$ 步自回归循环 | 控制吞吐提升 **$26\times$**（达数十至百 Hz 级），[LIBERO](/papers/libero/) 均值冲上 $97.1\%$ | 7B 基础权重显存占用未减（仍需高端 GPU）；长动作块期内对突发扰动开环 |
| **[$\pi_0\text{-FAST}$](/papers/pi0-fast/)** | 支柱一 + 二：DCT 频域变换 + BPE 压缩高频动作词表 | 自回归 VLA **训练收敛提速达 $5\times$** | 显著缩短单块动作 Token 数，但仍保留自回归解码链 | 推理延迟仍高于连续流匹配版 [$\pi_0$](/papers/pi0/)；BPE 词表强依赖动作采样率一致性 |
| **[SmolVLA](/papers/smolvla/)** | 支柱一 + 三：Pixel-Shuffle 64 词元 + 砍半层 LLM + 100M 流匹配 + 异步栈 | 总参数仅 **450M**（小 $15.5\times$），100% 社区开源 487 数据集单卡可训 | 异步队列提速真机周期 **$29.5\%$**，限时吞吐翻倍（$2.11\times$） | 异步陈旧观测导致多分支精细分类掉点；开放世界复杂长程语义上限低于 3B+ 模型 |
| **[TinyVLA](/papers/tinyvla/)** | 支柱一：紧凑亚十亿多模态主干 + 扩散策略动作头 | 跳过昂贵大规模机器人预训练，少样本快速收敛 | 推理速度大幅快于 7B OpenVLA，单消费卡流畅部署 | 缺乏百亿词元跨本体预训练底座，零样本跨环境泛化半径较窄 |
| **[RoboMamba](/papers/robomamba/)** | 支柱一：用线性复杂度状态空间模型（Mamba）替代 Transformer | 序列复杂度从 $O(L^{2})$ 降至 **$O(L)$**，推理提速数倍 | 长序列视觉-语言上下文下显存与延迟呈线性平缓增长 | 开源多模态预训练生态与工具链成熟度不及主流 ViT+Llama/Qwen 体系 |
| **[AC²-VLA](/papers/ac2-vla/)** | 支柱一：动作上下文路由动态控制缓存复用、词元剪枝与跳层 | 自由移动段大幅削减冗余 FLOPs，接触段自适应恢复算力 | 平均闭环推理显著加速，同时通过自蒸馏保住精细阶段成功率 | 最坏帧延迟（p99 Latency，即全层全词元激活帧）仍等同原稠密大模型，硬实时预算需按峰值留余量 |
| **[DuoCore-FS](/papers/fast-slow-vla/)** | 支柱一：System-2 慢速高层推理 + System-1 快速反应控制解耦 | 慢系统低频异步更新潜特征，快系统轻量网络高频闭环 | 快系统轻松跑满数十 Hz 实时伺服，掩蔽大模型高延迟 | 双系统特征通信滞后可能在环境剧烈突变瞬间引发短暂目标失步 |
| **[UMI](/papers/umi/)** | 支柱三：手持式鱼眼相机 + 物理夹爪零机器人本体数据采集 | 无需动用昂贵机械臂即可在野外小时级采集上千条高质量示范 | 推理端配轻量 [Diffusion Policy](/papers/diffusion-policy/)，天然满足高频控制 | 仅覆盖末端夹爪 6-DoF 运动学，不含机械臂连杆全身避障与大负载动力学反馈 |

---

## 失效边界与可证伪开放问题

综述不仅梳理了省算力与省数据的手段，更揭示了当前“纸面高效”与“真机可靠”之间的评测盲区。以下提炼 **4 个具有明确实验证伪判据的开放研究问题**：

1. **视觉词元激进压缩在亚厘米级紧公差接触任务上的几何崩溃阈值（Token Compression Geometric Cliff）**：
   - **核心矛盾**：`FastV`、`Pixel-Shuffle` 或动态 Token Merging 在桌面大物体抓放（容差 $\pm 2\text{ cm}$）上砍掉 $75\%$ 视觉词元几乎不掉点，但在插销入孔、拧瓶盖或捏取薄卡片（容差 $< 2\text{ mm}$）时，空间下采样极易抹平关键接触边缘。
   - **可证伪实验设计**：在固定动作专家与相同示范集下，沿任务几何公差梯度 $\delta \in \lbrace 20\text{ mm}, 10\text{ mm}, 5\text{ mm}, 1.5\text{ mm} \rbrace$ 扫描单帧视觉词元保留数 $N _ {v} \in \lbrace 576, 256, 128, 64, 16 \rbrace$；若在 $\delta \le 2\text{ mm}$ 档位下所有无空间重聚焦（即无局部裁剪放大或独立高分几何支路）的压缩方法均在 $N _ {v} \le 64$ 处出现 $>30\%$ 的断崖式成功率跌落，则证伪“全局固定低词元数足以支撑通用灵巧操作”的假设。
2. **低比特量化（INT4 / 极低比特）引发的闭环微颤极限环与安全遗忘反弹（Quantization Chattering & Safety Rebound）**：
   - **核心矛盾**：静态离线动作 MSE 误差极小的 INT4 权重量化，放入物理反馈闭环后可能因零点舍入偏置在目标位姿附近诱发高频微幅震荡（Limit-Cycle Chattering），甚至破坏后训练植入的安全拒止边界（参见 [VLA-Forget](/papers/vla-forget/)）。
   - **可证伪实验设计**：在真实力控机械臂上对比 BF16、INT8 与 INT4 同一策略的**轨迹加加速度积分（Jerk，$\int \lVert \dddot{\mathbf{x}}(t) \rVert _ {2} \mathrm{d}t$）**、稳态末端残余抖动幅值及已擦除危险动作的重新触发率；若 INT4 模型的离线 MSE 增幅 $<3\%$ 但真机电机发热/加加速度飙升 $>2\times$ 或已遗忘危险轨迹复发率 $>10\%$，则证明离线开环动作误差不是合法的 VLA 量化验收指标。
3. **无标注人类视频潜动作预训练跨非拟人构型的样本效率交叉点（Latent Action Cross-Morphology Crossover $N^{\ast}$）**：
   - **核心矛盾**：支柱二与支柱三寄希望于用海量人类第一视角视频提取潜动作（如 [villa-X](/papers/villa-x/)）来省去真机数据，但人手五指关节与平行二指夹爪、吸盘或双臂协同存在严重构型鸿沟（Embodiment Gap）。
   - **可证伪实验设计**：在全新非拟人末端（如真空吸盘或四指非对称夹爪）上绘制下游真机示范条数 $N _ {\text{demo}} \in [5, 500]$ 与成功率的样本复杂度曲线，对比“亿级人类视频潜动作预训练 VLA”与“从零训练的轻量 [Diffusion Policy](/papers/diffusion-policy/)”；测定两条曲线交叉点 $N^{\ast}$——若在超过 $50$ 条真机示范后潜动作预训练相对轻量策略的优势彻底消失（或负迁移），即可精确定界视频潜动作路线的真实经济区间。
4. **理论 FLOPs 削减与边缘硬件 p99 尾部实时延迟的背离（FLOPs vs. Edge p99 Tail-Latency Gap）**：
   - **核心矛盾**：许多稀疏 MoE 或非结构化/动态词元剪枝论文报告了 $40\%\text{--}60\%$ 的理论 FLOPs 下降，但在车载/机载 Jetson AGX Orin 等显存带宽受限（Memory-Bandwidth Bound）且依赖静态 TensorRT 计算图的硬件上，动态分支与非连续内存访存反而拖慢实际挂钟延迟并拉大尾部抖动。
   - **可证伪实验设计**：在板载功耗受限芯片（如 $30\text{ W} / 50\text{ W}$ 模式 Jetson Orin）上统一测量静态编译基线与动态自适应 VLA 的**中位延迟（p50）与 99 分位最坏尾部延迟（p99）**；任何理论 FLOPs 降幅 $>50\%$ 但板载 p99 闭环周期缩短不足 $10\%$（甚至劣化）的方法，均不能宣称解决了机载硬实时控制瓶颈。

---

## 技术谱系与导读关联

- **教程主线锚点**：本综述是贯通 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（架构瘦身、并行解码与异步部署）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（少步连续动作生成专家）与 [Ch21: 核心数据集与基准全景](../guide/ch21-datasets.md)（低成本采集硬件与合成数据管线）的资源约束总索引。
- **与站内其他综述及系统论文的互补分工**：
  - 对比 [具身操作 VLA 全景综述（自动化学报）](/papers/vla-manipulation-survey/) 与 [语言条件机器人操作综述（IJRR）](/papers/language-conditioned-manipulation-survey/)：后两篇侧重“功能角色、感知模态与学习范式怎么分类”，本篇则专攻“**算力、延迟与数据采集三笔硬账怎么省且不崩控制精度**”；
  - 对比工程中间层 [RoboNeuron](/papers/roboneuron/)：本综述梳理了 `FastV` 词元剪枝、[OpenVLA-OFT](/papers/openvla-oft/) 并行分块等模型侧加速武器，而 [RoboNeuron](/papers/roboneuron/) 提供了在不改动外围 ROS 2 控制代码的前提下热插拔评测这些加速预设的系统底座。

---

## 原文信息

```bibtex
@article{yu2025efficientvlasurvey,
  title   = {A Survey on Efficient Vision-Language-Action Models},
  author  = {Yu, Zhaoshu and Wang, Bo and Zeng, Pengpeng and Zhang, Haonan and Zhang, Ji and Wang, Zheng and Gao, Lianli and Song, Jingkuan and Sebe, Nicu and Shen, Heng Tao},
  journal = {arXiv preprint arXiv:2510.24795},
  year    = {2025},
  url     = {https://arxiv.org/abs/2510.24795}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2510.24795](https://arxiv.org/abs/2510.24795)
- **综述配套项目主页与文献追踪库**：[https://evla-survey.github.io/](https://evla-survey.github.io/)
