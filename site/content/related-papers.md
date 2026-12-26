---
title: "拓展文献索引 — 跨方向重点论文速查"
order: 6
intro: "按技术演进关系整理的具身智能重点论文导引：覆盖 VLM 视觉主干、端到端 VLA、扩散与流匹配动作策略、双臂/人形数据采集、世界模型及射频/声学感知。"
---

本页将具身智能各子方向最具分水岭意义的代表论文按**技术因果链**串联在一起。站内已收录精读笔记的论文均直接附带站内笔记路由（`/papers/<slug>/`）与原论文 arXiv 链接，方便在阅读教程或做横向调研时快速定位上下游工作。

---

## 一、视觉-语言基座（VLM）与三维多模态扩展

VLA 策略的语义泛化与空间定位上限，很大程度取决于视觉编码器与跨模态投影层保留了多少几何与语义细节。

1. **CLIP**（Radford et al., ICML 2021）· [站内笔记](/papers/clip/) · [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
   - 4 亿图文对对称 InfoNCE 对比学习，奠定开放词汇视觉编码主干；弱点是全局对比损失偏重高层语义类别，细粒度空间坐标信息较弱。
2. **SigLIP**（Zhai et al., ICCV 2023）· [站内笔记](/papers/siglip/) · [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
   - 用成对二分类 Sigmoid 损失替代全局 Softmax，小 batch 与大规模分布式训练均更高效，成为 OpenVLA 与 PaliGemma（$\pi_0$）的核心视觉编码器。
3. **BLIP-2**（Li et al., ICML 2023）· [站内笔记](/papers/blip-2/) · [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
   - 用轻量 Q-Former（32 个可学习查询 token）从冻结图像编码器抽取文本相关特征喂给冻结 LLM，大幅压缩视觉 token 序列长度。
4. **Flamingo**（Alayrac et al., NeurIPS 2022）· [站内笔记](/papers/flamingo/) · [arXiv:2204.14198](https://arxiv.org/abs/2204.14198)
   - Perceiver Resampler + 门控交叉注意力，确立任意多图/视频与文本交错输入的少样本多模态上下文学习框架。
5. **LLaVA / LLaVA-1.5**（Liu et al., NeurIPS 2023 / CVPR 2024）· [LLaVA 笔记](/papers/llava/) / [LLaVA-1.5 笔记](/papers/llava-1-5/) · [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
   - 砍掉复杂重采样瓶颈，直接用线性层（v1）或两层 MLP（v1.5）将全部视觉 patch 拼入 LLM 词元序列做视觉指令微调，保留更完整的图像网格空间对应关系。
6. **Qwen-VL / InternVL 2.5**· [Qwen-VL 笔记](/papers/qwen-vl/) / [InternVL 2.5 笔记](/papers/internvl-2-5/)
   - 引入边界框指代（Grounding）训练、原生动态高分辨率切片与更大规模视觉主干，强化细小物体定位与空间关系推理。
7. **3DShape2VecSet / PointLLM / 3D-VLA**· [3DShape2VecSet 笔记](/papers/3dshape2vecset/) / [3D-VLA 笔记](/papers/3d-vla/)
   - 将二维图像块表征推广到三维点云与隐式向量集，直接赋予模型深度遮挡几何与三维目标坐标预测能力。

---

## 二、高层规划器与端到端 VLA 演进线

从“冻结 LLM 选技能”走向“视觉-语言-动作端到端训练”，核心矛盾始终是**开放世界语义知识保留**与**高频精细连续控制**之间的平衡。

1. **SayCan**（Ahn et al., CoRL 2022）· [站内笔记](/papers/saycan/) · [arXiv:2204.01691](https://arxiv.org/abs/2204.01691)
   - 用预训练技能价值函数 $V^\pi(s)$ 为 LLM 候选子任务提供物理可供性（Affordance）约束，解决纯语言模型输出不可执行指令的问题。
2. **Code-as-Policies**（Liang et al., ICRA 2023）· [站内笔记](/papers/code-as-policies/) · [arXiv:2209.07753](https://arxiv.org/abs/2209.07753)
   - 让代码大模型直接编写含循环、条件分支与 NumPy 几何计算的 Python 控制脚本组合感知与运动 API。
3. **PaLM-E**（Driess et al., ICML 2023）· [站内笔记](/papers/palm-e/) · [arXiv:2303.03378](https://arxiv.org/abs/2303.03378)
   - 将连续视觉特征与三维物体状态向量直接作为多模态 token 注入 562B 语言模型输出高层符号规划，但底层仍依赖独立控制器。
4. **RT-1**（Brohan et al., RSS 2023）· [站内笔记](/papers/rt-1/) · [arXiv:2212.06817](https://arxiv.org/abs/2212.06817)
   - 在 13 万条真机演示上确立“每维连续动作量化为 256 个离散 bin”的机器人 Transformer 控制基线。
5. **RT-2**（Brohan et al., CoRL 2023）· [站内笔记](/papers/rt-2/) · [arXiv:2307.15818](https://arxiv.org/abs/2307.15818)
   - 直接微调百亿级预训练 VLM 自回归输出动作 token，与通用图文数据联合共训（Co-training），首次在真机上展现组合语义推理（如“拿能当锤子用的物体”）。
6. **Octo**（Ghosh et al., RSS 2024）· [站内笔记](/papers/octo/) · [arXiv:2405.12213](https://arxiv.org/abs/2405.12213)
   - 93M/27M 轻量开源跨本体 Transformer 策略，在 Open X-Embodiment 上预训练并采用扩散动作头适配不同观测与动作空间。
7. **OpenVLA & OpenVLA-OFT**（Kim et al., CoRL 2024 / 2025）· [OpenVLA 笔记](/papers/openvla/) / [OpenVLA-OFT 笔记](/papers/openvla-oft/)
   - OpenVLA 用 DINOv2+SigLIP 与 Llama-2 7B 建立首个 7B 开源 VLA 标杆；后续 OFT 通过并行解码、动作分块与连续 $L_1$ 回归将推理吞吐提升数十倍并大幅拉高灵巧成功率。
8. **$\pi_0$ / $\pi_0\text{-FAST}$ / $\pi_{0.5}$**（Physical Intelligence, 2024–2025）· [π0 笔记](/papers/pi0/) / [π0-FAST 笔记](/papers/pi0-fast/) / [π0.5 笔记](/papers/pi05/)
   - $\pi_0$ 将 VLM 主干与独立的 300M Flow Matching 动作专家通过块因果注意力耦合，实现 50Hz 叠衣、装盒等高频灵巧控制；$\pi_0\text{-FAST}$ 引入离散余弦变换（DCT）频域动作编码加速自回归训练；$\pi_{0.5}$ 通过异构任务协同训练将泛化推进到全新家庭开放长时序家务。

---

## 三、连续动作生成、遥操作硬件与跨本体数据生态

1. **ACT / ALOHA & Mobile ALOHA**（Zhao et al., RSS 2023 / Fu et al., CoRL 2024）· [ACT/ALOHA 笔记](/papers/act-aloha/) / [Mobile ALOHA 笔记](/papers/mobile-aloha/)
   - 用条件变分自编码器（CVAE）一次预测未来 $k$ 步动作块（Action Chunking）配合时序加权融合，加上约 2 万美元开源主从双臂硬件，引爆精细双臂模仿学习。
2. **Diffusion Policy & 3D Diffusion Policy (DP3)**（Chi et al., RSS 2023 / Ze et al., RSS 2024）· [Diffusion Policy 笔记](/papers/diffusion-policy/) / [3D-DP 笔记](/papers/3d-diffusion-policy/)
   - 将滚动时域动作块生成建模为条件去噪扩散过程，解决多峰动作分布平均坍缩问题；DP3 进一步替换为紧凑单视角三维点云表征，显著降低演示样本需求。
3. **RDT-1B**（Liu et al., ICLR 2025）· [站内笔记](/papers/rdt-1b/) · [arXiv:2410.07864](https://arxiv.org/abs/2410.07864)
   - 面向双臂协作的 10 亿参数扩散 Transformer 基座模型，通过物理可解释的统一动作向量整合 46 个异构机器人数据集。
4. **UMI & DexCap**（Chi et al., RSS 2024 / Wang et al., RSS 2024）· [UMI 笔记](/papers/umi/) / [DexCap 笔记](/papers/dexcap/)
   - 手持夹爪配 GoPro 鱼眼相机（UMI）或便携动捕手套（DexCap），无需把笨重机械臂搬到现场即可在任意真实生活场景大规模采集可零样本迁移的操作轨迹。
5. **Open X-Embodiment & DROID**· [OXE 笔记](/papers/open-x-embodiment/) / [DROID 笔记](/papers/droid/)
   - OXE 汇集 22 家机构百万条跨本体轨迹；DROID 在 564 个真实场景用统一双目腕部/外部相机配置采集 7.6 万条高多样性 Franka 操作数据。
6. **HumanPlus & GR00T N1**· [HumanPlus 笔记](/papers/humanplus/) / [GR00T N1 论文 (arXiv:2503.14734)](https://arxiv.org/abs/2503.14734)
   - 将操作与全身运动控制推向双足人形机器人：结合单目人体姿态追踪、仿真强化学习底层全身平衡控制器与双系统视觉语言动作架构。

---

## 四、世界模型、射频穿透感知与空间声学

### 1. 世界模型与视频生成策略
- **World Models → DreamerV3 → DayDreamer**：[World Models](/papers/world-models-ha/) · [DreamerV3](/papers/dreamer-v3/) · [DayDreamer](/papers/daydreamer/) —— 压缩视觉观测到紧凑离散潜空间（RSSM），在潜空间想象 rollout 中训练策略，使四足机器人在真机上仅用约 1 小时交互即可学会行走。
- **Genie → UniSim → Cosmos → Cosmos Policy**：[Genie](/papers/genie/) · [UniSim](/papers/unisim/) · [Cosmos](/papers/cosmos-world-foundation/) · [Cosmos Policy](/papers/cosmos-policy/) —— 从海量视频学习条件时空生成模拟器与潜在动作，并将物理感知视频基座微调为机器人闭环控制策略。

### 2. 毫米波雷达与 Wi-Fi 非视觉空间感知
- **milliMap → PanoRadar → CartoRadar (RF-SLAM)**：[milliMap](/papers/millimap/) · [PanoRadar](/papers/panoradar/) · [CartoRadar](/papers/rf-slam/) —— 攻克毫米波衍射、多径幽灵反射与低角分辨率难题，在浓烟与黑暗室内构建近激光雷达精度的二维/三维环境地图。
- **RF-Pose → mmCLIP → mmNorm**：[RF-Pose](/papers/rf-pose-through-wall/) · [mmCLIP](/papers/mmclip/) · [mmNorm](/papers/nlos-mmwave/) —— 从穿墙人体骨架追踪，走向开放词汇毫米波动作识别与非视距遮挡物体表面法向三维重建。

### 3. 具身听觉、语音前端与分布式声学阵列
- **Whisper & VLAS**：[Whisper](/papers/whisper/) · [VLAS](/papers/vlas/) —— 从大规模弱监督抗噪语音识别前端到语音直通端到端 VLA 策略。
- **Proactive Hearing → NeuralAids → Acoustic Swarms**：[Proactive Hearing](/papers/proactive-hearing/) · [NeuralAids](/papers/neuralaids/) · [Acoustic Swarms](/papers/acoustic-swarms/) —— 覆盖会话轮替驱动的主动目标声源放大、毫瓦级超低延迟助听端侧神经网络，以及微型麦克风机器人群自组织空间声源分离。
