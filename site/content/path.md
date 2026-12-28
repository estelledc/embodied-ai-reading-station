---
title: "30 天核心路径 + 5 天可选扩展"
order: 5
intro: "按前置依赖排列的具身智能精读路线：30 天核心（25 篇主干论文 + 5 个复盘日）打通 VLM、VLA、扩散策略与世界模型，另附 5 天多模态与无线/声学感知扩展。"
---

> **三条学习路线如何选择？** 本页提供 **30 天核心 + 5 天可选任务扩展**（适合按天推进代表论文）；[22 章系统教程](/guide/) 按技术模块从零推导输入输出与公式（适合先建立原理框架再查论文）；[11 个技术主题页](/topics/) 按方向列出入门三篇（适合针对特定子问题检索）。Day 31–35 属于可选扩展，不计入 30 天核心进度。

> **本地勾选追踪**：下方 Day 1–30 表格自带勾选框，每日完成状态保存在当前浏览器 `localStorage` 中，可在首页随时导出 JSON 备份。Day 31–35 为可选扩展，不计入 30 天核心进度。

## 前置准备与使用建议

- 具备基础 Python 阅读能力，了解矩阵乘法、偏导数与条件概率即可起步；遇到陌生公式符号可随时查阅 [Math Primer](/learn/math-primer/) 与 [Glossary](/glossary/)。
- 已经熟悉视觉-语言模型（CLIP / LLaVA）的读者，可直接从 **Week 2（Day 8）** 切入机器人策略主线。

## Week 1 · 视觉与语言对齐基座（VLM）

所有现代视觉-语言-动作（VLA）模型都以预训练 VLM 作为感知与语义编码前端。第一周先把“像素块怎样与文本词元对齐并送进大语言模型”搞清楚。

| Day | 论文 | 核心机制与关注点 |
|---|---|---|
| 1 | [CLIP](/papers/clip/) | 双塔对称 InfoNCE 对比损失：如何把图像与文本映射到同一单位超球面 |
| 2 | [BLIP](/papers/blip/) | CapFilt 数据自举：如何清洗海量网络弱标注图文噪声并统一理解与生成 |
| 3 | [BLIP-2](/papers/blip-2/) | Q-Former 瓶颈桥接：用 32 个可学习查询向量连接冻结 ViT 与冻结 LLM |
| 4 | [LLaVA](/papers/llava/) | 视觉指令微调：线性/MLP 投影直接拼接视觉 token 与 GPT 生成多轮指令数据 |
| 5 | [Flamingo](/papers/flamingo/) | Perceiver Resampler + 门控交叉注意力：处理任意长度图文/视频交错少样本输入 |
| 6 | [SigLIP](/papers/siglip/) | 成对二分类 Sigmoid 损失替代全局 Softmax，消除大 batch 跨卡归一化瓶颈 |
| 7 | 复盘 + 查漏 [Glossary](/glossary/) | 对比双塔检索式 VLM（CLIP/SigLIP）与自回归生成式 VLM（LLaVA）的输入输出差异 |

## Week 2 · 从高层任务规划到端到端 VLA

第二周追踪大模型进入机器人控制的两条演进线：先看冻结 LLM 做高层技能编排（Planning），再看视觉-语言主干直接端到端输出机器人控制指令（VLA）。

| Day | 论文 | 核心机制与关注点 |
|---|---|---|
| 8 | [RT-1](/papers/rt-1/) | 256-bin 离散动作词元化 + FiLM 视觉语言融合 + TokenLearner 实时推理压缩 |
| 9 | [SayCan](/papers/saycan/) | 语言先验概率 $\times$ 价值函数物理可供性（Affordance），过滤环境不可行指令 |
| 10 | [Code-as-Policies](/papers/code-as-policies/) | 让 LLM 直接生成带循环与几何运算的 Python 控制代码调用感知/运动 API |
| 11 | [RT-2](/papers/rt-2/) | 将百亿参数预训练 VLM 直接微调输出动作字符串，通过图文共训保留开放世界语义推理 |
| 12 | [OpenVLA](/papers/openvla/) | DINOv2（空间几何）+ SigLIP（语义）双视觉编码器与 Llama-2 7B 开源 VLA 训练配方 |
| 13 | [π0](/papers/pi0/) | VLM 主干耦合独立 Flow Matching 动作专家头，从离散 token 迈向 50Hz 高频连续控制 |
| 14 | 复盘 + 对照 [VLA 主题页](/topics/vla/) | 横向对比离散动作 token（RT-2/OpenVLA）与连续流匹配（$\pi_0$）的精度及推理时延代价 |

## Week 3 · 模仿学习硬件、跨本体数据与扩散策略

机器人在接触丰富的精细操作中最怕两件事：行为克隆累积误差与多峰动作平均坍缩。第三周从理论纠偏、低成本数据采集硬件一直读到扩散动作生成。

| Day | 论文 | 核心机制与关注点 |
|---|---|---|
| 15 | [DAgger](/papers/dagger/) | 行为克隆 $O(T^2)$ 分布偏移误差来源与在线交互专家标注的线性误差上界 |
| 16 | [ACT/ALOHA](/papers/act-aloha/) | 低成本双臂主从遥操作硬件 + CVAE 动作分块（Action Chunking）+ 时序指数加权集成 |
| 17 | [UMI](/papers/umi/) | 手持夹爪 + GoPro 鱼眼视觉 SLAM 野外无本体数据采集与推理延迟补偿 |
| 18 | [Open X-Embodiment](/papers/open-x-embodiment/) | 22 种机器人构型的坐标系/动作空间对齐规范与跨本体正向迁移实验证据 |
| 19 | [Diffusion Policy](/papers/diffusion-policy/) | 滚动时域（Receding Horizon）条件动作去噪扩散：彻底解决多峰动作均值坍缩 |
| 20 | [3D Diffusion Policy](/papers/3d-diffusion-policy/) | 单视角稀疏三维点云编码 + 扩散策略：显著提升视角与背景变化下的样本效率 |
| 21 | 复盘 + 对照 [Imitation 主题页](/topics/imitation/) | 梳理“采集硬件 → 数据格式 → 动作分块 → 扩散/流匹配生成”的完整操作策略栈 |

## Week 4 · 世界模型、并行物理仿真与跨模态感知

第四周补齐闭环训练与部署基建：潜空间动力学预演、GPU 万级环境并行仿真，以及触觉/音频等多模态统一表征。

| Day | 论文 | 核心机制与关注点 |
|---|---|---|
| 22 | [World Models](/papers/world-models-ha/) | VAE 视觉压缩 + MDN-RNN 潜空间动态预测 + 极简线性控制器进化 |
| 23 | [Dreamer V3](/papers/dreamer-v3/) | Symlog 数值缩放、离散潜变量 RSSM 与固定超参跨 150+ 任务想象强化学习 |
| 24 | [Genie](/papers/genie/) | 时空向量量化 + 潜在动作模型（LAM）：从无动作标注视频中自监督挖掘可控制自由度 |
| 25 | [Habitat](/papers/habitat/) | 高帧率三维室内扫描场景导航与交互仿真架构设计 |
| 26 | [Isaac Gym](/papers/isaac-gym/) | 物理引擎张量与策略网络全程驻留 GPU 显存，数十分钟跑完腿足机器人多年交互经验 |
| 27 | [ImageBind](/papers/imagebind/) | 以图像为公共桥接锚点，将文本、音频、深度、热成像与 IMU 嵌入对齐至同一空间 |
| 28 | [Whisper](/papers/whisper/) | 68 万小时多任务弱监督音频训练，构建高鲁棒零样本语音指令前端 |
| 29 | 复盘 + 对照 [11 个技术主题对比表](/topics/) | 横向梳理 VLM、VLA、扩散策略、世界模型与仿真器的输入输出接口差异 |
| 30 | 闭卷画出全栈系统框图 | 在纸上默写从传感器输入到电机控制量的三类主流架构并核对各自失效边界 |

完成 Day 1–30 后，30 天核心路线即告收官。若还希望了解三维隐式表征、视频世界模型策略、毫米波穿透建图与端侧空间声学方向，可继续选读下方 5 天扩展（不计入 30 天核心进度）。

## 可选任务扩展 · Day 31–35

每天 2 篇，集中覆盖三维形状集表征、视频世界模型转控制策略、听觉/触觉增强 VLA、毫米波雷达非视距三维感知与端侧声学分离。

| Day | 论文 | 核心机制与关注点 |
|---|---|---|
| 31 | [3DShape2VecSet](/papers/3dshape2vecset/) | 用交叉注意力把三维点云编码为定长潜在向量集，支撑高保真三维形状条件扩散生成 |
| 31 | [Cosmos Policy](/papers/cosmos-policy/) | 将大规模预训练视频世界基座模型适配为预测未来状态与机械臂动作的控制策略 |
| 32 | [VLAS](/papers/vlas/) | 将语音指令与环境音频编码直接融进 VLA 主干，配合声纹检索支持个性化语音操作 |
| 32 | [MLA](/papers/mla/) | 多感官（RGB + 三维点云 + 触觉力反馈）对齐注入语言-动作策略的协同训练机制 |
| 33 | [CartoRadar (RF-SLAM)](/papers/rf-slam/) | 旋转毫米波雷达结合不确定性感知特征过滤多径伪影，在浓烟遮挡室内实现厘米级三维建图 |
| 33 | [mmCLIP](/papers/mmclip/) | 将毫米波雷达时空回波特征对齐至 CLIP 文本语义空间，实现零样本人体动作与姿态识别 |
| 34 | [mmNorm (NLOS mmWave)](/papers/nlos-mmwave/) | 先从毫米波镜面反射回波估计局部表面法向量，再重建纸箱遮挡背后的非视距三维物体形状 |
| 34 | [Proactive Hearing](/papers/proactive-hearing/) | 利用双耳耳机监测用户自身发声与对话轮替时序，无需预先注册声纹即可锁定并增强交谈对象语音 |
| 35 | [NeuralAids](/papers/neuralaids/) | 面向毫瓦级助听器芯片的超低延迟（亚毫秒至数毫秒级）轻量化深度语音增强架构 |
| 35 | [Acoustic Swarms](/papers/acoustic-swarms/) | 多个微型轮式麦克风机器人通过声学测距自组织展开阵列孔径，完成同桌多人声源空间分离 |

## 每周自检方法

每读完一周，合上页面，挑本周最核心的一篇论文在纸上默写三件事：
1. **输入与输出到底是什么**（每个张量的维度、物理单位与采样频率）；
2. **最关键的一条公式或模块解决了前人哪个具体崩坏场景**；
3. **这个方法拿什么工程代价（时延、算力、标定、硬件成本）换来了性能提升**。

写不出来的环节，直接回到对应笔记或 [22 章系统教程](/guide/) 查证补齐。
