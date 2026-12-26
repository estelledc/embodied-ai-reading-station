---
title: "领域核心综述文献导引"
order: 3
intro: "精选 8 篇覆盖具身智能全景、VLA 架构分类、真机部署瓶颈、世界模型与互联网视频学习的代表性英文综述，标明各自侧重点与建议精读章节。"
---

进入一个快速演进的子领域时，先读 1–2 篇分类清晰的高质量综述（Survey），能快速看清不同技术流派的分水岭，避免把局部技巧当成全局主线。

以下 8 篇综述发表或持续更新于 2024–2025 年，按“全景概览 → VLA 架构深拆 → 世界模型与数据瓶颈”排列，并附上每篇最具参考价值的图表与章节定位。站内同样收录了多篇综述的单篇精读笔记（如 [Robotics Foundation Models Survey](/papers/robotics-foundation-models-survey/)、[VLA Manipulation Survey](/papers/vla-manipulation-survey/)、[Efficient VLA Survey](/papers/efficient-vla-survey/)），可相互对照阅读。

---

## 一、建立全局坐标（首选前两篇）

### 1. 具身智能四层技术栈全景综述

| 项目 | 信息 |
|---|---|
| 标题 | *Aligning Cyber Space with Physical World: A Comprehensive Survey on Embodied AI* |
| 作者 | Yang Liu, Weixing Chen, Yongjie Bai et al. |
| 年份与链接 | 2024–2025 · [arXiv:2407.06886](https://arxiv.org/abs/2407.06886) |
| 建议重点章节 | 第 1 章问题定义、第 2 章具身感知（2D/3D 主动视觉）、第 5 章仿真平台与数据集总表 |

**核心脉络**：围绕“数字空间大模型如何与连续物理世界对齐”，将具身系统拆分为**具身感知、具身交互、具身智能体（LLM/世界模型规划）与 Sim-to-Real 迁移**四大模块。第 5 章汇总的主流物理仿真器特性对比表（渲染质量、刚体/柔性体/流体支持能力、传感器类型）适合长期作为选型工具表查阅。

### 2. VLA 视觉-语言-动作模型分类谱系

| 项目 | 信息 |
|---|---|
| 标题 | *A Survey on Vision-Language-Action Models for Embodied AI* |
| 作者 | Yueen Ma, Zixing Song et al. |
| 年份与链接 | 2024–2025 · [arXiv:2405.14093](https://arxiv.org/abs/2405.14093) |
| 建议重点章节 | 第 2–3 章架构分类树（高层语义规划 vs 底层控制策略 vs 端到端统一模型） |

**核心脉络**：清晰厘清了“LLM 做高层任务规划 + 独立底层控制器”（如 [SayCan](/papers/saycan/)）与“单一视觉语言主干直接输出动作”（如 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/)）两类架构的边界、多模态特征融合位置及预训练—微调范式。

---

## 二、VLA 架构细节、操作专精与真机落地

### 3. 机器人基础模型早期体系化导论

| 项目 | 信息 |
|---|---|
| 标题 | *A Survey on Robotics with Foundation Models: toward Embodied AI* |
| 作者 | Zhiyuan Xu, Kun Wu et al. |
| 年份与链接 | 2024 · [arXiv:2402.02385](https://arxiv.org/abs/2402.02385) |
| 建议重点章节 | 机械臂操作（Manipulation）与导航（Navigation）分任务方法对比表 |

**核心脉络**：按机器人经典任务切分，逐项说明视觉基础模型（SAM、CLIP、DINO）与大语言模型分别替换了传统机器人流水线（感知分割 → 状态估计 → 运动规划 → 轨迹跟踪）中的哪一块组件，以及尚未能替换的高频力控环节。

### 4. 面向真实世界部署的 VLA 工程审视

| 项目 | 信息 |
|---|---|
| 标题 | *Vision-Language-Action Models for Robotics: A Review Towards Real-World Applications* |
| 作者 | Kento Kawaharazuka et al. |
| 年份与链接 | 2025 · [arXiv:2510.07077](https://arxiv.org/abs/2510.07077) |
| 建议重点章节 | 遥操作硬件选型、控制频率与推理延迟矛盾、真机安全与故障恢复章节 |

**核心脉络**：跳出单纯刷仿真榜单的视角，直指真机落地时的硬约束：7B 模型推理时延（百毫秒级）如何与高频闭环控制匹配、异构机械臂坐标系如何标定、长时序任务执行出错后如何检测并自恢复。

### 5. VLA 模块解剖、里程碑与五大未解瓶颈

| 项目 | 信息 |
|---|---|
| 标题 | *An Anatomy of Vision-Language-Action Models: From Modules to Milestones and Challenges* |
| 作者 | Chao Xu et al. |
| 年份与链接 | 2025 · [arXiv:2512.11362](https://arxiv.org/abs/2512.11362) |
| 建议重点章节 | 动作表示对比（离散 bin / 频域 token / 扩散专家头）与五大核心挑战 |

**核心脉络**：把任意 VLA 拆解为视觉编码器、跨模态投影、语言主干与动作解码头四个标准零件，对比各零件不同设计对空间精度、推理速度与灾难性遗忘（微调后丢失通用语义）的影响。

### 6. 基于大 VLM 改造的机械臂操作 VLA 专论

| 项目 | 信息 |
|---|---|
| 标题 | *Large VLM-based Vision-Language-Action Models for Robotic Manipulation* |
| 作者 | Rui Shao, Wei Li et al. |
| 年份与链接 | 2025 · [arXiv:2508.13073](https://arxiv.org/abs/2508.13073) · 站内笔记：[vla-manipulation-survey](/papers/vla-manipulation-survey/) |
| 建议重点章节 | 单体端到端（Monolithic）与分层/双系统（Hierarchical / Dual-System）架构对比表 |

**核心脉络**：专门针对机械臂精细操作，对比“单一大模型直接出动作”与“慢速 VLM 语义推理（System 2）+ 快速扩散/流匹配动作专家（System 1）”的优劣与实验表现。

---

## 三、世界模型与无标签视频学习

### 7. 具身世界模型专题综述

| 项目 | 信息 |
|---|---|
| 标题 | *A Comprehensive Survey on World Models for Embodied AI* |
| 作者 | Xinqing Li, Xin He et al. |
| 年份与链接 | 2025 · [arXiv:2510.16732](https://arxiv.org/abs/2510.16732) |
| 建议重点章节 | 潜空间动力学模型（RSSM/JEPA）vs 像素级视频生成世界模型对比、世界模型耦合策略的三种接口 |

**核心脉络**：梳理了从 [World Models](/papers/world-models-ha/)、[DreamerV3](/papers/dreamer-v3/) 的紧凑潜空间动态预测，到 [Genie](/papers/genie/)、[UniSim](/papers/unisim/)、[Cosmos](/papers/cosmos-world-foundation/) 的大规模视频生成模拟器的演进路径，并分析“像素好看但物理接触失真（幻觉穿透）”这一核心瓶颈。

### 8. 从互联网人类视频学习通用机器人技能

| 项目 | 信息 |
|---|---|
| 标题 | *Towards Generalist Robot Learning from Internet Video* |
| 作者 | Robert McCarthy et al. |
| 年份与链接 | 2024–2025 · [arXiv:2404.19664](https://arxiv.org/abs/2404.19664) |
| 建议重点章节 | 缺少动作标签（Action-free）与人手-机械臂形态鸿沟（Embodiment Gap）的五类桥接方案 |

**核心脉络**：正面回答“真机遥操作数据太贵，能否直接用海量人类第一视角操作视频（如 Ego4D / Epic-Kitchens）训练机器人”：系统对比了视觉表征预训练、光流/关键点轨迹提取、潜在动作空间（Latent Actions）与视频生成奖励函数四条技术路线的得失。

---

## 四、主流综述未覆盖、本站单独设专题的两个感知方向

绝大多数具身综述默认机器人的外感受器只有 RGB(-D) 摄像头。针对烟雾遮挡、非视距（NLOS）与人机语音交互等真实场景，本站额外整理了两个跨学科技术主题：

- **射频感知与三维空间建图（[Topic VIII](/topics/rf/)）**：利用毫米波雷达与 Wi-Fi 信号实现穿烟建图（[milliMap](/papers/millimap/)、[CartoRadar](/papers/rf-slam/)）、近激光雷达点云成像（[PanoRadar](/papers/panoradar/)）与非视距表面重建（[mmNorm](/papers/nlos-mmwave/)）。
- **听觉智能与空间声学交互（[Topic IX](/topics/auditory/)）**：覆盖弱监督语音基座（[Whisper](/papers/whisper/)）、主动会话声源增强（[Proactive Hearing](/papers/proactive-hearing/)）、超低功耗端侧降噪（[NeuralAids](/papers/neuralaids/)）与自组织麦克风机器人阵列（[Acoustic Swarms](/papers/acoustic-swarms/)）。
