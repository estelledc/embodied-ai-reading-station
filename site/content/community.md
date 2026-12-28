---
title: "技术博客、学术会议与研究者追踪清单"
order: 5
intro: "高信噪比的具身智能与机器人学习一手技术博客、核心顶会时间表、实验室主页及代表性学者公开演讲索引。"
---

具身智能迭代极快，但每日追刷碎片化社交媒体极易淹没在营销演示视频里。判断一项工作是否有实质技术增量，最高效的信源是**一线实验室的技术长文、顶会录用论文列表与核心研究者的系统课程/长访谈**。

本页按信源密度整理出值得长期保留的追踪入口。

---

## 一、深度技术博客（适合精读机制与实验复盘）

1. **BAIR Blog（UC Berkeley AI Research）**：<https://bair.berkeley.edu/blog/>
   - 机器人学习与强化学习领域最重要的一手实验室博客（Sergey Levine、Pieter Abbeel、Ken Goldberg、Jitendra Malik 等课题组常在此发布新论文背后的设计取舍与失败教训）。
2. **Lil'Log（Lilian Weng）**：<https://lilianweng.github.io/>
   - 数学推导与文献脉络极其严密的长文综述。推荐优先阅读 *What are Diffusion Models?* 与 *LLM Powered Autonomous Agents*，对理解扩散策略与具身规划器非常有帮助。
3. **Physical Intelligence Research Blog**：<https://www.physicalintelligence.company/>
   - $\pi_0$、$\pi_0\text{-FAST}$、$\pi_{0.5}$ 与知识隔离（Knowledge Insulation）系列技术报告的一手发布处，聚焦跨本体灵巧操作数据与训练工程细节。
4. **Andrej Karpathy Blog & Zero to Hero**：<https://karpathy.ai/>
   - 建立神经网络反向传播、Transformer 训练动态与自动驾驶/机器人“Software 2.0”直觉的经典工程教材。
5. **Ahead of AI（Sebastian Raschka）**：<https://magazine.sebastianraschka.com/>
   - 每月系统梳理大模型架构变体、微调效率与多模态后训练技术的工程向长文。
6. **Distill.pub（交互式可视化经典存档）**：<https://distill.pub/>
   - 虽已停止更新，但关于注意力机制、特征可视化与图神经网络的交互式文章仍是理解内部表征的标杆。

---

## 二、核心学术会议与论文筛选入口

不必每天通刷 arXiv 全量列表，围绕以下四个机器人与机器学习核心顶会的放榜与开源窗口定期检索即可：

| 会议简称 | 全称与领域定位 | 常规论文公开时间窗口 | 重点关注方向 |
|---|---|---|---|
| **RSS** | *Robotics: Science and Systems* | 每年 5–7 月 | 算法与物理硬件结合最紧密的机器人顶会（Diffusion Policy、UMI、$\pi_0$ 相关团队高频发表处） |
| **CoRL** | *Conference on Robot Learning* | 每年 9–11 月 | 机器人学习专精顶会，集中展示 VLA、模仿学习、Sim-to-Real 与跨本体数据集（如 OXE） |
| **ICRA / IROS** | *IEEE Robotics and Automation / Intelligent Robots* | 每年 5 月 / 10 月 | 涵盖机械本体设计、运动学/动力学控制、SLAM、毫米波/触觉传感器融合的综合机器人大会 |
| **NeurIPS / ICLR / ICML / CVPR** | 机器学习与计算机视觉四大顶会 | 全年分布（5 月、7 月、12 月） | VLM 视觉基座、三维点云/高斯溅射表征、世界模型（Dreamer/Genie）与评测基准（Datasets & Benchmarks Track） |

**日常低噪筛选工具**：
- **Hugging Face Daily Papers**（<https://huggingface.co/papers>）：按社区研究者热度聚合近期开源代码与权重的多模态/机器人论文。
- **中文技术编译参考**：PaperWeekly、机器之心、OpenRobotLab（重点看附带 arXiv 链接与开源仓库地址的论文解读，遇到感兴趣的题目直接调阅原文图表）。

---

## 三、代表性课题组、学者与公开课/长访谈

以下学者及其实验室构成了站内多条技术主线的主要源头：

### 1. 机器人策略学习、模仿学习与 VLA 基础模型

- **Sergey Levine（UC Berkeley / Physical Intelligence）**
  - 主线贡献：端到端视觉运动控制、离线强化学习、Open X-Embodiment、Octo、$\pi_0 / \pi_{0.5}$。
  - 核心课程：UC Berkeley **CS 285 Deep Reinforcement Learning**。
- **Chelsea Finn（Stanford / Physical Intelligence）**
  - 主线贡献：元学习（MAML）、低成本双臂遥操作与动作分块（[ACT/ALOHA](/papers/act-aloha/)、[Mobile ALOHA](/papers/mobile-aloha/)）、[UMI](/papers/umi/)、BridgeData。
  - 核心课程：Stanford **CS 330 Deep Multi-Task and Meta Learning**（[ICML 2024 特邀报告 *What robots have taught me about ML*](https://icml.cc/virtual/2024/invited-talk/35253) 值得精听）。
- **Pieter Abbeel（UC Berkeley / Covariant）**
  - 主线贡献：学徒学习与逆强化学习、机器人强化学习工业拣选落地，主持专业播客 **The Robot Brains**（<https://www.therobotbrains.ai/>）。
- **Russ Tedrake（MIT CSAIL / Toyota Research Institute）**
  - 主线贡献：欠驱动动力学控制、李雅普诺夫稳定分析与生成式操作策略（[Diffusion Policy](/papers/diffusion-policy/) 核心合作团队）。
  - 核心课程：MIT **6.832 Underactuated Robotics**（<https://underactuated.csail.mit.edu/>）。

### 2. 三维空间感知、物理仿真与世界模型

- **Fei-Fei Li（Stanford / World Labs）**：空间智能（Spatial Intelligence）与家庭长时序操作评测基准（[BEHAVIOR-1K](/papers/behavior-1k/)）。
- **Hao Su 苏昊（UC San Diego）**：可交互关节物体三维仿真平台 [SAPIEN](/papers/sapien/) 与 GPU 并行操作基准 ManiSkill 系列。
- **Dieter Fox（University of Washington / NVIDIA Robotics）**：RGB-D SLAM、6D 物体位姿估计、NVIDIA Isaac 仿真与人形基础模型生态。
- **Danijar Hafner / Yann LeCun**：潜空间世界模型两条代表路线——[DreamerV3](/papers/dreamer-v3/)（RSSM 想象强化学习）与 JEPA / V-JEPA（非生成式联合嵌入预测架构）。
- **国内代表性具身研究团队**：
  - 北京大学王鹤课题组（EPIC Lab，三维可动部件感知 GAPartNet、合成数据 Sim-to-Real 与商业场景人形操作）：<https://hughw19.github.io/>
  - 上海交通大学卢策吾课题组（MVIG，抓取位姿估计 GraspNet、灵巧操作与大规模真机数据）
  - 清华大学 TSAIL 朱军团队（双臂扩散基础模型 [RDT-1B](/papers/rdt-1b/)）与清华大学许华哲、高阳等机器人学习实验室

---

## 四、高效跟进文献的三个实用习惯

1. **看演示视频先问评测条件**：看到机器人叠衣服或做饭视频时，立刻去原论文查三件事——是**遥操作回放还是自主闭环（Autonomous）**？是 **1x 真实速度还是倍速快放**？在未见物体位置与光照下的**多轮平均成功率（如 20 trials）是多少**？
2. **沿着基准对比表往回追**：读新论文时重点看 Experiment 章节选了哪几个 Baseline（例如 ACT、DP3、OpenVLA、$\pi_0$），用站内 [11 个技术主题对比表](/topics/) 或全文搜索 `/` 对比它们在输入模态与动作头上的差异。
3. **跑通最小代码验证假设**：对某个模块（如 6D 旋转正交化、Action Chunking 时序加权融合或 Flow Matching 欧拉积分）有疑惑时，花 30 分钟写 50 行 PyTorch 张量测试脚本验证输入输出，比连刷十篇公众号转述更管用。
