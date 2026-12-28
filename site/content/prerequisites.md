---
title: "先修知识与开源课程地图"
order: 1
intro: "阅读具身智能论文所需的编程工具栈、按需补课顺序与筛选后的公开课程资源（数学公式推导见 Guide Ch03 与 Math Primer）。"
---

阅读具身智能论文不必先把所有数学与控制本科课修完再起步。最省时间的策略是**按需补齐最小前置**：数学公式推导与手算算例直接看 [Guide Ch03: 数学与系统前置底盘](/guide/ch03-prerequisites/)，高频符号查 [Math Primer 速查表](/learn/math-primer/)；本页聚焦**工程工具栈、交互直觉与精选公开课**。

---

## 一、最小编程与实验工具栈

如果除了读论文，还希望跑通仿真评测或微调开源策略，按以下四步配置工程环境：

1. **Python / NumPy 与张量形状追踪**：能看清多模态模型里每一层的张量维度变化，就能读懂绝大多数架构图：

```python
import torch

# Batch=2, 256 个视觉 patch, 编码维度 1024 -> 投影到 LLM 隐藏维度 4096
visual_tokens = torch.randn(2, 256, 1024)
projector = torch.nn.Sequential(
    torch.nn.Linear(1024, 4096),
    torch.nn.GELU(),
    torch.nn.Linear(4096, 4096),
)
llm_inputs = projector(visual_tokens)
assert llm_inputs.shape == (2, 256, 4096)
```

2. **PyTorch 与梯度优化直觉**：理解 `Dataset / DataLoader`、`nn.Module`、`autograd` 与 `bf16/fp16` 混合精度。若对学习率与收敛稳定性缺少直觉，可在下方交互沙盒中切换 **Learning rate**（对比 `0.03` 与 `1.0`）并观察决策边界与损失曲线：

<div class="sandbox-wrap">
<iframe src="https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.92681&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false" loading="lazy"></iframe>
<div class="sandbox-caption">↑ 调整 Learning rate 与隐藏层结构，观察分类决策边界与损失曲线演化</div>
</div>

3. **Hugging Face 生态与 LeRobot**：熟悉 `transformers` 权重加载及 `lerobot` 数据集（`LeRobotDataset`）与策略训练 CLI（环境与显存门槛见 [实战教程](/learn/tutorials/) 与 [LeRobot 笔记](/papers/lerobot/)）。
4. **物理仿真环境**：桌面操作常用 MuJoCo、ManiSkill 3（SAPIEN）与 Robosuite；四足/人形强化学习常用 NVIDIA Isaac Lab 与 MuJoCo Playground。

---

## 二、按需延后补充的进阶专题

以下内容**不必在读第一篇 VLA 论文前死磕**，遇到对应主题时再定向补齐：

| 进阶模块 | 何时再补 | 站内衔接入口 |
|---|---|---|
| 刚体运动学、正逆运动学（FK/IK）与 $SE(3)$ 旋转表示 | 读末端位姿控制、UMI 坐标变换或 Sim-to-Real 时 | [Guide Ch03 §2](/guide/ch03-prerequisites/)、[Math Primer](/learn/math-primer/) |
| 条件扩散模型（DDPM/DDIM）与流匹配（Flow Matching） | 读 Diffusion Policy、3D-DP、$\pi_0$ 时 | [Guide Ch13](/guide/ch13-diffusion-policy/)、[Math Primer](/learn/math-primer/) |
| 马尔可夫决策过程、PPO / SAC 与离线强化学习 | 读 SayCan 价值函数、DreamerV3 或腿足运控时 | [Guide Ch16](/guide/ch16-rl-basics/)、[Math Primer](/learn/math-primer/) |
| FMCW 毫米波雷达测距测角与麦克风阵列波束成形 | 读射频穿透建图（VIII）或听觉空间声学（IX）主题时 | [Guide Ch19](/guide/ch19-rf-perception/)、[Guide Ch20](/guide/ch20-auditory/) |

---

## 三、精选公开课与开源学习索引

### 1. 系统公开课（视频 + 讲义代码）

- **3Blue1Brown《线性代数的本质》**：<https://www.3blue1brown.com/topics/linear-algebra>（建立向量、矩阵变换与特征空间几何直觉）。
- **《动手学深度学习 v2》（李沐）**：<https://zh-v2.d2l.ai/>（PyTorch 实战教材，配套论文精读重点看 Transformer、ViT、CLIP）。
- **《生成式 AI 导论》与《机器学习》（李宏毅，台大）**：快速建立自回归生成、扩散模型与微调对齐的计算图直觉。
- **《强化学习纲要》（周博磊）**：<https://github.com/zhoubolei/introRL>（从 MDP、Q-Learning 到策略梯度与 PPO 结构清晰）。
- **UC Berkeley CS 285 Deep Reinforcement Learning（Sergey Levine）**：深度强化学习、模仿学习与离线 RL 核心研究生课。
- **MIT 6.832 Underactuated Robotics（Russ Tedrake）**：<https://underactuated.csail.mit.edu/>（免费在线教材与交互 Notebook，讲透接触动力学、轨迹优化与策略控制）。

### 2. 开源路线与代码索引

- **Embodied-AI-Guide**：<https://github.com/TianxingChen/Embodied-AI-Guide>（按基础、仿真器、操作算法与真机平台整理的中文开源索引）。
- **Datawhale `every-embodied`**：<https://github.com/datawhalechina/every-embodied>（具身感知、规划与控制入门实验教程）。
- **Awesome-Embodied-Robotics-and-Agent**：<https://github.com/zchoi/Awesome-Embodied-Robotics-and-Agent>（硬件本体、软件栈、数据集与评测基准清单）。
- **迁移学习简明手册（王晋东）**：<https://github.com/jindongwang/transferlearning>（理解视觉与动力学域适应、Sim-to-Real 的基础参考）。

> 准备就绪后，可直接前往 [Guide Ch01: 为什么需要具身智能](/guide/ch01-why-embodied-ai/) 或 [30+5 学习路径](/learn/path/) 开始正篇学习。
