---
title: "先修知识与开源课程地图"
order: 1
intro: "阅读具身智能论文所需的数学、深度学习与工具链分级清单，附带经过筛选的公开课程与开源代码仓库。"
---

阅读具身智能论文并不需要先把所有数学系与控制系本科课程修完，再开始看第一篇文献。更高效的做法是**按需补齐最小前置集合**：先把线性代数张量运算、梯度优化和 Transformer 自注意力机制摸清，其余专业工具（如刚体李群变换、强化学习策略梯度、声学/雷达信号处理）读到对应主题时再定向查补。

---

## 一、最小必备数学与深度学习基础

### 1. 向量、矩阵与高维张量

- **向量与余弦相似度**：图像局部特征、词元语义与关节状态在网络内部都表示为实数向量 $x \in \mathbb{R}^d$。两个单位归一化向量的内积 $u^\top v = \cos\theta$ 衡量方向一致性，这是 [CLIP](/papers/clip/)、[SigLIP](/papers/siglip/) 等跨模态对齐模型的度量基础。
- **矩阵乘法与张量形状（Shape）**：线性层 $Y = X W + b$ 要求输入最后一维与权重第一维严格相等（如 $(B, N, 1024) \times (1024, 4096) \to (B, N, 4096)$）。能顺畅追踪张量每一维的变化，就能看懂绝大多数多模态融合架构图。
- **推荐直观教材**：3Blue1Brown《线性代数的本质》（<https://www.3blue1brown.com/topics/linear-algebra>）。

### 2. 偏导数、梯度与反向传播优化

- **损失函数（Loss）与梯度下降**：损失函数 $\mathcal{L}(\theta)$ 量化当前网络输出与目标分布（或专家演示动作）之间的差距。梯度 $\nabla_\theta \mathcal{L}$ 给出多维参数空间中损失上升最快的方向，优化器（如 AdamW）沿负梯度方向迭代更新权重。
- **学习率与收敛稳定性**：步长过大会跨过极小值谷底导致损失震荡发散；步长过小则收敛极慢。可在下方交互式 TensorFlow Playground 中调整左上角 **Learning rate**（对比 `0.03` 与 `1.0`）并点击播放，直接观察右下角训练/测试损失曲线的收敛与发散行为：

<div class="sandbox-wrap">
<iframe src="https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.92681&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false" loading="lazy"></iframe>
<div class="sandbox-caption">↑ 调整 Learning rate 与隐藏层结构，观察分类决策边界与损失曲线演化</div>
</div>

### 3. Token 化、自注意力与多模态对齐

- **词元与图像块（Patch Token）**：文本按子词切分为离散 token ID；图像在 Vision Transformer（ViT）中按固定像素网格（如 $14 \times 14$）切块并线性映射为连续视觉 token；连续动作既可以按区间离散成 256 个分桶 token（[RT-1](/papers/rt-1/)、[OpenVLA](/papers/openvla/)），也可以保持连续实数张量由扩散/流匹配网络生成（[Diffusion Policy](/papers/diffusion-policy/)、[π0](/papers/pi0/)）。
- **注意力机制（Attention）**：通过 $\text{softmax}(QK^\top / \sqrt{d_k})V$ 动态计算语言指令 token、视觉空间 patch 与动作查询 token 之间的关联权重。完整公式与维度算例见 [Math Primer](/learn/math-primer/)。

---

## 二、编程与实验工具栈（按实战顺序）

如果除了读懂论文，还希望跑通仿真评测或微调开源策略，建议按以下四步构建工程栈：

1. **Python 与科学计算基础**：掌握 NumPy 数组广播、切片与坐标系矩阵变换，能够不查文档看懂以下代码：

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

2. **PyTorch 深度学习框架**：理解 `Dataset / DataLoader`、`nn.Module`、`autograd` 梯度清零与反向传播、`bf16/fp16` 混合精度推理。系统教材首推《动手学深度学习》PyTorch 版（<https://zh-v2.d2l.ai/>，仓库 <https://github.com/d2l-ai/d2l-zh>）。
3. **Hugging Face 生态与 LeRobot**：熟悉 `transformers` 模型权重加载与 `lerobot` 机器人数据集（`LeRobotDataset`）及策略训练 CLI（详见 [实战教程](/learn/tutorials/) 与 [LeRobot 笔记](/papers/lerobot/)）。
4. **物理仿真环境**：操作任务常用 MuJoCo、ManiSkill 3（SAPIEN）与 Robosuite；四足/人形强化学习常用 NVIDIA Isaac Lab 与 MuJoCo Playground。

---

## 三、按需延后补充的进阶专题

以下内容**不必在读第一篇 VLA 论文前死磕**，读到对应子领域时再结合具体问题补齐效率更高：

| 进阶模块 | 何时再补 | 站内衔接入口 |
|---|---|---|
| 刚体运动学、正逆运动学（FK/IK）与 $SE(3)$ 旋转表示 | 读末端位姿控制、UMI 坐标变换或 Sim-to-Real 时 | [Math Primer §2](/learn/math-primer/)、[Guide Ch03](/guide/ch03-prerequisites/) |
| 条件扩散模型（DDPM/DDIM）与流匹配（Flow Matching） | 读 Diffusion Policy、3D-DP、$\pi_0$ 时 | [Math Primer §4](/learn/math-primer/)、[Guide Ch13](/guide/ch13-diffusion-policy/) |
| 马尔可夫决策过程、PPO / SAC 与离线强化学习 | 读 SayCan 价值函数、DreamerV3 或腿足运控时 | [Math Primer §5](/learn/math-primer/)、[Guide Ch16](/guide/ch16-rl-basics/) |
| FMCW 毫米波雷达测距测角与麦克风阵列波束成形 | 读射频穿透建图（VIII）或听觉空间声学（IX）主题时 | [Guide Ch19](/guide/ch19-rf-perception/)、[Guide Ch20](/guide/ch20-auditory/) |

---

## 四、精选中文与英文公开学习资源

### 1. 系统公开课（视频 + 讲义代码）

- **《动手学深度学习 v2》（李沐）**：<https://courses.d2l.ai/zh-v2/>（配套论文精读系列重点看 Transformer、ViT、CLIP 三期）。
- **《生成式 AI 导论》与《机器学习》（李宏毅，台大）**：适合快速建立自回归生成、扩散模型与微调对齐的计算图直觉。
- **《强化学习纲要》（周博磊）**：课件与代码 <https://github.com/zhoubolei/introRL>，从 MDP、Q-Learning 到策略梯度与 PPO 结构清晰。
- **UC Berkeley CS 285 Deep Reinforcement Learning（Sergey Levine）**：深度强化学习与机器人模仿学习/离线 RL 核心研究生课。
- **MIT 6.832 Underactuated Robotics（Russ Tedrake）**：<https://underactuated.csail.mit.edu/>，免费在线教材与交互 Notebook，深入讲透接触动力学、轨迹优化与策略学习。

### 2. 具身智能开源路线与代码索引

- **Embodied-AI-Guide**：<https://github.com/TianxingChen/Embodied-AI-Guide>（按基础、仿真器、操作算法与真机平台整理的中文开源索引）。
- **Datawhale `every-embodied`**：<https://github.com/datawhalechina/every-embodied>（具身感知、规划与控制入门实验教程）。
- **Awesome-Embodied-Robotics-and-Agent**：<https://github.com/zchoi/Awesome-Embodied-Robotics-and-Agent>（覆盖硬件本体、软件栈、数据集与评测基准的文献清单）。
- **迁移学习简明手册（王晋东）**：<https://github.com/jindongwang/transferlearning>（理解视觉与动力学域适应、Sim-to-Real 的基础参考）。

> 准备就绪后，可直接前往 [Guide Ch01: 为什么需要具身智能](/guide/ch01-why-embodied-ai/) 或 [30+5 学习路径](/learn/path/) 开始正篇学习。
