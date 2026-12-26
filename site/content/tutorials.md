---
title: "实战教程与开源代码分级指南"
order: 4
intro: "按硬件门槛（浏览器零配置 Colab → 单卡消费级 GPU → 多卡/真机遥操作）整理的具身智能可运行实验清单与显存对照表。"
---

具身智能论文涉及的算力与硬件跨度极大：有的在浏览器免费 Colab T4（16GB 显存）上 20 分钟即可跑通推理与物理仿真，有的则需要 8 张 A100（80GB）和数万美元双臂硬件。

本页按**实际硬件与环境配置成本**将动手实验分为四档，避免刚起步就把 80% 的时间耗在编译不通的庞大工程依赖上。以下版本与硬件门槛按各开源仓库公开发布配置整理，实际帧率与显存占用需以本机运行日志为准。

---

## 一、第 0 档：浏览器 Colab 直接运行（零本地环境配置）

只需浏览器打开 Google Colab 分配免费 T4 GPU，无需在本地安装 CUDA 驱动或编译物理引擎。

### 1. CLIP 零样本图文特征对齐实验

- **入口**：`https://colab.research.google.com/github/openai/clip/blob/master/notebooks/Interacting_with_CLIP.ipynb`
- **验证内容**：加载预训练 CLIP ViT，把任意测试图像与一组候选自然语言文本编码为单位向量，打印余弦相似度矩阵 $u_i^\top v_j$，直观观察 Prompt 措辞（如 `"cat"` vs `"a photo of a cat"`）对分类边界的影响。
- **站内关联**：[CLIP 笔记](/papers/clip/)、[mmCLIP 笔记](/papers/mmclip/)、[Guide Ch08](/guide/ch08-clip/)。

### 2. MuJoCo 官方物理仿真入门 Notebook

- **入口**：`https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb`
- **验证内容**：用 MJCF（XML）定义刚体、铰链关节、摩擦系数与重力场，调用正向动力学步进 `mj_step` 并渲染接触碰撞与关节传感器读数。这是后续看懂 Robosuite、ALOHA 仿真与强化学习控制环的底层基础。
- **站内关联**：[MuJoCo Playground 笔记](/papers/mujoco-playground/)、[Guide Ch17](/guide/ch17-sim-to-real/)。

### 3. SayCan 高层规划与可供性打分演示

- **入口**：`https://github.com/google-research/google-research/tree/master/saycan`
- **验证内容**：在桌面虚拟机械臂场景中观察大语言模型对候选技能的打分如何与环境可行性（Affordance）相乘，把“把洒了的饮料收拾好”拆解成物理可执行的抓取与放置序列。
- **站内关联**：[SayCan 笔记](/papers/saycan/)、[Guide Ch10](/guide/ch10-planning/)。

---

## 二、第 1 档：本地 Python + 消费级单卡（12GB–24GB 显存）

适合配备单张 RTX 3060 / 4070 / 4090（或租用按小时计费单卡云主机）的实验环境，重点跑通“数据集加载 → 模仿学习策略训练 → 闭环仿真评估”完整闭环。

### 1. Hugging Face LeRobot（首选统一实验底座）

- **仓库**：<https://github.com/huggingface/lerobot>（交互教程：<https://huggingface.co/spaces/lerobot/robot-learning-tutorial>）
- **核心价值**：把机器人演示轨迹统一封装为 Parquet + MP4 帧对齐的 `LeRobotDataset`，内置 **ACT**、**Diffusion Policy** 与 **SmolVLA（约 450M 参数）** 等主流策略实现，同一套 CLI 同时支持仿真评测与低成本真机（如 SO-100 / Koch 桌面臂）。
- **环境配置注意（基于 `v0.6.0` release）**：`pyproject.toml` 要求 `Python >= 3.12`；默认 `pip install lerobot` 为轻量核心包，跑策略训练需显式安装对应可选依赖：

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
pip install "lerobot[training]"
lerobot-info
```

- **常用 CLI 入口**：数据采集与回放使用 `lerobot-record` / `lerobot-replay`，策略训练与评测使用 `lerobot-train` / `lerobot-eval`（旧版教程中的 `examples/2_evaluate_pretrained_policy.py` 等脚本路径在 `v0.6.0` 中已演进为统一 CLI，请以当前 tag 的 README 为准）。
- **站内关联**：[LeRobot 笔记](/papers/lerobot/)、[SmolVLA 笔记](/papers/smolvla/)、[ACT/ALOHA 笔记](/papers/act-aloha/)。

### 2. MuJoCo Menagerie（标准机器人本体模型库）

- **仓库**：<https://github.com/google-deepmind/mujoco_menagerie>
- **核心价值**：DeepMind 维护的高精度经过物理标定的机器人模型集（包含 Franka Emika Panda、UR5e、Unitree Go2 / H1 / G1、Shadow Hand、ALOHA 等），一行 `pip install mujoco` 即可在纯 CPU 上加载查看关节限位、自由度与末端坐标系定义。

### 3. ManiSkill 3（GPU 并行操作仿真与 RGB-D 采样）

- **仓库**：<https://github.com/haosulab/ManiSkill>（基于 SAPIEN 引擎）
- **核心价值**：物理状态与渲染全部在 GPU 上批处理执行，单张消费级显卡即可运行数百个并行机械臂操作环境，支持刚体、关节铰链家具（抽屉/柜门）等丰富任务，非常适合验证 2D/3D Diffusion Policy 与强化学习算法。
- **站内关联**：[SAPIEN 笔记](/papers/sapien/)、[3D Diffusion Policy 笔记](/papers/3d-diffusion-policy/)。

### 4. Robosuite 与 Robomimic

- **仓库**：<https://github.com/ARISE-Initiative/robosuite> / <https://github.com/ARISE-Initiative/robomimic>
- **核心价值**：模仿学习与离线强化学习论文最常汇报的标准桌面操作基准（Lift、Can、Square、ToolHang 等任务），便于与 Diffusion Policy、ACT 原论文表格直接对齐指标。

---

## 三、第 2 档：24GB–80GB 显存工作站 / 云服务器（VLA 大模型与大规模仿真）

当模型参数量达到 3B–7B（如 OpenVLA、$\pi_0$）或需要开启带光线追踪的大规模全身强化学习时，建议在 RTX 4090（24GB）或单卡/多卡 A100（80GB）上运行。

### 1. OpenPI（Physical Intelligence $\pi_0$ / $\pi_{0.5}$ 官方开源实现）

- **仓库**：<https://github.com/Physical-Intelligence/openpi>（支持 JAX 与 PyTorch）
- **显存门槛参考**：
  - **单卡推理**：`> 8 GB` 显存（RTX 3090 / 4090 可流畅运行 50Hz 动作块生成）；
  - **LoRA 微调**：`> 22.5 GB` 显存（RTX 4090 24GB 可跑）；
  - **全参数微调**：`> 70 GB` 显存（需 A100 / H100 80GB）。
- **站内关联**：[π0 笔记](/papers/pi0/)、[π0.5 笔记](/papers/pi05/)、[π0-FAST 笔记](/papers/pi0-fast/)。

### 2. OpenVLA 与 OpenVLA-OFT

- **仓库**：<https://github.com/openvla/openvla>
- **显存门槛参考**：`bf16` 精度下 7B 模型单卡推理约需 `15–16 GB` 显存（RTX 4090 适用；16GB T4 需开启 8-bit/4-bit 量化，但量化可能影响精细操作成功率）；LoRA 微调通常需单卡高显存或多卡环境。
- **站内关联**：[OpenVLA 笔记](/papers/openvla/)、[OpenVLA-OFT 笔记](/papers/openvla-oft/)、[VLA 主题总览](/topics/vla/)。

### 3. NVIDIA Isaac Lab（新一代 GPU 并行机器人学习框架）

- **仓库**：<https://github.com/isaac-sim/IsaacLab>（已全面接替停止维护的旧版 Isaac Gym Preview）
- **硬件门槛**：依赖具备 RT Cores 的 NVIDIA RTX 显卡（推荐 RTX 3070/4080 及以上、32GB 内存、Ubuntu 22.04），不支持无显卡或普通免费 Colab 实例；是四足、人形全身运动控制（Locomotion）与灵巧手触觉仿真的工业标准平台。
- **站内关联**：[Isaac Gym 笔记](/papers/isaac-gym/)。

---

## 四、显卡与项目匹配速查表

| 开源项目 / 任务 | Colab 免费 T4 (16GB) | RTX 3060 (12GB) | RTX 4090 (24GB) | A100 / H100 (80GB) |
|---|---|---|---|---|
| MuJoCo / Menagerie 物理建模 | 可直接运行 | 可直接运行 | 可直接运行 | 可直接运行 |
| LeRobot 训练 ACT / Diffusion Policy | 小规模数据集可跑 | 可流畅训练 | 高速训练 | 高速训练 |
| SmolVLA (~450M) 推理与轻量微调 | 推理可跑 | 推理可跑 | 推理与微调均可 | 推理与微调均可 |
| ManiSkill 3 / Robosuite 仿真评测 | Colab 版可跑 | 可直接运行 | 高并行帧率 | 高并行帧率 |
| Isaac Lab (Isaac Sim 底座) | 不支持 | 显存吃紧 | 推荐配置 | 推荐配置 |
| OpenPI ($\pi_0$) 推理 | 需 8-bit 量化 | 勉强（需量化） | 原生精度流畅 | 原生精度流畅 |
| OpenPI ($\pi_0$) LoRA / 全量微调 | 不支持 | 不支持 | 支持 LoRA 微调 | 支持全量微调 |
| OpenVLA (7B) 原生 `bf16` 推理 | 需量化 | 需量化 | 原生 `bf16` 可跑 | 支持微调与评测 |

---

## 五、四步渐进动手建议

1. **第 1 周（摸清物理坐标与接触仿真）**：跑通 MuJoCo 官方 Colab，修改关节阻尼、摩擦系数与采样步长 $\Delta t$，观察数值积分稳定性。
2. **第 2 周（跑通第一条模仿学习流水线）**：在本地或单卡云主机安装 `lerobot`，加载一段公开 `PushT` 或 `ALOHA` 数据集，训练一个 Diffusion Policy 或 ACT 模型并输出仿真成功率曲线。
3. **第 3 周（对比离散 VLA 与连续流匹配 VLA）**：在 24GB 显卡（如按小时租用单卡 4090）上分别跑通 SmolVLA / OpenVLA 与 OpenPI $\pi_0$ 的推理脚本，记录单次前向耗时（ms）、显存峰值与输出动作维度。
4. **排错习惯**：每次遇到维度不匹配、坐标系左手/右手系翻转、四元数 `wxyz` 与 `xyzw` 顺序混用等问题时，把触发条件、最小复现脚本与修复方式记入自己的实验日志——这往往就是真机部署最核心的工程经验。
