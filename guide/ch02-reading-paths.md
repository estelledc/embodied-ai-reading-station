# Ch02: 阅读路线图——按技术问题定制的三条选读路径

> Part 1: 导读总纲与数学底盘
> 前置章节：[Ch01: 为什么需要具身智能——从离身大模型到物理闭环系统](ch01-why-embodied-ai.md)
> 后续章节：[Ch03: 数学与系统前置底盘——刚体变换、相机投影、损失函数与马尔可夫决策](ch03-prerequisites.md)

---

## 1. 不要按章节号硬啃：按你要解决的问题选路线

22 章教程覆盖了从三维刚体几何、VLM/VLA 主干、扩散策略、强化学习与 Sim-to-Real，到毫米波雷达和声学阵列的完整版图。不同背景的学习者面对的卡点完全不同：

- 想搞懂**“多模态大模型怎么控制机械臂”**的人，最需要打通从视觉 token 到高频动作头的推理链路，没必要先花几天读毫米波雷达信号处理；
- 想在**某一特定子方向（如世界模型、射频感知、触觉融合）找研究切入点**的人，只需要先建立全栈接口坐标，即可直奔专题章节与论文库；
- 想**亲手在仿真器或真机上跑通闭环抓取与微调**的人，最大的拦路虎往往不是 Transformer 原理，而是坐标系手性错位、相机外参失准、动作分块跳变和显存超限。

为此，本教程按核心问题设计了三条选读路线。若你还需要按天拆分的 25 篇核心论文阅读节奏表，可同步配合站内 [30 天核心学习路径](/learn/path/) 使用。

---

## 2. 路线 ①：快速打通 VLM → VLA → 闭环控制主干

**核心目标**：彻底弄清“摄像头图像 $I_t$ + 语言指令 $l$ + 本体关节角 $\mathbf{q}_t$”如何一步步变成机械臂可执行的控制指令；看懂模块化规划、离散动作 token 自回归 VLA 与连续流匹配/扩散动作头三代方案的技术取舍。

### 2.1 章节推进顺序与每站解决的卡点

```text
[Ch01 物理四大约束] ──▶ [Ch03 刚体变换 SE(3) 与四类损失底盘] ──▶ [Ch05 模块化 vs 端到端接口]
                                                                          │
   ┌──────────────────────────────────────────────────────────────────────┘
   ▼
[Ch08 CLIP 图文对比对齐] ──▶ [Ch09 BLIP-2/LLaVA 视觉投影入 LLM] ──▶ [Ch10 SayCan/CaP 高层规划]
                                                                          │
   ┌──────────────────────────────────────────────────────────────────────┘
   ▼
[Ch11 RT-1/RT-2 动作 256-bin token 化] ──▶ [Ch12 OpenVLA 开源底座 + VLAS 语音 + MLA 多感官]
                                                                          │
   ┌──────────────────────────────────────────────────────────────────────┘
   ▼
[Ch13 Diffusion Policy & π0 流匹配连续动作块] ──▶ [Ch22 MuJoCo 闭环部署、LoRA 微调与排错]
```

| 阶段 | 必读章节 | 读完必须拿下的核心机制 | 配套精读论文页 |
|------|----------|-----------------------|---------------|
| **阶段 1：物理与数学立柱** | [Ch01](ch01-why-embodied-ai.md) → [Ch03](ch03-prerequisites.md) → [Ch05](ch05-two-paradigms.md) | 末端位姿增量 $\Delta \mathbf{x} \in SE(3)$ 与关节空间阻抗控制接口；交叉熵、MSE/L1 与去噪/流匹配损失的数学差异 | [SayCan](/papers/saycan/), [RT-2](/papers/rt-2/) |
| **阶段 2：视觉-语言地基** | [Ch08](ch08-clip.md) → [Ch09](ch09-blip2-llava.md) → [Ch10](ch10-planning.md) | 对称 InfoNCE 对比损失；ViT patch 经 Q-Former / MLP 注入自回归 LLM；$P_{\text{LM}} \times V^\pi$ 可供性接地与代码生成规划 | [CLIP](/papers/clip/), [BLIP-2](/papers/blip-2/), [LLaVA](/papers/llava/), [Code as Policies](/papers/code-as-policies/) |
| **阶段 3：离散与多感官 VLA** | [Ch11](ch11-rt1-rt2.md) → [Ch12](ch12-openvla-vlas-mla.md) | 连续动作分位数 256-bin 离散化与词表复用；DINOv2+SigLIP 双视觉互补；原始语音+声纹 RAG；无编码器几何对齐 | [RT-1](/papers/rt-1/), [OpenVLA](/papers/openvla/), [OpenVLA-OFT](/papers/openvla-oft/), [VLAS](/papers/vlas/), [MLA](/papers/mla/) |
| **阶段 4：连续动作块与闭环** | [Ch13](ch13-diffusion-policy.md) → [Ch22](ch22-task-guide.md) | DDIM 去噪与条件流匹配（CFM）如何消除模态平均并提速至 $50\text{ Hz}$；仿真闭环微调与坐标系排错清单 | [Diffusion Policy](/papers/diffusion-policy/), [π0](/papers/pi0/), [FAST](/papers/pi0-fast/) |

### 2.2 路线 ① 通关自检题

1. 为什么在绕障碍物（左绕 $-1$、右绕 $+1$ 等概率）的数据上用均方误差（MSE）训练策略会撞向障碍物正中间，而 256-bin 交叉熵和条件流匹配不会？
2. [OpenVLA](/papers/openvla/) 为什么要同时拼接 DINOv2 和 SigLIP 两个视觉编码器的特征？如果只留 CLIP/SigLIP 单编码器，在桌面多物体抓取中哪类错误会显著增加？
3. 7B 参数自回归 VLA 单步生成 7 个动作 token 需要 7 次串行前向解码（约 $6\text{ Hz}$）；[π0](/papers/pi0/) 和 [OpenVLA-OFT](/papers/openvla-oft/) 分别改了什么机制把控制吞吐量推上 $20\text{--}50\text{ Hz}$ 级别？

---

## 3. 路线 ②：按 11 大技术模块定向攻关

**核心目标**：先用 4 章建立全局系统坐标与实验审稿标尺，随后按你的研究方向直接切入对应模块章节与专题论文池（全部 200 篇笔记按 11 大模块归档于 [主题导航](/topics/)）。

### 3.1 通用前置底座（所有专题共用，约半天）

1. [Ch01: 为什么需要具身智能](ch01-why-embodied-ai.md) —— 锁定具身系统的四道物理约束；
2. [Ch04: 11 个主题全景图](ch04-landscape.md) —— 看清你关注的模块在全栈数据流中的上下游输入输出接口；
3. [Ch06: 具身 AI 技术演进线（2021–2026）](ch06-timeline.md) —— 掌握近六年技术代际演进的因果链；
4. [Ch07: 如何精读与审视具身智能论文](ch07-how-to-read-papers.md) —— 掌握真机设置、成功率分母与泛化维度的核查标尺。

### 3.2 11 大技术模块与教程章节精确映射表

完成上述底座后，按目标模块直接跳读（注意核对下表中的前置依赖章）：

| 技术模块（站内专题页与笔记数） | 核心教程章节 | 建议前置章节 | 精读切入点（站内论文页） |
|------------------------------|------------|-------------|------------------------|
| **I. 视觉-语言基座**（[vlm-foundation](/topics/vlm-foundation/)，22 篇） | [Ch08](ch08-clip.md), [Ch09](ch09-blip2-llava.md) | [Ch03](ch03-prerequisites.md) §4（交叉熵与注意力） | [CLIP](/papers/clip/), [SigLIP](/papers/siglip/), [BLIP-2](/papers/blip-2/), [LLaVA](/papers/llava/) |
| **II. 高层任务规划**（[planning](/topics/planning/)，14 篇） | [Ch10](ch10-planning.md) | [Ch05](ch05-two-paradigms.md), [Ch08](ch08-clip.md) | [SayCan](/papers/saycan/), [Code as Policies](/papers/code-as-policies/), [Inner Monologue](/papers/inner-monologue/), [VoxPoser](/papers/voxposer/) |
| **III. 端到端 VLA**（[vla](/topics/vla/)，43 篇） | [Ch11](ch11-rt1-rt2.md), [Ch12](ch12-openvla-vlas-mla.md) | [Ch03](ch03-prerequisites.md), [Ch08](ch08-clip.md), [Ch09](ch09-blip2-llava.md) | [RT-1](/papers/rt-1/), [RT-2](/papers/rt-2/), [OpenVLA](/papers/openvla/), [OpenVLA-OFT](/papers/openvla-oft/), [Fast-Slow VLA](/papers/fast-slow-vla/) |
| **IV. 扩散策略与流匹配**（[diffusion-policy](/topics/diffusion-policy/)，16 篇） | [Ch13](ch13-diffusion-policy.md) | [Ch03](ch03-prerequisites.md) §4（去噪与流匹配损失） | [Diffusion Policy](/papers/diffusion-policy/), [3D Diffusion Policy](/papers/3d-diffusion-policy/), [π0](/papers/pi0/), [FAST](/papers/pi0-fast/), [π0.5](/papers/pi05/) |
| **V. 模仿学习与遥操作**（[imitation](/topics/imitation/)，15 篇） | [Ch14](ch14-imitation-learning.md) | [Ch01](ch01-why-embodied-ai.md) §2.4（复合误差）, [Ch03](ch03-prerequisites.md) | [DAgger](/papers/dagger/), [ACT (ALOHA)](/papers/act-aloha/), [UMI](/papers/umi/), [SmolVLA](/papers/smolvla/) |
| **VI. 世界模型与视频策略**（[world-model](/topics/world-model/)，15 篇） | [Ch15](ch15-world-models.md) | [Ch03](ch03-prerequisites.md) §5（POMDP）, [Ch13](ch13-diffusion-policy.md) | [World Models](/papers/world-models-ha/), [Dreamer V3](/papers/dreamer-v3/), [Genie](/papers/genie/), [Cosmos Policy](/papers/cosmos-policy/) |
| **VII. 多模态与 3D/触觉生态**（[multimodal](/topics/multimodal/)，15 篇） | [Ch18](ch18-multimodal.md)（兼见 [Ch12](ch12-openvla-vlas-mla.md)） | [Ch03](ch03-prerequisites.md) §3（相机反投影点云）, [Ch08](ch08-clip.md) | [ImageBind](/papers/imagebind/), [3DShape2VecSet](/papers/3dshape2vecset/), [MLA](/papers/mla/), [Sparsh](/papers/sparsh/), [Tactile-VLA](/papers/tactile-vla/) |
| **VIII. 射频感知与空间建图**（[rf](/topics/rf/)，16 篇） | [Ch19](ch19-rf-perception.md) | [Ch03](ch03-prerequisites.md) §2–3（三维空间变换） | [RF-Pose](/papers/rf-pose-through-wall/), [milliMap](/papers/millimap/), [PanoRadar](/papers/panoradar/), [RF-SLAM](/papers/rf-slam/), [mmCLIP](/papers/mmclip/), [NLOS mmWave](/papers/nlos-mmwave/) |
| **IX. 听觉智能与声学交互**（[auditory](/topics/auditory/)，15 篇） | [Ch20](ch20-auditory.md) | 独立信号处理主线，直接阅读即可 | [Whisper](/papers/whisper/), [AudioLM](/papers/audiolm/), [Proactive Hearing](/papers/proactive-hearing/), [NeuralAids](/papers/neuralaids/), [Acoustic Swarms](/papers/acoustic-swarms/) |
| **X. 数据集与评测基准**（[dataset-eval](/topics/dataset-eval/)，16 篇） | [Ch21](ch21-datasets.md) | [Ch05](ch05-two-paradigms.md), [Ch07](ch07-how-to-read-papers.md) | [Open X-Embodiment](/papers/open-x-embodiment/), [DROID](/papers/droid/), [BridgeData V2](/papers/bridgedata-v2/), [LIBERO](/papers/libero/), [LeRobot](/papers/lerobot/) |
| **XI. 强化学习与仿真迁移**（[sim](/topics/sim/)，13 篇） | [Ch16](ch16-rl-basics.md), [Ch17](ch17-sim-to-real.md) | [Ch03](ch03-prerequisites.md) §5（MDP 与价值函数） | [Habitat](/papers/habitat/), [Isaac Gym](/papers/isaac-gym/), [Isaac Lab](/papers/isaac-lab/), [MuJoCo Playground](/papers/mujoco-playground/), [SimplerEnv](/papers/simpler-env/) |

---

## 4. 路线 ③：聚焦真机模仿学习与扩散策略实战

**核心目标**：面向要在 MuJoCo / Isaac Lab 仿真环境或真实机械臂（ALOHA、Franka、UR5、SO-100）上跑通数据采集、策略训练与闭环推理的工程实践者，优先攻克**空间坐标变换、轨迹分块、物理接触仿真、异构数据清洗与闭环故障排查**。

### 4.1 实战推进链路

```text
[Ch03 刚体变换 SO(3)/SE(3) + 相机标定投影]
        │  （搞清基座系 vs 末端系、四元数顺序与欧拉角奇异点）
        ▼
[Ch14 模仿学习：DAgger 纠偏 + ACT/ALOHA 动作分块 + UMI 采数]
        │  （掌握遥操作轨迹编码、CVAE 潜变量与时间集成平滑）
        ▼
[Ch13 扩散与流匹配策略：滑动窗口 To/Tp/Ta + DDIM/CFM 采样]
        │  （掌握多峰连续轨迹生成的超参设定与实时延迟账本）
        ▼
[Ch17 Sim-to-Real：刚体接触求解 + 域随机化 + 特权蒸馏 RMA]
        │  （理解 MuJoCo 软接触与 Isaac 并行仿真的力学失配边界）
        ▼
[Ch21 数据集全景：OXE / DROID / LIBERO / LeRobot 格式与陷阱]
        │  （处理 RLDS/HDF5/LeRobot 数据集异构动作空间与相机外参）
        ▼
[Ch22 具身操作实战指南：仿真闭环搭建 → LoRA 微调 VLA → 排错清单]
```

### 4.2 路线 ③ 动手前必答自检题

1. 数据集里记录的动作向量 `action = [dx, dy, dz, droll, dpitch, dyaw, gripper]`：你如何确认 `(dx, dy, dz)` 是定义在**机械臂基座坐标系（Base Frame）**还是**当前夹爪末端坐标系（End-Effector Frame）**？如果搞混了，闭环执行时机械臂会出现什么典型症状？
2. Diffusion Policy 设观测窗口 $T_o = 2$、预测时程 $T_p = 16$、执行步数 $T_a = 8$（滚动时域控制 Receding Horizon）：为什么不把预测出来的 16 步一次性全部执行完（$T_a = 16$），也不每步都重新去噪只执行 1 步（$T_a = 1$）？
3. 在微调好的模型上，验证集离线动作均方误差（Validation Action MSE）已经降得很低，但一放进 MuJoCo 闭环测试成功率却是 $0\%$——请列出前三个最值得优先排查的工程故障点（对照 [Ch22](ch22-task-guide.md) 与 [SimplerEnv](/papers/simpler-env/) 检验）。

---

## 5. 高效联动教程与论文库的三条准则

1. **教程建坐标系，单篇笔记抠参数细节**：每读完一章教程，趁热打开本章底部关联的 1–2 篇核心论文页（如读完 [Ch12](ch12-openvla-vlas-mla.md) 立刻看 [OpenVLA](/papers/openvla/) 与 [MLA](/papers/mla/)），核对它的真实输入张量尺寸、损失项权重与消融实验表——教程帮你看清“它为什么要改这一步”，单篇笔记帮你看清“它具体怎么实现、在哪张表验证、在什么边界下崩”。
2. **用公式和算例挡住“看懂了的错觉”**：遇到公式不要跳行。拿纸笔把 [Ch03](ch03-prerequisites.md) 以及各精读章里的最小数值算例亲手算一遍（例如用 $4 \times 4$ 齐次变换矩阵乘一次三维点、算一次 $2 \times 2$ 对比学习相似度矩阵的交叉熵），符号一旦变成具体数字，架构图就不再是黑箱。
3. **术语与数学卡壳时随查随回**：遇到陌生缩写直接检索站内 [术语词典](/glossary/)，遇到符号记法生疏查 [数学符号速查](/learn/math-primer/)，需要系统补线性代数或 PyTorch 基础查 [前置学习资源地图](/learn/prerequisites/)，查清当前概念立即回到主线，不必陷入“先把几门本科数学课全部重修完再看具身论文”的死循环。

---

## 6. 本章小结

- **路线 ①（VLM → VLA → 闭环主干）**：沿 `Ch01 → Ch03 → Ch05 → Ch08..Ch13 → Ch22` 推进，聚焦多模态表征如何转化为高频稳定的机器人控制指令。
- **路线 ②（11 大模块定向攻关）**：以 `Ch01 + Ch04 + Ch06 + Ch07` 为全景与审稿底座，按 11 个主题映射表直达目标专题章（`Ch08`–`Ch21`）与对应论文池。
- **路线 ③（模仿学习与扩散策略实战）**：沿 `Ch03 → Ch14 → Ch13 → Ch17 → Ch21 → Ch22` 推进，直击三维变换、动作分块、扩散生成与闭环部署排错。

下一章我们把后续所有章节反复调用的四块数学与系统底盘——$SO(3)/SE(3)$ 刚体变换、相机内外参投影、四类策略损失函数与 MDP 基本量——用干净的公式和手算算例一次性夯实。

---

> 导读目录：[README.md](README.md)
> 上一章：[Ch01: 为什么需要具身智能——从离身大模型到物理闭环系统](ch01-why-embodied-ai.md)
> 下一章：[Ch03: 数学与系统前置底盘——刚体变换、相机投影、损失函数与马尔可夫决策](ch03-prerequisites.md)

<!-- papers: clip, blip-2, llava, saycan, code-as-policies, rt-1, rt-2, openvla, openvla-oft, vlas, mla, diffusion-policy, 3d-diffusion-policy, pi0, pi0-fast, pi05, dagger, act-aloha, umi, dreamer-v3, cosmos-policy, imagebind, 3dshape2vecset, rf-slam, mmclip, whisper, proactive-hearing, open-x-embodiment, droid, lerobot, simpler-env -->
