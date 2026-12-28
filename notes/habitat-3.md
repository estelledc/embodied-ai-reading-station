---
title: Habitat 3.0
slug: habitat-3
topic: sim
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2310.13724'
venue: ICLR
year: 2024
era: frontier
num: 100
generated_at: 2026-07-01T00:00:00.000Z
---

# Habitat 3.0：支持可变形人形化身与机器人实时物理共处的人机协作仿真平台

## 一句话总结（TL;DR）

Habitat 3.0 采用“SMPL-X GPU 蒙皮视觉渲染 + 刚体胶囊碰撞代理”解耦架构，在 HSSD-200 室内场景中实现人形虚拟化身与机器人的实时物理共处（单卡 16 环境达 1,191 SPS），并建立 Social Navigation 与 Social Rearrangement 双智能体基准，系统评测未知人类伙伴下的零样本人机协调。

## 场景与核心痛点

在 [Habitat 2.0](/papers/habitat-2/)、[ProcTHOR](/papers/procthor/) 或 [BEHAVIOR-1K](/papers/behavior-1k/) 中，家用机器人面对的都是**“主人全部出门后的空房子”**：机器人可以把过道堵死、贴着拐角盲冲，或者独自霸占厨房台面慢慢试错。然而真实家庭服务机器人注定要与人类**共享同一物理空间（Co-Habitat）**——主人随时可能从走廊拐弯走来、伸手去开同一扇冰箱门，或者希望机器人配合自己一起收拾餐桌。

把“会走动、会伸手拿东西的真人化身（Humanoid Avatar）”放进高吞吐机器人仿真器，长期卡在两道互相打架的硬墙上：

1. **人体可变形网格渲染与高频碰撞检测的算力冲突**：机器人第一视角 RGB-D 相机必须看到体型、步态和手臂弯曲逼真的人类外观（否则视觉策略迁到真机根本认不出真人的肢体朝向），这要求使用高面数参数化人体网格（如 **SMPL-X**，单个人体含 **10,475 个顶点、逾 20,000 个动态变形三角面**）。若在物理引擎里每步直接对两万个实时形变的非凸人体三角面与全屋家具、机器人做精确网格窄相碰撞，单环境帧率会瞬间暴跌至 **10 FPS 以下**，彻底丧失强化学习数千万步采样所需的吞吐能力。
2. **多智能体训练易陷入“单一伙伴暗号过拟合”**：传统多智能体强化学习（MARL）常让两个策略自我博弈（Self-Play）。但人类做家务的习惯千差万别——有人先收客厅再去厨房，有人走路快、有人频繁临时改主意。若机器人只跟单一固定脚本或单一自博弈伙伴死磕，就会背下对方的专属路线“暗号”，一旦换上从未见过的真实人类（Zero-Shot Coordination, ZSC），立刻出现两人争抢同一只杯子或在窄门处面对面顶牛死锁。

Habitat 3.0 的核心突破就是用**渲染与碰撞双层代理架构**保住每秒上千步的多智能体吞吐，并在 **HSSD-200** 大规模室内场景上立起可严格量化安全性与分工效率的人机协作考场。

## 方法拆解

Habitat 3.0 由 **SMPL-X 视觉蒙皮与刚体胶囊碰撞解耦的人形化身引擎**、**多源人类驱动接口（规则规划 / 学习策略 / VR 与键鼠真人接入）**，以及 **Social Navigation 与 Social Rearrangement 两大协作评测协议**构成：

```text
[SMPL-X 参数化人体库 (多样体型 β ∈ R^10, 性别外观纹理, 54 骨骼关节 θ_t)]
        │
        ├──► 动作生成层: 测地线导航步态基元 + 手臂解析 IK 伸手抓放基元 (Motion Primitives)
        │     驱动源三选一: ① PDDL 规则规划器  ② MARL 学习策略  ③ VR / 键鼠真人实时接管(HITL)
        │
        ▼
┌───────────────────── Habitat 3.0 视觉与物理双层解耦共处引擎 (HSSD-200 场景) ───────────────┐
│ • 视觉渲染层 (GPU Shader): 线性混合蒙皮 (LBS) 实时驱动 10,475 顶点变形网格                 │
│     ──► 向 Spot 机器人第一视角 RGB-D 相机提供逼真人体遮挡、肢体朝向与伸手视觉线索         │
│ • 物理碰撞层 (Bullet 刚体代理): 骨骼绑定约 10~12 个运动学刚体胶囊 (Rigid Capsules) + 包围柱│
│     ──► 纳秒级胶囊-凸包 GJK 碰撞检测，严格阻挡人机互穿与穿墙，单卡 16 环境吞吐 1,191 SPS  │
└─────────────────────┬──────────────────────────────────────────────────┬───────────────────┘
                      ▼                                                  ▼
     [任务 1: Social Navigation (社交跟随)]             [任务 2: Social Rearrangement (协作整理)]
     • 寻人率 S_find / 保持 1~2m 跟随效率 SPS_nav       • 10种未知伙伴零样本协调 ZSC-pop 成功率 SR
     • 撞人即严惩或终止 (安全红线)                      • 相对单人提速效率 RE = T_solo / T_team
```

### 1. SMPL-X 可变形蒙皮渲染与刚体胶囊碰撞代理

为了让机器人在视觉上看到真实变形的人体、同时在物理上跑出千帧吞吐，Habitat 3.0 将人形化身在底层拆成严格同步的两套几何表达：

1. **视觉侧——GPU 线性混合蒙皮（Linear Blend Skinning, LBS）**：给定人体高矮胖瘦形状参数 $\boldsymbol{\beta} \in \mathbb{R} ^ {10}$ 与当前时刻全身关节旋转向量 $\boldsymbol{\theta} _ {t}$，标准模板网格上的每个顶点 $\bar{\mathbf{v}} _ {i} \in \mathbb{R} ^ {3}$ 按骨骼蒙皮权重 $w _ {i, j}$ 随 $J$ 个骨骼刚体变换矩阵 $\mathbf{G} _ {j}(\boldsymbol{\beta}, \boldsymbol{\theta} _ {t}) \in SE(3)$ 实时形变：

$$\mathbf{v} _ {i}(\boldsymbol{\beta}, \boldsymbol{\theta} _ {t}) = \sum _ {j=1} ^ {J} w _ {i, j} \, \mathbf{G} _ {j}(\boldsymbol{\beta}, \boldsymbol{\theta} _ {t}) \left( \bar{\mathbf{v}} _ {i} + \mathbf{B} _ {S, i}(\boldsymbol{\beta}) + \mathbf{B} _ {P, i}(\boldsymbol{\theta} _ {t}) \right)$$

式中 $\mathbf{B} _ {S, i}$ 与 $\mathbf{B} _ {P, i}$ 分别为体型与姿态混合形状偏移。整个顶点变形直接在 GPU 着色器流水线内完成，完全不占用 CPU 物理线程，也不用每帧在总线上回传上万个顶点坐标。

2. **物理侧——分层刚体胶囊碰撞代理（Rigid Capsule Proxy）**：在 Bullet 物理世界中，人形骨架的躯干、头颈、上下臂与大小腿等主要骨段分别挂载一个**刚体胶囊（Capsule，即线段扫掠球体，由两端点 $\mathbf{a} _ {b}, \mathbf{c} _ {b}$ 与半径 $r _ {b}$ 唯一确定）**，外层再套一个全身导航圆柱包围盒用于宽相快速剔除。
   - **为什么胶囊代理能快两个数量级**：两个三维胶囊（或胶囊与家具凸包）之间的精确最近距离等价于两条三维线段间的解析最短距离减去半径之和 $d _ {\text{cap}} = \min _ {u, v \in [0, 1]} \lVert (\mathbf{a} _ {1} + u\Delta\mathbf{l} _ {1}) - (\mathbf{a} _ {2} + v\Delta\mathbf{l} _ {2}) \rVert _ {2} - (r _ {1} + r _ {2})$，仅需十几次浮点乘加运算，彻底避开了两万个变形三角面的网格求交灾难；
   - **高层运动基元（Motion Primitives）驱动**：人形底层动作采用预置步态动作捕捉片段与解析躯干/手臂逆运动学（IK）混合拼接——给定“走向冰箱”或“伸手拿桌上的碗”，底层自动生成贴合地面 NavMesh 的迈步摆臂关节序列 $\boldsymbol{\theta} _ {t}$ 并同步更新胶囊位姿，高层可无缝切换脚本规划器、RL 策略或 **VR 头显 / 鼠标键盘真人实时操控（Human-in-the-Loop, HITL）**。

### 2. 场景底座 HSSD-200 与双智能体评测协议

前作 ReplicaCAD 仅源于单一公寓骨架的家具重排，走廊与房间拓扑变化有限。Habitat 3.0 全面接入 **HSSD-200（Habitat Synthetic Scenes Dataset）**——包含 **200 余套**户型结构迥异的高质量多房间室内住宅与 **18,000 余件**三维家具物品模型，在几何真实度与场景拓扑多样性上大幅超越单户型资产，且比纯自动拼装场景拥有更贴近真实居住动线的门廊与家具间距。

在此舞台上，带机械臂的四足机器人 **Boston Dynamics Spot**（或移动机械臂 Fetch / Stretch）与人形化身围绕两项核心任务展开博弈与配合：

#### 任务一：社交导航（Social Navigation）
机器人在陌生多房间住宅中随机出生，仅凭第一视角 RGB-D 图像与本体里程计（无人类全局 GPS 特权坐标），必须完成两阶段动作：(1) **寻人阶段**——搜索全屋找到正在屋里走动做家务的人形化身（记录寻人成功率 $S _ {\text{find}}$）；(2) **安全伴随阶段**——持续跟随人类移动，始终与人保持 **$[1.0\text{ m}, 2.0\text{ m}]$ 的社交舒适距离带**，同时**绝对禁止撞人**（机器人刚体与人体胶囊发生物理碰撞则判定严重违规/提前终止）。综合跟随质量用**路径步数加权跟随率 $SPS _ {\text{nav}}$** 度量。

#### 任务二：社交重排与零样本协调（Social Rearrangement & ZSC）
机器人与人类共同收到一份含多件物品的目标归位清单（例如把散落的碗、果盘搬回厨房台面与打开的柜子里），且双方**没有显式语言通信信道**——机器人只能通过相机观察“人正往哪走、手里拿了哪件东西”，自主推断分工、主动让开狭窄过道或提前替人拉开柜门。

为了严查策略是否只靠背诵单一搭档套路取巧，论文设计了 **10 伙伴零样本协调测试集（`ZSC-pop`）**，包含不同移动速度、不同抓取偏好顺序及不配合独行风格的异构虚拟人，并引入两个核心指标：
- **团队任务成功率（$SR$）**：限定步数内所有目标物体均被归位的回合比例；
- **相对单人效率（Relative Efficiency, $RE$）**：度量“加一台机器人到底是帮倒忙还是真省时”。设人类独自一人干完该房间全部家务所需步数为 $T _ {\text{solo}}$，人机两人同屋协作干完所需步数为 $T _ {\text{team}}$，则定义为：

$$RE = \frac{T _ {\text{solo}}}{T _ {\text{team}}} \cdot 100$$

**最小手算账本（相对效率 $RE$ 与走廊堵路代价核算）**：
假设某套三居室有 4 件餐具需从客厅搬进厨房橱柜，人类单独往返搬运需耗时 $T _ {\text{solo}} = 420$ 步：
- **理想默契分工**：人类去搬较近的 2 件，Spot 机器人看到人走向茶几后主动绕去餐厅搬另外 2 件并在厨房错峰放好，总耗时压短至 $T _ {\text{team}} = 315$ 步，此时相对效率 $RE = \frac{420}{315} \cdot 100$%$ = 133.3$%（相当于**替人类节省了 25% 的劳动时间**）；
- **无社交感知堵路反例**：若机器人无视人类存在，与人类同时挤进宽仅 $0.9\text{ m}$ 的厨房门框争抢同一只碗，迫使人类停步后退绕行了 $90$ 步，最终总耗时拉长至 $T _ {\text{team}} = 480$ 步，则 $RE = \frac{420}{480} \cdot 100$%$ = 87.5$%$ < 100$%——即使任务最终完成（$SR = 1$），$RE < 100$% 也一针见血地判定该机器人“还不如关机别添乱”。

## 关键实验与消融

### 1. 人形化身共处仿真吞吐基准（原论文 Section 3 性能评测）

在单张 GPU 上开启物理碰撞与机器人相机渲染，对比“双刚体机器人”与“刚体机器人 + SMPL-X 可变形蒙皮人形”的帧率开销：

| 并行配置与智能体组合 | 碰撞与渲染负载明细 | 实测仿真吞吐（FPS / SPS） | 性能解读 |
| :--- | :--- | :---: | :--- |
| 单环境：双机器人（Robot + Robot） | 纯刚体连杆碰撞 + 多视角 RGB-D 光栅化 | $150 \pm 13$ | 刚体多智能体单进程基准线 |
| 单环境：**机器人 + SMPL-X 人形化身** | **10,475 顶点 GPU 蒙皮渲染 + 刚体胶囊碰撞代理** | **$136 \pm 8$** | 引入完整变形虚拟人**仅损失约 9.3% 帧率** |
| **单卡 16 并行环境：机器人 + 人形化身** | 16 套 HSSD 房间并行物理 + 批量蒙皮渲染 | **$1,191 \pm 3$** | 较传统人形交互仿真器（通常 30–100 SPS）提速 **10 倍以上** |

把变形人体皮肤交给 GPU 着色器、把碰撞交给十几个刚体胶囊，成功将“引入逼真人类”的边际算力成本压到了不到 10%，使千万步级别的人机协作强化学习在单卡数小时内即可收敛。

### 2. 社交导航（Social Navigation）实验结果

在未见过的 HSSD 住宅测试集上，对比拥有全局地图先验的启发式专家上限（Heuristic Expert）与仅凭第一视角视觉和本体感知从零训练的端到端分布式强化学习基线（DD-PPO）：

| 方法类型 | 特权信息依赖 | 寻人成功率 $S _ {\text{find}}$ | 路径步数加权安全跟随率 $SPS _ {\text{nav}}$ | 核心行为特征 |
| :--- | :--- | :---: | :---: | :--- |
| **Heuristic Expert**（最短路导航上限） | 已知全屋精确 NavMesh 与人类实时坐标 | $1.00$（100%） | 上限参考 | 理想几何跟踪，但真机无法获取全局特权坐标 |
| **End-to-End RL**（视觉感知人类策略） | **仅第一视角相机 + 本体里程计（零地图）** | **$0.97$（97%）** | **$0.65 \pm 0.00$** | 学会跨房间搜寻并在人类急停转身时主动刹停退让 |

对照消融表明，若剥夺策略对人类姿态与相对运动趋势的感知（把人当成普通静态背景），机器人在走廊转角与人类迎面相遇时的碰撞终止率会急剧飙升，证明显式对动态人类伙伴建模的必要性。

### 3. 社交重排：群体多样化训练对零样本协调（ZSC）与真人测试的收益

在 `Social Rearrangement` 任务上，作者重点对比了“只跟单一 AI 搭档死磕训练（`Learn-Single`，单伙伴自博弈学习）”与“跟一组多样化规则规划搭档联合训练（`Plan-Pop 3 / Plan-Pop 4`，群体多样性训练）”，分别在训练同分布伙伴（`Train-Pop`）、10 种从未见过的异构虚拟伙伴（`ZSC-Pop`）以及真实人类志愿者键鼠/界面实时操控（`HITL Real Human`）三套考场上实测：

| 机器人训练范式 | 同分布伙伴 `Train-Pop` 成功率 $SR$ | **10 种未知虚拟伙伴 `ZSC-Pop` 成功率 $SR$** | **真人实时协作（HITL）成功率 $SR$** | **真人实时协作相对单人效率 $RE$** |
| :--- | :---: | :---: | :---: | :---: |
| **Learn-Single**（仅与 1 个固定学习伙伴合训） | 约 77.8% | 50.9%（严重过拟合掉点） | 100%（靠真人主动迁就兜底） | **133.80%** |
| **Plan-Pop 3 / 4**（与多样化规划器群体合训） | 高水位收敛 | **71.7%（零样本泛化提升 +20.8%）** | 100%（靠真人主动迁就兜底） | **123.46%** |

这组实验揭开了人机协作评测中极易被忽视的两条真相：
1. **对未知虚拟伙伴，伙伴群体多样性决定泛化生死**：`Learn-Single` 在熟悉的单一搭档面前能拿 77.8%，一换上 10 个陌生风格的 `ZSC-Pop` 伙伴立刻崩跌近 27 个百分点至 50.9%；而在训练期见过多种分工偏好的 `Plan-Pop` 将零样本协调成功率稳稳拉回 **71.7%**。
2. **真人的高适应性会掩盖机器人的笨拙，必须同测效率指标 $RE$**：在真人接入（HITL）实验中，即便机器人偶尔堵门或抢错目标，真实人类受试者也会聪明地换拿另一件物品或主动绕开，使得任务最终完成率双双达到 100%；但通过 $RE > 123$%$ \sim 133$% 可以定量证实，两套训练出的机器人确实帮真实人类把整屋收纳耗时缩短了约四分之一。

## 失效边界与工程代价

1. **运动学胶囊代理缺乏顺应性力交互（Kinematic Stiffness Gap）**：为守住 1,191 SPS 的速度，人形化身主要以运动学方式推进位姿并带动刚体胶囊，缺少人类肌肉关节被轻碰时的被动柔顺退让（Impedance / Compliance），也没有多指精细接递物体的接触力学——因此它能训出“保持 1 米安全距离分工搬东西”，却做不了“两人手递手交接一把剪刀”或物理搀扶老人这类紧耦合力控协作。
2. **动作积木拼接的人类行为分布仍窄于真实居家生活**：预置步态与解析 IK 拼出的虚拟人动作干净利落，缺乏真实家庭成员边看手机边慢走、半途蹲下系鞋带、小孩与宠物突然窜出等高随机长尾干扰，机器人策略直接进真实客厅仍面临显著的“行为分布外（Sim-to-Human-Variation）”风险。
3. **无语言与眼神手势多模态协商**：当前 `Social Rearrangement` 设定为纯视觉隐式猜测分工，当两件目标物品在封闭抽屉内不可见时，没有口头沟通（“我去开左边柜子，你拿桌上的碗”）会导致双方重复开柜查探，浪费大量无效步数。
4. **单一人类搭档上限**：实验与基准聚焦“1 台机器人 + 1 名人类”双智能体共处，尚未覆盖三口之家加宠物在狭小厨房内形成的多体交通流拥堵与社会规范优先级排序。

## 技术谱系与导读关联

- **Habitat 家族纵线收官**：从静态空间走路的 [Habitat 1.0](/papers/habitat/)，到空屋子高速开关柜门做重排的 [Habitat 2.0](/papers/habitat-2/)，再到 **Habitat 3.0** 把可变形 SMPL-X 人类请进 HSSD-200 屋子，完整走完了“纯导航 $\to$ 物理移动操作 $\to$ 社会化人机共处”三级跳。
- **人体动作与仿人控制关联**：Habitat 3.0 把 SMPL-X 人体当作机器人的**外部协作伙伴**；若把人类视频或动捕重定向到人形机器人**自身本体**去学全身操作，可对照阅读 [HumanPlus](/papers/humanplus/) 与灵巧手重定向开山作 [DexMV](/papers/dexmv/)。
- **仿真资产与并行底座对照**：HSSD-200 属于艺术家合成的高质量室内库，其自动化扩增趋势见 [ProcTHOR](/papers/procthor/) 与 [具身 3D 生成综述](/papers/embodied-3d-generation-survey/)；若需要在单卡上做纯 GPU 显存直通的多智能体物理训练（`DirectMARLEnv`），可对照 [Isaac Lab](/papers/isaac-lab/)。
- **导读衔接**：多智能体强化学习策略梯度与非平稳博弈基础见 [Ch16：强化学习基础](../guide/ch16-rl-basics.md)；仿真行为向真机迁移的安全边界见 [Ch17：Sim-to-Real——仿真训练与真机部署](../guide/ch17-sim-to-real.md)；室内场景数据集谱系见 [Ch21：数据集全景](../guide/ch21-datasets.md)。

## 原文信息

- **标题**：Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots
- **作者**：Xavier Puig, Eric Undersander, Andrew Szot, Mikael Dallaire Cote, Tsung-Yen Yang, Ruslan Partsey, Ruta Desai, Alexander William Clegg, Michal Hlavac, So Yeon Min, Vladimír Vondruš, Théophile Gervet, Vincent-Pierre Berges, John M. Turner, Oleksandr Maksymets, Zsolt Kira, Mrinal Kalakrishnan, Jitendra Malik, Devendra Singh Chaplot, Unnat Jain, Dhruv Batra, Akshara Rai, Roozbeh Mottaghi
- **发表会议**：ICLR 2024（International Conference on Learning Representations）
- **论文链接**：[arXiv:2310.13724](https://arxiv.org/abs/2310.13724)
- **项目主页**：[https://aihabitat.org/habitat3/](https://aihabitat.org/habitat3/)

```bibtex
@inproceedings{puig2024habitat3,
  title     = {Habitat 3.0: A Co-Habitat for Humans, Avatars and Robots},
  author    = {Puig, Xavier and Undersander, Eric and Szot, Andrew and Cote, Mikael Dallaire and Yang, Tsung-Yen and Partsey, Ruslan and Desai, Ruta and Clegg, Alexander William and Hlavac, Michal and Min, So Yeon and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2310.13724}
}
```
