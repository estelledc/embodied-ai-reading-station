---
title: VoxPoser
slug: voxposer
topic: planning
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2307.05973'
venue: CoRL
year: 2023
era: classic
num: 84
generated_at: 2026-07-01T00:00:00.000Z
---

# VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models

## 核心贡献（TL;DR）

无论是 [SayCan](/papers/saycan/) 的预定义技能库还是 [Code as Policies](/papers/code-as-policies/) 的 `put_first_on_second` 抓放原语，都把机械臂的运动锁死在“点到点直线搬运”里——一旦指令包含中间路径几何与动力学偏好（如“把水杯挪到盘子左边，**中途绕开那把尖刀，离刀越近走得越慢**”），预封装的粗粒度原语就彻底失灵；而让 LLM 直接吐一长串 7 轴关节角或三维路径点又必出数值幻觉。VoxPoser 提出以**可组合三维体素价值图（Composable 3D Voxel Value Maps）**作为大模型与运动控制器之间的几何桥梁：在**零机器人训练数据、零微调**条件下，让 LLM（GPT-4）编写操作三维 NumPy 网格的 Python 代码，调用开放词汇视觉检测与分割（OWL-ViT + SAM）定位物体点云并在三维空间绘制吸引/排斥势场，最后由模型预测控制（MPC）在线采样合成连续抗扰轨迹，在真实机械臂日常操作基准上将静态成功率从原语基线的 $24.0\\%$ 拉升至 **$88.0\\%$**，动态人为干扰下仍保持 **$70.0\\%$**（基线跌至 $0.0\\%$）。

---

## 场景与核心痛点

思考一条充满空间约束的真实操作指令：“关上上面的抽屉，小心别碰到旁边立着的花瓶。”

要在三维物理空间执行这句话，系统遇到了“高层语义丰富”与“低层连续轨迹稠密”之间的表征断层：

1. **直接让 LLM 输出连续三维轨迹不可行**：一段 3 秒钟、$20\text{ Hz}$ 的机械臂末端轨迹包含 $60$ 个六自由度位姿点（$360$ 个浮点数），不仅远超语言模型的空间几何心算能力，且一旦环境物体在中途移动 $5\text{ cm}$，整条静态轨迹即告报废。
2. **手工动作原语（Motion Primitives）切掉了路径约束**：传统模块化方案只暴露 `close_drawer()` 或 `pick_and_place(A, B)`——原语内部走死板直线插值，高层 LLM 根本没有接口把“中途绕开花瓶 $15\text{ cm}$、靠近花瓶时减速到一半”传进底层轨迹规划里。
3. **端到端 VLA 面临长尾组合饥渴**：要在端到端模仿学习里覆盖任意“动词 + 避障物 + 速度/姿态修饰词”的自由组合，需要极其昂贵的配对遥操作轨迹。

VoxPoser 的核心破局点是：**虽然 LLM 写不出精确无碰撞的 60 步关节控制序列，但它极擅长写几行 NumPy 数组切片和距离场赋值代码来定义“空间里哪个格子该去（高价值）、哪个格子该躲（高代价）、哪个区域该慢速或旋转夹爪”**——只要把语言翻译成三维空间上的稠密标量/向量场，剩下的连续轨迹搜索用现成的零训练采样优化器就能实时解出。

---

## 方法拆解

VoxPoser 将机械臂工作空间离散化为分辨率 $W \times H \times D$（典型如 $100 \times 100 \times 100$，单格边长约 $1\text{ cm}$）的三维体素张量，通过**“LMP 代码合成场 → 视觉开放词汇三维锚定 → 采样轨迹优化 → 实时视觉重追踪闭环”**四步驱动真机。

```text
自然语言指令 l ("把垃圾扫进簸箕，避开桌上的水杯")
       │
       ▼  ① 分层 LMP 代码生成 (GPT-4 编写 4 类场构造函数: Affordance / Avoidance / Rotation / Velocity)
Python 体素操作程序 ──▶ 调用 `detect('cup')`
       │                      │
       │                      ▼  ② 开放词汇 VLM + RGB-D 反投影 (OWL-ViT 检测框 + SAM 掩码 + 深度相机内外参)
       │               物体三维点云簇 P_cup ⊂ R^3 及体素网格索引 (i, j, k) (后续由视频掩码追踪器高频跟踪!)
       ▼
在 3D 体素网格 V ∈ R^{W×H×D} 上赋值 + 高斯空间平滑:
  • 亲和吸引场 V_aff(x) : 目标点设 +1 经欧氏距离变换平滑衰减
  • 避障排斥场 C_obs(x) : 水杯体素膨胀半径 r 内设高惩罚代价
  • 姿态/速度场 R(x), v(x): 指定区域末端目标朝向与速度缩放系数
       │
       ▼  ③ 零训练在线轨迹优化 (MPC 采样规划器在总代价场 J(τ) 上搜最小代价末端路径 + IK)
实时闭环执行 (人手突然挪动水杯 ──▶ 追踪器更新 P_cup ──▶ 重新执行已缓存的 Python 场函数刷新 V ──▶ MPC 毫秒级改道)
```

### 1. 语言模型程序合成多维三维体素场

针对一条可能包含多子阶段的长指令（例如先抓住抽屉把手，再沿水平轴推入关紧），顶层 Composer LMP 先将任务拆为若干顺序子阶段，再调用子 LMP 为当前阶段生成四张同维度的三维空间体素图（以末端执行器或被夹持物体为控制主体）：

- **位置亲和力场（Affordance Map）$\mathcal{M} _ {\text{aff}} \in \mathbb{R}^{W \times H \times D}$**：LLM 在目标位置（如 `handle.position` 或“盘子正上方 $10\text{ cm}$”即 `plate_voxel + [0, 0, 10]`）写入高值 $1$，随后系统自动应用三维欧氏距离变换（Distance Transform）或高斯核卷积，把孤立单点扩散成全局连续可导的吸引漏斗——哪怕机械臂远在 $50\text{ cm}$ 外也能顺着梯度滑向目标；
- **避障约束代价场（Avoidance / Constraint Map）$\mathcal{M} _ {\text{obs}} \in \mathbb{R}^{W \times H \times D}$**：LLM 在指令点名要避开的物体（如尖刀、易碎花瓶）体素掩码周围按语义安全裕度写入高排斥值并做球形膨胀平滑；
- **末端旋转场 $\mathcal{M} _ {\text{rot}} \in SO(3)^{W \times H \times D}$、速度场 $\mathcal{M} _ {\text{vel}} \in \mathbb{R} _ +^{W \times H \times D}$ 与夹爪开合场 $\mathcal{M} _ {\text{grip}} \in \lbrace 0, 1 \rbrace^{W \times H \times D}$**：例如“靠近花瓶时放慢速度”直接由 LLM 生成 `vel_map[near_vase_mask] = 0.5`；“抓把手时夹爪对准把手表面法向”直接写 `rot_map[:] = -handle.normal`。

### 2. 视觉三维锚定与高频闭环重评估（为什么抗扰不慢？）

如果每走一步都要重新请求 GPT-4 生成 Python 代码，长达数秒的 API 延迟根本不可能躲开突然伸过来的人手。VoxPoser 在这里做了一个极其漂亮的系统解耦：

1. **首帧视觉三维反投影**：阶段开始时，调用 **OWL-ViT**（开放词汇检测）+ **Segment Anything (SAM)** 在多视角 RGB-D 画面中抠出目标像素掩码，按针孔相机反投影公式 $\mathbf{p} _ b = \mathbf{T} _ {bc} \tilde{\mathbf{p}} _ c$（见 [Ch03](../guide/ch03-prerequisites.md) §3.2）投回机械臂基座空间并体素化；
2. **代码缓存 + 视频追踪高频刷新**：**GPT-4 在整个子阶段只被调用一次**！它生成的是一段以物体实时属性为输入的**动态 Python 函数** $\mathcal{F}(\text{scene\\_objects})$。在机械臂运动过程中，轻量级视频目标掩码追踪器以高帧率持续追踪水杯、抽屉在三维空间的新点云位置，系统只需在本地毫秒级重跑一遍已缓存的 Python 函数 $\mathcal{F}$，整张三维吸引场与避障场就随着移动的物体实时平移变形！

### 3. 零训练 MPC 轨迹规划与可选在线动力学学习

给定当前时刻刷新后的三维吸引价值场 $\mathcal{V}(\mathbf{p})$ 与避障惩罚场 $\mathcal{C}(\mathbf{p})$，运动规划器在预测时域 $H$ 内对候选末端三维路径 $\tau = (\mathbf{p} _ 1, \dots, \mathbf{p} _ H)$ 最小化复合路径目标函数：

$$J(\tau) = \sum _ {t=1}^{H} \left[ -\mathcal{V}(\mathbf{p} _ t) + \lambda _ {\text{obs}} \, \mathcal{C}(\mathbf{p} _ t) + \lambda _ {\text{smooth}} \lVert \mathbf{p} _ t - \mathbf{p} _ {t-1} \rVert _ 2^2 \right]$$

规划器采用零训练随机采样/贪心局部搜索结合样条平滑选出最优下一步路径点 $\mathbf{p} _ 1^{\ast}$，叠加该体素处的目标姿态 $\mathcal{M} _ {\text{rot}}(\mathbf{p} _ 1^{\ast})$、速度缩放 $\mathcal{M} _ {\text{vel}}(\mathbf{p} _ 1^{\ast})$ 与夹爪状态，交由逆运动学（IK）与底层阻抗控制器执行。

此外，论文还展示了一个附加收益：因为已有了现成的三维目标代价函数 $J(\tau)$，对于“用扫帚扫垃圾”这类涉及非抓握工具接触、难以直觉建模物体推移关系的任务，机器人只需在现场做几分钟极少量探索交互，在线拟合一个轻量级环境状态转移网络 $\hat{s} _ {t+1} = f _ \phi(s _ t, a _ t)$ 接入上述 MPC 目标，就能显著改善接触推移动作的精度。

---

## 关键实验与消融结论

### 1. 真机日常操作与动态干扰主实验（论文 Table 1）

在搭载多视角 RGB-D 相机的实体机械臂平台上，论文选取 5 类极具代表性的日常操作任务（每项任务各测 $n=10$ 次，总计 50 次静态 + 50 次动态对抗干扰试验；动态干扰包括在机械臂伸向抽屉或餐具中途，实验员突然用手推走目标物体、移动障碍物或把刚关上的抽屉重新拉开），正面对决无体素场的 `LLM + Primitives`（即 [Code as Policies](/papers/code-as-policies/) 风格原语串联基线）：

| 真实机械臂评测任务 | 任务几何与物理挑战点 | LLM + Primitives (静态) | LLM + Primitives (**动态干扰**) | **VoxPoser (静态)** | **VoxPoser (动态干扰)** |
|------------------|---------------------|------------------------|-------------------------------|--------------------|------------------------|
| **Move & Avoid** | 按指定轨迹移动物体并中途绕开障碍物 | 0% (0/10) | 0% (0/10) | **90%** (9/10) | **80%** (8/10) |
| **Set Up Table** | 多步摆盘放餐具并满足相对空间方位 | 70% (7/10) | 0% (0/10) | **90%** (9/10) | **70%** (7/10) |
| **Close Drawer** | 连续直线推进铰接抽屉直至完全闭合 | 0% (0/10) | 0% (0/10) | **100%** (10/10) | **70%** (7/10) |
| **Open Bottle** | 对准瓶盖接触旋转打开（精细对位） | 50% (5/10) | 0% (0/10) | **70%** (7/10) | **50%** (5/10) |
| **Sweep Trash** | 持工具连续横扫聚拢桌面散落物 | 0% (0/10) | 0% (0/10) | **90%** (9/10) | **80%** (8/10) |
| **五项任务总平均** | — | **24.0%** | **0.0%** | **88.0%** | **70.0%** |

这组对照把“三维稠密价值场 vs 预封装抓放原语”的代差展现得淋漓尽致：
- 在 `Move & Avoid`、`Close Drawer` 和 `Sweep Trash` 三项任务上，传统 `pick-and-place` 原语基线在静态下就是 **$0\\%$**——因为原语没有中间路径排斥接口，也做不了铰接件连续推拉和持扫帚贴桌清扫；VoxPoser 靠三维势场零训练全部拿到 **$90\\%\text{--}100\\%$**。
- 一旦施加动态人为干扰，一次性开环跑完原语脚本的基线全线归零（**$0.0\\%$**），而依托“缓存场函数 + 视频掩码实时重投影 + 在线 MPC”的 VoxPoser 依然稳在 **$70.0\\%$**。

### 2. RLBench 仿真泛化与行为涌现观察

在 RLBench 模拟器的数十项已见/未见组合指令评测中，VoxPoser 同样大幅领先零样本代码原语基线与多任务模仿学习基线，并展现出直接利用现成三维价值场估计物体物理参数（如通过试探性轻推估算未知滑块质量以规划后续推力）等涌现能力。

---

## 失效边界与工程代价

1. **只管末端“点位势场”，难以表达全身避障与复杂高维姿态耦合约束**：三维体素场主要定义在末端执行器（或单一抓持点）的 $(x, y, z) \in \mathbb{R}^3$ 平移空间上（旋转只作为附加在体素上的逐点目标值，而非在完整 $SE(3)$ 六维流形上做联合规划）。因此它很难精确表达“保持酒杯倾斜恰为 $35^\circ$ 对准细瓶口倒酒且机械臂大臂肘部不碰吊柜”这类多关键点相对几何与全身运动学强耦合约束——这一局限直接催生了同一作者次年的精神续作 **ReKep（2024，关系关键点非线性约束优化）**。
2. **高度仰仗 RGB-D 深度质量与多相机标定**：体素索引完全由深度图反投影得来。一旦遇到透明玻璃杯、镜面金属壶导致红外结构光深度缺失，或者手眼外参标定存在厘米级偏差，吸引峰与避障峰就会在三维空间整体画歪；若换到单目纯 RGB 平台则无法直接运行。
3. **感知追踪丢失与 LLM 代码逻辑翻车**：在杂乱堆叠或机械手严重遮挡目标时，OWL-ViT 首帧误检或 SAM 视频追踪跟丢目标会把吸引场锁定在错误物体上；同时遇到跨越 5–6 个隐含物理子阶段的复杂任务时，GPT-4 一次性生成的阶段切分与法向方向符号（如 `+normal` 写成 `-normal`）仍会出现致命逻辑错误（比如 Table 1 中 `Open Bottle` 在干扰下掉至 $50\\%$）。
4. **体素分辨率与工作空间尺度的立方显存矛盾**：$100^3$ 体素覆盖 $1\text{ m}^3$ 桌面时分辨率为 $1\text{ cm}$，对毫米级精密插销（$<1\text{ mm}$ 公差）显得过粗；若把分辨率加密 10 倍到 $1\text{ mm}$，三维网格体素数将暴涨 $1000$ 倍至 $10^9$，实时距离变换与场刷新将难以为继。

---

## 技术谱系与导读关联

- **主线章节**：对应导读 [Ch04: 11 个主题全景图](../guide/ch04-landscape.md)、[Ch05: 两条技术路线](../guide/ch05-two-paradigms.md) 与 [Ch10: 高层规划](../guide/ch10-planning.md)，是“大模型生成可解释几何中间表征”路线的里程碑代表作。
- **技术演进坐标**：
  - 直接前驱：[Code as Policies](/papers/code-as-policies/) 让 LLM 写代码调离散技能，VoxPoser 让 LLM 写代码在三维连续空间“画势场”，彻底拆掉了预定义运动原语的围墙；
  - 后续演进：从稠密三维体素场（VoxPoser, 2023）$\to$ 稀疏三维关系关键点约束（ReKep, 2024），并与扩散/流匹配轨迹生成（[Diffusion Policy](/papers/diffusion-policy/)、[π0](/papers/pi0/)）形成“高层显式空间约束引导 + 底层生成式灵巧执行”的融合方向。

---

## 原文信息

- **标题**：VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models
- **作者**：Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, Li Fei-Fei（Stanford University, UIUC）
- **发表**：CoRL 2023（arXiv: [2307.05973](https://arxiv.org/abs/2307.05973)）
- **项目主页**：[https://voxposer.github.io](https://voxposer.github.io)

```bibtex
@inproceedings{huang2023voxposer,
  title     = {VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models},
  author    = {Huang, Wenlong and Wang, Chen and Zhang, Ruohan and Li, Yunzhu and Wu, Jiajun and Fei-Fei, Li},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2307.05973}
}
```
