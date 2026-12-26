---
title: "RealMirror: A Comprehensive, Open-Source Vision-Language-Action Platform for Embodied AI"
slug: realmirror
topic: dataset-eval
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2509.14687"
venue: arXiv
year: 2025
era: frontier
num: 164
generated_at: 2026-07-14
---

# RealMirror：融合 3DGS 数字孪生配准与人形双臂 VLA 闭环评测的开源研发平台

## 一句话总结（TL;DR）

RealMirror 面向双臂人形机器人（智元远征 **ZHIYUAN A2 / AgiBot A2**）构建了一套打通“高保真数字孪生重建 $\to$ WebXR/VR 低延迟遥操采数 $\to$ 多架构 VLA 统一训练与基准评测 $\to$ 零样本真机迁移”的开源平台：通过 **3D Gaussian Splatting（3DGS）+ CAD 物理资产混合建模**与 **SfM + ICP 跨空间几何/相机配准**消除视觉与视角鸿沟，构建含 $5$ 大双臂场景共 $1,200$ 条轨迹的标准基准，实测对比了 ACT（$73.55\%$）、Diffusion Policy（$75.15\%$）与 SmolVLA（$79.75\%$），并使纯仿真训练策略**零真机微调（Zero-Shot）**直上物理 ZHIYUAN A2 取得抓放 $92.86\%$、双杯小球转移 $71.43\%$ 的成功率。

---

## 场景与核心痛点

随着具身智能从单臂桌面台架迈向具备双 $7\text{-DoF}$ 手臂的人形机器人（Humanoid Manipulation），研发团队在落地视觉-语言-动作（VLA）模型时面临三重工程断层：

1. **人形真机采数昂贵且碰撞风险高**：全尺寸人形机器人本体造价昂贵、双臂运动链长且自碰撞包络复杂；在真实厨房或产线反复遥操作采集上千条试错轨迹不仅损耗关节减速器，一旦双臂协同失步还极易打碎器皿或危及旁人。
2. **传统多边形仿真器的“外观鸿沟 + 机位偏差”阻断零样本 Sim2Real**：传统仿真平台（如默认光栅化材质下的 Isaac Sim 或 MuJoCo）不仅表面光照反射失真（Photometric Gap），更致命的是仿真里手工摆放的虚拟相机与真实人形机器人头部/躯干相机的实际安装外参往往存在几度俯仰角或数厘米平移误差（Viewpoint Gap）。端到端视觉策略对像素坐标极其敏感，纯仿真训出的高分权重一上真机就会系统性抓偏数厘米。
3. **缺乏同场检验不同动作解码范式的人形双臂操作基准**：现有开源基准大多局限在单臂静态桌面（如 [CALVIN](/papers/calvin/)、[LIBERO](/papers/libero/)），缺少在同一台人形双臂本体上同时覆盖**左右手物品交接、推拉铰链家电、移动传送带动态抓取与亚厘米级双臂对准倾倒**的统一评测集，导致社区难以看清一次性动作分块（[ACT](/papers/act-aloha/)）、多步迭代去噪（[Diffusion Policy](/papers/diffusion-policy/)）与轻量预训练 VLA（[SmolVLA](/papers/smolvla/)）在延迟与精度上的真实取舍。

RealMirror 的核心设计就是造一面**物理与光度严格对齐真实机器人的“数字研发镜子”**：先用真实场地影像把物理世界镜像进仿真器，在镜中低成本采数、训练并横向体检各类 VLA，再把训好的策略无缝镜像回真实人形机器人执行。

---

## 方法拆解

### 1. 五阶闭环系统架构与数字孪生混合管线

RealMirror 将场景重建、数据采集、训练推理与虚实迁移整合为标准化五阶流水线：

```
[1. 虚实混合资产与场景构建]
  • 真实场地与机器人多视角照片 ──► 3D Gaussian Splatting (3DGS) 高保真光度外观场
  • 可交互操作物单图/扫描       ──► 生成式 3D 模型 + 水密物理 CAD 碰撞资产 (Isaac Sim PhysX)
  │
  ▼  [2. 跨空间严格几何与相机配准 (ICP + SfM)]
  • ICP 点云配准: 求解 (R*, t*) ∈ SE(3) 将 Isaac Sim 物理 CAD 骨架对齐进 3DGS 光度坐标系
  • SfM 相机反解: 用真机实拍帧 I_robot 匹配 3DGS 特征场，1:1 复刻真机相机内外参 (K, T_W^C)
  │
  ▼  [3. 低成本低延迟双臂遥操采数]
  • WebXR / PICO VR 上半身双臂动捕遥操作 ──► 采集 5 大人形操作场景 × 240 条 = 1,200 条多视角 BGR+状态轨迹
  │
  ▼  [4. 统一 VLA 训练与自动化镜像评测 (100k steps, batch size = 16)]
  • 同场对比三类代表架构: ACT (CVAE 动作块) | Diffusion Policy (条件去噪) | SmolVLA (VLM + 流匹配专家)
  │
  ▼  [5. 零样本真机直接部署 (Zero-Shot Sim2Real)]
  • 纯镜像仿真训练权重免微调直部署物理 ZHIYUAN A2 双臂人形机器人 (抓放 92.86% / 双杯转移 71.43%)
```

### 2. 3DGS + PhysX 混合渲染与 ICP/SfM 跨空间配准数学模型

单纯的 3DGS 具备照片级新视角合成能力，但高斯椭球本身没有刚体接触力学，夹爪碰上去会直接穿模；而单纯的 Isaac Sim PhysX 网格有精确接触物理，表面纹理却显虚假。RealMirror 采用**“底层 PhysX 算刚体动力学接触 + 表层 3DGS 渲真实相机画面”**的双引擎耦合方案，并通过两步数学配准消除虚实几何错位：

1. **ICP（Iterative Closest Point）物理骨架与高斯场对齐**：从 Isaac Sim 机器人底座及静态工作台的 CAD 表面采样三维点集 $\lbrace \mathbf{p} _ i^{\text{sim}} \rbrace _ {i=1}^{N}$，与 3DGS 重建出的三维高斯中心点集 $\lbrace \mathbf{q} _ i^{\text{gs}} \rbrace _ {i=1}^{N}$ 建立最近邻对应，迭代最小化刚体配准残差求解全局坐标变换 $(\mathbf{R}^{\star}, \mathbf{t}^{\star}) \in \text{SE}(3)$：

$$(\mathbf{R}^{\star}, \mathbf{t}^{\star}) = \arg\min _ {\mathbf{R} \in \text{SO}(3), \, \mathbf{t} \in \mathbb{R}^{3}} \sum _ {i=1}^{N} \lVert \mathbf{R} \mathbf{p} _ i^{\text{sim}} + \mathbf{t} - \mathbf{q} _ i^{\text{gs}} \rVert _ 2^2$$

   物理引擎每推进一个仿真步，各可动连杆与物体的更新位姿即通过 $(\mathbf{R}^{\star}, \mathbf{t}^{\star})$ 同步驱动对应高斯簇刚性变换，保证“物理摸到的边缘就是视觉看到的边缘”。
2. **SfM（Structure-from-Motion）真机相机机位复刻**：采集真实 **ZHIYUAN A2** 机载相机在静止零位拍下的真实图像 $I _ {\text{robot}}$，将其插入构建 3DGS 所用的 SfM 稀疏特征点云中联合做光束法平差（Bundle Adjustment），精确解出真机相机相对于场景世界坐标系的 $6\text{-DoF}$ 外参矩阵 $\mathbf{T} _ {W}^{C}$ 与内参矩阵 $\mathbf{K}$，并在仿真器中按完全相同的 $(\mathbf{K}, \mathbf{T} _ {W}^{C})$ 实例化虚拟渲染相机。

**最小相机外参失配像素偏移手算算例（为何省掉 SfM 配准会导致双杯转移必败？）**：
设人形机器人头部主俯视相机分辨率为 $640 \times 480$、焦距 $f = 600\text{ px}$，工作台面距镜头光心深度 $Z = 0.75\text{ m}$。
- **未做 SfM 视觉配准（人工卷尺量测摆虚拟相机）**：即使机械结构安装极认真，头部云台俯仰角仍极易存在 $\Delta \theta = 2.5^\circ \approx 0.0436\text{ rad}$ 的微小零位偏差。根据针孔投影模型，同一桌面目标点在仿真与真机画面中的纵向像素偏移量为：

$$\Delta v \approx f \cdot \tan(\Delta \theta) \approx 600 \times 0.0436 \approx \mathbf{26.2\text{ px}}$$

  折算回 $Z = 0.75\text{ m}$ 处的三维操作台面，纯仿真训练出的视觉策略在真机上伸手时会产生系统性空间定标偏移：

$$\Delta Y = Z \cdot \tan(\Delta \theta) = 750\text{ mm} \times 0.0436 \approx \mathbf{32.7\text{ mm}}$$

- 在 **Cup-to-Cup Transfer**（左手持杯向右手杯口倾倒直径约 $20\text{ mm}$ 的小球，杯口有效重叠容差 $< 12\text{ mm}$）或 **Can Stacking**（易拉罐直径约 $66\text{ mm}$，叠放偏心 $> 15\text{ mm}$ 即倾覆）任务中，$3.27\text{ cm}$ 的系统偏差意味着**小球 $100\%$ 撒出杯外**。
- **启用 SfM + ICP 视觉配准后**：相机重投影误差被收敛至 $\Delta v \le 1.5\text{ px}$，对应桌面三维定位系统误差压缩至 $\frac{1.5}{600} \times 750\text{ mm} \approx \mathbf{1.88\text{ mm}}$，低于双臂精细交接的几何容差下限，从而支撑零真机样本直接迁移。

### 3. 人形双臂五维能力评测集设计（原文 Table II）

依托 WebXR 低延迟双臂遥操作接口，RealMirror 围绕 ZHIYUAN A2 构建了覆盖五大核心操作技能（基础抓放、双臂协同交接、铰链推拉、传送带动态抓取、亚厘米精密控制）的 **$1,200$ 条标准化演示轨迹**（每场景严格均衡采集 $240$ 条）：

1. **Kitchen Cleanup（厨房台面清理，$240$ 条）**：左臂拾取散落的薯片袋、绿茶/柠檬茶盒，在空中递交给右臂并精准投入右侧收纳篮（考察跨工作空间双臂接力）。
2. **Air Fryer Manipulation（空气炸锅操作，$240$ 条）**：拉开带阻尼滑轨的空气炸锅炸篮、双臂配合放入或取出鸡肉卷并推回闭合（考察受限轨迹推拉与双臂分工）。
3. **Assembly Line Sorting（流水线动态分拣，$240$ 条）**：面对持续匀速运动的传送带，实时预判提前量动态抓取移动工件并双臂分类归置（专门考验策略闭环推理延迟与运动预判）。
4. **Cup-to-Cup Transfer（双杯对准倾倒转移，$240$ 条）**：双臂分别抓起两只水杯，在空中完成杯口毫米级空间对齐并旋转腕部将杯内物体倒入对侧杯中。
5. **Can Stacking（易拉罐高精度堆叠，$240$ 条）**：拾取圆柱形易拉罐垂直平稳叠放至底层罐顶，释放夹爪瞬间不发生侧向刮擦倾倒。

---

## 关键实验与消融

### 1. 三大代表性 VLA / 模仿策略同场横向评测（原文 Table II & Table III）

为保证绝对公平，论文在同一批 $1,200$ 条轨迹（多视角图像 + 关节本体状态）上统一训练 **[ACT](/papers/act-aloha/)**、**[Diffusion Policy](/papers/diffusion-policy/)** 与 **[SmolVLA](/papers/smolvla/)** 各 **$100,000$ 步（`batch_size = 16`）**，各场景闭环测试成功率（%）对比如下：

| 评测场景（每项 $240$ 条训练轨迹） | 核心考察技能维度 | ACT | Diffusion Policy | SmolVLA | 胜出模型与机制归因 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Kitchen Cleanup** | 抓放 + 双臂空中递交 | **$100.00\%$** | $99.00\%$ | $99.75\%$ | 大尺度刚体抓递三者均近饱和 |
| **Air Fryer Manipulation** | 抓放 + 铰链推拉 + 双臂配合 | $77.75\%$ | **$85.50\%$** | $83.00\%$ | 扩散去噪更擅长拟合拉抽屉多模态轨迹弧线 |
| **Assembly Line Sorting** | **传送带移动目标动态抓取** + 双臂 | **$95.00\%$** | $88.00\%$ | $86.00\%$ | **ACT 单次前向延迟最低，动态追赶提前量最准** |
| **Cup-to-Cup Transfer** | 双臂协同 + 空中对准倾倒 | $55.50\%$ | $63.50\%$ | **$68.00\%$** | VLM 空间语义先验 + 流匹配提升双臂相对位姿精度 |
| **Can Stacking** | **亚厘米级垂直堆叠精密控制** | $39.50\%$ | $39.75\%$ | **$62.00\%$** | **SmolVLA 较 ACT/DP 暴涨逾 $+22$ 个百分点** |
| **五场景总平均（Average）** | **综合多技能双臂基准** | **$73.55\%$** | **$75.15\%$** | **$79.75\%$** | **SmolVLA 综合领先，但静态精度与动态延迟呈鲜明权衡** |

这张同场对决表揭示了一条极容易被单任务论文掩盖的**工程权衡定律**：
- **准静态高精度场景选预训练 VLA + 流匹配**：在最难的 `Can Stacking` 上，从零训练的 ACT（$39.50\%$）与 Diffusion Policy（$39.75\%$）双双卡在四成以下，而融合预训练视觉语言骨干与流匹配动作专家的 **SmolVLA 跃升至 $62.00\%$**；
- **动态高速运动场景选超低延迟单次前向架构**：在传送带持续移动的 `Assembly Line Sorting` 上，**参数最轻、一次前向直接吐出整段动作块的 ACT（$95.00\%$）反超了需要多步迭代去噪/积分的 Diffusion Policy（$88.00\%$）与参数更大的 SmolVLA（$86.00\%$）**——当目标物体以恒定速度移动时，哪怕多出几十毫秒的推理延迟也会转化为厘米级的动态滞后误差。

### 2. 物理 ZHIYUAN A2 零样本 Sim2Real 部署实测

论文将仅在 RealMirror 3DGS 混合镜像环境中训练出的 ACT 策略权重，**不做任何真机轨迹微调（Zero-Shot without Fine-Tuning）**，直接部署到真实物理 **ZHIYUAN A2** 人形机器人上执行两项跨难度真机测试：
- **真机桌面抓放（Real-World Pick-and-Place）**：取得 **$92.86\%$** 的零样本执行准确率；
- **真机双臂双杯小球倾倒转移（Real-World Ball Transfer）**：在需要左右两臂协同端起杯子并在空中精确对准倾倒的条件下，零样本准确率达到 **$71.43\%$**，证实“3DGS 光度重建 + ICP/SfM 几何相机配准”能大幅压缩纯视觉策略的虚实迁移损耗。

---

## 失效边界与工程代价

1. **3DGS 弥合了“光子外观鸿沟”，但填不平“接触动力学鸿沟”**：3DGS 只负责让虚拟相机拍到的像素逼近真实世界，底层接触物理依然完全依赖 Isaac Sim 的刚体近似。真机双杯转移从近百仿真表现回落至 $71.43\%$，主因正是真实夹爪橡胶指垫的摩擦形变、空气炸锅卡扣的非线性静摩擦阻尼，以及人形双臂谐波减速器的柔顺回差与仿真刚体参数存在偏差。
2. **动态大遮挡下的 3DGS 渲染伪影与光照固化**：3DGS 把采集重建那一刻的房间环境光照直接烘焙进了高斯球谐系数里；若真机部署时房间开关窗帘导致强阴影变化，或机械臂大幅运动进入重建拍摄视角稀疏的背面盲区产生漂浮高斯伪影（Floaters），策略鲁棒性会显著退化。
3. **场地数字化前置成本限制“开箱泛化”**：每进入一个全新真实工作间，都必须先人工环绕拍摄多视角图像跑通 SfM 稀疏重建、3DGS 训练、CAD 物体对齐与 ICP 标定，属于“一对一定制高保真孪生镜子”，而非无需扫描即可走进陌生家庭干活的开放零样本泛化。
4. **上半身定点操作尚未触及全身移动平衡耦合**：当前基准的 $5$ 类场景均在人形机器人站立固定于操作台前的姿态下完成，尚未纳入双足行走全身动力学平衡（Whole-Body Control）与腰膝下蹲大范围移动操作。

---

## 技术谱系与导读关联

- **虚实镜像评测谱系定位**：RealMirror 与 **[SIMPLER](/papers/simpler-env/)**（针对 WidowX / Google Robot 单臂在 ManiSkill 中做绿幕贴图与系统辨识实虚对齐）一脉相承，但引入了 **3DGS 实景三维辐射场 + SfM/ICP 严格几何相机配准**，并将本体升级为双臂人形机器人 ZHIYUAN A2，同时把 WebXR 遥操采数与训练评测打包为一体开源栈。
- **导读与站内论文联动**：对应本站导读 [Ch17：Sim-to-Real 虚实迁移](../guide/ch17-sim-to-real.md)、[Ch21：数据集全景](../guide/ch21-datasets.md) 与 [Ch12：开源 VLA 与轻量化演进](../guide/ch12-openvla-vlas-mla.md)：
  - 平台内评测的三大核心策略架构与推理延迟机制可对照阅读 [ACT-ALOHA](/papers/act-aloha/)、[Diffusion Policy](/papers/diffusion-policy/)、[SmolVLA](/papers/smolvla/) 及开源工具链底座 [LeRobot](/papers/lerobot/)；
  - 关于如何将 3DGS 与生成式三维网格转化为带物理碰撞与关节拓扑的可交互仿真资产，可延伸阅读本站综述笔记 [3D Generation for Embodied AI Survey](/papers/embodied-3d-generation-survey/) 与底层 GPU 物理平台 [Isaac Lab](/papers/isaac-lab/)。

---

## 原文信息

- **标题**：RealMirror: A Comprehensive, Open-Source Vision-Language-Action Platform for Embodied AI
- **发表状态**：arXiv preprint, 2025
- **链接**：[arXiv:2509.14687](https://arxiv.org/abs/2509.14687)

```bibtex
@article{realmirror2025,
  title   = {RealMirror: A Comprehensive, Open-Source Vision-Language-Action Platform for Embodied AI},
  author  = {RealMirror Team},
  journal = {arXiv preprint arXiv:2509.14687},
  year    = {2025},
  url     = {https://arxiv.org/abs/2509.14687}
}
```
