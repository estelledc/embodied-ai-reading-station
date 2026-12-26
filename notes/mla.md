---
title: "MLA: Multisensory Language-Action Model"
slug: mla
difficulty: ⭐⭐⭐⭐
status: deep-read
task: required
来源: papers/mla/paper.md
generated_at: 2026-06-25
era: frontier
num: 6
topic: multimodal
year: 2024
venue: arXiv
---

# MLA: A Multisensory Language-Action Model for Multimodal Understanding and Forecasting in Robotic Manipulation

## 一句话总结（TL;DR）

MLA 面向盖章、擦白板、铲鸡蛋等**接触密集型（Contact-Rich）机械臂操作**，彻底砍掉了外挂 2D/3D 预训练编码器，将 **2D RGB 图像、3D 点云与指尖 6 维触觉力**经极薄切片后直接喂入 **LLaMA-2-7B**，利用相机内外参三维投影在第 8 层施加**词元级空间位置对比对齐**，并在后训练阶段挂载**推理时零开销的未来关键帧多感官预测解码器**，配合 4 步 DDIM 扩散动作头，在真机单/双臂任务上分别超越 [π0](/papers/pi0/) 与 [SpatialVLA](/papers/spatialvla/) 达 **+12% / +24%**，在 [RLBench](/papers/rlbench/) 仿真中取得 **81%** 平均成功率。

---

## 场景与核心痛点

拿铲子贴着平底锅底把煎蛋完整铲起来放到吐司上，或者握着印章垂直按到纸面上直到印泥吃透后抬手——在这类**接触密集型操作**中，纯靠摄像头画面的传统 VLA 就像隔着玻璃戴厚手套干活：当印章底面刚贴上纸张时，2D 画面上像素已经完全静止且被夹爪遮挡，究竟是“悬空差 2 毫米没印上”还是“已经按到底产生了足够法向与切向阻力”，只有**三维几何深度 + 指尖触觉传感器**同时在场才能分辨。

在 MLA 之前，给 VLA 补齐三维与触觉感知、强化物理动力学理解卡在三重结构性弯路上：

1. **纯 2D 视觉 VLA 缺乏深度遮挡几何与接触力反馈**：[OpenVLA](/papers/openvla/) 与 [π0](/papers/pi0/) 仅接收 2D RGB 图像与文本指令，无法直接度量工具尖端与曲面的三维间隙及接触切向力突变，在接触密集真机任务上频繁铲空、漏擦或压毁物体。
2. **每加一种传感器就外挂一个独立重型编码器，既慢又“频道错位”**：[SpatialVLA](/papers/spatialvla/) 等方案靠外挂预训练 2D 编码器（如 [SigLIP](/papers/siglip/)）和 3D 编码器（如 Lift3D）拼特征。但互联网图文对比训出来的 SigLIP 只关心“图里是不是鸡蛋”（高层语义不变性），刻意抹平了机械臂控制最需要的毫米级像素坐标特征；且外挂 3D/触觉编码器从未与 LLM 联合预训练过，表征流形严重割裂——MLA 原论文消融实测：**在相同底座上强行加装 SigLIP + Lift3D 外挂编码器，不仅拖慢推理，操作成功率反而倒退 7 个百分点**！
3. **世界模型辅助预测局限于单模态 2D 像素**：DreamVLA、CoT-VLA 等工作尝试让模型预测未来帧画面来逼出动力学直觉，但它们只预测二维 RGB 图，既不管未来三维点云几何形变，也不预测下一关键时刻指尖会受到多大的接触反力。

![Figure 1：传统纯 2D 外挂编码器 VLA（上）与 MLA 无编码器多感官理解及未来预测架构（中）对比，以及真机单臂（68% vs 55%/44%）、真机双臂（53% vs 46%/33%）与 RLBench 仿真（81% vs 65%/46%）核心胜出幅度（下）](../papers/mla/images/img_000.jpg)

---

## 方法拆解

### 1. 无编码器三感官极简切片与 LLaMA-2 早期统一感知

MLA 以 Prismatic VLM 初始化的 **LLaMA-2-7B**（32 层 Transformer，隐藏维 $d _ {h} = 4096$）为唯一计算主干，**彻底移除所有模态专用深层编码器**，直接用三个极薄切片器把异构物理信号转为 $4096$ 维词元序列送入 LLM 第 1 层（见下方原论文图 2a）：

![Figure 2：MLA 整体架构与训练配方——(a) 图像/点云/触觉轻切片直通 LLM、第 8 层相机投影空间位置对比对齐、末层未来多感官解码器与扩散动作去噪；(b) 预训练 → SFT 对齐 → 后训练未来预测三级递进流程](../papers/mla/images/img_003.jpg)

- **2D 图像切片器（Image Tokenizer）**：输入 RGB 图像 $I _ {t} \in \mathbb{R} ^ {224 \times 224 \times 3}$，按 $14 \times 14$ 无重叠网格切为 $16 \times 16 = 256$ 个小块，仅经**单层线性投影**映射为 $\mathbf{f} ^ {\text{img}} \in \mathbb{R} ^ {B \times 256 \times 4096}$（序列长 $N _ {\text{img}} = 256$）。
- **3D 点云切片器（3D Point Cloud Tokenizer）**：输入深度相机采样点云 $P _ {t} \in \mathbb{R} ^ {B \times 1024 \times 3}$，通过 $3$ 个级联的轻量局部几何块——每块执行**最远点采样（FPS）选锚点 + K 近邻（KNN）聚局部点簇 + 单层可学习线性层**——将 $1024$ 个三维点压缩为等长的 $N _ {\text{pc}} = 256$ 个点云词元 $\mathbf{f} ^ {\text{pc}} \in \mathbb{R} ^ {B \times 256 \times 4096}$，其中第 $i$ 个词元携带确定的三维锚点中心坐标 $\mathbf{p} _ {i} \in \mathbb{R} ^ {3}$。
- **指尖触觉切片器（Tactile Tokenizer）**：夹爪左右指尖各贴一片他山（Tashan TS-E-A）触觉传感器，每片实时输出 $6$ 个物理量（法向正压力 $1$ 维、切向摩擦力幅值 $1$ 维、切向力方向分量 $2$ 维等共 $6$ 通道），双指共 $12$ 维低维力向量，经过一个极简 MLP 直接投射为 **$1$ 个触觉词元** $\mathbf{f} ^ {\text{tac}} \in \mathbb{R} ^ {B \times 1 \times 4096}$（双臂配置则为 $2$ 个词元）。

在单臂设定下，三种感官加起来总共只有 $256 + 256 + 1 = 513$ 个感知词元，再拼上文本指令词元、本体关节状态词元 $S _ {t}$（MLP 嵌入）以及末尾专供扩散动作头去噪的噪声与时间步词元，组成统一张量 $\mathbf{f} \in \mathbb{R} ^ {B \times N _ {t} \times 4096}$ 一次喂入 LLaMA-2-7B。

### 2. 第 8 层相机几何投影词元级对比对齐（$\mathcal{L} _ {\text{contrastive}}$）

没有了预训练编码器，LLM 前几层凭什么知道“第 $i$ 个点云词元、触觉词元和第 $j$ 个图像补丁正在摸桌上的同一个鸡蛋”？如果像传统方法那样把同一帧的整图均值和整片点云均值拉近（帧级对比），空间局部对应依然一团糊。

MLA 的核心巧思是**用确定性的三维相机标定几何充当零误差监督老师**（针对第三人称标定相机）：
1. 利用相机内参矩阵 $K _ {\text{cam}} \in \mathbb{R} ^ {3 \times 3}$ 与外参变换 $[R \mid \mathbf{t}]$，将第 $i$ 个 3D 点云词元的锚点中心 $\mathbf{p} _ {i} \in \mathbb{R} ^ {3}$ 反投影到 2D 像素平面 $(u _ {i}, v _ {i})$，直接算出它落在 $16 \times 16$ 图像网格里的唯一补丁编号 $j ^ {\ast}(i) \in \lbrace 1, \dots, 256 \rbrace$；
2. 同理，由机械臂正向运动学直接读取触觉夹爪指尖在世界坐标系下的三维位置 $\mathbf{p} _ {\text{tac}} \in \mathbb{R} ^ {3}$，投影到同一图像平面锁定其所在的 2D 补丁 $j _ {\text{tac}} ^ {\ast}$ 及最近邻 3D 点云簇 $i _ {\text{tac}} ^ {\ast}$。

取出 LLaMA-2 **第 8 个 Transformer 块（Block 8）** 输出的词元隐藏特征，把落入同一物理空间格子的 $(\mathbf{f} _ {j ^ {\ast}(i)} ^ {\text{img}}, \mathbf{f} _ {i} ^ {\text{pc}})$ 及 $(\mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {j _ {\text{tac}} ^ {\ast}} ^ {\text{img}})$、$(\mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {i _ {\text{tac}} ^ {\ast}} ^ {\text{pc}})$ 设为正样本对，同帧其余 $255$ 个空间错位词元全部作为难负样本，优化温度 $\tau$ 缩放的词元级 InfoNCE 损失（原文 §III-C）：

$$\mathcal{L} _ {\text{img-pc}} = - \frac{1}{256} \sum _ {i = 1} ^ {256} \log \frac{\exp \left( \langle \mathbf{f} _ {j ^ {\ast}(i)} ^ {\text{img}}, \mathbf{f} _ {i} ^ {\text{pc}} \rangle / \tau \right)}{\sum _ {j = 1} ^ {256} \exp \left( \langle \mathbf{f} _ {j} ^ {\text{img}}, \mathbf{f} _ {i} ^ {\text{pc}} \rangle / \tau \right)}$$

$$\mathcal{L} _ {\text{tac-img}} = - \log \frac{\exp \left( \langle \mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {j _ {\text{tac}} ^ {\ast}} ^ {\text{img}} \rangle / \tau \right)}{\sum _ {j = 1} ^ {256} \exp \left( \langle \mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {j} ^ {\text{img}} \rangle / \tau \right)}, \quad \mathcal{L} _ {\text{tac-pc}} = - \log \frac{\exp \left( \langle \mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {i _ {\text{tac}} ^ {\ast}} ^ {\text{pc}} \rangle / \tau \right)}{\sum _ {i = 1} ^ {256} \exp \left( \langle \mathbf{f} ^ {\text{tac}}, \mathbf{f} _ {i} ^ {\text{pc}} \rangle / \tau \right)}$$

$$\mathcal{L} _ {\text{contrastive}} = \mathcal{L} _ {\text{img-pc}} + \mathcal{L} _ {\text{tac-img}} + \mathcal{L} _ {\text{tac-pc}}$$

为什么精准选在**第 8 层**？第 1–8 层恰好充当“内生多模态对齐编码器”，把异构像素、三维坐标和接触力在浅中层绑定为统一的空间物理表征，同时留出充裕的第 9–32 层（共 24 层）专心做跨模态动力学推理与动作去噪，避免像放在第 32 层那样与动作输出梯度直接打架。

### 3. 推理零开销的未来关键帧多感官预测（$\mathcal{L} _ {\text{future}}$）与扩散动作头

为了逼迫模型理解“铲子往前推 3 厘米会顶到鸡蛋底部并引发切向阻力跃升”这类物理因果，MLA 在第 32 层输出隐藏态 $\mathbf{h}$ 后并联三个轻量的 **4 层 Transformer 解码器**，联合预测**下一个动作转折关键帧（Keyframe $t + N$，按关节速度零点与夹爪状态跳变自动提取，而非几乎静止的相邻下一帧 $t + 1$）**的三感官状态：

- **前景未来图像预测（$\mathcal{L} _ {\text{img-pred}}$）**：利用同步深度图抠除无意义的背景桌面像素，仅在前景机械臂与目标物体区域计算预测 RGB 与未来关键帧真值 $I _ {t + N}$ 的均方误差（MSE，见下方原论文图 8）。
- **由粗到细未来点云预测（$\mathcal{L} _ {\text{pc-pred}}$）**：将未来关键帧真值点云 $P _ {t + N}$ 用 FPS + KNN 划分为 $G$ 个局部点块（每块 $M$ 个点），解码器先预测局部中心再细化邻点坐标 $\hat{P} \in \mathbb{R} ^ {G \times M \times 3}$，最小化双向 **Chamfer Distance（倒角距离）**：

$$\mathcal{L} _ {\text{pc-pred}}(\hat{P}, P _ {t + N}) = \frac{1}{\lvert \hat{P} \rvert} \sum _ {\hat{\mathbf{x}} \in \hat{P}} \min _ {\mathbf{x} \in P _ {t + N}} \lVert \hat{\mathbf{x}} - \mathbf{x} \rVert _ {2} ^ {2} + \frac{1}{\lvert P _ {t + N} \rvert} \sum _ {\mathbf{x} \in P _ {t + N}} \min _ {\hat{\mathbf{x}} \in \hat{P}} \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert _ {2} ^ {2}$$

- **未来触觉力预测（$\mathcal{L} _ {\text{tac-pred}}$）**：回归未来关键帧的低维触觉向量 MSE。三项相加得 $\mathcal{L} _ {\text{future}} = \mathcal{L} _ {\text{img-pred}} + \mathcal{L} _ {\text{pc-pred}} + \mathcal{L} _ {\text{tac-pred}}$。**最划算的工程设计在于：这三个预测解码器只在训练阶段反传梯度锤炼主干表征，部署推理时整块直接卸掉，推理延迟增加严格为 0！**

![Figure 8：MLA 在训练阶段对未来关键帧前景画面的预测效果可视化（每组左侧为去背景后的真实未来关键帧，右侧为模型根据当前多感官状态脑补生成的未来姿态与物体状态）](../papers/mla/images/img_001.jpg)

在动作输出端，针对单臂 $7$ 自由度末端增量 $\mathbf{a} _ {t} = (\Delta x, \Delta y, \Delta z, R _ {r}, R _ {p}, R _ {y}, g)$（双臂拼为 $14$ 自由度），MLA 不用 256-bin 离散分类，而在序列末尾噪声词元上采用 **DDPM 噪声预测 MSE 损失** $\mathcal{L} _ {\text{diff}} = \mathbb{E} _ {\boldsymbol{\epsilon}, k} \lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}(\mathbf{a} _ {t : t + H} ^ {(k)}, k, \mathbf{h}) \rVert _ {2} ^ {2}$；推理时通过 **DDIM 采样器仅迭代 $n = 4$ 步去噪**即可输出连续高精度多模态动作序列。

为了利用网上缺乏点云和触觉的海量公开机器人数据，训练分三步走：

```text
Stage 1 大规模预训练 (10 epochs)：28 个开源集 (OXE+DROID+RoboMIND, 570K 轨迹 / 36M 帧)
   └─► 仅喂 2D 图像+文本，点云与触觉槽位留空占位符，仅优化 L_diff
Stage 2 多感官监督微调 SFT (300 epochs)：真机 6 任务 × 200 条遥操作示范 (共 1200 条)
   └─► 填入真实 3D 点云 + 指尖触觉词元，激活第 8 层几何对齐：L_sft = L_diff + L_contrastive
Stage 3 未来生成后训练 Post-Training (100 epochs)：同上多感官真机数据
   └─► 挂载未来关键帧三解码器强化物理预判：L_post = L_diff + L_contrastive + L_future (推理时卸除预测头)
```

### 4. 最小手算算例：从 3D 点云/触觉坐标到 2D 补丁正样本索引与标定漂移边界

用一组具体数字把第 8 层跨模态正样本配对的针孔相机几何走一遍，同时算清它对相机外参标定误差有多敏感：

设输入图像缩放为 $224 \times 224$，切成 $14 \times 14$ 像素补丁网格（共 $16 \text{ 行} \times 16 \text{ 列} = 256$ 个补丁，行列索引 $0 \le r, c \le 15$，展平一维编号 $j ^ {\ast} = 16 r + c + 1$）。设第三人称 RealSense D455 相机等效内参焦距 $f _ {x} = f _ {y} = 224\text{ px}$、主点 $(c _ {x}, c _ {y}) = (112, 112)\text{ px}$。

1. **正样本精准命中**：某时刻机械臂夹爪指尖（也是某局部点云簇中心）经外参变换到相机坐标系下的三维位置为 $\mathbf{p} _ {c} = (X _ {c}, Y _ {c}, Z _ {c}) = (0.075, \; -0.050, \; 0.500)\text{ m}$（距离镜头 $0.5\text{ m}$）。由针孔投影方程：
   $$u = f _ {x} \frac{X _ {c}}{Z _ {c}} + c _ {x} = 224 \times \frac{0.075}{0.500} + 112 = 33.6 + 112 = 145.6\text{ px}$$
   $$v = f _ {y} \frac{Y _ {c}}{Z _ {c}} + c _ {y} = 224 \times \frac{-0.050}{0.500} + 112 = -22.4 + 112 = 89.6\text{ px}$$
   计算所在 $14 \times 14$ 补丁的行列号与展平索引：
   $$c = \left\lfloor \frac{145.6}{14} \right\rfloor = \lfloor 10.4 \rfloor = 10, \quad r = \left\lfloor \frac{89.6}{14} \right\rfloor = \lfloor 6.4 \rfloor = 6 \implies j ^ {\ast} = 16 \times 6 + 10 + 1 = 107$$
   于是系统零猜测地将第 8 层触觉词元 $\mathbf{f} ^ {\text{tac}}$ 和该点云词元直接与**第 $107$ 号图像补丁** $\mathbf{f} _ {107} ^ {\text{img}}$ 绑为正样本对，其余 $255$ 个补丁全部推远！
2. **外参标定松动时的假负样本翻转阈值**：注意 $u = 145.6\text{ px}$ 距离右侧第 $11$ 列补丁边界（$11 \times 14 = 154.0\text{ px}$）仅差 $\Delta u = 8.4\text{ px}$。在 $Z _ {c} = 0.5\text{ m}$ 处，每 $1\text{ cm}$ 的三维手眼标定平移误差或支架震动对应像素偏移 $\delta u = 224 \times \frac{0.01}{0.50} = 4.48\text{ px}$。也就是说，**只要相机支架被碰歪超过 $1.9\text{ cm}$（或旋转歪斜约 $2.2 ^ {\circ}$）**，投影点就会跨过 $154\text{ px}$ 掉进隔壁第 $108$ 号背景补丁——此时真正拍到指尖的第 $107$ 号补丁反而被 InfoNCE 分母当成**负样本强行推远**！这正是该机制强依赖精确手眼标定的物理边界。

---

## 关键实验与消融

全部实验数据核对自本地原论文 `papers/mla/paper.md` Table I–II 与 Figure 1、Figure 3、Figure 6。

### 1. 真机单臂/双臂接触密集操作与分布外泛化（Figure 3 & Table II）

在 Franka Research 3 平台（单臂 2 台 D455 相机 + 双指 Tashan 触觉；双臂 3 台 D455 + 4 片触觉，每任务 200 条 Gello 示范，15 次随机位置测试）上对比最强 2D 扩散/流匹配基线 [π0](/papers/pi0/) 与外挂 3D 编码器基线 [SpatialVLA](/papers/spatialvla/)：

![Figure 3：六个真机接触密集型任务逐项成功率对比——涵盖擦白板、插盘入架、按压盖章、铲煎蛋上吐司四项单臂任务，以及双臂舀爆米花、双臂掀锅盖夹玉米两项协同任务](../papers/mla/images/img_004.jpg)

| 实验任务与评测场景 | SpatialVLA (外挂 3D 编码器) | $\pi _ {0}$ (2D 流匹配 SOTA) | **MLA (本文)** | 核心物理瓶颈解析 |
| :--- | :---: | :---: | :---: | :--- |
| 单臂 1：擦除白板色块 (Wiping Whiteboard) | 60% | 47% | **73%** | 需靠触觉持续调节下压力与横向擦拭行程 |
| 单臂 2：大角度立盘入架 (Placing Dish on Rack) | 30% | 53% | **60%** | 窄槽竖直插入高度依赖三维姿态感知 |
| 单臂 3：握印章按压盖章 (Pressing Stamp) | 67% | 73% | **87%** | 视觉被遮挡，靠切向/法向力突变判断印泥压实 |
| 单臂 4：铲底滑入托起煎蛋上吐司 (Egg on Bread) | 20% | 47% | **53%** | 铲尖贴锅底滑入蛋底极易铲飞，最吃三维+力觉耦合 |
| **真机单臂平均** / **真机双臂平均**（舀爆米花 53%、掀盖取玉米 60%） | 44% / 33% | 55% / 46% | **68%** (+13/+24) / **53%** (+7/+20) | 单双臂全线第一，外挂 3D 编码器的 SpatialVLA 反而垫底 |
| **泛化测试**（铲煎蛋换未见生菜 / 桌面堆满杂物干扰，Table II） | — | 35% (-26%) / 25% (-47%) | **45% (-15%) / 40% (-25%)** | 背景堆满杂物时 $\pi _ {0}$ 接近腰斩，MLA 靠三维几何与触觉稳住 40% |

### 2. RLBench 10 任务仿真基准与全组件消融（Table I & Figure 6）

在无触觉传感器的 [RLBench](/papers/rlbench/) 仿真器（10 项任务联合训练，仅喂 RGB + 3D 点云，每任务 20 次测试）中，MLA 依然以 **81% ± 3%** 的平均成功率大幅甩开 HybridVLA（66%）、[π0](/papers/pi0/)（65%）、同底座复现的 2D 未来预测基线 `DreamVLA*`（65%）、[SpatialVLA](/papers/spatialvla/)（46%）、UP-VLA（42%）与 [OpenVLA](/papers/openvla/)（40%），证明即便砍掉昂贵触觉硬件，“无编码器内对齐 + 三维未来关键帧预测”本身就比纯 2D 预测高出 **+16 个百分点**。

![Figure 6：MLA 核心组件消融实验——(a) 模态叠加与词元级对比对齐收益；(b) 对比损失施加在 LLaMA-2 第 4/8/12/32 层的差异；(c) 剔除任一未来预测模态的掉点幅度](../papers/mla/images/img_006.jpg)

原论文 Figure 6 与 §IV-B 在“盖章 + 铲鸡蛋”真机子集上给出了精确到个位数的消融证据链：
- **感官叠加与词元级几何对齐缺一不可（Fig. 6a）**：仅 2D 图像（Ex1: **41%**）$\to$ 拼 3D 点云（Ex2: **48%**）$\to$ 再拼触觉简单串接（Ex3: **56%**）$\to$ 换整帧粗粒度对比对齐（Ex4: **63%**）$\to$ **第 8 层相机投影词元级对齐（Ex5: 70%，比粗对齐再涨 +7 pt，比纯 2D 暴涨 +29 pt）**。
- **对齐层深度甜区（Fig. 6b）**：第 4 层太浅特征未成型（**64%**），**第 8 层最优（70%）**，第 12 层回落（**65%**），拖到第 32 层与动作头抢容量（**68%**）；额外强加 SigLIP + Lift3D 外挂编码器反而**直降 7 个百分点**。
- **未来预测目标消融（Fig. 6c & 正文）**：完整三感官关键帧预测（**70%**）若砍掉未来 2D 图像预测跌至 **60%**（-10 pt），砍掉未来 3D 点云跌至 **62%**（-8 pt），砍掉未来触觉跌至 **64%**（-6 pt）；若把“预测未来关键帧”改成“预测相邻下一帧”（模型直接偷懒照抄当前帧），成功率也从 **70% 跌回 64%**。

---

## 失效边界与工程代价

1. **强依赖高精度手眼外参标定与固定第三人称相机**：如前文针孔投影算例所示，第 8 层词元级对齐完全建立在“相机内外参精准已知”之上（论文中也仅把固定第三人称相机纳入跨模态投影，手腕移动相机未参与几何配对）。若搬到剧烈颠簸的移动底盘或关节存在机械回差的低成本机械臂上，几厘米的投影错位就会把正负样本彻底搞反。
2. **无视觉预训练编码器带来的极端光照/纹理脆弱性**：砍掉 SigLIP 等十亿级互联网图像编码器虽然赢了空间几何精度，但也失去了海量自然图像纹理兜底。在杂乱背景测试中 MLA 仍比干净桌面相对掉了 **25%**（$53\% \to 40\%$）；若真实家庭环境遭遇强逆光反光导致 RealSense D455 深度点云大面积空洞，点云切片与几何对齐会同步失灵。
3. **单词元触觉瓶颈与速度阈值关键帧盲区**：双指 $12$ 维力信号被压成区区 $1$ 个词元，既无法分辨接触面内部精细压力分布（如视触觉 GelSight 的局部滑移纹理），一旦单个触觉传感器漂移或损坏更无冗余兜底；同时关键帧提取依赖机械臂关节速度拐点，面对匀速缓慢涂胶、匀速倒水等无明显速度跳变的任务，关键帧定位会退化失效。
4. **闭源壁垒与 400 轮重度特定任务过拟合开销**：570K 轨迹大规模预训练之后，每组真机任务仍需在 200 条示范上跑 **300 轮 SFT + 100 轮后训练**（共 400 epochs），且截至论文发布模型权重与自采触觉数据集均未开源，社区复现门槛远高于全开源的 [OpenVLA](/papers/openvla/)。

---

## 技术谱系与导读关联

- **VLA 主线三维坐标**：在导读第 12 章的“VLA 演进三连”中，[OpenVLA](/papers/openvla/) 走“双视觉编码器 + 256-bin 离散动作开源量产”路线；[VLAS](/papers/vlas/) 走“外接 Whisper 语音直通 + 声纹 RAG 个性化”输入扩展路线；而 **MLA** 则走了一条激进的“**架构做减法（去外挂编码器）、感官与训练信号做加法（RGB + 3D + 触觉 + 几何内对齐 + 未来多感官关键帧预测 + 4 步扩散动作头）**”路线。
- **周边技术交汇**：点云 FPS+KNN 分组与关键帧提取继承自同团队前作 Lift3D，连续去噪动作生成承接 [Diffusion Policy](/papers/diffusion-policy/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/) 与 [π0](/papers/pi0/)，三维与触觉具身融合则与 [3D-VLA](/papers/3d-vla/)、[SpatialVLA](/papers/spatialvla/)、[Tactile-VLA](/papers/tactile-vla/) 形成正面技术对照。
- **导读定位**：对应导读 [Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA](../guide/ch12-openvla-vlas-mla.md) §5 压轴章节，并关联 [Ch13: 扩散策略](../guide/ch13-diffusion-policy.md)、[Ch15: 世界模型](../guide/ch15-world-models.md) 与 [Ch18: 多模态生态](../guide/ch18-multimodal.md)。

---

## 原文信息

- **论文标题**：MLA: A Multisensory Language-Action Model for Multimodal Understanding and Forecasting in Robotic Manipulation
- **作者**：Zhuoyang Liu, Jiaming Liu, Jiadong Xu, Nuowei Han, Chenyang Gu, Hao Chen, Kaichen Zhou, Renrui Zhang, Kai Chin Hsieh, Kun Wu, Zhengping Che, Jian Tang, Shanghang Zhang（北京大学、北京具身智能机器人创新中心 X-Humanoid、香港中文大学）
- **发表年份**：2025（arXiv:2509.26642；站内元数据归档于 VLA 前沿批次）
- **项目主页**：https://robotic-mla.github.io/

```bibtex
@article{liu2025mla,
  title   = {{MLA}: A Multisensory Language-Action Model for Multimodal Understanding and Forecasting in Robotic Manipulation},
  author  = {Liu, Zhuoyang and Liu, Jiaming and Xu, Jiadong and Han, Nuowei and Gu, Chenyang and Chen, Hao and Zhou, Kaichen and Zhang, Renrui and Hsieh, Kai Chin and Wu, Kun and Che, Zhengping and Tang, Jian and Zhang, Shanghang},
  journal = {arXiv preprint arXiv:2509.26642},
  year    = {2025},
  url     = {https://arxiv.org/abs/2509.26642}
}
```
