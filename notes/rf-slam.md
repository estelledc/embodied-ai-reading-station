---
title: "CartoRadar: RF-Based 3D SLAM Rivaling Vision Approaches"
slug: rf-slam
difficulty: ⭐⭐⭐⭐
status: deep-read
task: required
来源: papers/rf-slam/paper.md
venue: MobiCom 2025 (Best Artifact Award)
authors: "Haowen Lai, Zhiwei Zheng, Mingmin Zhao (UPenn WAVES Lab)"
generated_at: 2026-06-25
era: classic
num: 8
topic: rf
year: 2023
---

# CartoRadar：基于免训练射频不确定性量化的厘米级三维毫米波 SLAM

## 一句话总结（TL;DR）

**CartoRadar**（ACM MobiCom 2025）仅用单颗电机旋转的商用 $77\text{ GHz}$ 毫米波雷达（TI AWR1843），通过**向原始三维射频热力图注入 $N=16$ 组白噪声的免训练敏感度不确定性量化**抑制学习型射频成像高达 $10\times$ 的长尾镜面离群误差，并结合基于飞行时间（ToF）直接点监督的概率隐式占据场 SLAM，在 5 栋建筑 14 个楼层的实测中取得 **$14.12\text{ cm}$ 轨迹定位误差（ATE）**与 **$7.40\text{ cm}$ 建图精度**，分别超越同轨迹立体/RGB-D 视觉 SLAM 基线 **$72.1\\%$** 与 **$46.2\\%$**，且完整重建出所有光学相机均漏检的透明玻璃幕墙。

---

## 场景与核心痛点

移动机器人在室内自主导航与灾后搜救时，必须实时解算**同时定位与三维建图（3D SLAM）**。主流光学方案在复杂环境中存在固有盲区：RGB 与双目相机（如 ZED 2i）在弱光、白墙长走廊或火灾浓烟（米氏散射）中迅速跟丢特征；消费级结构光/红外 RGB-D 相机（如 RealSense D455f、iPad Pro 激光扫描仪）与昂贵的 64 线激光雷达（如约 $9000$ 美元的 Ouster OS0-64）面对办公楼大面积透明落地玻璃窗时会直接穿透或镜面弹飞，在地图中留下危险的“无障碍空洞”。

![CartoRadar 与双目/RGB-D 视觉 SLAM 在同一楼层巡检轨迹下的定位轨迹与三维建图细节对比（地图颜色编码表面法向量，高亮处为仅毫米波成功重建的玻璃窗）](../papers/rf-slam/images/img_001.jpg)

毫米波射频信号（$77 \sim 81\text{ GHz}$，波长 $\lambda \approx 3.8\text{ mm}$）能穿透浓烟并在玻璃和墙面上产生回波，但此前射频 SLAM 长期停留在二维平面且定位误差超过 $0.5\text{ m}$。即便引入旋转合成孔径（SAR）与深度学习超分（如 [PanoRadar](/papers/panoradar/)），把单帧射频测距的**中位误差压到了 $3.4\text{ cm}$**，依然存在致命的**重长尾误差分布（Long-Tail Error Distribution）——第 90 分位（P90）测距误差飙升至 $32\text{ cm}$（相差近 $10$ 倍）**！

物理根源在于毫米波成像的**欠定性（Under-determinacy）**：日常平滑金属表面（如不锈钢电梯门，表面起伏 $< \frac{\lambda}{8} \approx 0.49\text{ mm}$）在毫米波频段呈严格镜面反射；当机器人以斜角路过金属门时，主回波全部向远处弹走，接收热力图呈现与“空旷深走廊”高度相似的微弱能量分布。神经网络在这些欠定方向上强行回归出的 $30 \sim 50\text{ cm}$ 幻觉点一旦被传统 SLAM 等权重写入地图，多视角配准会瞬间扭曲崩塌。

---

## 方法拆解

CartoRadar 构建了“旋转合成孔径前端 $\to$ 免训练白噪声扰动不确定性量化 $\to$ 基于 ToF 点监督的不确定性感知隐式占据场 SLAM $\to$ 四进程共享内存流水线”完整闭环（原文 Section 2–5）：

![CartoRadar 系统架构：前端旋转毫米波雷达输出距离图与逐像素不确定度图，后端在概率隐式占据场中联合优化机器人位姿与三维地图](../papers/rf-slam/images/img_004.jpg)

```
TI AWR1843 旋转合成孔径采集
   │ 原始 FMCW I/Q 拍频 ──► Range-Azimuth-Elevation 3D 射频热力图 X ∈ R^{N_φ × N_θ × N_r}
   ▼
[1. 免训练射频不确定性量化 (§3)]
   并行构造 N=16 份加性高斯白噪声微扰输入 {X + ε^(k)}_{k=1}^16
   ──► 单次 GPU Batch=16 跑冻结成像网 f ──► 均值距离图 Ȳ ∈ R^{N_φ × N_θ} + 标准差不确定度图 U ∈ R^{N_φ × N_θ}
   ▼
[2. 不确定性感知隐式占据场 SLAM (§4)]
   球坐标转 3D 点云 + 沿射线在 ToF 测距点附近直接抽样 (64 点/射线在线, 512 点离线, 免除昂贵体渲染积分!)
   ──► 20 维稠密网格特征编码 + 2×64 MLP 占据场 ──► 以 U_{ij} 自适应降权概率损失联合优化 6-DoF 位姿与地图
```

### 1. 信号前端与球坐标三维映射（Section 3.1）

单颗商用 **TI AWR1843** 雷达（$77 \sim 81\text{ GHz}$，带宽 $B = 4\text{ GHz}$，物理距离分辨率 $\Delta R = \frac{c}{2B} = 3.75\text{ cm}$）由步进电机驱动旋转形成圆柱合成孔径。单个旋转周期的回波经 FMCW 差频（$f_b = \frac{2 B R}{c T_c}$）与合成孔径波束成形后，生成俯仰角 $\phi$、方位角 $\theta$、距离 $r$ 三维射频能量热力图 $\mathbf{X} \in \mathbb{R}^{N _ \phi \times N _ \theta \times N_r}$。

![不同建筑位置的输入水平切片射频热力图（左）与网络预测的全景距离图及不确定度热图（右）：金属电梯斜射区热力图微弱模糊，直墙漫反射脊线清晰](../papers/rf-slam/images/img_007.jpg)

预训练射频成像模型 $f$ 将 $\mathbf{X}$ 映射为全景二维距离图 $\mathbf{Y} = f(\mathbf{X}) \in \mathbb{R}^{N _ \phi \times N _ \theta}$。像素 $(i, j)$ 处的预测距离 $r _ {ij} = \mathbf{Y} _ {ij}$ 按球坐标变换转换为机器人局部系下的三维表面点：

$$x _ {ij} = r _ {ij} \cos\phi_i \cos\theta_j, \quad y _ {ij} = r _ {ij} \cos\phi_i \sin\theta_j, \quad z _ {ij} = r _ {ij} \sin\phi_i$$

### 2. 免训练白噪声注入不确定性量化（Section 3.2）

传统贝叶斯神经网络（MC-Dropout）或深度集成（Deep Ensembles）需要修改网络结构并重新训练多套大模型。CartoRadar 从欠定逆问题的**局部扰动敏感度**出发，对任意已训练好的冻结射频成像网络 $f$ 直接注入 $N = 16$ 组独立高斯白噪声 $\boldsymbol{\epsilon}^{(k)} \sim \mathcal{N}(\mathbf{0}, \sigma _ {\text{noise}}^2 \mathbf{I})$：

$$\mathbf{Y}^{(k)} = f\left(\mathbf{X} + \boldsymbol{\epsilon}^{(k)}\right), \quad \bar{\mathbf{Y}} _ {ij} = \frac{1}{N} \sum _ {k=1}^{N} \mathbf{Y} _ {ij}^{(k)}, \quad \mathbf{U} _ {ij} = \sqrt{\frac{1}{N - 1} \sum _ {k=1}^{N} \left(\mathbf{Y} _ {ij}^{(k)} - \bar{\mathbf{Y}} _ {ij}\right)^2}$$

![向输入射频热力图注入 N=4, 8, 16 组白噪声做批并行前向推理：采样数达 N=16 时方差图已稳定收敛至真实 LiDAR 测距残差空间分布](../papers/rf-slam/images/img_006.jpg)

![不确定度估计值与真实测距误差呈强单调正相关，高误差长尾像素被高不确定度精准捕获](../papers/rf-slam/images/img_008.jpg)

**物理机理与算例账本**：当墙面正对雷达产生强回波脊线时，信噪比高、问题良定，微弱白噪声几乎不改变峰值位置，$\mathbf{U} _ {ij}$ 稳定在 $2 \sim 4\text{ cm}$；而在斜射金属电梯门或物体边界处，热力图能量平坦欠定，微小噪声扰动即可触发网络预测在“近处门面（$1.8\text{ m}$）”与“假想走廊深处（$4.2\text{ m}$）”之间剧烈摆动，算出 $\mathbf{U} _ {ij} > 0.8\text{ m}$。由于 $N = 16$ 个噪声样本可拼成单个 GPU mini-batch 一次并行推理，无需重训一行权重即可实时揪出长尾伪影。

### 3. 基于 ToF 点监督的不确定性感知隐式占据场与并行流水线（Section 4 & 5）

为什么不直接照搬视觉 NeRF-SLAM 的体积渲染（Volume Rendering）？视觉相机单像素不知深度，必须沿整条射线密集采样上百个点累加透射率积分；而毫米波雷达自带飞行时间测距 $r _ {ij}$，表面前后占据状态一目了然。

![视觉 NeRF 沿全射线积分体渲染 vs. CartoRadar 利用雷达 ToF 深度直接对三维隐式占据场做不确定性加权点级监督](../papers/rf-slam/images/img_009.jpg)

CartoRadar 采用 **$20$ 维可学习多分辨率稠密网格编码 + $2$ 层 $64$ 维隐藏层 MLP** 表示三维隐式占据场 $O _ \Theta(\mathbf{p}) \in [0, 1]$。对每条观测射线 $(\phi_i, \theta_j)$，直接在预测距离 $\bar{r} _ {ij}$ 前方自由空间采样负样本点（标签 $0$）、在表面邻域采样正样本点（标签 $1$），并用该射线的不确定度 $\mathbf{U} _ {ij}$ 构造逆方差置信权重 $w _ {ij} = g(\mathbf{U} _ {ij})$（不确定度越高权重越趋近 $0$），最小化加权占据二元交叉熵损失联合更新帧位姿 $T_t \in SE(3)$ 与地图参数 $\Theta$。

![四模块共享内存多进程在线架构：雷达采集、合成孔径与不确定度推理、前端位姿跟踪、后端隐式建图与回环检测并行流水化](../papers/rf-slam/images/img_010.jpg)

在线运行时（Intel i7-11700 + 单张 RTX 3090，射线 batch size $4096$），在线模式每条射线仅抽样 **$64$ 个点**，单步迭代耗时低至 **$0.04\text{ s}$（$25\text{ Hz}$ 更新率）**；离线精修模式抽样 $512$ 个点，单步亦仅需 **$0.07\text{ s}$**。

---

## 关键实验与消融

作者在 **5 栋风格各异的建筑、共 14 个楼层**上推动移动机器人实测（跨建筑留一法泛化评估），以同车刚性搭载的 **Ouster 64 线激光雷达（约 $9000$ 美元）**建图结果作为地面真值，正面对比三种主流光学 SLAM 方案（核对原文 Section 7.1 **Table 1**）：

| SLAM 方法与传感器模态 | 采集耗时倍率 | 定位 ATE $\downarrow$ (cm) | 定位 RPE $\downarrow$ ($^\circ$) | 建图精度 Acc. $\downarrow$ (cm) | 建图完整度 Comp. $\downarrow$ (cm) | 建图 F-Score $\uparrow$ (%) |
|---------------------|------------|--------------------------|--------------------------------|-------------------------------|----------------------------------|---------------------------|
| **ZED-sdk（ZED 2i 双目立体相机，同车）** | $1.0\times$ | $50.62$ | $5.79$ | $24.55$ | $24.99$ | $39.88$ |
| **RTAB-Map（RealSense D455f RGB-D，同车）** | $1.0\times$ | $72.26$ | $1.29$ | $28.66$ | $28.93$ | $45.00$ |
| **RTAB-Map（iPad Pro M2 激光+视觉，同车）** | $1.0\times$ | $53.47$ | $9.17$ | $13.75$ | $28.09$ | $62.76$ |
| **CartoRadar（本文，在线实时模式）** | **$1.0\times$** | **$18.08$** | **$1.01$** | **$9.24$** | **$9.13$** | **$72.48$** |
| **CartoRadar（本文，离线全采样模式）** | **$1.0\times$** | **$14.12$** | **$0.93$** | **$7.40$** | **$8.09$** | **$76.48$** |
| *参考：RTAB-Map（iPad Pro 手持多角度慢扫补盲）* | *$5.5\times$* | *—* | *—* | *$5.29$* | *$5.92$* | *$85.33$* |

![跨建筑实测三维建图细节对比：CartoRadar 准确恢复走廊墙体法向、楼梯与玻璃隔断，消除了相机方案的漂移重影与玻璃漏检](../papers/rf-slam/images/img_002.jpg)

**核心实验与消融结论**：
1. **同等巡检速度下全面击败车载视觉/RGB-D 基线**：受限于窄视场角（FOV）与白墙走廊弱纹理退化，三种车载相机方案定位 ATE 均在 $50 \sim 72\text{ cm}$；CartoRadar 凭借 $360^\circ$ 全景射频视场将定位误差砍掉 **$72.1\\%$**（降至 $14.12\text{ cm}$），建图完整度误差砍掉 **$67.6\\%$**（iPad Pro 需人工手持花 $5.5$ 倍时间贴近各角落反复补扫才能在完整度上追上雷达一遍过）。
2. **不确定度加权的决定性贡献**：消融实验显示，去掉不确定度加权直接等权融合射频点云会导致镜面斜射伪影污染走廊结构；引入 $N=16$ 免训练不确定度后整体建图性能提升 **$12\\%$**，且与需重训模型的分布参数不确定度方法正交可叠加。

---

## 失效边界与工程代价

1. **机械旋转合成孔径的帧率上限与动态场景运动伪影**：系统依赖步进电机物理旋转单芯片雷达一圈才能合成全向高分辨孔径（秒级扫描周期），若机器人在高速急转弯或周围存在大量快速奔跑行人，单圈内的非刚体动态目标会产生合成孔径相位失配伪影。
2. **厘米级房间拓扑足够，毫米级小物体几何仍受带宽限制**：$7.4\text{ cm}$ 的建图精度足以支撑室内移动底盘导航、避障与楼层拓扑理解，但受限于 $4\text{ GHz}$ 带宽与体素网格分辨率，无法直接还原桌面上细小工具的手柄抓取几何（后者需结合机械臂近场精细孔径法向反演，见 [mmNorm](/papers/nlos-mmwave/)）。
3. **计算平台依赖独立 GPU**：前端 $N=16$ 批并行三维射频成像与后端隐式神经场在线梯度更新需 RTX 3090 级别算力支撑，尚不能在纯微控制器低功耗底盘上裸跑。

---

## 技术谱系与导读关联

- **前驱基础**：在 [milliMap](/papers/millimap/)（单芯片毫米波抗烟 2D 栅格 cGAN 建图）与 [PanoRadar](/papers/panoradar/)（电机旋转圆柱合成孔径单帧 3D 测距）的基础上，首次把毫米波推进到厘米级在线三维神经隐式 SLAM。
- **同主题横向协同**：提供房间级抗烟/抗玻璃三维几何地图骨架，可与 [mmCLIP](/papers/mmclip/)（射频零样本人体动作语义对齐）及 [mmNorm](/papers/nlos-mmwave/)（近场遮挡箱内精细物体三维曲面重建）组成全天候纯射频具身感知栈；系统物理基础详见导读教程 [Ch19: 射频感知](../guide/ch19-rf-perception.md)。

---

## 原文信息

- **标题**：RF-Based 3D SLAM Rivaling Vision Approaches (CartoRadar)
- **作者**：Haowen Lai, Zhiwei Zheng, Mingmin Zhao（University of Pennsylvania, WAVES Lab）
- **发表会议**：ACM MobiCom 2025（31st Annual International Conference on Mobile Computing and Networking，获 Best Artifact Award）
- **DOI / 项目主页**：`https://doi.org/10.1145/3680207.3723467` | `https://waves.seas.upenn.edu/projects/cartoradar`
