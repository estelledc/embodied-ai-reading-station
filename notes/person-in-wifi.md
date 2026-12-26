---
title: "Can WiFi Estimate Person Pose?"
slug: person-in-wifi
topic: rf
difficulty: "\u2B50\u2B50\u2B50"
status: deep-read
来源: papers/person-in-wifi/paper.md
venue: ICCV
year: 2019
era: founder
num: 86
generated_at: 2026-06-25
---

# Person-in-WiFi (WiSPPN)：仅用商用双端三线 Wi-Fi CSI 的人体 18 关节点姿态估计

## 一句话总结（TL;DR）

**Person-in-WiFi / WiSPPN**（ICCV 2019）验证了一个极具实用价值的极限问题：**不用昂贵的定制宽带 FMCW 雷达阵列，仅靠普通商用千兆网卡（3 发 3 收 Wi-Fi，$20\text{ MHz}$ 窄带宽，$30$ 个 OFDM 子载波 CSI）能否还原二维人体像素级骨骼姿态？** 作者通过 Unix 时间戳同步摄像头提取 AlphaPose 关节点置信图（JHM）与肢体亲和场（PAF）作为跨模态训练监督，设计全卷积上采样残差网络将形状为 $5 \times 30 \times 3 \times 3$ 的一维通信信道状态张量映射到二维空间图像平面，在 16 个室内场地、8 名受试者的 8 万余帧实测中成功实现无相机人体 18 关键点跟踪（平均 $\text{PCK}@30 = 0.59, \, \text{PCK}@50 = 0.82$）。

---

## 场景与核心痛点

MIT 的 RF-Pose 虽然率先实现了穿墙人体姿态估计，但它依赖专门定制的宽带（近 $2\text{ GHz}$ 扫频带宽）大型 T 型天线阵 FMCW 专用雷达，单套硬件体积大、造价高，无法直接复用千家万户已经铺设好的无线路由器。

如果能直接利用**现成商用 Wi-Fi 网卡（COTS Wi-Fi，如 Intel 5300 NIC）**输出的物理层**信道状态信息（Channel State Information, CSI）**估计人体骨架，就能以近乎零边际硬件成本赋能智能家居看护与服务机器人室内人员感知。然而从物理信号层面看，商用 Wi-Fi 比专用雷达难了不止一个量级（原文 Section 1–2）：

1. **空间与距离分辨率极度匮乏**：普通 Wi-Fi 信道带宽仅 **$20\text{ MHz}$**（若按 $\Delta R = \frac{c}{2B}$ 折算，原生距离分辨率高达 **$7.5\text{ m}$**，整个房间都落在一个距离分辨单元里！），且收发两端各只有 **$3$ 根全向天线**（总共仅 $3 \times 3 = 9$ 条空间链路），完全没有雷达那样的窄波束空间扫描成像能力。
2. **输入张量与输出二维图像空间拓扑异构**：Wi-Fi 接收端拿到的是子载波频率维 $\times$ 天线对维的复数矩阵，不存在“像素坐标 $(u, v)$”的概念，传统视觉姿态网络（在图像局部感受野内找眼睛和手腕）无法直接套用。

![商用 3 发 3 收 Wi-Fi CSI 估计出的 18 关节点人体姿态与同步参考摄像头画面对比](../papers/person-in-wifi/images/img_000.jpg)

---

## 方法拆解

WiSPPN 利用人体不同部位移动对 $30$ 个正交频分复用（OFDM）子载波与 $9$ 条 MIMO 天线路径产生的细微多径干涉幅相调制，通过跨模态视觉监督建立从“频空时无线信道张量”到“二维姿态热图 + 肢体方向向量场”的端到端逆映射（核对原文 Section 3–4）：

```
[发射端 3 天线 Wi-Fi] ══(20 MHz 信道, 多径人体散射)══► [接收端 3 天线 Intel 5300 NIC (100 Hz 发包)]
   │ 抽取每帧图像间隔内 5 个连续包的 30 子载波复数 CSI ──► 幅度/相位拼接重排 C_t ∈ R^{5 × 30 × 3 × 3} (展宽通道后双线性上采样对齐空间网格)
   ▼
[WiSPPN 编码特征提取器 (Table 1)]
   上采样层 + 4 个 3×3 残差卷积块 (通道 300, 步长下采样) ──► 空间化隐特征图 F_t ∈ R^{300 × 18 × 18}
   ├──► 解码支路 1 (1×1 Conv 降维): 预测 18 通道关节点置信热图 JHM Ŝ ∈ R^{18 × 18 × 18}  ◄── L2 对齐 AlphaPose 真值 S*
   └──► 解码支路 2 (1×1 Conv 降维): 预测 38 通道肢体亲和向量场 PAF L̂ ∈ R^{38 × 18 × 18} ◄── L2 对齐骨骼方向单位向量场 L*
```

### 1. Wi-Fi OFDM CSI 物理模型与张量对齐（Section 3.1–3.2）

在 IEEE 802.11n MIMO-OFDM 系统中，接收信号频域模型为 $\mathbf{y}(f_k) = \mathbf{H}(f_k)\mathbf{x}(f_k) + \mathbf{n}$，其中第 $k$ 个子载波（共提取 $K = 30$ 个子载波）、第 $m$ 根发射天线到第 $n$ 根接收天线的复数 CSI 分量叠加了视距直达路径与人体各肢体散射的 $P$ 条动态多径：

$$H _ {m, n}(f_k, t) = \sum _ {p=1}^{P} a_p(t) \exp\left(-j 2\pi f_k \tau_p(t)\right)$$

人体躯干与四肢的姿态位置改变多径传播时延 $\tau_p(t)$ 与散射截面 $a_p(t)$，进而在 $30$ 个不同频率子载波和 $3 \times 3$ 天线对之间留下独特的干涉条纹。由于摄像头帧率（约 $20\text{ FPS}$）低于 Wi-Fi 抓包率（$100\text{ Hz}$），系统按 Unix 时间戳将每帧图像对应的连续 **$5$ 个 Wi-Fi 数据包**打包为一个输入时间切片 $\mathbf{C} _ t \in \mathbb{R}^{5 \times 30 \times 3 \times 3}$（融合幅值与去线性相位偏移后的有效信息）。

### 2. WiSPPN 空间升维残差主干与 JHM + PAF 双头监督（Section 3.3 & Table 1）

如何把空间维仅有 $3 \times 3$ 的天线矩阵映射到二维人体骨骼网格？
1. **双线性上采样与四块残差特征提取**：网络先将时间与子载波维折叠为通道维，通过双线性插值将 $3 \times 3$ 天线空间网格放大，再送入 4 个由 $3 \times 3$ 卷积 + BatchNorm + ReLU 组成的残差下采样块（Block 1–4，通道数统一为 $300$），输出具有全局感受野的二维空间特征张量 $\mathbf{F} _ t \in \mathbb{R}^{300 \times 18 \times 18}$。
2. **跨模态视觉教师标签（JHM + PAF）**：训练采集时同步运行 RGB 摄像头，用 **AlphaPose** 自动提取 COCO 格式 $18$ 个人体关键点像素坐标 $\mathbf{p} _ j^{\ast}$（鼻子、颈部、左右肩/肘/腕/髋/膝/踝/眼/耳），在 $18 \times 18$ 监督网格上构造两类互补标签：
   - **关节点热力图（Joint Heatmap, JHM）$\mathbf{S}^{\ast} \in \mathbb{R}^{18 \times 18 \times 18}$**：以真实关节位置为中心的高斯置信峰 $\mathbf{S} _ j^{\ast}(\mathbf{u}) = \exp\left(-\frac{\lVert \mathbf{u} - \mathbf{p} _ j^{\ast} \rVert_2^2}{\sigma^2}\right)$；
   - **部分亲和场（Part Affinity Field, PAF，源自 OpenPose）$\mathbf{L}^{\ast} \in \mathbb{R}^{38 \times 18 \times 18}$**：对 $19$ 段人体骨骼连线（每段含 $x, y$ 两个方向分量，故 $19 \times 2 = 38$ 通道），凡落在连接关节 $j_1$ 到 $j_2$ 的肢体宽带矩形内的网格点，赋值为沿该骨骼指向的二维单位向量 $\mathbf{v} = \frac{\mathbf{p} _ {j_2}^{\ast} - \mathbf{p} _ {j_1}^{\ast}}{\lVert \mathbf{p} _ {j_2}^{\ast} - \mathbf{p} _ {j_1}^{\ast} \rVert_2}$，其余位置为 $\mathbf{0}$。引入 PAF 相当于给低分辨 Wi-Fi 特征套上了“肘部必须在肩和手腕连线上”的显式人体运动学骨骼几何正则！
3. **加权多任务均方损失**：两条 $1 \times 1$ 卷积解码头分别输出 $\hat{\mathbf{S}}$ 与 $\hat{\mathbf{L}}$，联合优化：

$$\mathcal{L} _ {\text{total}} = \lambda_S \left\lVert \hat{\mathbf{S}} - \mathbf{S}^{\ast} \right\rVert_F^2 + \lambda_L \left\lVert \hat{\mathbf{L}} - \mathbf{L}^{\ast} \right\rVert_F^2$$

---

## 关键实验与消融

作者在 **16 个不同室内房间站点、8 名受试者**上同步采集了超过 **80,000 帧**配对 Wi-Fi CSI 与图像数据，采用以躯干对角线长度归一化的关键点正确百分比 **$\text{PCK}@a$**（预测点与真值距离小于 $a\\%$ 躯干尺度视为正确）评估全部 $18$ 个身体关键点（核对原文 Section 5.2 **Table 2**）：

| 身体部位代表关键点 | $\text{PCK}@10$ | $\text{PCK}@20$ | $\text{PCK}@30$ | $\text{PCK}@40$ | $\text{PCK}@50$ | 电磁散射机理解读 |
|------------------|----------------|----------------|----------------|----------------|----------------|----------------|
| **颈部 / 躯干（Neck）** | $0.222$ | $0.526$ | $0.701$ | $0.816$ | $0.880$ | 雷达散射截面积（RCS）最大、位移平稳，定位最准 |
| **左肩 / 右肩（L./R. Shoulder）** | $0.203 / 0.192$ | $0.499 / 0.502$ | $0.711 / 0.710$ | $0.837 / 0.826$ | $0.906 / 0.894$ | 与躯干刚性连接，PAF 几何约束强 |
| **左肘 / 右肘（L./R. Elbow）** | $0.137 / 0.167$ | $0.413 / 0.424$ | $0.628 / 0.644$ | $0.773 / 0.775$ | $0.873 / 0.860$ | 中等散射截面，摆动调制显著 |
| **左腕 / 右腕（L./R. Wrist）** | $0.068 / 0.081$ | $0.260 / 0.290$ | $0.493 / 0.509$ | $0.641 / 0.675$ | $0.777 / 0.787$ | 末端体积小、自由度最高，在 $20\text{ MHz}$ 窄带下最难捕捉 |
| **左踝 / 右踝（L./R. Ankle）** | $0.063 / 0.077$ | $0.247 / 0.263$ | $0.450 / 0.459$ | $0.626 / 0.599$ | $0.727 / 0.709$ | 贴近地面强静态多径杂波区 |
| **全 18 关节点平均（Average）** | **$0.14$** | **$0.38$** | **$0.59$** | **$0.73$** | **$0.82$** | 证实纯商用窄带 Wi-Fi 可有效恢复宏观人体姿态 |

---

## 失效边界与工程代价

1. **严重的跨房间环境过拟合（Domain Shift）**：$20\text{ MHz}$ Wi-Fi 无法在物理距离上剥离背景墙壁反射，输入 CSI 张量实际上把“人体散射”与“当前房间家具墙壁的静态多径底噪”深度混叠在了一起。一旦把在房间 A 训练的权重直接搬到家具布局完全不同的陌生房间 B，或挪动路由器位置几厘米（波长 $\lambda \approx 6 \sim 12\text{ cm}$，挪动 $3\text{ cm}$ 相位就翻转 $180^\circ$！），准确率就会大幅跳水，这也是后续研究转向宽带毫米波或引入最优传输域适应（见 [RFPose-OT](/papers/rfpose-ot/)）的核心动因。
2. **末端肢体精度受限与单人假设**：Table 2 清晰显示手腕和脚踝的 $\text{PCK}@20$ 仅为躯干的一半（约 $0.25 \sim 0.29$），且本工作仅针对单人场景建模，多人同处一室时 $9$ 条全向天线链路难以分离重叠多径。

---

## 技术谱系与导读关联

- **Wi-Fi / 射频人体感知脉络**：[RF-Pose](/papers/rf-pose-through-wall/)（专用宽带 FMCW 阵列穿墙多人姿态） $\to$ **Person-in-WiFi**（首证商用 $3 \times 3$ Wi-Fi CSI 单人 18 点姿态） $\to$ [RFMask](/papers/rfmask/) / [RFPose-OT](/papers/rfpose-ot/) / [mmDiff](/papers/mmdiff/)（轮廓分割、跨环境域适应与三维扩散姿态细化）。
- **具身导读连接**：Wi-Fi CSI 子载波信道物理与 FMCW 毫米波分辨率的定量对比详见 [Ch19: 射频感知](../guide/ch19-rf-perception.md)。

---

## 原文信息

- **标题**：Can WiFi Estimate Person Pose?
- **作者**：Fei Wang, Stanislav Panev, Ziyi Dai, Jinsong Han, Dong Huang（西安交通大学、Carnegie Mellon University、浙江大学）
- **发表会议**：IEEE/CVF ICCV 2019 | **arXiv**：`https://arxiv.org/abs/1904.00277`
- **开源代码**：`https://github.com/geekfeiw/WiSPPN`
