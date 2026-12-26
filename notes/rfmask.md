---
title: 'RFMask: A Simple Baseline for Human Silhouette Segmentation with Radio Signals'
slug: rfmask
topic: rf
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2201.10175'
venue: TMM
year: 2022
era: classic
num: 92
generated_at: 2026-07-01T00:00:00.000Z
---

# RFMask：基于正交级联毫米波雷达与跨视角注意力的稠密人体剪影分割

## 一句话总结（TL;DR）

RFMask 首次将非接触射频人体感知从“稀疏关节点火柴人”推进到“像素级稠密人形剪影分割（Silhouette Mask）”：通过两台频段错开、空间正交排布的 $77 \sim 80\text{ GHz}$ 四芯片级联 MIMO 毫米波雷达（各含 $86 \times 1$ 虚拟天线线阵）提取时域差分去噪后的水平与垂直热力图，借鉴 Mask R-CNN 构建“水平俯视 RPN 先框人 + 针孔投影对齐 + 四层多头注意力跨平面特征融合解码”两阶段管线，并以 $13$ 节点同步相机阵列提供跨模态自动标注，在 $80.4$ 万帧实测雷达数据上取得单人/多人/动作三子集高度一致的 **$0.706 / 0.711 / 0.705$ Mask IoU**。

---

## 场景与核心痛点

在独居老人卧室与浴室防跌倒看护、火场浓烟搜救以及夜间高隐私病房监护中，系统不仅需要知道“房间里有没有人、关节大概在哪”，还希望获得**每个人完整的躯干与肢体外形轮廓（稠密二值剪影掩码）**，以便精细判别弯腰、抱头、蜷缩跌倒或持物姿态：
- **RGB 与深度相机** 在全黑无光、纸箱/屏风遮挡或浓烟场景下信息源直接归零（光学病态逆问题），且无法部署于卫浴等隐私禁区；
- **商用 Wi-Fi CSI 感知**（如 [Person-in-WiFi](/papers/person-in-wifi/)）受限于几十 MHz 窄带宽与 $3 \times 3$ 稀疏天线，空间分辨率停留在分米至半米级，不足以勾勒手臂与肩颈边界；
- **前代射频姿态里程碑 [RF-Pose](/papers/rf-pose-through-wall/)** 虽打通了跨模态视觉监督，但输出仅限十几个稀疏二维/三维关节点；若直接把整张嘈杂的毫米波全图喂给单阶段编码-解码器硬回归稠密剪影（如原文改造的 RFPose 剪影基线），在多人走动与复杂大幅度动作下精度会剧烈跳水，物理根源在于：
  1. **单一雷达线阵缺失正交空间维，而完整 4D 波束形成算力爆炸**：正面二维剪影位于 $(x, z)$ 成像平面上；单台水平阵列只能分辨左右与纵深 $(x, y)$ 而分不清站立或下蹲（缺高度 $z$），单台垂直阵列只能分辨高低与纵深 $(y, z)$ 而分不清左右（缺宽度 $x$）；若直接在三维体素加时间维 `(x, y, z, t)` 上做全空间反向投影，计算量与显存远超实时承载上限。
  2. **室内强静态多径杂波淹没人体弱回波**：墙面、金属柜与地板的静态反射强度比人体皮肤高出数个量级，全图大部分区域为无人背景杂波，单阶段全图解码极难在多人干扰下收敛。

RFMask 的核心设计是：**用频段隔离的水平+垂直双级联 MIMO 雷达做二维正交投影降维，借相邻帧时域相减剥离静态多径，再移植“先在俯视平面 RPN 框出每个人降噪、后在候选框内用多头注意力融合横竖双平面特征画剪影”的两阶段视觉范式。**

---

## 方法拆解

### 1. 正交双雷达硬件与两阶段分割流水线

系统前端由两台相互垂直安装的 **TI MMWCAS-RF-EVM** 四芯片级联 FMCW 毫米波雷达组成（帧率 $20\text{ fps}$，每次截取连续 $T = 12$ 帧序列输入网络）。每台级联板集成 $12$ 根发射天线 $\times 16$ 根接收天线，采用时分复用（TDM-MIMO）在主排列轴向上合成 **$86 \times 1$ 超长虚拟均匀线阵**。为彻底消除两台紧邻雷达同时发射造成的同频串扰，水平雷达工作在 **$77.00 \sim 78.23\text{ GHz}$**（扫频带宽 $B = 1.23\text{ GHz}$），垂直雷达错开至 **$79.00 \sim 80.23\text{ GHz}$**（同样 $B = 1.23\text{ GHz}$）。训练采集期同步架设 $13$ 个树莓派 PoE 相机节点（$12$ 台固定环绕跑 OpenPose 三角化三维人体包围盒 + $1$ 台共轴跟随雷达跑 Mask R-CNN 生成真值剪影，$10\text{ fps}$，NTP 毫秒级对齐）；**推理期撤除全部相机**。

```
水平级联雷达 (77.00-78.23 GHz, 86×1 虚拟线阵) ──┐  20 fps, T = 12 帧窗口
垂直级联雷达 (79.00-80.23 GHz, 86×1 虚拟线阵) ──┴─► ① 双平面二维波束形成 + 相邻帧时域差分去静态多径
                                                     输出: 水平热图序列 y_hor(x,y,t) 与垂直热图序列 y_ver(y,z,t)
                                                     │
                   ┌─────────────────────────────────┴─────────────────────────────────┐
                   ▼ ResNet + FPN 水平特征编码                                          ▼ ResNet + FPN 垂直特征编码
        F_hor ∈ R^{C × H × W_hor}                                            F_ver ∈ R^{C × H × W_ver}
                   │                                                                   │
                   ├─► ② RPN 人体候选框检测 (仅在俯视水平面定位每个人 3D 包围盒)           │
                   │      ──► 针孔相机几何投影 (Eq. 4) 对齐至正面成像平面 RoI 框          │
                   └──────────────────────────────┬────────────────────────────────────┘
                                                  ▼ ③ 框内 4 层多头注意力跨视角融合 (Multi-Head Fusion)
                                        沿 (C×H) 压平横竖空间列向量 → 截取相关矩阵左下角“水平×垂直”交叉块
                                                  │
                                                  ▼ ④ 3 级“反卷积-卷积”掩码解码器 + 贴回成像平面投影框
                                        多人稠密二值人体剪影掩码 (Silhouette Masks)
```

### 2. 双正交平面波束形成、时域差分去噪与阵列物理账本（原文 §III-A，Eq. 1–3）

直接计算全三维网格点 $(x, y, z)$ 的复回波叠加复杂度为 $\mathcal{O}(N _ x N _ y N _ z K M)$。RFMask 沿用正交平面分解策略，将接收频域/快时间采样索引 $k \in \lbrace 1, \dots, K \rbrace$（对应瞬时波长 $\lambda _ k$）与虚拟阵元通道 $m \in \lbrace 1, \dots, M \rbrace$（$M = 86$）的复信号分别投影至水平俯视平面 $(x, y)$ 与垂直侧视平面 $(y, z)$，并在投影前引入**相邻帧时域复数相减** $\Delta s _ {k, m, t} = s _ {k, m, t} - s _ {k, m, t-1}$：

$$y _ {\text{hor}}(x, y, t) = \left| \sum _ {k=1}^{K} \sum _ {m=1}^{M} \left( s _ {k, m, t}^{\text{hor}} - s _ {k, m, t-1}^{\text{hor}} \right) \exp\left( j 2\pi \frac{d _ m^{\text{hor}}(x, y)}{\lambda _ k} \right) \right|$$

$$y _ {\text{ver}}(y, z, t) = \left| \sum _ {k=1}^{K} \sum _ {m=1}^{M} \left( s _ {k, m, t}^{\text{ver}} - s _ {k, m, t-1}^{\text{ver}} \right) \exp\left( j 2\pi \frac{d _ m^{\text{ver}}(y, z)}{\lambda _ k} \right) \right|$$

其中 $d _ m^{\text{hor}}(x, y)$ 与 $d _ m^{\text{ver}}(y, z)$ 为信号经目标格点至第 $m$ 对虚拟收发阵元的双程几何距离。由于室内墙壁、铁柜及桌椅的直接反射与固定多径回波不随时间 $t$ 改变，$\Delta s _ {k, m, t} \approx 0$ 将静态杂波直接归零；而即使站立不动的人体也存在胸腔呼吸与微姿态晃动（在 $\lambda \approx 3.8\text{ mm}$ 下仅 $1\text{ mm}$ 微动就会引发 $\Delta \phi = \frac{4\pi \times 1\text{ mm}}{3.8\text{ mm}} \approx 189^\circ$ 的剧烈相位翻转！），人体回波在差分后被清晰剥离凸显。

**最小物理手算算例——为什么两块 TI 级联板能画出肩臂剪影，而单芯片雷达做不到？**
核算两台 TI MMWCAS-RF-EVM 的原生空间分辨力（带宽 $B = 1.23\text{ GHz}$，中心载频约 $78\text{ GHz}$，半波长间距 $d = \lambda / 2$，有效虚拟线阵孔径达 $M = 86$ 阵元）：
1. **纵深距离分辨率**：$\Delta R = \frac{c}{2 B} = \frac{3 \times 10^8}{2 \times 1.23 \times 10^9} \approx \mathbf{12.2\text{ cm}}$（负责区分前后站立的不同行人）。
2. **正交双轴超细角分辨率（画出正面人形轮廓的真正功臣）**：正面剪影画在横轴宽度 $x$ 与纵轴高度 $z$ 构成的平面上，恰好分别由水平 $86 \times 1$ 线阵的方位角与垂直 $86 \times 1$ 线阵的俯仰角直接张成！正视轴方向（$\theta = 0^\circ$）的瑞利角分辨率为：

$$\Delta \theta = \frac{2}{M} = \frac{2}{86}\text{ rad} \approx 0.02326\text{ rad} \approx \mathbf{1.33^\circ}$$

站在距离雷达 $R = 2.0\text{ m}$ 处时，横向与纵向物理分辨光斑仅为 $R \cdot \Delta \theta = 2.0 \times 0.02326 \approx \mathbf{4.65\text{ cm}}$（而普通 $8$ 阵元单芯片雷达在 $2\text{ m}$ 处光斑宽达 $50\text{ cm}$，比整个人肩宽还粗 $10$ 倍）。$4.65\text{ cm}$ 的横向 $\times$ 纵向电磁网格粒度，正是 RFMask 能分辨头部、双肩与张开手臂的物理底气。

### 3. 俯视 RPN 检测、跨平面多头注意力融合与训练目标（原文 §III-B–D，Eq. 4–8）

1. **仅在水平特征图上运行 RPN 框人**：两路独立同构的 ResNet + FPN 骨干提取特征 $\mathbf{F} _ {\text{hor}} \in \mathbb{R}^{C \times H \times W _ {\text{hor}}}$ 与 $\mathbf{F} _ {\text{ver}} \in \mathbb{R}^{C \times H \times W _ {\text{ver}}}$。由于水平俯视图 $(x, y)$ 同时展开了房间横向宽度与纵深，人与人之间极少在俯视平面完全重叠，系统只把 $\mathbf{F} _ {\text{hor}}$ 送入区域候选网络（RPN）回归每个人的候选边界框与前景置信度，再结合人体高度先验通过针孔投影矩阵（Eq. 4）映射为正面成像平面上的目标框——这一步提前切除 80% 以上无人背景区的残余多径噪声。
2. **截取交叉子块的四层多头注意力融合（Multi-Head Fusion）**：水平特征缺乏高度维 $z$，垂直特征缺乏宽度维 $x$，直接按通道硬拼（Concatenation）空间坐标轴根本不对齐。RFMask 将目标框对应的水平特征与垂直特征分别沿 $(C \times H)$ 维压平为宽度序列向量 $\mathbf{U} _ {\text{hor}} \in \mathbb{R}^{W _ {\text{hor}} \times (C H)}$ 与 $\mathbf{U} _ {\text{ver}} \in \mathbb{R}^{W _ {\text{ver}} \times (C H)}$，首尾拼接成长度为 $W _ {\text{hor}} + W _ {\text{ver}}$ 的联合序列送入 $4$ 层多头自注意力（Multi-Head Attention）。其全尺寸注意力关联矩阵具有 $2 \times 2$ 分块结构：

$$\mathbf{A} = \operatorname{Softmax}\left( \frac{[\mathbf{Q} _ {\text{hor}}; \mathbf{Q} _ {\text{ver}}] [\mathbf{K} _ {\text{hor}}; \mathbf{K} _ {\text{ver}}]^{\top}}{\sqrt{d _ k}} \right) \in \mathbb{R}^{(W _ {\text{hor}} + W _ {\text{ver}}) \times (W _ {\text{hor}} + W _ {\text{ver}})}$$

将该矩阵按前 $W _ {\text{hor}}$ 行/列与后 $W _ {\text{ver}}$ 行/列划分为四个象限块 $(\mathbf{A} _ {\text{hor, hor}}, \mathbf{A} _ {\text{hor, ver}}; \, \mathbf{A} _ {\text{ver, hor}}, \mathbf{A} _ {\text{ver, ver}})$，其中左下角交叉子块 $\mathbf{A} _ {\text{ver, hor}} = \mathbf{A}[W _ {\text{hor}} :,\, : W _ {\text{hor}}] \in \mathbb{R}^{W _ {\text{ver}} \times W _ {\text{hor}}}$ 恰好度量了**每一个垂直高度切片与每一个水平横向切片之间的空间共现能量响应**（即正面二维 $(z, x)$ 网格张量）！网络专门截取该左下角跨视角耦合块送入由 $3$ 组“反卷积-卷积（Deconv-Conv）”组成的掩码解码器，上采样恢复精细二值剪影。
3. **两阶段联合损失函数（Eq. 5–7）**：总损失为 RPN 检测损失与 RoI 二值掩码交叉熵损失之和：

$$\mathcal{L} = \mathcal{L} _ {\text{detect}} + \mathcal{L} _ {\text{mask}} = \left( \mathcal{L} _ {\text{cls}}(p, p^{\ast}) + \lambda _ {\text{det}} \, p^{\ast} \mathcal{L} _ {\text{smooth-L1}}(t, t^{\ast}) \right) + \mathcal{L} _ {\text{BCE}}(\hat{\mathbf{M}}, \mathbf{M}^{\ast})$$

其中仅当候选框为真前景（$p^{\ast} = 1$）时才激活框回归 Smooth-$L _ 1$ 损失与分辨率 $m \times m$ 的像素级掩码损失 $\mathcal{L} _ {\text{BCE}}$。

---

## 关键实验与消融

作者构建了大规模多模态射频剪影数据集：涵盖 $10$ 个不同采集位置、$11$ 类环境与动作条件（正常视距、泡沫板/纸箱/瑜伽垫完全视觉遮挡、弱光黑屋，以及站立、行走、坐下、深蹲复杂动作），累计 **$804,760$ 帧毫米波雷达数据与 $402,380$ 帧多视角相机图像**。

### 1. 主实验：三大场景子集与序列长度对比（核对原文 Table I，指标：Mask IoU $\uparrow$）

括号内数字代表输入连续雷达帧数（$4$ 帧 = $0.2\text{ s}$，$12$ 帧 = $0.6\text{ s}$）；`RFPose` 为将单阶段 [RF-Pose](/papers/rf-pose-through-wall/) 解码输出改造为人体剪影的直接对比基线：

| 模型与时间窗配置 | 单人子集 (Single) | 多人子集 (Multiple) | 复杂动作子集 (Action) | 稳定性与增益分析 |
| :--- | :---: | :---: | :---: | :--- |
| **RFPose (4 帧)** | $0.664$ | $0.626$ | $0.616$ | 遇多人干扰与大幅深蹲/坐姿，单阶段全图解码明显掉分（-4.8%） |
| **RFMask (4 帧)** | $0.681$ | $0.682$ | $0.681$ | 短时窗即超越 RFPose(12/32/64) 所有更长时窗版本 |
| **RFPose (12 帧)** | $0.675$ | $0.631$ | $0.614$ | 堆长序列仍救不回多人与动作子集的噪声混叠 |
| **RFMask (12 帧，完整版)** | **$0.706$** | **$0.711$** | **$0.705$** | **较基线在多人/动作子集大幅跃升 $+0.080 / +0.091$，三子集零退化** |

### 2. 骨干深度反直觉规律与核心组件消融（原文 Table II & Table III）

- **射频热力图不需要深层重型骨干（Table II）**：在 $12$ 帧输入下，RPN 人体检测最高取得 **$\text{AP } 0.632$、$\text{Recall } 0.701$**；将特征骨干从轻量的 **ResNet-18** 加深近三倍至 **ResNet-50**，检测指标仅微弱提升 **$0.011$**。这揭示了射频工程的一条普遍准则：毫米波热力图缺乏 RGB 图像复杂的高频颜色纹理，浅层轻量卷积即可充分榨干空间能量结构，盲目堆深网络只会徒增算力与过拟合风险。
- **双正交视角与多头融合消融（Table III）**：砍掉垂直雷达（仅保留水平单视角）导致纵向蹲坐轮廓严重失真；把 4 层 Multi-Head Fusion 退化为简单特征拼接（Concatenation）后，不仅整体 IoU 下滑，单人简单子集与多人/动作复杂子集之间的精度裂口重新拉大，证实左下角跨平面相关性注意力是对齐正交射频特征的核心机件。
- **全黑与纸箱/泡沫遮挡定性验证（原文 Fig. 8）**：在关灯全黑或用厚纸箱/泡沫板完全挡死正面跟随相机时，RGB Mask R-CNN 彻底失效，而 RFMask 输出的人体剪影与侧面无遮挡相机三角化重投影的 3D 骨架包络依然严密吻合。

---

## 失效边界与工程代价

1. **完全静止昏迷目标会被“时域相减”当作静态背景抹除**：信号预处理依赖相邻帧差分 $s _ t - s _ {t-1}$ 消除墙面多径。若被监护老人在浴室摔倒后陷入深度昏迷、肢体完全僵直且呼吸胸廓起伏极微弱（或恰好侧向背对波束），相邻帧回波近乎恒定，差分滤波器会把躺地人体连同地板一起清零——在安防与康养落地上必须并联低频呼吸多普勒检测通道兜底。
2. **手掌与足尖等末梢肢体的镜面反射物理上限**：尽管 $86 \times 1$ 阵列角分辨率达 $1.33^\circ$，但手腕、手指与脚踝表面积窄且曲率大，侧向偏转时极易因镜面散射丢失回波，导致约 $0.71$ 的 Mask IoU 主要扣分在四肢末端边缘残缺上。
3. **极端暗光/全遮挡场景缺乏像素级定量真值**：由于“老师”Mask R-CNN 本身依赖光学相机，当全屋关灯时连老师也无法生成真值剪影，导致论文对弱光/全遮挡场景只能做定性展示（或借无遮挡侧相机重投影骨架做粗参考），且训练期视觉老师对特定姿态的分割偏差会被射频学生原样继承。
4. **双四芯片级联雷达的高昂硬件门槛与跨户型泛化局限**：两台 TI MMWCAS-RF-EVM 级联评估板体积大、功耗与采购成本远高于单芯片雷达（数千美元级科研套件 vs 数十美元单芯片），且原文主要通过在同一大房间内挪动双雷达至 $10$ 个位置来模拟多环境，尚未在十余栋异构建材建筑上做类似 [PanoRadar](/papers/panoradar/) 的严格跨楼留一法盲测。

---

## 技术谱系与导读关联

- **中科大 Yan Chen / Dongheng Zhang 团队射频人体感知系列**：**RFMask**（IEEE TMM 2022，双正交级联雷达 + 两阶段多头融合做二维稠密人形剪影）与本子集下一篇 **[RFPose-OT](/papers/rfpose-ot/)**（IEEE TCSVT 2023，同一团队用最优传输 Sinkhorn 理论对齐射频与三维骨架特征空间）出自同一硬件平台与研究组，分别攻克了人体表征的“二维稠密轮廓掩码”与“三维关节点跨域分布对齐”。
- **导读 Ch19 谱系位置**：对应本站导读 [Ch19：射频感知](../guide/ch19-rf-perception.md) 的人体形状感知层：
  - 向上承接 MIT [RF-Pose](/papers/rf-pose-through-wall/)（CVPR 2018，正交平面分解 + 跨模态相机监督的开创者）与视觉实例分割经典 **Mask R-CNN**；
  - 横向对比 [Person-in-WiFi](/papers/person-in-wifi/)（用现成廉价 Wi-Fi CSI 做低清人体分割/姿态）与 [Argus](/papers/argus-mmego/)（将毫米波缩小到双耳 $7.5\text{ g}$ 配件直接重建三维 SMPL 参数化人体网格）。

---

## 原文信息

- **标题**：RFMask: A Simple Baseline for Human Silhouette Segmentation with Radio Signals
- **作者**：Zhi Wu, Dongheng Zhang, Chunyang Xie, Cong Yu, Jinbo Chen, Yang Hu, Yan Chen（中国科学技术大学 USTC）
- **期刊**：IEEE Transactions on Multimedia (TMM), 2022 / 2023
- **链接**：[arXiv:2201.10175](https://arxiv.org/abs/2201.10175)

```bibtex
@article{wu2022rfmask,
  title   = {RFMask: A Simple Baseline for Human Silhouette Segmentation with Radio Signals},
  author  = {Wu, Zhi and Zhang, Dongheng and Xie, Chunyang and Yu, Cong and Chen, Jinbo and Hu, Yang and Chen, Yan},
  journal = {IEEE Transactions on Multimedia},
  year    = {2022},
  url     = {https://arxiv.org/abs/2201.10175}
}
```
