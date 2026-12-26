---
title: "TraceVLA: Visual Trace Prompting"
slug: tracevla
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2412.10345"
venue: ICLR
year: 2024
era: frontier
num: 123
generated_at: 2026-07-01
---

# TraceVLA：把历史运动点轨迹画进当前画面，零架构改动补齐 VLA 时空进展感知

## 一句话总结（TL;DR）

TraceVLA 针对单帧 VLA 只看当前静态 RGB 画面而丢失运动历史与任务状态进展的缺陷，提出**视觉轨迹提示（Visual Trace Prompting）**：用密集点追踪器 `CoTracker` 提取过去 6 步机械手与运动物体的 2D 活跃点轨迹并叠加渲染到当前帧上，以“原始干净图像 + `<sep>` 分隔符 + 轨迹叠加图像”双流喂入现成 VLA。在不改动作头、不堆叠多帧图像的前提下，TraceVLA 在 [SimplerEnv](/papers/simpler-env/) 137 项评测配置上比 [OpenVLA](/papers/openvla/) 平均提升约 **10%**，在 WidowX 真机上取得 **3.5 倍**成功率，且 4B 紧凑版 `TraceVLA-Phi3` 即可追平 7B OpenVLA。

- **用视觉编码器最擅长的 2D 图形消化时序历史**：论文严格消融证明，直接拼接过去 6 帧原始图像会因背景冗余反而掉分 **约 6%**，把轨迹坐标写成文字拼入 Prompt 仅涨 **+2.4%**，而画成像素线条交给视觉塔处理能直接带来近 **+10%** 跃升。
- **零相机标定、同时捕获“手与物”的滑动窗口点追踪**：无需相机外参或机械臂正运动学，直接在图像空间从 $40 \times 40$ 网格筛选 $M = 5$ 条活跃点轨迹，既能看见夹爪从哪来，也能看见被推拉物体是否已发生位移；配合每 $N$ 步跑一次 $2N$ 窗口的分段摊销策略大幅削减追踪开销。
- **严格的“同数据无轨迹”因果对照**：在完全相同的 15 万条轨迹上不画 trace 微调 `OpenVLA-7B` 仅涨 **+1.1%**（4B 版甚至降 **0.3%**），加上视觉轨迹后立刻跃升，彻底排除“涨点来自额外微调数据”的干扰解释。

---

## 场景与核心痛点

以 [OpenVLA](/papers/openvla/) 和 [RT-2](/papers/rt-2/) 为代表的标准 VLA 将策略简化为无记忆的单帧马尔可夫映射 $\pi(\mathbf{a} _ {t} \mid \mathbf{I} _ {t}, l)$。在真实闭环操作中，仅凭单张静态 RGB 快照 $\mathbf{I} _ {t}$ 会引发严重的**状态混叠（State Aliasing）与进展盲区**（论文 Section 1 & Section 2）：

1. **单帧静态画面分不清“正在靠近、已经抓完还是卡死打转”**：例如执行“打开抽屉再关上”或“把玉米放进锅里后移开手臂”时，抽屉半开的一帧静态照片根本看不出夹爪此刻是在往外拉还是往里推；同样，当夹爪抓滑或撞到箱壁停滞不前时，单帧策略看不见过去几步位移为零，只会反复输出同一错误动作陷入死循环。
2. **朴素多帧堆叠（Frame Stacking）引发 Token 爆炸与背景干扰**：如果直接把过去 $N = 6$ 帧原始 RGB 图拼成序列喂给 VLM，视觉 token 数瞬间膨胀 6 倍（从 256 涨到 1536），而相邻帧 $95\%$ 以上的桌面背景像素完全静止。论文实测在 `OpenVLA` 中直接拼入 6 帧历史图像，[SimplerEnv](/papers/simpler-env/) 成功率不仅不涨，反而因注意力被海量冗余背景稀释而**下降约 6%**。
3. **文本化历史坐标存在跨模态对齐鸿沟**：另一种做法是把过去几步的动作或轨迹点写成文本字符串（如 `[(112, 140) -> (118, 132)]`）塞进语言 Prompt。然而 LLM 很难在内部将抽象 ASCII 数字精确映射回 ViT 切出的二维图像块空间，实测收益仅 **+2.4%**，远未发挥预训练 VLM 的空间感知潜力。

---

## 方法拆解

### 1. 端到端视觉轨迹生成与双图输入链路（论文 Section 3, Figure 2）

TraceVLA 完全复用现成 VLA 的主干与离散动作词表输出结构（提供基于 `OpenVLA-7B` 的主力版 **`TraceVLA-7B`** 与基于 `Phi-3-Vision-4B` 的紧凑版 **`TraceVLA-Phi3`**），仅在视觉输入前端引入离线/在线一致的三步轨迹提示管线：

| 管线阶段 | 核心算子与超参配置 | 输入张量 / 数据结构 | 输出张量 / 数据结构 |
| :--- | :--- | :--- | :--- |
| **1. 分段密集点追踪** | `CoTracker`，网格 $K = 40$，分段跨度 $2N = 12$ | 滑动历史帧窗口 $\mathbf{I} _ {kN : (k+2)N} \in \mathbb{R}^{12 \times 3 \times 224 \times 224}$ | $K^{2} = 1600$ 个候选点在窗口内的 2D 像素坐标轨迹 |
| **2. 活跃轨迹筛选与绘制** | 位移阈值过滤 + 随机采样 $M = 5$ 条，线宽 `lw=2` | 当前帧 $\mathbf{I} _ {t}$ + 最近 $N = 6$ 步候选轨迹 | 叠加渐变色运动轨迹线的增强图像 $\mathbf{I} _ {t}^{\text{trace}} \in \mathbb{R}^{3 \times 224 \times 224}$ |
| **3. 双图分隔符编码** | 冻结/微调视觉塔 + 可学习 `<sep>` 向量 $\mathbf{e} _ {\text{sep}}$ | 原始图 $\mathbf{I} _ {t}$、轨迹图 $\mathbf{I} _ {t}^{\text{trace}}$、文本指令 $l$ | 拼接序列 $[\mathbf{E} _ {v}(\mathbf{I} _ {t}); \mathbf{e} _ {\text{sep}}; \mathbf{E} _ {v}(\mathbf{I} _ {t}^{\text{trace}}); \mathbf{E} _ {l}(l)]$ |
| **4. 动作自回归解码** | `Llama-2-7B`（或 `Phi-3-4B`）+ 256 分箱词表 | 总长 $256 + 1 + 256 + L _ {\text{txt}}$ 的多模态序列 | 7 维末端控制动作 token $(\Delta x, \Delta y, \Delta z, \Delta r, \Delta p, \Delta y, g)$ |

完整张量流与双流对照接口如下：

```text
历史帧缓存 [I_{t-N}, ..., I_t] ∈ R^{(N+1) × 3 × 224 × 224} (默认窗口 N = 6)
  │
  ├──► [每 N=6 步触发一次 2N=12 帧分段 CoTracker 追踪]
  │      40×40 均匀网格 (1600 点) ──► 滤除静止背景点 ──► 采样 M=5 条活跃点 2D 轨迹 T_t
  │                                                           │
  │      ┌─────────── 保留无遮挡原始画面 I_t ─────────────────┤
  │      │                                                    ▼ 渐变折线图层渲染 (linewidth=2, 不传梯度)
  │      ▼                                              轨迹增强图 I_t^{trace} ∈ R^{3 × 224 × 224}
  │   原始图 I_t ∈ R^{3 × 224 × 224}                          │
  │      │                                                    ▼
  │      ▼ DINOv2 + SigLIP 视觉编码器                  同一共享 DINOv2 + SigLIP 视觉编码器
  │   干净视觉特征 E_raw ∈ R^{256 × 4096}               轨迹视觉特征 E_tr ∈ R^{256 × 4096}
  │      │                                                    │
  └──────┴──────────────► [ E_raw (256) ; <SEP> (1) ; E_tr (256) ; E_txt (L_txt) ]
                                                  │
                                                  ▼
                                  VLA 语言主干 (7B Llama-2 / 4B Phi-3)
                                                  │
                                                  ▼
                                  7 个离散动作 token ──► 反量化执行 6-DoF + 夹爪控制
```

**为什么要同时喂“原图 + 轨迹增强图”而不是只喂一张画了线的图？**
直接在 $\mathbf{I} _ {t}$ 上画粗彩色折线会遮挡夹爪指尖与细小目标物（如玉米粒、抽屉边缘缝隙）的关键纹理。同时输入干净的 $\mathbf{I} _ {t}$ 与带线的 $\mathbf{I} _ {t}^{\text{trace}}$，并在中间插入一个可学习分隔符向量 $\mathbf{e} _ {\text{sep}} \in \mathbb{R}^{d}$，既让模型从 $\mathbf{I} _ {t}$ 看清无损局部几何细节，又让自注意力跨过 `<sep>` 逐位置比对两张图提取“过去 6 步谁往哪个方向移动了多少像素”。

### 2. 核心数学机制：分段摊销点追踪与双流训练策略

#### （1）活跃轨迹筛选与分段摊销追踪调度（论文 Section 3.1）

在图像平面 $[0, W) \times [0, H)$ 上铺设 $K \times K$（$K = 40$，共 $1600$ 个格点）查询网格，由点追踪网络 `CoTracker` 输出各点在时间窗 $[t - N, t]$ 内的二维像素轨迹 $\mathbf{u} _ {i, \tau} = (u _ {i, \tau}, v _ {i, \tau}) \in \mathbb{R}^{2}$ 及可见性掩码。为剔除占画面绝大多数的静止桌面背景，计算第 $i$ 个点在最近 $N$ 步内的累积欧氏像素路程 $d _ {i}(t)$，仅保留路程超过运动阈值 $\delta _ {\text{move}}$ 的活跃点集合 $\mathcal{A} _ {t}$：

$$d _ {i}(t) = \sum _ {\tau = t - N + 1}^{t} \left\lVert \mathbf{u} _ {i, \tau} - \mathbf{u} _ {i, \tau - 1} \right\rVert _ {2}, \qquad \mathcal{A} _ {t} = \left\lbrace i \in \lbrace 1, \dots, K^{2} \rbrace \;\middle|\; d _ {i}(t) > \delta _ {\text{move}} \right\rbrace$$

随后从活跃集 $\mathcal{A} _ {t}$ 中均匀随机采样至多 $M = 5$ 条代表性轨迹 $\mathcal{T} _ {t}^{(M)}$（若 $|\mathcal{A} _ {t}| = 0$ 则不绘制线条），按时间先后由冷色至暖色（或透明度渐变）在当前帧副本上连线绘出方向感。

如果每走一步控制都重新在最近帧序列上调一次 `CoTracker`，视频点追踪本身的延迟会拖慢推理并拉高 15 万条训练数据的预处理账单。为此，论文设计了**步长为 $N$、窗口长为 $2N$ 的重叠滑窗摊销机制**：将整条演示轨迹切分为互相重叠 $50\%$ 的区间段：

$$\mathcal{W} _ {m} = \left[ m N, \; (m + 2) N \right), \qquad m = 0, 1, 2, \dots$$

每进入一个新段（即每隔 $N = 6$ 步）仅运行一次长度为 $2N = 12$ 帧的 `CoTracker` 追踪并缓存轨迹表。对于任意时刻 $t \in [(m + 1)N, (m + 2)N)$，它在第 $m$ 个追踪段 $\mathcal{W} _ {m}$ 内部已经积累了 $t - mN \ge N$ 步连续点坐标，直接查表切片即可取出完整的 $N$ 步历史轨迹！

#### （2）冷启动兼容的随机丢弃监督微调（论文 Section 3.2）

在每轮任务刚开始的 $t = 0$ 时刻（或画面尚无任何运动的静止帧），历史轨迹为空集 $\mathcal{T} _ {0}^{(M)} = \emptyset$。为防止模型形成“必须看到彩色线条才肯动”的病态依赖，训练阶段在 **150K** 条轨迹数据上以一定概率随机将输入退化为无轨迹单图模式，在统一的离散动作自回归交叉熵目标下联合微调：

$$\mathcal{L} _ {\text{TraceVLA}}(\theta) = - \sum _ {j = 1}^{7} \log P _ {\theta}\!\left(a _ {t, j} \;\middle|\; \Phi _ {v}(\mathbf{I} _ {t}), \, \mathbf{e} _ {\text{sep}}, \, \Phi _ {v}(\mathbf{I} _ {t}^{\text{trace}}), \, \Phi _ {l}(l), \, a _ {t, < j}\right)$$

其中 $\Phi _ {v}$ 为视觉编码器与投影层，$\Phi _ {l}$ 为文本嵌入层，$a _ {t, j} \in \lbrace 1, \dots, 256 \rbrace$ 为第 $j$ 个动作维度的分箱 token。对于 4B 紧凑模型 `TraceVLA-Phi3`，由于原版 `Phi-3-Vision-4B` 未经过机器人预训练，作者先在 [Open X-Embodiment](/papers/open-x-embodiment/) 的 **970K** 条轨迹上预训练出单帧基座 `OpenVLA-Phi3`，再在相同的 **150K** 带轨迹数据集上做 SFT。

### 3. 最小手算算例：分段追踪摊销账本与双图 vs 6 帧堆叠注意力开销

1. **60 步操作回合的 `CoTracker` 调用次数手算（$N = 6, 2N = 12$）**：
   - **逐帧重跑方案**：在 $T = 60$ 步回合中，每步对最近 $N + 1 = 7$ 帧跑一次点追踪，共需调用 `CoTracker` **$60$ 次**，累计处理 $60 \times 7 = \mathbf{420}$ 帧次；
   - **TraceVLA 重叠分段方案**：将 $[0, 60)$ 划分为 $[0, 12), [6, 18), [12, 24), \dots, [48, 60)$ 共 **$9$ 个**长度为 12 帧的重叠窗口，整个回合仅调用 `CoTracker` **$9$ 次**（累计处理 $9 \times 12 = \mathbf{108}$ 帧次，计算量直降 **$74.3\%$**）；随便抽检第 $t = 15$ 步，它落在第 $m = 1$ 段 $[6, 18)$ 内，段内已追踪区间为 $[6, 15]$ 共 $9 \ge 6$ 步历史，直接截取 $[9, 15]$ 即可零等待画出最近 6 步轨迹。
2. **双图轨迹提示 vs 6 帧原始图像堆叠的 Token 与自注意力账本**：设每张 $224^{2}$ 图像编码为 $256$ 个视觉 token，指令文本长 $L _ {\text{txt}} = 24$，动作长 $7$：
   - **6 帧图像直接拼接**：总序列长 $L _ {\text{stack}} = 6 \times 256 + 24 + 7 = \mathbf{1567}$ 个 token，每层自注意力配对规模为 $1567^{2} \approx \mathbf{2.46 \times 10^{6}}$，且其中超过 $1400$ 个 token 是重复的桌面与背景墙；
   - **TraceVLA 双图 + `<sep>`**：无论历史窗口 $N$ 设为 6 步还是 12 步，历史全部被光栅化进同一张 $224^{2}$ 图像像素内，总序列长恒为 $L _ {\text{trace}} = 256 + 1 + 256 + 24 + 7 = \mathbf{544}$ 个 token，单层自注意力配对数仅 $544^{2} \approx \mathbf{2.96 \times 10^{5}}$（算力开销仅为 6 帧堆叠的 **$12.0\%$**，成功率反而高出逾 15 个百分点）。

---

## 关键实验与消融

### 1. SimplerEnv 跨 137 项配置全面对比（论文 Section 4.1, Table 1）

作者在高度对齐真机物理与视觉分布的 [SimplerEnv](/papers/simpler-env/) 基准上评测了两大机器人体系（WidowX / [BridgeData V2](/papers/bridgedata-v2/) 4 项任务 + Google Robot / Fractal 4 项任务在 Visual Matching `VM` 与 Variant Aggregation `VA` 两种模式下的全部 137 种环境变体）：

| 评测体系与模式 | 具体评测子任务（4 项） | `OpenVLA-7B` 基线 | **`TraceVLA-7B`（本文）** | 绝对提升幅度 |
| :--- | :--- | :---: | :---: | :---: |
| **SimplerEnv-Bridge（WidowX）** | Spoon / Carrot / Stack Block / Eggplant | 8.3% / 8.3% / 4.2% / 45.8%（均值 **16.7%**） | **12.5% / 16.6% / 16.6% / 65.0%（均值 27.7%）** | **+11.0%** |
| **Google Robot（Visual Matching）** | Pick Coke / Move Near / Drawer / Put in Drawer | 23.7% / 65.0% / 57.4% / 0.0%（均值 **36.5%**） | **45.0% / 63.8% / 63.1% / 11.1%（均值 45.8%）** | **+9.3%** |
| **Google Robot（Variant Aggregation）** | 同上 4 项（跨背景/光照/纹理聚合变体） | 61.3% / 55.8% / 24.9% / 1.0%（均值 **35.8%**） | **64.3% / 60.6% / 61.6% / 12.5%（均值 49.8%）** | **+14.0%** |

值得重点盯住两类极吃时空进展感知的任务：
- **`Open / Close Drawer`（Variant Aggregation）**：成功率从 `OpenVLA-7B` 的 $24.9\%$ 暴涨至 **61.6%（+36.7 个百分点）**；
- **`Put Apple/Object in Drawer`（两阶段长程任务：先拉开抽屉，再抓物体放进去）**：单帧 `OpenVLA-7B` 几乎完全迷失阶段状态（`VM` $0.0\%$ / `VA` $1.0\%$），而 `TraceVLA-7B` 凭借画面上的历史运动轨迹明确区分当前处于第一阶段还是第二阶段，提升至 **11.1% / 12.5%**。此外，4B 紧凑版 `TraceVLA-Phi3` 在大幅降低显存与推理耗时的同时，整体表现全面追平甚至局部超越 7B 原版 `OpenVLA`。

### 2. WidowX 真机评测与严格控制变量消融（论文 Section 4.2 & Section 4.3, Table 2）

- **WidowX-250 真机 4 项任务（含柔性物体与分布外未见物体）**：`TraceVLA` 整体平均成功率达到 `OpenVLA` 基线的 **3.5 倍**；其中在训练未见的分布外任务 `Pick-and-Place Corn`（抓玉米入容器）上，`TraceVLA` 取得 **8/10（80%）** 成功率，而 `OpenVLA` 仅为 **1/10（10%）**。
- **锁定因果来源的四大消融对照**：

| 消融实验组设置 | 相对单帧 OpenVLA 基线变化 / 绝对得分 | 核心物理结论 |
| :--- | :---: | :--- |
| **同款 150K 数据微调（不画 Trace，`7B` / `Phi3-4B`）** | 仅 **+1.1%** / **-0.3%**（基本不涨） | 彻底证伪“提升来自多训了 15 万条数据”，收益 100% 锁定在视觉轨迹提示本身 |
| **直接拼接过去 6 帧原始 RGB 图像** | **下降约 6.0%** | 原始多帧海量静态背景严重稀释 VLM 注意力，不如稀疏活跃轨迹干净 |
| **将相同 2D 轨迹点写成文本坐标塞入 Prompt** | 仅 **+2.4%** | 语言空间读数字坐标远不如视觉塔直接在同一图像坐标系里看线条高效 |
| **轨迹线宽鲁棒性（`lw=1` / `lw=2` / `lw=3`，Google Robot）** | **47.2% / 47.7% / 47.8%**（vs 基线 40.2%） | 只要线条清晰可见，模型对线宽、配色与透明度等绘图超参高度不敏感 |

---

## 失效边界与工程代价

1. **2D 图像平面投影完全丢失光轴（深度 Z 轴）方向运动历史**：轨迹是把三维运动正交/透视压扁到二维像素 $(u, v)$ 上画出来的。当机械手正对着单目相机光轴前后直推或垂直下压（例如正上方俯视相机下的精密插孔下压）时，三维深度位移 $\Delta Z$ 很大但二维像素坐标几乎不动（$\Delta u \approx 0, \Delta v \approx 0$），不仅容易被阈值 $\delta _ {\text{move}}$ 当成静止点滤掉，画出来也缩成一个原地不动的小圆点，无法辅助深度方向进展判断（这一点需要结合 [SpatialVLA](/papers/spatialvla/) 的 3D 几何编码补足）。
2. **腕部移动相机或移动底盘引发全局背景伪轨迹污染**：TraceVLA 的“活跃点筛选 $d _ {i}(t) > \delta _ {\text{move}}$”隐含假设**相机固定在第三人称支架上（Static Third-Person Camera）**。一旦切换到安装在机械手腕上的眼在手上（Eye-in-Hand）相机或移动操作底盘（如 [Mobile ALOHA](/papers/mobile-aloha/)），手一动，整张画面 1600 个背景格点在像素平面上全都在剧烈位移，$\mathcal{A} _ {t}$ 会被桌面纹理伪轨迹彻底淹没，随机采出的 $M = 5$ 条线大概率画在无关背景上。
3. **重度遮挡下的 `CoTracker` 漂移与分段边界延迟毛刺**：当机械臂末端深入抽屉内部或被大型物体完全遮挡超过数帧时，`CoTracker` 可能发生跟踪点跳变漂移，在画面上拉出横跨屏幕的错误折线误导策略；同时工程部署中每隔 $N = 6$ 步触发一次 12 帧 `CoTracker` 推理，会在第 $6, 12, 18 \dots$ 步产生周期性预处理延迟尖峰，需用异步线程预追踪平滑。
4. **双图输入使视觉 Token 翻倍并继承离散自回归延迟**：相比单图 `OpenVLA` 的 256 个视觉 token，双图 + `<sep>` 把视觉上下文翻倍至 **513 个 token**，同时输出端依然沿用 7 步串行离散 token 自回归，并未解决单步高频精细控制的速度瓶颈。

---

## 技术谱系与导读关联

- **与 [RT-Trajectory](/papers/rt-trajectory/) 的镜像对偶关系**：两者同属“不改 VLA 内部结构、直接往 RGB 图上画轨迹线借力 VLM 读图先验”的视觉提示代表作，但时间箭头恰好相反——[RT-Trajectory](/papers/rt-trajectory/) 画的是**未来要走的目标轨迹**（充当比自然语言更细的任务指令 Condition），而 **TraceVLA** 画的是**过去刚走完的真实足迹**（充当外置显式的状态记忆 State History）。
- **围绕 [OpenVLA](/papers/openvla/) 基座的三向正交改造坐标**：
  - **改输入端补时空历史**：**TraceVLA**（双图 + CoTracker 历史视觉轨迹）；
  - **改输入/输出空间几何表征**：[SpatialVLA](/papers/spatialvla/)（注入单目 Ego3D 三维位置编码 + 自适应高斯空间动作网格）；
  - **改输出端提速与连续化**：[OpenVLA-OFT](/papers/openvla-oft/)（并行解码 + Action Chunking + 连续 $L _ {1}$ 回归）。
- **导读位置**：对应本站导读 **[Ch12: 开源 VLA 体系——OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)**，建议紧接在 [OpenVLA](/papers/openvla/) 与 [RT-Trajectory](/papers/rt-trajectory/) 之后对照阅读。

---

## 原文信息

- **论文标题**：TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness for Generalist Robotic Policies
- **作者**：Ruijie Zheng, Yongyuan Liang, Shuaiyi Huang, Jianfeng Gao, Hal Daumé III, Andrey Kolobov, Furong Huang, Jianwei Yang（马里兰大学、Microsoft Research）
- **发表会议**：International Conference on Learning Representations (ICLR), 2025（2024 年 12 月公开于 arXiv）
- **论文链接**：https://arxiv.org/abs/2412.10345
- **项目主页**：https://tracevla.github.io/

```bibtex
@inproceedings{zheng2025tracevla,
  title     = {TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness for Generalist Robotic Policies},
  author    = {Zheng, Ruijie and Liang, Yongyuan and Huang, Shuaiyi and Gao, Jianfeng and Daum{\'e} III, Hal and Kolobov, Andrey and Huang, Furong and Yang, Jianwei},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2412.10345}
}
```
