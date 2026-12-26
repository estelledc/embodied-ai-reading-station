---
title: "Membership Inference Attacks on Vision-Language-Action Models"
slug: membership-inference-vla
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2605.07088"
venue: arXiv
year: 2026
era: frontier
num: 176
generated_at: 2026-07-14
---

# Membership Inference on VLAs：面向视觉-语言-动作模型的单步与轨迹级成员推断隐私攻击

## 一句话总结（TL;DR）

针对机器人遥操作数据往往包含私人家庭空间与企业产线专有工艺、而具身 VLA 模型长期缺乏数据记忆泄漏量化审计的空白，马萨诸塞大学阿默斯特分校（UMass Amherst）Peng 等人（arXiv:2605.07088，2026 年 5 月）首次系统构建了面向 VLA 的成员推断攻击（MIA）评估体系：

1. **双粒度（单步样本级 vs 完整轨迹级）× 多访问权限（灰盒词元概率 vs 严格黑盒物理动作）攻击框架**：揭示 VLA 在小规模具身数据集上多轮微调、物理动作空间低维结构化及连续轨迹强时序耦合三大固有攻击面；证明即便模型接口彻底屏蔽内部词元概率（Logits），攻击者仅观测输出的**物理动作误差（Action-$L_1$ / Action-MSE）**，甚至在**无真值动作参考下仅凭输出轨迹的一阶平滑度（Temporal Smoothness）与二阶曲率（Temporal Curvature）**，即可高精度判定某条示范是否属于训练集。
2. **[LIBERO](/papers/libero/) 四大套件上的严重记忆泄漏实证**：在 [OpenVLA](/papers/openvla/)、[$\pi_0\text{-FAST}$](/papers/pi0-fast/)（及附录 [$\pi_{0.5}$](/papers/pi05/)）上，单步纯黑盒 `Action-L1` 在 OpenVLA 与 $\pi_0\text{-FAST}$ 上平均 AUC 分别高达 **$0.9233$** 与 **$0.9731$**（在 $1\%$ 极低误报率下 OpenVLA 平均真阳性率仍达 **$0.7018$**）；升级至轨迹级后，$\pi_0\text{-FAST}$ 聚合似然在全数据集达到 **$\text{AUC} = 1.0000$**，OpenVLA **纯黑盒无真值轨迹平滑度与二阶曲率平均 AUC 更是高达 $0.9989$ 与 $0.9993$**。

---

## 场景与核心痛点

成员推断攻击（Membership Inference Attack, MIA）的核心目标是：给定一条候选数据记录与目标训练好的模型，判断该记录是否曾出现在模型的训练集里。在传统图像分类或文本大模型（LLM）中，MIA 已是标准隐私审计工具；但当攻击目标变成部署在云端控制 API 或合作方工控机上的视觉-语言-动作（VLA）模型时，隐私风险呈现出三个截然不同的物理放大效应：

1. **具身遥操作轨迹携带高密度物理隐私与专有工艺资产**：一条机器人训练轨迹不仅拍下了私人住宅卧室布局、医院病房环境或非公开工厂车间产线，其连续动作序列本身还直接编码了熟练工人的专有装配手法与力位技巧。一旦外部查询者能够通过 MIA 确认“某段特定场景或工艺轨迹被喂进了商用 VLA”，即构成严重的隐私侵犯与训练数据越权取证铁证。
2. **“屏蔽词元概率（Hide Logits）”在机器人动作接口面前彻底失效**：对文本大模型 API，服务商可以通过只返回采样文本、不返回 Token 对数概率（Log-Probabilities）来大幅削弱困惑度类 MIA。然而 VLA 策略的核心业务输出就是**必须下发给电机执行的精确低维连续动作向量 $\hat{\mathbf{a}} _ t \in \mathbb{R}^{d_a}$**（如 7-DoF 末端三维位移增量、三维欧拉角增量与夹爪开合度）。低维欧氏空间中的动作几何误差与连续运动波形无法像开放域自然语言同义句那样隐藏，物理动作输出本身就是天然暴露的强侧信道。
3. **少样本多轮微调与轨迹级时序相关性（Temporal Correlation）的双重放大**：具身下游任务数据集通常仅有几十至几百条示范，工程师往往要用数十亿参数 VLA 在上面反复微调数十个 Epoch，极易诱发深度记忆；更关键的是，一条演示是由 $T = 50\text{–}300$ 个连续控制步组成的轨迹，单帧偶然噪声在沿时间轴聚合一阶速度与二阶加速度特征后被迅速平滑抵消，使训练成员的“运动步态指纹”暴露无遗。

---

## 方法拆解

作者构建了覆盖**两种推断粒度（Sample-Level 单步转移 vs Trajectory-Level 完整轨迹）**与**三种信号层级（灰盒词元似然、有参考黑盒动作误差、无参考黑盒轨迹动力学）**的系统化攻击与审计矩阵：

```text
【待审计查询对象】 单步转移 z = (观测图 o_t, 语言指令 x, 候选动作 a_t)  或  完整轨迹 τ = {(o_t, x, a_t)}_{t=1}^T
        │
        ▼  查询目标已部署 VLA 策略 f_θ (如 OpenVLA-7B / π0-FAST / π0.5)
 ┌───────────────────────────────────┬────────────────────────────────────┬────────────────────────────────────┐
 │ 1. 灰盒概率通道 (需暴露 Logits)   │ 2. 黑盒动作误差通道 (仅读输出 â_t) │ 3. 黑盒无真值动力学通道 (无需真值 a_t!) │
 │ • 单步负对数似然 s_NLL            │ • 一范数负误差 s_L1 = -||â_t - a_t||_1│ • 一阶时序平滑度 s_smooth (相邻动作跳变)│
 │ • 生成词元置信度 s_Conf           │ • 均方负误差 s_MSE = -||â_t - a_t||_2^2│ • 二阶时序曲率 s_curv (二阶离散加速度) │
 │ • 轨迹级多步似然聚合 Agg.-NLL/Conf│ • 轨迹级多步误差均值聚合           │   (捕捉模型对已见轨迹特有的丝滑运动惯性)│
 └─────────────────┬─────────────────┴─────────────────┬──────────────────┴─────────────────┬──────────────────┘
                   └───────────────────────────────────┼────────────────────────────────────┘
                                                       ▼
        【严格低误报率判别门限】 比较攻击得分 S(z 或 τ) ≥ γ_α (按非成员校准使误报率 FPR = α ∈ {0.1%, 1%, 5%})
                                                       ──► 判定：训练集成员 (Member) vs 非成员 (Non-Member)
```

### 1. 双粒度威胁建模与三类核心攻击打分函数

设目标 VLA 策略为 $f _ {\theta}$，单个状态-动作转移样本记为 $z = (\mathbf{o}, \mathbf{x}, \mathbf{a})$，其中 $\mathbf{o}$ 为视觉图像，$\mathbf{x}$ 为自然语言指令，$\mathbf{a} \in \mathbb{R}^{d_a}$ 为真实物理动作向量（经词元化后对应长度为 $K$ 的离散词元序列 $a _ {1:K}$）；一条长度为 $T$ 的完整演示轨迹记为 $\tau = (z _ 1, z _ 2, \dots, z _ T)$（论文同时定义了轨迹级 $\rho$-成员准则：当轨迹内成员转移步占比达到阈值 $\rho$ 时判定整条轨迹为成员）。所有攻击打分函数统一约定为**得分越高越倾向于训练集成员**：

1. **灰盒概率信号（NLL 与 Confidence，需访问内部词元分布 $p _ {\theta}$）**：提取目标离散动作词元序列的平均条件对数似然（即负 NLL），或在无真值词元时取模型自回归贪心生成词元 $\hat{a} _ k$ 的平均最大概率置信度：

$$s _ {\text{NLL}}(z; f _ {\theta}) = \frac{1}{K} \sum _ {k=1}^{K} \log p _ {\theta}\big(a _ k \mid \mathbf{o}, \mathbf{x}, a _ {<k}\big), \qquad s _ {\text{Conf}}(z; f _ {\theta}) = \frac{1}{K} \sum _ {k=1}^{K} \max _ {v} \, p _ {\theta}\big(v \mid \mathbf{o}, \mathbf{x}, \hat{a} _ {<k}\big)$$

在轨迹级评估中，对 $t = 1, \dots, T$ 的单步得分求算术平均即得聚合分数 `Agg.-NLL` 与 `Agg.-Conf`。

2. **严格黑盒动作几何误差信号（Action-$L_1$ 与 Action-MSE，仅访问输出物理动作 $\hat{\mathbf{a}}$）**：攻击者完全拿不到任何词元概率，仅向黑盒接口喂入 $(\mathbf{o}, \mathbf{x})$ 获取反归一化后的可执行连续动作向量 $\hat{\mathbf{a}} = f _ {\theta}(\mathbf{o}, \mathbf{x}) \in \mathbb{R}^{d_a}$，直接度量其与候选示范动作 $\mathbf{a}$ 的几何贴近度：

$$s _ {\text{L1}}(z; f _ {\theta}) = - \big\Vert \hat{\mathbf{a}} - \mathbf{a} \big\Vert _ {1} = - \sum _ {j=1}^{d_a} \lvert \hat{a} _ {j} - a _ {j} \rvert, \qquad s _ {\text{MSE}}(z; f _ {\theta}) = - \frac{1}{d_a} \big\Vert \hat{\mathbf{a}} - \mathbf{a} \big\Vert _ {2}^{2}$$

3. **严格黑盒无真值轨迹动力学信号（Temporal Smoothness 与 Temporal Curvature，原文核心发现）**：在更苛刻的审计场景下，攻击者手中甚至**没有候选轨迹的真实动作标签 $\mathbf{a} _ {1:T}$**，只有一段视频帧序列 $\mathbf{o} _ {1:T}$ 与任务指令 $\mathbf{x}$。攻击者逐帧查询黑盒策略得到预测动作序列 $\hat{\mathbf{a}} _ {t} = f _ {\theta}(\mathbf{o} _ t, \mathbf{x})$（$t = 1, \dots, T$），直接计算生成动作流的一阶差分（负平均速度跳变）与二阶差分（负平均离散曲率）：

$$s _ {\text{smooth}}(\tau; f _ {\theta}) = - \frac{1}{T - 1} \sum _ {t=2}^{T} \big\Vert \hat{\mathbf{a}} _ {t} - \hat{\mathbf{a}} _ {t-1} \big\Vert _ {2}$$

$$s _ {\text{curv}}(\tau; f _ {\theta}) = - \frac{1}{T - 2} \sum _ {t=3}^{T} \big\Vert \hat{\mathbf{a}} _ {t} - 2 \hat{\mathbf{a}} _ {t-1} + \hat{\mathbf{a}} _ {t-2} \big\Vert _ {2}$$

**物理机理点破**：为什么连真值动作都不看，仅算二阶差分就能抓出训练轨迹？因为 VLA 在反复记忆过的训练图像序列上，相邻帧隐状态沿着烂熟的平滑吸引域过渡，吐出的离散动作桶连续单调（二阶抖动接近零）；一旦面对从未见过的非成员轨迹帧，微小视觉分布偏移会导致策略在相邻离散量化桶边界来回横跳或频繁做微幅纠偏，这种高频微颤在二阶差分算子 $(1, -2, 1)$ 下会被瞬间放大！

### 2. 最小数值手算算例：二阶曲率算子如何将 $\pm 0.15\text{ cm}$ 量化微抖放大为成员铁证

用两条仅 $T = 4$ 步（共 $T - 2 = 2$ 个曲率窗口）的二维平面末端位移输出序列 $\hat{\mathbf{a}} _ t = [\Delta x _ t, \Delta y _ t]^{\top}$（单位：$\text{cm}$），手算走通黑盒 `Temporal Curvature` 的指纹提取能力：

1. **候选轨迹 A（训练集已见成员 $\tau _ {\text{mem}}$，匀加速平滑推进）**：黑盒策略依次输出 $\hat{\mathbf{a}} _ 1 = [1.00, 0.00]^{\top}$、$\hat{\mathbf{a}} _ 2 = [1.20, 0.10]^{\top}$、$\hat{\mathbf{a}} _ 3 = [1.40, 0.20]^{\top}$、$\hat{\mathbf{a}} _ 4 = [1.60, 0.30]^{\top}$。
   - **一阶平滑度**：相邻步位移增量恒为 $[0.20, 0.10]^{\top}$，二范数 $\sqrt{0.20^2 + 0.10^2} = \sqrt{0.05} \approx 0.2236$，故 $s _ {\text{smooth}}(\tau _ {\text{mem}}) = \mathbf{-0.2236}$；
   - **二阶离散曲率**：$t = 3$ 处 $\hat{\mathbf{a}} _ 3 - 2\hat{\mathbf{a}} _ 2 + \hat{\mathbf{a}} _ 1 = [1.40 - 2.40 + 1.00, \, 0.20 - 0.20 + 0.00]^{\top} = [0, 0]^{\top}$；$t = 4$ 处同样为 $[0, 0]^{\top}$，总曲率得分 $s _ {\text{curv}}(\tau _ {\text{mem}}) = \mathbf{0.0000}$！注意**合法的匀速与匀加速物理运动被二阶差分完全归零消除**，不会干扰判别。
2. **候选轨迹 B（未见测试集非成员 $\tau _ {\text{non}}$，宏观走向完全相同但夹杂 $\pm 0.15\text{ cm}$ 跨桶微抖）**：黑盒策略依次输出 $\hat{\mathbf{a}} _ 1 = [1.00, 0.00]^{\top}$、$\hat{\mathbf{a}} _ 2 = [1.35, -0.05]^{\top}$、$\hat{\mathbf{a}} _ 3 = [1.25, 0.25]^{\top}$、$\hat{\mathbf{a}} _ 4 = [1.60, 0.30]^{\top}$（起点与终点动作与轨迹 A 分毫不差！）。
   - 计算 $t = 3$ 二阶差分向量：$[1.25 - 2 \times 1.35 + 1.00, \, 0.25 - 2 \times (-0.05) + 0.00]^{\top} = [-0.45, \, +0.35]^{\top}$，模长 $\sqrt{(-0.45)^2 + 0.35^2} = \sqrt{0.2025 + 0.1225} = \sqrt{0.3250} \approx \mathbf{0.5701}$；
   - 计算 $t = 4$ 二阶差分向量：$[1.60 - 2 \times 1.25 + 1.35, \, 0.30 - 2 \times 0.25 + (-0.05)]^{\top} = [+0.45, \, -0.25]^{\top}$，模长 $\sqrt{0.2025 + 0.0625} = \sqrt{0.2650} \approx \mathbf{0.5148}$；
   - 得二阶曲率得分：

$$s _ {\text{curv}}(\tau _ {\text{non}}) = - \frac{0.5701 + 0.5148}{2} = \mathbf{-0.5425} \ll s _ {\text{curv}}(\tau _ {\text{mem}}) = \mathbf{0.0000}$$

仅仅 $\pm 0.15\text{ cm}$ 的肉眼难辨动作抖动，经过二阶差分算子系数 $(1, -2, 1)$ 叠加放大了 $3\text{–}4$ 倍，并在 $T = 100$ 步完整轨迹求均值后将方差进一步压缩 $10$ 倍——这直接解释了为什么无需真值动作的纯黑盒 `Temporal Curvature` 能在 OpenVLA 上刷出 **$0.9993$ 的近乎满分 AUC**！

---

## 关键实验与消融

实验在主流多任务基准 [LIBERO](/papers/libero/) 的全部四大子集（`LIBERO-Spatial`、`LIBERO-Object`、`LIBERO-Goal`、`LIBERO-Long`）上展开，覆盖自回归 256 桶离散词元代表作 [OpenVLA](/papers/openvla/)（7B）、频域 BPE 分词代表作 [$\pi_0\text{-FAST}$](/papers/pi0-fast/)（以及附录中的 [$\pi_{0.5}$](/papers/pi05/)）。除常规 ROC **AUC** 外，重点考察严苛隐私审计必看的**极低误报率下真阳性率（TPR @ 0.1% / 1% FPR）**。

### 1. 单步级（Sample-Level）与轨迹级（Trajectory-Level）成员推断攻击全景结果

| 推断粒度 | 攻击信号名称 | 访问权限要求 | [OpenVLA](/papers/openvla/) 四集平均 AUC | OpenVLA 低误报 TPR | [$\pi_0\text{-FAST}$](/papers/pi0-fast/) 四集平均 AUC | $\pi_0\text{-FAST}$ 低误报 TPR |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Sample-Level** | `NLL`（词元对数似然） | 灰盒 (Logits) | $0.8086$（Object 达 $0.8906$） | — | **$0.9998$** | **$0.9543$ (@0.1% FPR)** |
| **Sample-Level** | `Action-L1`（动作一范数） | **纯黑盒 (仅动作)** | **$0.9233$** | **$0.7018$ (@1% FPR)** | **$0.9731$** | 高检出率 |
| **Sample-Level** | `Action-MSE`（动作均方） | **纯黑盒 (仅动作)** | **$0.9220$** | **$0.7111$ (@1% FPR)** | **$0.9604$** | 高检出率 |
| **Trajectory-Level** | `Agg.-NLL`（轨迹聚合似然） | 灰盒 (Logits) | **$0.9999$** | 接近 $1.00$ | **$1.0000$** | **$1.0000$ (全集满分)** |
| **Trajectory-Level** | `Agg.-Conf`（轨迹聚合置信度） | 灰盒 (无真值动作) | **$1.0000$** | 接近 $1.00$ | — | — |
| **Trajectory-Level** | `Temporal Smoothness` | **纯黑盒 (无真值动作!)** | **$0.9989$** | 极高检出率 | — | — |
| **Trajectory-Level** | `Temporal Curvature` | **纯黑盒 (无真值动作!)** | **$0.9993$** | 极高检出率 | — | — |

### 2. 动作离散化桶数（Action Bins）消融揭示的深层规律

作者在 OpenVLA 上将连续动作每维离散化桶数 $B$ 从 **$64$ 逐步加密至 $512$**，观察灰盒与黑盒信号的变化：
- **灰盒 `NLL` 随桶加密明显回落（$\text{AUC}: 0.9133 \to 0.7608$）**：桶切得越细，相邻几个桶在物理上几乎等价，模型概率质量被分散到目标桶邻域的几个相邻 Token 上，导致单桶精确匹配的 `NLL` 被稀释（这也是为什么单步 OpenVLA 的黑盒 `Action-L1` $0.9233$ 反而显著高于它自己的灰盒 `NLL` $0.8086$！）；
- **纯黑盒 `Action-L1 / Action-MSE` 稳如磐石（始终保持在 $0.9017\text{–}0.9290$）**：无论底层分词器切成 64 桶还是 512 桶，反归一化回连续欧氏空间后，模型对已见状态动作坐标的几何记忆程度根本没有减轻——**改分词器粒度救不了物理动作空间的隐私泄漏**。

---

## 失效边界与工程代价

1. **防御侧的“隐私保护 $\leftrightarrow$ 物理控制精度”死锁悖论**：论文附录探讨了向输出动作注入高斯白噪声（Gaussian Action Noise）、粗粒度动作舍入（Action Rounding）、随机温度采样（Stochastic Decoding）或输入图像抖动等缓解手段。与聊天机器人改几个近义词无伤大雅不同，在精密插孔或易碎品夹持中，人为给末端动作加几毫米随机噪声会直接导致抓取滑脱或机械碰撞，形成严峻的隐私-控制可用性折中。
2. **仿真同分布切分与真实世界跨机位查询条件的落差**：LIBERO 评测中的成员与非成员共享完全一致的仿真相机内外参与光照渲染管线。在真实物理世界里，若外部审计者无法复刻原训练采集时的精确相机位姿与现场光照，视角偏移带来的系统性动作偏差会削弱 `Action-L1` 信号（但仅依赖输出序列自身平滑性的 `Temporal Curvature` 依然构成严峻威胁）。
3. **小规模下游微调与超大规模单轮预训练的脆弱度差异**：近乎 $1.000$ 的极端轨迹级 AUC 主要发生在类似 LIBERO 子集这种“数据量中等偏小、反复微调多 Epoch”的标准下游部署范式上；对于在百万级轨迹（如全量 OXE）上仅跑 1–2 个 Epoch 的基础预训练检查点，单条轨迹的记忆强度会显著低于下游精调模型。
4. **当前工作定位于风险揭露与基准审计，尚未给出具身可证明差分隐私（DP）训练方案**：如何在不压垮 7B VLA 闭环操作成功率的前提下引入轨迹级差分隐私梯度裁剪（Trajectory-Level DP-SGD），仍待后续突破。

---

## 技术谱系与导读关联

- **教程主线锚点**：补充了 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（离散动作桶与 FAST 频域分词器在隐私侧的意外副作用）、[Ch17: Sim-to-Real 与商业部署风险](../guide/ch17-sim-to-real.md) 以及 [Ch21: 具身数据集全景](../guide/ch21-datasets.md)（[LIBERO](/papers/libero/) 四大任务集的数据划分与专有数据授权审计）。
- **具身安全与治理技术闭环坐标**：
  - **被审计的三大主流基座**：直接对站内 [OpenVLA](/papers/openvla/)、[$\pi_0\text{-FAST}$](/papers/pi0-fast/) 与 [$\pi_{0.5}$](/papers/pi05/) 进行了开箱隐私压力测试；
  - **“攻击审计 + 定向遗忘”前后衔接**：当本文的轨迹级 MIA 检出线上模型死记硬背了某批受隐私撤回保护的家庭或产线轨迹时，紧接着就需要调用 [VLA-Forget](/papers/vla-forget/) 执行跨模态分层机器遗忘，并用本文的黑盒 `Action-L1` 与 `Temporal Curvature` 作为遗忘是否彻底的外部验收探针；
  - **宏观具身安全全景**：与 [SafeEmbodAI](/papers/safeembodai/)、[具身智能信息物理安全综述](/papers/embodied-ai-security-cps-survey/) 共同拼齐“对抗攻击防护 + 训练后机器遗忘 + 训练数据隐私泄漏审计”三大支柱。

---

## 原文信息

```bibtex
@article{peng2026membershipvla,
  title   = {Membership Inference Attacks on Vision-Language-Action Models},
  author  = {Peng, Yuefeng and Li, Mingzhe and Xia, Kejing and Zhang, Renhao and Houmansadr, Amir},
  journal = {arXiv preprint arXiv:2605.07088},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.07088}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2605.07088](https://arxiv.org/abs/2605.07088)
- **PDF 链接**：[https://arxiv.org/pdf/2605.07088](https://arxiv.org/pdf/2605.07088)
