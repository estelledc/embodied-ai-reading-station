# Ch11: 端到端 VLA (I)——RT-1 / RT-2，把动作变成 token

> Part 3: 核心主线精读
> 前置章节：[Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue](ch10-planning.md)
> 后续章节：[Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](ch12-openvla-vlas-mla.md)

---

[Ch10](ch10-planning.md) 揭示了分层模块化方案的根本瓶颈：自然语言字符串与三维包围盒质心带宽太窄，既传不过去毫米级接触几何，也无法跨越预定义技能库的边界。

要让模型直接根据像素细节调整机械臂姿态，最彻底的做法是**把连续的机器人控制量离散化为词元（Action Tokenization）**，把整个闭环控制问题改写成与大语言模型完全同构的序列预测问题：输入图像与指令 token，自回归输出动作 token。Google Robotics / Google DeepMind 先后推出的 **RT-1**（Brohan et al., RSS 2023）与 **RT-2**（Brohan et al., CoRL 2023）完成了这一跃迁：前者跑通了“35M 紧凑视觉-语言-动作 Transformer + 13 万条真机轨迹”的实时控制闭环；后者首次把互联网预训练的 55B 视觉语言大模型（VLM）直接微调为端到端控制器，正式确立了 **VLA（Vision-Language-Action）** 这一研究范式。

---

## 1. 动作离散化分桶（256 Bins）：步长分辨率与量化误差计算

Transformer 解码器的标准输出头是在有限词表上做 Softmax 分类并用交叉熵训练，而机器人的末端位移或旋转角是连续实数。RT-1 与 RT-2 共同采用的核心桥梁是 **256 桶均匀量化（256-Bin Uniform Discretization）**。

### 1.1 动作空间定义（核对自 RT-1 Section 4 与 RT-2 Section 3.2）

两代模型均运行在 Everyday Robots 7 自由度单臂移动机器人上，控制量定义在**末端执行器笛卡尔空间（End-Effector Space）**而非底层关节力矩空间：
- **RT-1（11 维动作向量）**：
  - 手臂 7 维：末端三维位置增量 $(\Delta x, \Delta y, \Delta z)$、三维欧拉角旋转增量 $(\Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw})$、夹爪开合度 $g$；
  - 移动底盘 3 维：平面位移与偏航增量 $(\Delta x_{\text{base}}, \Delta y_{\text{base}}, \Delta \psi_{\text{base}})$；
  - 离散模式切换 1 维（3 个模式：控制手臂 / 控制底盘 / 终止当前回合 `terminate`）。
- **RT-2（固定移动底盘的桌面操作，精简为 8 维动作向量）**：
  按固定顺序排列为 1 个离散终止位 + 6 维末端位姿增量 + 1 维夹爪伸展度：
  $$\mathbf{a} _ t = \big[\text{terminate}, \Delta x, \Delta y, \Delta z, \Delta r_x, \Delta r_y, \Delta r_z, g\big]$$

### 1.2 均匀量化映射、步长分辨率与最坏量化误差

设某一连续动作维度 $a \in [a_{\min}, a_{\max}]$ 先被线性归一化到标准区间 $\tilde{a} \in [-1, 1]$：

$$\tilde{a} = 2 \cdot \frac{\text{clip}(a, a_{\min}, a_{\max}) - a_{\min}}{a_{\max} - a_{\min}} - 1 \in [-1, 1]$$

将该区间划分为 $B = 256$ 个离散编码等级 $b \in \lbrace 0, 1, \dots, 255 \rbrace$：

1. **前向量化（连续值 $\to$ 整数 token $b$）**：
   $$b = \text{round}\left(\frac{\tilde{a} - (-1)}{1 - (-1)} \cdot (B - 1)\right) = \text{round}\left(\frac{\tilde{a} + 1}{2} \cdot 255\right) \in \lbrace 0, 1, \dots, 255 \rbrace$$

2. **逆向反量化（预测出的 token $\hat{b} \to$ 下发给底层控制器的连续动作 $\hat{a}$）**：
   $$\hat{\tilde{a}} = -1 + \frac{2}{255}\hat{b}, \qquad \hat{a} = a_{\min} + \frac{\hat{\tilde{a}} + 1}{2}(a_{\max} - a_{\min}) = a_{\min} + \frac{\hat{b}}{255}(a_{\max} - a_{\min})$$

3. **步长分辨率（Step Resolution）与量化误差上界**：
   - 在归一化空间 $[-1, 1]$ 上，相邻两个 bin 之间的**步长分辨率**为：
     $$\Delta_{\text{norm}} = \frac{1 - (-1)}{256 - 1} = \frac{2}{255} \approx 0.007843$$
   - 任意落入区间内的真实动作 $\tilde{a}$ 与最近格点 $\hat{\tilde{a}}$ 之间的**最大绝对量化误差**为半个步长：
     $$|\epsilon_{\text{norm}}| = |\tilde{a} - \hat{\tilde{a}}| \le \frac{\Delta_{\text{norm}}}{2} = \frac{1}{255} \approx 0.003922$$
   - 假设动作误差在单桶内均匀分布 $[-\Delta/2, +\Delta/2]$，则物理空间中的**均方根（RMS）量化噪声**为：
     $$\sigma_{q} = \frac{\Delta_{\text{phys}}}{\sqrt{12}}, \qquad \Delta_{\text{phys}} = \frac{a_{\max} - a_{\min}}{255}$$

#### 最小物理算例：抓取易拉罐 vs 精密插孔

设单步（$3\text{ Hz}$ 周期）末端单轴最大允许位移范围为 $[a_{\min}, a_{\max}] = [-0.10\text{ m}, +0.10\text{ m}]$（总跨度 $0.20\text{ m} = 200\text{ mm}$），单步最大旋转角范围为 $[-30^{\circ}, +30^{\circ}]$（总跨度 $60^{\circ}$）：
- **位移步长分辨率**：$\Delta_x = \frac{200\text{ mm}}{255} \approx \mathbf{0.784\text{ mm}}$，单步最坏舍入误差 $\pm \mathbf{0.392\text{ mm}}$（若全局绝对工作空间跨度为 $0.50\text{ m}$，则步长放大至 $500 / 255 \approx \mathbf{1.96\text{ mm}}$，最坏误差 $\pm \mathbf{0.98\text{ mm}}$）；
- **角度步长分辨率**：$\Delta_\theta = \frac{60^{\circ}}{255} \approx \mathbf{0.235^{\circ}}$，最坏角度误差 $\pm \mathbf{0.118^{\circ}}$；
- **具体数值走一遍**：若人类示教在某帧推了 $\Delta x = +0.032\text{ m}$，则 $\tilde{a} = 0.032 / 0.10 = +0.32$，映射索引为 $\frac{0.32 + 1}{2} \times 255 = 168.3 \xrightarrow{\text{round}} b = \mathbf{168}$；推理时若网络输出 token `168`，反量化得 $\hat{a} = -0.10 + \frac{168}{255}\times 0.20 \approx \mathbf{+0.03176\text{ m}}$，物理量化偏差仅 $0.24\text{ mm}$。

**工程含义**：
1. 为什么在 RT-1 中用 256 类交叉熵比直接做单输出 MSE 回归更好？因为面对“左绕或右绕障碍物”的多峰示教时，256 维 Softmax 可以同时在 `bin 80` 和 `bin 175` 上长出双峰概率，而单高斯 MSE 回归只能输出两者均值 `bin 128` 直撞障碍物（详见 [Ch13](ch13-diffusion-policy.md) 严谨证明）；
2. 但 $0.8\text{--}2.0\text{ mm}$ 的硬网格刻度也划定了它的物理精度边界：抓直径 $66\text{ mm}$ 的可乐罐绰绰有余，做配合公差 $< 0.2\text{ mm}$ 的轴孔装配（Peg-in-Hole）或 Type-C 接口盲插时，半桶量化抖动就会造成卡死。此外要注意：若训练集里混入极少数异常大幅度动作撑大了 $[a_{\min}, a_{\max}]$，整根尺子的有效分辨率会被严重稀释——这也是 [Ch12](ch12-openvla-vlas-mla.md) OpenVLA 改用 **1%–99% 分位数截断**的原因。

---

## 2. RT-1：FiLM 早期语言调制与 TokenLearner 空间压缩

RT-1 的设计目标是：**不依赖云端巨型算力，用一个仅 35M 参数的高容量模型吸收 13 万条真机多任务轨迹，并在机器人上跑出 $3\text{ Hz}$ 实时闭环**（以下参数与结构核对自 `papers/rt-1/paper.md` Section 4–5.1 及 Figure 3）。

```text
历史 6 帧图像 X_{t-5:t}: [6, 3, 300, 300]         自然语言指令 l ("Pick apple from top drawer")
             │                                                  │
             │                                                  ▼ 冻结 Universal Sentence Encoder (USE)
             │                                             e_l: [512]
             ▼                                                  │
┌────────────────────────────────────┐                          │ 零初始化线性层生成 γ_c, β_c
│ ImageNet 预训练 EfficientNet-B3     │◄─────────────────────────┘ (插入全部 26 个 MBConv 块做 FiLM 调制)
│ (含 FiLM 层共 16M 参数)             │
└─────────────────┬──────────────────┘
                  │ 每帧末层特征图 [9, 9, 512] 展平为 81 个视觉-语言 token
                  ▼
       V_{t-5:t}: [6, 81, 512]  (若直接进 Transformer 需算 486² = 236,196 对注意力)
                  │
                  ▼ 逐帧独立过 TokenLearner (空间注意力软选择: 81 → 8)
       Z_{t-5:t}: [6, 8, 512] ──► 展平时序并加位置编码: [48, 512] (注意力对数降至 48² = 2,304，省 102.5×!)
                  │
                  ▼
┌────────────────────────────────────┐
│ 8 层 Decoder-only Transformer (19M) │
└─────────────────┬──────────────────┘
                  ▼
      11 个动作维度 × 256 Bins 分类 Logits: [11, 256] ──► 反量化下发电机 (3 Hz 闭环)
```

### 2.1 恒等初始化 FiLM 条件调制（Identity-Initialized FiLM）

如果把图像编码完之后才和语言特征拼接（晚期融合），卷积主干在提取 $9 \times 9$ 特征图时并不知道当前指令到底要抓桌上的“苹果”还是“蓝色薯片袋”，极易在池化降维时把小目标物体的特征抹掉。

RT-1 采用 **FiLM（Feature-wise Linear Modulation，Perez et al., 2018）** 把语言条件提前注入到 EfficientNet-B3 内部的全部 **26 个 MBConv 卷积块**中。设冻结的 Universal Sentence Encoder 将指令 $l$ 编码为 $\mathbf{e} _ l \in \mathbb{R}^{512}$，对第 $m$ 个卷积块输出的特征图 $\mathbf{F}^{(m)} \in \mathbb{R}^{H_m \times W_m \times C_m}$，标准 FiLM 对每个通道 $c \in \lbrace 1, \dots, C_m \rbrace$ 施加逐通道仿射缩放与平移：

$$\text{FiLM}\left(\mathbf{F} _ {:,:,c}^{(m)}\right) = \gamma_{c}(\mathbf{e} _ l) \odot \mathbf{F} _ {:,:,c}^{(m)} + \beta_{c}(\mathbf{e} _ l)$$

**关键工程细节（原文 Section 5.1）**：如果直接在已预训练好的 ImageNet EfficientNet 内部插入随机初始化的 $\gamma_c, \beta_c$，第一步前向传播就会把预训练中间激活彻底打乱。为此，RT-1 采用**零初始化残差参数化**：

$$\text{FiLM}\left(\mathbf{F}^{(m)}\right) = \big(\mathbf{1} + f_{c}^{(m)}(\mathbf{e} _ l)\big) \odot \mathbf{F}^{(m)} + h_{c}^{(m)}(\mathbf{e} _ l)$$

并将两个全连接映射头 $f_c^{(m)}, h_c^{(m)}$ 的权重与偏置**全部初始化为 $0$**。这样在训练第 $0$ 步时，$f_c^{(m)}(\mathbf{e} _ l) = \mathbf{0}$ 且 $h_c^{(m)}(\mathbf{e} _ l) = \mathbf{0}$，恒有 $\text{FiLM}(\mathbf{F}^{(m)}) = \mathbf{F}^{(m)}$，无损继承 ImageNet 视觉表征，随后再在机器人示教梯度驱动下平滑长出“按语言筛选目标通道”的滤镜能力。末层输出尺寸为 $9 \times 9 \times 512$，展平空间维即得单帧 $N_v = 81$ 个 $512$ 维视觉-语言融合 token。

### 2.2 TokenLearner 空间软池化压缩

RT-1 输入包含最近 $T_o = 6$ 帧历史图像（用于推断速度和遮挡前后状态）。若每帧保留 81 个 token，序列总长 $486$，难以满足车载/机载实时延迟预算。

**TokenLearner**（Ryoo et al., 2021）在每一帧的 81 个空间 token $\mathbf{V} _ t \in \mathbb{R}^{81 \times 512}$ 上并行运行 $K = 8$ 个空间注意力打分分支 $\psi_k$（小卷积/MLP + 空间维 Softmax），把 81 个网格点软加权汇聚成 **8 个紧凑 token** $\mathbf{Z} _ t = [\mathbf{z} _ {t,1}, \dots, \mathbf{z} _ {t,8}]^{\top} \in \mathbb{R}^{8 \times 512}$：

$$\boldsymbol{\alpha} _ {k} = \text{softmax}\big(\psi_{k}(\mathbf{V} _ {t})\big) \in \Delta^{80}, \qquad \mathbf{z} _ {t,k} = \sum_{p=1}^{81} \alpha_{k,p} \mathbf{v} _ {t,p} \qquad (k = 1, \dots, 8)$$

6 帧拼接后仅剩 $6 \times 8 = 48$ 个 token 送入 8 层 Decoder-only Transformer（19M 参数），用标准行为克隆负对数似然 $\mathcal{L} _ {\text{RT-1}} = -\sum_{d=1}^{11} \log p_{\theta}(b_d^{\ast } \mid \mathbf{Z} _ {t-5:t})$ 端到端训练全部 35M 可训参数。

### 2.3 RT-1 原论文实验结论与边界

依托 13 台机器人在 17 个月内采集的 **130,000 条真实轨迹（覆盖 700+ 条指令）**，RT-1 原文汇报：
- **已见指令成功率 97%**；**未见新指令组合 76%**（领先次优基线 BC-Z / Gato 达 $+25\%$）；**强干扰物鲁棒性 83%**（领先 $+36\%$）；**跨背景厨房泛化 59%**（领先 $+18\%$）；嵌入 SayCan 框架后可执行多达 50 步的超长程任务（67%）。
- **数据缩放铁律（原文 Section 6.4）**：固定总轨迹条数不变，砍掉任务种类比砍掉单任务重复次数掉点严重得多——**任务与场景多样性优先于单任务样本堆砌**。

但 RT-1 的天花板同样一目了然：它的语言理解仅靠冻结的轻量 USE，视觉主干仅见过 ImageNet-1K 与实验室厨房。一旦指令里出现训练集中从未采集过的开放世界实体或常识逻辑（例如“把可乐移到印着泰勒·斯威夫特的照片旁”或“拿一个能临时当锤子使的硬物”），35M 的封闭模型成功率立刻归零。

---

## 3. RT-2：复用 VLM 词表输出动作与协同微调（Co-Fine-Tuning）

2023 年 7 月，**RT-2**（*Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*，Brohan et al., CoRL 2023）彻底打通了互联网图文预训练与底层机器人控制：既然 VLM（如 **PaLI-X 55B** 与 **PaLM-E 12B**）本质上是“吃进图像和问题文本、自回归吐出答案词元”的序列生成器，**只要把 RT-1 的 8 个离散动作整数直接映射为 VLM 现有词表里的文本 token，不改一行模型结构，一个现成的 55B VLM 就能直接变成机器人控制器**（核对自 `papers/rt-2/paper.md` Section 3.1–3.3）。

### 3.1 零结构侵入的词表复用方案（Symbol Tuning）

RT-2 把每帧机器人控制样本直接包装成标准 VQA 问答对：
- **输入图像**：当前机器人相机画面 $I_t$；
- **输入提示词**：`"Q: what action should the robot take to [task instruction]? A:"`；
- **监督目标字符串**：8 个由空格分隔的动作桶标记：
  `"terminate Δpos_x Δpos_y Δpos_z Δrot_x Δrot_y Δrot_z gripper_extension"`（如 `"1 128 91 241 5 101 127 1"`）。

由于不同基座 VLM 的分词器（Tokenizer）处理数字的方式不同，RT-2 给出了两种后来被整个开源界沿用的绑定策略（原文 Section 3.2）：
1. **直接复用整数词元（RT-2-PaLI-X，基于 ViT-22B + UL2-32B = 55B）**：PaLI-X 的词表为 `0` 到 `1000` 的每个整数都分配了独立的单一 token，因此动作桶 $0\dots 255$ 直接映射为对应的整数词元；
2. **覆写词表尾部最罕见词元（RT-2-PaLM-E，基于 ViT-4B + PaLM-8B = 12B）**：多数 BPE/SentencePiece 分词器会把三位数（如 `241`）拆成多个子词碎片，导致不同动作步长对应的 token 长度参差不齐。RT-2 直接挑出原词表中**出现频率最低的 256 个生僻 token**，强行将其语义重定义为动作桶 `bin_0 .. bin_255`（即符号微调 Symbol Tuning；下一章的 OpenVLA 与 VLAS 原封不动继承了这一招）。

**解码时的合法词表掩码（Output Constraint）**：在真机推理阶段，当输入是机器人动作指令时，解码器在 Softmax 前把除这 256 个动作 token 以外的所有自然语言词元 logit 置为 $-\infty$，确保每步百分百解码出 8 个合法动作整数，杜绝模型临场“闲聊”导致控制器解析崩溃；而在输入普通图文问答或开启思维链（Chain-of-Thought）模式时，则放开全词表，允许模型先输出 `"Plan: pick rock as improvised hammer. Action: 1 134 ..."` 再接动作串。

### 3.2 协同微调（Co-Fine-Tuning）：防止互联网常识灾难性遗忘

如果直接拿 RT-1 的 13 万条厨房轨迹对 55B VLM 做常规微调（Robot-Only Fine-Tuning），由于厨房场景单一、目标全是数字串，模型的视觉-语言表征会迅速退化（灾难性遗忘）。

RT-2 的核心训练配方是 **Co-Fine-Tuning**：在每一个训练批次中，按调高后的机器人采样权重**混合打包原始互联网图文数据 $\mathcal{D} _ {\text{web}}$（VQA、图像描述等）与机器人轨迹数据 $\mathcal{D} _ {\text{robot}}$**，优化统一的自回归交叉熵目标：

$$\mathcal{L} _ {\text{RT-2}}(\theta) = \mathbb{E} _ {(I, q, w) \sim \mathcal{D} _ {\text{web}}}\left[-\sum_{m=1}^{M} \log p_{\theta}(w_m \mid I, q, w_{< m})\right] + \lambda \mathbb{E} _ {(I_t, l, b_{1:8}) \sim \mathcal{D} _ {\text{robot}}}\left[-\sum_{d=1}^{8} \log p_{\theta}(b_d \mid I_t, l, b_{< d})\right]$$

### 3.3 原论文实验增益（超过 6,000 次真机评测）

核对 `papers/rt-2/paper.md` Section 4 实验结果：
1. **未见物体 / 未见背景 / 未见环境三大泛化轴**：RT-2（55B）综合成功率达到 **62%**，相比同数据集训练的 RT-1（**32%**）近乎翻倍（$+30$ 个百分点）；
2. **协同微调消融**：在未见物体泛化评测中，55B 模型**不加载预训练权重从零训仅 9%**，**只用机器人数据单调（Fine-Tuning）为 51%**，**协同微调（Co-Fine-Tuning）升至 62%**（$+11$ 个百分点），证明保留互联网联合分布对开放世界泛化不可或缺；
3. **跨模态知识涌现（Emergent Capabilities）**：在符号理解（“把物体移到数字 2 旁边”）、名人/图标识别（“递给泰勒·斯威夫特”）与功能推理（“给疲惫的人挑一罐饮料 → 选功能饮料”）基准上，RT-2-PaLI-X-55B 达到约 **60%** 成功率，是 RT-1 与 VC-1 等视觉预训练基线的 **$3\times$ 以上**。

---

## 4. 失效边界与推理频率死结：1–3 Hz 自回归 vs 高频灵巧控制

RT-2 证明了语义理解可以无缝迁移到动作选择，但它也把“拿巨型自回归语言模型当底层控制器”的**物理代价与能力边界**暴露得一清二楚：

### 4.1 串行自回归解码的延迟账本（为什么卡在 1–3 Hz？）

机器人闭环控制系统通常分三级频率需求：
- **准静态桌面抓取放置（Quasi-static Pick-and-Place）**：物体静止在台面上，$3\text{--}5\text{ Hz}$（周期 $200\text{--}333\text{ ms}$）勉强可用；
- **动态视觉伺服与双臂协同（叠衣服、倒水、移动追踪）**：需要 **$15\text{--}50\text{ Hz}$**（周期 $20\text{--}67\text{ ms}$）；
- **接触力/阻抗控制环（擦拭、插拔、防滑脱力矩调节）**：需要 **$200\text{--}1000\text{ Hz}$**（周期 $1\text{--}5\text{ ms}$）。

再算 RT-2-PaLI-X-55B 生成**单步**动作的时间账：
1. **显存与部署形态锁死在云端**：55B 参数仅 BF16 权重就占 $55 \times 2 = \mathbf{110\text{ GB}}$ 显存（远超机载 Jetson AGX Orin 的 32/64 GB 物理上限）。RT-2 原文 Section 3.3 坦承必须把图像经局域网/云端发往**多卡 TPU 集群服务**做远程推理，单次往返图像压缩与网络传输即耗去数十毫秒；
2. **8 步串行自回归访存瓶颈**：即便视觉 ViT-22B 编码与提示词 Prefill 只做一次，解码器输出 8 个动作 token 仍必须**串行执行 8 次自回归前向传播**（生成 $\Delta y$ 必须等 $\Delta x$ 采样落定）。每次 Decode 步都要把数百亿语言参数从高带宽显存（HBM）搬运一遍，叠加之下使 55B 模型闭环频率掉到仅有 **$1\text{--}3\text{ Hz}$**（周期 $333\text{ ms}\text{--}1\text{ s}$；砍小 11 倍的 5B 变体也仅能跑到 **$\sim 5\text{ Hz}$**，且涌现推理掉点明显）；
3. **开启思维链（CoT）后更慢**：若让模型在输出 8 个动作 token 前先自回归吐出 25 个英文推理 token，总生成步数从 8 步暴增至 33 步，单次动作卡顿超过 $1.5\text{--}3\text{ s}$，机械臂只能“停顿三秒想一想、再往前挪两厘米”。

### 4.2 “语义泛化了，但物理技能没泛化”

RT-2 原文 Section 1 与 Section 5 明确指出一条极易被夸大宣传掩盖的边界：**RT-2 的物理运动技能严格局限于机器人微调数据集 $\mathcal{D} _ {\text{robot}}$ 所覆盖的动作分布之内**。VLM 预训练赋予它的是“认出石头能当锤子、认出哪个图标代表回收桶”的**视觉-语义映射能力**，然后调用机器人数据里早已练熟的 `pick / move / place` 运动轨迹去抓取它；如果你让 RT-2“拿石头把钉子砸进木板”或“用筷子夹起花生”，只要机器人示教库里没有对应的动力学轨迹，55B 模型的成功率依然是 **$0\%$**。

此外，RT-2 **权重闭源、数据闭源、依赖昂贵云端 TPU 且只接单一 RGB+文本模态**，让整个学术界无法在其上直接迭代。如何用单张消费级显卡可跑的 **7B 开源架构**击败 55B 的 RT-2-X？如何砍掉串行自回归把吞吐量提速 26 倍？又如何把**原始语音声纹、三维点云和指尖触觉**无缝融进 VLA？这正是下一章 **OpenVLA、VLAS 与 MLA** 的攻坚主线。

---

> 前置章节：[Ch10: 高层规划——SayCan / Code-as-Policies / Inner Monologue](ch10-planning.md)
> 后续章节：[Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](ch12-openvla-vlas-mla.md)
> [返回目录](README.md)

<!-- papers: rt-1, rt-2, openvla, llava, clip, siglip, palm-e -->
