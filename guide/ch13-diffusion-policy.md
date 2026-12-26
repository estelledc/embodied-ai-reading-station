# Ch13: 扩散策略——Diffusion Policy / 3D-DP / π0，像擦噪声一样擦出动作

> Part 3: 核心主线精读
> 前置章节：[Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](ch12-openvla-vlas-mla.md)
> 后续章节：[Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI，你做给它看](ch14-imitation-learning.md)

---

在 [Ch11](ch11-rt1-rt2.md) 与 [Ch12](ch12-openvla-vlas-mla.md) 中，主流自回归 VLA 把连续动作强行切成 256 个离散桶（Bins），用分类交叉熵逐维预测词元。那条路虽然能直接白嫖 LLM 词表，但受制于量化刻度上限与串行解码延迟；反过来，如果我们直接用神经网络输出连续实数动作并用**均方误差（MSE）**回归，又会在真实人类示教面前撞上更致命的“多峰均值坍缩”。

2023—2024 年，以 **Diffusion Policy**（Chi et al., RSS 2023）、**3D Diffusion Policy (DP3)**（Ze et al., RSS 2024）和 **$\pi_0$**（Black et al., Physical Intelligence 2024）为代表的生成式连续控制路线彻底解决了这一矛盾：它们不把策略建模成确定性点估计函数 $a = f_{\theta}(o)$，而是建模成条件概率分布 $p(\mathbf{A} _ t \mid \mathbf{O} _ t)$ 的**去噪梯度场（Score Function）或最优传输速度场（Flow Velocity Field）**，从高斯白噪声中迭代演化出整段平滑的连续动作轨迹。

---

## 1. 为什么多峰动作分布用 MSE 回归会撞向障碍物正中间？

在真实机器人示教数据集中，**同一个视觉观测 $o_t$ 往往对应多条截然不同但同样正确的动作分支（Multimodality）**：
- 机械臂前方放着一个圆柱形水杯障碍物，人类遥操作员在 50 次示范里有 25 次从左侧绕行，另外 25 次从右侧绕行；
- Push-T 推积木任务中，既可以先推 T 字横梁左端旋转对齐，也可以先顶住竖杆底部平移到位。

如果用确定性神经网络 $\hat{\mathbf{a}} = f_{\theta}(o_t)$ 配合标准 **MSE（L2）回归损失**训练行为克隆策略，优化目标在给定观测 $o_t$ 下的条件风险为：

$$\mathcal{R} _ {\text{MSE}}(\hat{\mathbf{a}} \mid o_t) = \mathbb{E} _ {\mathbf{a} \sim p(\mathbf{a} \mid o_t)}\Big[\Vert \mathbf{a} - \hat{\mathbf{a}}\Vert _ {2}^{2}\Big]$$

对预测动作 $\hat{\mathbf{a}}$ 求偏导并令梯度为零：

$$\nabla_{\hat{\mathbf{a}}} \mathbb{E}\Big[\Vert \mathbf{a} - \hat{\mathbf{a}}\Vert _ {2}^{2} \Big| o_t\Big] = -2 \mathbb{E}\big[\mathbf{a} - \hat{\mathbf{a}} \big| o_t\big] = \mathbf{0} \implies \hat{\mathbf{a}}^{\ast }(o_t) = \mathbb{E}\big[\mathbf{a} \mid o_t\big] = \int \mathbf{a} p(\mathbf{a} \mid o_t) \mathrm{d}\mathbf{a}$$

**微积分直接判了 MSE 回归的死刑**：只要网络容量足够且训练充分收敛，MSE 损失的全局唯一最优解 $\hat{\mathbf{a}}^{\ast }(o_t)$ **必然是条件分布 $p(\mathbf{a} \mid o_t)$ 的算术期望（均值）**！

### 最小几何算例：绕障均值的“撞墙死路”

设机械臂末端在水平面 $(x, y)$ 上位于原点 $(0, 0)$，正前方 $(0, 1.0)\text{ m}$ 处立着一根半径 $0.3\text{ m}$ 的刚性柱子，目标点在柱子后方 $(0, 2.0)\text{ m}$。专家示教数据在起点 $o_0$ 处等概率给出两条安全的单步位移向量：
- 左绕分支（概率 $0.5$）：$\mathbf{a} _ {\text{L}} = (-0.6, +1.0)\text{ m}$；
- 右绕分支（概率 $0.5$）：$\mathbf{a} _ {\text{R}} = (+0.6, +1.0)\text{ m}$。

此时真实专家分布 $p(\mathbf{a} \mid o_0) = 0.5 \delta(\mathbf{a} - \mathbf{a} _ {\text{L}}) + 0.5 \delta(\mathbf{a} - \mathbf{a} _ {\text{R}})$ 在中间禁区 $(-0.3, +0.3) \times \lbrace 1.0 \rbrace$ 上的概率密度**严格为零**。但代入 MSE 最优解公式：

$$\hat{\mathbf{a}} _ {\text{MSE}}^{\ast }(o_0) = 0.5 \times (-0.6, +1.0) + 0.5 \times (+0.6, +1.0) = \mathbf{(0.0, +1.0)\text{ m}}$$

网络不偏不倚，**笔直撞向障碍物正中心 $(0, 1.0)$**！（注：哪怕把 MSE 换成 L1 损失 $\mathbb{E}\Vert \mathbf{a}-\hat{\mathbf{a}}\Vert _ 1$，最优解也只是从条件均值变成条件中位数，在对称双峰分布下同样落在 $[-0.6, +0.6]$ 中间的禁区线段上。）

```text
           目标点 (0, 2.0)
                 ▲
        左绕     │     右绕
      (-0.6,1.0) │   (+0.6,1.0)
         ╭───────┼───────╮
        ╱   [障碍物柱]    ╲
       │    中心(0,1.0)    │  ◄── MSE 最优解 â* = 0.5·a_L + 0.5·a_R = (0, 1.0) 直撞障碍物!
        ╲                 ╱
         ╰───────┬───────╯
             起点 (0, 0)
```

在 Diffusion Policy 之前，研究者试过三类补救方案，各有硬伤：
1. **高斯混合网络（MDN / LSTM-GMM）**：显式输出 $M$ 个高斯分量的均值与权重，但 $M$ 必须人工盲猜，且在 $T_p \times D_a \approx 100$ 维的连续动作块空间里协方差矩阵极易退化奇异；
2. **离散分桶（BeT / RT-1 的 k-means 或 256-bin）**：高维动作空间无法做联合网格划分（$256^{7} \approx 7.2 \times 10^{16}$ 桶指数爆炸），只能退而求其次按维度独立分类或粗聚类，损失精细平滑性；
3. **隐式能量模型（IBC，Florence et al., CoRL 2021）**：学习标量能量 $E_{\theta}(o, \mathbf{a})$ 并在推理时用单尺度 Langevin 动力学采样 $\arg\min_{\mathbf{a}} E_{\theta}(o, \mathbf{a})$。由于远离数据流形的区域能量梯度几近消失、训练需采样高维负样本，IBC 极难稳定收敛——在 Diffusion Policy 原文 Table 1 的 9 个 Robomimic 图像基准子项中，IBC 有 **7 项得分为 `0.00`**。

Diffusion Policy 的破局点在于：**通过多尺度高斯加噪把双峰之间原本梯度为零的“荒漠”铺满平滑的得分梯度（Score Field）**。随机初始化噪声 $\mathbf{a}^{K}$ 落在左半平面就顺着左峰梯度滑入 $\mathbf{a} _ {\text{L}}$，落在右半平面就滑入 $\mathbf{a} _ {\text{R}}$，彻底消灭均值折中。

---

## 2. Diffusion Policy：DDPM 加噪推导、去噪损失与滚动时域控制

以下符号与参数核对自 **Diffusion Policy** 原文（*Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*，Chi et al., RSS 2023 / IJRR 扩展版，`papers/diffusion-policy/paper.md` Section 2–4）。注意严格区分两个时间轴：
- **下标 $t$**：机器人在物理世界执行的真实控制时刻；
- **上标 $k \in \lbrace 0, 1, \dots, K \rbrace$**：单次决策内部从干净动作 $\mathbf{A} _ t^{0}$ 到纯噪声 $\mathbf{A} _ t^{K}$ 的**扩散噪声步**。

### 2.1 DDPM 前向闭式加噪推导

设模型单次要生成的干净连续动作序列块为 $\mathbf{A} _ t^{0} = [\mathbf{a} _ t, \mathbf{a} _ {t+1}, \dots, \mathbf{a} _ {t+T_p-1}] \in \mathbb{R}^{T_p \times D_a}$。前向扩散过程按预设方差调度表 $\beta_1, \beta_2, \dots, \beta_K \in (0, 1)$（原文采用 Square Cosine Schedule，$K = 100$）逐步向动作块注入独立高斯噪声：

$$q(\mathbf{A} _ t^{k} \mid \mathbf{A} _ t^{k-1}) = \mathcal{N}\left(\mathbf{A} _ t^{k}; \sqrt{\alpha_k} \mathbf{A} _ t^{k-1}, (1 - \alpha_k)\mathbf{I}\right), \qquad \alpha_k \triangleq 1 - \beta_k$$

写成重参数化递推式（其中 $\boldsymbol{\epsilon} _ k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mathbf{0}, \mathbf{I})$）：

$$\mathbf{A} _ t^{k} = \sqrt{\alpha_k} \mathbf{A} _ t^{k-1} + \sqrt{1 - \alpha_k} \boldsymbol{\epsilon} _ k$$

将 $\mathbf{A} _ t^{k-1} = \sqrt{\alpha_{k-1}} \mathbf{A} _ t^{k-2} + \sqrt{1 - \alpha_{k-1}} \boldsymbol{\epsilon} _ {k-1}$ 代入上式展开一步：

$$\mathbf{A} _ t^{k} = \sqrt{\alpha_k \alpha_{k-1}} \mathbf{A} _ t^{k-2} + \underbrace{\sqrt{\alpha_k(1 - \alpha_{k-1})} \boldsymbol{\epsilon} _ {k-1} + \sqrt{1 - \alpha_k} \boldsymbol{\epsilon} _ k} _ {\text{两个独立零均值高斯之和}}$$

利用两个独立高斯变量 $c_1 \boldsymbol{\epsilon} _ {k-1} + c_2 \boldsymbol{\epsilon} _ k$ 仍服从高斯且方差可加的性质，其合成方差为：

$$c_1^2 + c_2^2 = \alpha_k(1 - \alpha_{k-1}) + (1 - \alpha_k) = \alpha_k - \alpha_k \alpha_{k-1} + 1 - \alpha_k = 1 - \alpha_k \alpha_{k-1}$$

一路递推至 $k=0$ 并记累乘信号保留率 $\bar{\alpha} _ k \triangleq \prod_{s=1}^{k} \alpha_s$，即得**任意第 $k$ 步的一步到位前向加噪公式**（训练时无需跑 $k$ 次循环）：

$$\mathbf{A} _ t^{k} = \sqrt{\bar{\alpha} _ k} \mathbf{A} _ t^{0} + \sqrt{1 - \bar{\alpha} _ k} \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

当 $k \to K$ 时，$\bar{\alpha} _ K \to 0$，$\mathbf{A} _ t^{K}$ 退化为与原始动作无关的标准正态白噪声 $\mathcal{N}(\mathbf{0}, \mathbf{I})$。

### 2.2 条件噪声预测损失与反向去噪采样

**关键工程设计（视觉特征只算一次，原文 Section 2.3）**：Diffusion Policy 建模条件分布 $p(\mathbf{A} _ t \mid \mathbf{O} _ t)$ 而非联合分布 $p(\mathbf{A} _ t, \mathbf{O} _ t)$。因此最近 $T_o$ 帧视觉与本体观测 $\mathbf{O} _ t$ 只需通过 ResNet-18 视觉编码器**前向提取一次条件特征**，随后在 $K$ 步去噪循环里全程复用，把实时推理开销压低了一个数量级。

**训练目标**：每次从示教库抽样 $(\mathbf{O} _ t, \mathbf{A} _ t^{0})$，均匀抽取扩散步 $k \sim \mathcal{U}\lbrace 1, \dots, K \rbrace$ 与高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，合成带噪动作 $\mathbf{A} _ t^{k}$，训练条件去噪网络 $\boldsymbol{\epsilon} _ {\theta}$ 最小化噪声预测均方误差（原文 Eq. 5）：

$$\mathcal{L} _ {\text{DP}}(\theta) = \mathbb{E} _ {k, \boldsymbol{\epsilon}, (\mathbf{O} _ t, \mathbf{A} _ t^{0})} \Big\Vert \boldsymbol{\epsilon} - \boldsymbol{\epsilon} _ {\theta}\left(\sqrt{\bar{\alpha} _ k} \mathbf{A} _ t^{0} + \sqrt{1 - \bar{\alpha} _ k} \boldsymbol{\epsilon}, k, \mathbf{O} _ t\right) \Big\Vert _ {2}^{2}$$

为什么这里同样用了 $\Vert \cdot\Vert _ 2^2$ 却不会发生第 1 节的撞墙均值坍缩？因为在小噪声步（$k$ 较小时），输入里已经包含了带噪动作位置 $\mathbf{A} _ t^{k}$——当 $\mathbf{A} _ t^{k}$ 已经位于障碍物左侧附近时，后验条件分布 $p(\boldsymbol{\epsilon} \mid \mathbf{A} _ t^{k}, \mathbf{O} _ t)$ 是**严格单峰**的（只指向左绕轨迹 $\mathbf{a} _ {\text{L}}$）！根据 Tweedie 引理，最优噪声预测器精确正比于对数边缘密度的负梯度（Score Function）：

$$\boldsymbol{\epsilon} _ {\theta}^{\ast }(\mathbf{A} _ t^{k}, k, \mathbf{O} _ t) = -\sqrt{1 - \bar{\alpha} _ k} \nabla_{\mathbf{A} _ t^{k}} \log p_{k}\left(\mathbf{A} _ t^{k} \mid \mathbf{O} _ t\right)$$

**推理反向去噪**：从高斯白噪声 $\mathbf{A} _ t^{K} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，按 DDPM 反向马尔可夫核迭代 $k = K, K-1, \dots, 1$（其中 $\sigma_k^2 = \tilde{\beta} _ k = \frac{1-\bar{\alpha} _ {k-1}}{1-\bar{\alpha} _ k}\beta_k$，$k=1$ 时 $\mathbf{z}=\mathbf{0}$）：

$$\mathbf{A} _ t^{k-1} = \frac{1}{\sqrt{\alpha_k}}\left(\mathbf{A} _ t^{k} - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha} _ k}} \boldsymbol{\epsilon} _ {\theta}(\mathbf{A} _ t^{k}, k, \mathbf{O} _ t)\right) + \sigma_k \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

在真机 $10\text{ Hz}$ 闭环部署中，跑满 $K=100$ 步 DDPM 耗时过长；原文改用确定性跳步采样器 **DDIM**（Song et al., 2021）：**保持训练时的 $K=100$ 步权重完全不变，推理时仅抽 $10$ 个子步迭代，在单张 RTX 3080 上将单次策略推理延迟压至 $0.1\text{ s}$（$10\text{ Hz}$）**（核对自 `papers/diffusion-policy/paper.md` Section 3.3）。

原文提供了两套 $\boldsymbol{\epsilon} _ {\theta}$ 骨干网络：
- **CNN 版（1D 时序卷积 UNet）**：把 $\mathbf{A} _ t^{k} \in \mathbb{R}^{T_p \times D_a}$ 沿时间轴做一维卷积，每层通过 FiLM $\gamma(\mathbf{O} _ t, k)\odot \mathbf{h} + \beta(\mathbf{O} _ t, k)$ 注入观测与时间步，开箱即用最稳，但卷积低通滤波特性会轻微抹平高频阶跃动作；
- **Time-Series Diffusion Transformer 版**：以带噪动作序列为解码器输入（配因果掩码），通过多层 Cross-Attention 读取观测嵌入 $\mathbf{O} _ t$，在高频速度控制任务上优于 CNN 版，但对学习率与正则化更敏感。

### 2.3 滚动时域控制（Receding Horizon：$T_o, T_p, T_a$ 的时间账本）

Diffusion Policy 能在真机上既平滑又抗干扰，另一半功劳属于**滚动时域控制（Receding Horizon Control, RHC）**的三个窗口参数（原文典型默认配置：**$T_o = 2, T_p = 16, T_a = 8$**）：

```text
物理时间步 (设控制周期 Δt = 0.1s, 10 Hz):
  t-1   t    t+1  t+2  t+3  t+4  t+5  t+6  t+7 │ t+8  t+9 ... t+15
┌─────────┐                                     │
│ O_{t-1:t}│ ◄── 观测窗口 T_o = 2 (回看 0.2s，隐含一阶差分速度信息)
└────┬────┘                                     │
     ▼ 1 次视觉编码 + 10 步 DDIM 去噪 (耗时 ~0.1s)│
     ┌──────────────────────────────────────────┴───────────────────┐
     │ a_t  a_{t+1} ...                a_{t+7} │ a_{t+8} ... a_{t+15}│ ◄── 预测窗口 T_p = 16 (规划未来 1.6s)
     └────────────────────┬────────────────────┴──────────┬─────────┘
                          ▼ 实际下发执行                    ▼ 直接丢弃，在 t+8 采集 O_{t+7:t+8} 重规划!
                执行窗口 T_a = 8 (闭环步进 0.8s)
```

为什么偏偏是 $(T_o=2, T_p=16, T_a=8)$ 这组折中？（核对自原文 Section 4.3 消融）：
1. **为什么 $T_o = 2$（而不取 $1$ 或 $8$）？** 单帧静态图（$T_o=1$）看不出推块滑移速度与机械臂惯性方向；回看太长（$T_o > 4$）不仅拖慢视觉编码，还会加剧分布外历史状态过拟合。2 帧恰好提供最小完备的位置 + 瞬时速度线索。
2. **为什么预测 $T_p = 16$ 却只执行 $T_a = 8$？**
   - 若 **$T_a = 1$**（每步都重新抽噪声去噪、只执行第 1 步）：一来推理算力开销放大 $8\times$；二来**致命的跨步模态跳摆**——第 $t$ 步随机噪声抽到了“左绕”刚往左挪半厘米，第 $t+1$ 步重新抽高斯噪声又掉进“右绕”分支往右拐，机械臂会在障碍物前高频原地抽搐！连续承诺执行 $T_a = 8$ 步强迫机器人在 $0.8\text{ s}$ 内坚定走完选定的单一模态分支；
   - 若 **$T_a = T_p = 16$**（整段开环跑完）：后半段（第 9–16 步）离当前观测太远，一旦物体被推偏或打滑，长达 $1.6\text{ s}$ 无视觉反馈会导致动作脱靶；但**训练和生成时仍必须预测到 $T_p=16$**，因为更长的前瞻视界能约束前 $8$ 步动作提前为后续转弯留出平滑姿态余量。

**原论文实证战绩**：跨越 4 大基准共 **15 个操作任务**，Diffusion Policy 相比此前最优基线（LSTM-GMM、IBC、BET）取得 **平均 $+46.9\%$ 的成功率提升**（Push-T 真机成功率达 **95%** vs BC 59% / IBC 0%）。

---

## 3. 3D Diffusion Policy (DP3)：单视角稀疏无色点云的样本效率突围

2D Diffusion Policy 直接吃 RGB 像素特征，一旦测试时**相机机位稍微挪动 $15^{\circ}$、桌面换块桌布或目标高度变化**，2D 像素分布剧变就会导致策略崩盘。

**3D Diffusion Policy（DP3）**（Ze et al., RSS 2024，全部参数与表号核对自 `papers/3d-diffusion-policy/paper.md` Section III–IV 及 Table I–III）证明：只要把前端视觉换成**单相机裁剪后的无色稀疏三维点云**，仅需 **10–40 条示教**就能在三维空间泛化。

### 3.1 从 $84 \times 84$ 深度图到 64 维紧凑三维向量的张量流

```text
单视角深度相机 Depth: [84, 84] (不取 RGB 颜色通道!)
        │
        ▼ 相机内参 K 与外参 [R|t] 反投影至世界/基座坐标系
三维点云 [N_raw, 3] ──► 工作空间 3D 包围盒裁剪 (剔除桌面与背景墙面杂点)
        │
        ▼ 最远点采样 FPS (Farthest Point Sampling，保证小物体几何边缘不被漏采)
稀疏无色点云 P: [1024, 3] (部分简单任务仅需 [512, 3])
        │
        ▼ 极简三层 DP3 MLP Encoder (不用预训练 PointNet++/PointNeXt!):
        │  Linear(3→64)+LN+ReLU → Linear(64→128)+LN+ReLU → Linear(128→256)+LN+ReLU
[1024, 256] ──► 沿点维度 Max-Pooling (置换不变聚合): [256] ──► Linear(256→64)+LN ──► v_t: [64]
        │
        └─► 与本体关节状态 q_t 拼接 ──► FiLM 注入 CNN Diffusion Policy (训练 100 步 / DDIM 推理 10 步, 预测样本 x_0)
```

三个反直觉却经原文 Table IV–V 严格验证的工程发现：
1. **故意丢弃 RGB 颜色，只留 $(X, Y, Z)$**：加入 RGB 颜色后，一旦测试时更换打光或把红杯子换成蓝杯子，小样本（10 条示教）学出的编码器会立刻因颜色过拟合而失败；纯几何坐标天生具备**光照与外观材质不变性**；
2. **极简 3 层带 LayerNorm 的 MLP 完胜预训练 PointNet++ / PointNeXt**：大点云分类骨干内部含多级相对坐标中心化（平移不变设计），反而抹掉了机械臂抓取最需要的**绝对工作空间三维坐标 $(X, Y, Z)$**；DP3 的逐点 MLP + 全局 MaxPool + 64 维瓶颈投影端到端从零同训，保留了精确空间方位；
3. **预测干净样本 $\hat{\mathbf{A}} _ t^{0}$（Sample Prediction）替代预测噪声 $\hat{\boldsymbol{\epsilon}}$**：在灵巧手（ShadowHand / Allegro，$22\text{--}52$ 维高自由度动作空间）上，直接让网络输出 $\hat{\mathbf{A}} _ t^{0}$ 在 10 步 DDIM 下数值收敛更稳（原文 Section III-C）。

**原表核心数据（原文 Table I & Table III）**：在横跨 MuJoCo / Sapien / IsaacGym / PlasticineLab 的 **72 个仿真操作任务**（绝大多数仅用 **10 条示教**）上，DP3 平均成功率达到 **$74.4\%$**，相比同等输入分辨率的 2D Diffusion Policy（**$59.8\%$**）取得 **$+14.6$ 个百分点的绝对提升（相对提升 $+24.2\%$）**；在 4 个真机任务（含 22 自由度 Allegro 灵巧手揉橡皮泥包饺子、拿电钻、倒碗，各 40 条示教）上平均成功率达 **$85\%$**（2D Diffusion Policy 仅 $35\%$）。

---

## 4. Flow Matching 与 $\pi_0$：线性插值速度场与 VLM+动作专家架构

DDPM/DDIM 源自弯曲的方差保持随机微分方程（VP-SDE）路径，即便用 DDIM 跳步，通常仍需 $10\text{--}16$ 次串行网络评估；与此同时，经典 Diffusion Policy 与 DP3 只是单任务小模型，不具备 RT-2 / OpenVLA 那样的开放语言指令理解与跨机体（Cross-Embodiment）泛化能力。

2024 年 10 月，Physical Intelligence 发布的 **$\pi_0$**（*$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control*，Black et al., arXiv:2410.24164）将 **3B 预训练 VLM（PaliGemma）** 与 **条件流匹配（Conditional Flow Matching, CFM）连续动作专家**融为一体，在超过 **10,000 小时、7 类异构单双臂/移动机器人真机数据**上训练出高频（最高 $50\text{ Hz}$）通用策略。

### 4.1 线性插值流匹配（Flow Matching）数学推导

不同于 DDPM 用复杂的 $\sqrt{\bar{\alpha} _ k}$ 余弦曲线加噪，最优传输条件流匹配（Lipman et al., ICLR 2023）在纯高斯噪声动作块 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与真实专家动作块 $\mathbf{A} _ t \in \mathbb{R}^{H \times D_a}$（$\pi_0$ 中 $H = 50$）之间直接连一条**欧氏空间直线**。

以连续流时间 $\tau \in [0, 1]$ 参数化（约定 $\tau = 0$ 为纯噪声起点 $\mathbf{A} _ t^{0} = \boldsymbol{\epsilon}$，$\tau = 1$ 为干净动作终点 $\mathbf{A} _ t^{1} = \mathbf{A} _ t$）：

$$\mathbf{A} _ t^{\tau} = (1 - \tau) \boldsymbol{\epsilon} + \tau \mathbf{A} _ t, \qquad \tau \in [0, 1]$$

对流时间 $\tau$ 直接求导，这条直线轨迹在任意时刻的**目标条件速度向量（Target Velocity）**是一个与 $\tau$ 无关的常数向量（从噪声直指真动作）：

$$\mathbf{u}\left(\mathbf{A} _ t^{\tau} \mid \mathbf{A} _ t, \boldsymbol{\epsilon}\right) = \frac{\mathrm{d}\mathbf{A} _ t^{\tau}}{\mathrm{d}\tau} = \mathbf{A} _ t - \boldsymbol{\epsilon}$$

（*注记符号约定*：部分文献与 `openpi` 代码库将时间方向反标为 $\tau'=1-\tau$，即 $\tau'=1$ 为噪声、$\tau'=0$ 为真动作，此时插值写为 $\tau'\boldsymbol{\epsilon} + (1-\tau')\mathbf{A} _ t$，对 $\tau'$ 求导得 $\boldsymbol{\epsilon} - \mathbf{A} _ t$，推理时从 $\tau'=1$ 按负步长 $-\delta$ 积分至 $0$——两种写法在几何与代数上完全等价，只需保持“插值对时间求导符号 = 欧拉积分步长符号”自洽即可。）

**条件流匹配（CFM）训练损失**：抽样流时间 $\tau \sim p(\tau)$（$\pi_0$ 采用偏向低 $\tau$ 高噪声区的移位 $\text{Beta}(1.5, 1)$ 分布并截断于 $\tau < 0.999$，强化从纯噪声确立宏观轨迹结构的能力）与 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，训练速度场网络 $\mathbf{v} _ {\theta}$ 拟合直线速度：

$$\mathcal{L} _ {\text{CFM}}(\theta) = \mathbb{E} _ {\tau, \boldsymbol{\epsilon}, (\mathbf{o} _ t, \mathbf{A} _ t)} \Big\Vert \mathbf{v} _ {\theta}\left(\mathbf{A} _ t^{\tau}, \tau, \mathbf{o} _ t\right) - (\mathbf{A} _ t - \boldsymbol{\epsilon}) \Big\Vert _ {2}^{2}$$

**推理期前向欧拉（Forward Euler）ODE 积分**：初始化 $\mathbf{A} _ t^{0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，取均匀步长 $\delta = 1/K$（$\pi_0$ 部署取 **$K = 10$ 步，$\delta = 0.1$**），从 $\tau = 0$ 推进至 $\tau = 1$：

$$\mathbf{A} _ t^{\tau + \delta} = \mathbf{A} _ t^{\tau} + \delta \cdot \mathbf{v} _ {\theta}\left(\mathbf{A} _ t^{\tau}, \tau, \mathbf{o} _ t\right), \qquad \tau \in \lbrace 0, 0.1, 0.2, \dots, 0.9 \rbrace$$

如果面对单峰确定性目标，直线路径的二阶曲率为零，哪怕只走 **1 步欧拉积分**（$\delta=1.0$）：$\mathbf{A} _ t^{1} = \boldsymbol{\epsilon} + 1.0 \cdot (\mathbf{A} _ t - \boldsymbol{\epsilon}) = \mathbf{A} _ t$ 就能零截断误差一步命中终点！而在弯曲的 DDPM 余弦路径上，大步跳步会产生显著的弧弦截断偏差。

### 4.2 $\pi_0$ 的分块因果注意力与 73 ms 实时推理账本

如果让整个 3B 的 PaliGemma VLM 每跑一步欧拉积分都重算一遍全序列自注意力，10 步积分就要跑 10 次 3B 模型，根本达不到 $50\text{ Hz}$ 控制。$\pi_0$ 采用 **Transfusion / MoE 双专家共享注意力架构**配**三段式分块因果掩码（Blockwise Causal Mask）**：

```text
序列分块排布:   [ 块 1: 多路相机图像 I^1..I^n + 语言指令 l ]  ──►  [ 块 2: 本体关节角 q_t ]  ──►  [ 块 3: 带噪动作块 A_t^τ (H=50) ]
处理专家权重:          PaliGemma VLM 主干 (~3B 参数)                 动作专家 (~300M, 宽度更窄)       动作专家 (~300M, 注入正弦 τ 嵌入)
注意力可见性:     块内全双向；严格看不见块 2 和块 3                     可看块 1 + 自身               块内全双向；可看块 1 + 块 2 + 自身
KV Cache 复用:   ══════════ 同一物理时刻跑 1 次即缓存锁定 (14ms + 32ms) ══════════   ══ 10 步欧拉积分仅重算此后缀 (共 27ms) ══
```

这套分块掩码一举两得：
1. **保护 VLM 预训练表征**：块 1 完全看不见后面的机器人本体与噪声动作 token，防止带噪动作干扰视觉-语言语义特征；
2. **极致的 KV Cache 加速**：在单次控制推理的 10 步欧拉积分中，图像、语言指令和当前关节角 $\mathbf{q} _ t$ 固定不变，**前两块在 3B 大主干上的前向只算 1 次**（3 路图像编码 $14\text{ ms}$ + VLM Prefill $32\text{ ms}$），随后 10 步流积分**只在 300M 轻量动作专家上刷最后 50 个动作 token**（10 步合计仅耗时 **$27\text{ ms}$**）！在单张 RTX 4090 上机载总延迟仅 **$73\text{ ms}$**（含通信约 $86\text{ ms}$），每次吐出 $H=50$ 步（$50\text{ Hz}$ 下覆盖 $1\text{ s}$），开环执行前 $25$ 步（$0.5\text{ s}$）即刷新下一块，流畅驱动双臂叠衣服、清理餐桌与装袋等长程柔性操作（异构机器人的 7–17 维动作统一零填充至 18 维联合训练）。

---

## 5. 失效边界与工程代价：Flow Matching 与扩散策略不是银弹

1. **为什么多峰分布下 Flow Matching 不能无脑降到 1 步推理（交叉轨迹奇点）？**
   既然单样本插值是直线，为什么 $\pi_0$ 还要老老实实走 **10 步**欧拉积分，而不直接走 1 步（$\delta=1$）？
   看回第 1 节的双峰绕障算例：在 $\tau = 0$ 处，噪声点 $\boldsymbol{\epsilon} _ 1$ 连向右绕点 $\mathbf{a} _ {\text{R}}$ 的直线，与另一个噪声点 $\boldsymbol{\epsilon} _ 2$ 连向左绕点 $\mathbf{a} _ {\text{L}}$ 的直线，**会在中间时刻 $\tau \in (0, 1)$ 的某个空间点 $\mathbf{x} _ {\text{cross}}$ 相交**！在交点处，边缘最优速度场 $\mathbf{v} _ {\theta}^{\ast }(\mathbf{x} _ {\text{cross}}, \tau) = \mathbb{E}[\mathbf{A} _ t - \boldsymbol{\epsilon} \mid \mathbf{A} _ t^{\tau} = \mathbf{x} _ {\text{cross}}]$ 又变成了两条交叉直线的条件期望平均——导致**边缘 ODE 积分轨线在遇到分岔点之前其实是弯曲的（为避开交叉而拐弯）**！如果强行在 $\tau=0$ 用 1 步欧拉直线外推 $\boldsymbol{\epsilon} + 1.0 \cdot \mathbf{v} _ {\theta}(\boldsymbol{\epsilon}, 0)$，就会重蹈 MSE 均值撞墙的覆辙。要想真正实现 1 步推理，必须额外做 **Reflow 直线化蒸馏**或 **Consistency Policy / FlowPolicy 一致性约束训练**。

2. **多峰采样与时序集成（Temporal Ensembling）水火不容**：
   在下一章 [Ch14](ch14-imitation-learning.md) 中我们会学到用指数加权把相邻时刻预测的重叠动作块求平均（Temporal Ensembling）。**千万不要在多峰 Diffusion Policy 或 $\pi_0$ 上盲目开启 Temporal Ensembling**（$\pi_0$ 原文明确汇报开启后性能下降）：因为第 $t$ 次采样可能抽中“左绕”轨迹，第 $t+1$ 次独立采样可能抽中“右绕”轨迹，把两段跨模态轨迹在执行端求加权平均，等于在电机层亲手把机器人推回障碍物正中间！

3. **纯模仿学习的上限天花板**：
   无论是 DDPM 还是 Flow Matching，本质上仍在拟合人类示教数据的条件分布 $p_{\text{demo}}(\mathbf{A} _ t \mid \mathbf{O} _ t)$——它没有价值函数与试错信用分配，既无法超越人类遥操作员的速度上限，也无法在分布外状态自主探索恢复策略（需借助 DPPO 等将 $K$ 步去噪建模为双层 MDP 做强化学习微调，详见 [Ch16](ch16-rl-basics.md)）。

而所有这些生成式策略要想真正跑起来，都系于一个最底层的根基：**当机器人在闭环执行中哪怕偏离了专家轨迹 2 毫米，离线行为克隆的误差究竟会如何雪崩？不用扩散模型还能怎样高效消除多模态示教抖动？怎样把昂贵的遥操作采数成本砍掉两个数量级？** 下一章我们回到模仿学习的理论与硬件本源：BC、DAgger、ACT-ALOHA 与 UMI。

---

> 前置章节：[Ch12: 端到端 VLA (II)——OpenVLA / VLAS / MLA，开源与扩展](ch12-openvla-vlas-mla.md)
> 后续章节：[Ch14: 模仿学习——DAgger / ACT-ALOHA / UMI，你做给它看](ch14-imitation-learning.md)
> [返回目录](README.md)

<!-- papers: diffusion-policy, ibc, dp3, 3d-diffusion-policy, dppo, act-aloha, umi, bet, vq-bet, pi0, pi0-fast, consistency-policy, flow-policy, flow-matching-manipulation, idp3 -->
