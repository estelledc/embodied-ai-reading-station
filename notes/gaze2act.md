---
title: "Gaze2Act: Gaze-Conditioned Vision-Language-Action Policies for Interactive Robot Manipulation"
slug: gaze2act
topic: vla
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: "https://arxiv.org/abs/2605.30282"
venue: arXiv
year: 2026
era: frontier
num: 191
generated_at: 2026-07-15
---

# Gaze2Act：基于跨视角视线接地与双路径条件注入的交互式人形操作 VLA

## 一句话总结（TL;DR）

针对自然语言在多相似物体消歧、亚对象抓取部位指定及动作执行中途实时改换目标时表达繁琐且迟缓的交互痛点，南洋理工大学 MARS Lab 团队（Zuo 等人，arXiv:2605.30282，2026 年 5 月）提出视线条件化视觉-语言-动作策略框架 Gaze2Act：

1. **免标定跨视角粗到细视线接地（Marker-Free Ego-to-Exo Gaze Grounding）**：采集用户佩戴 Meta Aria 智能眼镜的第一人称注视点，无需任何二维码或相机外参刚性标定，直接利用冻结 **DINOv3 ViT-L/16** 多层密集语义特征完成跨视角匹配，将人眼视线精准投射为机器人视角下的**对象级粗掩码（Coarse Object Mask）**与**部位级细注视锚点（Fine Fixation Point）**。
2. **感知提示 + 零初始化解耦交叉注意力双路径注入（仅增 $4.95\%$ 参数）**：基于 `NVIDIA Isaac GR00T N1.5` 基座，在感知端将轮廓与高斯热力图叠绘回观测图像，在动作端将视线空间 Token 通过**零初始化投影的并行解耦交叉注意力分支**注入 DiT 动作专家；在 **Unitree G1 人形机器人 7 大类 16 项真机任务**上全面大幅领先纯语言与语言派生掩码基线（双目标组合任务成功率达 **$94\% / 84\%$**，部位级精细交互平均成功率 **$72.4\%$**，中途动态改目标成功率 **$14/30$** 达对比基线的 $2.8\text{–}3.5$ 倍）。

---

## 场景与核心痛点

在真实人机共处协作场景中，“纯靠嘴说”并不是传递空间操作意图的完备带宽通道——现有以文本为唯一意图条件的通用 VLA 在三类高频交互情境下极易失灵：

1. **多相似实例杂乱并存时的“语言指代坍塌（Referential Ambiguity）”**：当桌面上同时放着四五个款式相近的杯子或散装工具零件时，人类自然表达是看一眼目标说“把那个杯子递给我”。即便强迫用户组织冗长的属性修饰句（如“拿中间偏左带红橙花纹的杯子”），原版 `GR00T N1.5` 在模糊相似对象任务上的意图选中率依然只有 **$34.0\%$**。
2. **亚对象部位级可供性（Part-Level Affordance）的语言分辨率盲区**：递锤子给同伴应当捏住**锤头（Head）**把柄朝外，自己敲击则需握紧**锤柄末端（Handle）**，精细校准要扶**锤颈（Neck）**。现有“语言先转分割框再喂策略”的两阶段基线（如 Grounding DINO + SAM、RoboGround、ControlVLA）本质上仍受限于文本解析粒度，只能抠出整把锤子的对象级外轮廓，无法在单件物体内部给出连续的厘米级接触锚点。
3. **动态第一人称视角鸿沟（Ego-to-Exo View Gap）与执行中途临时改向（Dynamic Intent Steering）**：佩戴智能眼镜的人类在房间里自由转头移动，人眼第一人称画面（Egocentric）与 Unitree G1 人形机器人自身相机画面（Exocentric）之间大角度交错且无固定外参标定；更有甚者，当机器人手臂刚伸出一半时，用户可能突然把目光投向另一只碗示意临时更换目标——这要求新引入的视线信号既能跨大视角实时定位，又能直接穿透进入底层动作去噪闭环，且不能冲毁基座原本学好的平滑人形控制先验。

---

## 方法拆解

Gaze2Act 将交互职责拆解为“**语言指定做什么高层动作（What task），视线实时锚定作用于哪个对象与哪个局部点（Where & Which part）**”，通过前端免标定跨视角接地与后端感知-动作双路径策略条件化闭环衔接：

```text
【人类穿戴端 (Meta Aria 智能眼镜)】 第一人称图像 I_ego + 语音关键词触发时刻注视点 g_ego=(u_e, v_e) + 语言指令 l
        │
        ▼  [1. 免标定跨视角粗到细视线接地 (DINOv3 ViT-L/16 + SAM 候选掩码)]
  • 粗粒度对象匹配：取 g_ego 所在参考物体掩码 M_ref 的 DINOv3 均值特征 ──► 与机器人视角候选掩码算余弦相似度 ──► 锁定对象掩码 m_t
  • 细粒度部位匹配：严格限制在粗掩码 m_t 像素域内做密集 Patch 特征最近邻匹配 ──► 锁定机器人视角注视点 p_t=(u_r, v_r)
        │
        ├─────────────────────────────────────────────┐
        ▼ 路径 A：感知层视觉提示 (Perception Prompt)   ▼ 路径 B：动作层空间条件注入 (Action Conditioning)
  在机器人原始观测图 o_t 上显式绘制：                   • 位置分支：对注视坐标 p_t 做傅里叶/MLP 空间位置编码
  • 对象级轮廓线 Contour(m_t)                          • 对象分支：冻结 DINOv3 编码目标掩码裁剪图 Crop(o_t, m_t)
  • 部位级二维高斯热力图 Heatmap(p_t)                  ──► 融合压缩为紧凑空间视线词元 z_gaze (投射为 K_gaze, V_gaze)
        │ 输出增强图像 o'_t                                    │
        ▼                                                     ▼
  [GR00T N1.5 视觉-语言主干] ──► 原始上下文 (K, V) ──► [DiT 扩散动作专家：并行解耦交叉注意力 + 零初始化门控 (+4.95% 参数)]
                                                      h_xattn = h + Attn(Q, K, V) + W_zero · Attn(Q, K_gaze, V_gaze)
                                                              │
                                                              ▼
                                           Unitree G1 人形机器人全身手臂+灵巧手/夹爪连续动作块 Â_t
```

### 1. 基于 DINOv3 的免标定跨视角粗到细视线接地（Coarse-to-Fine Cross-View Grounding）

为消除外部标定板依赖并抵御最高近对向（Ego-Exo 剧烈视角差）的几何畸变，系统利用语音关键词触发机制滤除人眼无意识日常扫视，抓取意图触发帧的第一人称画面 $\mathbf{I} _ {\text{ego}}$、注视像素坐标 $\mathbf{g} _ {\text{ego}} \in \mathbb{R}^{2}$ 与机器人视角画面 $\mathbf{I} _ {\text{rob}}$，分两级锁定目标：

1. **跨视角粗粒度对象掩码匹配（Coarse Object Matching）**：在第一人称图中以 $\mathbf{g} _ {\text{ego}}$ 为提示提取参考目标分割掩码 $M _ {\text{ref}}$，同时在机器人视角图中生成候选对象掩码集合 $\mathcal{M} _ {\text{rob}} = \lbrace M _ 1, \dots, M _ N \rbrace$。将两路图像输入冻结的 **`DINOv3 ViT-L/16`** 提取多层语义特征图 $\mathbf{F} _ {\text{ego}}, \mathbf{F} _ {\text{rob}}$，分别对各掩码内部像素特征做掩码均值池化（Mask-Average Pooling）得到对象级描述子 $\bar{\mathbf{f}}(\cdot) \in \mathbb{R}^{d_f}$，按余弦相似度选出机器人视角下的目标粗掩码 $\mathbf{m} _ t$：

$$\mathbf{m} _ {t} = \arg\max _ {M _ k \in \mathcal{M} _ {\text{rob}}} \frac{\big\langle \bar{\mathbf{f}} _ {\text{ego}}(M _ {\text{ref}}), \, \bar{\mathbf{f}} _ {\text{rob}}(M _ k) \big\rangle}{\big\Vert \bar{\mathbf{f}} _ {\text{ego}}(M _ {\text{ref}}) \big\Vert _ {2} \cdot \big\Vert \bar{\mathbf{f}} _ {\text{rob}}(M _ k) \big\Vert _ {2}}$$

2. **掩码域约束下的细粒度注视点定位（Mask-Constrained Fine Fixation Matching）**：针对锤柄、杯耳等部位级交互，提取第一人称注视点处的局部密集特征向量 $\mathbf{f} _ {\text{ego}}(\mathbf{g} _ {\text{ego}})$，**严格限制在已锁定的粗掩码像素集合 $\mathbf{u} \in \mathbf{m} _ t$ 内部**搜索最高余弦响应位置，输出机器人视角下的精确注视锚点 $\mathbf{p} _ t \in \mathbb{R}^{2}$：

$$\mathbf{p} _ {t} = \arg\max _ {\mathbf{u} \in \mathbf{m} _ {t}} \frac{\big\langle \mathbf{f} _ {\text{ego}}(\mathbf{g} _ {\text{ego}}), \, \mathbf{f} _ {\text{rob}}(\mathbf{u}) \big\rangle}{\big\Vert \mathbf{f} _ {\text{ego}}(\mathbf{g} _ {\text{ego}}) \big\Vert _ {2} \cdot \big\Vert \mathbf{f} _ {\text{rob}}(\mathbf{u}) \big\Vert _ {2}}$$

将搜索域锁死在 $\mathbf{u} \in \mathbf{m} _ t$ 内是工程成败关键：当桌面上存在另一把朝向更接近第一人称视角的干扰锤子时，无约束全图密集匹配极易被干扰物的同部位吸走，而先锁对象再找部位彻底阻断了跨实例串扰。

### 2. 感知提示 + 动作层零初始化解耦交叉注意力（Stabilized Decoupled Cross-Attention）

拿到机器人视角下的视线接地二元组 $(\mathbf{m} _ t, \mathbf{p} _ t)$ 后，若只在图像上画框提示，空间坐标信息经过 VLM 视觉编码下采样与高层池化后容易在动作去噪末端被稀释；反之若只喂数值坐标给动作头，VLM 主干又无法结合图像语义理解“所指区域到底是杯柄还是瓶盖”。Gaze2Act 因此在 `GR00T N1.5` 上构建互补双路径：

- **感知层视觉提示（Perception-Level Gaze Prompting）**：对象级任务直接在机器人观测图 $\mathbf{o} _ t$ 上渲染 $\mathbf{m} _ t$ 的高亮边界轮廓线（Contour）；部位级任务叠加轮廓线与以 $\mathbf{p} _ t$ 为中心的二维高斯热力图 $\mathcal{H}(\mathbf{u}; \mathbf{p} _ t) = \exp\big(-\frac{\lVert \mathbf{u} - \mathbf{p} _ t \rVert _ 2^2}{2\sigma^2}\big)$，生成视觉增强观测 $\mathbf{o}' _ t$ 送入 VLM 主干。
- **动作层解耦交叉注意力注入（Action-Level Conditioning）**：将注视点坐标位置编码与冻结 `DINOv3` 提取的目标掩码裁剪区特征拼接融合，生成紧凑空间视线词元 $\mathbf{z} _ {\text{gaze}}$，线性映射为独立键值对 $(\mathbf{K} _ {\text{gaze}}, \mathbf{V} _ {\text{gaze}})$。在下游 Diffusion Transformer（DiT）动作专家的每个交叉注意力层中，与原有的视觉-语言上下文 $(\mathbf{K}, \mathbf{V})$ **共享同一个动作状态查询张量 $\mathbf{Q}$**，开辟一条并行的视线交叉注意力支路：

$$\mathbf{h} _ {\text{xattn}} = \mathbf{h} + \text{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) + \mathbf{W} _ {\text{zero}} \, \text{Attn}\big(\mathbf{Q}, \mathbf{K} _ {\text{gaze}}, \mathbf{V} _ {\text{gaze}}\big)$$

其中输出投影矩阵 $\mathbf{W} _ {\text{zero}}$ 采用**全零初始化（Zero Initialization）**：微调第 $0$ 步时 $\mathbf{W} _ {\text{zero}} = \mathbf{0}$，新支路严格退化为恒等零操作（No-op），100% 无损保留 `GR00T N1.5` 预训练好的人形关节平滑动作先验；随着微调推进，$\mathbf{W} _ {\text{zero}}$ 平滑生长接管空间指向约束，且整个新增模块仅引入 **$4.95\%$ 的额外参数开销**。

### 3. 最小数值手算算例：粗掩码约束防跨实例串扰 + 零初始化首步梯度导通验证

用两组精简数值手算走通 Gaze2Act 最核心的两个机制细节：

1. **为什么细粒度注视点匹配必须套上 $\mathbf{u} \in \mathbf{m} _ t$ 粗掩码约束？**
   设桌上有两把同款铁锤：目标锤 $M _ 1$ 与旁边干扰锤 $M _ 2$，用户注视目标锤 $M _ 1$ 的握柄 $\mathbf{g} _ {\text{ego}}$，提取单位归一化局部特征 $\mathbf{f} _ {\text{ego}}(\mathbf{g} _ {\text{ego}}) = [0.8, \, 0.6]^{\top}$（模长 $\sqrt{0.64 + 0.36} = 1.0$）。
   - **第一步粗匹配**：凭借周围桌面相对上下文，全局掩码池化余弦相似度测得 $\text{sim}(M _ {\text{ref}}, M _ 1) = \mathbf{0.86} > \text{sim}(M _ {\text{ref}}, M _ 2) = \mathbf{0.79}$，成功锁定目标锤粗掩码 $\mathbf{m} _ t = M _ 1$。
   - **第二步密集部位匹配**：在机器人相机视角下，目标锤 $M _ 1$ 因摆放斜角存在透视缩短，其握柄点 $\mathbf{u} _ {1,\text{hdl}}$ 特征为 $[0.6, \, 0.8]^{\top}$（与 $\mathbf{f} _ {\text{ego}}$ 余弦相似度 $= 0.8 \times 0.6 + 0.6 \times 0.8 = \mathbf{0.96}$），锤头点 $\mathbf{u} _ {1,\text{head}}$ 特征为 $[0.0, \, 1.0]^{\top}$（余弦相似度 $= \mathbf{0.60}$）；而旁边的干扰锤 $M _ 2$ 碰巧正对机器人镜头，其握柄点 $\mathbf{u} _ {2,\text{hdl}}$ 局部纹理特征为 $[0.8, \, 0.6]^{\top}$（余弦相似度 $= 0.8^2 + 0.6^2 = \mathbf{1.00}$！）。
   - **对照结果**：若不做粗到细约束直接在全图取 $\arg\max$，注视点会被 $1.00 > 0.96$ 直接吸到**错误的干扰锤 $M _ 2$ 握柄上**，造成感知轮廓标在 $M _ 1$、注视热力点却落在 $M _ 2$ 的精神分裂输入；套上 $\mathbf{u} \in \mathbf{m} _ t = M _ 1$ 约束后，$M _ 2$ 被硬性屏蔽，在 $M _ 1$ 内部握柄 $0.96 \gg$ 锤头 $0.60$，精准锚定目标锤握柄！
2. **零初始化门控 $\mathbf{W} _ {\text{zero}} = \mathbf{0}$ 会不会导致梯度死锁学不动？**
   设视线交叉注意力分支输出非零空间特征向量 $\mathbf{z} _ g = \text{Attn}(\mathbf{Q}, \mathbf{K} _ {\text{gaze}}, \mathbf{V} _ {\text{gaze}}) \neq \mathbf{0}$，上游流回残差节点的动作去噪误差梯度为 $\boldsymbol{\delta} = \frac{\partial \mathcal{L}}{\partial \mathbf{h} _ {\text{xattn}}} \neq \mathbf{0}$。在微调第 $0$ 步：
   - **前向保真**：$\mathbf{W} _ {\text{zero}} ^ {(0)} \mathbf{z} _ g = \mathbf{0} \implies \mathbf{h} _ {\text{xattn}} ^ {(0)} = \mathbf{h} + \text{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，模型初始输出与原版 `GR00T N1.5` 逐位一致；
   - **反向首步导通**：对 $\mathbf{W} _ {\text{zero}}$ 求偏导得外积矩阵 $\frac{\partial \mathcal{L}}{\partial \mathbf{W} _ {\text{zero}}} = \boldsymbol{\delta} \cdot \mathbf{z} _ g^{\top} \neq \mathbf{0}$！第 $1$ 步参数更新后 $\mathbf{W} _ {\text{zero}} ^ {(1)} = - \eta \, \boldsymbol{\delta} \mathbf{z} _ g^{\top} \neq \mathbf{0}$ 立即非零，随后第 $2$ 步起上游梯度 $\big(\mathbf{W} _ {\text{zero}} ^ {(1)}\big)^{\top} \boldsymbol{\delta}$ 顺畅流进 $\mathbf{K} _ {\text{gaze}}, \mathbf{V} _ {\text{gaze}}$ 编码分支，实现“零冲击冷启动、一步无缝解锁”。

---

## 关键实验与消融

作者基于 **Unitree G1 人形机器人** + **Meta Aria 智能眼镜** + `Isaac GR00T N1.5` 骨干，搭建了横跨 **7 大任务类别、共 16 项真实机器人操作任务**（主实验表覆盖 15 项代表任务，每项重复 **50 次真机试验**；动态改向与双路径消融分别执行 30 次与 60 次重复试验）的大规模真机基准，对比纯语言 `Vanilla GR00T` 以及两款前沿语言生成掩码策略 `RoboGround` 与 `ControlVLA`。

### Unitree G1 人形真机分类评测与双路径消融结果汇总（原文主表与消融表）

| 任务类别 / 消融维度 | 对比基线表现 | **Gaze2Act（本文完整双路径）** | 核心实证结论 |
| --- | :---: | :---: | --- |
| **模糊相似对象消歧（Ambiguous Obj.）** | `Vanilla GR00T` 意图准确率仅 **$34.0\%$** | **显著大幅领先** | 视线直接给出物理方位，彻底绕开复杂属性文本猜测 |
| **部位级精细交互（Part-Level 平均）** | 语言派生粗掩码无法区分同物不同部位 | **$80.4\%$ 意图准确 / $72.4\%$ 任务成功** | 掩码内注视点 $\mathbf{p} _ t$ + 热力图有效引导锤柄/锤头级抓握 |
| **双目标组合操作（Compositional 2 Tasks）** | 多步指代易发生操作物与容器错配 | **$96\% / 88\%$ 意图准确，$94\% / 84\%$ 成功** | 连续两次视线触发可顺序绑定“抓谁”与“放进哪个碗” |
| **执行中途动态改目标（Dynamic Steering）** | `RoboGround` **$4/30$**，`ControlVLA` **$5/30$** | **$14/30$（$46.7\%$，达基线 $2.8\text{–}3.5\times$）** | 动作层解耦交叉注意力支持伸手半途响应新注视锚点 |
| **双路径消融：`Pick Bread Place Bowl`** | 单路视觉提示或单路动作注入均掉点 | **$55/60$（$91.7\%$ 全消融最高）** | 跨容器搬运更仰仗动作层 DiT 持续空间条件约束 |
| **双路径消融：`Hammer`（抓特定部位）** | 单路消融明显低于双路径 | **$39/60$（$65.0\%$ 全消融最高）** | 局部部位对准高度依赖感知层像素对齐的高斯热力图 |

**实验深度拆解**：
- **“意图选对（Intent Accuracy）”与“动作做成（Task Success）”的诚实剥离**：论文在双目标组合任务上同时汇报了意图准确率（$96\% / 88\%$）与最终物理完工率（$94\% / 84\%$），在部位级任务上为 $80.4\%$ vs $72.4\%$——清晰区分了前端跨视角 `DINOv3` 视线接地误差与后端人形机器人灵巧手抓取执行误差。
- **双路径缺一不可的物理分工**：消融实验表明，`Hammer`（抓锤子特定部位）拿掉图像热力图叠加后掉点最剧烈，因为 VLM 视觉编码器需要像素级对齐的高亮标记来分辨锤颈与锤柄；而 `Pick Bread Place Bowl` 拿掉 DiT 解耦交叉注意力后掉点更明显，因为在长达数秒的抓取再移向目标碗过程中，动作专家需要持续读取显式的 `Gaze Token` 才不会在后半程遗忘放置目标。

---

## 失效边界与工程代价

1. **“米达斯之触（Midas Touch）”自然扫视干扰与语音触发门控的交互折中**：人眼天生会无意识扫视环境干扰物或观察机械臂手爪运动；若完全放开连续无门控视线流，机械臂会被用户的观察眼神频繁带偏。论文不得不引入**语音关键词触发**来锁存意图帧，这在保证安全的同时也牺牲了一部分“纯眼神静默协作”的流畅度。
2. **伸手半途动态改向（Dynamic Intent Steering）成功率仍不足五成（$14/30 = 46.7\%$）**：尽管较基线提升了约 $3$ 倍，但当 Unitree G1 手臂已伸至旧目标上方时，机械臂本体会严重遮挡第三人称相机视野中的新目标，叠加动作分块（Action Chunking）与肢体动力学惯性，过半数中途急转弯试验仍会出现碰撞旧物或改向不及。
3. **透明/高反光材质与极端对向视角下的跨视角语义退化**：在透明玻璃杯、无纹理纯色对称件或人机呈 $180^{\circ}$ 正对遮挡站位时，第一人称与第三人称局部透过的背景截然不同，`DINOv3` 跨视角余弦匹配仍会出现掩码跳变与部位漂移。
4. **穿戴式眼动仪硬件依赖与前端接地流水线延迟成本**：部署强绑定 Meta Aria 等专业眼动追踪智能眼镜及实时无线图传，且每次意图触发均需串行运行 SAM 掩码提议与 `DINOv3 ViT-L/16` 双视角特征匹配，增加了边缘端显存与交互响应延迟预算。

---

## 技术谱系与导读关联

- **教程主线锚点**：连接 [Ch12: OpenVLA / VLAs / MLA](../guide/ch12-openvla-vlas-mla.md)（条件化 VLA 架构扩展）、[Ch13: 扩散策略与流匹配](../guide/ch13-diffusion-policy.md)（DiT 动作专家的零初始化条件注入技巧，类似 ControlNet 思想在动作扩散头上的落地）以及 [Ch18: 多模态具身感知](../guide/ch18-multimodal.md)（超越纯文本与 RGB 的人类意图多模态通道）。
- **“如何向 VLA 高精度传达空间操作意图”谱系横向对比**：
  - **显式视觉轨迹/草图条件派**（[RT-Trajectory](/papers/rt-trajectory/)、[TraceVLA](/papers/tracevla/)）：在机器人视角图像上预画整条 2D 末端轨迹线，表达确定但需屏幕涂鸦或高层规划器生成，不支持穿戴式免手自然交互；
  - **纯三维空间表征增强派**（[SpatialVLA](/papers/spatialvla/)、[InstructVLA](/papers/instructvla/)）：强化 VLM 自身的 3D 空间方位编码与多模态指令微调，但面对桌面五个同款杯子的“拿那个”仍缺乏人类主观指代源；
  - **内部闭环与隐动作派**（[LACY](/papers/lacy/)、[villa-X](/papers/villa-x/)）：分别从“语言-动作内部双向一致性自检”与“视频帧间隐动作提取”深化表征，而本文 **Gaze2Act** 从**人机在线协作输入接口**切入，用第一人称视线补齐了自然语言最薄弱的实时空间指代带宽。

---

## 原文信息

```bibtex
@article{zuo2026gaze2act,
  title   = {Gaze2Act: Gaze-Conditioned Vision-Language-Action Policies for Interactive Robot Manipulation},
  author  = {Zuo, Kuangji and Li, Gen and Lyu, Bofan and Lu, Yanshuo and Ma, Boyu and Han, Shijia and Zhou, Xinyu and Yuan, Xichen and Zhou, Chuhao and Bai, Jiaqi and Li, Geng and Yang, Jianfei},
  journal = {arXiv preprint arXiv:2605.30282},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.30282}
}
```

- **arXiv 原文**：[https://arxiv.org/abs/2605.30282](https://arxiv.org/abs/2605.30282)
- **PDF 链接**：[https://arxiv.org/pdf/2605.30282](https://arxiv.org/pdf/2605.30282)
- **官方项目主页**：[https://zuo-kuangji.github.io/Gaze2Act/](https://zuo-kuangji.github.io/Gaze2Act/)
