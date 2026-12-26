---
title: Tactile-VLA
slug: tactile-vla
topic: multimodal
difficulty: ⭐⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2507.09160'
venue: CoRL
year: 2025
era: frontier
num: 73
generated_at: 2026-07-01T00:00:00.000Z
---

## 一句话总结（TL;DR）

Tactile-VLA（CoRL 2025）在 [π0](/papers/pi0/) 视觉语言动作基座上深度打通“外部/腕部视觉 + 语言 + 双指高分辨率视触觉 + 本体”全模态自注意力，设计了**同时预测 6-DoF 期望位姿与三维期望接触力**的流匹配动作专家及底层正交**混合力位控制器**，不仅将充电器与紧配 USB 插拔成功率从 $\pi _ {0}$-base 的 $40\% / 5\%$ 推升至 **$90\% / 35\%$**，更仅凭少量示范唤醒了预训练 VLM 潜藏的**跨任务零样本物理控力常识**（听懂 `softly / gently` 与 `hard / firmly` 将真实接触力从 $0.51\text{ N}$ 精准拉开至 $2.57\text{ N}$），配合闭环触觉思维链（`Tactile-VLA-CoT`）将分布外顽固黑板擦拭成功率从 $15\%$ 暴涨至 **$80\%$**。

## 场景与核心痛点

以 [π0](/papers/pi0/)、[OpenVLA](/papers/openvla/) 为代表的当代主力 VLA 模型继承了数十亿参数的视觉语言大模型（VLM），在互联网文本里读过成千上万句“轻轻插进去，别弄弯针脚”“使劲把干掉的污渍擦掉”。然而一旦把它们部署到真实机械臂上做精细接触作业，立刻暴露出两大断层：

1. **VLM 脑中的“力度副词语义”沦为空头支票**：纯视觉 VLA 既没有触觉输入告诉它“当前压了多少牛顿”，动作头也只输出几何位置坐标。原论文实测揭露了一个极具冲击力的现象——对微调后的纯视觉 $\pi _ {0}$-base 分别下达 `insert USB softly` 和 `insert USB hard`，机械臂实际施加的平均接触力分别为 **$2.35\text{ N}$ 与 $2.72\text{ N}$**，完全粘连在一起，语言里的力度常识根本落不到物理电机上！
2. **纯位置控制在刚性接触面上陷入“悬空空划 vs 硬顶过流”死局**：用板擦擦黑板或把充电头按进插座时，视觉深度估计哪怕只有 $\pm 2\text{ mm}$ 的几何偏差，高刚度纯位置跟踪控制器在偏浅处就会悬在半空根本擦不到字，在偏深处则会往墙里硬怼十几牛顿导致卡死报错。没有底层正交解耦的接触力闭环，再准的视觉轨迹规划也扛不住毫米级接触平面公差。

## 方法拆解

Tactile-VLA 从“手持视触觉数采硬件（Tactile-UMI）$\to$ 全模态注意力唤醒物理先验 $\to$ 位姿+期望力双输出流匹配专家 $\to$ 正交混合力位控制器 + 触觉 CoT”全栈重构了接触富集型 VLA：

```text
多视角相机 RGB + 语言指令 ("Insert USB gently") + 双指尖高分辨率视触觉图 + 当前本体位姿/估算力
  │
  ▼  [PaliGemma VLM 全模态自注意力主干] ──(可选触发)──► [Tactile-VLA-CoT 触觉异常诊断推理文本]
  │  (将预训练 VLM 中的力度副词拓扑与真实指尖形变梯度在 Token 层对齐)
  ▼
[触觉感知流匹配动作专家 (Flow-Matching Action Expert)]
  │  联合去噪输出增广动作块 A_{t:t+H} = [ 期望 6-DoF 位姿 x_d , 期望三维接触力 F_d , 夹爪开合 g ]
  ▼
[底层高频正交混合力位控制器 (Hybrid Position-Force Controller)]
  ├─ 自由运动子空间 S_p     ──► 位置跟踪环 C_pos(x_d - x)       (沿黑板切向精准走字迹轨迹)
  └─ 受约束接触子空间 I-S_p ──► 触觉力跟踪环 C_force(F_d - F_tac) (沿法向恒力紧贴表面，无视毫米级起伏)
```

### 1. 全模态 Token 级融合与“位姿 + 期望力”流匹配动作专家

系统在手持式通用采集夹爪 UMI 双指内侧集成了高分辨率视触觉传感器（并由触觉形变网络实时标定反演三维接触力矢量 $\mathbf{F} _ {\text{tac}} \in \mathbb{R}^{3}$），低成本采集了与真机同构的视觉-触觉-力-位姿同步演示流。

模型主干在 $\pi _ {0}$ 架构基础上扩展：
- **输入侧全模态互注意力**：外部与腕部视觉 token、自然语言指令 token、双指视触觉图像 token 以及本体位姿/接触力状态向量被拼入同一上下文序列，在预训练 VLM 各层执行深层跨模态注意力交互——正是这一步，让 VLM 原本悬浮在文本空间里的 `softly / gently / firmly / hard` 语义向量找到了对应的物理指尖压痕尺度锚点。
- **输出侧位姿与力联合流匹配生成**：动作专家网络通过条件流匹配（Conditional Flow Matching）从高斯噪声出发积分向量场 $v _ {\theta}$，一次性并行去噪生成未来 $H$ 步的**位姿-力增广动作块**，其中每一步控制目标显式包含期望 6-DoF 末端位姿 $\mathbf{x} _ {d} \in \mathbb{R}^{6}$、**期望三维接触力 $\mathbf{F} _ {d} \in \mathbb{R}^{3}$** 与夹爪宽度 $g$：

$$\mathcal{L} _ {\text{FM}}(\theta) = \mathbb{E} _ {\tau \sim \mathcal{U}(0,1), \, \mathbf{A} _ {0} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left\lbrack \lVert v _ {\theta}\left(\tau \mathbf{A} _ {1} + (1 - \tau)\mathbf{A} _ {0}, \; \tau, \; \mathbf{C} _ {\text{VLT}}\right) - (\mathbf{A} _ {1} - \mathbf{A} _ {0}) \rVert _ {2}^{2} \right\rbrack$$

其中真值动作块 $\mathbf{A} _ {1} = \lbrace (\mathbf{x} _ {d, k}, \mathbf{F} _ {d, k}, g _ {k}) \rbrace _ {k=t}^{t+H-1}$，条件上下文 $\mathbf{C} _ {\text{VLT}}$ 为视觉-语言-触觉联合键值缓存。

### 2. 正交子空间混合力位控制器（Hybrid Position-Force Controller）

如果动作头吐出了期望位姿 $\mathbf{x} _ {d}$ 和期望力 $\mathbf{F} _ {d}$，但底层控制器把两者简单相加，位置环一旦发现没走到墙体内部就会拼命加大推力去跟力环抢夺控制权。Tactile-VLA 在任务坐标系下引入对角正交选择矩阵 $\mathbf{S} _ {p} = \text{diag}(s _ {1}, \dots, s _ {6})$（$s _ {i} \in \lbrace 0, 1 \rbrace$，自由移动轴取 $1$，刚性受约束接触轴取 $0$），将底层高频执行指令严格正交解耦：

$$\mathbf{u} = \mathbf{S} _ {p} \, \mathcal{C} _ {\text{pos}}\left(\mathbf{x} _ {d} - \mathbf{x}\right) + \left(\mathbf{I} - \mathbf{S} _ {p}\right) \mathcal{C} _ {\text{force}}\left(\mathbf{F} _ {d} - \mathbf{F} _ {\text{tac}}\right)$$

在受约束接触法向（$1 - s _ {i} = 1$），几何位置误差 $(\mathbf{x} _ {d} - \mathbf{x})$ 被彻底屏蔽清零，执行器纯粹根据双指视触觉高频测得的实际接触力 $\mathbf{F} _ {\text{tac}}$ 闭环追踪 VLA 指定的期望力 $\mathbf{F} _ {d}$。

### 3. 闭环触觉思维链（`Tactile-VLA-CoT`）

面对训练分布外的突发物理阻抗变化（例如黑板上某块干涸污渍一次没擦掉，或者插销卡在孔沿），`Tactile-VLA-CoT` 允许 VLM 主干结合“刚过去一轮的指尖触觉剪切力历史 + 擦拭后残留字迹的视觉对比”，先自回归输出一段显式物理归因与调参决策（如判定当前摩擦功不足 $\to$ 决策保持轨迹重擦一遍并将法向期望压力 $\mathbf{F} _ {d}$ 上调一档），再驱动动作专家生成增大法向力后的新动作块。

### 4. 最小可跟算例：$\pm 2\text{ mm}$ 黑板平面倾角误差下的纯位置控制 vs 混合力位控制

用真实桌面擦黑板物理参数手算一次为何纯视觉 $\pi _ {0}$ 成功率为 $0\%$ 而 Tactile-VLA 能稳擦干净：
- **物理工况**：机械臂捏持板擦沿 $X\text{-}Y$ 平面擦拭垂直于 $Z$ 轴的白板/黑板，擦掉高摩擦顽固字迹需要维持约 $F _ {d, z} = 8.0\text{ N}$ 的法向正压力（同时过载保护上限为 $15.0\text{ N}$，超过则板擦卡死歪斜）。由于黑板支架轻微倾斜，左右两端相对视觉名义平面存在 $\Delta z = \pm 2.0\text{ mm}$（$\pm 0.002\text{ m}$）的深度偏差。
- **方案 A：纯位置 VLA（无力输出，接常规柔顺位置刚度 $k _ {p} = 4,000\text{ N/m}$）**：模型只能靠把名义目标深度往黑板里“虚设压入” $d _ {0} = 8.0 / 4,000 = 0.002\text{ m}$（$2.0\text{ mm}$）来间接蹭出 $8\text{ N}$ 压力。
  - 当擦到左端凹陷 $\Delta z = -2.0\text{ mm}$ 处时，实际压入深度变为 $2.0 - 2.0 = \mathbf{0.0\text{ mm}}$，法向接触力跌至 **$F _ {z} = 0\text{ N}$**（板擦浮在表面完全擦不掉字迹）；
  - 当擦到右端凸起 $\Delta z = +2.0\text{ mm}$ 处时，实际强行穿透目标达 $2.0 + 2.0 = 4.0\text{ mm}$，静态顶死力飙升至 $F _ {z} = 4,000 \times 0.004 = \mathbf{16.0\text{ N} > 15.0\text{ N}}$（触发卡死打滑）！
- **方案 B：Tactile-VLA 混合力位控制**：切向令 $S _ {p, xx} = S _ {p, yy} = 1$ 精准走字迹擦拭路径，法向令 $S _ {p, zz} = 0$（即 $1 - S _ {p, zz} = 1$）。无论黑板表面在 $-2.0\text{ mm}$ 还是 $+2.0\text{ mm}$ 间如何起伏，法向位置项 $0 \cdot (\mathbf{x} _ {d, z} - z)$ 恒为零，力控环始终驱动机械臂顺应贴合板面，将实测触觉力 $F _ {\text{tac}, z}$ 稳稳锁死在 $F _ {d, z} = \mathbf{8.0\text{ N}}$。

## 关键实验与消融

以下两组核心定量结果严格核对自原论文（arXiv:2507.09160，CoRL 2025）真机接触操作评测表与语言力度接地实验表：

### 1. 真机接触富集任务与触觉思维链（CoT）成功率对比

| 真机评测任务 | $\pi _ {0}$-fast（纯视觉离散动作） | $\pi _ {0}$-base（纯视觉流匹配基线） | Tactile-VLA（无 CoT） | **Tactile-VLA-CoT** |
| :--- | :--- | :--- | :--- | :--- |
| **充电器插装（Charger Insertion）** | $25\%$ | $40\%$ | **$90\%$** | — |
| **亚毫米紧配 USB 插装（USB Insertion）** | $0\%$ | $5\%$ | **$35\%$** | — |
| **分布外高摩擦黑板擦拭（OOD Wiping）** | — | $0\%$ | $15\%$ | **$80\%$**（闭环调力重擦，$+65\text{ pts}$） |

### 2. VLM 物理力度副词常识唤醒与跨词/跨任务零样本接地（实测平均接触力）

| 测试工况与泛化层级 | 语言指令中的力度副词对 | $\pi _ {0}$-base 实测接触力（N） | **Tactile-VLA 实测接触力（N）** | 物理意义解读 |
| :--- | :--- | :--- | :--- | :--- |
| **USB 插装（已见微调副词）** | `softly` vs `hard` | $2.35\text{ N}$ vs $2.72\text{ N}$（无区分） | **$0.51\text{ N}$ vs $2.57\text{ N}$**（拉开 $5.0\times$） | 纯视觉基线对轻重指令完全麻木，Tactile-VLA 精准控力 |
| **USB 插装（未见同义词零样本泛化）** | `gently` vs `firmly` | 粘连无区分 | **$0.75\text{ N}$ vs $1.98\text{ N}$**（拉开 $2.6\times$） | 自动利用 VLM 语言嵌入邻近性泛化至未见同义词 |
| **充电器插装（跨任务零样本控力迁移！）** | `softly` vs `hard`（**该任务训练期零力度副词标注**） | 粘连无区分 | **$4.68\text{ N}$ vs $9.13\text{ N}$**（自适应放大物理量纲） | 自动理解“插大充电头所需的轻/重绝对牛顿数高于插小 USB” |

## 失效边界与工程代价

1. **视触觉硅胶粘弹性迟滞（Hysteresis）导致力反演静态零漂**：混合力位控制器的力反馈源 $\mathbf{F} _ {\text{tac}}$ 并非来自昂贵金属应变片六维力传感器，而是由指尖光学胶体形变图像回归得到。硅胶在连续高负载（如 $>10\text{ N}$）挤压与温度升高后会出现恢复滞后与表面磨损，若不在每次松开夹爪的空载间隙动态校准零点，残留的“虚假接触力读数”会诱发机械臂在空中异常后缩。
2. **正交选择矩阵 $\mathbf{S} _ {p}$ 面对任意未知三维曲面接触时对坐标对准敏感**：桌面擦黑板或垂直插拔的接触法向轴先验明确；但若在杂乱环境中擦拭一个倾斜角度未知的球面茶壶，一旦局部接触法向估计偏斜，力控轴与切向运动轴不再严格正交，就会产生物理耦合打滑或卡顿。
3. **CoT 语言推理步的实时性折中**：`Tactile-VLA-CoT` 在自回归解码自然语言诊断链时会带来数百毫秒的推理停顿，因此只能作为分段检查点（如擦完一笔后停顿审视）按需触发，不能嵌入 $50\text{ Hz}$ 连续伺服帧内步步运行。

## 技术谱系与导读关联

- **直接基座与横向升级**：控制主干直接脱胎于流匹配通用动作基座 [π0](/papers/pi0/)，数采形态扩展自手持 UMI 体系；相比仅输出位姿微调量的 [TLA](/papers/tla-tactile-language-action/)，Tactile-VLA 往前迈出了“显式输出物理期望牛顿力 + 正交混合力位控制 + 唤醒 VLM 跨任务力度副词常识”的关键一步。
- **上游触觉编码基石**：双指视触觉信号的表示设计受益于 [VisGel](/papers/touch-vision-cross-modal/) 与 [Sparsh](/papers/sparsh/) 奠定的高分辨率光学形变表征路线。
- **导读位置**：详见 [多模态感知导读](../guide/ch18-multimodal.md) 与 [OpenVLA / VLAS / MLA 导读](../guide/ch12-openvla-vlas-mla.md)。

## 原文信息

- **论文标题**：Tactile-VLA: Unlocking Vision-Language-Action Models' Physical Knowledge for Tactile Generalization
- **作者团队**：Tsinghua University / UESTC / Shanghai Jiao Tong University 等联合团队（J. Huang 等）
- **发表会议**：CoRL 2025（arXiv:2507.09160）
- **链接**：[https://arxiv.org/abs/2507.09160](https://arxiv.org/abs/2507.09160)
