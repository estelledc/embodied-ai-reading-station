---
title: OpenHelix
slug: openhelix
topic: vla
difficulty: ⭐⭐⭐
status: deep-read
来源: 'https://arxiv.org/abs/2505.03912'
venue: arXiv
year: 2025
era: frontier
num: 152
generated_at: 2026-07-01T00:00:00.000Z
---

# OpenHelix：双系统快慢异步 VLA 的七维设计空间实证与低成本开源基线

## 一句话总结（TL;DR）

对标工业界闭源双系统架构（Figure Helix），OpenHelix 将“高层慢脑 MLLM + 底层快手动作策略”归纳为七维耦合设计空间并在 CALVIN / CALVIN-D / CALVIN-E 上逐项消融，证实“冻结 LLaVA-7B 配合单 `<ACT>` 词元提示微调（Prompt Tuning）+ 剔除限制泛化的 CLIP 损失 + 线性投影预对齐 + 强制慢脑直接回归动作的辅助监督 + 预训练 3D Diffuser Actor 异步执行”为高性价比最优配方，在 CALVIN ABC→D 取得 3.45 平均完成长度，且慢脑更新间隔拉大至 60 步性能几乎零衰减。

## 场景与核心痛点

当桌面上的目标滑块或水杯正在匀速移动（动态场景），而人类又下达语义多变的自然语言指令（如换用生僻同义词描述目标）时，机器人必须同时满足**开放词汇深度语义理解**与 **20–50 Hz 高频三维闭环反应**两项互斥指标。此前三类技术路线均在此处碰壁：

1. **单体大 VLA 推理迟缓、动态场景失稳**：以 [RT-2](/papers/rt-2/)、[OpenVLA](/papers/openvla/) 为代表的 7B 单体模型让庞大的语言主干直接包办每步动作生成，单卡控制频率仅 3–6 Hz，难以跟上动态目标；而单系统多帧融合模型 [RoboFlamingo](/papers/roboflamingo/) 虽然在静态 CALVIN 任务上能达到 100% 单步成功率，但在目标物体发生平移或圆周运动的 **CALVIN-D** 动态环境中，由于依赖前 6 帧历史隐状态平滑，动态偏移导致隐特征失配，成功率在全部四种运动轨迹下**直接崩塌至 0%**。
2. **纯三维扩散策略精于几何控制却缺乏语义泛化**：以 [Diffusion Policy](/papers/diffusion-policy/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/) 及 3D Diffuser Actor（3DDA）为代表的专用策略结合深度点云，高频空间轨迹极准，但前端仅靠冻结的小文本编码器（如 CLIP Text Encoder）读指令，遇到超出训练模板的复杂改写句式（如 **CALVIN-E** 富语言基准）或多模态视觉推理时迅速失效。
3. **快慢双系统设计空间混沌且工业方案闭源**：工业界（如 Figure Helix、[π0](/papers/pi0/)）纷纷转向“System 2 慢思考 VLM + System 1 快反射动作头”的双系统异步耦合，但核心桥接细节未完全公开；早期学术双系统尝试各自拍脑袋选型且暗藏负优化——例如先驱工作 **LCB** 用 LoRA 微调 LLaVA 并额外施加 **CLIP Loss** 强迫慢脑输出的隐变量贴近原始文本 CLIP 嵌入，结果反而把隐变量锁死在训练集见过的文本分布内，彻底抵消了引入多模态大模型做视觉-语言泛化的初衷；RoboDual 与 HiRT 则分别从零训练快手或采用粗放池化特征，缺乏公平对照告诉社区“到底哪几个旋钮真正决定双系统成败”。

## 方法拆解

OpenHelix 先将任意双系统 VLA 形式化拆解为 **7 个正交设计维度**：(1) 慢脑 MLLM 选型；(2) 快手策略选型；(3) 跨系统 Latent 隐表征形态；(4) 慢脑微调策略（冻结 / 全量微调 / LoRA / Prompt Tuning）；(5) 快手初始化策略（从零训练 vs 预训练微调）；(6) 双系统整合桥接与对齐损失（预对齐、CLIP Loss、辅助任务）；(7) 异步调用步长比 $\Delta$。在固定标准化底座后，论文重点针对通用性最强的维度 (4)(5)(6)(7) 给出经实证筛选的 **OpenHelix** 架构。

### 1. 张量级输入 → System 2（慢脑）→ 线性投影桥 → System 1（快手）→ 异步输出链路

```text
【System 2 慢脑：低频异步运行（每 Δ 个环境步触发 1 次，默认 Δ = 10，最大可拉至 Δ = 60）】
当前第三视角 RGB 图像 I_t [H, W, 3] + 自然语言指令词元 + 末尾追加可学习特殊词元 <ACT>
   │
   ▼ LLaVA-7B (1.0) 多模态大模型 (7B 主干参数 100% 冻结，仅训练新增 <ACT> 词元嵌入与对应输出行)
   │ 提取最后一层 <ACT> 位置的隐状态向量
   ▼
高层语义目标隐向量 z_t^{<ACT>} [4096]
   ├──► [仅训练期启用] 辅助动作预测头 (轻量 MLP) ──► 直接回归即时平移 â_l [3]、旋转 â_r、夹爪 â_g [1]
   │    (强迫冻结的 LLaVA 注意力真实提取视觉空间线索，推理期零开销裁撤)
   │
   └──► 跨系统线性投影桥 W_proj [512 × 4096] (经 2000 步冻结两端 Pre-alignment 预对齐)
          │ 降维输出连续条件向量 c_t [512] (直接替换 3DDA 原生冻结 CLIP 文本编码器输出)
          ▼ (写入异步共享缓存，供快手连续读取 Δ 步)

【System 1 快手：高频实时闭环（每步均运行，约 20–50 Hz 级局部响应）】
实时多视角 RGB + 深度反投影三维点云特征 P_{t+δ} [N_pts, d_3d] + 本体状态 s_{t+δ} + 缓存条件 c_t [512]
   │
   ▼ 预训练 3D Diffuser Actor (3DDA, 加载第 65,000 步预训练权重初始化, 三维相对位置交叉注意力去噪)
   │
   ▼
连续 7-DoF 机械臂末端动作块 [T_chunk, 7] (三维末端位置 + 三维旋转 + 夹爪开合)
```

四大核心机制的工程与数学动因如下：

1. **System 2 极简提示微调（Prompt Tuning）保泛化**：不在下游有限的仿真机器人轨迹上全量微调或 LoRA 微调 [LLaVA](/papers/llava/) 的 7B 权重（全量微调虽然在同分布测试集上能刷高分，但会严重损毁互联网预训练赋予的开放词汇泛化力，在 CALVIN-E 富语言改写指令上退化）。OpenHelix 仅在 LLaVA 词表末尾扩充一个 `<ACT>` 专用词元，**冻结其余全部 7B 参数，只更新 `<ACT>` 对应的输入/输出词嵌入向量**，用不到一万个慢脑侧可训参数提取 4096 维高层目标向量 $\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle} \in \mathbb{R} ^ {4096}$。
2. **两阶段投影桥预对齐（Pre-alignment）与废除 CLIP Loss**：单层线性投影 $\mathbf{W} _ {\text{proj}} \in \mathbb{R} ^ {512 \times 4096}$ 将 $\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle}$ 映射为 $\mathbf{c} _ {t} \in \mathbb{R} ^ {512}$，完全取代 3D Diffuser Actor 原有的文本编码器，实现高带宽连续特征通信。由于快手加载了第 65,000 步的预训练 3DDA 权重，若初始随机初始化的 $\mathbf{W} _ {\text{proj}}$ 直接与两端联合训练，剧烈失配的条件向量会冲垮预训练快手；因此必须**先冻结慢脑 `<ACT>` 与快手主体，单独预训练投影层 2,000 步（Pre-alignment）**，再进入 100,000 步联合微调，且**彻底取消 LCB 的 CLIP 文本拉近损失**，允许 $\mathbf{c} _ {t}$ 自由携带视觉场景空间信息。
3. **辅助动作回归任务（Auxiliary Task）根治慢脑“敷衍”**：实证发现，若仅靠下游强大的 3D 扩散快手通过反向传播间接训练 `<ACT>` 词元，慢脑极易“偷懒”——退化为只把文本指令粗略编码、完全不看当前图像（加慢脑相对纯快手 Avg. Len 仅从 3.27 微动到 3.30）。为此 OpenHelix 在训练期给 $\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle}$ 单独加挂一个轻量辅助 MLP 头，强制仅凭该向量直接预测当前目标动作的三维平移 $\mathbf{a} _ {l}$、旋转 $\mathbf{a} _ {r}$ 与夹爪开合 $a _ {g}$，逼迫 `<ACT>` 注意力头真正融合视觉与语言做空间推理。
4. **预训练 3DDA 快手与异步周期 $\Delta$ 解耦**：System 1 采用在三维点云场景表征上做相对位置交叉注意力去噪的 **3D Diffuser Actor**（预训练初始化单任务成功率 96%，显著优于从零训练的 89%）。部署时慢脑每 $\Delta$ 个控制步才刷新一次 $\mathbf{c} _ {t}$，期间快手基于实时点云高频闭环纠偏。

### 2. 核心公式与双系统异步周期时延手算算例

**（1）跨系统桥接、慢脑辅助监督与双系统联合训练目标**

设慢脑 MLLM $f _ {\phi}$ 在输入图像 $\mathbf{I} _ {t}$、指令 $\ell$ 与 `<ACT>` 词元后提取隐状态 $\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle} \in \mathbb{R} ^ {4096}$，经线性投影桥映射为快手条件 $\mathbf{c} _ {t} \in \mathbb{R} ^ {512}$：

$$\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle} = f _ {\phi}\left(\mathbf{I} _ {t}, \ell, \langle\text{ACT}\rangle\right), \quad \mathbf{c} _ {t} = \mathbf{W} _ {\text{proj}} \, \mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle} + \mathbf{b} _ {\text{proj}}$$

训练期辅助 MLP 头 $h _ {\psi}(\mathbf{z} _ {t} ^ {\langle\text{ACT}\rangle}) = (\hat{\mathbf{a}} _ {l}, \hat{\mathbf{a}} _ {r}, \hat{a} _ {g})$ 直接回归即时末端平移、旋转与夹爪二值状态（二元交叉熵 $\text{BCE}$），与快手三维条件扩散去噪损失 $\mathcal{L} _ {\text{3DDA}}$ 加权构成总目标：

$$\mathcal{L} _ {\text{aux}}(\phi _ {\langle\text{ACT}\rangle}, \psi) = w _ {l} \left\lVert \mathbf{a} _ {l} - \hat{\mathbf{a}} _ {l} \right\rVert _ {1} + w _ {r} \left\lVert \mathbf{a} _ {r} - \hat{\mathbf{a}} _ {r} \right\rVert _ {1} + w _ {g} \, \text{BCE}\left(a _ {g}, \hat{a} _ {g}\right)$$

$$\mathcal{L} _ {\text{total}} = \mathcal{L} _ {\text{3DDA}}\left(\theta, \mathbf{W} _ {\text{proj}}, \phi _ {\langle\text{ACT}\rangle}; \mathbf{P} _ {t}, \mathbf{c} _ {t}\right) + \lambda \cdot \mathcal{L} _ {\text{aux}}\left(\phi _ {\langle\text{ACT}\rangle}, \psi\right)$$

其中 $\phi _ {\langle\text{ACT}\rangle}$ 仅代表新增 `<ACT>` 词元的少量可训练嵌入参数（其余 $\phi$ 冻结），$\mathbf{P} _ {t}$ 为 RGB-D 反投影三维点云特征，超参 $\lambda \in [0.1, 1.0]$ 控制辅助推理强度。

**（2）最小手算算例：同步阻塞 vs 异步双环控制频率与可训参数账本**

1. **同步与异步（$\Delta = 1, 10, 60$）实时控制频率对比**：
   - 设在常规单 GPU 工作站上，System 2（LLaVA-7B）完成一次图文编码前向传播耗时 $\tau _ {2} = 220\text{ ms}$（若单独做同步闭环，上限仅 $4.55\text{ Hz}$），System 1（3D Diffuser Actor）完成一次三维点云特征提取与快速扩散去噪耗时 $\tau _ {1} = 35\text{ ms}$（独立运行可达 $1000 / 35 \approx 28.57\text{ Hz}$）。
   - **同步串行模式（$\Delta = 1$，每步都等慢脑）**：单步总延迟 $\tau _ {\text{sync}} = \tau _ {2} + \tau _ {1} = 220 + 35 = 255\text{ ms}$，系统等效控制频率被慢脑拖垮至 $1000 / 255 \approx 3.92\text{ Hz}$。
   - **单卡分时异步模式（默认 $\Delta = 10$）**：每 10 个控制步仅调用 1 次 LLaVA-7B，其余 9 步直接复用缓存的 $\mathbf{c} _ {t}$。10 步累计耗时为 $1 \times 220 + 10 \times 35 = 570\text{ ms}$，单步均摊耗时降至 $57.0\text{ ms}$，等效控制频率跃升至 $1000 / 57.0 \approx 17.54\text{ Hz}$（**提速 $4.47$ 倍**）；当拉大到 $\Delta = 60$（整个子任务 60 步窗口仅开头算 1 次慢脑）时，60 步均摊单步耗时仅 $(220 + 60 \times 35) / 60 \approx 38.67\text{ ms}$（达 **$25.86\text{ Hz}$**，逼近纯快手极限），而 CALVIN Avg. Len 仅从 $3.45$ 轻微波动至 $3.44$。
   - **云边异构双进程并行模式**：若将冻结的 LLaVA-7B 置于局域网服务器独立线程（约 $4.5\text{ Hz}$ 持续异步刷新缓存），本地边缘卡专跑 3DDA，则底层控制环可恒定锁死在 **$28.57\text{ Hz}$** 零阻塞运行，通信负载仅需每次传输一个 $512 \times 2\text{ B} = 1\text{ KB}$ 的 `fp16` 条件向量 $\mathbf{c} _ {t}$。
2. **极简可训接口参数账本**：慢脑侧新增 1 个 `<ACT>` 词元（输入 embedding + 输出 head 行向量共 $2 \times 4096 = 8{,}192$ 参数），跨系统线性投影层 $\mathbf{W} _ {\text{proj}}, \mathbf{b} _ {\text{proj}}$ 共 $4096 \times 512 + 512 = 2{,}097{,}664$ 参数——整个慢脑与跨系统桥接的可训参数合计仅 **约 $2.11\text{ M}$**，不足 LLaVA-7B（约 $7000\text{ M}$）的 **$0.03\%$**。

## 关键实验与消融

### 1. CALVIN-D 动态移动场景：单系统崩溃 vs 三维双系统鲁棒性（原文 Table 2）

在本文构建的动态增强基准 **CALVIN-D**（被操作目标沿静止 Static、左移 Left、前移 Forward、对角移动 Diagonal、圆周运动 Circle 五种轨迹动态运动）上，对比代表性单系统 VLA [RoboFlamingo](/papers/roboflamingo/) 与三维双系统组件：

| 模型架构 | 系统形态 | Static（静态） | Left（左移） | Forward（前移） | Diagonal（对角） | Circle（圆周） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **[RoboFlamingo](/papers/roboflamingo/)** | 单系统多帧历史隐状态 | **100%** | **0%** | **0%** | **0%** | **0%** |
| **3DDA / OpenHelix 快手体系** | 3D 点云高频闭环双系统底座 | 82% | **84%** | **46%** | **67%** | **80%** |

该表直观解释了为什么动态操作必须走向双系统：依赖多帧序列压入单个大模型的架构一旦遭遇物体实时位移，时序特征立即失准归零；而由高频 3D 扩散快手实时读取当前三维点云闭环追踪，即使目标做圆周运动仍能维持 80% 成功率。

### 2. 慢脑微调策略 × CLIP Loss 交叉消融（原文 Table 4，CALVIN ABC→D）

在标准 [CALVIN](/papers/calvin/) `ABC → D` 零样本环境迁移长程基准（连续完成 1 至 5 个任务成功率 % 及平均长度 Avg. Len，满分 5.0）上，严格对照慢脑三种训练策略与是否保留 LCB 式 CLIP Loss：

| 慢脑（LLaVA-7B）训练策略 | 是否加 CLIP Loss | 连续 1 步 | 连续 2 步 | 连续 3 步 | 连续 4 步 | 连续 5 步 | Avg. Len ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full Fine-tuning（全量微调 7B） | 有 | **96%** | **83%** | **68%** | 58% | **48%** | **3.53** |
| Full Fine-tuning（全量微调 7B） | 无 | 88% | 72% | 56% | 46% | 30% | 3.13 |
| Frozen（纯冻结提取原词元） | 有 | 94% | 80% | 64% | 51% | 41% | 3.30 |
| Frozen（纯冻结提取原词元） | 无 | 90% | 74% | 61% | 54% | 40% | 3.33 |
| Prompt-tuning（仅训 `<ACT>`） | 有 | 94% | 78% | 62% | 52% | 42% | 3.28 |
| **Prompt-tuning（OpenHelix 采用）** | **无** | **94%** | **77%** | **67%** | **60%** | **47%** | **3.45** |

配合原文 **Table 3**（快手预训练微调单任务成功率 **96%** vs 从零训练 **89%**）与 **Table 5（CALVIN-E 富语言改写泛化测试）**，可以读出两条极具工程指导价值的规律：
- 虽然全量微调 + CLIP Loss 在标准模板指令下刷出 3.53，但训练 7B 全量参数代价高昂且改写了原语言空间，迁移到语句复杂多变的 **CALVIN-E** 时泛化显著受损；
- 在冻结主干的 **Prompt-tuning** 下，**去掉 CLIP Loss 反而从 3.28 跃升至 3.45**（第 4、5 步长程成功率分别涨 +8、+5 个百分点），证实去掉死板的文本 CLIP 约束才能释放多模态隐特征对开放语义（CALVIN-E）与空间上下文的表达力。

### 3. 逐组件叠加与异步步长 $\Delta$ 消融（CALVIN ABC→D）

| 系统配置演进 | 连续 1 步 | 连续 2 步 | 连续 3 步 | 连续 4 步 | 连续 5 步 | Avg. Len ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ① 仅底层快手（预训练 3D Diffuser Actor） | 92.2% | 78.7% | 63.9% | 51.2% | 41.2% | 3.27 |
| ② + LLaVA-7B 慢脑（Prompt-tuning，无辅助任务） | 92.2% | 79.2% | 65.0% | 52.9% | 40.9% | 3.30 |
| ③ **+ 慢脑辅助动作预测任务 + 异步（$\Delta = 10$）** | **93.3%** | **81.8%** | **67.9%** | **56.6%** | **46.0%** | **3.45** |
| ④ **+ 慢脑辅助动作预测任务 + 极低频异步（$\Delta = 60$）** | 92.8% | 79.7% | 67.5% | **57.3%** | **46.9%** | **3.44** |

对比 ② 与 ③ 可见：**没有辅助任务时，把 7B 大模型接上去几乎是无效装饰（3.27 → 3.30）；加上辅助任务逼迫慢脑从 `<ACT>` 直接预测动作后，Avg. Len 才实质性跳涨至 3.45（连续 5 步成功率提升 +5.1 个百分点）**。

## 失效边界与工程代价

1. **慢脑对动态视觉变化“迟钝”的深层隐患**：异步间隔从 $\Delta = 1$ 拉大到 $\Delta = 60$（整个子任务期间慢脑几乎不再看新画面）而性能仅相差 0.01（3.45 vs 3.44），论文作者坦诚指出这是一把双刃剑——工程上它允许慢脑以极低频率跑在远端服务器，但也暴露出**当前冻结 MLLM 提取的 `<ACT>` 隐向量实质上仍以静态语义目标编码为主，尚未真正做到随视觉环境突变做高频动态重规划**。
2. **底层快手强依赖精确深度相机与三维点云标定**：System 1 采用的 3D Diffuser Actor 必须吃带精确内外参标定的 RGB-D 反投影点云。在真机部署中，遇到透明玻璃器皿、高反光金属表面导致的深度空洞，或机械臂长期震动引起的手眼标定外参漂移，底层 3D 扩散精度会直接受损。
3. **纯仿真评测边界**：本文全部定量消融均在 CALVIN、CALVIN-D 与 CALVIN-E 仿真基准上完成（真机评测留待项目后续开源迭代），尚未计入真实物理世界中的无线网络传输抖动、非刚性接触摩擦与多相机硬件时间戳不同步代价。
4. **单 `<ACT>` 瓶颈与早期底座限制**：为与先驱工作 LCB 保持严格公平对齐，实验固定采用较早的 LLaVA-1.0 与单个 512 维投影向量通信，尚未充分探索多词元空间特征图桥接以及 Qwen2.5-VL 等新一代底座的上限。

## 技术谱系与导读关联

- **双系统家族坐标**：直接对标工业界闭源双系统 Figure Helix 与 [π0](/papers/pi0/) / [π0.5](/papers/pi05/)，系统综述并改良了学术界早期双系统 LCB、RoboDual 与 HiRT，并与同期探索快慢协同路由的 [Fast-Slow VLA](/papers/fast-slow-vla/) 互为印证。
- **子模块溯源**：System 2 慢脑基于 [LLaVA](/papers/llava/)（详见 [Ch09：BLIP-2 与 LLaVA](../guide/ch09-blip2-llava.md)）；System 1 快手基于 3D Diffuser Actor，与 [Diffusion Policy](/papers/diffusion-policy/)、[3D Diffusion Policy](/papers/3d-diffusion-policy/) 一脉相承（详见 [Ch13：扩散策略](../guide/ch13-diffusion-policy.md)）；早期用自然语言文本而非连续隐向量做双层交接的鼻祖则是 [SayCan](/papers/saycan/) 与 [Code as Policies](/papers/code-as-policies/)。
- **站内导读跳转**：本文是 [Ch12：OpenVLA 与 VLA 从单体走向分层架构](../guide/ch12-openvla-vlas-mla.md) 的核心实证读物——可先读 [OpenVLA](/papers/openvla/) 理解单体 7B 延迟痛点，再读本文掌握“接口预对齐 + Prompt Tuning + 辅助任务”双系统桥接法则。

## 原文信息

- **论文标题**：OpenHelix: A Short Survey, Empirical Analysis, and Open-Source Dual-System VLA Model for Robotic Manipulation
- **发表年份**：2025（arXiv 预印本）
- **arXiv 链接**：[https://arxiv.org/abs/2505.03912](https://arxiv.org/abs/2505.03912)
- **项目主页**：[https://openhelix-robot.github.io/](https://openhelix-robot.github.io/)
- **开源代码**：[https://github.com/OpenHelix-robot/OpenHelix](https://github.com/OpenHelix-robot/OpenHelix)

```bibtex
@article{cui2025openhelix,
  title   = {OpenHelix: A Short Survey, Empirical Analysis, and Open-Source Dual-System VLA Model for Robotic Manipulation},
  author  = {Cui, Can and Ding, Pengxiang and Song, Wenxuan and Bai, Shuanghao and Tong, Xinyang and Ge, Zirui and Suo, Runze and Zhou, Wanqi and Liu, Yang and Jia, Baozhu and Zhao, Han and Huang, Siteng and Wang, Donglin},
  journal = {arXiv preprint arXiv:2505.03912},
  year    = {2025}
}
```
