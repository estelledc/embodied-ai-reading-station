# Ch22: 具身操作实战指南——从 MuJoCo 仿真闭环到 VLA 微调与评测

> Part 6: 横切主题与实战
> 前置章节：[Ch21: 数据集全景——Open X-Embodiment / DROID / BridgeData V2 / LIBERO](ch21-datasets.md)
> [返回目录](README.md)

---

## 22.1 具身操作全栈工程闭环：多速率时钟域与信号流

读懂 [Ch08](ch08-clip.md)–[Ch21](ch21-datasets.md) 的论文原理只是起点；当你真正动手搭建一套能完成“看双路相机 + 听语言指令 + 闭环抓取放置”的操作机器人系统（无论在 MuJoCo 仿真器里还是在 Franka / ALOHA 真机上）时，决定成败的往往不是把 Transformer 换个注意力变体，而是**多速率时钟对齐、运动学坐标系约定、数据归一化统计量绑定与动作块衔接**这四根工程支柱。

一套标准的现代具身操作闭环系统由**四个跨数量级频率的时钟层**串接而成：

```
[L1 视觉与语义策略层: 5 ~ 30 Hz (周期 33 ~ 200 ms)]
   输入: 第三视角 RGB + 腕部 RGB (224×224×3, uint8) + 语言指令 + 本体状态 q_t / T_ee
   模型: OpenVLA (7B) / π_0 (3.3B) / Diffusion Policy (~120M)
   输出: 归一化动作块 â_{t : t+K-1} ∈ [-1, +1]^{K × d_act}  ──► 按训练集 q01/q99 反归一化为物理量 a
          │
          ▼
[L2 动作块缓冲与时序集成层: 20 ~ 50 Hz (控制周期 Δt_ctrl = 20 ~ 50 ms)]
   处理: 延迟帧丢弃补偿 + 滚动视野截断 (执行前 T_a 步) 或 指数时间加权集成 (Temporal Ensembling)
   输出: 当前控制步平滑参考指令 a_cmd(t)  (6D 末端位姿增量 Δx 或 关节角目标 q_des)
          │
          ▼
[L3 运动学与操作空间控制层: 100 ~ 500 Hz]  (若策略直接输出关节目标角则跳过逆运动学)
   处理: 阻尼最小二乘微分逆运动学 (DLS-IK) 或 操作空间阻抗控制 (OSC) + 零空间肘部约束
   输出: 各关节目标位置/速度 (q_des, q̇_des) 或 前馈补偿力矩 τ_ff
          │
          ▼
[L4 底层电机伺服 / 物理接触积分层: 500 ~ 1000 Hz (步长 Δt_sim = 1 ~ 2 ms)]
   处理: 关节 PD 控制律 τ = K_p (q_des - q) - K_d q̇ + g(q)  ──► 真实电机驱动器 / MuJoCo mj_step()
```

### 22.1.1 物理积分步长与策略控制频率的耦合算例

在 MuJoCo 3.x（官方 C++/Python 绑定 `pip install mujoco`，注意早年的 `mujoco-py` 已彻底废弃且 API 不兼容）中，刚体接触求解器（见 [Ch17](ch17-sim-to-real.md) §17.2.2）需要极小的时间步长 $\Delta t _ {\text{sim}}$ 才能防止夹爪高速夹紧刚性方块时数值爆炸或深陷穿模，典型设定为 **$\Delta t _ {\text{sim}} = 0.002\text{ s}$（$500\text{ Hz}$）**。

但视觉策略绝不应该以 $500\text{ Hz}$ 运行——相邻 $2\text{ ms}$ 的图像几乎完全静止，且单步动作增量只有几十微米，完全淹没在噪声里。工程上通过固定**物理子步数（Control Decimation / `n_substeps`）**将两个时钟域解耦：

$$\Delta t _ {\text{ctrl}} = N _ {\text{sub}} \cdot \Delta t _ {\text{sim}}, \quad f _ {\text{ctrl}} = \frac{1}{\Delta t _ {\text{ctrl}}}$$

- **桌面精细单臂操作（如 LIBERO / Franka-DROID）**：取 $\Delta t _ {\text{sim}} = 0.002\text{ s}$，设 $N _ {\text{sub}} = 25$（或 $33$），即策略每给出 $1$ 次控制目标，底层保持该目标连续调用 $25$ 次 `mujoco.mj_step(model, data)`，对应策略控制频率 **$f _ {\text{ctrl}} = 20\text{ Hz}$（$\Delta t _ {\text{ctrl}} = 50\text{ ms}$）** 或 **$15\text{ Hz}$**；
- **双臂灵巧快速操作（如 ALOHA）**：取 $N _ {\text{sub}} = 10$，对应策略控制频率 **$f _ {\text{ctrl}} = 50\text{ Hz}$（$\Delta t _ {\text{ctrl}} = 20\text{ ms}$）**。

**阻塞仿真 vs. 非阻塞真机的第一条红线**：在仿真器里，`env.step()` 会乖乖停住物理世界等你花 $150\text{ ms}$ 跑完 7B 模型推理；而在真机上，重力与惯性一毫秒都不会停——如果你按 $20\text{ Hz}$（$50\text{ ms}$ 周期）采集了示范数据，真机部署时单步阻塞推理却耗时 $200\text{ ms}$（实际退化为 $5\text{ Hz}$），系统等效开环延迟放大 $4$ 倍，轻则轨迹严重过冲振荡，重则完全抓空。因此：**单步自回归 VLA 必须配匹配其推理吞吐的低频控制器（如 $5\text{ Hz}$）或量化/并行解码加速，高频控制（$20 \sim 50\text{ Hz}$）必须采用一次推理吐出未来 $1 \sim 2\text{ s}$ 轨迹的动作块（Action Chunking）机制！**

---

## 22.2 状态动作空间选型与 MuJoCo 3.x 最小闭环实现

### 22.2.1 末端笛卡尔控制（EEF IK / OSC）vs. 关节位置控制（Joint Position）

搭建环境与采集数据前，你必须拍板的第一个架构决策是**策略网络到底输出末端六维位姿，还是直接输出各关节角度**。两者的物理特性与适用边界截然不同：

| 对比维度 | **末端执行器笛卡尔控制（EEF Pose + IK / OSC）** | **关节位置空间控制（Joint Position + PD）** |
|---------|---------------------------------------------|------------------------------------------|
| **动作向量定义** | 单臂 $7\text{D}$：$[\Delta x, \Delta y, \Delta z, \Delta r_x, \Delta r_y, \Delta r_z, g]$（相对增量或绝对 $SE(3)$ 6D 旋转） | 单臂 $8\text{D}$（7 关节 + 1 夹爪）或双臂 $14\text{D}$ 目标关节角 $q _ {\text{des}}$ |
| **样本效率与视觉对齐** | **高**：相机里的“杯子在夹爪左边 $5\text{ cm}$”直接线性对应动作 $\Delta y > 0$，无需网络隐式拟合复杂的非线性正逆运动学三角函数 | **较低**：手眼空间位移需经全套连杆雅可比映射，通常需配合动作块（ACT / Diffusion / $\pi_0$）与本体关节输入 $q_t$ 才能学准 |
| **跨机器人形态迁移** | **友好**：不同品牌 6-DoF/7-DoF 机械臂共享同一三维末端空间（OXE、OpenVLA、DROID 主推接口） | **困难**：强绑定具体机器人的自由度排列、零位定义与连杆臂长 |
| **运动学奇异与工作空间边界** | **存在奇异死穴**：手臂完全伸直或腕关节共线时雅可比矩阵秩亏，伪逆算出的关节角速度剧烈跳变；7-DoF 冗余肘部可能在零空间乱飘撞到侧面障碍 | **完全无奇异点解算崩溃**：有界关节角目标送入电机底层 PD 恒连续良定，全身姿态完全可控（适合狭小柜内与双臂防自撞） |
| **遥操作采集硬件匹配** | 天然适配 **VR 手柄（Quest 2/3）、3D SpaceMouse、UMI 手持夹爪** | 天然适配 **ALOHA / GELLO 同构主从遥操作臂**（主臂编码器直读关节角，零 IK 解算损耗，高达 $50\text{ Hz}$） |

**关节误差杠杆放大算例**：为什么关节空间控制对回归精度极其挑剔？设机械臂有效伸展臂长 $L = 0.75\text{ m}$，若策略对肩部基座关节角的预测出现区区 $\delta q = 0.02\text{ rad}$（仅 $1.15^\circ$）的量化或回归偏差，传递到末端夹爪的弧长位置误差高达 $\delta x \approx L \cdot \delta q = 0.75 \times 0.02 = \mathbf{1.5\text{ cm}}$——足以让毫米级插拔或捏薄片直接失败！这也是关节空间控制很少使用粗粒度 256-bin 离散分词，而几乎清一色搭配连续 L1 + Transformer（ACT）、扩散（Diffusion Policy）或流匹配（$\pi_0$）动作专家的原因。

### 22.2.2 阻尼最小二乘微分逆运动学（DLS-IK）与 MuJoCo 3.x 双相机闭环代码

当策略输出末端三维平移增量 $\Delta \mathbf{p} \in \mathbb{R}^3$ 与轴角旋转增量 $\Delta \boldsymbol{\omega} \in \mathbb{R}^3$（拼成六维末端旋量 $\Delta \mathbf{x} = [\Delta \mathbf{p}; \Delta \boldsymbol{\omega}] \in \mathbb{R}^6$）时，切勿直接对几何雅可比矩阵 $J(q) \in \mathbb{R}^{6 \times n_q}$ 求普通伪逆 $J^{\dagger} = J^{\top}(J J^{\top})^{-1}$——一旦机械臂靠近工作空间边缘伸直，$\sigma _ {\min}(J) \to 0$ 会算出天文数字般的关节跳变。工业标准做法是采用带阻尼系数 $\lambda \in [0.01, 0.1]$ 与零空间姿态回归项的**阻尼最小二乘逆运动学（Damped Least Squares IK）**：

$$J^{\sharp}(q) = J^{\top} \left( J J^{\top} + \lambda^2 I_6 \right)^{-1}, \quad \Delta q = J^{\sharp}(q) \, \Delta \mathbf{x} + \left( I _ {n_q} - J^{\sharp}(q) J(q) \right) k _ {\text{null}} \left( q _ {\text{home}} - q \right)$$

其中第二项零空间投影 $\left(I - J^{\sharp} J\right)$ 在完全不干扰末端六维轨迹精度的前提下，将 7-DoF 机械臂的冗余肘部柔和拉向舒适自然姿态 $q _ {\text{home}}$。

下面给出基于原生 **MuJoCo 3.x** 的完整闭环控制与双视角离屏渲染骨架代码（可对接任意 `robosuite` 或自定义 MJCF 机械臂场景）：

```python
import numpy as np
import mujoco


class MuJoCoManipulationLoop:
    """MuJoCo 3.x 标准双视角 (第三视角 + 腕部) 阻尼最小二乘 IK 闭环环境封装"""

    def __init__(self, xml_path: str, eef_site_name: str = "gripper0_grip_site",
                 arm_joint_names: list[str] = None, gripper_actuator_id: int = 7,
                 sim_dt: float = 0.002, ctrl_hz: int = 20, img_hw: tuple[int, int] = (224, 224)):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.model.opt.timestep = sim_dt
        self.data = mujoco.MjData(self.model)
        self.n_substeps = int(round(1.0 / (sim_dt * ctrl_hz)))
        self.renderer = mujoco.Renderer(self.model, height=img_hw[0], width=img_hw[1])

        self.eef_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, eef_site_name)
        if arm_joint_names is None:
            arm_joint_names = [f"robot0_joint{i}" for i in range(1, 8)]
        self.qpos_idx = np.array([self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in arm_joint_names])
        self.dof_idx = np.array([self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in arm_joint_names])
        self.q_home = np.array([0.0, -0.56, 0.0, -2.42, 0.0, 1.86, 0.79])
        self.gripper_act_id = gripper_actuator_id

    def get_observation(self) -> dict[str, np.ndarray]:
        """提取 RGB 图像 (H, W, 3) uint8 与本体感受 (注意 MuJoCo 四元数原生顺序为 w, x, y, z!)"""
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="agentview")
        rgb_third = self.renderer.render().copy()       # mujoco.Renderer 已自动修正 OpenGL 上下翻转，输出正立 RGB
        self.renderer.update_scene(self.data, camera="robot0_eye_in_hand")
        rgb_wrist = self.renderer.render().copy()

        eef_pos = self.data.site_xpos[self.eef_site_id].copy()
        eef_mat = self.data.site_xmat[self.eef_site_id].reshape(3, 3)
        eef_quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(eef_quat_wxyz, eef_mat.flatten())

        return {
            "rgb_third": rgb_third,                     # (224, 224, 3) uint8, RGB 通道顺序
            "rgb_wrist": rgb_wrist,                     # (224, 224, 3) uint8, RGB 通道顺序
            "qpos": self.data.qpos[self.qpos_idx].copy().astype(np.float32),
            "eef_pos": eef_pos.astype(np.float32),
            "eef_quat_wxyz": eef_quat_wxyz.astype(np.float32),
        }

    def step_eef_delta(self, action_7d: np.ndarray, damping: float = 0.05, max_pos_delta: float = 0.03):
        """
        执行一步 20 Hz 闭环控制:
        action_7d: [dx, dy, dz (米, 基座系), drx, dry, drz (弧度, 基座系轴角), gripper (-1 张开, +1 闭合)]
        """
        dx = np.clip(action_7d[:3], -max_pos_delta, max_pos_delta)
        drot = np.clip(action_7d[3:6], -0.15, 0.15)
        twist = np.concatenate([dx, drot])              # (6,)

        # 计算末端 Site 的 6 × nv 空间雅可比矩阵并切片出 7 个臂关节列
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.eef_site_id)
        J = np.vstack([jacp[:, self.dof_idx], jacr[:, self.dof_idx]])  # (6, 7)

        # 阻尼最小二乘逆解 + 零空间姿态正则
        JJt_reg = J @ J.T + (damping ** 2) * np.eye(6)
        J_pinv = J.T @ np.linalg.solve(JJt_reg, np.eye(6))
        q_curr = self.data.qpos[self.qpos_idx]
        dq = J_pinv @ twist + (np.eye(len(self.dof_idx)) - J_pinv @ J) @ (0.05 * (self.q_home - q_curr))
        q_target = q_curr + dq

        # 送入关节位置伺服执行器并推进 n_substeps 个 500 Hz 物理子步
        self.data.ctrl[:len(self.dof_idx)] = q_target
        self.data.ctrl[self.gripper_act_id] = 1.0 if action_7d[6] > 0.0 else -1.0
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_observation()
```

---

## 22.3 示教轨迹采集与三大标准数据格式（HDF5 / RLDS / LeRobot）

在模仿学习与 VLA 微调中，**50 条干净连贯的高质量示教，效果永远碾压 500 条充斥犹豫停顿与视角遮挡的粗糙示教**。采集现场需严守三条纪律：
1. **杜绝中途犹豫悬停**：如果采集员在接近杯子前停在半空思考了 $1.5\text{ s}$（连续 $30$ 帧输入画面不变而动作标签全为 $\mathbf{0}$），单步无历史策略在该状态会直接把最高概率压在 $\mathbf{a} = \mathbf{0}$ 上，部署时机械臂走到杯子前就永久定格死锁（或在训练预处理时专门滤除 $\lVert \Delta \mathbf{x} \rVert_2 < 10^{-4}$ 的静止帧）。
2. **确保完成瞬间的夹爪驻留**：抓住物体后多停留 $0.2 \sim 0.3\text{ s}$ 等手指彻底压实再上提，放置松手后停留 $0.2\text{ s}$ 再撤回，给网络留出清晰的状态切换边界。
3. **落盘即做开环重放校验（Replay Verification）**：每采完一批仿真轨迹，立刻固定初始随机种子把记录的 `actions` 喂回 `env.step()` 验证能否复现成功，剔除控制器饱和失步的废片。

### 22.3.1 三大主流存储格式对比与存储空间账本

根据你下游训练框架的不同，具身社区目前并行使用三套标准落盘格式：

| 数据格式 | 原生生态代表 | 磁盘物理组织形态 | $100$ 条轨迹体积账本（$200$ 帧/条，双路 $256^2$ RGB） | 工程优缺点与选型建议 |
|---------|------------|----------------|------------------------------------------------|------------------|
| **HDF5 (`.hdf5`)** | Robomimic / LIBERO / ACT-ALOHA / Diffusion Policy | 单文件或每回合一个 `.hdf5` 层级张量树 | 未压缩裸 `uint8` 约 **$7.86\text{ GB}$**；开启 JPEG 字节流或 `gzip/lzf` 压缩约 **$0.6 \sim 1.8\text{ GB}$** | Python `h5py` 切片极简，单机训练 Diffusion Policy / ACT 首选；**切忌在 PyTorch 多进程 `DataLoader(num_workers>0)` 的 `__init__` 里提前打开 `h5py.File` 句柄**（会导致跨进程文件锁死或内存损坏，必须在 `__getitem__` 首次调用时按 worker 懒加载！） |
| **RLDS (`.tfrecord`)** | Open X-Embodiment / RT-X / **OpenVLA** / Octo | 分片 Protobuf 序列流 `steps/{observation, action, is_first, is_last, language_instruction}` | JPEG 编码图像内嵌分片约 **$0.5 \sim 1.2\text{ GB}$** | 多源百万轨迹云端流式混训与 **OpenVLA 官方微调管线原生格式**；缺点是必须走 TensorFlow `tf.data` 管道构建构建器脚本，随机访问某单帧不如列式表格直观 |
| **LeRobot v2 (`Parquet + MP4`)** | HuggingFace `lerobot` / **$\pi_0$ (OpenPi)** / SmolVLA | 状态动作存 `data/*.parquet`，相机帧编码为关键帧对齐 `videos/*.mp4`，配 `meta/stats.json` | H.264/AV1 视频编码仅约 **$0.25 \sim 0.45\text{ GB}$（压缩近 $20\times$！）** | 新一代开源事实标准：表结构清晰、磁盘体积最小、自动预计算全局 `mean/std/q01/q99` 统计量；注意编码 MP4 时 `gop_size (keyint)` 宜设为 `1 ~ 2` 以免随机抽帧解码卡顿 CPU |

下面给出工业级最常用的单文件/分集 **Robomimic 兼容 HDF5 轨迹写入模板**（后续可由几十行转换脚本一键导出为 RLDS 或 LeRobot 格式）：

```python
import json
import h5py
import numpy as np


def save_episodes_to_hdf5(hdf5_path: str, episodes: list[dict], env_meta: dict):
    """
    将采集好的多条轨迹保存为 Robomimic / LIBERO 兼容的 HDF5 结构，
    并同步计算第 1% / 99% 分位数与均值标准差写入根节点属性，彻底杜绝训推统计量脱节。
    """
    all_actions = np.concatenate([ep["actions"] for ep in episodes], axis=0)
    stats = {
        "action_mean": all_actions.mean(axis=0).tolist(),
        "action_std": np.clip(all_actions.std(axis=0), 1e-6, None).tolist(),
        "action_q01": np.quantile(all_actions, 0.01, axis=0).tolist(),
        "action_q99": np.quantile(all_actions, 0.99, axis=0).tolist(),
    }

    with h5py.File(hdf5_path, "w") as f:
        data_grp = f.create_group("data")
        data_grp.attrs["env_args"] = json.dumps(env_meta)
        data_grp.attrs["dataset_stats"] = json.dumps(stats)

        for idx, ep in enumerate(episodes):
            ep_grp = data_grp.create_group(f"demo_{idx}")
            ep_grp.attrs["num_samples"] = len(ep["actions"])
            ep_grp.attrs["language_instruction"] = ep["instruction"]

            ep_grp.create_dataset("actions", data=ep["actions"].astype(np.float32))
            obs_grp = ep_grp.create_group("obs")
            # 图像建议按 chunk=(1, H, W, 3) 分块并开启 lzf 快速无损压缩，兼顾随机单帧读取与体积
            for cam_key in ("rgb_third", "rgb_wrist"):
                imgs = ep[cam_key].astype(np.uint8)
                obs_grp.create_dataset(
                    cam_key, data=imgs, chunks=(1, *imgs.shape[1:]), compression="lzf"
                )
            obs_grp.create_dataset("qpos", data=ep["qpos"].astype(np.float32))
            obs_grp.create_dataset("eef_pos", data=ep["eef_pos"].astype(np.float32))
            obs_grp.create_dataset("eef_quat_wxyz", data=ep["eef_quat_wxyz"].astype(np.float32))
```

---

## 22.4 模型训练与微调：Diffusion Policy 与 OpenVLA LoRA 的超参与显存账本

拿到 $50 \sim 200$ 条任务示教数据后，工程上有两条经过大规模真机验证的主力路线：**单任务/少任务高灵巧操作直接从零训练 Diffusion Policy**；**多物体场景与泛化语言指令跟随采用 LoRA 微调开源 7B VLA（如 OpenVLA / OpenVLA-OFT 或 $\pi_0$）**。

### 22.4.1 路线 A：从零训练 Diffusion Policy 的超参黄金配方

核对 Chi et al.（RSS 2023，[Ch13](ch13-diffusion-policy.md)）与 DROID / OpenVLA 基线实验复现经验，决定 Diffusion Policy 成败的六个关键参数如下：

| 超参数项 | $15 \sim 20\text{ Hz}$ 单臂推荐值 | $50\text{ Hz}$ 双臂（ALOHA）推荐值 | 偏离后果与物理说明 |
|---------|-------------------------------|---------------------------------|------------------|
| **观测历史窗口 $T_o$** | $2$ 帧 | $1 \sim 2$ 帧 | 提供瞬时速度隐式差分；**切忌盲目拉大到 $T_o \ge 6$**，否则策略极易偷懒直接对历史关节角做惯性外推而无视相机画面（Causal Confusion） |
| **动作块预测视野 $T_p$** | $16$ 步（跨越 $0.8 \sim 1.0\text{ s}$） | $48 \sim 64$ 步（跨越 $\sim 1.0\text{ s}$） | 1D Temporal UNet 要求 $T_p$ 为 $4$ 的整数倍以便多次下采样 |
| **开环执行步长 $T_a$** | $8$ 步（执行半块后重规划） | $16 \sim 24$ 步 | $T_a$ 太小（$=1$）失去长程平滑性且高频切换多峰分支易抖动；$T_a = T_p$ 纯开环期间无视中途滑移扰动 |
| **训练 vs. 推理去噪步数** | 训练 **DDPM $100$ 步** / 推理 **DDIM $10 \sim 16$ 步** | 同左（Squared Cosine $\beta_t$ 调度） | DDIM 将单次动作块推理耗时从 $\sim 110\text{ ms}$ 压至 **$12 \sim 18\text{ ms}$**，成功率无损 |
| **权重指数滑动平均（EMA）** | **必须开启**（衰减率 $0.995 \sim 0.9999$） | **必须开启** | 扩散去噪梯度噪声大，**评测时若误加载原始优化器权重而非 EMA 影子权重，闭环成功率常暴跌 $15\\% \sim 30\\%$！** |
| **算力与显存账本** | ResNet-18（GroupNorm 替代 BatchNorm！）+ 1D UNet 共约 $110\text{M}$ 参数 | `batch_size = 64` 仅占 **$6.5 \sim 9.0\text{ GB}$ 显存** | 单张 RTX 4090（24 GB）训练 $100$ 条演示 $300 \sim 500$ epochs 仅需 **$1.5 \sim 3$ 小时**（注意：**小 batch 或 EMA 下必须把视觉 ResNet 里的 `BatchNorm2d` 全部替换为 `GroupNorm`，否则推理时移动均值失真必崩！**） |

### 22.4.2 路线 B：用 LoRA 微调 7B 开源 VLA 的精确超参与显存拆解账本

以开源生态最完整的 **OpenVLA-7B**（`Prismatic-7B` 底座：`DINOv2 + SigLIP` 双视觉编码器拼接 + MLP 投射器 + `Llama-2-7B`，共 $7.19\text{B}$ 参数，核对本地原文 `papers/openvla/paper.md` Section 3 & Section 5.3 Table 1）为例：

1. **分位数 $256$ 桶动作分词与 `unnorm_key` 强绑定**：
   OpenVLA 将连续动作的每一维按**当前微调数据集自身的 $[q _ {01, d}, q _ {99, d}]$** 截断缩放到 $[-1, +1]$，再均匀离散化为 $256$ 个整数桶 $b_d \in \lbrace 0, \dots, 255 \rbrace$，直接覆写到 Llama 分词器词表最末尾极少使用的 $256$ 个 Token（Token ID `31744` 至 `31999`），用标准交叉熵损失自回归生成 $7$ 个动作 Token。推理拿到预测桶索引 $\hat{b} _ d$ 后按同一组统计量反解物理动作：

$$\hat{\tilde{a}} _ d = \frac{2 \hat{b} _ d}{255} - 1, \quad \hat{a} _ d = \frac{\hat{\tilde{a}} _ d + 1}{2} \left( q _ {99, d} - q _ {01, d} \right) + q _ {01, d}$$

2. **LoRA 微调超参铁律（原文 Section 5.3 Table 1 实证）**：
   - **挂载范围：必须包含视觉编码器在内的全网所有线性层（`target_modules="all-linear"`）！** 许多做纯文本微调过来的工程师习惯冻结 ViT 只给 LLM 挂 LoRA——原文 Table 1 消融证实：**一旦冻结视觉编码器，即使全量微调后面 $6.76\text{B}$ 的 LLM，Franka 真机成功率也会从 $69.7\\%$ 腰斩跌至 $47.0\\%$**！因为新相机视角下的毫米级空间几何定位必须靠微调 DINOv2 + SigLIP 视觉特征来适配。
   - **秩与学习率配置**：推荐默认 **`rank r = 32`、`lora_alpha = 16`**（可训练参数仅 **$97.6\text{M}$，占全网 $1.36\\%$**，真机成功率 $68.2 \pm 7.5\\%$ 追平全参数微调的 $69.7 \pm 7.2\\%$；升至 `r = 64` 无显著增益），学习率 `lr = 5e-4`（AdamW），有效全局批大小 `global_batch_size = 16 ~ 32`，微调 $15,000 \sim 40,000$ 梯度步。
   - **数据增强禁令**：允许小幅随机裁剪（如缩放至 $1.05\times$ 后随机裁切 $90\\% \sim 95\\%$ 面积模拟轻微相机移位）与亮度对比度抖动，但**严禁开启随机水平翻转（`RandomHorizontalFlip`）**——水平翻转会把画面里“左边的红碗”翻到右边，而文本指令 `"pick up the left bowl"` 和动作 $\Delta y$ 符号没有跟着变，直接喂入毒数据！

3. **7B VLA 微调与量化部署的 GPU 显存账本手算**：

   $$\text{VRAM} _ {\text{train}} \approx \underbrace{14.4\text{ GB}} _ {\text{7.2B 冻结底座 (BF16)}} + \underbrace{1.6\text{ GB}} _ {\text{97.6M LoRA 权重+梯度+FP32 AdamW 状态}} + \underbrace{M _ {\text{act}}(B _ {\text{micro}})} _ {\text{双 ViT + 32 层 LLM 前向激活与 CUDA 缓存}}$$

   | 运行阶段与配置模式 | 单卡 `micro_batch` $\times$ 梯度累积 | 实测峰值显存占用 | 适用显卡硬件 | 性能与帧率实测备注（原文 Table 1 & Section 5.4） |
   |------------------|-----------------------------------|----------------|------------|-----------------------------------------------|
   | **全参数微调（Full FT, BF16 FSDP）** | 全局 Batch $16$（双卡分片） | **$163.3\text{ GB}$** | $2 \sim 8 \times$ A100/H100 (80GB) | 成功率 $69.7\\%$，单任务耗时 $5 \sim 15\text{ h}$ |
   | **LoRA 微调（$r=32$, BF16 无累积）** | `16 × 1`（FlashAttention-2） | **$59.7\text{ GB}$** | 单张 A100 / H100 (80GB) | 成功率 **$68.2\\%$**，单卡直跑无需多机通信 |
   | **消费级显卡 LoRA 微调（$r=32$, BF16）** | **`2 × 8`**（配合梯度检查点） | **$22 \sim 27\text{ GB}$** | 单张 **RTX 3090 / 4090 (24GB)** 或 A6000 (48GB) | 梯度在数学上与 Batch $16$ 完全等价，个人工作站即可完成真机 VLA 微调 |
   | **部署推理：`bfloat16` 原生** | Batch $1$ | **$\sim 15.0\text{ GB}$** | RTX 4080 (16GB) / 4090 / A5000 | RTX 4090 单步约 $5 \sim 6\text{ Hz}$；配 OpenVLA-OFT 并行动作块解码可达 $25 \sim 50\text{ Hz}+$ |
   | **部署推理：`4-bit NF4` vs. `8-bit`** | Batch $1$ | **4-bit 约 $7.0\text{ GB}$** | RTX 3070/4060Ti (8–12GB) | **选 4-bit 勿选 `LLM.int8()`**：8-bit 反量化算子把 A5000 拖慢至 $1.2\text{ Hz}$ 引发控制失稳，4-bit 因访存减半跑回 $3\text{ Hz}$ 保持无损成功率！ |

---

## 22.5 具身闭环失败系统排错清单（Troubleshooting Checklist）

具身实验中最令人抓狂的时刻是：**训练 Loss 一路平滑降到 $0.01$，离线验证集动作误差极小，但一进 `while not done:` 闭环测试，机械臂要么撞向桌角、要么手腕疯狂拧麻花、要么停在物体上方抖个不停，成功率为 $0\\%$**。

遇到这种“训推断层”，先**立刻停止改网络结构或调学习率**——$95\\%$ 的零成功率事故全出在下面五类接口错位上。请按序逐条核查：

### 排错第 0 铁律：先跑“专家原始轨迹开环重放（Open-Loop Replay Sanity Check）”

在花一分钟训练神经网络之前，先从你转换好的训练集里抽出第 0 条轨迹 `demo_0`，重置评测环境到完全相同的初始状态，直接把 `demo_0["actions"]` 一步步喂给评测脚本的 `env.step(a_t)`（若测试归一化-反归一化链路，则先 `norm` 再 `unnorm` 后喂入）。
- **判定标准**：如果连专家原始动作在你的评测环境里重放都拿不到 $> 90\\%$ 成功率，说明你的 **`n_substeps` 控制频率、相对/绝对动作模式、阻尼增益或归一化代码 $100\\%$ 存在硬 Bug**——此时训练任何模型都是在错误接口上刻舟求剑！

### 排错清单 1：相机图像翻转、红蓝通道颠倒与内参裁剪偏移

- **典型症状**：机械臂动作很平滑，也能正常张开闭合夹爪，但总是抓向空无一物的对称反方向，或者面对红色目标物却直奔蓝色干扰物而去。
- **三大高频根因与核查**：
  1. **OpenGL 帧缓冲上下颠倒**：早期 `robosuite`（底层直接读 OpenGL `glReadPixels`）吐出的原始图像数组第 0 行在画面最底部（整张图上下倒置 `img[::-1]`）！如果你训练用的是已经翻转正立的开源数据集，评测时却直接把未翻转的倒立数组喂进了 VLA，模型眼里的天花板变成了桌面。**必须在推理入口加一行 `Image.fromarray(obs["rgb_third"]).save("debug_input.png")` 用肉眼打开检查画面方向与颜色！**
  2. **OpenCV `BGR` 与 PIL/PyTorch `RGB` 混接**：真机用 `cv2.VideoCapture.read()` 读出的默认通道顺序是 **`BGR`**，直接喂给按 `RGB` 预训练的 DINOv2 / SigLIP 会让红蓝物体彻底互换颜色，必须显式执行 `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`。
  3. **预处理 `Resize` vs. `CenterCrop` 改变了等效相机内参**：若采集时原图是 $640 \times 480$（$4:3$），训练脚本直接非等比拉伸 `Resize((224, 224))`，而推理脚本用了先短边缩放再居中裁剪 `CenterCrop(224)`，画面边缘的物体像素坐标会发生高达 $12.5\\%$ 的径向偏移，导致抓取点系统性偏离 $2 \sim 4\text{ cm}$。训推图像几何变换算子必须逐行对齐。

### 排错清单 2：左右手坐标系冲突与基座系 / 末端工具系混用

- **典型症状**：初始姿态下机械臂能往正确方向靠近物体；一旦手腕发生旋转（例如转了 $90^\circ$ 准备侧抓把手），机械臂立刻像喝醉了一样朝垂直侧方甚至后方猛冲。
- **物理根因**：
  1. **末端局部系（EEF Frame）与基座世界系（Base Frame）指鹿为马**：手腕没转时 $\mathbf{R} _ t \approx I$，局部系与世界系碰巧重合，掩盖了 Bug；手腕一转 $\mathbf{R} _ t \neq I$，未做 $\Delta \mathbf{p} _ {\text{base}} = \mathbf{R} _ t \Delta \mathbf{p} _ {\text{ee}}$ 变换的位移矢量立刻偏航。
  2. **VR 遥操作左手系（Unity：$+X$ 右、$+Y$ 上、$+Z$ 前）直连机器人右手系（ROS/MuJoCo：$+X$ 前、$+Y$ 左、$+Z$ 上）**：左手系到右手系包含一次镜像反射（行列式为 $-1$），绝不是转个角度就能对齐的！必须写出显式轴置换矩阵 $S$（满足 $\det(S) = -1$），对平移做 $\mathbf{p} _ {\text{R}} = S \mathbf{p} _ {\text{L}}$，对旋转矩阵做共轭变换 $\mathbf{R} _ {\text{R}} = S \mathbf{R} _ {\text{L}} S^{\top}$（直接对左手系四元数不做手性翻转就喂入右手系控制器，会导致绕某根轴的旋转方向永远相反）。

### 排错清单 3：四元数 `(w, x, y, z)` / `(x, y, z, w)` 错位与双覆盖符号跳变

- **典型症状**：位置走得很准，但手腕在接近物体时突然高速翻转 $180^\circ$ 把物体打飞，或旋转部分 Loss 始终居高不下。
- **物理根因与三行修复**：
  - **组件顺序分裂**：**MuJoCo、PyTorch3D、Transforms3d** 使用实部在前的 **`(w, x, y, z)`**；而 **SciPy (`scipy.spatial.transform.Rotation`)、ROS `geometry_msgs`、Isaac Gym/Lab、SAPIEN** 使用实部在后的 **`(x, y, z, w)`**！跨库传递四元数必须在变量名后缀写死 `_wxyz` 或 `_xyzw`。
  - **消除四元数半球反号跳变 / 升级 6D 连续旋转**：若必须在数据集中回归四元数，落盘前必须沿时间轴做半球连续化对齐：

```python
# 沿单条轨迹强制相邻帧四元数点积非负，消除 q 与 -q 反号跳变断崖
for t in range(1, len(quats)):
    if np.dot(quats[t], quats[t - 1]) < 0.0:
        quats[t] = -quats[t]
```

### 排错清单 4：动作块（Action Chunk）拼接跳变与推理延迟相位错位

- **典型症状**：使用 ACT、Diffusion Policy 或分块 VLA 时，机械臂在每个块内部运动极丝滑，但**每隔固定周期（如每 $8$ 步或每 $16$ 步）就会明显卡顿抽搐一下**，在抓取细小零件时因这一下抽搐把零件碰倒。
- **两大根因与标准工程修复**：
  1. **非阻塞真机推理延迟未做起始索引偏移**：假设控制频率 $50\text{ Hz}$（每步 $20\text{ ms}$），你在时刻 $t$ 拍下照片送进 GPU 推理，耗时 $60\text{ ms}$（期间机械臂已经按旧块继续往前走了 $k _ {\text{delay}} = 3$ 步，到达时刻 $t+3$）。此时新动作块算出来了，如果你居然从 `new_chunk[0]`（对应 $60\text{ ms}$ 前的历史目标位姿！）开始下发执行，机械臂就会猛地往后倒退 $3$ 步再往前走！**修复**：实测推理耗时折算步数 $k _ {\text{delay}} = \lfloor T _ {\text{infer}} / \Delta t _ {\text{ctrl}} \rceil$，新块返回后直接丢弃前 $k _ {\text{delay}}$ 步，从 `new_chunk[k_delay:]` 无缝接续。
  2. **多模态采样分支切换跳变 $\to$ 指数时间加权集成（Temporal Ensembling，Zhao et al., RSS 2023 ACT）**：对同一个时刻 $t$，由过去连续多个步长推理出的重叠预测动作按新近度做指数衰减加权平均（注意：仅适用于单峰局部精细阶段；若场景存在“绕左边或绕右边”强双峰分叉，应改用 $T_a = 8 \sim 16$ 的滚动视野执行 + 两块交界处 $3$ 步线性交叉淡入淡出 Cross-Fading）：

```python
import numpy as np


class ActionChunkTemporalEnsemble:
    """ACT 风格动作块时间指数集成器：消除块边界阶跃跳变"""

    def __init__(self, chunk_size: int, action_dim: int, decay_k: float = 0.01):
        self.K = chunk_size
        self.D = action_dim
        self.decay_k = decay_k
        self.history_chunks: list[tuple[int, np.ndarray]] = []  # 记录 (推理起始步 t_0, 预测块 (K, D))

    def update_and_query(self, curr_step: int, new_chunk: np.ndarray = None) -> np.ndarray:
        if new_chunk is not None:
            self.history_chunks.append((curr_step, new_chunk))
        # 剔除已过期、覆盖不到 curr_step 的旧动作块
        self.history_chunks = [(t0, c) for (t0, c) in self.history_chunks if curr_step - t0 < self.K]

        # 收集所有对当前时刻 curr_step 给出了预测的动作候选 (越新推理出的块越排在后面，权重越高)
        preds = np.array([c[curr_step - t0] for (t0, c) in self.history_chunks])  # (M, D)
        # m = M-1 (最老预测) ... 0 (最新预测) -> w_i = exp(-k * age_rank)
        ages = np.arange(len(preds) - 1, -1, -1, dtype=np.float32)
        weights = np.exp(-self.decay_k * ages)
        weights /= weights.sum()
        return (weights[:, None] * preds).sum(axis=0)
```

### 排错清单 5：`unnorm_key` 统计量张冠李戴与夹爪边界抖动

- **典型症状**：微调后的 OpenVLA 移动方向是对的，但要么每次只挪动一两毫米像被冻住了一样（最终超时），要么一步飞出去半米直接触发关节限位急停；或者夹爪刚夹住物体抬起一半就莫名松开。
- **根因与修复**：
  - **反归一化字典键错配**：你在 `my_franka_task`（$20\text{ Hz}$，单步 $q _ {99} = 0.015\text{ m}$）上微调了 OpenVLA，推理调用 `vla.predict_action(..., unnorm_key="bridge_orig")` 时却忘了把 `unnorm_key` 改成你微调生成在 `checkpoint/dataset_statistics.json` 里的 `"my_franka_task"`（`bridge_orig` 是 $5\text{ Hz}$，单步量程大 $3 \sim 4$ 倍）！务必在推理初始化时断言 `assert target_key in vla.norm_stats`。
  - **夹爪施密特迟滞触发（Hysteresis Thresholding）**：不要对连续输出的夹爪通道简单写 `grip > 0.5` 单阈值切割（在 $0.49 \leftrightarrow 0.51$ 临界处夹爪会反复高频抽搐松脱），改用双阈值迟滞状态机：当前张开时需预测值 $> 0.7$ 才触发闭合锁紧；一旦进入闭合持物态，只有当预测值明确跌破 $< 0.3$ 时才允许张开释放。

---

## 22.6 从仿真跑通到真机落地的最小渐进里程碑

把具身操作项目从零推向可靠的真机系统，最稳健的工程推进节奏不是上来就堆百卡集群，而是严守四个可证伪的验证关口：

1. **关口一（物理与坐标底座闭环，零神经网络）**：在 MuJoCo 3.x 中搭好目标机械臂、双视角相机与待操作物体，写一段 $30$ 行的分段线性路径点脚本控制器（Scripted Waypoint Policy）跑通 $50$ 次抓取，拿到 $> 95\\%$ 成功率，并跑通 HDF5 落盘与**第 0 铁律开环重放校验**。这一步在 $1$ 天内就能把所有四元数顺序、IK 阻尼与相机翻转暗雷彻底排空。
2. **关口二（单任务连续动作块基线）**：用采集或遥操作的 $50 \sim 100$ 条轨迹在单张 GPU 上从零训练 **Diffusion Policy**（开启 GroupNorm、EMA 与 DDIM 10 步采样），建立你任务集上干净的轨迹平滑度与成功率上限标尺。
3. **关口三（多任务语言条件 VLA 微调）**：扩展到多物体、多目标与开放语言指令场景，将数据转换为 RLDS 或 LeRobot 格式，用 **LoRA（$r=32$，覆盖视觉+语言全线性层）** 微调开源 VLA（OpenVLA / OpenVLA-OFT / $\pi_0$），核准 `dataset_statistics.json` 反归一化键与推理帧率闭环预算。
4. **关口四（严格 A/B 交错盲测与失败归因）**：在固定初始状态集（分布内 ID + 未见物体/背景/光照 OOD）上执行 $\ge 50 \sim 100$ 次交错盲测，按“感知定位偏差 / 抓取时刻时机错误 / 接触滑脱无闭环恢复 / 语言指令混淆”四类桶拆解失败录像——每一个具体的失败分桶，都会直接指向你在本书前面 21 章学过的某把精确技术手术刀（补腕部/三维点云表征、加动作块时序平滑、引入在线 RL/世界模型 Rollout 微调，或是接入高频触觉与听觉反馈）。

---

> 上一章：[Ch21: 数据集全景——Open X-Embodiment / DROID / BridgeData V2 / LIBERO](ch21-datasets.md)
> [返回目录](README.md)

<!-- papers: openvla, llava, saycan, 3dshape2vecset, cosmos-policy, rf-slam, mmclip, nlos-mmwave, proactive-hearing, neuralaids, acoustic-swarms, vlas, mla, rt-1, rt-2, diffusion-policy, clip, blip-2, droid, open-x-embodiment, robosuite -->
