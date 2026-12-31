# 无特权信息纯规则求解器技术报告：如何仅靠视觉与本体感知完成 LIBERO-plus 全 7 维度泛化

- **目标基准**：LIBERO-plus `libero_goal` — `open_the_top_drawer_and_put_the_bowl_inside`（全量 **324** 个变体，覆盖全部 **7** 个扰动维度）
- **核心约束**：**100% 基于规则（Rule-Based）**——零强化学习、零神经网络、零预训练权重；**严格无特权信息（Non-Privileged）**——零 MuJoCo 仿真状态访问
- **最终成绩**：**315 / 324（97.22%）**，其中 **6/7 维度达到 100.00%（279 / 279）**，与使用完整仿真真值的特权版冠军（`316 / 324 = 97.53%`）仅差 1 个任务
- **核心代码**：[versions/nopriv_v8.py](../versions/nopriv_v8.py) ｜ **评测脚本**：[eval_runner.py](../eval_runner.py) ｜ **完整日志**：[iterations_log.md](iterations_log.md)

---

## 1. 概述与评测结果总览

在机器人操作基准（如 LIBERO-plus）中，使用特权信息（直接读取仿真器里物体 3D 位姿、抽屉滑动关节角度 `drawer_qpos`、场景所有障碍物的真实 Mesh AABB）编写规则策略相对直接；但**完全去掉特权信息**后，策略在每一帧只能看到像素图像和机器人自身关节/末端读数，却仍要同时扛住背景纹理、光照变化、视角变化、传感器噪声、语言改写、机械臂初始姿态扰动以及物品大范围位移与杂物遮挡。

为了保证「无特权」的严格性与可验证性，评测框架 [eval_runner.py](../eval_runner.py#L118-L138) 在开启 `--no_privileged` 后，**不会把 `env` 对象传给策略**，而仅传入白名单过滤后的 `safe_obs` 字典：

```python
NON_PRIVILEGED_OBS_KEYS = (
    "agentview_image",          # 本策略甚至主动不使用
    "robot0_eye_in_hand_image", # 仅使用此腕部 RGB 图像
    "robot0_eef_pos",           # 末端位置 (本体感知)
    "robot0_eef_quat",          # 末端四元数 (本体感知)
    "robot0_gripper_qpos",      # 夹爪双指位置 (本体感知)
    "robot0_gripper_qvel",      # 夹爪双指速度
    "robot0_joint_pos",         # 机械臂 7 关节角
    "robot0_joint_vel",         # 机械臂 7 关节角速度
)
```

在此严格隔离下，纯规则无特权求解器 [versions/nopriv_v8.py](../versions/nopriv_v8.py) 与特权求解器 [versions/solver_v9.py](../versions/solver_v9.py) 在全部 324 个任务上的官方对比如下：

| LIBERO-plus 泛化维度 | 任务数 | 特权版 `solver_v9.py`（450 步） | **无特权版 `nopriv_v8.py`（500 步）** | 无特权版应对机制 |
| :--- | :---: | :---: | :---: | :--- |
| **Background Textures**（背景纹理） | 45 | 45 / 45 (100.00%) | **45 / 45 (100.00%)** | 暖深棕木质色度过滤 + 碗内纹理/金边多环匹配 |
| **Camera Viewpoints**（相机视角） | 48 | 48 / 48 (100.00%) | **48 / 48 (100.00%)** | 仅用腕部眼在手相机（完全不读 `agentview`） |
| **Language Instructions**（语言指令） | 50 | 50 / 50 (100.00%) | **50 / 50 (100.00%)** | 单任务结构化 FSM，不依赖文本编码 |
| **Light Conditions**（光照条件） | 50 | 50 / 50 (100.00%) | **50 / 50 (100.00%)** | 全局 P99 通道白平衡缓存（`wb_normalize_p99`） |
| **Robot Initial States**（初始姿态） | 45 | 45 / 45 (100.00%) | **45 / 45 (100.00%)** | `ESCAPE_INIT` 安全抬升 + 主动扫描归位 |
| **Sensor Noise**（传感器噪声） | 41 | 41 / 41 (100.00%) | **41 / 41 (100.00%)** | 仅用腕部相机（噪声仅作用于 `agentview`） |
| **Objects Layout**（杂物 + 物体位移） | 45 | 37 / 45 (82.22%) | **36 / 45 (80.00%)** | 全桌面主动扫描 + 视觉暂存 + 扇区避障 + 55° 滚转抓取 |
| **总计（All 7 Dimensions）** | **324** | **316 / 324 (97.53%)** | **315 / 324 (97.22%)** | 详细数据见 [results/nopriv_v8_full324.json](../results/nopriv_v8_full324.json) |

---

## 2. 没有特权信息是怎么做到的？五大核心设计原则

去掉仿真特权信息后，原本被「直接读取」的 4 类核心信息必须全部重建：
1. **物体 3D 位置**（碗在哪？抽屉把手在哪？）→ 改为**主动俯拍 + 针孔反投影几何 + 经典视觉匹配**；
2. **光照与背景干扰下的目标识别**（不用 YOLO / SAM / ViT 怎么认出碗和柜子？）→ 改为**全局 P99 白平衡 + 材质色度/多环物理先验**；
3. **障碍物 3D AABB 与碰撞避让**（不知道酒瓶、盘子和杂物在哪怎么不撞？）→ 改为**「先暂存碗再开抽屉」结构解耦 + 视觉梯度/亮度空闲区评估**；
4. **物理状态真值**（抽屉拉开了没有？碗抓紧了还是滑掉了？抽屉内部中心在哪？）→ 改为**本体感知闭环**（夹爪指距 `grip_w` + 末端拉出位移 + 刚体相对偏移推算）。

其整体数据流如下图所示：

```mermaid
flowchart LR
    OBS["标准观测 safe_obs\n(仅眼在手 RGB + 本体感知)"] --> KIN["固定硬件运动学\nget_eef_and_cam_poses"]
    OBS --> WB["全局 P99 白平衡\nwb_normalize_p99"]
    KIN --> BP["针孔射线-平面反投影\nbackproject_grid / pixel_to_world_at_z"]
    WB --> DET_B["多环模板碗检测\ndetect_bowl_overhead"]
    WB --> DET_H["暖棕木质色度+银把检测\ndetect_handle_overhead"]
    WB --> PLAN_V["视觉空闲暂存区 & 8扇区碗沿避障\npick_visual_stage_xy / select_visual_rim_dir"]
    BP --> DET_B
    BP --> DET_H
    BP --> PLAN_V
    DET_B --> FSM["20 状态有限状态机 (FSM)\n+ 滚转手腕远距抓取"]
    DET_H --> FSM
    PLAN_V --> FSM
    OBS --> PROPRIO["本体感知闭环\ngrip_w 抓握/掉落判定\neef_y 抽屉拉开位移"]
    PROPRIO --> FSM
    FSM --> ACT["OSC_POSE 7D 动作\n(dpos, dori, gripper)"]
```

下面逐模块拆解每个关键环节的具体算法、数学公式与代码实现。

---

## 3. 核心模块深度拆解

### 3.1 硬件固有标定与单目 3D 几何重建（无深度相机、无物体真值）

虽然不能读取场景状态，但**机器人本体的硬件标定参数**（相机装在手腕哪个相对位置、相机视场角多少、机械臂底座安装在世界坐标哪里）属于机器人自身出厂固有常量，与任何任务实例无关（见 [versions/nopriv_v8.py#L22-L26](../versions/nopriv_v8.py#L22-L26)）：

- 观测坐标系到夹爪中心旋转：`R_OBS_TO_GRIP`（绕 Z 轴 90° 映射）
- 观测坐标系到腕部相机外参：`R_OBS_TO_CAM`、`T_CAM_IN_OBS = [0.05, 0.0, -0.097] m`
- Panda 机械臂底座平面位置：`ROBOT_BASE_XY = [-0.66, 0.0] m`
- 腕部相机垂直视场角：`CAM_FOVY_DEG = 75.0°`

在任意时刻，只要读到本体感知 `robot0_eef_pos` 与 `robot0_eef_quat`，即可精确算出腕部相机在世界坐标系下的实时位姿 $(p_{\text{cam}}, R_{\text{cam}})$：

$$
p_{\text{cam}} = p_{\text{eef}} + R_{\text{obs}} \cdot T_{\text{cam\_in\_obs}}, \qquad R_{\text{cam}} = R_{\text{obs}} \cdot R_{\text{obs\_to\_cam}}
$$

**核心几何洞察：桌面操作天然存在已知的支撑平面高度 $z_{\text{plane}}$！**
因此不需要深度图或双目立体匹配，单张 RGB 图像上的任意像素 $(u, v)$ 通过针孔模型反向发射射线，与已知水平面 $z = z_{\text{plane}}$ 求交，即可直接得到唯一的 3D 世界坐标（见 [pixel_to_world_at_z](../versions/nopriv_v8.py#L51-L56) 与 [backproject_grid](../versions/nopriv_v8.py#L59-L67)）：

$$
f = \frac{H}{2 \tan(\text{FOV}_y / 2)}, \qquad
r_c = \begin{bmatrix} (u - W/2)/f \\ -(v - H/2)/f \\ -1 \end{bmatrix}, \qquad
r_w = R_{\text{cam}} r_c, \qquad
p_w = p_{\text{cam}} + \frac{z_{\text{plane}} - p_{\text{cam}, z}}{r_{w, z}} r_w
$$

我们在不同任务阶段将像素反投影到 4 个物理高度平面：
- 桌面支撑面：`z = 0.905 m`（评估空白暂存区）
- 碗口特征平面：`z = 0.925 m`（检测与精定位碗中心）
- 抽屉把手平面：`z = 1.089 m`（定位金属拉手条）
- 木柜顶面：`z = 1.128 m`（定位木柜轮廓与前沿边）

> **为什么只用腕部相机就能直接实现 2 个维度的 100% 泛化？**
> 在 LIBERO-plus 中，`Camera Viewpoints`（48 个任务）和 `Sensor Noise`（41 个任务）均作用于外部第三人称相机 `agentview`，而腕部相机随机械臂主动移动至固定俯拍位姿，视角完全受控且无外部视角漂移，因此这两个维度天然 100% 免疫。

---

### 3.2 光照不变性：全局 P99 通道白平衡缓存

LIBERO-plus 的 50 个 `Light Conditions` 变体会剧烈改变环境光的色温（纯红、纯蓝、暗绿等强色偏）与曝光强度（极暗或过曝）。如果直接使用固定 RGB/HSV 阈值，检测器会瞬间失效。

我们在 [compute_wb_scale](../versions/nopriv_v8.py#L70-L75) 中采用经典的 **Gray-World / White-Patch 变体（通道级 99 分位数白平衡）**：
1. 裁掉图像底部 22%（排除固定出现在画面底部的机械臂两根金属指尖遮挡区域，只取 `roi = img[:0.78H]`）；
2. 对 R、G、B 三个通道分别取 99% 分位数 $p_{99, c} = \max(\text{percentile}(\text{ROI}_c, 99), 25.0)$；
3. 计算每通道增益 $s_c = 220.0 / p_{99, c}$，并将像素线性缩放到 $[0, 255]$。

**一个极其关键的工程细节（v6 的突破）**：
在远景宽幅扫描 `SCAN_BOWL_1` 时，画面内包含白色盘子、高光桌面等亮参考物，`wb_scale` 非常准确；但当机械臂贴近到碗正上方执行近景精定位 `REFINE_BOWL` 时，视野里可能只剩「深色桌面 + 碗」，如果重新计算 `p99`，算法会把碗内灰白色强行拉爆到 255（过曝）导致漏检。因此我们将 `SCAN_BOWL_1` 算出的 `self.wb_scale` **缓存为本回合全局光照增益**并在 `REFINE_BOWL` 中复用，彻底解决了暗桌面/深色光照下的近景过曝问题。

---

### 3.3 纯视觉碗检测：尺度自适应的多环物理模板匹配

如何不靠任何神经网络，在 45 种花哨桌面纹理、50 种光照和 27 种新增杂物（饼干盒、酱油瓶、番茄罐头、牛奶盒、红酒瓶、盘子等）中精准找到目标黑碗 `akita_black_bowl_1`？

核心思路是利用 **物理尺寸先验 + 四重互补外观特征的同心圆环匹配滤波**（见 [detect_bowl_overhead](../versions/nopriv_v8.py#L86-L157)）：

1. **深度自适应像素半径**：已知碗的物理外半径为 $R_{\text{rim}} = 0.052\text{ m}$，由当前相机高度 `depth = p_cam[2] - 0.925` 直接算出图像上的精确像素半径 $r_{\text{rim}} = f \cdot 0.052 / \text{depth}$——无论相机高低，也不管图像分辨率是 `128×128` 还是 `256×256`，模板尺寸完全自动对齐！
2. **四通道物理特征响应图**：
   - **无彩色内部底面** `achrom`：低饱和度（$S < 44$）、中等亮度（$85 < V < v_{\text{hi}}$）、色差小（$|R - B| < 32$）；
   - **内部釉面细纹理** `tex`：Sobel 梯度幅值与 `achrom` 相乘（`akita_black_bowl` 碗内是带斑点纹理的浅灰陶瓷，区别于纯白光滑盘子）；
   - **深色碗壁外环** `dark_wall`：$V < 118, S < 88$；
   - **金色碗口边缘** `gold_rim`：暖黄色窄环（$R-B > 6, G-B > 4, 60 < V < 210, 16 < S < 155$）。
3. **三个同心卷积核融合打分**：
   - 内盘核 $k_{\text{in}}$（$r \le 0.65 r_{\text{rim}}$）卷积 `achrom` 和 `tex`，得到 $s_{\text{in}}, s_{\text{tex}}$；
   - 碗壁环核 $k_{\text{ring}}$（$0.72 r_{\text{rim}} \le r \le 1.05 r_{\text{rim}}$）卷积 `dark_wall`，得到 $s_{\text{wall}}$；
   - 碗沿核 $k_{\text{lip}}$（$0.90 r_{\text{rim}} \le r \le 1.16 r_{\text{rim}}$）卷积 `gold_rim`，得到 $s_{\text{lip}}$；
   - 中心-边缘亮度跌落项 $\text{in\_drop} = \text{clip}((v_{\text{in}} - v_{\text{ring}} - 15)/35, 0, 1.5)$，确保「中间浅、四周黑」。
   - 综合得分：
     $$\text{score}(u, v) = s_{\text{in}}^{1.5} \cdot (0.35 + s_{\text{tex}}) \cdot s_{\text{wall}}^{1.5} \cdot (0.5 + 2.0 s_{\text{lip}}) \cdot \text{in\_drop}$$
4. **亚像素精修 + 两阶段粗-精定位**：
   - 在最高分像素的 $3 \times 3$ 邻域做得分加权质心精修，反投影到 $z = 0.925$ 得到世界坐标。
   - **粗扫描**：`SCAN_BOWL_1`（`[-0.08, 0.03, 1.26]`）若置信度 `conf > 0.65` 且未贴边则直接结束；否则切到 `SCAN_BOWL_2`（`[+0.05, 0.03, 1.24]`）覆盖最远右侧 `x ∈ [-0.20, +0.41]` 的大位移区域。
   - **近景精定位 (`REFINE_BOWL`)**：在真正抓碗前，先飞到碗正上方（相机对准 `bowl_est`），在半径 `search_radius = 0.12 m` 的空间掩码内二次检测，消除广角畸变与桌面高度误差，把定位误差压到 **$< 2\text{ mm}$**！

---

### 3.4 纯视觉木柜与抽屉把手定位：攻克纯黑桌面的色度突破

抽屉把手的抓取对精度要求极高——横向误差超过 1.5cm 或纵向（Y 向）误差超过 8mm，夹爪就会顶到抽屉面板或抓空。

在早期的 `nopriv_v7` 中，我们用「暗度阈值 `V < 74`」在 324 个任务上拿到了 `307/324`，但 **Background Textures 维度恰恰漏掉了 10 个任务**（`table_3/4/9/25/28`、`tb_18..22`），排查发现这 10 个全部是**纯黑/深炭灰桌面**——桌面本身亮度只有 `V = 20..55`，与深色木柜顶面一样暗，导致暗度模板被桌面吸偏 45–67mm！

在最终版 [detect_handle_overhead](../versions/nopriv_v8.py#L160-L296) 中，我们采用**「世界坐标物理网格积分图 + 暖深棕木质色度 + 银色金属把手连通域」**两阶段检测器，一次性把 Background Textures 从 35/45 提升到 **45/45 (100%)**：

1. **阶段一：世界坐标 5mm 网格上的暖深棕木质矩形匹配**
   - 将俯拍图像反投影到木柜顶面 `z = 1.128 m`，栅格化到 `res = 5 mm` 的物理网格（$92 \times 72$），彻底消除透视梯形畸变。
   - 关键色度特征：纯黑/炭灰桌面是**中性灰**（$R \approx G \approx B$），而深胡桃木柜顶面带有明显的**暖棕偏红特征**（$V \in [24, 78]$ 且 $R - B > 3.0$ 且 $R \ge G$，且表面平滑低梯度）：
     $$\text{wood\_ind} = v_{\text{wood}}(V) \cdot \bigl(0.15 + 0.85 \cdot \text{warm}(R-B, R-G)\bigr) \cdot \text{smooth}(\nabla I)$$
   - 使用 OpenCV 积分图 `cv2.integral` 以 $O(1)$ 复杂度在世界网格上滑动匹配木柜真实物理尺寸模板（宽 $38 \times 5\text{mm} = 19\text{ cm}$，深 $22 \times 5\text{mm} = 11\text{ cm}$），同时奖励模板左、右、前三条边界外侧为 `non_wood`，精准锁定柜体中心 `(best_cx, best_cy)`。
2. **阶段二：裁剪精修柜体前沿 + 金属把手条亚 5mm 定位**
   - 在 `(best_cx, best_cy)` 附近裁剪出纯木柜掩码，取 3% / 97% 分位求精准中轴 `cab_x_mid`，取 98% 分位求精准柜体前沿 `cab_y_front`。
   - 再将图像反投影到把手高度 `z = 1.089 m`，仅在前沿前方 `[cab_y_front + 2mm, cab_y_front + 38mm]`、横向 `±55mm` 的狭长 ROI 内搜索**低饱和度、比木柜更亮的银色金属条**（$S < 38, V \in [\text{cab\_v\_med} + 10, 165]$）。
   - 对连通域按几何跨度过滤（`span_x <= 9.5 cm, span_y <= 2.5 cm`），取得分最高连通域的中位数 `(hx, hy)` 作为最终把手 3D 坐标 `[hx, hy, 1.089]`。在全部 10 个纯黑桌面上，该检测器达到了 $|dy| \le 3.1\text{ mm}$ 的精度！

---

### 3.5 无障碍物 AABB 下的避障与运动规划

特权版 `solver_v9.py` 依赖读取仿真器里所有物体的真实 3D Mesh 顶点 AABB 来做 3D 扫掠碰撞检测。**没有特权信息后，我们如何避开「打开的抽屉」、「紧挨着碗的红酒瓶 `wine_bottle_1`」以及 27 种随机新增的杂物？**

靠三大几何与视觉协同规则：

1. **结构解耦：「先暂存碗，再开抽屉」（Stage-Bowl-First）**
   - 在默认布局与多数杂物布局中，碗紧贴在抽屉前沿前方，且左侧常紧挨高 24cm 的红酒瓶。一旦先拉开抽屉，抽屉面板与红酒瓶会把碗夹成「三明治」，无障碍物 AABB 几乎必然撞击。
   - 因此我们在 [SCAN_CABINET](../versions/nopriv_v8.py#L700-L723) 中设立一条极简却极有效的触发规则：只要 `bowl_y < handle_y + 0.25` 或 `bowl_x > 0.08` 或 `bowl_r > 0.77`，就**趁抽屉还关着，先把碗搬到空闲暂存区，再从容拉开抽屉，最后把暂存区的碗放进抽屉**！
2. **视觉空闲暂存区挑选（[pick_visual_stage_xy](../versions/nopriv_v8.py#L299-L337)）**
   - 在机械臂高可操作性「甜区」（`cx ∈ [-0.20, -0.05], cy ∈ [+0.13, +0.22]`，距底座 `0.45~0.67 m` 且避开抽屉拉开区域与当前碗位置）内网格搜索候选点；
   - 对每个候选点半径 `7.5 cm` 的桌面投影圆盘统计 **Sobel 边缘均值、90 分位边缘强度与亮度标准差 `v_std`**——有物体/杂物的地方一定有强边缘和亮度突变，空旷桌面则是平滑极小值！选出综合纹理最低点作为安全暂存区。
3. **视觉 8 扇区碗沿抓取方向选择（[select_visual_rim_dir](../versions/nopriv_v8.py#L340-L416)）**
   - 围绕碗的外围环形带（距离碗心 `5.8 cm ~ 14.5 cm`），划分 8 个方向（每 45° 一个扇区，半角 28°）；
   - 每个扇区计算边缘强度 `e_cost`（避开邻近瓶子/杂物）+ 相对桌面中位亮度的偏离 `v_dev` + 柜体/抽屉几何惩罚 `cab_pen` + 距机械臂底座径向距离惩罚 `reach_pen` + 历史失败方向惩罚 `failed_rim_dirs`；
   - 暂存后的碗处于开阔区域，采用**纯垂直抓取（`alpha = 0°`）** + 3mm 加深咬合（`z = 0.923 m`），避免手腕后仰触发关节限位。
4. **远端大位移碗的 55° 滚转手腕抓取（[_build_far_rolled_grasp](../versions/nopriv_v8.py#L533-L566)）**
   - 当 `moved_level1..5` 把碗推到距底座 `bowl_r > 0.77 m`（最远达 `0.95 m`）时，垂直向下抓取超出了 Panda 机械臂的工作空间，而普通前倾又会让 `20.8 cm` 宽的夹爪手掌撞击桌面。
   - 解决方案：沿径向 `u_r` 前倾 $\alpha \in [18^\circ, 60^\circ]$ 延伸手指触及距离，同时将手掌绕抓取轴**滚转 $\phi = 55^\circ$**，使宽大的手掌几乎平行于桌面悬空，双指斜向跨夹离底座最近的碗沿，硬生生多换出 `+5~15 cm` 无碰撞可达距离！
   - 同时利用平行夹爪绕 `z` 轴的 180° 对称性，强制将 `x_grasp` 翻转至 `+Y` 半球（`x_grasp[1] >= -0.15`），**彻底杜绝 180° 手腕翻转奇异点**。

---

### 3.6 本体感知闭环与 20 状态有限状态机（FSM）

没有 `sim.data.get_joint_qpos("wooden_cabinet_1_top_level")` 和物体实时位置，怎么知道每一步操作是否成功？完全靠 **Panda 机械臂自身的本体感知闭环**：

| 物理事件 | 特权版做法（Phase A） | **无特权版做法（Phase B 本体感知闭环）** |
| :--- | :--- | :--- |
| **判断初始姿态是否卡住** | 计算机械臂到所有家具 Mesh 的最小距离 | 检测 `eef_pos[2] < 1.10` 或 `eef_pos[1] < -0.22`，触发 `ESCAPE_INIT` 先向上/前抬出 |
| **判断把手是否夹住** | 结合把手真实坐标校验 | 夹爪闭合 8 步后检测双指间距 `grip_w = qpos[0] - qpos[1]`：空夹为 `0.001~0.0024 m`，夹住银色把手为 `0.013~0.022 m`；若 **`grip_w < 0.0045 m`** 判定抓空，自动微调 `(y_adj, z_adj)` 重试（最多 2 次） |
| **判断抽屉拉出是否滑脱/到位** | 读取 `drawer_qpos <= -0.145` | 记录抓紧瞬间 `pull_start_y = eef_pos[1]`；拉动中若 `grip_w < 0.0035` 且拉出 `< 0.13 m` 判定滑脱重试；当 **`eef_pos[1] - pull_start_y >= 0.158 m`** 判定抽屉完全拉开！ |
| **推算打开后抽屉内部投放点** | 读取 `wooden_cabinet_1_top_region` site 真值 | 抽屉为刚体，拉开瞬间记录 `open_handle_pos = eef_pos`，由抽屉固有结构几何推算内部中心：**`top_region_est = open_handle_pos + [0.0, -0.112, +0.002]`** |
| **判断碗是否抓稳 / 是否滑脱** | 检查 `bowl_pos[2] > 0.96` | 抬升至高度后检测 `grip_w`：空夹 `<= 0.0024 m`，捏住碗沿 `0.0033~0.011 m`；若 **`grip_w < 0.0028 m`** 判定滑脱，将该方向加入 `failed_rim_dirs`，重新 `REFINE_BOWL` 换方向重试（最多 2 次） |
| **追踪暂存释放后的碗位置** | 读取 `akita_black_bowl_1_main` | 释放时由当前 `eef_pos + grasp_offset_xy` 更新 `bowl_est` 粗估计，拉完抽屉后由 `REFINE_BOWL` 视觉再锁回 `< 2 mm` 精度 |

完整状态机流转图：

```mermaid
stateDiagram-v2
    [*] --> INIT_CHECK
    INIT_CHECK --> ESCAPE_INIT: eef_z < 1.10 或 eef_y < -0.22
    INIT_CHECK --> SCAN_BOWL_1: 初始安全
    ESCAPE_INIT --> SCAN_BOWL_1

    SCAN_BOWL_1 --> SCAN_CABINET: 碗置信度 > 0.65 且未贴边
    SCAN_BOWL_1 --> SCAN_BOWL_2: 未发现或贴边(扫描右侧)
    SCAN_BOWL_2 --> SCAN_CABINET

    SCAN_CABINET --> REFINE_BOWL: 需暂存且非远距碗
    SCAN_CABINET --> PRE_BOWL: 需暂存且远距碗(r>0.77)
    SCAN_CABINET --> PRE_HANDLE: 无需暂存(直接开抽屉)

    state 暂存子流程 {
        PRE_BOWL --> DESCEND_BOWL
        DESCEND_BOWL --> GRASP_BOWL
        GRASP_BOWL --> LIFT_BOWL
        LIFT_BOWL --> MOVE_TO_STAGE: grip_w >= 0.0028 (staging)
        MOVE_TO_STAGE --> LOWER_TO_STAGE
        LOWER_TO_STAGE --> RELEASE_STAGE
        RELEASE_STAGE --> LIFT_FROM_STAGE
    }
    LIFT_FROM_STAGE --> PRE_HANDLE

    state 开抽屉子流程 {
        PRE_HANDLE --> APPROACH_HANDLE
        APPROACH_HANDLE --> GRASP_HANDLE
        GRASP_HANDLE --> PRE_HANDLE: grip_w < 0.0045 (重试)
        GRASP_HANDLE --> PULL_DRAWER: 夹紧把手
        PULL_DRAWER --> PRE_HANDLE: 滑脱重试
        PULL_DRAWER --> RELEASE_HANDLE: pulled_dist >= 0.158m
        RELEASE_HANDLE --> RETRACT_HANDLE
    }
    RETRACT_HANDLE --> REFINE_BOWL

    REFINE_BOWL --> PRE_BOWL
    LIFT_BOWL --> REFINE_BOWL: grip_w < 0.0028 (换方向重试)
    LIFT_BOWL --> MOVE_TO_DRAWER: grip_w >= 0.0028 (抽屉已开)
    MOVE_TO_DRAWER --> LOWER_INTO_DRAWER
    LOWER_INTO_DRAWER --> RELEASE_BOWL
    RELEASE_BOWL --> LIFT_DONE
    LIFT_DONE --> [*]
```

---

## 4. 从 `nopriv_v1` 到 `nopriv_v8` 的关键迭代演进

无特权版本并非一蹴而就，而是通过 8 个严格版本化的闭环排错逐步推进到 97.22%：

| 版本 | 核心改动 | 评测集与成功率 | 发现并解决的根因问题 |
| :--- | :--- | :--- | :--- |
| [versions/nopriv_v1.py](../versions/nopriv_v1.py) | 首个纯视觉 + 本体感知全流程原型 | Smoke 13 题：**8 / 13 (61.54%)** | 首次无特权跑通全部 7 类任务；暴露 `light_1` 180° 手腕翻转、远距 `joint_4` 肘锁死 |
| [versions/nopriv_v2.py](../versions/nopriv_v2.py) | `x_grasp` 半球对齐消除手腕翻转 + 关闭默认布局暂存 | Smoke 13 题：**0 / 13 (0.00%)** | **反面验证**：关闭默认布局暂存导致开抽屉与 `wine_bottle_1` 三明治必撞 |
| [versions/nopriv_v3.py](../versions/nopriv_v3.py) | 恢复「近抽屉先暂存」+ `SCAN_BOWL_2` 回缩至 `[+0.05, 0.03, 1.24]` | Smoke 13 题：**10 / 13 (76.92%)** | 消除扫描阶段 Panda `joint_4 = -0.07 rad` 硬限位锁死 |
| [versions/nopriv_v4.py](../versions/nopriv_v4.py) | 两阶段木柜裁剪 + 银色把手条细定位 + 加深把手咬合 | Smoke 13 题：**9 / 13 (69.23%)** | 默认布局提速 ~60 步；暴露 `grip_w < 0.0040` 在 `table_1`（`gw=0.0037`）误报掉落 |
| [versions/nopriv_v5.py](../versions/nopriv_v5.py) | 修正 `ROBOT_BASE_XY` 为真实 `[-0.66, 0.0]` + 掉落阈值降至 `0.0028` | Smoke：**12 / 13 (92.31%)**；70 题分层：**65 / 70 (92.86%)** | 此前底座偏差 10cm 导致远距前倾角欠估 25° 锁肘；6/7 维度达 10/10，背景纹理 5/10 失误 |
| [versions/nopriv_v6.py](../versions/nopriv_v6.py) | 甜区暂存 + 暂存后纯垂直抓（`alpha=0°`）+ 全局 `wb_scale` 缓存 | 70 题分层：**69 / 70 (98.57%)**；Objects Layout：**38 / 45 (84.44%)** | 解决 5 个外侧暂存触发腕部限位问题；背景纹理分层 10/10，仅 `initstate_4` 因滑脱超时 19 步 |
| [versions/nopriv_v7.py](../versions/nopriv_v7.py) | 垂直碗沿抓加深 3mm（`z=0.923m`）+ 收紧状态收敛阈值 | **全量 324 题：307 / 324 (94.75%)** | 5/7 维度 100%（含 `Robot Initial States` 45/45）；暴露 10 个纯黑桌面匹配偏移 |
| **[versions/nopriv_v8.py](../versions/nopriv_v8.py)** | **木柜检测升级为暖深棕木质色度（`R - B > 3.0, R >= G`）** | **全量 324 题：315 / 324 (97.22%)** | **10/10 纯黑桌面全部攻克**，`Background Textures` 跃升至 **45/45 (100%)**，**6/7 维度满分**！ |

---

## 5. 局限性分析与启示

### 5.1 剩余 9/324 个失败案例分析
`nopriv_v8.py` 全部 9 个未通过任务均集中在 `Objects Layout` 中的极端大幅位移变体（`moved_level2_sample1`、`moved_level3_sample1/2/4`、`moved_level4_sample1/3/4`、`moved_level5_sample2/4`）。这与拥有完美仿真真值的特权版 `solver_v9.py` 的 8 个失败项高度重合——其物理瓶颈主要在于 Panda 机械臂的极限可达球面（部分 `moved_level3..5` 将木柜或碗放置在距底座超过 `0.95 m` 或紧贴其他重型家具的极端构型），属于机械臂运动学边界问题，而非视觉感知失效。

### 5.2 方法论启示（对 Code-as-Policy / 具身智能的参考）
1. **主动视角控制（Active Vision）比被动多视角鲁棒得多**：把感知绑定在受控俯拍的眼在手相机上，直接将「任意外部视角泛化」和「外部相机噪声」降维成结构不变量。
2. **已知物理先验 + 几何约束能以极低算力达到毫米级精度**：`nopriv_v8.py` 仅用纯 NumPy + OpenCV 在 CPU 上单步耗时不足毫秒级，不需要任何 GPU 推理即可处理 `128×128` 乃至 `256×256` 图像。
3. **色度（Chromaticity）远比纯亮度（Luminance）更稳健**：从 `v7` 到 `v8` 的 10 个纯黑桌面修复证明，结合白平衡后的物理材质色度差（如木质的 $R - B > 3.0$）是区分语义相似亮度区域的关键。
4. **本体感知是无特权策略的「隐形传感器」**：在没有触觉阵列和仿真接触真值时，夹爪指距 `grip_w` 和末端位移就是极其可靠的二值接触/成功验证信号，使得确定性规则策略也能具备自动纠错与重试能力。

---

## 6. 相关文件与演示视频索引

- **无特权冠军代码**：[versions/nopriv_v8.py](../versions/nopriv_v8.py)
- **特权版对照冠军**：[versions/solver_v9.py](../versions/solver_v9.py)
- **官方全量 324 题 JSON 报告**：[results/nopriv_v8_full324.json](../results/nopriv_v8_full324.json) ｜ [results/v9_full324.json](../results/v9_full324.json)
- **无特权版 7 大维度 256×256 实录演示视频（双视角 `agentview | eye-in-hand`）**：
  - 背景纹理（纯黑桌面 `table_25`）：[videos/phaseB_nopriv_v8_bg_table_25.mp4](../videos/phaseB_nopriv_v8_bg_table_25.mp4)
  - 光照条件（`light_40`）：[videos/phaseB_nopriv_v8_light_40.mp4](../videos/phaseB_nopriv_v8_light_40.mp4)
  - 相机视角（`view_0_0_131`）：[videos/phaseB_nopriv_v8_view_0_0_131.mp4](../videos/phaseB_nopriv_v8_view_0_0_131.mp4)
  - 语言指令（`language_1`）：[videos/phaseB_nopriv_v8_lang_1.mp4](../videos/phaseB_nopriv_v8_lang_1.mp4)
  - 传感器噪声（`noise_1`）：[videos/phaseB_nopriv_v8_noise_1.mp4](../videos/phaseB_nopriv_v8_noise_1.mp4)
  - 初始姿态（`initstate_494`）：[videos/phaseB_nopriv_v8_init_494.mp4](../videos/phaseB_nopriv_v8_init_494.mp4)
  - 物品摆放（杂物 `add_10` / 远距位移 `moved_level5_sample1`）：[videos/phaseB_nopriv_v8_layout_add_10.mp4](../videos/phaseB_nopriv_v8_layout_add_10.mp4) ｜ [videos/phaseB_nopriv_v8_layout_moved_level5_sample1.mp4](../videos/phaseB_nopriv_v8_layout_moved_level5_sample1.mp4)
