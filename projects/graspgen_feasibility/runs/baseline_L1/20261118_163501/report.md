# L1 首轮固定场景基线实验

输入：2026-11-18 重新拍摄和分割的 L1；UR5 + Robotiq-2F-140；实测点云输入 GraspGen，PyBullet 执行。

**这是 5 个目标各一次固定种子的场景内实验，不是多次重复统计，也不代表真实机械臂成功率。**

| 目标 | 输入点 | 候选数 | 通过筛选 | 执行次数 | 首个可行候选成功 | 最终完成 | 推理时间（秒） |
|---|---:|---:|---:|---:|---|---|---:|
| cup | 4730 | 64 | 2 | 1 | 是 | 是 | 0.802 |
| milk | 1064 | 64 | 1 | 1 | 是 | 是 | 0.532 |
| pill | 2034 | 64 | 8 | 3 | 否 | 是 | 0.507 |
| lotion | 438 | 64 | 4 | 4 | 否 | 否 | 0.518 |
| VE | 1544 | 64 | 0 | 0 | 否 | 否 | 0.578 |

首个通过筛选的候选完成任务：2/5；前三个可行尝试内完成：3/5；允许耗尽可行候选后完成：3/5。

共生成 320 个候选，通过筛选 15 个。这里的筛选主要覆盖到达抓取前位置及接近过程，搬运和放置还会进一步检查，因此通过筛选不等于完整任务一定可行。

推理时间仅为已加载模型后的 GPU 采样时间，不含模型加载、筛选、规划、模拟和动画保存。未记录独立的整轮阶段耗时或显存峰值，不用上述数值代替端到端耗时。

## 执行明细与失败样例

### cup

筛选拒绝分类：`{"ik_unreachable": 33, "ik_branch_discontinuity": 11, "pregrasp_collision": 12, "approach_collision": 6}`。

- 第 1 次，候选 33，原始模型分数排名 39/64，分数 0.6501：完整任务成功；抓起保持判定 通过。[动画](cup/execution/candidate_33/pick_place.gif)。

### milk

筛选拒绝分类：`{"pregrasp_collision": 18, "ik_unreachable": 32, "ik_branch_discontinuity": 6, "approach_collision": 7}`。

- 第 1 次，候选 33，原始模型分数排名 47/64，分数 0.3970：完整任务成功；抓起保持判定 通过。[动画](milk/execution/candidate_33/pick_place.gif)。

### pill

筛选拒绝分类：`{"ik_unreachable": 30, "approach_collision": 4, "pregrasp_collision": 9, "ik_branch_discontinuity": 13}`。

- 第 1 次，候选 31，原始模型分数排名 1/64，分数 0.8927：失败；抓起保持判定 通过。[动画](pill/execution/candidate_31/pick_place.gif)。
  失败阶段：`transfer`；原因：PlanningError: ik_unreachable: position_error=0.0411, angle_error=0.0162。
- 第 2 次，候选 45，原始模型分数排名 14/64，分数 0.7509：失败；抓起保持判定 通过。[动画](pill/execution/candidate_45/pick_place.gif)。
  失败阶段：`transfer`；原因：PlanningError: ik_unreachable: position_error=0.0033, angle_error=0.0013。
- 第 3 次，候选 33，原始模型分数排名 44/64，分数 0.4939：完整任务成功；抓起保持判定 通过。[动画](pill/execution/candidate_33/pick_place.gif)。

### lotion

筛选拒绝分类：`{"ik_unreachable": 24, "pregrasp_collision": 17, "ik_branch_discontinuity": 12, "approach_collision": 7}`。

- 第 1 次，候选 40，原始模型分数排名 4/64，分数 0.7995：失败；抓起保持判定 通过。[动画](lotion/execution/candidate_40/pick_place.gif)。
  失败阶段：`placement_verification`；原因：最终位置、姿态高度或静止速度未满足放置判定；未抛出程序异常。
- 第 2 次，候选 36，原始模型分数排名 8/64，分数 0.7817：失败；抓起保持判定 通过。[动画](lotion/execution/candidate_36/pick_place.gif)。
  失败阶段：`placement_verification`；原因：最终位置、姿态高度或静止速度未满足放置判定；未抛出程序异常。
- 第 3 次，候选 55，原始模型分数排名 16/64，分数 0.6958：失败；抓起保持判定 通过。[动画](lotion/execution/candidate_55/pick_place.gif)。
  失败阶段：`retreat`；原因：PlanningError: ik_unreachable: position_error=0.0084, angle_error=0.0021。
- 第 4 次，候选 17，原始模型分数排名 28/64，分数 0.5120：失败；抓起保持判定 通过。[动画](lotion/execution/candidate_17/pick_place.gif)。
  失败阶段：`placement_verification`；原因：最终位置、姿态高度或静止速度未满足放置判定；未抛出程序异常。

### VE

筛选拒绝分类：`{"ik_unreachable": 40, "ik_branch_discontinuity": 9, "pregrasp_collision": 12, "approach_collision": 3}`。

没有通过筛选的候选，因此未执行物理抓取；本目标计为任务失败。


## 失败解读

本轮 4/5 个目标至少一次通过抓起保持判定，但只有 3/5 完成搬运放置。两项指标不能混用。

pill 的前两个候选能抓起，但搬运姿态求解未满足精度要求。lotion 的四个候选都通过抓起保持判定，三个最终放置失败、一个撤回求解失败；动画和最终状态显示候选 40、17 的物品掉出有限桌面后继续下落，候选 36 远离放置区且未静止。这些是几何、控制与动力学共同作用的系统失败，不能仅归因于点云缺失或 GraspGen。

VE 的拒绝原因是 40 个姿态求解误差超限、9 个关节解不连续、12 个抓取前位置碰撞、3 个接近碰撞。ik_unreachable 在当前代码中表示本次逆解未达到位置 2 毫米、角度 2 度阈值，不是已证明机械臂绝对不可达。

320 个候选中 305 个被拒绝：159 个逆解误差超限、51 个逆解不连续、68 个抓取前碰撞、27 个接近碰撞。后续应分别分析 GraspGen 候选质量和机器人可执行性，不能把系统筛选通过率直接叫作 GraspGen 准确率。

[成功与失败执行对照](execution_comparison.png)。

## 固定条件与判定

- 每目标 64 候选，推理种子 1000，规划种子 7；模型权重哈希、输入哈希、代码文件哈希及完整配置见 protocol.json 和 summary.json。
- 沿用上一阶段的 2 毫米体素、8 毫米连通半径、最大连通簇处理；实验期间未为某个目标修改点云、碰撞体或候选姿态。
- 每次尝试都恢复原始场景。按模型分数从高到低选择通过筛选的候选，直到完整任务成功或候选耗尽；不是依次清空桌面。
- 当前执行器没有三次上限。“前三次成功”是已执行序列的前三个可行候选统计，不是原始模型分数前三名；没有可行候选也算失败。
- 抓取要求抬高至少 10 厘米，并在 720 个仿真步保持阶段至少 95% 时间双指接触。放置要求水平误差小于 5 厘米、高度误差小于 1 厘米，线速度小于 0.01 米/秒、角速度小于 0.1 弧度/秒，并通过碰撞检查。
- 物体通过物理接触运动，没有绑定到夹爪；规划中的负载碰撞近似不等于物理约束。

## 解释范围

lotion 底部缺失、物体背面和部分轮廓由圆柱碰撞近似表示；质量和摩擦系数统一为假设值。非目标物品在当前试验中是静态障碍物。背景键盘等未建模，L2/L3 尚未纳入本轮，不能将结果直接写成全部场景或真实系统的总体成功率。

下一轮应保留这些成功和失败结果，先诊断候选筛选与搬运失败，再在固定协议下加入不同种子及更多独立场景。算法或几何修改后的运行单独记录，不能覆盖本轮基线。

## 文件

- `summary.json`：逐目标、逐尝试指标及来源校验结果。
- `protocol.json`：配置、种子、判定标准、代码与模型哈希。
- `<物品>/candidates/`：GraspGen 候选及推理报告。
- `<物品>/planning/screening.json`：全部 64 候选的筛选结果和拒绝理由。
- `<物品>/execution/`：全部实际尝试的结果、轨迹、动画，包含失败。
- `<物品>_console.log`：完整控制台日志。
