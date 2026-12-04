# 两项实验性方法：局部观测排序与完整动作前瞻

这两个模块在预训练 GraspGen 之上工作，不训练网络，不修改原始候选的姿态、分数、编号与来源文件，不降低 4 mm 规划间隙和原有完整抓取成功标准。默认关闭，可以分别启用。代码实现不等于已经证明成功率提高。

## 1. 局部观测可信度排序

实现：[`simulation/observation_ranking.py`](../../simulation/observation_ranking.py)。

对融合场景的实测目标点，使用保存的 `T_view_camera_table`（桌面到相机）、对齐深度内参和深度图进行重投影。对于相机深度 `d`、查询点相机深度 `z` 和容差 `τ=8 mm`：

- `|d-z|≤τ`：表面观测支持。
- `d>z+τ`：相机看见该点位置为空；若查询的是表面点，则与该表面矛盾。
- `d<z-τ`：被前面的表面遮挡；作为未知，不当成矛盾。
- 深度无效、像素越界、点在相机后方：未知。

点的可信度为“支持它的视角中最大有效帧比例”乘以“1−矛盾视角占可比较视角的比例”。第二视角被遮挡，不会惩罚可靠的单视角表面。`valid_count.npy / frames_used` 表示观测可用率，不是深度方差；原始帧未保存，第一版没有逐像素时序方差估计。

在已经验证过坐标映射的 GraspGen 夹爪坐标系中，X 为闭合方向，Z=0.2 m 为 TCP。用闭合体积内左右两侧的实测边缘点近似指垫接触区域，取较弱一侧的平均可信度。缺少一侧接触点时将该侧记为未知。另对张开夹爪的外缘做 12 cm 接近扫掠采样，统计未被任一视角证实为空的比例。

排序分数：`selection_score = normalized_model_score − 0.35 × contact_uncertainty − 0.15 × approach_unobserved_fraction`。原始 `score` 保持不变；模型分数在每件物品的固定候选池内做 min-max 归一化，常数分数映射为 1。权重只是待验证初值，不能在最终测试布局上挑到“成功”为止。

输出 `observation_ranking.json` 保存每个候选的原分、排序分、两侧采样点数、可信度、接近未知比例、输入哈希和计算耗时。它不表示抓取成功概率，也不能替代碰撞、力闭合或物理仿真检查。

当前仅支持带 `registration`、`fusion_report` 和采集来源哈希的融合场景。缺少这些信息会明确拒绝，不会静默退回另一种算法。深度、报告和融合报告检查已有哈希；配准文件、有效帧计数记录本次哈希供复现。只有初始观测，搬动物体后的新显露区域仍未被重新观测；本版不声称实现主动补拍。

## 2. 完整动作前瞻清障

实现：[`simulation/clearing_lookahead.py`](../../simulation/clearing_lookahead.py)，由 [`automatic_clearing.py`](../../simulation/automatic_clearing.py) 接入。

原算法接受先通过完整单次搬运预演的动作。新算法在独立分支中继续尝试后续目标抓取，只有找到通向全部请求目标的完整方案才允许执行第一步，然后在实际达到的状态上重新规划。

1. 保留原有候选级阻挡图。每个候选对应一个可选阻挡物集合。
2. 对分支内已经搬走的阻挡物，原被阻挡候选只获得“可以尝试”的资格，不因此成为可执行抓取。
3. 结合当前分支物体位置生成暂存落点。所有落点仍需通过原有完整动作预演。
4. 每次预演使用独立进程，执行接近、闭合、抬升、保持、搬运、放置和返回。成功后保存实际达到的物体位姿、速度和机器人关节状态，作为子分支初始状态。
5. 闭合、抬升等阶段新发现的可移动阻挡物会反馈到当前分支，继续考虑其清障动作。
6. 有限宽度 beam search 保留少量后续分支。完整方案按代价排序，选定首个实际动作。找不到完整方案时返回 `needs_review`，不会执行仅局部成功的清障。

完整方案代价：`清障物体数 + 0.02 × 总关节 L1 行程（弧度） + 0.25 × 累积观测降分`。关节行程包括返回 home；不是末端运动距离。关闭观测模块时最后一项为零。碰撞违规始终硬拒绝。本版未计算整段最小碰撞余量的软风险分数。

默认 beam 宽度 2，最多前瞻 2 次清障，每节点最多尝试 12 次、接受 3 个成功子分支，最多考虑 2 个暂存位置；还受每轮总预演次数、单次预演超时和搜索时间上限约束。`configs/innovation_L2.json` 允许从全部 200 个候选中按序尝试，但不会绕过 12 次节点预算。900 秒上限仅作用于前瞻阶段；初始场景检查和候选 IK 筛选另计，总运行时间包含所有阶段。

局限：分支裁剪可能丢掉可行方案；初始阻挡图中的拒绝候选不会在子分支重新做完整筛选；已搬动物品不能二次搬运；未搬动物品若偏离原始位姿则拒绝复用候选；代理模型、静态非活动障碍物和假设物性沿用基线。独立仿真分支不复制 Bullet 的接触求解器内部缓存，预演通过也不能保证执行通过，实际失败仍立即停止。无全局最优保证。

输出 `round_*/lookahead.json` 保存尝试的父分支、完整计划、代价、预算与选中计划；每个 `preview_*/request.json` 保存分支起点，`preview_result.json` 保存达到的状态。核验程序检查父子状态连续、选中计划覆盖目标、实际执行与原候选一致。预演成功次数和实际目标成功次数分开。

## 3. 如何使用

### 工作台

重新启动 Grasp Studio，在 L2 双视角场景的“目标与任务”面板选择：

- 都不勾选：当前算法基线。
- 只勾“观测可信度排序”：方法 A。
- 只勾“完整动作前瞻”：方法 B。
- 两项都勾：A+B。

这些设置只影响“生成候选”和“自动清障抓取”，固定方案回放不受影响。工作台仍会新生成候选；严格消融应使用下面的共享候选池命令。

![两个独立实验开关](assets/innovation_controls.png)

### 命令行：复用相同的历史 200 候选池

在 `D:\3D_Vision\projects\graspgen_feasibility` 中执行；输出目录必须是新目录。

```powershell
# 仅检查观测排序，不执行机械臂动作
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/innovation_L2.json --observation-ranking --prepare-only --output runs/innovation_tests/ranking_check

# 两个改进同时启用，完整自动搜索
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/innovation_L2.json --observation-ranking --lookahead --output runs/automatic_clearing/innovation_combined

# 四组消融，顺序运行；可能耗时较长
.\.venv-sim\Scripts\python.exe -m simulation.innovation_experiment --config configs/innovation_L2.json --output runs/innovation_ablation/L2_first

# 可只运行某一组
.\.venv-sim\Scripts\python.exe -m simulation.innovation_experiment --methods lookahead --output runs/innovation_ablation/L2_B
```

四组实验共用 `candidate_root`，保持候选、场景、碰撞标准及预演次数上限一致。各算法不必耗尽预算；报告实际预演次数和包括筛选、规划、执行在内的总耗时，不把新增搜索计算视为免费。汇总文件为 `comparison.json` 和 `comparison.md`。未完成任务的低搬动次数不能解释为更优。

## 4. 验证与贡献边界

单元回归覆盖重投影方向、遮挡与矛盾区分、无效深度、排序但不改姿态、选择较低代价完整计划、死路不执行、完整动作新阻挡反馈、预算耗尽、过期目标拒绝、分支记录篡改及界面参数传递。

```powershell
.\.venv-sim\Scripts\python.exe -m unittest tests.test_innovation_methods tests.test_automatic_clearing tests.test_clearing_audit tests.test_workbench tests.test_sequential_recovery tests.test_graspgen_bridge -q

# 明确选取历史候选的真实物理集成回归，不是公平性能实验
.\.venv-sim\Scripts\python.exe -m tests.verify_innovation_physics --output runs/innovation_tests/L2_physics_check
```

物理回归固定 cup 38、milk 33、VE 67/190，保留全部五件物品。其目的是验证真实分支状态传递、失败候选、暂存位置选择和连续执行。生产算法、配置和四组消融中没有这些候选编号，不得将此回归结果当作完整候选池自动搜索成功率。

请使用不同摆放布局划分调参集和测试集，分别评价输入退化下的前 K 候选成功率、目标完成率、清障次数和全流程耗时。只在 L2 上跑通或同一布局换随机种子，不能证明泛化。观测不确定性抓取、障碍重排已有相关研究；本项目的主张应限定为具体的 GraspGen 后处理和有限预算完整动作选择方法，收益仍需消融实验支持。

## 5. 2026-12-02 首轮实现验证

- 上述六个测试模块共 49 项回归通过。浏览器检查确认两开关可独立选择，单视角场景禁用观测排序；后端对不支持的场景和非法开关类型均拒绝。
- L2 的五件物品共 1000 个原始候选完成观测排序，耗时约 1.46 秒；原始候选文件哈希未变化。该时间只代表观测排序。
- [物理集成回归](../../runs/innovation_tests/L2_physics_20261202_v1/integration_result.json)：12 次预演得到两条完整方案，代价分别约 2.7464 和 2.7689，选择前者。所选 cup 暂存点为 `[0.20,-0.35]`，milk 为 `[0.65,0.25]`，VE 最终落点为 `[0.50,0.31]`（虚拟机器人坐标，米）。顺序为 cup 38 → milk 33 → VE 190；VE 67 在抬升预演失败。全部动作连续执行成功，双指接触比例均为 1.0；最低抬升分别为 0.141184、0.140092、0.136300 m。总回归耗时约 356.4 秒。
- [记录核验](../../runs/innovation_tests/L2_physics_20261202_v1/integration_audit.json)确认分支与执行状态连续、全部原始物体保留、邻居仍参与碰撞、候选姿态和文件哈希不变。[回归动画](../../runs/innovation_tests/L2_physics_20261202_v1/sequence.gif)。这是受限历史候选集成测试，不是完整候选池自动搜索成功率。
- [完整池 A+B 试跑](../../runs/automatic_clearing/innovation_AB_L2_20261202_v1/summary.json)在约 978 秒后仍处于初始候选筛选，已保存 cup 和 lotion 的筛选结果。本次主动停止并保留为 `interrupted`，未执行动作，不能计为成功或算法判定不可行。初始筛选开销是后续实验需要记录和改善的实际问题。

四组完整消融尚未完成，因此当前不作“成功率提高”或“清障更少”的结论。
