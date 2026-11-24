# 新版 L2 双视角融合与抓取（2026-11-20）

本次使用新摆放的 `L2-V1` 和 `L2-V2`，没有将旧 L2 点云或抓取候选混入新场景。两份用户分割均通过来源哈希和像素重叠检查。

**最新结果（2026-11-23）：从原始布局连续完成 cup → milk → VE 的抓取与放置，VE 任务完成。** [成功运行报告](../../runs/ve_recovery/L2_multiview_expanded_20261123/report.md)与[完整动画](../../runs/ve_recovery/L2_multiview_expanded_20261123/sequence.gif)已保存。本次是自动清障结果加上扩展候选后选定方案的连续验证；独立 200 候选全自动搜索仍为中断状态，二者分开记录。具体过程与边界见本文末尾。

## 融合方式与检查结果

实际采集目录为 `runs/gemini_static/L2-V1` 和 `runs/gemini_static/L2-V2`；分割记录分别为 `20261120_142521_481035` 和 `20261120_142743_889622`。两视角均固定机位采集 20 帧，整图有效深度比例分别为 87.17% 和 78.15%，均未触发采集静止性警告。此比例不代表物品表面测量完整度。

两机位变化较大，139 对图像匹配中仅 49 对具有有效三维深度，初始配准仅有 11 个 25 mm 范围内的一致点。因此没有直接采用旧双视角入口需要的 30 个匹配点验收，而是把该结果仅作为初始化，再用多个同名物体表面和桌面约束估计**一个共享刚体修正**。没有逐件物体独立移动来强行对齐。

局部法向由 20 邻域 PCA 估计。配准使用距离 12 mm 内、法向夹角余弦绝对值大于 0.9 的平滑表面对应，迭代内裁去残差最高的 20%，各物品平衡加权。每三个移动视角点留出一个不参与目标函数；桌面先沿用 8 mm 原始平面内点筛选，再将一半点留作检查。留出样本与训练样本来自同次采集，不能当独立场景或完整表面真值。

| 检查区域 | 留出匹配表面 P95 残差 |
|---|---:|
| cup | 3.91 mm |
| milk | 4.50 mm |
| pill | 3.86 mm |
| VE | 3.23 mm |
| 桌面平面内点 | 3.82 mm |

桌面法向差约 0.22°。上述残差仅覆盖可匹配表面；新露出的物体侧面离原点云较远，不应把其最近邻距离直接解释为配准误差。当前仍有边缘噪声与局部错层，不能宣称获得闭合、精确的完整物体。

## 有选择地融合，保留拒绝证据

| 物品 | V1 预处理点 | V2 预处理点 | 最终模型输入点 | 使用方式 |
|---|---:|---:|---:|---|
| cup | 3626 | 3796 | 5522 | 两视角融合去重 |
| lotion | 775 | 105 | 775 | 仅 V1；拒绝 V2 不一致点团 |
| milk | 801 | 938 | 1290 | 两视角融合去重 |
| pill | 1394 | 1188 | 2059 | 两视角融合去重 |
| VE | 1586 | 820 | 2011 | 两视角融合去重 |

总计 11657 个实测点。V2 的 lotion 最大点团只有 105 点，与 V1 lotion 表面的距离中位数约 49.12 mm，30 mm 内重叠比例为 0。结合其严重遮挡，本次拒绝该物品在 V2 的观测，不把它补成第二个瓶身，也不删除场景中的 lotion。被拒绝点仍保存在融合目录的 `objects/lotion/view2_table_points.npy`。

先对各视角按既有高度、2 mm 体素和最大连通域规则处理，再执行刚体变换和融合去重。每个融合点均保存视角编号及原预处理点索引，可继续追溯至原深度像素。GraspGen 输入不使用圆柱表面补点，也不按拟合圆柱裁剪实测点。

![融合点云](../../runs/reconstructed_scenes/L2_multiview_20261120_v1/pointcloud_preview.png)

## 碰撞模型的改动与局限

原单视角外包范围圆柱在这次布局中导致 cup–VE 穿透 6.49 mm、lotion–VE 穿透 5.76 mm，失败场景保留在 `runs/reconstructed_scenes/L2_20261120_view1_control`。新入口改用实测侧面拟合圆柱中心和半径：排除顶部平面，使用稳健最小二乘，不读取目标成功候选或物体碰撞距离来拟合尺寸。

拟合要求至少 100 个侧面点、至少 60° 可见侧面弧度，以及至少 80% 侧面点在拟合半径 5 mm 范围内。这是本轮开发使用的模型适配检查，不是预先冻结的独立基准实验，也不是精确几何保证。新场景初始物体穿透检查、机器人初始碰撞检查及夹爪坐标映射通过，仍使用原有 1 mm 初始穿透容限和 4 mm 规划间距。

尤其需要保留的限制：VE 的侧面径向误差 P95 约 13.95 mm，lotion 约 5.55 mm，仍有偏离圆柱的测量点。全部原始有效深度参与的回投诊断也有较大误差尾部。两个视角中，VE 代理可见轮廓 IoU 约 0.794/0.636，lotion 约 0.716/0.489。不能把“初始代理不穿透”解释为其真实外形已经准确。

![原照片与碰撞代理回投对照](../../runs/reconstructed_scenes/L2_multiview_20261120_v1/reprojection_check.png)

当前仅在这些近似模型上进行仿真。直立圆柱不表达盖子台阶、中空结构或软包装；质量 0.09 kg、摩擦 1.2 为假设，非活动物体固定。虚拟桌面为矩形，原照片中的桌面缺口、键盘等背景不在模型中，因此暂存区域也不能当作真实桌面的可用区域。

## 复现入口

```powershell
# 已保存融合场景上的新一轮自动抓取
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/automatic_clearing_L2_multiview.json

# 从本次两份逐视角点云导出重新融合，输出路径需为未存在的新目录
.\.venv-vision\Scripts\python.exe fuse_segmented_views.py --config configs/reconstruction_L2_multiview_20261120.json --prepared runs/measured_candidates/L2_20261120_view1 runs/measured_candidates/L2_20261120_view2 --output runs/reconstructed_scenes/L2_multiview_replay
```

双击入口：`launchers/start_automatic_clearing_L2_multiview.cmd`。原 `start_automatic_clearing_L2.cmd` 仍指向旧 L2，避免混淆两种布局。融合、重建相关 7 项测试通过，包括局部圆柱表面拟合、仅有顶面时拒绝和多物体共同刚体变换恢复。

证据目录：`runs/reconstructed_scenes/L2_multiview_20261120_v1`。`fusion_report.json` 保存配准、点云选择和拟合误差；`preparation_audit.json` 保存来源核对与回投诊断；`simulation_check/validation.json` 保存初始模型检查。

首次推理目录 `runs/automatic_clearing/L2_multiview_20261120_v1` 因沙箱禁止 ZMQ 初始化而停止，未执行抓取。沙箱外重试目录为 `runs/automatic_clearing/L2_multiview_20261120_v2`。

## 每物品 64 个候选：两步清障成功，VE 任务未完成

运行 `L2_multiview_20261120_v2` 已结束，状态为 `needs_review`。五件物品均使用本次测量点重新推理，固定种子 1000，每件 64 个，共 320 个候选；没有复用旧布局的候选。来源核验见该目录的 `candidate_input_audit.json`。

| 实际执行顺序 | 物品 / 原候选编号 | 暂存位置 x/y | 保持阶段最低抬升 | 双指接触占比 | 放置平面误差 | 完整动作 |
|---|---|---|---:|---:|---:|---|
| 1 | cup / 38 | 0.20 / -0.35 m | 14.12 cm | 100% | 12.76 mm | 成功 |
| 2 | milk / 33 | 0.65 / 0.25 m | 14.03 cm | 100% | 1.85 mm | 成功 |

两步均完成夹持、抬升、保持、搬运、松开、稳定放置和返回初始关节姿态。执行记录连续，原始五个物体全部保留；没有把成功预演当成实际执行，也没有回滚、删除或瞬移执行物体。`audit.json` 中 `passed=true` 只表示这两步执行记录通过核验，`task_complete=false` 才是本次 VE 任务的完成状态。

![实际执行帧](../../runs/automatic_clearing/L2_multiview_20261120_v2/sequence_overview.png)

[查看连续执行动画](../../runs/automatic_clearing/L2_multiview_20261120_v2/sequence.gif)。此动画只包含两次实际执行，不包含被拒绝的预演。

总计 16 次完整动作预演，其中 2 次成功并授权执行，14 次被拒绝。总耗时 572.85 秒，包含本次推理、筛选、预演、执行与动画生成；不能与只计推理或复用候选的耗时直接比较。

### 第三轮为什么停止

搬开 cup 和 milk 后，VE 的接近路径有 3 个候选通过，但完整动作均在抬升规划前被拒绝：

| 目标 | 已通过接近检查的候选 | 完整预演发现的阻挡 |
|---|---|---|
| VE | 11、38 | 闭合夹爪与 pill 距离分别仅 0.735、1.462 mm |
| VE | 9 | 夹持后的 VE 与 lotion 轻微相交，约 0.048 mm |
| pill | 36、57、48、9、40 | 闭合夹爪与 lotion 不满足间距 |
| lotion | 33、48、40、9、38 | 闭合夹爪与 pill 不满足间距 |

规划仍要求 4 mm 间距。正距离小于 4 mm 也会被拒绝，不能把所有拒绝都写成已经发生实体碰撞；执行阶段的 1 mm 穿透容限是另一项检查。闭合阶段物体可能产生接触位移，因此“张开夹爪可以接近”不能保证“闭合后可以离开”。

2026-11-21 增补 `simulation.audit_clearing_lift_starts`：从各预演记录恢复全部关节、物体、夹持相对位姿，在独立碰撞查询中核对抬升的起始状态。14 次失败的起始状态均已不满足原有间距，详见 `lift_start_audit.json`。因此仅更换后续抬升方向，无法让这些起始状态按原标准通过；此结论不证明其他抓取候选或其他策略不存在。

这轮结果暴露了当前候选上的 pill–lotion 清障循环，不能把“尚未找到完整动作”写成场景必定无解，也不能把两步清障写成 2/5 的抓取成功率：本轮指定目标为 VE，其余物体仅作为清障动作按需选择。最终 VE 仍在原处。

```powershell
# 核验已有执行记录，不运行新的抓取
.\.venv-sim\Scripts\python.exe -m simulation.audit_automatic_clearing runs/automatic_clearing/L2_multiview_20261120_v2
# 复核失败预演的抬升起始间距，仅进行独立碰撞查询
.\.venv-sim\Scripts\python.exe -m simulation.audit_clearing_lift_starts runs/automatic_clearing/L2_multiview_20261120_v2
```

审计模块补充了部分完成状态，分别报告记录核验与任务完成；新增 6 个回归测试覆盖虚假完成、最终状态跳变、未执行物体候选变动和失败预演状态一致性。与自动清障、连续执行回归合计 18 项通过。

## 独立扩展实验：每物品 200 个候选

为检查候选覆盖不足的问题，新增配置 `configs/automatic_clearing_L2_multiview_200.json`，运行目录 `runs/automatic_clearing/L2_multiview_20261121_200`。此轮从原始布局初始化，是新一轮实验，不是接续或回滚上轮的物理执行。

五件物品各推理 200 个候选，共 1000 个，种子仍为 1000；输入点云、模型权重、碰撞代理、4 mm 规划间距、33 个 IK 初值、暂存网格和成功标准均保持一致。每轮最多 60 次预演、最多 5 次实际动作。此前请求 256 个候选被入口的 200 上限在推理前拒绝，目录 `L2_multiview_20261121_256` 仅保留配置失败记录，不计为抓取实验。

`candidate_input_audit.json` 验证模型输入与上轮逐点一致，全部来自融合测量点。重新推理的前 64 个候选矩阵与上轮数值接近，但并非逐位相同（最大矩阵元素差约 0.0000135），因此使用各自的来源哈希和候选记录，不声称直接复用了原候选数组。这是单个场景的一次预算扩展验证，不能单独估计统计成功率或证明算法普遍优于另一方法。

```powershell
# 独立运行 200 候选预算实验，输出为新目录
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/automatic_clearing_L2_multiview_200.json
# 核验两轮的输入及候选来源，不执行机器人动作
.\.venv-sim\Scripts\python.exe -m simulation.audit_fused_candidate_inputs runs/automatic_clearing/L2_multiview_20261121_200 --reference runs/automatic_clearing/L2_multiview_20261120_v2
```

2026-11-23 检查时，该自动搜索的进程已不存在，原状态文件仍停留在 `running`，实际中断原因无法从现有记录确定。已保留原文件为 `summary_last_checkpoint.json`，并把状态标记为 `interrupted`。该轮只完成 cup / 66 的实际搬运，第二轮仅保存了 lotion 的候选筛选结果；VE / 88 的首轮完整预演因闭合阶段与 lotion 相交而被拒绝。该目录不是完整成功实验，也没有足够记录计算完整流程耗时。

## 扩展候选后的连续抓取成功（2026-11-23）

### 找到可执行的 VE 候选

先在独立预演中恢复 64 候选自动实验搬开 cup、milk 后保存的物体位姿、全部关节位置和速度。从扩展批次中选择此前接近检查通过或仅被 cup、milk 阻挡的 VE 候选，按得分降序逐个进行完整动作预演，首个通过后停止。这一步只是条件预演，未接续旧进程执行；记录在 `runs/automatic_clearing/L2_checkpoint_candidates_20261123`。

| 预演次序 | VE 原候选编号 | 结果 |
|---|---:|---|
| 1 | 67 | 抬升起始夹爪与桌面仅距 1.93 mm，未达 4 mm |
| 2 | 184 | 夹持物与 lotion 相交约 0.024 mm |
| 3 | 80 | 夹爪与 lotion 仅距 0.689 mm，未达 4 mm |
| 4 | 190 | 完整动作预演通过 |

随后使用一个新的连续物理仿真，从**原始布局**实际执行下列三步。前两步使用原 64 候选批次，VE 使用扩展批次的原始第 190 号候选，编号均为从 0 开始的数组索引。没有修改 GraspGen 输出矩阵；每一步仅进行原有夹爪坐标映射。

### 三步实际执行结果

运行目录：`runs/ve_recovery/L2_multiview_expanded_20261123`。

| 顺序 | 物品 / 候选编号 | 放置 x/y | 保持阶段最低抬升 | 双指接触占比 | 放置平面误差 | 完整动作 |
|---|---|---|---:|---:|---:|---|
| 1 | cup / 38 | 0.20 / -0.35 m | 14.12 cm | 100% | 12.76 mm | 成功 |
| 2 | milk / 33 | 0.65 / 0.25 m | 14.03 cm | 100% | 1.85 mm | 成功 |
| 3 | VE / 190 | 0.50 / 0.31 m | 13.63 cm | 100% | 6.26 mm | 成功 |

全部完成接近、闭合、抬升、保持、搬运、松开、稳定放置和返回初始关节姿态。原五件物品始终保留，pill、lotion 留在原位；各步之间沿用真实仿真状态，没有回滚、瞬移或吸附连接。仍使用 4 mm 规划间距、33 个 IK 初值与既有接触和放置验收标准。

![三步连续执行帧](../../runs/ve_recovery/L2_multiview_expanded_20261123/sequence_overview.png)

[查看完整连续动画](../../runs/ve_recovery/L2_multiview_expanded_20261123/sequence.gif)。本次记录的连续回放计时为 70.56 秒，包含三步执行及每步动画生成，不含此前候选生成、自动搜索、诊断预演和最终合并动画生成；不能与 64 候选全流程的 572.85 秒直接比较。

`audit.json` 的 `passed=true`、`task_complete=true`：核验了初始布局、步间状态连续性、原五件物体身份、各候选来源与原始矩阵、完整执行记录、保持接触、放置和返回姿态。`protocol.json` 保存源码与输入哈希。连续执行入口新增逐步指定候选来源功能，同时保留每个来源的场景指纹校验；新增不同场景来源拒绝及负编号拒绝测试，与原自动清障和审计测试合计 20 项通过。

### 复现与结论边界

在项目目录运行，或双击 `launchers/start_ve_recovery_L2_multiview.cmd`：

```powershell
# 复用已保存候选，从原始布局执行已验证方案；自动新建结果目录
.\.venv-sim\Scripts\python.exe -m simulation.sequential_recovery --config configs/ve_recovery_L2_multiview_expanded.json

# 核验本次已有结果，不运行机器人动作
.\.venv-sim\Scripts\python.exe -m simulation.audit_recovery_sequence runs/ve_recovery/L2_multiview_expanded_20261123
```

启动脚本执行并记录仿真动画，不打开交互式窗口；结束时输出新结果目录中的动画路径。需要本地保留融合场景、两批候选及 `.venv-sim`。如要重新自动选择动作，使用前述自动清障入口，不要把固定方案回放当作新的自动选择实验。

本次说明：在这个重建场景上，原 64 个候选未找到动作不等于 VE 无法抓取；扩展候选后存在满足原检查标准的清障和抓取序列。这是 **一个指定 VE 目标任务成功、其中执行两次清障**，不是五物品基线、不是 5/5 成功率，也不是完整 200 候选自动算法验证。圆柱碰撞代理、假设质量摩擦、非活动物体固定和虚拟暂存区的局限继续适用。进一步验证自主选择能力，需要将候选扩展策略接入自动流程，并在多个独立布局、固定预算下比较。
