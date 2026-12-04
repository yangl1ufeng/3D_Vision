# 桌面抓取仿真项目导航

**图形化入口：[启动 Grasp Studio 本地工作台](launchers/start_grasp_studio.cmd)**。统一浏览采集与场景、旋转查看实测点云、选择抓取任务、跟踪运行日志和观看结果动画；[操作说明与当前范围](docs/current/GRASP_STUDIO.md)。

当前新拍摄的 L1 已完成五件物品的首轮固定场景基线：cup、milk、pill 完成抓取搬运放置，lotion 和 VE 的失败记录已保留，见 [L1 基线结果](docs/current/BASELINE_L1_20261118.md)。本轮每目标一次固定种子推理，不代表真实机械臂总体成功率。前置处理见 [点云与场景重建](docs/current/SCENE_RECONSTRUCTION.md)。此前另一批数据的两视角实验见 [两视角记录](docs/current/TWO_VIEW_DESK.md)。

## 按用途查找

[实验性方法：观测可信度排序与完整动作前瞻](docs/current/INNOVATION_METHODS.md)：两个可独立开关的 GraspGen 后处理模块，包含工作台入口、共享候选池的四组消融命令与物理回归。默认关闭；实现完成不代表已证明优于基线。

最新 [新 L2 双视角融合与抓取](docs/current/L2_MULTIVIEW_20261120.md)：四件物品使用双视角融合，lotion 的第二视角不一致观测被拒绝，保留第一视角；总计 11657 个实测输入点。2026-11-23 已从原始布局连续完成 cup → milk → VE 抓取放置，原五件物品全部保留，记录核验通过，[成功运行报告与动画](runs/ve_recovery/L2_multiview_expanded_20261123/report.md)。这是自动发现两步清障后，扩展 VE 候选并预演选出的固定方案连续验证；64 候选自动实验只完成两步清障，独立 200 候选自动全流程中断，均保留原记录，不能把本次成功称为完整自动搜索成功或总体成功率。

[L3 实测点云候选实验](docs/current/L3_MEASURED_CANDIDATES.md)：保留倾斜姿态，为五件物品生成了 320 个 GraspGen 候选。当前执行器尚不支持这些物品的完整三维姿态及支撑变化，尚未执行 L3 抓取或清障。

[旧 L2 尝试与深度诊断](docs/current/AUTOMATIC_CLEARING_L2.md)：旧布局五件物品已生成 320 个候选；lotion 的深度点团存在明显歧义，重建形状与 cup 穿透，执行前检查拒绝该旧场景。新采集布局的结果见上方双视角报告。

新增 [自动识别阻挡物、选择清障顺序与暂存位置](docs/current/AUTOMATIC_CLEARING.md)：对全部物品准备 GraspGen 候选，在当前场景中建立阻挡关系，自动生成落点，并用完整物理预演筛选下一步动作。当前 L1 已自动选择 cup → milk → VE 并完成连续抓取放置，比此前手工方案少搬一次 pill，[最终运行报告](runs/automatic_clearing/L1_auto_v3/report.md)。支持指定目标或全部物品任务；当前完整验证范围为 L1 的 VE 任务，有预算限制和简化场景假设，详见说明。

VE 的后续恢复方案已在当前 L1 连续仿真中跑通：依次搬开 cup、milk、pill 后，完成 VE 抓取、放置和返回初始位置，见 [方案与动画](docs/current/VE_RECOVERY_L1.md)。这是针对当前场景的清障策略验证，与原始固定布局基线分开记录。

VE 未通过筛选的后续分析见 [多初值与障碍物诊断](docs/current/VE_DIAGNOSTIC_20261118.md)：增加初值恢复了部分位置求解，但原场景仍无候选通过路径检查。

| 目录 | 内容 |
|---|---|
| launchers/ | 日常启动脚本：相机、点选、仿真 |
| setup/ | PointNet 编译脚本；旧 build_pointnet.cmd 含旧机器路径，仅供历史参考 |
| docs/current/ | 当前场景、点选操作和最新实验结果 |
| docs/camera/ | 相机采集、点云与多视角说明 |
| docs/simulation/ | 机械臂、路径规划与仿真说明 |
| docs/setup/ | 环境安装与归档复现说明 |
| docs/history/ | 历史阶段计划、报告和旧版 README |
| configs/ | 场景与算法配置 |
| offline_core/ | 视觉分析算法模块 |
| simulation/ | 机械臂、碰撞检查、规划与执行模块 |
| tests/ | 验证用例 |
| experiments/ | 实验配置与素材 |
| runs/ | 原始采集及成功、失败运行记录，保持原路径 |
| data/ | 样例和输入数据 |
| checkpoints/ | 模型权重及来源记录 |
| third_party/ | 第三方源码与机械臂资源 |
| .venv-vision / .venv-sim | 视觉与仿真运行环境，禁止直接搬动 |

## 启动

- [Grasp Studio 本地工作台](launchers/start_grasp_studio.cmd)：[操作说明](docs/current/GRASP_STUDIO.md)
- [自定义物品分割（新照片、数量不限）](launchers/start_object_segmentation.cmd)：[操作说明](docs/current/OBJECT_SEGMENTATION.md)
- [自定义物品点云与场景重建](launchers/start_scene_reconstruction.cmd)：[操作说明与当前 L1 结果](docs/current/SCENE_RECONSTRUCTION.md)
- [旋转查看已重建的实测点云](launchers/start_reconstructed_pointcloud.cmd)
- [运行 L1 的 VE 清障抓取方案](launchers/start_ve_recovery.cmd)
- [运行自动清障与暂存规划](launchers/start_automatic_clearing.cmd)
- [运行新 L2 双视角自动抓取](launchers/start_automatic_clearing_L2_multiview.cmd)
- [复现新 L2 已验证的 cup → milk → VE 连续抓放](launchers/start_ve_recovery_L2_multiview.cmd)
- [检查旧 L2 自动抓取](launchers/start_automatic_clearing_L2.cmd)
- [两视角照片点选](launchers/start_two_view_selection.cmd)
- [单视角照片点选](launchers/start_target_selection.cmd)
- [相机预览](launchers/start_gemini2_viewer.cmd)
- [20帧静态采集](launchers/start_gemini2_static.cmd)

项目根目录的 Python 脚本是可运行入口及相互导入的模块，保留路径以兼容既有脚本。采集类以 capture/probe/view 开头；重建类以 fit/register/fuse/build 开头；抓取入口为 run_measured_grasp.py；图表类以 plot 开头。完整历史架构见 [归档项目说明](docs/history/PROJECT_README_legacy.md)。

命令行运行仍以本目录为工作目录。移动后的启动脚本会自动切回本目录。
