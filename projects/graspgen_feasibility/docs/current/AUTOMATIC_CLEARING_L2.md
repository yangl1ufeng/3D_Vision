# L2 自动抓取尝试（2026-11-19）

本轮沿用 L1 的 VE 目标任务，对五件物品重新准备实测点云并生成 GraspGen 候选。结果为 **场景重建检查未通过，未执行物理抓取**。这不是 VE 抓取失败，也不能计作 GraspGen 的抓取成功率 0%。

## 已完成工作

- 使用 L2 已保存的五件物品分割，单独重建 L2，没有修改原始照片、深度或掩码。
- 重新选择三块裸露桌面，桌面拟合 P95 残差约 1.05 mm。
- 五件物品各生成 64 个候选，共 320 个。使用原有 GraspGen 2F-140 权重、种子 1000 和实测点云，没有添加假想的物体表面。
- 检查机器人初始碰撞、夹爪坐标映射、物体代理穿透；前两项通过，物体代理穿透检查失败。
- 对 lotion 的深度连通域和关闭过滤的替代结果做了诊断，保留失败样例。

| 物品 | 输入实测点数 | 生成候选数 | 最高模型分数 | 推理秒数（不含模型加载） |
|---|---:|---:|---:|---:|
| cup | 3585 | 64 | 0.919 | 0.533 |
| milk | 872 | 64 | 0.894 | 0.530 |
| pill | 2074 | 64 | 0.898 | 1.042 |
| lotion | 124 | 64 | 0.819 | 0.518 |
| VE | 1641 | 64 | 0.806 | 0.505 |

模型分数只是候选排序。lotion 的输入有明显几何疑点，模型仍能产生较高分数，说明不能用模型分数代替输入质量检查或实际抓取验收。

## 阻塞原因

L2 中 lotion 被 pill 遮挡较多，暴露的金色表面存在深度不一致。其掩码内有 920 个有效深度样本，经桌面高度限制和 2 mm 体素采样后剩 209 点，分成 124、50、11、11、9、3、1 点的七个空间连通域。

原预处理保留最大的 124 点团。它的主要可见高度约 46.6–70.8 mm；另一个 50 点团位于约 99.6–105.2 mm，且在桌面前后方向上与大点团相距约 8 cm。结合图像位置，较大点团可能受到相邻杯体的深度混入影响；仅凭本次单视角数据不能唯一确定真实表面。

最终估出的 lotion 圆柱与 cup 穿透 **11.21 mm**，超过原有 1 mm 初始代理穿透容限。直接关闭最大连通域过滤也不能修复：把 209 点全部用于拟合后，lotion 的估计直径增大到 **113.29 mm**，与 cup 的水平圆形范围重叠约 **29.74 mm**。这个替代拟合仅用于诊断，没有拿它进行物理执行。

本轮没有为了通过检查而移动物体坐标、缩小碰撞体、删除 lotion、降低碰撞标准或使用 L1 的候选冒充 L2 候选。原始输入和失败结果都已保留。

![L2 lotion 深度诊断](../../runs/reconstructed_scenes/L2/20261119_preparation_v1/lotion_depth_diagnostic.png)

## 下一步采集

保持 L2 的物品布局不动，调整相机到侧上方，尽量露出 lotion 连续的瓶身和瓶盖，再补拍一组。采集时同时检查深度显示：RGB 里能看见金色表面，不代表该处有可靠深度。先尝试改变相机角度，减少强反光和 pill 对 lotion 的遮挡。

新数据重新分割、重建后，需要先通过初始场景检查，再重新生成与新场景绑定的候选。若必须保留当前这一视角，则需要另行实现可靠的多视角配准或物体先验定位，并单独标注新增假设；不能把当前错误点团直接补成确定几何。

## 入口和证据

```powershell
# 尝试正常执行；当前 L2 会明确停在场景检查阶段
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/automatic_clearing_L2.json

# 只准备候选与检查场景，不执行抓取
.\.venv-sim\Scripts\python.exe -m simulation.automatic_clearing --config configs/automatic_clearing_L2.json --prepare-only
```

| 路径 | 内容 |
|---|---|
| `configs/reconstruction_L2_20261119.json` | L2 桌面选区和重建设置 |
| `configs/automatic_clearing_L2.json` | VE 目标、所有物品候选生成与原搜索预算 |
| `runs/reconstructed_scenes/L2/20261119_preparation_v1/` | 场景、点云、原始点索引和深度诊断 |
| `runs/reconstructed_scenes/L2/20261119_preparation_v1/simulation_check/validation.json` | 初始场景失败证据 |
| `runs/automatic_clearing/L2_prepare_v1/generated_candidates/` | 五件物品的新推理输入、64 个候选及来源校验 |
| `runs/automatic_clearing/L2_prepare_v1/summary.json` | `prepared_scene_invalid`，只完成准备，未执行 |
| `runs/automatic_clearing/L2_attempt_v1/summary.json` | `needs_scene_reconstruction`，执行前被拒绝 |

本轮给自动执行入口增加了初始场景检查和 `--prepare-only` 模式，21 项相关测试通过。历史记录审计会单独报告当前代码是否匹配运行时哈希，后续代码更新不再被误认为旧执行记录损坏。
