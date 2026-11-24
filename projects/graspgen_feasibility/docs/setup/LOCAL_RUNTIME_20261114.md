# D:\3D_Vision 本机运行环境恢复记录

本记录针对 Python 3.12.6、RTX 4070 Laptop、PyTorch 2.11.0+cu128 的这台电脑。
`GRASPGEN_RESTORED.md` 中 Python 3.10 / RTX 4060 的安装记录属于另一台电脑，不应直接套用。

## 环境关系

- `.venv-vision`：新建的视觉入口，通过 `reuse_graspgen_local.pth` 复用原 `.venv` 的依赖和已经编译成功的 PointNet2；也继承系统 Python 包。
- 原 `.venv` 的 `reuse_existing.pth` 还引用 `projects/goldilocs_reproduction/.venv/Lib/site-packages`。因此视觉环境并非完全隔离；暂时不要删除这两个旧环境，也不要升级系统 Torch。
- `.venv-sim`：独立环境，安装 `requirements-sim.txt` 中的 PyBullet、NumPy 和 Pillow。
- `.venv-camera`：独立采集环境。相机 SDK 2.1.3 的依赖要求 NumPy >= 2.1，与原 GraspGen 环境的 NumPy 1.26.4 分开安装；两者通过保存的 RGB-D 文件交接。
- 新增环境、第三方源码、模型权重及缓存不提交到 Git。

在项目目录中创建入口的操作如下（用于说明本次恢复方式，无须再次执行）：

```powershell
.\.venv\Scripts\python.exe -m venv --system-site-packages .venv-vision
.\.venv\Scripts\python.exe -m venv .venv-sim
.\.venv\Scripts\python.exe -m venv .venv-camera
$existingPackages = (Resolve-Path '.\.venv\Lib\site-packages').Path
Set-Content '.\.venv-vision\Lib\site-packages\reuse_graspgen_local.pth' `
  -Value "import site; site.addsitedir(r'$existingPackages')" -Encoding ascii
.\.venv-sim\Scripts\python.exe -m pip install -r requirements-sim.txt
.\.venv-camera\Scripts\python.exe -m pip install -r requirements-camera.txt
```

## 下载资源

- SAM2 官方源码：`facebookresearch/sam2`，提交 `2b90b9f5ceec907a1c18123530e92e794ad901a4`，目录 `third_party/sam2_click`。保留真实 Git 提交记录供分割程序读取。
- SAM2.1 Hiera Tiny 权重：通过 `download_sam2_click.py` 下载，SHA-256 为 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`。
- 权重来源元数据：`https://huggingface.co/api/models/facebook/sam2.1-hiera-tiny?blobs=true`，保存到 `checkpoints/sam2.1_tiny_source.json`；分割入口也需要这个文件。
- 机器人模型：通过 `download_simulation_models.ps1` 下载固定提交 `37f7d66d3196490618bf89ffe2b49dcb7e07aec3`。

## 已完成的运行检查

- 新视觉入口实际运行官方样例，生成 64 个 GraspGen 候选，`passed=true`。
- SAM2 权重校验、CUDA 加载及正负点提示推理通过；验证图为合成色块，仅说明分割运行链路可用，不表示真实桌面分割精度。
- 本地检查结果：`.cache/runtime_restore/graspgen_check/result.json` 和 `.cache/runtime_restore/sam2_check.json`。
- PyBullet 3.2.7 已针对 Python 3.12 在本机编译安装。`tests.test_ur5_simulation`、`tests.test_motion_planning`、`tests.test_graspgen_bridge` 共 15 项测试通过；日志为 `.cache/runtime_restore/simulation_tests.log`。
- 分离相机 SDK 后再次运行 GraspGen，64 个候选推理通过，结果为 `.cache/runtime_restore/graspgen_final_check/result.json`。
- 相机 SDK 及采集模块导入通过；相机环境中的 2 项静态深度融合测试通过。相机、仿真环境分别通过 `pip check`。
- SDK 枚举返回 `camera_count=0`，记录为 `.cache/runtime_restore/camera_check.json`。尚未验证实际取帧，也没有完成真实场景抓取实验。
- 两个相机采集启动器优先使用 `.venv-camera`；没有该环境的旧机器仍回退到 `.venv-vision`。

## 下一步采集

原始 RGB-D 数据没有随 Git 下载；之前的 `runs/new_desk/.../scene.json` 在当前电脑上缺失。不要直接启动依赖旧照片的点选窗口。

先连接 Gemini 2、摆好桌面并固定相机，再执行：

```powershell
Set-Location 'D:\3D_Vision\projects\graspgen_feasibility'
.\.venv-camera\Scripts\python.exe capture_gemini_static.py --frames 20
```

记录程序打印的 `runs/gemini_static/<时间戳>` 路径，再根据这张新照片填写点提示和桌面区域，运行分割与场景重建。相机枚举、模型加载或单元测试都不能替代这次实拍和后续完整抓取验证。
