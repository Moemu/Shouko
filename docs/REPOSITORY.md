# 仓库索引

从仓库根目录运行命令。本机安装、启动、停止与云端操作分别使用 `setup.ps1`、`start.ps1`、`stop.ps1` 与 `cloud.ps1`。环境依赖锁和 Vite 配置也在根目录。

## Python 后端

`app/` 保留 `python -m app.<模块>` 入口。实验复现命令与证据清单依赖现有模块路径。

| 功能 | 入口与模块 |
| --- | --- |
| 工作室服务 | [`studio_server.py`](../app/studio_server.py) 提供 API 和实时仿真。`training_control.py` 管理训练进程。 |
| 连接组 | `prepare.py` 导入数据。`full_graph.py` 构建全图。`full_brain.py` 实现感觉编码与推理。 |
| 物理身体 | `sim.py` 驱动 MuJoCo。`gpu_body.py` 提供 GPU 批量仿真。`yumi_skeleton.py` 和 `yumi_description/` 存放骨架工具与身体模型。 |
| 行走训练与评估 | `train_full.py`、`ppo_yumi.py`、`imitate_yumi.py` 和 `train_sensory_readout.py` 负责训练。`evaluate_locomotion.py`、`evaluate_direction.py` 和 `release_evidence.py` 负责评估与证据绑定。 |
| 目标驱动研究 | `free_body.py`、`goal_task.py`、`local_goal.py`、`braking_task.py` 和 `coverage_goal.py` 定义身体与任务。`ppo_goal.py` 和 `train_goal_graph_encoder.py` 负责训练。`evaluate_*goal.py` 和 `verify_*goal.py` 负责评估与复核。 |
| 浏览器预览 | `export_preview_weights.py` 导出权重包。`serve_preview.py` 提供本地静态服务。 |
| 后端测试 | `test_*.py` 与被测模块同目录。使用 `python -m app.test_<模块>` 运行。仿真与 CUDA 测试需要对应环境。 |
| 历史服务 | `server.py` 是子图原型。`cloud_server.py` 服务早期云端预览。 |

训练命令见[训练指南](TRAINING.md)。实验记录按日期保存在 [`research/experiments/`](../research/experiments/)。

## 前端

| 路径 | 用途 |
| --- | --- |
| `web/index.html`、`web/studio/` | 工作室页面入口与服务端交互 |
| `web/preview.html`、`web/preview/` | 浏览器预览入口、WebGPU 推理、MuJoCo-WASM 与闭环控制 |
| `web/shared/`、`web/views/`、`web/i18n.js` | 两个页面共用的样式、视图片段、逻辑和双语字典 |
| `web/public/` | 页面直接引用的图标与角色资源 |
| `web/tests/` | 前端逻辑与预览权重包测试 |

`npm run build` 将两个页面构建到 `web/dist/`。`npm test` 运行前端测试。

## 基准测试

| 路径 | 用途 |
| --- | --- |
| `benchmarks/preview_cpu.py` | 测量 CPU 完整图推理与物理步进时间 |
| `benchmarks/webgpu/` | 存放推理原型、张量导出脚本与闭环对照 |
| `benchmarks/mujoco/` | 存放 Python 与 MuJoCo-WASM 对照，以及预览导出使用的 WASM 依赖锁 |

```powershell
.venv/Scripts/python.exe benchmarks/preview_cpu.py
.venv-gpu/Scripts/python.exe benchmarks/webgpu/export_reference.py
npm ci --prefix benchmarks/mujoco
```

前两条命令读取本地检查点和连接组数据。第三条安装 [预览权重导出](PREVIEW.md#1-生成页面与权重包) 所需的 MuJoCo-WASM 包。
