# 仓库索引

从仓库根目录运行命令。本机安装、启动、停止与云端操作分别使用 `setup.ps1`、`start.ps1`、`stop.ps1` 与 `cloud.ps1`。环境依赖锁和 Vite 配置也在根目录。

## Python 后端

| 路径 | 用途 |
| --- | --- |
| [`app/studio_server.py`](../app/studio_server.py)、`app/launch_cloud.py` | 工作室 API、实时仿真入口与云端进程启动 |
| [`app/connectome/`](../app/connectome/) | MaleCNS 数据导入、全图构建与稀疏推理 |
| [`app/physics/`](../app/physics/)、`app/yumi_description/` | G1 和 Yumi 的 CPU/CUDA 物理、骨架工具及模型资源 |
| [`app/training/`](../app/training/) | 共享策略、恢复课程、价值诊断与训练进程控制 |
| [`app/locomotion/training/`](../app/locomotion/training/)、[`evaluation/`](../app/locomotion/evaluation/) | 步行模仿、PPO 微调、步态、方向与发行证据 |
| [`app/goal/`](../app/goal/) | 18 关节身体、目标任务和检查点合同。子目录 `training/`、`evaluation/` 与 `diagnostics/` 分别放训练、评估与诊断。 |
| [`app/preview/`](../app/preview/) | 权重导出与本地静态预览 |
| [`app/legacy/`](../app/legacy/) | 8,192 神经元子图原型与早期云端服务 |
| [`app/tests/`](../app/tests/) | 工作室测试、`goal/` 目标任务测试与 `locomotion/` 步行测试 |

从仓库根目录使用完整模块路径运行。例如，`python -m app.tests.test_training_control` 运行训练控制测试。训练、评估与诊断的当前命令见[训练指南](TRAINING.md)。

### 复核历史结果

旧实验和发行包记录了当时的模块路径与源码哈希。若需逐文件复核，使用记录指定的提交、发行标签或源码快照。可用 `git worktree add --detach ../shouko-replay <commit>` 单独检出。目录整理前的源码可在 `b6094e2` 查看。复核前按原记录准备对应检查点、数据和运行证据。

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
