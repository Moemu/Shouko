# 复现 v0.4.0 双臂目标任务

使用源码包根目录。Windows 需要 Python 3.12、uv 和 NVIDIA CUDA。前端构建另需 Node.js。若只验证 18 关节任务，训练入口自行初始化 MLP，只读取源码和公开依赖。

```powershell
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu\Scripts\python.exe -r requirements.goal-gpu.lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv-gpu\Scripts\python.exe -m app.test_free_movement --output runs/repro_v040_body
.venv-gpu\Scripts\python.exe -m app.test_goal_training --gpu --output runs/repro_v040_contract
.venv-gpu\Scripts\python.exe -m app.test_braking_task --output runs/repro_v040_finite
.venv-gpu\Scripts\python.exe -m app.ppo_goal --output runs/repro_v040_ppo --iterations 2 --max-seconds 120
```

每个输出目录须为新目录。检查合同输出和 PPO 的 `summary.json`。两轮短训检验环境与检查点链路。能力验收使用单独冻结的轨迹与到达条件。

从随机权重生成完整局部实验，按[训练指南](../../../docs/TRAINING.md#自然倒伏后的局部学习对照)运行。后续范围检查、保持和混合起点使用前面生成的权重与完整状态，并按实际分支进入下一阶段。不同设备或训练轨迹可能产生不同结果。`app.audit_goal_final_evidence` 专用于核验本项目保存的历史输入。证据摘要提供历史文件的身份和结果，复训命令生成新的输入。

原有限任务使用 5 秒期限、0.3 米半径、0.2 m/s 速度上限和连续 1 秒停留。达标需从指定起点完成全回合。保存的动作回放、近场续接和训练后完整起点评估分别报告。[制动与保持](../../experiments/GOAL_BRAKING_20261117.md)、[接近与保持](../../experiments/APPROACH_HOLDING_20261117.md)、[完整动作回放](../../experiments/FINAL_ROUTE_AUDIT_20261127.md)

构建工作室页面可运行 `npm ci`、`npm run build` 和 `npm test`。如需复现行走权重和官方验收，按对应的[v0.3.0 权重指南](../v0.3.0/REPRODUCE.md)使用该版本的独立包。
