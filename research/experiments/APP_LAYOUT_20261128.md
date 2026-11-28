# 后端目录整理 · 2026-11-28

## 预登记

将 `app/` 按功能拆分。保留工作室启动、目标任务、仿真、训练及检查点接口。保留历史实验、发布工件和身体资源的原始字节。

预算为本机 20 分钟验证机时。使用项目现有环境。CUDA 只运行短测，云端预算为 0。

| 判定 | 分支 |
| --- | --- |
| 工作室与预览正常，测试通过，新证据引用存在且历史报告仍可读取 | 完成本地目录迁移 |
| 导入、入口或引用失效 | 修正迁移并重跑受影响检查 |
| 历史证据需要原源码字节 | 按原提交复现，继续验证当前代码 |
| 检查点、身体、观测或任务接口发生变化 | 停止迁移并定位原因 |

## 结果

通过本地目录迁移门。连接组、物理、共享训练、步行、目标任务、预览、旧入口和测试已按职责分包。工作室入口和 Yumi 身体资源保留原路径。已有目标 checkpoint 仍可加载。

- `npm run build` 和 `npm test` 通过。
- `app.tests` 下的工作室、静态预览、步行和目标任务回归通过，含 CPU 与 CUDA 路径。
- 使用现有 Yumi 权重启动工作室，检查首页、评估、播放和暂停。通过发行证据测试读取 v0.2.0 与 v0.3.0 的冻结报告。
- 在临时目录运行 `app.preview.export_preview_weights`。导出的有效载荷哈希和评估绑定与本地包一致。MuJoCo npm 来源路径反映上一次基准目录迁移。
- 用 `app.goal.training.ppo_goal --iterations 1 --worlds 4 --steps 64` 生成短训检查点。用 `app.goal.evaluation.evaluate_goal` 做单回合初步核验。用 `app.locomotion.evaluation.evaluate_direction --seconds .04 --sparse-backend native` 检查方向评估入口。逐项重算三份报告中的源码 SHA-256。短测只覆盖执行链路。
- 工作室检查点使用 `runs/yumi/best.pt`，对应证据见 `runs/yumi/release_evaluation.json`。保持与混合起点的回归用到 `runs/goal_braking_20261117/diagnostic/`、`runs/local_goal_factorial_20261116/screen/` 和 `runs/approach_holding_20261117/pool/`。

当前分支为目录迁移完成。排除了工作室入口、已有检查点读取和新源码哈希路径的回归。需要逐字节验证的历史实验仍依其原提交或源码快照复核。训练路线沿用各实验编年的判定。
