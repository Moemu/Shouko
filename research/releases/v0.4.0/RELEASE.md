# Shouko v0.4.0 — goal-task experiment toolkit

This software release adds an 18-joint Yumi physics body, goal-task training tools, deterministic evaluation on native MuJoCo and CUDA, and scripts to audit trajectories, training updates and checkpoint identity. The experiment records include the unsuccessful trials.

- The single-start and mixed-start training arms each passed 0 of 3 source actors on the joint two-metre reaching and holding test.
- A continuous native MuJoCo action replay completed one finite two-metre task in 4.42 seconds, including one second of qualifying dwell. The replay joined recorded approach actions to a fixed command. The learned policies did not pass the joint test.
- Released walking weights and the WebGPU preview use v0.3.0. The default workspace installation uses the v0.2.0 model. v0.4.0 supplies source and evidence summaries. See the [walking model card](../v0.3.0/MODEL_CARD.md).

Start with the [reproduction guide](REPRODUCE.md) and [validation record](VALIDATION.md). The source archive contains [summary evidence](evidence.json) with SHA-256 hashes of the historical inputs. The experiment records describe the trial conditions and how to generate new runs.

## 简体中文

v0.4.0 提供 18 关节 Yumi 仿真身体、目标任务训练、原生 MuJoCo 与 CUDA 评估，以及轨迹、训练更新和检查点核验工具。实验编年保留了未通过的试验。

- 单状态组和混合起点组的两米到达与保持联合验收，均为 0/3 来源通过。
- 一条连续动作序列在原生 MuJoCo 中用 4.42 秒完成有限两米任务，包含连续 1 秒合格停留。它由保存的接近动作与固定命令组成。学习策略仍未通过联合验收。
- 行走权重和在线预览使用 v0.3.0。工作室默认安装使用 v0.2.0 模型。v0.4.0 交付源码与证据摘要。[行走模型卡](../v0.3.0/MODEL_CARD.md)

从[复现指南](REPRODUCE.md)开始。测试环境与范围见[验证记录](VALIDATION.md)，历史输入摘要及 SHA-256 见[证据文件](evidence.json)。
