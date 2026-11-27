# v0.4.0 验证记录

验证日期为 2026-11-27。环境为 Windows、Python 3.12、NVIDIA RTX 4070 Laptop GPU 和 PyTorch CUDA。

| 检查范围 | 实际结果 |
|---|---|
| `npm run build` | 成功。Vite 报告单个压缩前代码分块超过 500 kB |
| `npm test` | 五套测试通过。中英 465 键一致，两个页面构建及 20 个预览 URL 通过 |
| `app.test_studio_server`、`app.test_training_control`、`app.test_serve_preview` | 全部通过 |
| `app.test_free_movement`、`app.test_goal_training --gpu`、`app.test_local_goal`、`app.test_braking_task` | 身体、训练和有限期限合同通过 |
| `app.test_holding_goal`、`app.test_coverage_goal` | 从归档状态运行，保持和混合起点合同通过 |
| `app.export_preview_weights` | 输出至新验证目录。导出 15 个张量，绑定 v0.2.0 默认安装检查点 `f1a20071` 及其评估。前端合同测试也通过已有预览包 |

README 的 v0.3.0 截图使用 `1e1c3160`。截图和检查点来源记录见 [截图元数据](../../../assets/preview-metadata.json)。v0.4.0 交付 18 关节实验源码。行走资产的能力记录仍由各自的检查点报告提供。

历史结果在[证据摘要](evidence.json)中绑定源文件 SHA-256。归档检查使用了本机历史状态，用户可从公开依赖和随机初始化生成新的训练记录。[复现入口](REPRODUCE.md)
