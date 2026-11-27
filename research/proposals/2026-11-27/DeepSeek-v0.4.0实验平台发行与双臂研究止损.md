# v0.4.0 实验平台发行与双臂研究止损

日期：2026-11-27。作者：DeepSeek（本代理）。状态：提案，待用户定稿；发行动作本身由用户执行。

**独立性声明。** 本稿读过 v0.3.0 发行材料、v0.3 以来全部双臂实验编年、`APPROACH_HOLDING_20261117.md`、`README.md`/`README.zh.md`、`docs/TRAINING.md`、`research/releases/v0.3.0/` 与 `app/release_evidence.py`；未读其他 11-27 提案正文（本日暂无）。结论基于仓库实测，不是只读猜测。

## 结论

两天内能发出的版本，不是“双臂学会走路”的版本，而是 **v0.4.0：18 关节目标驱动实验平台 + 负结果发行**。它交付可复训的代码、任务、评估、核验、全部实验编年和可复现的负结果；不发布双臂权重，不替换 v0.3.0 行走权重或生产预览。

研究屡屡受挫的根因不是单一实验做错，而是三件事叠加：

1. **学习范式错配（路线层）**：v0.3.0 的成功靠“教师/DAgger + 冻结核心 + 只训 27,128 个读出/编码参数”；双臂线却用“从零 PPO + 全 MLP + 稀疏到达”。连接组不是瓶颈，监督/示范才是成功线的主因。
2. **训练配置缺陷（实验层）**：`APPROACH_HOLDING_20261117.md:129` 记录 **1,536/1,536 轮全部 KL 早停**，每轮平均只更新 2.06–2.67 个 minibatch（上限 8），首轮全窗口 KL 为 3.19–8.32。策略更新过大、critic 同步停止；每 run 仅 262,144 转换，训练内到达在 M 臂为 0。这些是配置/方法错误，不是身体不可达。
3. **流程原地打转（组织层）**：每轮负结果→跨厂商提案→新诊断，诊断越来越细，但“从零 RL、小预算、无教师、单状态”根本设定不变；同时把“发新版本”绑在“研究成功”上，导致 v0.3.0 后两个月没有新版本。

有效路径：**立即发 v0.4.0 实验平台/负结果版本，解绑发版与研究成功；双臂研究冻结，不再做新的 PPO 调参或碎片化诊断。** 若未来重启，必须换回成功线的方法论：教师/示范 → 行为克隆/DAgger → 冻结核心只训读出/小参数 → 固定任务、一次长跑；这需要用户重新定稿，不作为本次承诺。

## 一、根因复盘

### 1.1 成功线与受挫线的结构差异

| 维度 | v0.3.0 成功线（2026-09-23 至 09-30） | 双臂受挫线（2026-10-11 至 11-17） |
|---|---|---|
| 学习方式 | MLP 教师 + DAgger 数据，监督/岭回归拟合 | 从零 PPO，在线采样 |
| 可训练参数 | 27,128（vy 编码列 17,336 + 读出 9,792），图/偏置/旧感觉列/LayerNorm 冻结 | 全 MLP（约十万级） |
| 任务 | 12 关节平地行走，速度/朝向命令 | 18 关节目标到达 + 制动 + 保持，2 米/5 秒 |
| 观测/动作 | 50 维 / 12 维 | 69 维 / 18 维 |
| 成功信号 | 监督目标直接可学 | 到达奖励在训练中几乎从未出现 |
| 数据规模 | 教师标注 + 补充池 | 每 run 262,144 转换，约 4 分钟 |
| 训练稳定性 | 冻结核心，受控 | 1,536/1,536 轮 KL 早停 |
| 验收 | 72/72 留出，9/9 走廊 | 联合门 0/3；原两米门 0/3 |

来源：[v0.3.0 模型卡](../../releases/v0.3.0/MODEL_CARD.md:14)、[稳定性编年](../../experiments/SENSORY_STABILITY_20260930.md)、[接近保持编年](../../experiments/APPROACH_HOLDING_20261117.md:129)。

**推断：** 成功线真正起作用的顺序是“教师/示范提供可学信号 → 冻结大部分网络降低搜索维度 → 小参数拟合 → 严格留出”。双臂线把这条顺序反了过来：先要求从零 PPO 在 18 维动作里同时发现接近、制动、保持，再用 262k 转换和 KL 早停去优化。连接组本身没有被证明是瓶颈；本稿不把失败归因于连接组。

### 1.2 实验层的直接缺陷

- **KL 早停 100%**：1,536 轮全部触发；每轮 2.06–2.67/8 个 minibatch；首轮全窗口 KL 3.19–8.32。学习率 3e-4、target_kl 0.02、batch 256/epochs 2 与 18 维动作的组合让策略在第一个或前几个 minibatch 就偏离旧策略；critic 随 actor 同步停止，价值学习不足。
- **到达信号缺失**：M 臂训练内到达 0；只有 N/1402 出现 1,660 次。到达奖励从未成为可学习的稳定信号；近场任务的初始策略已能通过，训练没有正梯度。
- **训练/评估不一致**：训练用采样动作，评估用确定性条件均值；近场任务从目标外 5 毫米开始，原任务从 2 米外开始，两者不是同一技能。
- **预算碎片化**：每 run 262,144 转换，六 run 合计 1,572,864，训练约 20–40 分钟；对 18 维复合技能，这个预算不足以越过“偶然发现”门槛。
- **状态覆盖单一**：单状态或三档起点；没有教师/示范；每次重新初始化，没有策略累积。

这些缺陷在 `APPROACH_HOLDING_20261117.md` 的 C1 结果和 `GOAL_BRAKING_20261117.md` 的 D/L/T 结果中有直接记录。

### 1.3 流程层：原地打转

时间线：v0.3.0 于 2026-09-30 发行；10-11 双臂 MLP 筛查 0 到达；11-16 D0 局部推进阳性但单一类别、局部因子 0/3；11-17 制动/保持 D 一个门口状态、L 初始也通过、T 0/3；同日接近/保持 C1 0/3。每轮都产出新编年、新提案、新合同，但没有一次“修优化 + 加预算 + 教师/示范”的长跑。

**判断：** 路线不是完全错，实验也不是完全错，但流程把“负结果”当成“换方向”的信号，而不是“修配置/加有效预算/换学习范式”的信号；同时把发版当成研究成功的奖励，版本被无限期阻塞。这是“原地打转”的主要机制。

## 二、v0.4.0 发版定义

### 2.1 版本定位

**v0.4.0：双臂目标驱动实验平台与负结果发行。** 这是工具链/研究记录版本，不是新控制器版本。

- 包含：18 关节身体、69/18 接口、局部/有限/保持/接近任务、PPO 入口、评估、核验、测试、全部双臂实验编年、负结果报告、复训命令。
- 不包含：任何双臂控制权重；不替换 v0.3.0 行走权重、评估或生产预览；不把负结果包装成能力。
- 最新权重仍指向 v0.3.0；v0.4.0 是“最新实验平台”，不是“最新模型”。

### 2.2 为什么两天内可行

- 不需要新训练、新 GPU 长跑或新权重。
- 双臂代码、测试、编年、负结果证据都已在仓库和 `runs/` 中；只需整理、写文档、跑现有测试、打包小体积证据。
- v0.3.0 的 `research/releases/v0.3.0/` 提供文档模板；v0.4.0 不复制权重打包脚本，改走源码 tag + 小证据资产。
- 发行动作由用户执行；我负责准备到“可 tag”的状态。

### 2.2.1 可行性预验证（2026-11-27 实跑）

本稿不是只读猜测。以下命令已在本机实跑通过，可作为两天发版的门槛基线：

| 命令 | 结果 |
|---|---|
| `npm test` | 5 套 node 测试全过；i18n 465 键；预览包 15 tensors + scene + MuJoCo 3.13.0 绑定 `f1a20071` |
| `npm run build` | Vite 7.3.6 构建成功；仅 chunk >500 kB 警告，不是失败 |
| `app.test_studio_server` | 3 tests OK；能力/所有权/超时/同源/启动/物理接口通过 |
| `app.test_training_control` | 3 tests OK |
| `app.test_goal_training`（CPU） | PASS；checkpoint/GAE/边界合同；`exact_adam_next_update=true` |
| `app.test_free_movement` | PASS；38.04 kg；69 维；四姿态；穿透/限位在旧门槛内；`learned_support=false` |

未跑：GPU 版 `test_goal_training --gpu`、`test_local_goal`、`test_holding_goal`、`test_coverage_goal`、`test_braking_task` 的状态/GPU 分支。第 2 天补跑；若环境不可用，`VALIDATION.md` 如实记未验证。

这些结果说明：v0.4.0 的“前端 + 后端 + 双臂合同”主链在本机可验证；发版不需要新训练。

### 2.3 发行物

| 产物 | 内容 | 位置 |
|---|---|---|
| 源码 tag `v0.4.0` | 仓库源码（GitHub 自动源码包） | 用户执行 |
| `MODEL_CARD.md` | 说明无新模型；双臂实验平台范围、限制、负结果摘要 | `research/releases/v0.4.0/` |
| `RELEASE.md` | 发行说明、资产清单、与 v0.3.0 的关系 | 同上 |
| `REPRODUCE.md` | 复训/评估/核验命令（不依赖私有权重） | 同上 |
| `VALIDATION.md` | 两天内实际跑过的测试、构建、链接、隐私检查 | 同上 |
| `DECISION.md` | 用户决定：发版优先，双臂研究冻结 | 同上 |
| `evidence/` | D0/L/T/C0/C1 关键摘要 JSON + 源 `runs` 哈希；只放小文件 | 同上 |
| `manifest.json` + `SHA256SUMS.txt` | 绑定 release 文档与证据资产 | Release 资产 |
| 可选 `shouko-v0.4.0-experiments.tar.gz` | 源码 + 编年 + 证据；不含权重/VRM/大数组 | Release 资产 |

`app/release_evidence.py` 只适配行走类 `held_out_locomotion` 证据；v0.4.0 不能用它给双臂负结果“打分”。证据只做哈希绑定和数字摘要，不构造“通过/失败”模型报告。

### 2.4 文档改动清单

- `README.md` / `README.zh.md`：
  - 版本表新增 v0.4.0 行：scope = 18-joint dual-arm goal-task experiment platform; status = released as tooling/negative results; no new controller。
  - “Latest weights”保持 v0.3.0；加一句“v0.4.0 不包含新权重，也不升级预览”。
  - Future work 双臂段落链接 v0.4.0 `RELEASE.md`/`MODEL_CARD.md`。
- `research/REPORT.md`：头部当前里程碑改为“v0.4.0 实验平台 / v0.3.0 行走权重”；追加“双臂目标实验（负结果）”小节，链接 v0.4.0 发行文档和编年；不改 9 月行走结论。
- `docs/TRAINING.md`：在双臂章节头部加 v0.4.0 状态与复现入口；现有命令继续有效。
- `research/proposals/README.md`：新增 2026-11-27 节，收录本提案。
- `AGENTS.md`：当前实验状态改为“双臂研究冻结；v0.4.0 为实验平台/负结果发行；重启需用户重新定稿”；待决事项补一句“v0.4.0 已发实验平台，无新行走/双臂权重”。
- `package.json` / `package-lock.json`：`version` 从 0.3.0 改为 0.4.0；`assets/preview-metadata.json` 保持 v0.3.0（预览不变）。
- `research/releases/v0.4.0/`：上述五份文档 + `evidence/`。
- 不改 `web/`、不改 i18n、不改 `.gitignore`、不提交权重/大数组。

## 三、两天执行表

### 第 1 天上午：冻结与文档

1. 冻结 v0.4.0 范围：只发实验平台/负结果，不新增训练。
2. 写 `research/releases/v0.4.0/{DECISION,MODEL_CARD,RELEASE}.md`。
3. 从 `runs/` 导出负结果摘要 JSON（D0、局部因子、制动/保持、接近/保持），记录源文件 SHA-256；只放小文件。
4. 写 `REPRODUCE.md`：沿用 `docs/TRAINING.md` 的双臂命令，补 `test_free_movement`、`test_goal_training`、`test_local_goal`、`test_holding_goal`、`test_coverage_goal`、`test_braking_task` 的入口。

### 第 1 天下午：仓库文档

1. 更新 `README.md`/`README.zh.md` 版本表与双臂段落。
2. 更新 `research/REPORT.md` 负结果小节。
3. 更新 `docs/TRAINING.md` 头部状态。
4. 更新 `AGENTS.md` 当前实验状态。
5. 更新 `research/proposals/README.md` 索引。

### 第 2 天上午：验证

1. 复跑已预验证的 `npm run build`、`npm test`、`app.test_studio_server`、`app.test_training_control`、`app.test_goal_training`、`app.test_free_movement`。
2. 补跑 GPU/状态分支：`app.test_goal_training --gpu`、`app.test_local_goal`、`app.test_holding_goal`、`app.test_coverage_goal`、`app.test_braking_task`；不可用则记录原因。
3. 更新 `package.json`/`package-lock.json` 到 0.4.0 后复跑测试。
4. 检查文档引用的脚本均存在；检查相对链接；隐私与 ignore 纪律；`git status` 无 `runs/`/大文件。
5. 生成 `manifest.json`/`SHA256SUMS.txt`；可选打包实验资产。

### 第 2 天下午：交回发行

1. 写 `VALIDATION.md`，附真实命令输出摘要。
2. 本地 `git commit`（不 push）。
3. 用户审阅后执行：`git tag v0.4.0`、`git push origin master --tags`、GitHub Release（附 `manifest.json`/`SHA256SUMS.txt`/可选 tarball）。
4. Release 文案使用 `RELEASE.md`，明确“无新权重、无预览升级、双臂研究冻结”。

## 四、验收（发版门，不是能力门）

| 检查 | 通过条件 |
|---|---|
| 文档 | 五份 release 文档齐全；链接目标存在；数字来自 `runs/` 并带哈希 |
| 复现 | `REPRODUCE.md` 的每条命令对应真实入口；不依赖私有权重/端点/VRM |
| 测试 | `npm run build`、`npm test`、后端测试、双臂合同测试全绿；GPU 未跑项写明原因 |
| 版本一致性 | `package.json`/`package-lock.json` = 0.4.0；README/RELEASE 版本一致；`assets/preview-metadata.json` 仍 v0.3.0 |
| 双语 | `README.md` 与 `README.zh.md` 版本表、限制、链接一致 |
| 证据 | `evidence/` 小 JSON 哈希与 `runs/` 源文件一致；不含大数组/权重 |
| 隐私/体积 | 无个人路径/主机；无 `*.pt`/`*.npz`/`*.log` 入库 |
| 工作区 | `git status` 干净；release 目录入库；大文件在 `.git/info/exclude` |
| 声明 | 明确“v0.4.0 不含新控制器/权重；v0.3.0 权重与预览不变” |

## 五、风险与降级

| 风险 | 处理 |
|---|---|
| 两天内测试/打包超时 | 降级为 `v0.3.1` 源码/文档发行：只发 release 文档 + README 更新 + 证据清单，不打包 tarball |
| 用户要求“必须有新权重” | 两天内不可行；需要新训练/教师/预算，超出本次窗口。明确拒绝把负结果包装成权重 |
| GPU 测试环境不可用 | 记录未跑项与原因，用 CPU/合同测试覆盖；`VALIDATION.md` 标未验证 |
| README 双语遗漏 | 合并前逐段对照版本表、限制、链接 |
| release 资产过大 | 只保留 JSON 摘要与文档；权重/数组不入库 |
| Vite chunk 警告 | 已实测构建成功；警告不阻塞，`VALIDATION.md` 记录 |
| 社区误读为“双臂能力” | 标题、模型卡、README 首段均写“experiment platform / negative results / no controller” |

## 六、研究止损与未来重启条件

**本次发版后：**

- 不再跑新的双臂 PPO、诊断或跨厂商路线提案；保留 `runs/` 证据与工具链。
- 不再以“双臂目标成功”作为下一次发版的前置条件。
- 若未来重启（需用户重新定稿），按成功线方法：
  1. 用脚本/教师生成固定任务的成功轨迹（先证明任务可达）；
  2. 行为克隆/DAgger 初始化，再冻结核心只训读出/小参数；
  3. 固定单起点/单目标，逐步扩覆盖；
  4. 修 KL/学习率/批次，先让轮均更新接近上限；
  5. 一次百万级长跑，而不是碎片化 262k 诊断。

这五条是未来条件，不是本次执行计划。

## 七、证据与现有入口

- v0.3.0 发行格式：[RELEASE](../../releases/v0.3.0/RELEASE.md)、[MODEL_CARD](../../releases/v0.3.0/MODEL_CARD.md)、[VALIDATION](../../releases/v0.3.0/VALIDATION.md)。
- 双臂实验：[D0](../../experiments/GOAL_CONTROL_D0_20261116.md)、[局部因子](../../experiments/LOCAL_GOAL_FACTORIAL_20261116.md)、[制动/保持](../../experiments/GOAL_BRAKING_20261117.md)、[接近/保持](../../experiments/APPROACH_HOLDING_20261117.md)。
- 训练命令：[TRAINING.md](../../docs/TRAINING.md) 双臂章节。
- 当前状态：[AGENTS.md](../../AGENTS.md) 双臂实验项。

**本稿是 DeepSeek 单方提案。** 发版范围与“研究冻结”需用户定稿；发行动作由用户执行。若批准，我按第三节准备到可 tag 状态。
