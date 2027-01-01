# OptiAgent 0.3.0

用有限的尝试次数，给多道组合优化题分配计算资源。支持同构机器排程、0/1 背包和对称旅行商三类结构化输入。程序能选算法、改进解、拒绝无效候选，并把通过复测的方法导出成 Python 代码。

## 开始使用

需要 Python 3.11 或更高版本。解压后在本目录执行，不需要额外安装依赖或登录账号。在 Windows 上也可以双击 `Run-OptiAgent.cmd`，或将一个 JSON 文件拖到它上面。双击运行九题演示，拖入文件时整批最多试 128 次。

```bash
python -B -m optiagent demo --trace
python -B -m optiagent solve examples/batch.json --budget 7 --trace
```

演示中，`accepted` 表示更新了最佳方案，`unchanged` 表示保留原方案。`bound` 是从题目算出的目标界限，只有方案达到界限时才能据此确定最优。对背包，价值越大越好。对排程和旅行商，目标越小越好。

本版增加了背包分支搜索，也更新了排程组合与路线重连规则。解压后可以直接运行。0.1 和 0.2 版自训模型需要重新训练。若要原样复现旧版导出的程序，请搭配对应的旧版运行。

### 限时运行

```bash
python -B -m optiagent solve examples/batch.json --budget 30 --time-ms 3 --trace
```

D 模式按剩余题数和输入规模估计首轮用时。时间紧时，日志中的 `coverage` 表示这次先跳过模型预测，用较快的方法给出可行解。若还有时间，会继续安排修复。这些操作都计入预算。估计基于开发机耗时，无法保证每道题都能在截止前完成，部分解的质量也可能降低。

背包方法 `branch` 最多探索 64 个分支节点。每次调用算一次尝试，`branches` 记录实际展开的节点数。只有搜索已排除所有更优解、候选通过检查且及时返回，才会标记 `branch_complete` 并停止给这道题分配次数。

### 换成自己的数据

复制 [examples/batch.json](examples/batch.json)。每个任务都有唯一的 `name` 和一个 `case`，系统根据字段识别题型。整数编号均从 0 起。

| 输入 | 约束和含义 | 输出 |
| --- | --- | --- |
| `machines` 和 `jobs` | 相同机器数量，各作业耗时 | 每个作业使用的机器编号，目标是最晚完工时间 |
| `capacity` 和 `items` | 容量和若干 [重量, 价值]，每件物品单独可装下 | 选中的物品编号，目标是总价值 |
| `distances` | 对称整数距离矩阵，对角线为 0，其他距离为正 | 从城市 0 出发的排列，目标包括最后返回 0 的距离 |

每批最多 128 道题。每题最多 128 台机器、作业、物品或城市，旅行商至少 3 个城市。除距离矩阵的对角线外，输入值均为正整数，耗时、容量、重量、价值和距离均不超过十亿。若需要每题都得到一次机会，请将 `--budget` 至少设为任务数量，并留出足够时间。

### 保存和复用解法

```bash
python -B -m optiagent solve examples/batch.json --budget 12 --out runs/first.json --emit my_solver.py
python -B my_solver.py examples/batch.json
```

输出路径必须是新文件。JSON 包含决策、候选、目标值和答案。导出的代码只保留题名、题型、算法和通过检查的改动，重新求解时可以换数据，题名和题型需要对应。请在项目根目录生成和运行脚本，或安装本项目使 Python 可以导入 `optiagent`。只会导出全部有解、从头重跑与已保存答案完全一致的程序。时间或次数用尽导致部分题无解时返回退出码 2，可在 JSON 查看已有结果。

## 四个模块如何配合

- **选择算法**　[model.py](optiagent/model.py) 为每一类题训练 9 棵浅回归树，预测初始方法的相对表现、切换方法的潜在收益和修复收益。自带模型使用每类 1,024 个合成训练样本。
- **分配预算**　[search.py](optiagent/search.py) 先覆盖整批，再结合当前解与界限的差距、预测收益、尝试次数和连续未改善次数决定下一题。C 和 D 同时考虑切换初始算法与修复现有解的收益。每次尝试只更新当前题的优先级。每运行一次初始算法或局部修改消耗一次预算，失败也计数。已达到界限的题会提前停止。
- **反馈改进**　[portfolio.py](optiagent/portfolio.py) 与 [tour.py](optiagent/tour.py) 根据最忙机器、背包剩余空间或路线绕行程度选择修复操作。通过独立检查并严格改善目标才更新程序。排程可重新组合瓶颈机器上的作业。背包在容量不足时最多重选 12 件物品，按两组分别枚举组合再配对。若按改动前的方案计算，所有有希望获得更高价值的组合都已覆盖，`exchange_complete` 会标记为真，剩余预算留给其他题。路线改动按受影响的边计算收益，最后复核整条路线。
- **协作决策**　[agents.py](optiagent/agents.py) 中的构造、修复和经验代理分别提出备选操作。经验代理在一批任务内共享同类编辑的已验证收益。协调器只执行一个提案，评测器核算可行性和目标值。这些是同一进程内的策略角色，无需多个大模型。

## 实验和复现

```bash
python -B -m optiagent bench --split dev --batches 10 --budget 15
python -B -m optiagent bench --split test --offset 800 --batches 100 --budget 15 --out runs/test.json
python -B -m optiagent bench --split shift --offset 800 --batches 100 --budget 15 --out runs/shift.json
python -B -m optiagent bench --split test --offset 800 --batches 100 --budget 150 --time-ms 3
python -B -m optiagent train --count 1024 --out runs/policy.json
python -B -m optiagent demo --policy runs/policy.json
python -B -m unittest discover -s tests -q
```

| 模式 | 选择与调度 |
| --- | --- |
| baseline | 各题按固定顺序轮询，从最长作业优先、价值密度、最近邻开始 |
| static | 训练集上逐个加入能使整组当前最好得分均值最高的方法，固定每类顺序后轮询 |
| A | 按输入特征预测各算法的排名，轮询 |
| B | 在 A 上加入动态任务调度 |
| C | 在 B 上加入根据当前解选择的局部修复 |
| D | 用多方提案与批内经验选择重建或修复，默认模式 |

每批有 9 题，每类 3 题。训练、开发、测试和分布变化样本使用不同的种子空间。训练目标只来自可行算法和目标界限。测试时先运行所有策略并复测，再使用精确解计分。最小化问题得分为 100 × 最优值 / 实际值，最大化问题得分为 100 × 实际值 / 最优值，缺失解计 0。100 分代表达到精确最优值。统计区间对整批配对差异重采样 2,000 次。分布变化组使用更大规模，调整作业时长分布、物品相关性和城市聚类。所有题型在训练时都已知。

同一次数下不同算法耗时可能不同。`--time-ms` 限制单批搜索，包括特征计算、提案和检查。训练、模型文件读取、整批重放与精确解计算单独进行。超时后不采纳新结果，已启动的操作可能稍后返回。计时受机器负载影响。D 相比 C 同时改变了策略和协作机制，二者差值不能单独归因于代理数量。

## 可选本机模型

默认离线。只有显式指定 `--local-port` 才会让 D 在多个提案之间请求本机兼容 Chat Completions 的服务。请使用自己信任的本地服务。发送内容包括题型、数值特征、当前目标和界限、最近几次反馈与候选操作。模型只能返回合法的选择编号，超时或格式错误就使用本地排序。模型返回的文本不会作为代码运行。`--calls` 控制单次运行的请求上限，未提供用量时标记为未知。

```bash
python -B -m optiagent demo --local-port 8080 --local-model local --calls 2
```

当前版本仅处理上表中的结构化输入，未接入比赛账号，不解析任意自然语言题面，也不会自动发布或提交。排程和背包基础模块沿用本工作区 Solver Budget Lab 版本 `0dfaf8c`。
