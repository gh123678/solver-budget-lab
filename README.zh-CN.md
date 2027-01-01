# Solver Budget Lab

[English](README.md) · [原实验](docs/experiment.md) · [迁移检验方案](docs/protocol.md) · [实验数据](results/)

**[OptiAgent v0.12.0](OptiAgent/)** 可以在同一批任务中处理排程、背包和旅行商问题。它从已验证的尝试中学习下一次机会分给哪道题，每轮用新题比较候选策略，并保留可以复现的历史版本。大图会根据局部连接费用选择初始路线和修复方法。路线算法按端点代价选择连接顺序，首次构造最多调整九次。分配模型从已经完成的修复中学习，判断下一次尝试分给哪道题。进入 `OptiAgent` 目录，运行 `python -B -m optiagent demo --trace` 即可离线查看九道题的求解过程。Windows 用户也可以双击该目录里的 `Run-OptiAgent.cmd`。下方原实验仍在仓库根目录运行。

**手上有 10 道任务、15 次尝试机会，下一次应该给谁？**

这个仓库研究优化 Agent 如何分配有限的尝试次数和运行时间。系统先选任务，再运行候选算法，逐项检查解的可行性。只有通过检查且开发集得分更高的方法才能替换当前最佳方案。排程和 0/1 背包分别用独立样例评测。

![对照轮询策略，15 次预算时自适应策略领先约 2.45 个百分点，20 次时低约 0.15 个百分点](results/comparison.svg)

## 在本机复现

使用 Python 3.11 或更高版本。在仓库根目录运行，无需安装第三方包，也无需账号或模型额度。

```bash
python -m solverlab --budget 15
python -m solverlab --trace adaptive --budget 20
python -m unittest discover -s tests -v
```

第一条命令使用最初的 20 个随机种子，第二条逐步显示保留与淘汰的算法，第三条运行测试。要核对下面的数字，请复跑新增的 80 组实验。

```bash
python -m solverlab --start 20 --seeds 80 --check results/replication.json
```

## 背包、计时和回放

```bash
python -m solverlab --family knapsack --budget 15 --calibrated
python -m solverlab.transfer --check results/transfer.json
python -m solverlab.controls --check results/order.json
python -m solverlab.timing --family knapsack --budget-us 400 --out runs/clock.json
python -m solverlab.timing --replay runs/clock.json
```

固定次数实验会复用同一种子下的确定性计算。计时模式逐次实跑，从分配候选到检查完开发样例都计时。单个函数可能晚于时限返回，逾时结果不能替换已验证的版本。可用 `--reserve-us` 指定剩余时间低于多少微秒就不再启动新候选。准备阶段与留出集评分单独计时。回放核对决策与得分，实际速度取决于机器和负载。输出文件需要使用新名称。

## 原排程实验的四种策略

| 策略 | 怎么分配尝试 | 15 次 | 20 次 |
| --- | --- | ---: | ---: |
| 逐题做完 | 一题的三种方法都跑完，再换下一题 | 49.74 | 69.53 |
| 轮询 | 每道题试一种方法，再按原顺序开始下一轮 | 94.13 | 98.29 |
| 弱项优先 | 先覆盖十题，再优先改开发集得分最低的题 | 96.58 | 98.14 |
| 分轮改弱项 | 优先选择尝试次数最少的题，再在其中挑弱项 | 96.59 | 98.29 |

这里的一次尝试是用一种算法运行某个任务的四个开发样例。每个随机种子包含十个任务，每题再用六个独立样例评测。每个评测样例的得分等于最优完工时间除以实际完工时间，未覆盖的题记零。表中是等权均值乘以 100，越高越好。

**15 次预算时**，弱项优先比轮询平均高约 2.45 个百分点。新增 80 组中有 79 组更好。**20 次预算时**，弱项优先平均低约 0.15 个百分点。800 个任务中，有 125 个只得到一次尝试，同时有 125 个已得到三次尝试。分轮改弱项在第 20 次时保证每题都试过两种方法，因此与轮询持平。

## 这个项目能说明什么

它展示了如何分配尝试、保留有效版本、隔离开发和评测数据，以及检查一个结论在新随机种子下是否成立。两类问题各用三种本地 Python 算法。项目没有调用大模型，也没有实现多智能体协作。所有算例均为合成数据，不能据此预测比赛得分或模型费用。

代码和文档在 AI 编程工具辅助下完成。参见[选择逻辑](solverlab/workflow.py)、[精确解核验](tests/test_scheduling.py)和[下一阶段计划](docs/roadmap.md)。
