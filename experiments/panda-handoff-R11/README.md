# 首次进入目标区后的策略接管实验

这个实验比较 R8 和 R10 接手同一蓝块运输状态后的动作。每轮均重新启动仿真及推理服务，由 R8 实际执行前缀。第一个满足以下条件的决策边界作为接管点：三臂加固已完成，蓝块仍由 arm_0 持有，蓝块中心到目标中心的水平距离不超过 25 mm。seed 0 对应 event 33，2026111716 对应 event 40。

## 运行

把本目录放在与已有实验归档同级的空工作目录。需要 panda-history-20261120-R2 的 candidate 源码与基座权重、panda-immediate-R8 的历史选择器和对应完整轨迹、panda-blue-correction-R10 的微调权重、panda-hold-window-20261121-R5 与 dp20-red-6iUIzN 的物理评分工具，以及 RoboTwin 仿真和推理运行时。使用与这批归档相同的仿真资源及软件版本。GPU 编号由 run 的最后一个参数指定，服务使用该编号加 4。路径常量位于 handoff.py。

```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B handoff.py run 0 R8 0
python3 -B handoff.py run 0 R10 1
R11_PAIRED=1 python3 -B handoff.py run 16 R8 2 &
R11_PAIRED=1 python3 -B handoff.py run 16 R10 3 &
wait
../panda-dp-20261116-SayUOp/venv/bin/python -B score.py
```

推理采样种子为 42。seed 0 由 R8 实时执行，逐步与原档案核对相机、低维状态、观测元数据、真实请求、接受结果及步数。2026111716 的历史末端动作在独立重新规划时可能产生不同的关节路径。两个进程须并行启动并共用 plans-16：前缀逐条执行归档的 R8 请求，R8 现场生成末端路径，另一分支在目标和初始关节状态一致时使用相同的位置与速度序列，仍经过原执行器的预检。前缀中的推理同步推进生成器，动作历史按真正执行的请求重建。到达接管点后，在两组输入张量、八次执行历史和随机数状态全部对齐时开始自主推理。各自的后续动作独立规划。评分另核验现场物理状态、原始公开观测、前缀执行记录，并量化接管点相对历史归档的差异。

comparison.json 中的 tail 按决策记录动作前后的间隙、水平误差、动作种类、成员、支撑、pending、执行步数及拒绝原因。geometry_step 为蓝块仍被夹持、中心落在目标区、最低角到台面间隙首次进入 −1 至 +0.3 mm 的物理步。这只是几何条件，首次释放是否可执行以执行器接受 begin_release 为准。稳定放置沿用 R10 的连续 100 步检查。

## 单动作复核

probe.py 使用 2026111716 本次 R8 的真实请求及其已记录的末端路径，在接管之后首次符合释放几何条件且 pending 为空的决策边界，对 arm_0 单独发一次 begin_release。该分支仅用于核验机会，不计入自主评测。设置 PYTHONPATH 为 candidate 下的 src、src/tests、tools、upstream，用仿真运行时执行 probe.py；结束后用推理环境执行 finish.py 生成对照报告与 opportunity-result.json。
