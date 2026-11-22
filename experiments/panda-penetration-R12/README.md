# R10 蓝块下降预检复核

该实验重放 R11 已发出的公开请求，定位 seed 0 的 event 36 和布局 2026111716 的 event 44。模型自主成绩沿用 R11。此处的重放和离线关节替换均不计入策略成功率。

## 重现

将本目录作为 `panda-penetration-R12` 放到 R11 归档的同级目录。沿用 R11 的仿真资源、两条 R10 完整记录、布局 2026111716 的已实现末端路径、R2 candidate、R10 权重及数据、原教师记录和物理轨迹读取工具。运行目录中的 `verified-0` 和 `verified-16` 应由本次重放新建。一次重放只运行到指定拒绝，原评测入口会因堆叠未完成而返回 1。复核是否通过以 `verify.py` 的退出状态为准。

```bash
cd /mnt/yy2607004_hs/robotwin-triarm
source /root/robotwin-runtime-20261024/env.sh
A="$PWD/panda-history-20261120-R2/candidate"
export PYTHONPATH="$A/src:$A/src/tests:$A/tools:$A/upstream"
export PYTHONDONTWRITEBYTECODE=1
cd panda-penetration-R12
CUDA_VISIBLE_DEVICES=5 python -u -B replay.py 0 verified-0
CUDA_VISIBLE_DEVICES=6 python -u -B replay.py 16 verified-16
SCORER=../panda-dp-20261116-SayUOp/venv/bin/python
"$SCORER" -B compare.py
"$SCORER" -B coverage.py
"$SCORER" -B verify.py
```

## 证据和口径

- `replay.py` 的 `choose` 在每次动作前逐项比对公开元数据、关节、控制目标、末端位姿和相机数组，再发送归档请求。`capture` 只在目标 event 的原生 `SupportLease.observe` 抛出异常后读取拒绝对象、支撑面、最低角和采样坐标，原异常继续向上传递。
- `verify.py` 核对每条请求、接受结果、起止仿真步、失败前的物理状态、预检输入摘要和采样计数，同时复核权重及选择器摘要。`verified.json` 中 `sample_ordinal` 从 1 开始。`waypoint_coordinate` 是路径上的坐标，首个路点为 0，插值点可带小数。采样点和物理执行步分别计数。
- `compare.py` 的 `compare_rows` 用方块中心相对目标的有符号 X、Y 偏差及最低角到台面的高度，按三维欧氏距离匹配同布局教师。候选来自教师首次成功 hold 之后、第一次尝试释放蓝块之前已接受的 qpos 请求。每条关节增量均以该请求前的实测关节位置为基准。`comparison.json` 包含最近三条候选、完整三臂关节对照及归一化边界。`coverage.py` 对 R10 新增的有效蓝块关节目标使用相同的几何距离。
- `geometry.py` 的 `calculate` 使用实际 Panda URDF 做正运动学。它把失败帧实测的手掌与蓝块相对变换固定下来，分别投影模型目标、最近教师的关节增量和逐关节替换后的目标。随后在执行器实际拒绝的采样关节上验证最低角误差小于 0.05 mm。`geometry.json` 中的目标点间隙是刚性持物假设下的几何估计，整条轨迹可执行性和放置稳定性仍需闭环实测。
