# R15 蓝块纠偏到位后的首次释放

[完整实验结果](REPORT.md)记录了入训和封存后示范、四个布局的成对闭环及 event 38 的同帧对照。

本实验的训练单位是一条真实执行的模型移动、该移动后的首次释放，以及随后放稳蓝块的教师请求。每段额外保存接管前连续三个决策时刻的原始公开观测、请求和回执。训练仍使用 R13 的三帧窗口。接管前的记录只提供历史，监督从教师第一次请求释放开始。

实验在服务器共享目录 `/mnt/yy2607004_hs/robotwin-triarm/panda-arrival-R15` 运行。脚本依赖同级目录中的已归档模拟器、推理运行时和 R8、R10、R13、R14 实验。真实几何仅用于训练场景准备、采集筛选和事后验收。留出布局执行原来的公开观测接口和安全检查。

## 采集

- `survey.py` 在训练档案的真实三帧观测上执行冻结 R13，利用持物变换估算关节目标的落点。估算结果用于选择采集起点。
- `roll.py` 在训练布局 0 和 2026111716 上执行对应的 R8 前缀，接着运行 R13。
- `warm.py` 从既有训练教师的公开准备动作开始。采集端可以用公开关节动作布置纠偏起点。每次发给执行器的模型纠偏动作都保留原始预测，选择器历史依据实际已提交的请求重建。`trials.json` 区分准备动作和模型动作。
- 训练准备有三种可选方式。`PANDA_TRAIN_ANCHORS=1` 重访同布局教师的三个真实关节路点，并微调最后一个准备路点。`PANDA_TRAIN_LOW=1` 准备距目标中心 26–50 mm、离桌 4–24 mm 的低位偏移状态。`PANDA_TRAIN_TARGET=1` 用训练侧历次落点预测选择下一次准备路点的偏移。`PANDA_TRAIN_INITIAL_SCALE` 指定首次准备偏移沿固定方向的倍数。这些开关只决定训练场景准备。到位前的最终动作必须与冻结 R13 在当时公开输入上的实际预测逐项相同，训练清单会逐帧标出动作来源。
- `collect.py` 与 `draw.py` 是初筛时使用的固定档案分支，仅当实际执行通过时才可能获得教师示范。
- `admit.py` 核对 R13 原始预测与实际移动完全相同，再核对紧接着的蓝块首次释放和两个持续释放均获准。准入要求包括纠偏幅度至少 15 mm、蓝块在目标区内连续放稳至少 100 个物理步、另两臂持物、无未完成接触且时间验收通过。纠偏幅度按蓝块水平偏差与正向离桌间隙组成的距离计算。

## 训练与评测

`train.py` 从冻结 R13 初始化，按 `recipe.json` 混合历史教师数据与新增教师监督。可训练参数为当前时刻的动作类别、参与臂和支撑面的 19 个线性输出。推理时扩散条件固定取自 R13，以便在同一输入和随机数下比较两版动作选择。采集用的场景准备与教师接管逻辑只在采集进程内使用。

```bash
source /root/robotwin-runtime-20261024/env.sh
cd /mnt/yy2607004_hs/robotwin-triarm/panda-arrival-R15
D=../panda-dp-20261116-SayUOp/venv/bin/python
sha256sum -c frozen-before.sha256
# Examples of independent training runs in a fresh output directory
python -B roll.py run 0 42 4
python -B warm.py run teacher-2026111701-v1 42 0
PANDA_TRAIN_ANCHORS=1 python -B warm.py run teacher-2026111707-v2 46 3
# After collection
"$D" -B admit.py
"$D" -B package.py
"$D" -B train.py
cp -n ../panda-onpolicy-R13/layouts.json .
for slot in 0 1 2 3; do
  python -B evaluate.py run R15 "$((2026112201+slot))" "$slot" &
done
wait
"$D" -B score.py
"$D" -B same_frame.py
sha256sum -c frozen-before.sha256
```

`score.py` 核对执行前缀、公开观测、接管时物理状态、策略输入张量、执行历史和采样器状态。蓝块连续稳定与完整三块堆叠分别计分。若 R8 在前缀内失败，则该布局计入完整闭环分母，并标记未进入自主纠偏。

本轮使用 `finish.py` 在满足至少四条、至少两个训练布局的条件后启动封存。封存还等待已经触发接管的分支完成释放。实际入训 ID 以 `admission.json` 为准。两条较晚完成的示范仅由 `transfer.py` 离线核验。`stop_collection.py` 在清单写出后关闭该实验中尚未到达接管点的采集服务，保留停止原因。
