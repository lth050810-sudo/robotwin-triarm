# R19 两类到位轨迹的公开动作教师示范

实验比较固定 R15、R17 和从 R17 继续训练的 R19。结果与复现核验见 [REPORT.md](REPORT.md)。

## 采集及核验

[collect.py](collect.py) 在已经用于训练的历史布局上运行三臂教师，到原下降段时分支，通过公开关节或末端位姿请求布置偏移、完成纠偏和释放。训练教师可以使用物理轨迹核验到位和稳定。评测继续使用原来的模型输入和执行器。每次仿真独立重置，支持穿透、碰撞、滑移、时间和拒绝保护均由既有执行器执行。

水平组需要一次真实关节请求将蓝块水平误差减小至少 30 mm。末端组需要一次真实末端位姿请求将蓝块下降至少 25 mm。两组释放都要求三臂 HELD、无 pending、水平误差小于 25 mm、间隙在 [−1, 0.3] mm。到位后下一决策由 arm_0 朝桌面发出首次释放，并完成两次后续释放。三个请求都必须真实获准并各推进 100 步。

[admit.py](admit.py) 从物理记录独立重算到位前后的几何，检查回执和观测文件摘要。蓝块必须连续至少 100 步为 FREE，另外两块继续 HELD，蓝块水平误差小于 25 mm、绝对间隙小于 1 mm、线速度小于 5 mm/s、角速度小于 0.1 rad/s。窗口从到位前三个观测连续保留到释放收尾，另附前八个真实请求和反馈，以及每个物理步的蓝块姿态、速度和三臂接触状态。监督包括最后一个纠偏动作和三个释放请求。标签在训练时使用相应事件之前的三帧公开输入。供移植使用的 [teacher-clips.tar.gz](teacher-clips.tar.gz) 含相对路径清单、四路图像、机器人状态、真实请求及物理验收摘要。

## 训练与评测

[train.py](train.py) 复用 R17 配对损失、34 个历史正例、5 个二值反例及旧动作回放。从 R17 初始化，轮流抽取历史、较近期、水平纠偏、末端下降四组正例，并回放这轮新增的真实动作。训练固定为 800 次更新，只更新当前时刻的种类、参与臂、支撑和时长输出行。其余权重逐元素比对。四个留出布局与两个固定验证窗口均在权重封存后打分。

[evaluate.py](evaluate.py) 保留原 R8 前 33 条请求、同一推理种子 42 和 256 条请求预算。任一布局在接管前失败时，仅计入整任务分母。[score.py](score.py) 直接比较三个版本的前缀、接管张量、物理状态、历史和随机数状态，并复算 R15 与 R17 的历史结果。[validation.py](validation.py) 在同一真实观测上用生产解码核验两条验证示范的动作、单臂成员、桌面支撑和持续时间。

## 服务器复现

在 `/mnt/yy2607004_hs/robotwin-triarm` 新建同级实验目录，复制本目录中的 Python 文件、`run.sh`、`recipe.json`、`layouts.json`、`frozen-before.sha256`。依赖同级归档的教师轨迹、权重和运行时。以下演示第一批八个采集作业，实际接纳的尝试及任何重采见报告和采集清单。

```bash
cd /mnt/yy2607004_hs/robotwin-triarm
new=$(mktemp -d "$PWD/panda-teacher-release-repro-XXXXXX")
cp panda-teacher-release-R19/{*.py,run.sh,recipe.json,layouts.json,frozen-before.sha256} "$new/"
sha256sum -c "$new/frozen-before.sha256"
cd "$new"
source /root/robotwin-runtime-20261024/env.sh
slot=0
for family in horizontal ee; do
  for suffix in 1 4 7 12; do
    CUDA_VISIBLE_DEVICES=$slot python -B collect.py "$family" "$suffix" a > "$family-$suffix.log" 2>&1 &
    slot=$((slot+1))
  done
done
wait
for job in "4 b 0 -0.85 -0.28" "7 b 1 0.32 -0.28" "4 c 2 0.32 -0.45" "7 c 3 -0.85 -0.45"; do
  read suffix trial slot angle bias <<< "$job"
  CUDA_VISIBLE_DEVICES=$slot PANDA_STAGE_ANGLE=$angle PANDA_Z_BIAS_MM=$bias python -B collect.py horizontal "$suffix" "$trial" > "horizontal-$suffix-$trial.log" 2>&1 &
done
wait
py=../panda-dp-20261116-SayUOp/venv/bin/python
"$py" -B admit.py
"$py" -B package.py
"$py" -B verify_clips.py
bash run.sh
"$py" -B validation.py
"$py" -B score.py
"$py" -B finish.py
sha256sum -c delivery.sha256
```

训练和仿真产生的大型权重与逐步物理轨迹存放在服务器。仓库中的 [training.json](training.json) 记录权重和训练清单摘要，[results.json](results.json) 保存逐决策闭环评分，[validation.json](validation.json) 保存同帧检查。
