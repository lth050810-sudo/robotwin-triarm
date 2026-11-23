# R26 训练布局的模型接管示范

[实验结果](REPORT.md) · [训练样本验收](admission.json) · [四个留出布局的逐动作评分](results.json)

## 复现条件

在服务器 `/mnt/yy2607004_hs/robotwin-triarm` 下的新同级目录中复制本实验的脚本、cases.json、recipe.json、layouts.json 和 frozen-before.sha256。训练和评测依赖该服务器上的原始示范、R8 前缀、历代冻结权重和仿真运行时。先在父目录执行 `sha256sum -c 新目录/frozen-before.sha256`。启动前缀、训练布局和采样种子按 cases.json，训练数据与四个留出布局分开使用。

单个采集任务的入口是 `python -Bu collect.py run 名称 GPU编号`。其中名称取自 cases.json。运行时先加载 `/root/robotwin-runtime-20261024/env.sh`，切回实验目录，用同级 `panda-dp-20261116-SayUOp/venv/bin/python` 运行。每个名称使用独立输出目录；重跑使用新目录。模型推理服务重建最近八次实际执行的请求与回执，三帧图像、机器人状态和执行反馈保持因果顺序。暖启动前缀的真实动作来源见每条 case 的 source。数据采集过程中，教师只能通过公开动作接口操作，测得的方块位置仅供确定采集时机、教师控制和验收使用。

历史自主分支 native-10-archive 使用 `CUDA_VISIBLE_DEVICES=7 /root/robotwin-runtime-20261024/venv/bin/python -Bu natural.py native-10-archive` 启动。它核对模型真实运行的每帧观测及请求，然后在新仿真中从到位点交给教师。其他病例沿用 collect.py。

## 验收与训练

admit.py 逐项核验模型阶段的实际请求与原生解码结果、教师与模型的动作边界、请求受理和物理步数、释放成员及支撑面。每条样本包含接管前八次请求的观测与回执，因此接管前的连续三帧可单独重建。每个动作预测仍使用截至当前的三个观测。零步拒绝保留为历史。蓝块释放后必须至少连续 100 个物理步满足位置、线速度及角速度条件，同时另外两臂仍持物。teacher-clips.tar.gz 按“名称/decision-事件号”保存原始 NPZ、请求和回执，dataset.json 中另保留服务器原始文件路径。[可移植数据](teacher-clips.tar.gz)

正式训练的第二类要求模型在真实零步拒绝后亲自执行一次移动，物理到位后教师的第一条请求只能是 arm_0 向桌面释放。教师在拒绝后接管并完成下降的已验收轨迹单列在辅助清单，训练器仅读取正式清单。[辅助示范](auxiliary.json)

R26 沿用 R24 的父权重、原有训练集、离散动作读出、优化器、种子及 800 次更新。新增监督包含高处三臂持物移动、拒绝后下降到位的单臂释放，以及这些示范其余获接受的教师动作。各轨迹在所属组等权，完整的动作依次循环取样，额外损失系数依次为 0.5、0.5、0.15。在线推理使用相同解码和安全阈值。[训练](train.py) · [样本编码](takeover.py)

完成采集后，从新实验目录运行下列命令。score.py 使用原始物理记录重新计算 R23、R24 与 R26 的结果，并对照上轮的冻结分数。audit.py 仅在 R26 权重封存后比较训练窗口及历史失败状态。

```bash
bash run.sh
py=../panda-dp-20261116-SayUOp/venv/bin/python
CUDA_VISIBLE_DEVICES=7 "$py" -B control.py
CUDA_VISIBLE_DEVICES=7 "$py" -B audit.py
"$py" -B score.py
"$py" -B finish.py
sha256sum -c delivery.sha256
```

评测计数区分模型选了释放、请求获得接受、蓝块放稳、完整堆叠并回位。布局在前缀内终止时，该局记录为完整任务失败，首次释放单独按实际接管的局数统计。[逐局概要](overview.json) · [模型打分](audit.json)
