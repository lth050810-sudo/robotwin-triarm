# R23 近桌面移动的直接监督

[实验结果](REPORT.md) · [原始窗口便携包](near-windows.tar.gz) · [逐决策闭环评分](results.json)

## 数据和训练

从 R21 的八条训练布局轨迹中提取真实窗口。以教师刚到位并首次释放蓝块的决策为 t，本轮新监督的是 n=t−3 的原始关节移动和三臂持物声明。在每个近桌面决策前保留 n−3、n−2、n−1 三个连续观测，并保留 n 至 t 及各自的真实请求与回执。训练输入按现有模型的三帧约定使用 [n−2,n−1,n]，释放端使用 [t−2,t−1,t]。补录的 n−3 也包含在可移植包内。世界坐标间隙仅用于选样和记录。释放后的连续放稳证据沿用同一批教师原始轨迹的物理验收。[取样](prepare.py) · [归档核验](verify_pairs.py) · [原稳定证据](../panda-direction-R21/archive-check.json)

R23 和 R21 从同一 R19 父权重出发。原 R21 的旧样本抽样、8 条最后一步移动与首次释放的配对、随机种子、800 步更新、优化器与各项原有损失均保留。每批的五条轨迹用同一批索引取新移动和原释放的标签。新移动的离散监督以 0.5 系数加入，使动作种类、成员与支撑三个输出的单端权重与原配对中释放端的权重相同。原释放标签已计入同批目标，未重复计权。此处配对指同一轨迹同时监督两个决策。在两个时刻之间还存在两次真实移动。移动动作的连续目标和线上执行流程均沿用冻结基线。[训练入口](train.py) · [训练配置](recipe.json) · [对照训练复算](supervision_control.py)

## 复现

在原服务器 `/mnt/yy2607004_hs/robotwin-triarm` 的新同级目录中复制本实验的 Python 文件、run.sh、recipe.json、layouts.json 和 frozen-before.sha256。需要该服务器封存的父权重、教师原始记录、以前的训练数据和运行时。先从父目录执行 `sha256sum -c 新目录/frozen-before.sha256`，随后从新目录运行以下命令。

```bash
bash run.sh; echo "$?" > pipeline.status
test "$(cat pipeline.status)" = 0
py=../panda-dp-20261116-SayUOp/venv/bin/python
"$py" -B verify_pairs.py
CUDA_VISIBLE_DEVICES=7 "$py" -B supervision_control.py
CUDA_VISIBLE_DEVICES=7 "$py" -B verify_context.py
CUDA_VISIBLE_DEVICES=7 "$py" -B audit.py
"$py" -B training_summary.py
"$py" -B score.py
"$py" -B finish.py
sha256sum -c delivery.sha256
```

四个开发留出布局各独立复位一次，沿用相同的 R8 前缀、采样种子 42、256 请求预算和连续五次零步拒绝上限。R19、R21 使用冻结历史运行，并从原始记录重算。解码阶段已作出却未提交的释放也计入早放预测。移动漏报统计的分母为接管后所有移动预测，遇到前缀失败则报告未接管。对照旧状态的离线读数另存于 audit.json，其中 2201 的 R21 旧 event 38 沿用有误差记录的 R22 重建帧。[逐局概要](overview.json) · [固定状态与训练帧打分](audit.json)
