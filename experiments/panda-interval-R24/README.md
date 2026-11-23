# R24 全段配对监督

[实验结果](REPORT.md) · [三版逐决策评分](results.json) · [八条示范的完整原始窗口](../panda-near-supervision-R23/near-windows.tar.gz)

## 数据、训练与评测

用 t 表示蓝块刚到位、教师首次向桌面释放的事件。八段均为 t−3、t−2、t−1 连续三个三臂持物的关节移动，t 为 arm_0 单臂首次释放。八段取自训练布局。逐步核验了原始观测、实际动作、成员与支撑、相邻执行回执和步数。每一步训练取截至当前的三个真实观测。完整的观测文件、回执和动作与 R23 共用同一份归档，每个训练窗口的三帧身份记录在 intervals.json。[数据读取与验证](interval.py) · [逐窗口索引](intervals.json)

从 R21、R23 的共同父权重 R19 开始，复用 R23 的旧样本与抽样顺序、优化器、随机种子和 800 次更新。本轮唯一新增的损失来自 t−2，系数为 0.5。每批抽到的五个轨迹索引同时用于四个决策，因此每条轨迹在每个时刻都有 500 次配对监督。三条早放均在训练中直接监督，并在封存后的结果中逐条核验。所有八条等频。连续生成分支、在线三帧与执行历史、R8 接管机制和安全阈值均沿用原评测配置。原始几何仅用于训练选样与事后判分。[训练器](train.py) · [配置](recipe.json) · [监督对照验证](verify.py)

评测时每个留出布局独立复位一次，随机种子 42，预算 256 个请求，连续五次零步拒绝终止。相同 R8 实际请求前缀最长 33 步。通过前缀的布局比较三版接管时的输入张量、执行历史、随机数与物理状态哈希。首次释放的既有几何就绪标准为水平偏差小于 25 mm 且间隙在 [−1, 0.3] mm 内。获接受、连续放稳 100 个物理步、整任务通过分别记录。对照 R21、R23 的各局分数从原档重算并与归档值比对。[闭环运行器](evaluate.py) · [评分](score.py)

## 复现命令

服务器归档父目录为 `/mnt/yy2607004_hs/robotwin-triarm`。在该目录下新建同级实验目录，将本实验的 Python 文件、run.sh、layouts.json、recipe.json 和 frozen-before.sha256 拷入。使用原服务器上同级的冻结权重、训练数据、R8 前缀、仿真运行时和 R21、R23 对照原档。从新的实验目录运行下列命令。

```bash
bash run.sh; echo "$?" > pipeline.status
test "$(cat pipeline.status)" = 0
py=../panda-dp-20261116-SayUOp/venv/bin/python
CUDA_VISIBLE_DEVICES=7 "$py" -B verify.py
CUDA_VISIBLE_DEVICES=7 "$py" -B audit.py
"$py" -B training_summary.py
"$py" -B score.py
"$py" -B finish.py
sha256sum -c delivery.sha256
```

原始逐事件输出和 R24 权重保存在服务器的 `panda-interval-R24`。GitHub 收录分析、训练及评测代码、配对样本索引、动作打分、四局结果和校验记录。[训练记录](training.json) · [原始结果摘要](raw.sha256) · [交付文件校验](delivery.sha256)
