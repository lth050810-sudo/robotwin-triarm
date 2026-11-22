# 蓝块首次释放单步对照

对照是 R13 在留出布局 2026112202 的已归档闭环。此实验只在索引 38 替换一次公开请求。物理复现与离线动作选择诊断各自独立。模型权重、环境、策略规则及原始评测记录均沿用归档版本。

在与 `panda-onpolicy-R13` 同级的新实验目录中运行以下命令。仿真依赖原有资产，离线部分依赖三批示范的公开观测、原始决策和物理轨迹。R13 的参数及三批数据的来源见上游实验的 `training.json`。源文件和运行目录通过脚本所在位置定位。

```bash
cd /mnt/yy2607004_hs/robotwin-triarm/panda-release-R14
sha256sum -c frozen.sha256
source /root/robotwin-runtime-20261024/env.sh
A=$(realpath ../panda-history-20261120-R2/candidate)
export PYTHONPATH="$A/src:$A/src/tests:$A/tools:$A/upstream"
CUDA_VISIBLE_DEVICES=2 python -B -u probe.py
LEARNER=../panda-dp-20261116-SayUOp/venv/bin/python
"$LEARNER" -B verify.py
CUDA_VISIBLE_DEVICES=4 "$LEARNER" -B heads.py
python3 -B summarize.py
sha256sum -c frozen.sha256
```

`probe.py` 逐动作复现 0–37，在发出索引 38 的请求前逐元素比较公开观测；两次重置各自生成的会话 UUID 单独处理。替换动作指定 arm_0、block_0、table 和 100 个物理步，使用教师原本的首次释放格式。原仿真入口仍会因为三层整任务尚未完成而返回非零；单步验收由 `verify.py` 检查。始终保留已有输出目录，重现应在独立目录运行。

`heads.py` 对每条教师轨迹分别取首次尝试、首次获准释放，以及获准释放前一条请求。按实际三个决策帧重建四路 RGB 和低维输入，按最近八条公开执行记录重建动作选择器的历史。运行 R13 当前时刻的原动作头与原选择器，保存八类原始及选择分数。输入替换使用原编码器得到的四路相机特征和相同归一化后的低维量，在三个帧的指定位置交换；其余输入取自被解释的样本。每种替换独立评测，只用于解释分类。训练集内回放分数用于定位该次分歧。

原始反事实运行记录位于服务器 `probe-v2/`。`counterfactual.json` 记录执行器反馈，`head-summary.json` 汇总比较，`head-comparison.json` 包含逐帧数值、动作标签、模型分数和双向替换实验。两个分支共用的源权重与原始日志的身份见 `frozen.sha256`。
