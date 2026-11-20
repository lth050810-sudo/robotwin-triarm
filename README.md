# 三臂 Panda 操作基准

这里保存团队开发的三臂任务、专家采集、公开动作接口、训练与闭环评测代码。仿真环境以外部依赖形式使用。

| 内容 | 入口 |
| --- | --- |
| 三臂堆叠任务与专家 | [任务入口](envs/stack_blocks_triarm.py) · [任务实现](envs/task_support/stack_blocks_triarm/) |
| 三臂控制与配置 | [控制模块](envs/robot/) · [三台 Panda 配置](env_cfg/robot_profiles/tri_panda.yml) |
| 教师示范与验证 | [教师客户端](tests/panda_scripted_teacher.py) · [测试](tests/) |
| 学习与评测 | [11 月 20 日实验](experiments/panda-learn-20261120-R1/) · [联合策略](experiments/panda-learn-20261120-R1/candidate/src/policy/robofactory_dp_panda/) |

## 对接仿真环境

在外部 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) 检出对照版本 `266f3aadf505a4f7fe9af0faa41a20f5f47cd123`。在该工作树中用 `git apply /绝对路径/patches/robotwin-triarm.patch` 应用公共接口的更改，然后把本仓库顶层的 envs、envs_gen、env_cfg、scripts、tests、description、code_gen 等团队目录按相对路径合入。这个版本是经过补丁应用核验的对照版本。

实验子目录保留团队的训练入口、配置、工具以及相对主 Bench 有差异的团队源文件。恢复某个实验的 src 时先准备上述 Bench，再将该实验 src 下的文件覆盖到相同位置。实验脚本中的服务器路径按实际运行环境配置。仿真资源、示范、权重及第三方运行库需要另外准备。联合策略使用的外部 RoboFactory 版本及适配说明见策略目录的 UPSTREAM.md。发布验证覆盖文件和补丁，无跨机器训练或仿真运行结果。
