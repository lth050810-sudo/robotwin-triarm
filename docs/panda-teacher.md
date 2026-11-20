# 三 Panda 公开请求教师示范

此入口仅生成 scripted_teacher 示范，不训练模型。成功以 result.json 的 passed 为准；manifest 的 full_task_bc_candidate 或单次请求 accepted 均不足以证明综合验收通过。

## 边界
教师模块 tests/panda_scripted_teacher.py 使用匹配布局的已验证专家轨迹生成候选目标，并根据公开反馈选择闭合、夹持加固、释放、逼近和稳定请求。参考目标只有此次实际执行后才成为新示范标签；不修改旧 HDF5、不补造历史请求。
教师阶段、布局身份、参考轨迹与文件摘要仅用于教师侧及 provenance。共同的 scripts/panda_learning.py、policy_contact_v2 协议和生产执行器不包含教师任务阶段，也不自动补做释放修正。
初始化后立即创建 DecisionSession；每次 observe→教师选择payload→记录边界内step→公开反馈。初始化后越过记录边界调用物理步被拒绝，专家动作方法被禁止。环境已完成成功判定时停止提交多余请求；稳定观察时间必须来自已经记录的动作执行区间，没有隐藏的等候物理步。

## 数据
每条决策的NPZ保存真实请求前图像、24维测量状态、独立驱动目标、末端测量反馈。JSON保存允许的目标条件/公开反馈、实际payload、完整请求、前后时间/步数、会话身份/sequence和结果。拒绝与部分失败保留作审计，不作正标签。
模型只能读取原观测白名单，不能把整个session.json、binding.json、teacher-audit.json或physical_trace喂给模型。后者包含特权信息，专用于追溯与验收。原始关节驱动目标、末端测量反馈和本次策略请求不可混用。

## 场景与参考
env_cfg/layouts/stack_blocks_triarm_teacher_v1.json 冻结顺序：固定0，开发扰动20261114、20261115、20261116。四者全部来自原development清单；test11003禁止用于本轮调试。显式development_manifest模式只接受development条目，其他默认布局解析行为保持不变。
每条参考绑定物理轨迹、命令日志、结果及phase-manifest摘要。机器人/配置/资产由真实命令日志核验；随机布局由原始timing布局见证核验，固定目标由已归档源码常量核验；初始实际物块坐标也交叉检查。2微米初始坐标数值容差仅用于float32/初始化微小沉降的身份检查，不是碰撞间距阈值。
教师先明确执行参考中声明的抬高终点，再开始水平运输；准备下放终点也有独立请求。边界来自执行前冻结的原参考控制事件，不根据本次结果挑选。质量检查保留原2mm水平高度变化/上升反转、80ms内部停顿、5mm/s路标最低速度及1.5s名义下放限值。

## 验收
全程步数连续、真实决策校验require_full、状态相符的完整接触采样、物理堆叠/稳定观察、无pending和三臂回位、运动质量、源码身份均须通过。稳定持物样本必须有滑移/转角；刚从CLOSING转成HELD的单帧按原采样语义处理，不能将后续缺失当作零滑移。接触必须保留三个槽位和两个夹指证据。
当前查询100ms、预检15s不变；独立离线检查核验两个预算及覆盖率。释放几何条件引起的可恢复拒绝单独计数，不等同于碰撞拒绝。

## 单场景命令
在服务器执行，先确认GPU空闲：

```bash
cd /root/robotwin-triarm/RoboTwin-src
RUN=$(mktemp -d /mnt/yy2607004_hs/robotwin-triarm/teacher-run-XXXXXX)
CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
/root/robotwin-runtime-20261024/venv/bin/python -B tests/run_panda_teacher.py \
  --seed 0 --config stack_blocks_triarm_teacher --output "$RUN/demo"
/root/robotwin-runtime-20261024/venv/bin/python -B -m scripts.panda_learning \
  "$RUN/demo/decisions" --require-full
```

同时检查 `$RUN/demo/result.json` 的 passed。退出码非零或缺少结果不得认为通过。新输出目录必须不存在，不可覆盖旧示范。
主要输出：binding.json、decisions/、teacher-audit.json、physical_trace.json.gz、contact-events.json、terminal.json、timing.json、progress.jsonl、result.json。失败也保留原目录；修复后使用新版本和新目录。

四个开发场景只能支持单任务小样本接口/模仿学习可行性实验，不能用于声称统计稳定性或泛化。模型侧仍需视觉/状态编码、连续动作与离散接触操作/持续时间预测、三Panda模型专属打包、只从训练示范计算归一化及独立未调参布局评测。实际是否已获得四条合格示范，以对应实验最终报告和结果为准。
