# 三 Panda 单任务学习与执行契约 v1

范围：stack_blocks_triarm / franka_panda_triarm。保留 policy_contact_v2 及当前受检执行器。本文定义训练数据准入边界，不宣称专家日志已经是完整行为克隆数据集。XPolicyLab 没有修改。

## 1. 模型输入、隐藏信息与审计
独立入口 scripts/panda_learning.py 的 DecisionSession.observe() 在一个不推进物理的时刻读取：
- head_camera、left_camera、right_camera、third_camera 的可用 RGB，uint8 H×W×3，原始通道值，不缩放/归一化。缺图像即拒绝。新决策文件使用无损 NPZ；旧 HDF5 JPEG 沿用历史 OpenCV 编解码约定，不改变颜色语义。
- joint_state.vector 的24维真实测量状态；control_target.vector 的24维已施加驱动目标单独作为反馈，不能替代测量状态。
- ee_state 的 left/right/arm_2 三个7维测量位姿；不是末端动作。
- 自然语言 instruction，和明确的 goal_xy_m 世界坐标堆叠目标。随机目标没有可见标记，因此目标坐标必须作为任务条件给出。
- 仿真 sim_step、sim_time、physics_dt。
- 公开接触反馈 states、gripper_targets、pending、release_adjustment，以及上次动作 accepted、executed_steps、sim_step、sim_time、safety_abort、reason。

模型输入禁止：task_stages/factory_phase、play_once 内部状态、真实物块位姿/速度、接触几何真值、未来观测、成功轨迹、planned_calls/adaptive_calls、布局初始坐标、layout_id/split/seed、缓存、验证视频或验证报告。目标坐标是任务指令条件，不能混同于真实物块位置。
记录器使用白名单，不透传整个观测或 entire additional_info。
robot资产哈希、布局身份、源码/配置指纹、episode_generation/sequence 属于传输或审计，不能作为学习特征。

## 2. 动作与标签
模型/教师输出 payload，适配器仅补实时会话头，再调用原 parse_packet 和 task.take_action。适配器不调用专家、预设阶段或参考轨迹，不规划抓取顺序，不自动插入纠正动作。

move payload:
- kind: move；action_type: qpos 或 ee；action:24个有限数；holding:显式持物声明。
- 固定顺序 left/arm_0 → right/arm_1 → third/arm_2，每臂8维。
- qpos: panda_joint1…7 的绝对目标角度，弧度，再加归一化夹爪目标[0,1]；0闭合、1打开。它是公共规划器的关节目标，不是瞬时力矩/速度流。
- ee: [x,y,z,qw,qx,qy,qz,g]。位置米、世界坐标、绝对目标，旋转wxyz；沿用 robot.get_*_ee_pose()/对应plan_path 的 RoboTwin参考点及轴变换（不是URDF link原点，也不是另一个TCP）。执行器归一化非零四元数。
- holding 必须列出所有实际HELD物体。arm_i仅配block_i；持物期间夹爪目标须保持当前已施加值；允许请求放置支撑但不自动获得碰撞许可。arm_0支撑table，arm_1支撑block_0，arm_2支撑block_1。

contact payload:
- kind: contact；duration_steps:整数1…300；requests:1…3个相容请求。
- op: begin_close/continue_close、hold/continue_hold、begin_release/continue_release。
- 请求包含arm、object；释放必须明确support。释放一次仅一个物块，同批不能混合不同操作。
- close总预算300步；secure hold总预算200步；release总预算300步；允许分块继续，不能跳过真实夹持、支撑、滑移检查。
- hold是刚抬离支撑后的受控夹持加固请求，不是任意阶段的“暂停”命令。
- 请求结束不等于任务成功。模型必须处理pending、状态转移和拒绝反馈。

会话头：protocol=policy_contact_v2、embodiment=franka_panda_triarm、arm_joint_dims=[7,7,7]、episode_generation、sequence。这些由实时capability补充，不从旧示范复制。
训练标签是“实际提交的payload”；非法或拒绝请求仍保存，但 positive_label=false。训练正样本不能包含拒绝、部分失败执行或审计专用日志。实际成功提交也只表示执行器接受，不能证明动作是最优专家标签。

## 3. 时间与数据配对
物理步长沿用4ms。专家图像通常每15步采样，边界还会额外采样，间隔不恒定；密集命令逐物理步记录。
历史/当前专家HDF5：
- state[t] 是采样时刻t的真实状态（仅schema2；历史schema1保留command proxy语义）。
- action关节字段是下一图像采样时刻的驱动目标。
- action中的EE pose是下一测量位姿，与next_state链接，不能用作EE命令。
- timing/state_time与action_time分别对应两个采样时刻，平均frequency不是逐帧时间真值。
- commands.before 是物理步前实际驱动位置/速度/刚度/阻尼/力限额；after是该步保护检查后的反馈。它并非模型决策序列。

新决策记录：observe → 模型/教师选择payload → step(payload) → post feedback。每条请求保存精确的请求前RGB/测量状态/目标/EE、时间、原始请求、结束时间与执行步数。零步拒绝允许前后时间相同。不能用未来稀疏图像给过去动作配对；原图缺失时不插值伪造。模型推理耗时不推进仿真。
决策是事件驱动，下一次在请求返回后作出。move使用原规划与同步时序，至少约0.2s，可变长度；contact按显式步数执行。不能把测试桥接层30Hz配置理解为所有请求都持续1/30s。

## 4. 专家操作覆盖与真实缺口
| 完成任务所需操作 | 已有专家记录 | 公共接口/责任 | 可直接作为原始policy标签？ |
| --- | --- | --- | --- |
| 打开、接近、对中 | planned_calls/controls/驱动流 | 模型选择move，执行器负责计划/检查 | 否：控制起点图像存在，但缺等价公开请求与控制器上下文 |
| 同步闭合 |接触事件+夹爪驱动流|模型发begin/continue_close；执行器核验并生成闭合曲线|否：不能从HELD事件反推先前意图 |
| 预抬升、同步抬升 |名义目标+减速控制路径|模型选择move；执行器规划同步|否：专家路径时序与策略重规划不等价 |
| 夹持加固 |sync_secure控制与接触证据|模型发hold/continue_hold；执行器确认离地和力限额|否：阶段名不是模型标签 |
| 等待、运输、顶层路标 |planned/adaptive/controls|模型给目标；执行器不替模型选路标或任务阶段|否：不能把专家参考路径藏进适配器 |
| 下放、释放和反馈微调 |local_setdown/feedback_setdown/释放事件|模型负责逼近与begin_release及拒绝后的纠正请求；执行器保留原有预算和接触判据|否：专家自动微调不属于策略端自动替代功能 |
| 撤离、回原位、观察终止 |目标、状态、物理成功证据|模型选择move；执行器提供成功/拒绝反馈|否：不能由适配器按阶段补全 |

所有上述操作在公共协议中都有表达途径；这不等于现有专家HDF5已经包含相同语义的完整标签。
补充记录方式已经实现：使用DecisionSession包裹直接输出公开payload的教师/模型，记录每个真实决策。教师可以在独立训练数据生成侧使用专家知识，但不能把专家脚本、阶段或参考轨迹放进部署适配器。本轮不重写现有专家为另一套公开协议教师，不将测试参考客户端伪装成学习模型。
因此现有专家样本可用于测量状态/驱动目标预测等明确定义的离线监督诊断；完整闭环模仿学习仍缺公开请求语义的成功教师示范和对应输入，不能无损补造历史标签。

## 5. 生命周期和执行边界
初始化需policy配置、eval_mode和policy_contact_v2显式开启；新episode有新generation、sequence从0开始。旧token、pending和权限不能跨重置复用。
DecisionSession必须在已初始化的任务上创建；旧session遇到reset/未观察/物理步变化时拒绝执行，重置后使用全新目录和session。
零步物理拒绝会记录且保留原执行器反馈；请求是否消耗sequence从最新capability读取。解析失败不进入物理执行。部分执行失败由原执行器停止/反馈，不能当作完成动作。停止后不得自动续用旧缓存权限。
终止依据原policy_check_success（物理堆叠成功、无pending、三臂回位）及原步数限制/安全停止，不能由模型自报成功。
共有能力仅为：关节/末端规划、原同步时序、受检闭合/保持/释放、碰撞检查、支撑和滑移检查、预算/反馈。共有能力不含任务阶段机、物体目标推断、自动生成专家路标、隐式释放纠正。
工程模式5mm警告，真实非法接触拒绝/停止；当前查询100ms/轨迹预检15s不变。工程采样检查不是连续无碰撞数学证明。

## 6. 布局、数据划分与复现
固定默认配置stack_blocks_triarm_collect不变。新配置stack_blocks_triarm_learning显式启用bounded_xy。三个物块初始XY和堆叠目标XY各轴±10mm；尺寸50mm、质量50g、四元数(.5,.5,.5,.5)、台面/基座不变。
局部random.Random(layout_seed)只取一次完整布局，不动全局随机状态；几何非法即记录生成失败，不重采。先检查范围、有限值、台面内部、初始物块相互及与目标足迹的至少25mm轴向空隙；这些是场景合法性条件，不能代替运行时碰撞检测。
layout_id按完整几何生成，seed不同但相同布局仍同一ID。配置版本、配置摘要、seed、精确请求坐标、原生实际初始中心保存并交叉核验。坐标身份先进入缓存配置哈希，再进入layout.json、原始帧、HDF属性、两阶段命令和物理证据。
env_cfg/layouts/stack_blocks_triarm_learning_v1.json在原生实验前冻结：旧固定场景和三个旧扰动为development；新11001=train、11002=validation、11003=test。重复运行按layout_id归同一划分，禁止按相邻帧拆分。三例是工程可行性清单，不是统计意义的训练/测试规模。若测试场景用于诊断调参，后续必须标记污染，不能继续作为独立最终测试。
布局生成失败与合法布局专家失败分别计数。所有失败保留pending；修复另开版本/目录。原实验记录不更新。

## 7. 最小调用
工作目录 /root/robotwin-triarm/RoboTwin-src，使用现有 /root/robotwin-runtime-20261024/venv/bin/python。
正式采集并包含外层超时验收（GPU编号在启动前确认空闲）：

    CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
    /root/robotwin-runtime-20261024/venv/bin/python -B tests/run_panda_learning_collection.py \
      --seed 11001 --config stack_blocks_triarm_learning \
      --output /path/to/NEW/data --evidence /path/to/NEW/evidence

该包装器调用真实collect_data入口；不修改安全规则。run.json可能物理/数据通过而acceptance.json实验失败，以后者判断整体验收。timing.json保留超限和拒绝类别。

    /root/robotwin-runtime-20261024/venv/bin/python -B -m scripts.panda_learning /path/to/expert.hdf5
    /root/robotwin-runtime-20261024/venv/bin/python -B -m scripts.panda_learning /path/to/decision-session --require-full

第二个命令仅接受实际决策记录且检查完整教师候选；不会读取专家参考路径补标签。
使用已初始化policy任务：

    session = DecisionSession(task, new_dir, instruction=text,
                              label_source="human_teacher", provenance=source_config_identity)
    obs = session.observe()
    payload = teacher_or_model(obs)
    accepted = session.step(payload)
    # 每轮重新观察；由模型/教师处理反馈。停止后在关闭环境前：
    manifest = session.finish()

决策输出：session.json、decision-NNNNNN.npz、*-request.json、decision-NNNNNN.json、manifest.json。NPZ是该次决策前输入，JSON含请求与反馈，清单绑定SHA256；拒绝不成为正标签。label_source必须如实声明，接口probe不是教师示范。
正式专家输出仍为新root下pending/episodes、两阶段panda-evidence、HDF5、原始帧、视频、布局/指纹清单。

## 8. 接入单个学习模型仍缺
1. 通过公开请求边界采集成功教师示范，覆盖上表全部操作和必要的拒绝后恢复；现有专家驱动日志不能代替。
2. 模型侧视觉/24维状态/目标条件编码、离散kind/op/成员/支撑头与连续动作头及duration预测；只用train统计归一化。
3. 模型专属三Panda打包及解包（XPolicyLab旧通用器未改），确保不引入阶段/参考轨迹。
4. 冻结训练方案后用未调参的完整布局测试闭环表现，报告失败类型及安全中止；不能称本轮接口检查为模型成功。


## 9. 审查补充与记录版本
只读核查的一条真实回放中，269/269 个控制起点都有图像；这不能恢复原始公开策略请求或策略控制器上下文。新决策格式 panda_decisions_v2 记录独立的请求前后 capability，以及有限数值、4 ms 步长的连续时间链。旧 v1 决策包仍可用于审计，但不能认证为完整模仿学习候选。模型可见的 reason 仅包含安全分类码；release_approach_required 另提供原接口已公开且受限的 gap_m。嵌套原始拒绝诊断仅用于审计。采集器逐阶段记录 not_run/running/passed/failed；历史证据缺失不会被改称为已观察到的数据核验失败。
