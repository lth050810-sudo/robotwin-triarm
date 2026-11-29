"""Generate the reproducible tables; human interpretation is added after inspection."""
import json
from audit_results import E, read

KINDS = ('move_qpos', 'move_ee', 'begin_close', 'continue_close', 'hold', 'continue_hold', 'begin_release', 'continue_release')
def yes(x): return '是' if x else '否'
def release(s, arm):
    event = s['first_release_event'][arm]
    if event is None: return '未启动'
    return f"e{event} / {'流程完成' if s['release_ticket_completed'][arm] else '流程未完成'}"
def number(x): return f'{x:.6g}'
def vector(v): return '[' + ', '.join(number(x) for x in v) + ']'
def last_event(s): return (s['events'] or s.get('prefix_events',[]))[-1]

def main():
    verification = read(E/'final-verification.json')
    assert verification['evidence_passed'] and (E/'evidence-collection.complete').exists()
    meta=read(E/'round-status.json')
    regression=read(E/meta['regression_result'])
    assert regression['passed']
    reason_note=('`model_reason()` 保留原有反馈分类条件，仅删除返回字典中的 gap_m。有限且 0.3 mm < gap ≤ 3 mm 仍归为 release_approach_required，其余归为 request_rejected；这是反馈类别定义，物理释放窗口独立为 [-1,+2] mm。'
                 if meta['classification_preserved'] else
                 '本被替代轮曾将所有释放高度错误统一归为 release_approach_required，虽然删除了 gap_m 数值，却额外扩大了类别适用范围。这超出指定修改，后续已恢复原分类并另起完整重测；本轮结果仅保留作诊断。')
    stats = [read(E/'analysis'/f'{model}-{seed}.json') for seed in range(2026112201,2026112205)
             for model in ('R26','R33A','R33B')]
    assert all(s.get('end_state_audit_version')==1 for s in stats), 'Run enrich_results.py first'
    lines = ['# 环境协议校准与三模型公平闭环重测', '',
             f"实验启动日期：{meta['started_date']}。环境代码提交：`{meta['environment_commit']}`。轮次状态：{meta['designation']}。", '',
             ('**本轮已被更正版替代，不作为指定方案正式结论，不能与更正版结果混算。**' if not meta['classification_preserved'] else
              '本轮保留原有反馈类别，只删除数值字段。之前扩大类别范围的整轮记录另行保留，以下统计全部来自本更正版。'), '',
             '本轮是固定模型在同一新版环境中的比较。每个模型、每个布局独立运行一次，失败不以重跑成功替换。模型能力结果与环境回归、证据完整性检验分别报告。', '',
             f"**12 次原定尝试均已记录；完整四布局公平性验收：{'通过' if verification['full_four_layout_fairness_passed'] else '未通过'}。** 具备完整共同前缀和自主接管条件的布局为：{verification['eligible_layouts']}。未走完固定前缀的记录不能当作候选模型自主失败。严格配对检查保持原标准，失败结果未改成通过。", '',
             '## 逐局结果', '',
             '布局简称 2201–2204，对应完整 seed 2026112201–2026112204。首放列给出首次获准的 begin_release 事件和整个释放流程是否完成；FREE 状态及首次出现事件另见 analysis JSON。蓝/红放稳列是满足原判据的最长连续物理步数，至少 100 才通过。', '',
             '| 模型 | 布局 | 已自主接管 | 蓝首放 | 蓝放稳步数 | 红首放 | 红放稳步数 | 绿释放 | 物理堆叠 | 三臂回位 | 完整成功 |',
             '|---|---|---|---|---:|---|---:|---|---|---|---|']
    for s in stats:
        if not s['gate']:
            lines.append(f"| {s['model']} | {str(s['seed'])[-4:]} | 否，前缀失败 | — | — | — | — | — | {yes(s['physical_stack'])} | {yes(s['all_home'])} | 未接管 |")
        else:
            lines.append(f"| {s['model']} | {str(s['seed'])[-4:]} | 是 | {release(s,0)} | {s['blue_stable_steps']} | {release(s,1)} | {s['red_stable_steps']} | {release(s,2)} | {yes(s['physical_stack'])} | {yes(s['all_home'])} | {yes(s['complete'])} |")
    lines += ['', '## 可比布局汇总', '', '分母仅包含三模型均通过原严格前缀/接管配对检查的布局。最后一列另记包含前缀在内的四次完整流程尝试，不能将其当作自主模型能力分数。', '',
              '| 模型 | 蓝放稳 ≥100 | 红放稳 ≥100 | 绿释放流程完成 | 物理堆叠 | 三臂回位 | 自主完整成功 | 四次整流程成功 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model in ('R26','R33A','R33B'):
        all_group=[s for s in stats if s['model']==model]
        group=[s for s in all_group if s['seed'] in verification['eligible_layouts']]
        values=[sum(s[k] for s in group) for k in ('blue_stable','red_stable')]
        values += [sum(s['release_ticket_completed'][2] for s in group)]
        values += [sum(bool(s[k]) for s in group) for k in ('physical_stack','all_home','complete')]
        lines.append('| '+model+' | '+' | '.join(f'{v}/{len(group)}' if group else '—' for v in values)+f" | {sum(s['complete'] for s in all_group)}/4 |")
    lines += ['', '## 固定前缀未完成的布局', '',
              '这些记录在 index 33 之前终止，指定候选权重尚未接管。保留原有 33 次前缀要求及失败判定；没有修改闭合几何、增加重试、改前缀或降低验收标准。', '',
              '| 模型 / 布局 | 首次前缀拒绝 | 原始原因 | 已记录请求数 |', '|---|---|---|---:|']
    for s in stats:
        if not s['gate']:
            e=s['prefix_events'][0]
            lines.append(f"| {s['model']} / {str(s['seed'])[-4:]} | e{e['event']} | {e['reason']} | {s['requests']} |")
    lines += ['', '## 终止位置与真实几何', '',
              '以下为最后一个已记录事件开始前的真实物理测量，明确区分固定前缀和自主阶段，仅供离线审计，未输入模型。最后一次请求反馈与整局终止原因分列，不能把二者混为一谈。三项数值顺序为蓝、红、绿。间隙是相对指定目标支撑面的竖直投影；当水平距离很大时，负竖直间隙不代表实际物体相交。预检拒绝且执行 0 步，也不等于仿真已经发生穿透。', '',
              '| 模型 / 布局 | 阶段 | 最后事件 / 动作 | 执行步数 | 最后请求反馈 | 整局终止原因 | 竖直间隙 mm | 水平偏差 mm |',
              '|---|---|---|---:|---|---|---|---|']
    for s in stats:
        e=last_event(s);g=e['geometry']
        reason=str(e['reason'] or ('已接受' if e['accepted'] else '未提交')).strip().splitlines()[-1]
        terminal_reason=str(s['error'] or ('完整成功' if s['complete'] else '记录终止')).strip().splitlines()[-1]
        phase='自主策略' if s['gate'] else '固定 R8 前缀'
        lines.append(f"| {s['model']} / {str(s['seed'])[-4:]} | {phase} | e{e['event']} / {KINDS[e['kind']]} | {e['executed_steps']} | {reason.replace('|','/')} | {terminal_reason.replace('|','/')} | {vector(g['gaps_mm']) if g else '未记录'} | {vector(g['errors_xy_mm']) if g else '未记录'} |")
    lines += ['', '实际执行后停止的场景还需检查终态，不能用动作开始前的姿态代替停止时姿态。以下列出同一事件结束时的实测值。解码失败未提交动作、零步拒绝没有推进物理状态。原始逐步轨迹和持物相对位移/旋转样本均保留。', '',
              '| 模型 / 布局 | 最后事件 | 阶段 | 结束物理步 | 结束间隙 mm | 结束水平偏差 mm |',
              '|---|---|---|---:|---|---|']
    for s in stats:
        e=last_event(s);g=e['end_geometry']
        stage=e['stop_stage'] or ('零步拒绝' if not e['executed_steps'] else '动作结束')
        lines.append(f"| {s['model']} / {str(s['seed'])[-4:]} | e{e['event']} | {stage} | {e['end_step']} | {vector(g['gaps_mm'])} | {vector(g['errors_xy_mm'])} |")
    lines += ['', '## 修改及测试影响', '',
              '- 策略竖直释放窗口改为 `[-0.001,+0.002] m`。拒绝释放后不再自动创建 ReleaseBudget，后续普通 EE/qpos move 可继续纠偏；显式旧预算辅助类及其历史测试保留。',
              '- `support_speed_m_s` 改为 0.2 m/s，同时修改 Panda profile 加载器的独立上限，否则配置会在初始化时被拒绝。其他接触、力、穿透、滑移限制保持原值。',
              '- '+reason_note+' 原始数值只留在环境审计回执。',
              '- `FactorySpec.z_tolerance_m` 原值 6.25 mm 与 XY/最终物理判据共用，未全局改成 2 mm。原 release_geometry 已能容纳正立方块的 2 mm 高度；真正放行同时要求新增 2 mm 竖直窗口与原 XY/下层身份检查通过。真实几何回归覆盖三个方块、错误 XY、错误下层支撑。',
              '- 保持 `policy_check_success()`、连续稳定 ≥100 步、任务和 factory_criteria/factory_contact 文件不变。未修改 XPolicyLab，未增加策略规则或真值输入，未使用刀叉任务。', '',
              f"修改前核心回归 1112/1112；新增测试先在旧代码下复现失败。首次修改后保留了一个旧 101 mm/s 拒绝断言的失败记录，随后明确调整该期望。本轮最终 {regression['run']}/{regression['run']}，通过且无跳过；既有刀叉模块按本任务约束排除。没有删除测试。", '',
              '| 原测试位置 | 原期望 | 本轮调整 |', '|---|---|---|',
              '| test_panda_learning_review.py | 反馈包含具体 gap_m | 明确断言仅有语义 code |',
              '| test_triarm_contact_controller.py | profile 速度上限 0.1 | 上限 0.2，其他字段限制不变 |',
              '| test_stack_policy_support_evidence.py | 0.101 m/s 近接触移动拒绝 | 拒绝边界改为 0.200001；新增 0.101/0.106/0.2 可接近但不获得接触权限 |', '',
              '协议校准测试覆盖：竖直窗内放行；窗外/非有限/错误关系拒绝；拒绝后不锁普通移动；反馈去数值；profile 边界；原 release_geometry 与 2 mm 的组合约束。更正版另加原反馈分类边界测试，先复现六个类别偏差再修复。更正版首次完整回归漏设 PYTHONUTF8=1 导致原有中文代码生成用例编码失败，补回原运行环境设置后完整复测通过；相关失败日志保留。测试原始日志及中间失败保存在本目录。', '',
              '## 公平性与证据完整性', '',
              '- R26 使用清洗后的原 RGB 基线与其历史 R8 选择器、冻结扩散条件；R33A 合并权重与 0d11b8d 一致；R33B 使用 1cf4741 的 group2 全量模型，未接入 R33B2 速度头。哈希证据见 checkpoint-git-provenance.json。',
              '- 相同环境快照、共同 R8 前 33 次请求、自主接管 index 33、推理 seed 42、256 请求预算、5 次连续零步拒绝上限。12 局串行独立进程运行。',
              '- 逐局严格读取完整物理 JSON，验证首末步、逐步连续性、请求/回执/预测覆盖及源码未变。逐布局精确比较三模型前缀 payload、执行步数、公开观测和接管物理状态；R33A/B 初始三帧 XYZ 输入相同。',
              f"- 12 局证据完整性校验通过，冻结输入 {verification['frozen_files']} 个文件。4 组严格配对中 {len(verification['eligible_layouts'])} 组通过；完整四布局公平性 {'通过' if verification['full_four_layout_fairness_passed'] else '未通过'}，具体失败保持在 final-verification.json。部分前缀一致只作诊断，不能代替完整接管检查。", '',
              '## 审查和适用范围', '',
              '独立只读审查发现并修正了 FREE 与释放流程完成混淆、截断轨迹与配对核验不足两个报告问题；历史释放证据回归 2/2、畸形轨迹回归 5/5。补充冻结传感器及 upstream 依赖。审查和处理全文见 REVIEW.md。', '',
              '已知边界：由真实世界坐标计算出的理论 +2 mm/−1 mm 可因浮点舍入落在比较边界外。本轮冻结后未再改环境；保留为后续实际坐标端点测试和极小数值容差修复项。这不是原先 0.3 mm 门槛或 ReleaseBudget 锁死。', '',
              '本轮每个布局每模型仅一次，且四个布局此前已用于诊断；结果不构成新布局泛化率或统计显著性结论。R26 与几何模型的传感器能力不同，这是指定基线的差异；环境、前缀和裁判一致。', '',
              '## 逐局分数索引', '',
              '以下 JSON 包含所有自主决策的动作类别分数、成员分数、支撑分数、选中动作、接受/拒绝、执行步数、动作前后真实间隙和 XY。前缀失败另列 prefix_events，候选模型分数记为不适用，因为实际执行的是冻结 R8 请求。分数是模型输出/logit，不是经过统一校准的概率；模型之间不能直接比较分数绝对大小。动作分数顺序为 move_qpos、move_ee、begin_close、continue_close、hold、continue_hold、begin_release、continue_release。', '']
    for s in stats:
        name=f"{s['model']}-{s['seed']}"
        lines.append(f'- [{name}](analysis/{name}.json)')
    (E/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Generated REPORT.md for 12 verified runs')

if __name__=='__main__': main()
