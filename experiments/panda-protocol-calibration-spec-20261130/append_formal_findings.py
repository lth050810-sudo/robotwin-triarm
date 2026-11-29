"""Append inspected formal-round findings; never change scores or verdicts."""
import json
from pathlib import Path
from audit_results import E, read


def main():
    meta = read(E / 'round-status.json')
    assert meta['classification_preserved']
    verification = read(E / 'final-verification.json')
    assert verification['evidence_passed']
    report = E / 'REPORT.md'
    marker = '## 关键案例的解释'
    assert marker not in report.read_text(encoding='utf-8')
    paragraphs = [
        '', marker, '',
        '2201：R33A 与 R33B 均在 e38 获准释放蓝块，完成释放流程并达到连续放稳 100 步；R33B 的实测起始间隙为 1.080553 mm。因此原先约 1.081 mm 的释放卡点已解除。两者随后均停留在红块阶段，耗尽 256 次请求预算，未完成红/绿释放。R26 的 e37 释放被拒后，e38、e39 普通移动均执行，说明没有被自动 ReleaseBudget 锁住；e40 是未执行的支撑穿透预检拒绝，不能描述为已经发生物理穿透。', '',
        '2202：三模型均未越过红块释放进入绿块阶段。R26 e51 获准蓝块释放，但仅有 30 步连续稳定；e52 预测选择三臂释放而只声明蓝块支撑，动作未通过解码。R33A e62 红块高度差为 -0.045065 mm，已在释放竖直窗内，但 XY 偏差为 55.962667 mm，仍需拒绝；拒绝之后普通移动继续执行。e72 的夹爪目标越界、e73/74 的持物身份不匹配，以及 e75/76 的 71.871753 mm 高度差，累计触发原有连续五次零步拒绝上限。R33B e70 实际执行 119 步后，持物旋转达到 0.050336387 rad，超过未修改的 0.05 rad 上限，触发停止；平移滑移仅 0.193706 mm，触发项是旋转。停止时红块间隙为 19.083109 mm、XY 偏差 33.746698 mm。', '',
        '这些结果支持“原先蓝块释放门槛确实造成卡点，校准后可以越过”，但不支持“纯 3D 几何已经实现完整堆叠”，也不足以证明 R33B 比 R33A 更优。剩余失败包含位置控制、动作成员/支撑预测、夹爪范围和持物旋转；本轮没有继续改模型、增加规则或放松这些限制。', '',
        '## 前缀失败的只读定位', '',
        '2201/2202 只改变堆叠目标，三个木块仍在名义抓取起点；2203/2204 还改变木块初始位置。相同冻结 R8 绝对动作前缀仍移向名义抓取点，导致 e15 夹爪闭合几何不居中。三模型在每个失败布局都执行同样的 20 个前缀请求，在 index 33 自主接管之前终止。候选模型分数不适用于这些前缀失败。', '',
        '用本正式轮实测关节位置、原 URDF 和夹指三角面离线重算，并将正运动学末端位置与记录观测比较，最大误差小于 0.30 微米。原 closing_curve.py 字节未变；原纯数学闭合函数在相同记录时刻返回同样拒绝。联合 begin_close 实际首先检查 arm_0 并在那里退出，arm_1/2 列是离线反事实检查，不是执行过的夹爪闭合。', '',
        '| 布局 | arm_0 两侧接触位置差 mm | arm_1 mm | arm_2 mm | 原上限 mm |',
        '|---|---:|---:|---:|---:|',
    ]
    for seed in range(2026112201, 2026112205):
        d = read(E / 'prefix-diagnostics' / f'R26-{seed}.json')
        values = [a['contact_spread_m'] * 1000 for a in d['arms']]
        paragraphs.append(f"| {str(seed)[-4:]} | " + ' | '.join(f'{v:.6f}' for v in values) + ' | 1.0 |')
    paragraphs += ['', '原始布局和哈希见 prefix-failure-context.json，逐臂计算见 prefix-diagnostics/。这是本轮新记录的诊断，未复用被替代轮的轨迹。', '',
                   '## 关键失败与释放事件分数', '',
                   '下表分数均为未统一校准的模型输出。动作分数依次为 move_qpos、move_ee、begin_close、continue_close、hold、continue_hold、begin_release、continue_release；成员分数为原 8 类输出，支撑分数按蓝/红/绿顺序。具体选中成员、支撑、执行前后几何和所有其他事件见对应 analysis JSON。', '',
                   '| 模型/布局/事件 | 动作分数（8 项） | 成员分数（8 项） | 支撑分数（3 项） |',
                   '|---|---|---|---|']
    selected = [('R26', 2026112201, 40), ('R33A', 2026112201, 38), ('R33A', 2026112201, 255),
                ('R33B', 2026112201, 38), ('R33B', 2026112201, 255), ('R26', 2026112202, 52),
                ('R33A', 2026112202, 62), ('R33A', 2026112202, 72), ('R33A', 2026112202, 76),
                ('R33B', 2026112202, 70)]
    for model, seed, index in selected:
        s = read(E / 'analysis' / f'{model}-{seed}.json')
        event = next(e for e in s['events'] if e['event'] == index)
        values = ['[' + ', '.join(f'{v:.4f}' for v in event[key]) + ']'
                  for key in ('action_scores', 'member_scores', 'support_scores')]
        paragraphs.append(f'| {model}/{str(seed)[-4:]}/e{index} | ' + ' | '.join(values) + ' |')
    paragraphs += ['', '## 下一步边界', '',
                   '先单独确认 2203/2204 的共同接管准备方案，并在评测前冻结、验证其可完成性，再对三模型一视同仁重测；不能把本次未接管的记录改成自主能力分数。随后依据现有记录评估红块控制与成员/支撑预测问题。本轮不自动改前缀、不加策略在线规则、不向模型提供 GT 位姿，也不继续放宽几何或安全标准。', '',
                   '曾有一轮错误扩大了 release_approach_required 的分类范围。审查发现后已恢复原分类，仅删除数值字段，并重新运行全部 12 次尝试。本报告只使用恢复分类后的记录；旧轮全部保留在 [被替代轮证据](https://github.com/lth050810-sudo/robotwin-triarm/tree/calibration/protocol-20261129/experiments/panda-protocol-calibration-20261129)，不得混算。', '']
    with report.open('a', encoding='utf-8') as stream:
        stream.write('\n'.join(paragraphs))
    print('Appended inspected formal findings and original score vectors.')


if __name__ == '__main__':
    main()
