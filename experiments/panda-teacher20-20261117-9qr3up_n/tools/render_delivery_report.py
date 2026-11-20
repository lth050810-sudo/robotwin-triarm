"""Render the delivery report only from a completed strict twenty-episode export."""
from pathlib import Path
import argparse,hashlib,json

def read(p):return json.loads(Path(p).read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();j=Path(a.job)
    r=read(j/'evidence/final-results.json')
    assert r['passed'] is True and r['complete_episodes']==20 and r['new_complete_episodes']==16
    manifest=Path(r['manifest'])
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==r['manifest_sha256']
    rows=r['episodes'];timings=[read(Path(x['path'])/'timing.json') for x in rows]
    assert all(t['current_budget_s']==.1 and t['preflight_budget_s']==15. for t in timings)
    current=sum(t['current_returns']['calls'] for t in timings)
    outer=max(t['current_returns']['max_outer_elapsed_s'] for t in timings)
    preflight=max(t['statistics']['preflight']['max_wall_s'] for t in timings)
    lines=[
      '# 三臂堆叠：20 条完整教师示范交付报告',
      '',
      f"已保留原4条示范，并完成原定16个开发布局，共 **20条**。合计 **{r['requests']}次公开请求、{r['positive_labels']}个正标签、{r['rejected_requests']}条非正标签记录**。原定布局未替换，失败尝试保留。",
      '',
      '**本轮只完成教师数据扩充与严格导出，没有训练模型，也没有进行保留测试集评测。**',
      '',
      '## 数据入口与用途',
      '',
      f'- 服务器工作目录：`{j}`',
      f'- 训练适配数据：`{manifest}`',
      f"- manifest SHA256：`{r['manifest_sha256']}`",
      f'- 机器可读验收结果：`{j}/evidence/final-results.json`',
      '- 数据格式为现有 RoboFactory DP 三臂适配层的 `panda_dp_events_v1`；全部属于开发训练数据，split 为 train。',
      '- 每次请求保存四路相机、state、control_target、ee，以及公开任务目标、接触反馈和上次执行结果。',
      '- 正标签绑定实际发出的公开动作；拒绝记录保留上下文，但正标签掩码为 false，动作监督字段置零。',
      '- 几何真值、参考轨迹、阶段标签与教师内部计算只在私有审计中保留，不进入模型观测白名单。',
      '',
      '## 逐条验收',
      '',
      '| 布局 seed | 接受版本 | 公开请求 | 正标签 | 非正标签 | 教师源 |',
      '|---|---|---:|---:|---:|---|',
    ]
    for x in rows:
        lines.append(f"| {x['seed']} | {Path(x['path']).name} | {x['requests']} | {x['positive_labels']} | {x['rejected_requests']} | {x['teacher_version']} |")
    lines += [
      '',
      '20条均通过：物理三层堆叠、三臂回位、无未完成接触、无安全中止、既有运动质量、require_full 决策核验、请求步数与物理步数一致。新16条各有匹配布局/机器人/配置的完整专家参考。',
      '',
      '参考生成方式：第一个新增布局的先导链包含专家规划、回放和HDF5验证；其后使用原生完整专家规划执行及物理/运动核验作为参考，明确为 planning_only，不宣称这些参考额外生成了HDF5。最终20条训练示范均是独立的完整公开接口教师执行。',
      '',
      f'20条合计 {current:,} 次实时碰撞查询；最大外层耗时 {outer*1000:.3f} ms，轨迹预检最大耗时 {preflight:.3f} s。各条碰撞拒绝、内部查询超时、外层超限均为0。预算仍为100 ms/15 s。',
      '',
      '## 教师适配修复及其边界',
      '',
      '| 原定布局 | 采纳修复 | 作用与边界 |',
      '|---|---|---|',
      '| 2026111710 | 原教师75帧采样；仅最后顶层下放改为当前几何对应的局部IK关节目标 | 保留此前126次请求；避免将参考抓取变换直接套到当前物块。纯IK只计算目标，实际通过原公开qpos执行器执行。 |',
      '| 2026111711 | teacher-v4：三次末段名义下放按当前几何算目标，近距离释放逼近使用0.25mm步长 | 仅教师客户端改变；原释放范围、碰撞规则与执行器保持不变。此版本在布局10曾失败，不能当作普适解决方案。 |',
      '| 2026111713 | 仅合并一次顶层运输内部采样点 | 移除10425模板，保留10325与10525，避免独立qpos请求在运输中点反复减速；运动判分没有修改。 |',
      '| 2026111714 | 两个既有末段底层目标改为当前剩余位移的1/2、随后全部 | 每段重新读取实际状态；先限制完整剩余XY≤5mm、Z≤20mm，再取比例。没有增加等待或请求，原释放预算不变。 |',
      '| 2026111716 | 仅合并一次顶层运输内部采样点 | 移除10791模板，保留10691与10891，消除75%运输检查点附近的额外分段停启；原验收门槛保持不变。 |',
      '',
      '局部IK版本只更换当前机械臂7个关节目标；其余臂和夹爪仍遵循原教师/公开接触状态。201点FK检查针对公开执行器实际使用的关节直线路径，另有完整物理验收；不能将离散FK检查单独理解为连续动力学保证。',
      '',
      '布局14的真实记录中，第一段请求目标下降7.429mm；执行后第二段根据实际状态重新计算出还需下降8.869mm。这也说明第二段不能直接复用理想的一半剩余位移。两段均已通过独立物理帧/URDF FK绑定检查。',
      '',
      '以上均为显式登记、按布局限定的教师版本，用于这批固定开发数据。它们使用特权几何生成专家标签；不代表教师已能稳定覆盖任意新布局，更不代表学习模型成功。生产代码、公共协议、执行器、原生验收与XPolicyLab未改动。',
      '',
      '## 失败尝试保留情况',
      '',
      '| 尝试 | 失败原因/证据结论 |',
      '|---|---|',
      '| 02-v1 reference | 原生全局锁拒绝；未绕过锁。 |',
      '| 10-v2 / v3 | 预抬升阶段碰撞拒绝；重放复现相同请求与物理帧。近接触不等于公开规则要求的实际接触。 |',
      '| 10-v4 / v5 | 参考关节目标在当前抓取状态下预测支撑穿透，分别发生于底层/顶层下放；预检零步拒绝。 |',
      '| 10-v6 | 全局EE规划虽目标位移很小，轨迹中途出现约23.8mm上抬；后续支撑接近速度触发拒绝。不是查询超时。 |',
      '| 11-v2 | 释放逼近的保守跟踪检查未满足；未放松检查。 |',
      '| 13-v2 | 完成物理堆叠但运输中点速度低于既有门槛，因此未计入合格示范。 |',
      '| 14-v2 | 原目标结合实际抓取变换预测约1.296mm支撑穿透，预检零步拒绝。 |',
      '| 16-v2 | 完成堆叠与回位，但75%运输检查点最低前进速度0.000428m/s低于0.005m/s门槛，整条未计入。 |',
      '',
      '先导参考包装器曾把原生返回的report字典误判失败；修正解释后单独复核原生完整证据，失败原件保留。审查脚本首版对原生setup添加的相机type字段断言过严，另存v2仅归一这一派生字段；首次失败证据同样保留。',
      '',
      '## 核验与文件对应',
      '',
      '- `tools/collect_batch.py`、`run_plan_reference.py`：原定布局的参考生成与公开教师采集，逐进程记录退出结果。',
      '- `tools/process_evidence.py`、`reference_chain.py`：命令、退出码、超时及参考来源绑定。',
      '- `tools/source_variants.py` 与 `evidence/source-*.json`：只接受显式登记的源、配置、布局、脚本和版本。',
      '- `tools/geometry_audit.py`、`local_top_audit.py`、`local_base_audit.py`：将私有计算绑定到请求前物理状态，独立URDF FK验证，核对公开动作和观测白名单。',
      '- `tools/dataset_audit.py`、`admission.py`、`finalize_dataset.py`：物理证据封存、原4+原16精确成员集合、20个不同布局、逐条观测及标签导出比对。',
      '- `teacher-v4/`、`teacher-coalesce-v1/`、`teacher-coalesce-v2/`、`teacher-local-top-v1/`、`teacher-local-base-v1/`：独立冻结的教师源；各自source-freeze记录完整文件哈希。',
      '- `evidence/teacher-seals/`：每条示范9类核心证据哈希及完整物理核验。原始图像、请求及物理轨迹留在服务器。',
      '',
      '相关最终测试日志：teacher-v4 47项；coalesce-v1与v2各36项（v1另有后续3项针对性检查）；local-top 42项；local-base 42项；采集/审计辅助检查44项。各套件有重叠，不将数量相加宣称独立测试总数。',
      '',
      '审查中补齐并验证了目标绑定、独立几何重算、真实关节状态绑定和原布局哈希锚定等缺口；RED失败证据与GREEN通过日志保留。最后完整导出由未修改的既有exporter执行，并逐记录比对7类数组、7类公开元数据、动作编码、顺序和负标签掩码。',
      '',
      '导出前捕获控制文件、源码冻结记录、数据seal与参考seal哈希；导出后再次复核全部来源和原生决策文件哈希，防止源与导出文件同步漂移。隔离实验确认：给真实NPZ追加尾字节，即使所有数组仍相同，也会被原始manifest哈希拒绝；原始文件未改动。',
      '',
      '## 下一步',
      '',
      '使用这份固定20条manifest继续现有三臂策略适配的训练与开发场景闭环评估，分别记录数据读取、训练损失、动作预测和真实任务成功率。不要把本次教师成功率当作模型成功率；正式bench仍需独立未见布局、固定评测协议及多次运行统计。',
      '',
    ]
    out=j/'FINAL-REPORT.md'
    with out.open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(json.dumps(dict(report=str(out),requests=r['requests'],positive_labels=r['positive_labels'],current_queries=current,max_outer_ms=outer*1000,max_preflight_s=preflight)),flush=True)

if __name__=='__main__':main()
