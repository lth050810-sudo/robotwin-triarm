from pathlib import Path
import json
import hashlib
from score import score, main, state_key, read, J, B

main()
c=read(J/'comparison.json')
ref=J/'probe-16';original=J/'16-R8/retest'
extra=dict(tested=False)
res=read(ref/'result.json');assert not res['error'] and res['source_unchanged'] and res['timing']['passed'] and res['validation']['passed']
if (J/'probe-event.json').exists():
    ev=read(J/'probe-event.json');i=ev['event'];file=f'decisions/decision-{i:06}.json'
    r=read(ref/file);before=r['observation_step'];assert before==read(original/file)['observation_step']
    phys=state_key(ref,before);assert phys and phys==state_key(original,before)
    res=read(ref/'result.json');assert not res['error'] and res['source_unchanged'] and res['timing']['passed'] and res['validation']['passed']
    assert r['payload']['requests']==[dict(arm='arm_0',object='block_0',support='table',op='begin_release')]
    extra=dict(**ev,tested=True,same_state=phys,action=r['payload'],accepted=r['returned_accepted'],steps=r['end_step']-before,reason=r['feedback'].get('reason'),pending_after=r['feedback']['policy_contact']['pending'])
(J/'opportunity-result.json').write_text(json.dumps(extra,indent=2))
s=['# 蓝块首次进区后的同起点比较','','每布局每版本独立启动一次。四轮共用与 R8 原轨迹一致的前缀。完整核验见 comparison.json 和各轮的 input-gate.json、switch.json。','','|布局 / 版本|接管事件|区域内最小持物间隙 mm|到达释放几何区间|首次释放获准|蓝块稳定|首次无效动作|终止事件|','|---|---:|---:|---|---|---|---|---:|']
for layout,data in c.items():
    for model in ('R8','R10'):
        v=data[model];t=v['first_invalid']
        s.append(f"|{layout} / {model}|{data['gate']['event']}|{v['min_held_gap_in_zone_mm']:.3f}|{v['geometry_step'] is not None}|{v['begin']}|{v['stable']}|{str(t['i'])+' '+t['action']+' '+str(t['detail'] or t['reason']) if t else '无'}|{v['decision_count']-1}|")
s+=['','目标区指水平半径 25 mm。最小间隙按实际物理步计算；负值表示相对理想台面轻微压入。稳定为成功开始释放且自由蓝块在区内满足速度、高度门槛至少 100 步。原 256 请求预算与连续五次零步上限从整轮开始计数。','','## 2026111716 的释放机会','',str(extra),'','## 复现资料','','运行方法见 README.md。weights.before 和 weights.after 给出三个权重文件的起止校验和。首次启动的资源路径错误已修正。2026111716 直接重跑在 event 29 的末端规划后与历史图像分歧；有效对照实际执行相同的归档请求，前缀复用了本次 R8 产生的关节路径，接管时要求新两组现场输入、物理状态与历史一致。相对历史归档的实测差值见 comparison.json 的 gate。']
s+=['','## 接管后首次方向反转与首次无效提交','']
for layout,group in c.items():
    for name in ('R8','R10'):
        v=group[name]
        wrong=next((t for t in v['tail'] if t['accepted'] and t['after']['gap_mm']>t['before']['gap_mm']+.5 and t['after']['xy_mm']>t['before']['xy_mm']+.5),None)
        if wrong:
            s.append(f"{layout} {name} 首次出现间隙和水平误差同时增大超过 0.5 mm 的已执行移动为 event {wrong['i']}。")
        if v['first_invalid']:
            t=v['first_invalid'];s.append(f"{layout} {name} 首次无效请求为 event {t['i']} {t['action']}，动作前间隙 {t['before']['gap_mm']:.2f} mm，水平偏差 {t['before']['xy_mm']:.2f} mm。")
        s.append('')
d=c['16']['gate']
s.append(f"2026111716 新两支在接管点的物理状态、公开观测、执行历史和采样状态完全一致。相对历史档案，蓝块中心三维差 {d['blue_position_delta_from_archive_mm']:.6f} mm，公开观测完全一致为 {d['archive_public_exact']}。")
(J/'REPORT.md').write_text('\n'.join(s)+'\n')
