"""Compare recorded pickup startup, without replaying or driving actors."""
import argparse,gzip,json,itertools
from pathlib import Path
import numpy as np

def examine(attempt):
    decisions=[json.loads(p.read_text()) for p in sorted((attempt/'decisions').glob('decision-*.json')) if not p.name.endswith('-request.json')]
    lift=next(r for r in decisions if r['payload'].get('kind')=='move' and len(r['payload'].get('holding',[]))==3)
    start,end=lift['observation_step'],lift['end_step']
    trace=json.load(gzip.open(attempt/'physical_trace.json.gz','rt'));rows={r['step']:r for r in trace}
    corner=np.array(list(itertools.product([-.025,.025],repeat=3)))
    result={'request_index':lift['index'],'start':start,'end':end,'accepted':lift['positive_label'],'arms':[]}
    for arm in range(3):
        first=rows[start];stop=rows[min(start+10,end)];a=np.array(first['poses'][arm]);b=np.array(stop['poses'][arm])
        initial=np.array(first['samples'][arm]['anchor_matrix']);last=np.array(stop['samples'][arm]['anchor_matrix'])
        gaps=[];conflicts=[]
        for step in range(start+1,end+1):
            r=rows[step];s=r['samples'][arm];t=np.array(r['poses'][arm]);gap=float((corner@t[:3,:3].T+t[:3,3])[:,2].min()-.74)
            gaps.append(gap)
            if s and s.get('support_sample') and not s['support_sample']['actual_contact'] and gap<0:conflicts.append(step)
        before=np.array(first['arm_feedback'][arm]['tracking']['target']);after=np.array(rows[start+1]['arm_feedback'][arm]['tracking']['target'])
        result['arms'].append(dict(arm=arm,first10_center_translation_um=((b[:3,3]-a[:3,3])*1e6).tolist(),
            first10_anchor_translation_um=((last[:3,3]-initial[:3,3])*1e6).tolist(),
            first_command_jump_urad=((after-before)*1e6).tolist(),min_gap_um=min(gaps)*1e6,
            end_gap_um=gaps[-1]*1e6,positive_separation_current_overlap_steps=conflicts))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('experiment',type=Path);a=p.parse_args();out={}
    for d in sorted(a.experiment.glob('small-*/attempt')):
        if not (d/'result.json').exists():continue
        result=json.loads((d/'result.json').read_text())
        if result.get('gate',{}).get('prefix_requests'):out[d.parent.name]=examine(d)
    old=Path('/mnt/yy2607004_hs/robotwin-triarm/rgbd-prefix-qualification-20261130-miaet6tx/qualification-v1/runs/2026112202-r4/attempt')
    out['original-2202-r4']=examine(old)
    with (a.experiment/'lift-startup-comparison.json').open('x') as f:json.dump(out,f,indent=2)
    for case,r in out.items():print(case,json.dumps(r['arms'][0]))

if __name__=='__main__':main()
