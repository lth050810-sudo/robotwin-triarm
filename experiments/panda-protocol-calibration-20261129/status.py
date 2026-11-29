from pathlib import Path
import json,time
E=Path(__file__).resolve().parent;B=Path('/mnt/yy2607004_hs/robotwin-triarm')
q=json.loads((E/'queue-progress.json').read_text());c=q['current']
r=dict(completed=len(q['completed']),current=c,queue_complete=(E/'queue.complete').exists())
if q['completed']:
 x=q['completed'][-1];r['last_finished']={k:x.get(k) for k in ('model','seed','passed','has_result')}
if c:
 r['elapsed_s']=round(time.time()-c['started'])
 d=B/E.name/'runs'/f"{c['model']}-{c['seed']}";p=d/'retest/progress.jsonl'
 if p.exists():
  v=json.loads(p.read_text().splitlines()[-1]);r.update(event=v['index'],step=v['sim_step'],accepted=v['accepted'],reason=v['feedback'].get('detail') or v['feedback'].get('reason'))
 r['result_exists']=(d/'retest/result.json').exists()
print(json.dumps(r))
