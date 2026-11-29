from pathlib import Path
import json,subprocess,hashlib,time,os
E=Path(__file__).resolve().parent
B=Path('/mnt/yy2607004_hs/robotwin-triarm')
F=json.loads((E/'frozen-inputs.json').read_text())
py=B/'panda-dp-20261116-SayUOp/venv/bin/python'
results=[]
def check():
 changed=[p for p,h in F.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
 if changed:raise RuntimeError('Frozen inputs changed: '+str(changed))
check()
for seed in range(2026112201,2026112205):
 for model in ('R26','R33A','R33B'):
  check()
  row=dict(model=model,seed=seed,started=time.time())
  (E/'queue-progress.json').write_text(json.dumps(dict(completed=results,current=row)))
  with (E/f'launch-{model}-{seed}.log').open('x') as f:
   proc=subprocess.run([str(py),'-Bu',str(E/'rollout.py'),'run',model,str(seed),'0'],stdout=f,stderr=subprocess.STDOUT)
  result=B/E.name/'runs'/f'{model}-{seed}'/'retest/result.json'
  row.update(returncode=proc.returncode,finished=time.time(),has_result=result.exists())
  if result.exists():
   data=json.loads(result.read_text());row.update(passed=data['passed'],error=data['error'],terminal=data['terminal'])
  results.append(row);check()
  (E/'queue-results.json').write_text(json.dumps(results,indent=2))
  if not result.exists():raise RuntimeError('Infrastructure failure: no terminal evidence '+model+' '+str(seed))
(E/'queue-progress.json').write_text(json.dumps(dict(completed=results,current=None,finished=time.time())))
(E/'queue.complete').write_text('12 runs recorded; inspect individual results, not completion marker, for success.\n')
