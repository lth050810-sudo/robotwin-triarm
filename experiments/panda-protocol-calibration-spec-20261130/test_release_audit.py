from pathlib import Path
import tempfile,json,sys
from audit_results import score
source=Path('/mnt/yy2607004_hs/robotwin-triarm/panda-public-R33A-TF/combined-2026112202')
results=[]
for count,done in [(40,False),(42,True)]:
 with tempfile.TemporaryDirectory() as tmp:
  run=Path(tmp)/'R33A-2026112202';d=run/'retest';(d/'decisions').mkdir(parents=True)
  for name in ['result.json','physical_trace.json.gz']:(d/name).symlink_to(source/'retest'/name)
  (d/'decisions/session.json').symlink_to(source/'retest/decisions/session.json')
  (run/'gate.json').symlink_to(source/'gate.json')
  (run/'heads.jsonl').write_text('\n'.join((source/'heads.jsonl').read_text().splitlines()[:count])+'\n')
  for i in range(count):
   name=f'decision-{i:06}'
   for ext in ['.json','-request.json','.npz']:(d/'decisions'/(name+ext)).symlink_to(source/'retest/decisions'/(name+ext))
   (d/f'prediction-{i:06}.json').symlink_to(source/'retest'/f'prediction-{i:06}.json')
  r=score(run)
  assert r['physical_free_observed'][0] and r['release_ticket_completed'][0] is done
  results.append(dict(last_event=count-1,free=r['physical_free_observed'][0],ticket_complete=r['release_ticket_completed'][0],expected=done))
Path('release-audit-tests.json').write_text(json.dumps(dict(passed=True,cases=results),indent=2))
print('RELEASE_AUDIT 2/2')
