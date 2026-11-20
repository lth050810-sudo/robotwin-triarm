"""Correct only a wrapper's report-dict-vs-exit-code mistake, preserving it."""
from pathlib import Path
import argparse,hashlib,json,os,sys
p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--reference',required=True);a=p.parse_args()
j=Path(a.job);reference=Path(a.reference);root=j/'src';os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(j/'tools')]
from scripts.experiment_acceptance import assess,assess_timing
from stack_continuous_motion_quality import evaluate
from panda_teacher_evidence import source_identity
from reference_chain import verify_phase_chain,verify_reference_chain
from envs.task_support.stack_blocks_triarm.collection_artifacts import verify_files
original=json.loads((reference/'result.json').read_text());seed=original['seed']
run=json.loads((reference/'collection/run.json').read_text());timing=json.loads((reference/'timing.json').read_text())
if not (original['passed'] is False and original['error'] is None and isinstance(original['return_value'],dict) and original['return_value']==run and run['passed'] is True and original['source_unchanged'] is True and original['acceptance']['passed'] and original['timing']['passed'] and len(original['quality'])==2 and all(q['passed'] for q in original['quality'])):
    raise ValueError('Not the isolated wrapper-return interpretation failure; do not override')
if source_identity(root)!=json.loads((j/'source-freeze.json').read_text()):raise ValueError('Frozen source changed')
if run['seeds']!=[seed] or not assess(run,timing)['passed'] or not assess_timing(timing,require_preflight=True)['passed']:raise ValueError('Native collection/timing gate failed')
episode=reference/'collection/episodes'/f'seed_{seed}';quality=[]
for phase in ('planning','replay'):
    verify_phase_chain(episode/'panda-evidence'/phase,run['episodes'][0]['phases'][phase]['panda_collection'])
    proof=evaluate(episode/'panda-evidence'/phase)
    if not proof['passed']:raise ValueError('Motion gate failed')
    quality.append(proof)
data=json.loads((episode/'panda-data-manifest.json').read_text());verify_files(episode,data['artifacts'])
if data['passed'] is not True:raise ValueError('Data gate failed')
paths=['result.json','timing.json','planning-quality.json','replay-quality.json','collection/run.json',str((episode/'panda-data-manifest.json').relative_to(reference))]
anchors={name:hashlib.sha256((reference/name).read_bytes()).hexdigest() for name in paths}
value=dict(format='reference_acceptance_review_v1',reason='Native main returns the accepted report dictionary; old wrapper mistakenly required None or integer0. All original physical/data/timing/source gates passed and were independently rechecked.',original_result_preserved=True,anchors=anchors,review_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),result=dict(passed=True,seed=seed,reference_mode='full_collection',source_unchanged=True,quality=quality,timing=assess_timing(timing,require_preflight=True)))
with (reference/'acceptance-review.json').open('x') as f:json.dump(value,f,indent=2)
verify_reference_chain(reference,seed)
print('REVIEWED_REFERENCE_ACCEPTED',seed,flush=True)
