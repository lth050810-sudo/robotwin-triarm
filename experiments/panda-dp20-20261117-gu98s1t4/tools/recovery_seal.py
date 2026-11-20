"""Independent post-completion evidence seal, outside the collector process."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

REQUIRED=('result.json','binding.json','handoff.json','controllers.jsonl','physical_trace.json.gz','timing.json','contact-events.json','decisions/manifest.json','decisions/session.json')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seal_run(root,output):
    root=Path(root).resolve()
    files=set(REQUIRED)|{str(p.relative_to(root)) for p in root.glob('prediction-*.json')}
    result=dict(schema='panda_recovery_completion_seal_v1',root=str(root),created_at=datetime.now(timezone.utc).isoformat(),
                sealer_sha256=sha(__file__),artifacts={name:sha(root/name) for name in sorted(files)})
    with Path(output).open('x') as f:json.dump(result,f,indent=2)
    return result


def verify_seal(root,path):
    root=Path(root).resolve();seal=json.loads(Path(path).read_text())
    if (seal.get('schema')!='panda_recovery_completion_seal_v1' or seal.get('root')!=str(root)
            or not set(REQUIRED)<=set(seal.get('artifacts',{}))):raise ValueError('Missing/mismatched completion seal')
    for name,digest in seal['artifacts'].items():
        target=(root/name).resolve()
        if root not in target.parents or not target.is_file() or sha(target)!=digest:
            raise ValueError('Recovery artifact differs from completion seal: '+name)
    return seal


def verify_audit_results(report,physical,timing,validation):
    def plain(value):return json.loads(json.dumps(value,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),allow_nan=False))
    for key,value in [('physical',physical),('timing',timing),('validation',validation)]:
        if plain(value)!=report[key]:raise ValueError('Recomputed '+key+' differs from original collection report')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=seal_run(a.run,a.output);print(json.dumps(dict(files=len(r['artifacts']),seal=str(a.output))))
