"""Post-run audit only; never imported by a preparation controller or executor."""
import argparse, gzip, hashlib, json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    registration=read(root/'preregistration.json')
    expected=registration['cases'];rows=[];generations=[]
    for case in expected:
        folder=root/'runs'/case['id'];out=folder/'attempt'
        launch=read(folder/'launch-result.json') if (folder/'launch-result.json').exists() else {}
        result=read(out/'result.json') if (out/'result.json').exists() else {}
        progress=[json.loads(line) for line in (out/'progress.jsonl').read_text().splitlines()] if (out/'progress.jsonl').exists() else []
        last=progress[-1] if progress else {}
        terminal=result.get('terminal',{});contact=terminal.get('contact',{})
        generation=contact.get('episode_generation')
        if generation:generations.append(generation)
        feedback=last.get('feedback',{})
        item=dict(case=case['id'],layout_seed=case['layout_seed'],repeat=case['repeat'],
                  completed=bool(launch),qualified=launch.get('qualified',False),
                  gate_reached=bool(result.get('gate')),episode_generation=generation,
                  actual_requests=len(progress),last_phase=last.get('phase'),last_step=last.get('sim_step'),
                  reason=feedback.get('reason'),detail=feedback.get('detail'),
                  error=result.get('error'),source_unchanged=result.get('source_unchanged'),
                  registered_inputs_unchanged=launch.get('inputs_unchanged'),
                  timing=result.get('timing'),states=contact.get('states'),path=str(out))
        payload=last.get('feedback',{})
        if progress:
            decision=out/'decisions'/f"decision-{len(progress)-1:06}.json"
            if decision.exists():
                command=read(decision)['payload']
                item['last_operation']=(command.get('action_type') if command.get('kind')=='move'
                                        else [q.get('op') for q in command.get('requests',[])])
        if result.get('gate'):
            gate=result['gate']
            item['gate']=dict(requests=gate['prefix_requests'],step=gate['sim_step'],
                              remaining_requests=gate['remaining_requests'])
            item['handoff_audit']=read(out/'handoff-audit.json') if (out/'handoff-audit.json').exists() else None
            from supplemental_audit import audit_attempt
            try:item['supplemental_hold_staging']=audit_attempt(out)
            except Exception as error:item['supplemental_hold_staging']=dict(passed=False,error=repr(error))
            item['qualified']=bool(item['qualified'] and launch.get('exit_code')==0 and item['supplemental_hold_staging']['passed'])
        elif (out/'physical_trace.json.gz').exists():
            with gzip.open(out/'physical_trace.json.gz','rt') as stream:trace=json.load(stream)
            item['last_physical_samples']=[]
            for sample in (trace[-1].get('samples',[]) if trace else []):
                if sample is None:continue  # FREE arms have no controlled-contact sample.
                support=sample.get('support_sample',{})
                # Physical geometry belongs exclusively to post-run diagnostics.
                item['last_physical_samples'].append(dict(arm=sample.get('arm'),
                    slip_m=sample.get('slip_m'),turn_rad=sample.get('turn_rad'),
                    support={k:v for k,v in support.items() if k!='points'},
                    support_separations_m=[p['separation'] for p in support.get('points',[])],
                    support_impulses=[p['impulse'] for p in support.get('points',[])]))
        rows.append(item)
    counts={str(seed):dict(passed=sum(r['qualified'] for r in rows if r['layout_seed']==seed),
                          completed=sum(r['completed'] for r in rows if r['layout_seed']==seed),total=5)
            for seed in sorted({c['layout_seed'] for c in expected})}
    inputs_changed=[p for p,h in registration['inputs'].items()
                    if not Path(p).exists() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    complete=all(r['completed'] for r in rows)
    distinct=len(generations)==len(set(generations))==20
    return dict(registration_sha256=hashlib.sha256((root/'preregistration.json').read_bytes()).hexdigest(),
                complete=complete,passed=sum(r['qualified'] for r in rows),total=20,by_layout=counts,
                unique_episode_generations=len(set(generations)),twenty_independent_episode_ids=distinct,
                changed_registered_inputs=inputs_changed,
                qualified=complete and distinct and not inputs_changed and all(r['qualified'] for r in rows),
                freeze_authorized=False,model_comparisons_started=False,
                exact_three_model_takeover_pairing_proven=False,cases=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();report=summarize(args.root)
    with args.output.open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
