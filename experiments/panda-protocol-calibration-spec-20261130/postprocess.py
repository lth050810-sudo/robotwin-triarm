"""Post-process terminal evidence only; never import the simulator or model."""
from pathlib import Path
import json, time, subprocess, sys, traceback
from audit_results import E, RUNS, score
from verify_results import verify_run, main as final_verify
from enrich_results import enrich
from collect_final_validation import main as collect_final

results = {}
try:
    while True:
        completed = json.loads((E / 'queue-results.json').read_text()) if (E / 'queue-results.json').exists() else []
        for row in completed:
            name = f"{row['model']}-{row['seed']}"
            if name in results:
                continue
            if not row['has_result']:
                raise RuntimeError('Missing terminal evidence: ' + name)
            run = RUNS / name
            summary_path = E / 'analysis' / (name + '.json')
            if not summary_path.exists():
                summary_path.parent.mkdir(exist_ok=True)
                summary_path.write_text(json.dumps(score(run), indent=2))
            results[name] = verify_run(run)
            (E / 'individual-verification.json').write_text(json.dumps(results, indent=2))
            s = json.loads(summary_path.read_text())
            print(json.dumps(dict(run=name, evidence_verified=True, blue_stable_steps=s['blue_stable_steps'],
                                  red_stable_steps=s['red_stable_steps'], release_events=s['first_release_event'],
                                  task_passed=s['complete'])), flush=True)
        if (E / 'queue.complete').exists():
            assert len(results) == 12
            for name in results:
                enrich(RUNS / name)
            try:
                final_verify()
            except AssertionError:
                (E / 'original-strict-gate-failure.txt').write_text(traceback.format_exc())
            collect_final()
            (E / 'postprocess.complete').write_text('All 12 attempts processed. Read final-verification.json; full fairness may have FAILED.\n')
            break
        time.sleep(30)
except Exception:
    (E / 'postprocess-error.txt').write_text(traceback.format_exc())
    raise
