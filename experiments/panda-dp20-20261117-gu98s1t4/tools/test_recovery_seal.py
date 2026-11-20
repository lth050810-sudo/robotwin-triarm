import json
import pytest
from recovery_seal import seal_run,verify_seal,verify_audit_results


def completed_files(tmp_path):
    root=tmp_path/'run';root.mkdir();(root/'decisions').mkdir()
    for name in ('result.json','binding.json','handoff.json','controllers.jsonl','physical_trace.json.gz','timing.json','contact-events.json','decisions/manifest.json','decisions/session.json'):
        (root/name).write_bytes(b'bound artifact')
    return root


def test_completion_seal_binds_independent_physical_and_timing_files(tmp_path):
    root=completed_files(tmp_path);seal=tmp_path/'completion.json'
    seal_run(root,seal);verify_seal(root,seal)
    (root/'timing.json').write_text('{"passed":true}')
    with pytest.raises(ValueError):verify_seal(root,seal)


def test_completion_seal_cannot_be_reissued_over_existing_evidence(tmp_path):
    root=completed_files(tmp_path);seal=tmp_path/'completion.json';seal_run(root,seal)
    with pytest.raises(FileExistsError):seal_run(root,seal)


def test_still_passing_but_different_physical_proof_is_rejected():
    report=dict(physical=dict(passed=True,proof=dict(frames=100)),timing=dict(passed=True),validation=dict(passed=True))
    verify_audit_results(report,report['physical'],report['timing'],report['validation'])
    with pytest.raises(ValueError):verify_audit_results(report,dict(passed=True,proof=dict(frames=101)),report['timing'],report['validation'])
