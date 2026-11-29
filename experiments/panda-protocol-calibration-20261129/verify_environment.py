"""Read-only deployed-source, protected-criteria and mirror verification."""
from pathlib import Path
import hashlib, json, subprocess, time

E=Path(__file__).resolve().parent
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')
MIRROR=Path('/mnt/yy2607004_hs/robotwin-triarm/RoboTwin-src')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

protected=['envs/stack_blocks_triarm.py', 'envs/task_support/stack_blocks_triarm/factory_contact.py',
           'envs/task_support/stack_blocks_triarm/factory_criteria.py']
production=['envs/task_support/stack_blocks_triarm/policy_contact.py', 'envs/robot/triarm_contact.py',
            'env_cfg/stack_blocks_triarm_contact.json', 'scripts/panda_learning.py']
tests=['tests/test_panda_learning_review.py', 'tests/test_triarm_contact_controller.py',
       'tests/test_stack_policy_support_evidence.py', 'tests/test_policy_protocol_calibration.py']

def main():
    baseline=json.loads((E/'baseline.json').read_text())
    records={}
    for name in protected+production+tests:
        item=dict(root=sha(ROOT/name),mirror=sha(MIRROR/name))
        assert item['root']==item['mirror'], ('mirror mismatch',name)
        if name in protected:
            item.update(before=sha(E/'before'/name),baseline=baseline[name])
            assert len(set(item.values()))==1, ('protected source changed',name)
        if name in protected+production:
            item['runtime']=sha(E/'runtime-src'/name)
            assert item['runtime']==item['root'], ('runtime mismatch',name)
        records[name]=item
    service=subprocess.run(['sv','status','/opt/devmachine/init/service/robotwin-sync'],capture_output=True,text=True)
    status=subprocess.run(['python3','/root/robotwin-sync/sync.py','status'],capture_output=True,text=True)
    result=dict(passed=True,checked_at_unix=time.time(),files=records,
                service=dict(returncode=service.returncode,stdout=service.stdout,stderr=service.stderr),
                sync_status=dict(returncode=status.returncode,stdout=status.stdout,stderr=status.stderr))
    assert service.returncode==0 and status.returncode==0
    (E/'final-environment-verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
