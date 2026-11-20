"""Controlled same-weight ablation: only disable task action overrides; codec remains identical."""
from pathlib import Path
import subprocess,json,sys,hashlib
J=Path(__file__).resolve().parent
P=J.parent/'dp20-hold-MlmncE'
mode=sys.argv[1]
assert mode in ('raw','trained')
ck=J/'candidate/qpos.pt' if mode=='raw' else J/'trained.pt'
if mode=='raw':assert hashlib.sha256(ck.read_bytes()).hexdigest()=='6cc681f33cd8150631b68831cbea10e121cf189aa123e6a0faa375b7e93ff807'
for seed in ('0','16','10'):
 for rep in 'ab':
    old=P/('MlmncE-s'+seed+rep); new=J/('lr1-'+mode+seed+rep)
    new.mkdir();(new/'qpos.pt').symlink_to(ck)
    for name in ('src','tools'): (new/name).symlink_to(J/'candidate'/name)
    (new/'common.py').write_bytes((old/'common.py').read_bytes())
    src=(old/'evaluate.py').read_text()
    for snippet in ("'--release-grammar',","'--foundation-settle',str(J/'red-calibration.json'),"):
        assert src.count(snippet)==1;src=src.replace(snippet,'')
    (new/'evaluate.py').write_text(src)
    with (new/'dispatch.log').open('x') as f: subprocess.run([sys.executable,'-B','evaluate.py'],cwd=new,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=json.loads((new/'retest/result.json').read_text());print(new.name,r['passed'],str(r['error']).splitlines()[-1:],flush=True)
    assert r['source_unchanged'] and r['manifest'] and r['validation']['passed'], r

