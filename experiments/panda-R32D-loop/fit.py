"""Apply the archived R32 C->D training kernel once to all admitted windows."""
import hashlib
from pathlib import Path
import sys
import inspect
J=Path(__file__).resolve().parent
R=J.parent/"panda-members-R32"
sys.path.insert(0,str(R))
import ablate as a
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/"ablate.py")=="6a9f3842ca48f119989b90896901867fcd5833e82cfebdc6c123015c20e20842"
assert not (J/"full").exists()
check=a.read(R/"verification.json")
for name,hashes in check["paired_files"].items():
    for ext,digest in hashes.items():assert sha(R/"cache"/(name+ext))==digest
s=inspect.getsource(a.run).split("        folds[int(seed)]")[0]
s=s.replace('weights_dir=J/"folds"','weights_dir=OUT/"full"').replace('for seed in layouts:', 'for seed in ["all"]:').replace('tr=np.flatnonzero(seeds!=seed)','tr=np.arange(len(rows))').replace('te=np.flatnonzero(seeds==seed)','te=tr').replace('bm=train("B",ms,blank,ym)','')
s+='        assert len(tr)==287\n'
exec(s+"\nrun()",dict(vars(a),OUT=J))
a.save(J/"deployment.json",dict(n=287,recipe_sha=sha(R/"ablate.py"),files={p.name:sha(p) for p in sorted((J/"full").glob("*.pt"))}))
