"""Reuse the immutable R30D rollout harness; replace only the score of continue_release."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from readout import apply,features,NAMES

HERE=Path(__file__).resolve().parent
D=HERE.parent/"panda-rgbd-R30D"
sys.path.insert(0,str(D))
from sensor import capture as rgbd_capture

def capture_public(cameras,obs,path):
    # Written before the synchronous request. No audit state or future feedback is read.
    np.save(path.with_suffix(".feedback.npy"),features(obs),allow_pickle=False)
    rgbd_capture(cameras,obs,path)

def main():
    assert json.loads((HERE/"evaluation.json").read_text())["passed"]
    params=json.loads((HERE/"readout.json").read_text())
    assert params["features"]==list(NAMES)
    w=np.asarray(params["weights"]); b=params["bias"]
    s=(D/"rollout.py").read_text()
    def sub(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    sub('assert version in ("R26","R30")','assert version=="R31"')
    sub('/tmp/panda-r30d-', '/tmp/panda-r31-')
    sub('if version=="R30":','if version=="R31":')
    sub('sha(J/"fusion.pt")==read(J/"deployment.json")','sha(D/"fusion.pt")==read(D/"deployment.json")')
    sub('torch.load(J/"fusion.pt"','torch.load(D/"fusion.pt"')
    sub('                    with (out/"residual.jsonl")', '''                    r30=scores.copy()
                    feature=np.load(out/"grids"/f"{index}.feedback.npy",allow_pickle=False)
                    scores=apply(r30,feature,w,b)
                    with (out/"continue.jsonl").open("a") as f:
                        print(json.dumps(dict(event=index,r30=r30.tolist(),features=feature.tolist(),margin=float(feature@w+b),selected_scores=scores.tolist())),file=f)
                    with (out/"residual.jsonl")''')
    sub('archive=archive,capture=capture,clean=clean','archive=archive,capture=capture_public,clean=clean')
    scope=dict(__file__=str(HERE/"rollout.py"),__name__="__main__",D=D,w=w,b=b,apply=apply,capture_public=capture_public)
    exec(compile(s,str(D/"rollout.py"),"exec"),scope)
if __name__=="__main__":main()
