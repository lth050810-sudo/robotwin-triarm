"""Derive the launch script from the frozen RGB-D harness with checked anchors."""
from pathlib import Path
J=Path(__file__).resolve().parent
s=(J.parent/"panda-rgbd-R30D/rollout.py").read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('assert version in ("R26","R30")','assert version=="D" and int(case) in range(2026112201,2026112205)')
sub('/tmp/panda-r30d-', '/tmp/panda-r32d-')
sub('if version=="R30":','if version=="D":')
sub('    import study','''    import study
    from adapter import Deployed
    sys.path.insert(0,str(B/"panda-continue-R31"))
    from readout import apply
    params=read(B/"panda-continue-R31/readout.json")
    for file,h in read(J/"deployment.json")["files"].items(): assert sha(J/"full"/file)==h
    deployed=Deployed()''')
sub('sha(J/"fusion.pt")==read(J/"deployment.json")','sha(B/"panda-rgbd-R30D/fusion.pt")==read(B/"panda-rgbd-R30D/deployment.json")')
sub('torch.load(J/"fusion.pt"','torch.load(B/"panda-rgbd-R30D/fusion.pt"')
sub('                    return scores','''                    feature=np.load(out/"grids"/f"{index}.feedback.npy")
                    return apply(scores,feature,np.asarray(params["weights"]),params["bias"])''')
sub('            prediction=original(obs,generator,**kw)', '            prediction=original(obs,generator,**kw)\n            if index>=cut: deployed.update(out,index,prediction,kw["audit"])')
sub('    from sensor import clean,capture','''    import numpy as np
    sys.path.insert(0,str(B/"panda-rgbd-R30D"))
    from sensor import clean,capture as capture_grid
    sys.path.insert(0,str(B/"panda-continue-R31"))
    from readout import features
    def capture(cam,obs,path):
        np.save(path.with_suffix(".feedback.npy"),features(obs),allow_pickle=False)
        capture_grid(cam,obs,path)''')
(J/"rollout.py").write_text(s)
