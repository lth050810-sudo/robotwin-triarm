"""Run the archived R21 harness with a predecode observation tap in a new directory."""
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
R21=HERE.parent/"panda-direction-R21"
sys.path.insert(0,str(R21))
wrapper=(R21/"evaluate.py").read_text()
marker='exec(\n    compile(s,'
assert wrapper.count(marker)==1
scope={"__name__":"__main__","__file__":__file__}
exec(compile(wrapper[:wrapper.index(marker)],str(R21/"evaluate.py"),"exec"),scope)
s=scope["s"]
s=s.replace('out=J/f"{variant}-{case}"',f'out=Path({str(HERE/"native")!r})')
s=s.replace('/tmp/panda-r21-', '/tmp/panda-diagnosis-r22-')
marker='    exec(compile(source,str(runner),"exec")'
assert s.count(marker)==1
tap="""            if index==38:
                import numpy as np
                arrays={k:obs[k] for k in ('ee','state','control_target')}
                np.savez_compressed(out/'decisions/decision-000038.npz',**arrays,**obs['images'])
                public={k:v for k,v in obs.items() if k not in set(arrays)|{'images'}}
                save('decisions/decision-000038-request.json',dict(observation=public,captured_before_decode=True))
"""
s=s.replace(marker,'    anchor="            if task.policy_check_success():break"\n    assert source.count(anchor)==1\n    source=source.replace(anchor,'+repr(tap)+'+anchor)\n'+marker)
exec(compile(s, str(R21/"evaluate.py"),"exec"),dict(__file__=str(Path(__file__).resolve()),__name__="__main__"))

