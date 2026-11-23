"""Check all logged Stage-B inputs against the online projection before scoring rollouts."""
import json,sys
from pathlib import Path
import numpy as np
from sensor import clean,project
J=Path(__file__).resolve().parent
B=J.parent
C=B/"panda-rgbd-R30BC"
sys.path.insert(0,str(B/"panda-history-20261120-R2/candidate/src"))
from policy.robofactory_dp_panda.observation import encode_observation,CAMERAS
from policy.robofactory_dp_panda.lag_feedback import feedback_vector

def main():
    cache=np.load(C/"xyz-grid.npy")
    data=json.loads((C/"dataset.json").read_text())
    count=0
    for i,p in enumerate(data):
        d=C/p["folder"]
        for j,event in enumerate(p["events"]):
            for k,t in enumerate(range(event-2,event+1)):
                stem=d/"decisions"/f"decision-{t:06}"
                obs=json.loads(stem.with_name(stem.name+"-request.json").read_text())["observation"]
                with np.load(d/f"frame-{t}.npz") as a:
                    assert np.array_equal(project(a,obs["goal_xy_m"]),cache[2*i+j,k])
                with np.load(stem.with_suffix(".npz")) as a:
                    obs=dict(obs,images={c:a[c] for c in CAMERAS},state=a["state"],ee=a["ee"],control_target=a["control_target"])
                injected=[]
                for gap in [.0007,.005]:
                    with_gap=dict(obs,previous_result=dict(obs["previous_result"] or {},reason=dict(code="release_approach_required",gap_m=gap)))
                    stripped=clean(with_gap)
                    assert "gap_m" not in stripped["previous_result"]["reason"]
                    lag=feedback_vector(stripped)
                    low=encode_observation(stripped,True,"matrix6d")["low"]
                    assert lag[-1]==low[-3]==0
                    injected.append(np.r_[low,lag])
                assert np.array_equal(*injected)
                count+=1
    (J/"input-check.json").write_text(json.dumps(dict(windows=2*len(data),frame_occurrences=count,grid_bitwise_equal=True,clean_current_and_lag=True)))
if __name__=="__main__":main()
