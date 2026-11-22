"""Package only accepted teacher decisions after an exact model-state takeover."""
import json
import sys
import numpy as np
from protocol import A,B,J,read,sha
from evidence import rows,blue,releases,stream
sys.path.insert(0,str(A/"src"))
from policy.robofactory_dp_panda.codec import encode_payload

def admit(layout,cut,folder):
    archive=B/f"panda-handoff-R11/{layout}-R10/retest"
    old=rows(archive)
    ds=rows(folder); d=folder/"decisions"; result=read(folder/"result.json")
    assert result["error"] is None and result["source_unchanged"] and result["timing"]["passed"] and result["validation"]["passed"]
    assert not result["terminal"]["safety_abort"] and result["terminal"]["pending"] is None
    scene=read(d/"session.json")["layout"]
    assert scene==read(archive/"decisions/session.json")["layout"]
    assert scene["layout_id"] not in read(J/"protocol.json")["held_out"]
    for i in range(cut):
        assert all(ds[i][k]==old[i][k] for k in ("payload","returned_accepted","observation_step","end_step"))
    step=ds[cut]["observation_step"]
    a=next(stream(archive,step,step)); b=next(stream(folder,step,step))
    assert all(a[k]==b[k] for k in ("poses","velocities","arm_feedback","states"))
    geom=blue(folder,step,ds[-1]["end_step"],teacher=True);rel=releases(ds[cut:])
    assert geom["start"]["states"]==["HELD"]*3 and geom["stable_steps"]>=100 and len(rel)==1
    assert geom["first_100_step"]>ds[rel[0]]["observation_step"]
    end=next(r["index"] for r in ds[rel[0]:] if r["end_step"]>=geom["first_100_step"]
             and r["feedback"]["policy_contact"]["pending"] is None)
    completed=[x["op"] for r in ds[cut:end+1] if r["returned_accepted"]
               for x in r["payload"].get("requests",[]) if x["arm"]=="arm_0"]
    assert completed==["begin_release","continue_release","continue_release"],completed
    manifest=result["manifest"]["artifacts"]
    records=[]
    for r in ds[cut-2:end+1]:
        i=r["index"];tag=f"decision-{i:06}"
        paths=[d/(tag+x) for x in (".npz",".json","-request.json")]
        for p in paths:assert sha(p)==manifest[p.name]
        obs=read(paths[-1])["observation"]
        with np.load(paths[0]) as data:
            label=encode_payload(r["payload"],dict(obs,ee=data["ee"],control_target=data["control_target"]))
        records.append(dict(source_event=i,observation=obs,observation_file=str(paths[0]),observation_sha256=sha(paths[0]),
                            positive_label=i>=cut and r["positive_label"],label={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in label.items()}))
    return dict(id=folder.name,split="train",records=records),dict(layout_id=scene["layout_id"],cut=cut,
        end=end,release=rel[0],completed=completed,admitted=sum(x["positive_label"] for x in records),
        rejected=[r["index"] for r in ds[cut:end+1] if not r["returned_accepted"]],**geom)

if __name__=="__main__":
    eps=[];metrics={}
    for layout,cut in read(J/"protocol.json")["training_cases"]:
        folder=J/f"teach-{layout}-{cut}"
        if len(sys.argv)>1:
            folder=J/read(J/sys.argv[1])[folder.name]
        ep,metric=admit(layout,cut,folder);eps.append(ep);metrics[ep["id"]]=metric
    (J/"dataset.json").write_text(json.dumps(dict(episodes=eps)))
    (J/"admission.json").write_text(json.dumps(metrics,indent=2))
