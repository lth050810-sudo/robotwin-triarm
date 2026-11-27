"""Compare with archived R30 and independently replay the one changed score on each live window."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from readout import features,apply

J=Path(__file__).resolve().parent
D=J.parent/"panda-rgbd-R30D"
sys.path.insert(0,str(D))
from score import paired,read,cut,log,compare
from audit import stream
from common import geom

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def evaluate(path,ref,seed):
    d=path/"retest"; rd=ref/"retest"
    s=paired.score(path)
    records=paired.rows(d)
    pred=sorted(d.glob("prediction-*.json"))
    heads=log(path/"heads.jsonl")
    residual={r["event"]:r for r in log(path/"residual.jsonl")}
    cont={r["event"]:r for r in log(path/"continue.jsonl")}
    params=read(J/"readout.json")
    sel=read(d/"decisions/session.json")["layout"]
    result=read(d/"result.json")
    s.update(stack=result["terminal"]["physical_task_success"],home_by_arm={k:v["at_home"] for k,v in result["terminal"]["arms"].items()})
    events=[];cleared=None
    rrecords=paired.rows(rd)
    archive_heads=log(ref/"heads.jsonl")
    checked=[]
    for row in s["decisions"]:
        i=row["event"]
        h=heads[i];c=cont[i];g=residual[i]
        x=np.load(path/"grids"/f"{i}.feedback.npy")
        file=d/"decisions"/f"decision-{i:06}-request.json"
        obs=read(file)["observation"] if file.exists() else None
        if obs:
            assert np.array_equal(features(obs),x)
        assert np.array_equal(x,c["features"])
        r30=np.array(g["base"],dtype=np.float32)
        r30[[0,1,6]]+=np.array(g["delta"],dtype=np.float32)
        assert np.array_equal(r30,c["r30"])
        s31=apply(r30,x,np.array(params["weights"]),params["bias"])
        assert np.array_equal(s31,h["selection_logits"]) and np.array_equal(s31[:7],r30[:7])
        assert int(s31.argmax())==row["kind"]
        member=np.array(h["member_logits"])
        if row["kind"]>=2:member[0]=-np.inf
        assert int(member.argmax())==sum(1<<j for j,m in enumerate(row["members"]) if m)
        if i<len(records) and i<len(rrecords) and paired.public_key(d,i)==paired.public_key(rd,i):
            # Compare frozen heads on matched complete input windows and request histories.
            if h["history"]==archive_heads[i]["history"] and all(paired.public_key(d,t)==paired.public_key(rd,t) for t in range(i-2,i+1)):
                same_heads=all(np.array_equal(h[k],archive_heads[i][k]) for k in ("kind_logits","member_logits","support_logits"))
                checked.append(dict(event=i,same_heads=same_heads))
                assert same_heads
        before=obs["contact"]["pending"] if obs else None
        row.update(r30_scores=c["r30"],r31_scores=c["selected_scores"],margin=c["margin"],member_logits=h["member_logits"],pending=before)
        if i<len(records):
            rec=records[i];fb=rec["feedback"];p=rec["payload"]
            row.update(steps=fb["executed_steps"],pending_after=fb["policy_contact"]["pending"])
            if row["kind"] in (6,7) or before or (cleared is not None and i==cleared+1):
                events.append(dict(event=i,step=row["step"],gap_mm=row["gap_mm"],kind=row["kind"],members=row["members"],pending=before,
                                   next_pending=row["pending_after"],accepted=row["accepted"],steps=row["steps"],reason=row["reason"],
                                   requests=p.get("requests"),r30_kind=int(r30.argmax()),r30_continue=float(r30[7]),r31_continue=float(s31[7]),
                                   best_other=float(s31[:7].max())))
            if before and before["kind"]=="release" and fb["accepted"] and row["pending_after"] is None and cleared is None:cleared=i
    assert len(cont)==len(s["decisions"])
    if s.get("first_accepted") is not None:
        start=records[s["first_accepted"]]["observation_step"]
        end=records[-1]["end_step"]
        blue=paired.blue(d,start,end,teacher=True)
        s.update(stable_steps_other_arms_held=blue["stable_steps"],first100=blue["first_100_step"])
    else:s.update(stable_steps_other_arms_held=0,first100=None)
    s.update(release_events=events,first_clear=cleared,matched_frozen_heads=checked)
    return s

def main():
    r30=read(D/"results.json")
    assert sha(D/"fusion.pt")==read(D/"deployment.json")["sha256"]
    prefix=paired.rows(J.parent/paired.PROTOCOL["prefix"]/"retest")
    out={}
    for seed in map(str,range(2026112201,2026112205)):
        ref=D/f"R30-{seed}"; p=J/f"R31-{seed}"
        out[seed]=dict(pair=compare(ref,p,prefix),R30=r30[seed]["R30"],R31=evaluate(p,ref,seed))
    (J/"results.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":main()
