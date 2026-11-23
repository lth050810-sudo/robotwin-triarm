"""Post-hoc assessment. The simulator trace is first consumed here, outside both policies."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np

J=Path(__file__).resolve().parent
B=J.parent
F=B/"panda-takeover-R26"
sys.path.insert(0,str(F))
spec=importlib.util.spec_from_file_location("paired_score",B/"panda-paired-R17/score.py")
paired=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
read=paired.read
cut=paired.CUT
from audit import stream
from common import geom

def log(p):return [json.loads(v) for v in p.read_text().splitlines()] if p.is_file() else []

def compare(a,b,prefix):
    da,db=[p/"retest" for p in (a,b)]
    ra,rb=[paired.rows(p) for p in (da,db)]
    n=min(len(ra),len(rb),cut)
    assert read(da/"decisions/session.json")["layout"]==read(db/"decisions/session.json")["layout"]
    pairs=[]
    for i in range(n):
        x,y=ra[i],rb[i]
        assert x["payload"]==y["payload"]==prefix[i]["payload"]
        pairs.append(dict(event=i,public=paired.public_key(da,i)==paired.public_key(db,i),
                          execution=all(x[k]==y[k] for k in ("end_step","observation_step","returned_accepted")) and
                                    all(x["feedback"][k]==y["feedback"][k] for k in ("reason","executed_steps","safety_abort"))))
    result=dict(equal_length=min(len(ra),cut)==min(len(rb),cut),compared=n,
                mismatches=[r for r in pairs if not (r["public"] and r["execution"])])
    if (a/"gate.json").exists() and (b/"gate.json").exists():
        gatea,gateb=[read(p/"gate.json") for p in (a,b)]
        steps=[read(p/f"prediction-{cut:06}.json")["observation_step"] for p in (da,db)]
        ka,kb=[paired.state_key(p,s) for p,s in zip((da,db),steps)]
        result.update(gate_fields={k:gatea[k]==gateb[k] for k in gatea},physical_equal=bool(ka and ka==kb),steps=steps)
        if (a/"grids").is_dir() and (b/"grids").is_dir():
            result["xyz_window_equal"]=all(np.array_equal(np.load(a/"grids"/f"{i}.npy"),np.load(b/"grids"/f"{i}.npy")) for i in range(cut-2,cut+1))
        for x,y in zip(ra[cut:],rb[cut:]):
            if any(x[k]!=y[k] for k in ("payload","end_step","returned_accepted")):
                result["first_execution_divergence"]=x["index"]
                break
    return result

def evaluate(p):
    summary=paired.score(p)
    terminal=read(p/"retest/result.json")["terminal"]
    summary.update(physical_stack=terminal["physical_task_success"],home_by_arm={k:v["at_home"] for k,v in terminal["arms"].items()})
    heads=log(p/"heads.jsonl")
    residual={r["event"]:r for r in log(p/"residual.jsonl")}
    records=paired.rows(p/"retest")
    layout=read(p/"retest/decisions/session.json")["layout"]
    steps={r["end_step"] for r in records[cut:]}
    post={f["step"]:geom(np.asarray(f["poses"][0]),layout) for f in
          (stream(p/"retest",min(steps),max(steps)) if steps else []) if f["step"] in steps}
    for row in summary["decisions"]:
        i=row["event"]
        audit=heads[i]
        s=residual[i]
        assert np.array_equal(s["scores"],audit["selection_logits"])
        pred=np.array(s["base"],dtype=np.float32)
        pred[[0,1,6]]+=np.array(s["delta"],dtype=np.float32)
        assert np.array_equal(pred,s["scores"]) and pred.argmax()==row["kind"]
        member=np.asarray(audit["member_logits"]).copy()
        if row["kind"]>=2:member[0]=-np.inf
        assert int(member.argmax())==sum(1<<j for j,on in enumerate(row["members"]) if on)
        row.update(base_scores=s["base"],delta=s["delta"],action_scores=s["scores"],member_scores=audit["member_logits"],
                   support_scores=audit["support_logits"],base_kind=int(np.argmax(s["base"])))
        if i<len(records):
            rec=records[i]
            row.update(executed_steps=rec["feedback"]["executed_steps"],end_geometry=post[rec["end_step"]])
    return summary

def main():
    prefix=paired.rows(B/paired.PROTOCOL["prefix"]/"retest")
    results={}
    for seed in range(2026112201,2026112205):
        a,b=[J/f"{v}-{seed}" for v in ("R26","R30")]
        ref=F/f"R26-{seed}"
        entry=dict(prefix=compare(a,b,prefix),archive_to_clean=compare(ref,a,prefix),R26=evaluate(a),R30=evaluate(b))
        results[str(seed)]=entry
    (J/"results.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":main()
