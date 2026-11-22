"""Check identical executed prefixes and score blind post-prefix rollouts."""
import json
import sys
from protocol import B,J,read,sha
from evidence import rows,blue,releases
sys.path.insert(0,str(B/"panda-hold-window-20261121-R5"))
from window_eval import state_key,public_key

cut=read(J/"protocol.json")["first_autonomous_index"]
original=rows(B/"panda-handoff-R11/0-R8/retest")

def score(out):
    d=out/"retest"
    result=read(d/"result.json")
    assert result["validation"]["passed"] and result["source_unchanged"]
    records=rows(d)
    heads=[json.loads(s) for s in (out/"heads.jsonl").read_text().splitlines()]
    for r in records[:cut]:
        assert r["payload"]==original[r["index"]]["payload"]
    receipt=next((r["index"] for r in records[:cut] if not r["returned_accepted"]),None)
    after=records[cut:]
    has_gate=(out/"gate.json").exists()
    geom=None;first_invalid=None;release=releases(after)
    movements=[]
    if has_gate:
        first=read(d/f"prediction-{cut:06}.json")["observation_step"]
        steps={v[k] for v in after for k in ("observation_step","end_step")}
        geom=blue(d,first,records[-1]["end_step"],decision_steps=steps)
        boundaries=geom.pop("boundaries")
        for row in after:
            if row["payload"]["kind"]=="move" and row["returned_accepted"]:
                movements.append(dict(index=row["index"],action=row["payload"]["action_type"],
                    before=boundaries[row["observation_step"]],after=boundaries[row["end_step"]]))
    for r in after:
        if not r["returned_accepted"]:
            f=r["feedback"];p=r["payload"]
            first_invalid=dict(event=r["index"],action=p.get("action_type") or p["requests"][0]["op"],
                               detail=f.get("detail") or f.get("reason"),steps=f["executed_steps"])
            break
    err=(result["error"] or "").strip().splitlines()
    if has_gate and first_invalid is None and len(heads)>len(records) and err:
        first_invalid=dict(event=len(records),action=int(heads[len(records)]["selected_kind"]),detail=err[-1],steps=0)
    prefix_ok=bool(has_gate and receipt is None and geom["start"]["states"]==["HELD"]*3)
    return dict(prefix_ready=prefix_ok,prefix_refusal=receipt,head_count=len(heads),record_count=len(records),
                geometry=geom,movements=movements,first_release=release,stable=bool(release and geom and geom["first_100_step"] is not None),
                complete=result["passed"],first_invalid=first_invalid,terminal=err[-1] if err else result["terminal"],
                timing=result["timing"])

def check_pair(seed):
    outs=[J/f"{v}-{seed}" for v in ("R10","R13")]
    result={v:score(p) for p,v in zip(outs,("R10","R13"))}
    ds=[p/"retest" for p in outs]; logs=[rows(d) for d in ds]
    for d in ds:
        assert read(d/"decisions/session.json")["layout"]==next(c["layout"] for c in read(J/"layouts.json")["cases"] if c["episode_seed"]==seed)
    g=[p/"gate.json" for p in outs];assert g[0].exists()==g[1].exists()
    count=min(len(logs[0]),cut)
    assert min(len(logs[1]),cut)==count
    for i in range(count):
        for k in ("payload","returned_accepted","observation_step","end_step"):
            assert logs[0][i][k]==logs[1][i][k],(seed,i,k)
        assert public_key(ds[0],i)==public_key(ds[1],i),(seed,i)
    evidence=dict(matched_prefix_requests=count)
    if g[0].exists():
        assert read(g[0])==read(g[1])
        step=result["R10"]["geometry"]["start"]["step"]
        assert result["R13"]["geometry"]["start"]["step"]==step
        states=[state_key(d,step) for d in ds];assert states[0] and states[0]==states[1]
        evidence.update(tensor_history_rng_equal=True,step=step,physical_sha256=states[0])
    result["pair"]=evidence
    return result

if __name__=="__main__":
    result={str(x["episode_seed"]):check_pair(x["episode_seed"]) for x in read(J/"layouts.json")["cases"]}
    for rel,expected in read(J/"protocol.json")["weights"].items():
        assert sha(B/"panda-handoff-R11"/rel)==expected
    assert sha(J/"trained.pt")==read(J/"training.json")["weights"]
    (J/"results.json").write_text(json.dumps(result,indent=2))
