"""Recount held-out packet correctness and non-target scores directly from saved windows."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from readout import apply,features

J=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def main():
    e=read(J/"evaluation.json")
    rows=read(J/"windows.json")
    expected={}
    for p in e["predictions"]:
        key=(p["source"],p["version"],p["event"])
        assert key not in expected
        expected[key]=p
    pairs={}; errors=[];c=Counter()
    for r in rows:
        k=(r["source"],r["version"],r["event"]);p=expected.pop(k)
        fold=e["folds"][str(r["seed"])]
        x=np.array(r["x"]);w=np.array(fold["weights"]);margin=x@w+fold["bias"]
        assert margin==p["margin"] and (margin>0)==p["selected"]
        test=np.arange(8,dtype=np.float32)
        scores=apply(test,x,w,fold["bias"])
        assert np.array_equal(scores[:7],test[:7]) and (scores.argmax()==7)==p["selected"]
        if r["label"]:
            f=r["frozen"];query=f["payload"]
            exact=bool(p["selected"] and query==dict(kind="contact",duration_steps=100,
                       requests=[dict(arm="arm_0",object="block_0",support="table",op="continue_release")]))
            assert exact==p["exact"]
            c[(r["version"],r["phase"])]+=int(exact)
            if r["version"]=="old":pairs.setdefault(r["source"],[]).append(exact)
            if not exact:errors.append(dict(source=r["source"],seed=r["seed"],phase=r["phase"],version=r["version"],
                                            members=f["members"],error=f["decode_error"]))
    assert not expected and len(pairs)==28 and all(len(v)==2 for v in pairs.values())
    assert sum(all(v) for v in pairs.values())==e["summaries"]["total"]["paired_schedule"]
    obs={"contact":{"pending":{"kind":"release","budget":300,"cursor":100,"arms":["arm_0"]}},
         "previous_result":{"accepted":True,"executed_steps":100}}
    x=features(obs)
    obs["previous_result"]["reason"]={"gap_m":123}
    obs["object_pose"]=42
    assert np.array_equal(x,features(obs))
    print(json.dumps(dict(windows=len(rows),both_exact_sources=sum(all(v) for v in pairs.values()),
                          errors=errors,forbidden_fields_invariant=True),indent=2))
if __name__=="__main__":main()
