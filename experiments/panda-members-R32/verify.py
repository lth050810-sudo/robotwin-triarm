"""Recount terminal results and test identities independently of the fold trainer."""
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from inventory import B,J,read,save

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    sources=read(J/"inventory.json")
    predictions=read(J/"heldout.json")
    scores=read(J/"scores.json")
    attempts,layouts,overlap={},{},{}
    required=set()
    manifests={}
    for source in sources:
        name=source["name"]
        expected={(name,int(t)) for t in source["goals"]}
        required.update(expected)
        trials=[read(p) for p in sorted(J.glob(name+"-a*/verdict.json"))]
        passed,=[r for r in trials if r["passed"]]
        assert passed["blue_stable_steps"]>=100
        if name.startswith("full"):
            assert all(passed["terminal"][k] for k in ("physical_task_success","all_arms_home"))
        attempts[name]=[dict(passed=r["passed"],last_event=r.get("event"),stable=r.get("blue_stable_steps"),detail=r.get("error")) for r in trials]
        cache=J/"cache"/name
        meta=read(cache.with_suffix(".json"))
        manifests[name]={f:sha(cache.with_suffix(f)) for f in (".json",".npz")}
        layouts.setdefault(source["seed"],[]).append(name)
        for k,v in meta["overlap"].items():
            if v:
                overlap.setdefault(k,[]).append(v["p95"])
        assert len(meta["records"])==len(expected)
    assert len(required)==287 and len(layouts)==7
    indexes={}
    for g in "ABCD":
        ix={(r["source"],r["event"]):r for r in predictions[g]}
        assert len(ix)==len(predictions[g]) and set(ix)==required
        indexes[g]=ix
        r=list(ix.values())
        assert sum(bool(x["parser_error"]) for x in r)==scores["total"][g]["syntax_invalid"]
        assert sum(x["pred"][0] in (6,7) and x["pred"][1].bit_count()>1 for x in r)==scores["total"][g].get("multi_release",0)
        assert sum(x["pred"][0]==6 and bool(x["pred"][1]&~x["pred"][2]) for x in r)==scores["total"][g].get("missing_support",0)
        by={}
        for x in r:
            if x["source"].startswith("blue"):
                by.setdefault(x["source"],{})[x["phase"]]=x
        exact=lambda x: (x["pred"]==[x["kind"],x["member"],x["support"]] and
                         (x["kind"]<2 or x["ticks"]==x["estimated_ticks"]))
        assert len(by)==28
        assert sum(exact(v["p100"]) and exact(v["p200"]) for v in by.values())==scores["total"][g]["two_continues"]
        assert sum(exact(v["p200"]) for v in by.values())==scores["total"][g]["p200_exact"]
        assert sum(v["cleared"]["pred"][0]==7 for v in by.values())==scores["total"][g]["false_continue_cleared"]
    for key in required:
        a=indexes["A"][key]
        for g in "BCD":
            r=indexes[g][key]
            for field in ("seed","phase","kind","member","support","action","estimated_ticks"):
                assert a[field]==r[field]
            assert a["pred"][0]==r["pred"][0]
        assert indexes["C"][key]["member_scores"]==indexes["D"][key]["member_scores"]
        assert a["support_scores"]==indexes["B"][key]["support_scores"]==indexes["C"][key]["support_scores"]
    assert len(list((J/"folds").glob("*.pt")))==21
    files={str(p.relative_to(J)):sha(p) for p in sorted((J/"folds").glob("*.pt"))}
    save(J/"verification.json",dict(attempts=attempts,sources=layouts,shared_windows=len(required),
                                   paired_files=manifests,fold_weights=files,
                                   max_source_pair_p95_mm={k:max(v) for k,v in overlap.items()},
                                   frozen_continuation_reference_sha=sha(B/"panda-continue-R31/offline-verified.json"),
                                   results_sha=sha(J/"scores.json"),predictions_sha=sha(J/"heldout.json")))
if __name__=="__main__":
    main()
