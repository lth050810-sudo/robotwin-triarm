"""R32 paired 7-fold evaluation, same windows, groups, metrics and acceptance thresholds."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from d2 import R,J,infer,fit,save_model,load_model
from ablate import assess,bits
from inventory import read,save

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def gates(a,d):
    return dict(complete=d["windows"]==287 and d["blue_pairs"]==28,
                both=d["two_continues"]>=max(26,a["two_continues"]),second=d["p200_exact"]==28,
                clear=d["false_continue_cleared"]==0,blue_begin=d["begin_exact"]>=a["begin_exact"],
                blue_full_move=d["complete_move"]>=a["complete_move"],blue_pair=d["pair_correct"]>=a["pair_correct"],
                red=d["red_release_exact"]>=a["red_release_exact"],green=d["green_release_exact"]>=a["green_release_exact"],
                red_green_by_phase=all(d[c+"_"+p+"_exact"]>=a[c+"_"+p+"_exact"] for c in ("red","green") for p in ("begin","p100","p200")),
                fewer_missing=d["move_omission"]<a["move_omission"],fewer_multi=d["multi_release"]<a["multi_release"],
                grammar=d["syntax_invalid"]<=a["syntax_invalid"])

def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    archive=read(R/"scores.json")
    verified=read(R/"verification.json")
    assert sha(R/"scores.json")==verified["results_sha"] and sha(R/"heldout.json")==verified["predictions_sha"]
    original=read(R/"heldout.json")
    a=archive["total"]["A"]
    for g in "ABCD":
        assert assess(original[g])==archive["total"][g]
        if g!="A": assert gates(a,archive["total"][g])==archive["gates"][g]
    rows,blocks=[],[]
    for case in read(R/"inventory.json"):
        name=case["name"]
        cache=R/"cache"/name
        for ext,digest in verified["paired_files"][name].items():
            assert sha(cache.with_suffix(ext))==digest
        rows.extend(read(cache.with_suffix(".json"))["records"])
        with np.load(cache.with_suffix(".npz")) as data:
            blocks.append(data["xyz"])
    rowhash=hashlib.sha256(repr([(r["source"],r["event"]) for r in rows]).encode()).hexdigest()
    assert rowhash==archive["row_sha256"] and len(rows)==287
    x=torch.from_numpy(np.concatenate(blocks)).flatten(1,2)
    def mat(k):return torch.tensor([r[k] for r in rows],dtype=torch.float32)
    action,pending,base=map(mat,["action","pending","m"])
    seeds=np.array([r["seed"] for r in rows])
    layouts=sorted(set(seeds))
    assert len(layouts)==7
    out=[]
    folder=J/"folds"
    folder.mkdir(exist_ok=False)
    for seed in layouts:
        tr,te=np.flatnonzero(seeds!=seed),np.flatnonzero(seeds==seed)
        model=fit(x,action,pending,base,rows,tr)
        path=folder/f"{seed}.pt"
        save_model(path,model)
        with torch.no_grad():
            k,m,ml,sl=infer(load_model(path),x[te],action[te],pending[te],base[te])
            assert torch.equal(k,action[te].argmax(1))
            # Non-winning action logits cannot influence either new readout.
            changed=torch.full_like(action[te],-90).scatter_(1,k[:,None],1.)
            repeat=infer(model,x[te],changed,pending[te],base[te])
            assert all(torch.equal(v,w) for v,w in zip((k,m,ml,sl),repeat))
        batch=[]
        for n,i in enumerate(te):
            member=int(m[n])
            support=sum(1<<j for j in bits(member) if sl[n,j]>0)
            batch.append(dict(rows[i],pred=[int(k[n]),member,support],member_scores=ml[n].tolist(),support_scores=sl[n].tolist()))
        archive["folds"][str(seed)]["D2"]=assess(batch)
        out.extend(batch)
    archive["total"]["D2"]=assess(out)
    archive["gates"]["D2"]=gates(a,archive["total"]["D2"])
    archive["passed"]=all(archive["gates"]["D2"].values())
    archive["gate"]=archive["gates"]["D2"]
    archive["case_scores"]={}
    for source,event in (("blue-10",46),("full-2026111714",81)):
        case={}
        for g,items in {**original,"D2":out}.items():
            r,=[r for r in items if (r["source"],r["event"])==(source,event)]
            case[g]=dict(scores=r["support_scores"],pred=r["pred"],duration=r["estimated_ticks"],exact=r["exact_discrete_request"])
        archive["case_scores"][f"{source}:{event}"]=case
    save(J/"heldout-D2.json",out)
    save(J/"scores.json",archive)
    print(json.dumps(archive["total"]["D2"]),archive["gate"],flush=True)
    if archive["passed"]:
        model=fit(x,action,pending,base,rows,np.arange(len(rows)))
        save_model(J/"deployment.pt",model)
if __name__=="__main__":
    main()
