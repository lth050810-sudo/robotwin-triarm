"""Recompute singleton inference and independently recount the protocol and cursor results."""
import numpy as np
import torch
from d2 import J,R,infer,load_model
from ablate import syntax
from inventory import read,save
from evaluate import gates,sha

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    report=read(J/"scores.json")
    predictions=read(J/"heldout-D2.json")
    source={(r["source"],r["event"]):r for r in predictions}
    frozen={(r["source"],r["event"]):r for r in read(R/"heldout.json")["A"]}
    assert set(source)==set(frozen) and len(source)==len(predictions)==287
    folds={}
    worst=0.
    errors=miss=multi=no_support=0
    blue={}
    for case in read(R/"inventory.json"):
        seed=case["seed"]
        if seed not in folds:
            folds[seed]=load_model(J/"folds"/f"{seed}.pt")
        p=R/"cache"/case["name"]
        rows=read(p.with_suffix(".json"))["records"]
        with np.load(p.with_suffix(".npz")) as f:
            grids=f["xyz"]
        for row,xyz in zip(rows,grids,strict=True):
            key=row["source"],row["event"]
            r=source[key]
            ref=frozen[key]
            assert r["pred"][0]==ref["pred"][0] and r["estimated_ticks"]==ref["estimated_ticks"]
            a,pd,base=(torch.tensor(row[k]).reshape(1,-1).float() for k in ("action","pending","m"))
            k,m,ml,sl=infer(folds[seed],torch.from_numpy(xyz).reshape(1,15,16,16),a,pd,base)
            for out,field in ((ml,"member_scores"),(sl,"support_scores")):
                worst=max(worst,float(np.abs(out.numpy()[0]-r[field]).max()))
            k,m=int(k.item()),int(m.item())
            s=m & sum((1<<j) for j,v in enumerate(sl[0]) if v>0)
            assert r["pred"]==[k,m,s]
            reasons,error=syntax(k,m,s,row["estimated_ticks"])
            assert error==r["parser_error"]
            errors+=error is not None
            multi+=k in (6,7) and m.bit_count()>1
            no_support+=k==6 and bool(m & ~s)
            miss+=row["kind"]<2 and k<2 and bool(row["member"] & ~m)
            eq=(r["pred"]==[row["kind"],row["member"],row["support"]] and (k<2 or r["estimated_ticks"]==row["ticks"]))
            assert eq==r["exact_discrete_request"]
            if key[0].startswith("blue"):
                blue.setdefault(key[0],{})[row["phase"]]=(k,eq)
    counts=dict(syntax_invalid=errors,multi_release=multi,missing_support=no_support,move_omission=miss,
                two_continues=sum(v["p100"][1] and v["p200"][1] for v in blue.values()),
                p200_exact=sum(v["p200"][1] for v in blue.values()),
                false_continue_cleared=sum(v["cleared"][0]==7 for v in blue.values()))
    total=report["total"]["D2"]
    assert all(total[k]==v for k,v in counts.items())
    assert worst<.0002 and len(blue)==28 and len(folds)==7
    assert report["gate"]==gates(report["total"]["A"],total)
    save(J/"verification.json",dict(single_windows=len(source),max_abs_logits=worst,counts=counts,
                                     gate=report["gate"],rechecked_folds=sorted(folds),weights={p.name:sha(p) for p in sorted((J/"folds").glob("*.pt"))}))
if __name__=="__main__":main()
