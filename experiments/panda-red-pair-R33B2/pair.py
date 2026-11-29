"""Seven-fold paired-loss ablation. The pre-existing pointwise and penalty terms stay fixed."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
import torch

J = Path(__file__).resolve().parent
B2 = J.parent / "panda-red-timing-R33B2"
sys.path.insert(0,str(B2))
import run as b
from timing import transform, predict
import evaluate as evaluation


def fit(rows, x, begin, margin):
    z = transform(x,"log")
    center = np.r_[z[:,:3].mean(0),0.,0.]
    scale = np.r_[z[:,:3].std(0),1.,1.]
    scale[scale==0] = 1.
    z = np.column_stack([(z-center)/scale,np.ones(len(rows))])
    weights = b.balanced_weights(rows).numpy()
    sign = np.array([1. if r["kind"]==6 else -1. for r in rows])
    pairs=[]
    for src in sorted({r["source"] for r in rows}):
        first, = [i for i,r in enumerate(rows) if r["source"]==src and r["phase"]=="begin"]
        last = max((i for i,r in enumerate(rows) if r["source"]==src and r["phase"]=="move"),
                   key=lambda i:rows[i]["event"])
        assert rows[last]["event"]<rows[first]["event"]
        pairs.append((first,last))
    a,c = np.array(pairs).T
    dz = z[a]-z[c]
    db = begin[a]-begin[c]
    def objective(w):
        short = np.maximum(0,2-sign*(margin+z@w))
        pair_short = np.maximum(0,2-db-dz@w)
        cost = weights@(short**2)+.001*np.sum(w[:-1]**2)+np.mean(pair_short**2)
        grad = z.T@(-2*weights*short*sign)+np.r_[.002*w[:-1],0.] - 2*dz.T@pair_short/len(a)
        return cost,grad
    result=minimize(objective,np.zeros(6),method="L-BFGS-B",jac=True,
                    options=dict(ftol=1e-13,gtol=1e-9,maxiter=2000))
    assert result.success
    return dict(mode="log",center=center.tolist(),scale=scale.tolist(),weights=result.x[:-1].tolist(),
                bias=float(result.x[-1]),training_layouts=sorted({r["seed"] for r in rows}),pairs=len(a))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    read,save=b.read,b.save
    layouts=read(b.R/"protocol.json")["training_layouts"]
    rows,xyz,_=b.load_inputs(layouts)
    x,active=b.inputs(rows)
    original=read(B2/"log-weights.json")
    reference={b.key(r):r for r in read(B2/"log-oof.json")}
    params=read(b.ROOT/"panda-continue-R31/readout.json")
    fitted=[]
    models={}
    diagnostic={}
    for fold in [*layouts,"all"]:
        name=str(fold)
        old=original[name]
        delta=b.core_delta(xyz,active,fold,old["group2_sha256"])
        tr=b.training_ids(rows,fold)
        train=[rows[i] for i in tr]
        pre=np.array([r["action_pre"][:8] for r in train],dtype=np.float32)
        begin=(pre[:,6].astype(float)+delta[tr]).astype(np.float32).astype(float)
        model=fit(train,x[tr],begin,begin-pre[:,:6].max(1))
        assert model["center"]==old["center"] and model["scale"]==old["scale"]
        model["group2_sha256"]=old["group2_sha256"]
        models[name]=model
        ids=[i for i,r in enumerate(rows) if r["seed"]==fold]
        if not ids: continue
        test=[rows[i] for i in ids]
        heads=b.frozen_heads(fold)
        for weights in [old,model]:
            extra=np.where(active[ids],predict(weights,x[ids]),0.)
            result=b.infer(test,delta[ids]+extra,heads,params)
            b.summarize(result)
            for j,(i,r) in enumerate(zip(ids,result)):
                if weights is old:
                    ref=reference[b.key(r)]
                    assert all(ref[k]==v for k,v in r.items())
                    if fold in (0,2026111710) and r["arm"]==1 and r["phase"]=="begin":
                        z=(transform(x[i:i+1],"log")[0]-old["center"])/old["scale"]
                        terms=np.r_[z*old["weights"],old["bias"]]
                        assert np.isclose(terms.sum(),extra[j])
                        diagnostic[r["source"]]=dict(event=r["event"],x=x[i].tolist(),terms=terms.tolist(),
                                                     delta=extra[j],weights=old["weights"]+[old["bias"]])
                else:
                    r.update(timing_delta=extra[j],group2_delta=delta[i])
            if weights is model: fitted.extend(result)
    metrics=b.summarize(fitted)
    save(J/"pair-oof.json",fitted)
    save(J/"pair-weights.json",models)
    save(J/"pair-results.json",metrics)
    save(J/"attribution.json",diagnostic)
    # Use the unchanged archival scorer with both timing readouts.
    evaluation.HERE=J
    evaluation.MODES=("log","pair")
    (J/"log-weights.json").write_bytes((B2/"log-weights.json").read_bytes())
    arc=evaluation.archive_test()
    save(J/"archive.json",arc)
    assert all(r["log"]==read(B2/"archive.json")[k]["log"] for k,r in arc.items())
    confirmed={b.key(r) for r in read(b.ROOT/"panda-red-timing-audit/physical.json")["windows"] if r["evidence"]=="measured_outside"}
    inside={b.key(r) for r in read(b.ROOT/"panda-red-timing-audit/physical.json")["windows"] if r["sensor_inside"]}
    def summary(mode,records,metrics):
        red=[r for r in records if r["arm"]==1 and r["phase"] in ("move","begin")]
        return dict(starts=sum(r["exact_discrete_request"] for r in red if r["phase"]=="begin"),
                    early=sum(r["pred"][0]==6 for r in red if r["phase"]=="move"),
                    missed_layouts={str(s):sum(r["exact_discrete_request"] for r in red if r["seed"]==s and r["phase"]=="begin") for s in (0,2026111710)},
                    confirmed_move=sum(r["pred"][0]<2 and r["pred"][1]==6 for r in red if b.key(r) in confirmed),
                    estimated_inside_early=sum(r["pred"][0]==6 for r in red if b.key(r) in inside),
                    designated_move=sum(r["pred"][0]<2 for r in red if r["designated"]),
                    archive_ok=all(arc[f"combined-2026112202:e{i}"][mode]["begin_minus_move"]<0 and
                                   arc[f"combined-2026112202:e{i}"][mode]["pred"][:2] in ([0,6],[1,6]) for i in (62,69)))
    prev=read(B2/"log-results.json")["metrics"]
    old=summary("log",reference.values(),prev)
    new=summary("pair",fitted,metrics)
    guards=(new["confirmed_move"]==4 and new["designated_move"]==14 and new["archive_ok"]
            and metrics["original_color_phase"]["blue"]==prev["original_color_phase"]["blue"]
            and all(metrics[k][m]>=prev[k][m] for k in ("original","new_all") for m in ("member_exact","support_exact"))
            and all(metrics[k][m]==0 for k in ("original","new_all") for m in ("move_omission","syntax_invalid")))
    selected="pair" if guards and (new["starts"],-new["early"])>(old["starts"],-old["early"]) else "log"
    save(J/"selection.json",dict(selected=selected,log=old,pair=new,pair_protected=guards,
                                checkpoint=b.sha(J/f"{selected}-weights.json")))
    print(read(J/"selection.json"))
if __name__=="__main__":
    main()
