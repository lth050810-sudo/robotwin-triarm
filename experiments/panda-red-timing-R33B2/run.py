"""Offline only; freeze the source fold model before fitting its small timing correction."""
import sys
from pathlib import Path

import numpy as np
import torch

from timing import features, fit, predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT/"panda-red-R33B"
sys.path.insert(0,str(R))
from fit_model import balanced_weights
from fit_offline import (eligible, frozen_heads, gates, infer, load_inputs, load_model, predict_delta,
                         read, save, sha, summarize, training_ids)

MODES = ("linear","log")


def key(r):
    return r["source"],r["event"]


def inputs(rows):
    r32 = ROOT/"panda-members-R32"
    folders = {read(p)["source"]:p.parent for p in R.glob("red-*/verdict.json") if read(p)["passed"]}
    x = np.zeros((len(rows),5))
    active = np.array([eligible(r["public"],r["prev_pending"]) for r in rows])
    for i in np.flatnonzero(active):
        r = rows[i]
        src, event = key(r)
        if src not in folders:
            folders[src] = r32/read(r32/"cache"/(src+".json"))["folder"]
        x[i] = features(folders[src]/"decisions",event)
    assert active.sum()==141
    return x, active


def core_delta(xyz, active, fold, expected_hash):
    path = R/"weights/group2"/f"{fold}.pt"
    assert sha(path)==expected_hash
    net = load_model(path).requires_grad_(False)
    return np.array([float(predict_delta(net,xyz[i:i+1])[0]) if use else 0.
                     for i,use in enumerate(active)])


def verify(rows, baseline, fitted):
    for r,b,n in zip(rows,baseline,fitted,strict=True):
        assert key(r)==key(b)==key(n)
        if not b["gate"]:
            assert b==n
        if b["pred"][0]==n["pred"][0]:
            for k in ("pred","member_scores","support_scores"):
                assert b[k]==n[k]


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    layouts = read(R/"protocol.json")["training_layouts"]
    old = read(R/"group2-results.json")
    reference = {key(r):r for r in read(R/"group2-oof.json")}
    rows,xyz,hashes = load_inputs(layouts)
    assert hashes==old["inputs"]
    x,active = inputs(rows)
    params = read(ROOT/"panda-continue-R31/readout.json")
    output = {mode:[] for mode in MODES}
    models = {mode:{} for mode in MODES}
    folds = {mode:{} for mode in MODES}
    for fold in [*layouts,"all"]:
        tr = training_ids(rows,fold)
        train = [rows[i] for i in tr]
        layout_set = sorted({r["seed"] for r in train})
        assert fold not in layout_set and len(layout_set)==(7 if fold=="all" else 6)
        weight_hash = (read(R/"group2-refit.json")["sha256"] if fold=="all" else
                       old["folds"][str(fold)]["weight_sha256"])
        d = core_delta(xyz,active,fold,weight_hash)
        pre = np.array([r["action_pre"][:8] for r in train],dtype=np.float32)
        pre[:,6] = pre[:,6].astype(float)+d[tr]
        margin = pre[:,6].astype(float)-pre[:,:6].max(1)
        continuation = np.array([r["r31"] for r in train]) @ params["weights"]+params["bias"]
        assert np.all(continuation<0)
        ids = [i for i,r in enumerate(rows) if r["seed"]==fold]
        if ids:
            test = [rows[i] for i in ids]
            heads = frozen_heads(fold)
            base = infer(test,d[ids],heads,params)
            summarize(base)
            assert base==[reference[key(r)] for r in test]
        for mode in MODES:
            model = fit(mode,x[tr],margin,np.array([r["kind"] for r in train]),balanced_weights(train).numpy())
            model.update(group2_sha256=weight_hash,training_layouts=layout_set)
            models[mode][str(fold)] = model
            if ids:
                extra = np.where(active[ids],predict(model,x[ids]),0.)
                fitted = infer(test,d[ids]+extra,heads,params)
                folds[mode][str(fold)] = summarize(fitted)
                verify(test,base,fitted)
                for row,delta,g in zip(fitted,extra,d[ids],strict=True):
                    row.update(timing_delta=float(delta),group2_delta=float(g))
                output[mode].extend(fitted)
    for mode in MODES:
        assert len(output[mode])==len(reference)==428
        result = summarize(output[mode])
        save(HERE/f"{mode}-weights.json",models[mode])
        save(HERE/f"{mode}-oof.json",output[mode])
        save(HERE/f"{mode}-results.json",dict(metrics=result,folds=folds[mode],gates=gates(result,old["baseline"])))
    print("Group2 zero-correction reproduced exactly on all 428 OOF packets; 287 inactive unchanged.")

if __name__=="__main__":
    main()
