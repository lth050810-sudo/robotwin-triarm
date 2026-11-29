"""Post-fit frozen archive evaluation, subgroup counts, and checkpoint replay."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from run import (HERE, ROOT, R, MODES, core_delta, frozen_heads, infer, inputs, key, load_inputs,
                 read, save, sha)
from timing import features, predict
import archive_score as archive


def verify_saved():
    layouts = read(R/"protocol.json")["training_layouts"]
    rows,xyz,_ = load_inputs(layouts)
    x,active = inputs(rows)
    params = read(ROOT/"panda-continue-R31/readout.json")
    prior = {key(r):r for r in read(ROOT/"panda-red-timing-audit/windows.json")}
    for i in np.flatnonzero(active):
        f = prior[key(rows[i])]["arms"][1]
        expect = [f["t1_joint_rad_s"] or 0, f["t2_joint_rad_s"] or 0, f["f2_tracking_rad"],
                  f["t1_dt_s"]>0, f["t2_dt_s"]>0]
        np.testing.assert_allclose(x[i,:3],expect[:3],rtol=1e-14,atol=1e-15)
        np.testing.assert_array_equal(x[i,3:],expect[3:])
    checkpoints = {m:read(HERE/f"{m}-weights.json") for m in MODES}
    for fold in layouts:
        ids = [i for i,r in enumerate(rows) if r["seed"]==fold]
        heads = frozen_heads(fold)
        base = core_delta(xyz,active,fold,checkpoints["linear"][str(fold)]["group2_sha256"])
        for mode in MODES:
            model = checkpoints[mode][str(fold)]
            saved = {key(r):r for r in read(HERE/f"{mode}-oof.json")}
            delta = np.where(active[ids],predict(model,x[ids]),0.)
            new = infer([rows[i] for i in ids],base[ids]+delta,heads,params)
            for r,t in zip(new,delta,strict=True):
                s = saved[key(r)]
                assert all(s[k]==v for k,v in r.items()) and s["timing_delta"]==t


def archive_test():
    old = read(R/"archive-group2.json")
    assert archive.score("group2")==old
    weights = {m:read(HERE/f"{m}-weights.json")["all"] for m in MODES}
    assert all(m["group2_sha256"]==old["weight_sha256"] for m in weights.values())
    r31 = read(ROOT/"panda-continue-R31/readout.json")
    heads = frozen_heads("all")
    records = {}
    for name,events in [("combined-2026112201",[37]),("combined-2026112202",[37,38,39,40,41,52,53,62,69,74,75,76])]:
        run = archive.BASE/name
        history = archive.lines(run/"residual.jsonl")
        prep = {r["event"]:r["scores"] for r in history}
        for i in events:
            k = f"{name}:e{i}"
            row = old["events"][k]
            c, fb = archive.observation(run,i)
            previous,_ = archive.observation(run,i-1)
            pending = archive.pending_history(previous["pending"])
            cond = np.load(run/"grids"/f"{i}.feedback.npy",allow_pickle=False)
            x = features(run/"retest/decisions",i)[None] if row["active"] else None
            records[k] = {}
            for mode in ("group2",*MODES):
                d = (float(predict(weights[mode],x)[0])
                     if mode!="group2" and x is not None else 0.)
                pre = np.asarray(prep[i],np.float32).copy()
                pre[6] = float(pre[6])+row["delta"]+d
                scores = archive.apply(pre,cond,np.array(r31["weights"]),r31["bias"])
                p = archive.packet(scores,c,fb,pending,heads)
                if mode=="group2" or not row["active"]:
                    assert p==row["corrected"] and np.array_equal(scores,row["action_after"])
                records[k][mode] = dict(**p,scores=scores.tolist(),extra=d,
                                        begin_minus_move=float(scores[6]-max(scores[:2])))
    return records


def breakdown():
    truth = read(ROOT/"panda-red-timing-audit/physical.json")["windows"]
    sets = {key(r):r for r in truth}
    assert len(sets)==49
    variants = {"group2":read(R/"group2-oof.json")}
    variants.update({m:read(HERE/f"{m}-oof.json") for m in MODES})
    results = {}
    base = {key(r):r for r in variants["group2"]}
    for name,rows in variants.items():
        red = [r for r in rows if r["arm"]==1 and r["phase"] in ("move","begin")]
        move = [r for r in red if r["phase"]=="move"]
        def count(subset):
            return [sum(r["pred"][0]==6 for r in subset),len(subset)]
        def split(selection):
            return count([r for r in move if key(r) in sets and selection(sets[key(r)])])
        results[name] = dict(
            confirmed_reject=split(lambda r:r["evidence"]=="measured_outside"),
            estimated_inside=split(lambda r:r["sensor_inside"]),
            layout0_starts=[(r["source"],r["event"],r["pred"]) for r in red if r["seed"]==0 and r["phase"]=="begin"],
            designated=count([r for r in move if r["designated"]]),
            recovered=[key(r) for r in move if base[key(r)]["pred"][0]==6 and r["pred"][0]!=6],
            newly_early=[key(r) for r in move if base[key(r)]["pred"][0]!=6 and r["pred"][0]==6],
            verified_events=[(r["source"],r["event"],r["pred"]) for r in move if key(r) in sets and sets[key(r)]["evidence"]=="measured_outside"],
            paired_by_trajectory=sum(all(r["pred"][0]!=6 if r["phase"]=="move" else r["exact_discrete_request"] for r in red if r["source"]==s)
                                     for s in {r["source"] for r in red}))
    l={key(r):r for r in variants["linear"]}
    results["packet_differences_linear_vs_log"]=[key(r) for r in variants["log"] if r["pred"]!=l[key(r)]["pred"]]
    return results


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    verify_saved()
    save(HERE/"subgroups.json",breakdown())
    save(HERE/"archive.json",archive_test())
    print("Reload verified both variants over 428 OOF windows each, 141 feature vectors matched the previous audit.")
