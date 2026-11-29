"""Reconstruct R32/R33A inference inputs, then attach actually accepted teacher labels.

Run "original" for the frozen 287-window supplement. Run "new" repeatedly as physical
collection admits new runs; "verify" closes the cache only after all 14 are present.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

J = Path(__file__).resolve().parent
B = J.parent
R = B / "panda-members-R32"
CACHE = J / "cache"
SEEDS = {0, 2026111701, 2026111704, 2026111707, 2026111710, 2026111712, 2026111714}
sys.path.insert(0, str(B / "panda-rgbd-R30BC"))
from geometry import CAMS, extract, metric
from clean_baseline import clean, encode_observation, feedback_vector, heads, prior
from study import COL, Residual
from policy.robofactory_dp_panda.codec import encode_payload

def module(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

public_feature = module("r33a_public", B/"panda-public-R33A-TF/public_features.py").feature
prev_feature = module("r33a_heads", B/"panda-public-R33A-TF/heads.py").pending_history
r31 = module("r31_readout", B/"panda-continue-R31/readout.py")
sensor = module("r30d_sensor", B/"panda-rgbd-R30D/sensor.py")

def read(p):
    return json.loads(p.read_text())

def sha(p):
    digest = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda: f.read(1048576), b""):
            digest.update(data)
    return digest.hexdigest()

def save(p, data):
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(p)

def write_pair(name, rows, xyz, audit):
    grid = np.stack(xyz)
    assert grid.dtype == np.float32 and grid.shape == (len(rows), 3, 5, 16, 16)
    dest = CACHE/(name+".npz")
    with dest.with_suffix(".npz.partial").open("wb") as out:
        np.savez_compressed(out, xyz=grid)
    dest.with_suffix(".npz.partial").replace(dest)
    save(CACHE/(name+".json"), dict(records=rows, npz_sha256=sha(dest), **audit))

class Frozen:
    def __init__(self):
        paths = [B/"panda-takeover-R26/trained.pt", B/"panda-rgbd-R30D/fusion.pt",
                 B/"panda-continue-R31/readout.json"]
        self.hashes = [sha(p) for p in paths]
        assert self.hashes == read(R/"cache/blue-00.json")["weights"]
        self.net = prior.load_checkpoint(paths[0],"cuda")[0].eval()
        self.fusion = Residual().eval()
        self.fusion.load_state_dict(torch.load(paths[1], map_location="cpu", weights_only=True))
        w = read(paths[2])
        self.w, self.b = np.asarray(w["weights"]), w["bias"]
        self.z0 = read(B/"panda-depth-pilot-R30/metrics.json")["z_reference_world_mm"]
        assert self.z0 == sensor.TABLE_Z_MM

class Trajectory:
    def __init__(self, folder):
        self.folder = folder
        self.read_row = lru_cache(maxsize=14)(self._row)
        self.public = lru_cache(maxsize=14)(self._public)
        self.encoded = lru_cache(maxsize=3)(self._encoded)

    def file(self, i, suffix):
        return self.folder/"decisions"/f"decision-{i:06}{suffix}"

    def _row(self, i):
        row = read(self.file(i,".json"))
        assert row["index"] == i
        return row

    def _public(self,i):
        obs = clean(read(self.file(i,"-request.json"))["observation"])
        reason = (obs.get("previous_result") or {}).get("reason")
        assert reason is None or set(reason) == {"code"}
        assert self.read_row(i)["observation_step"] == obs["sim_step"]
        return obs

    def _encoded(self,i):
        obs = self.public(i)
        with np.load(self.file(i,".npz"),allow_pickle=False) as rgb:
            frames = {cam:rgb[cam] for cam in CAMS}
            assert all(a.dtype == np.uint8 and a.shape[-1] == 3 for a in frames.values())
            x = encode_observation(dict(obs, images=frames, state=rgb["state"],
                                   ee=rgb["ee"], control_target=rgb["control_target"]),True,"matrix6d")
        assert x["low"][-3] == 0
        return x

    def geometry(self,i,z0):
        obs = self.public(i)
        frame = self.folder/f"frame-{i}.npz"
        empty = self.folder/f"empty-{i}.npz"
        stamp = self.folder/f"sensor-{i}.json"
        alignment = read(stamp)
        assert alignment["event"] == i and alignment["sim_step"] == obs["sim_step"]
        assert alignment["sim_time"] == obs["sim_time"]
        assert self.folder/alignment["rgb"] == self.file(i,".npz")
        assert self.folder/alignment["depth"] == frame and self.folder/alignment["empty"] == empty
        with np.load(frame,allow_pickle=False) as a:
            for cam in CAMS:
                z, valid = a[cam+"_depth"], a[cam+"_valid"]
                assert z.dtype == np.float32 and valid.dtype == bool and z.shape == valid.shape
                assert np.all(z[valid]>0) and np.isfinite(z[valid]).all()
                assert a[cam+"_K"].shape == (3,3) and a[cam+"_E"].shape in ((3,4),(4,4))
            online = sensor.project(a,obs["goal_xy_m"])
        grid, counts, overlaps = extract(frame,empty,obs["goal_xy_m"],z0)
        assert np.isfinite(grid).all() and sum(counts.values()) > 0 and np.array_equal(grid,online)
        files = [frame,empty,stamp,self.file(i,".npz"),self.file(i,"-request.json")]
        log = dict(event=i, step=obs["sim_step"],points_by_camera=counts,
                   overlapping_table_surface_mm={k:metric(v) for k,v in overlaps.items()},
                   input_sha256={str(p.relative_to(self.folder)):sha(p) for p in files})
        return grid,log

    def infer(self,i,xyz,frozen):
        frames = [self.encoded(t) for t in range(i-2,i+1)]
        assert feedback_vector(self.public(i-3))[-1] == 0
        inputs = {k:torch.from_numpy(np.stack([r[k] for r in frames])).cuda() for k in frames[0]}
        inputs["low"] = (inputs["low"]-frozen.net.low_center)/frozen.net.low_scale
        hist = heads.History()
        for j in range(max(0,i-8),i):
            r = self.read_row(j)
            hist.append(*heads.fields(r["payload"]),r["feedback"])
        scores = prior.logits(frozen.net,frozen.net.encoder(inputs),hist.vector())
        base = np.asarray(scores["selected"],np.float32)
        base[COL] += frozen.fusion.out(frozen.fusion.encoder(torch.from_numpy(xyz[None])))[0].numpy()
        obs, prev = self.public(i), self.public(i-1)
        step = obs["sim_step"]
        assert self.read_row(i-1)["end_step"] == step == obs["previous_result"]["sim_step"]
        cond = r31.features(obs)
        final = r31.apply(base,cond,frozen.w,frozen.b)
        current = public_feature(int(final.argmax()),obs["contact"],obs["previous_result"])
        previous = prev_feature(prev["contact"]["pending"])
        assert current.shape == (27,) and len(previous) == 8 and cond.shape == (13,)
        return dict(action_pre=base.tolist(), action=final.tolist(), r31=cond.tolist(),
                    public=current.tolist(),prev_pending=previous,estimated_ticks=scores["ticks"])

    def label(self,i):
        r = self.read_row(i)
        fb = r["feedback"]
        assert r["returned_accepted"] and fb["accepted"] and not fb["safety_abort"] and fb["executed_steps"]>0
        label = encode_payload(r["payload"])
        def mask(v):
            return sum(1<<a for a,x in enumerate(v) if x)
        return dict(kind=label["kind"],member=mask(label["members"]),support=mask(label["support"]),ticks=label["duration"])

def original(frozen):
    checked = read(R/"verification.json")["paired_files"]
    records, grids, parity = [], [], []
    for case in read(R/"inventory.json"):
        name = case["name"]
        p = R/"cache"/(name+".json")
        assert all(sha(p.with_suffix(suffix)) == checked[name][suffix] for suffix in (".json",".npz"))
        meta = read(p)
        assert meta["weights"] == frozen.hashes
        source = Trajectory(R/meta["folder"])
        assert read(source.folder/"decisions/session.json")["layout"]["layout_seed"] == case["seed"] in SEEDS
        with np.load(p.with_suffix(".npz")) as saved:
            xyz = saved["xyz"]
        assert len(meta["records"]) == len(xyz)
        for r,window in zip(meta["records"],xyz):
            i = r["event"]
            f = source.infer(i,window,frozen)
            target = source.label(i)
            assert all(target[k]==r[k] for k in target)
            delta = float(abs(np.array(f["action"])-r["action"]).max())
            assert delta <= 5e-5 and f["estimated_ticks"]==r["estimated_ticks"]
            assert f["r31"][:9] == r["pending"] and np.argmax(f["action"]) == np.argmax(r["action"])
            parity.append(delta)
            row = {k:r[k] for k in ("source","event","seed","arm","phase")}
            records.append(dict(row,**f,**target,designated=False,**{"class":None}))
            grids.append(window)
        print(name,len(records),max(parity),flush=True)
    keys = [(r["source"],r["event"]) for r in records]
    digest = hashlib.sha256(repr(keys).encode()).hexdigest()
    assert len(records) == len(set(keys)) == 287 and digest == read(R/"scores.json")["row_sha256"]
    write_pair("original",records,grids,dict(source_pair_hashes=checked, frozen_sha256=frozen.hashes,
               row_sha256=digest, max_post_r31_delta=max(parity),exact_post_r31_rows=parity.count(0)))

def added(path,frozen):
    v = read(path)
    name,seed,category = v["source"],v["seed"],v["class"]
    assert v["passed"] and seed in SEEDS and category in ("xy","high")
    tr = Trajectory(path.parent)
    assert read(tr.folder/"decisions/session.json")["layout"]["layout_seed"] == seed
    goals = {int(i):phase for i,phase in v["goals"].items()}
    designated = int(v["designated_event"])
    begin, = [i for i,phase in goals.items() if phase=="begin"]
    assert designated<begin and goals[designated]=="move"
    assert goals[begin+1]=="p100" and goals[begin+2]=="p200"
    for i in range(designated,begin):
        if tr.read_row(i)["returned_accepted"] and tr.read_row(i)["payload"]["kind"] == "move":
            assert goals[i]=="move"
    frame_ids = sorted({j for i in goals for j in range(i-2,i+1)})
    frames, evidence = {}, []
    for i in frame_ids:
        g,log = tr.geometry(i,frozen.z0)
        frames[i] = g
        evidence.append(log)
    records, xyz, labels = [], [], {}
    for i,phase in sorted(goals.items()):
        window = np.stack([frames[j] for j in range(i-2,i+1)])
        inputs = tr.infer(i,window,frozen)
        target = tr.label(i)
        assert target["kind"] in {"move":(0,1),"begin":(6,),"p100":(7,),"p200":(7,)}[phase]
        if phase!="move":
            assert target["member"] == target["support"] == 2
        if phase in ("p100","p200"):
            assert tr.public(i)["contact"]["pending"] == dict(kind="release",arms=["arm_1"],budget=300,cursor=int(phase[1:]))
        else:
            assert tr.public(i)["contact"]["pending"] is None
        records.append(dict(source=name,seed=seed,arm=1,phase=phase,event=i,**inputs,**target,
                            designated=i==designated,**{"class":category}))
        xyz.append(window)
        labels[str(i)] = sha(tr.file(i,".json"))
    write_pair(name,records,xyz,dict(folder=path.parent.name,verdict_sha256=sha(path),
               frozen_sha256=frozen.hashes,source_frames=evidence,label_receipt_sha256=labels))
    print(name,len(records),flush=True)

def verify_admission(folder,v):
    """Independently recount held-out physics after input/label construction."""
    def receipt(i):
        return read(folder/"decisions"/f"decision-{i:06}.json")
    cp = v["checkpoint_physics"]
    begin = v["release_physics"]
    assert cp["step"] == receipt(v["designated_event"])["observation_step"]
    assert begin["step"] == receipt(v["first_release"])["observation_step"]
    assert cp["states"] == begin["states"] == ["FREE","HELD","HELD"]
    if v["class"]=="xy":
        assert 40<=cp["xy_mm"]<=70 and abs(cp["gap_mm"])<=2
    else:
        assert cp["xy_mm"]<=10 and 25<=cp["gap_mm"]<=50
    path = folder/"stable-evidence.json.gz"
    with gzip.open(path,"rt") as stream:
        trace = json.load(stream)
    run = best = 0
    previous = None
    for f in trace:
        vel = np.asarray(f["velocities"])
        stable = (f["states"]==["FREE","FREE","HELD"] and abs(f["gap_mm"])<=1
                  and abs(f["blue_gap_mm"])<=1 and f["xy_mm"]<25
                  and np.all(np.linalg.norm(vel[:,:3],axis=1)<.005)
                  and np.all(np.linalg.norm(vel[:,3:],axis=1)<.1))
        assert stable == f["stable"] and f["step"]>=begin["step"]
        assert previous is None or previous <= f["step"]
        run = (run+1 if previous is not None and previous+1==f["step"] else 1) if stable else 0
        previous = f["step"]
        best = max(run,best)
    assert best == v["red_on_blue_stable_steps"] and best>=100
    return dict(stable_steps=best,evidence_sha256=sha(path))

def verify():
    cache = sorted(CACHE.glob("red-*.json"))
    assert len(cache)==14
    orig = read(CACHE/"original.json")
    assert orig["npz_sha256"] == sha(CACHE/"original.npz") and len(orig["records"]) == 287
    pairs,keys,files = set(),set(),{}
    fold, physical = {}, {}
    for p in cache:
        m = read(p)
        rows = m["records"]
        v = J/m["folder"]/"verdict.json"
        pair = (rows[0]["seed"],rows[0]["class"])
        verdict = read(v)
        assert pair not in pairs and sha(v)==m["verdict_sha256"] and verdict["passed"]
        physical[p.stem] = verify_admission(v.parent,verdict)
        assert m["npz_sha256"] == sha(p.with_suffix(".npz"))
        with np.load(p.with_suffix(".npz")) as a:
            assert a["xyz"].shape==(len(rows),3,5,16,16) and a["xyz"].dtype==np.float32
        assert sum(r["designated"] and r["kind"] in (0,1) for r in rows)==1
        assert Counter(r["phase"] for r in rows).keys()=={"move","begin","p100","p200"}
        for r in rows:
            key = (r["source"],r["event"])
            assert key not in keys and (r["seed"],r["class"])==pair and r["source"]==p.stem
            keys.add(key)
        pairs.add(pair)
        fold.setdefault(pair[0],[]).append(p.stem)
        files[p.stem] = {".json":sha(p),".npz":m["npz_sha256"]}
    assert pairs == {(seed,c) for seed in SEEDS for c in ("xy","high")}
    files["original"] = {".json":sha(CACHE/"original.json"),".npz":orig["npz_sha256"]}
    save(J/"prepare-verification.json",dict(original=287,added=len(keys),fold_sources=fold,
         paired_files=files,physical_recounts=physical,original_max_post_r31_delta=orig["max_post_r31_delta"]))

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("new","original","verify"))
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    if args.mode=="verify":
        verify()
    elif args.mode=="original":
        original(Frozen())
    else:
        frozen = None
        seen = set()
        for p in sorted(J.glob("red-*/verdict.json")):
            v = read(p)
            if not v["passed"]:
                continue
            name = v["source"]
            assert name not in seen
            seen.add(name)
            if (CACHE/(name+".json")).exists():
                assert read(CACHE/(name+".json"))["verdict_sha256"] == sha(p)
                continue
            if frozen is None:
                frozen = Frozen()
            added(p,frozen)

if __name__=="__main__":
    main()
