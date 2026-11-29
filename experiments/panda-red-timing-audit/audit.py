"""Read-only audit of causal public motion windows and archived physical evidence."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
R = ROOT.parent / "panda-red-R33B"
M = ROOT.parent / "panda-members-R32"


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@lru_cache(maxsize=32)
def public(folder, event):
    stem = folder / "decisions" / f"decision-{event:06}"
    obs = read(strpath(stem, "-request.json"))["observation"]
    row = read(stem.with_suffix(".json"))
    with np.load(stem.with_suffix(".npz")) as archive:
        arrays = [archive[k].astype(float) for k in ("state", "control_target", "ee")]
    assert obs["sim_step"] == row["observation_step"] and obs["sim_time"] == row["observation_time"]
    return obs, row, arrays


def strpath(stem, suffix):
    return stem.parent / (stem.name + suffix)


def public_features(folder, i):
    frames = [public(folder, t) for t in range(i - 2, i + 1)]
    output = []
    for arm in range(3):
        f = {}
        for k, (obs, _, (state, target, ee)) in enumerate(frames):
            q = state.reshape(3, 8)[arm, :7]
            err = target.reshape(3, 8)[arm, :7] - q
            f[f"f{k}_tracking_rad"] = float(np.linalg.norm(err))
            f[f"f{k}_tracking_each_rad"] = err.tolist()
            f[f"f{k}_grip_error"] = float((target-state).reshape(3,8)[arm,7])
            if k:
                old, prev, (old_q, _, wrist) = frames[k-1]
                dt = obs["sim_time"] - old["sim_time"]
                feedback = obs["previous_result"]
                assert feedback["executed_steps"] == obs["sim_step"] - old["sim_step"]
                assert feedback["accepted"] == prev["returned_accepted"]
                assert prev["end_step"] == obs["sim_step"]
                d = 1000 * (ee[arm,:3] - wrist[arm,:3])
                dq = q - old_q.reshape(3,8)[arm,:7]
                quat = ee[arm,3:]
                quat0 = wrist[arm,3:]
                cos_half = abs(np.dot(quat, quat0)) / (np.linalg.norm(quat)*np.linalg.norm(quat0))
                angle = 2 * np.arccos(np.clip(cos_half,0,1))
                prefix = f"t{k}_"
                for key, value in dict(dt_s=dt, wrist_mm=np.linalg.norm(d), dz_mm=d[2],
                                       joint_rad=np.linalg.norm(dq), rotation_rad=angle).items():
                    f[prefix+key] = float(value)
                f[prefix+"dxyz_mm"] = d.tolist()
                f[prefix+"dq_rad"] = dq.tolist()
                for source, dest in [("wrist_mm","wrist_mm_s"),("dz_mm","vz_mm_s"),("joint_rad","joint_rad_s"),("rotation_rad","rotation_rad_s")]:
                    f[prefix+dest] = f[prefix+source]/dt if dt>0 else None
                if dt==0:
                    assert not d.any() and not dq.any()
        output.append(f)
    history = []
    for j in (i-2,i-1,i):
        obs = public(folder,j)[0]
        receipt = obs["previous_result"]
        last = public(folder,j-1)[1]
        payload = last["payload"]
        assert last["end_step"] == obs["sim_step"]
        code = (receipt.get("reason") or {}).get("code")
        kind = payload.get("action_type") if payload["kind"]=="move" else payload["requests"][0]["op"]
        previous_target_held = False
        if kind=="qpos":
            target = public(folder,j-1)[2][1].reshape(3,8)[1,:7]
            cmd = np.array(payload["action"]).reshape(3,8)[1,:7]
            previous_target_held = bool(np.allclose(cmd,target,rtol=0,atol=1e-7))
        history.append(dict(kind=kind,steps=receipt["executed_steps"],accepted=receipt["accepted"],
                            safety_abort=receipt["safety_abort"],code=code,held_drive_target=previous_target_held))
    return output, history


def probe(rows, settings):
    # Exploratory fixed linear discrimination, train on the six other layouts.
    # No object, step index, absolute time, geometry bin, source or label-derived feature.
    y = np.array([r["phase"]=="begin" for r in rows])
    x = []
    for row in rows:
        f = row["arms"][1]
        h = row["history"]
        vec = []
        if "motion" in settings:
            for k in (1,2):
                for key in ("wrist_mm","dz_mm","joint_rad","rotation_rad","wrist_mm_s","vz_mm_s","joint_rad_s","rotation_rad_s"):
                    v = f[f"t{k}_{key}"]
                    vec.append(0 if v is None else np.sign(v)*np.log1p(abs(v)))
                vec.append(int(f[f"t{k}_dt_s"]==0))
            vec += [np.log1p(1000*f[f"f{k}_tracking_rad"]) for k in range(3)]
        if "receipt" in settings:
            for rec in h:
                vec += [np.log1p(rec["steps"]), int(rec["accepted"]), int(rec["safety_abort"]), int(rec["code"] is not None)]
        if "request" in settings:
            for rec in h:
                vec += [int(rec["kind"]==key) for key in ("qpos","ee","begin_release")]
                vec.append(int(rec["held_drive_target"]))
        x.append(vec)
    x = np.array(x)
    seeds = np.array([r["seed"] for r in rows])
    score = np.empty(len(y))
    for seed in np.unique(seeds):
        train = seeds!=seed
        sc = StandardScaler().fit(x[train])
        model = LogisticRegression(C=1., class_weight="balanced",max_iter=1000,random_state=42)
        model.fit(sc.transform(x[train]),y[train])
        score[~train] = model.decision_function(sc.transform(x[~train]))
    for r, s in zip(rows,score):
        r.setdefault("probe",{})[settings] = float(s)
    def metrics(idx):
        a=np.array(idx)
        if not a.any(): return {}
        t=y[a]; s=score[a]
        return dict(n=int(a.sum()),moves=int((~t).sum()),starts=int(t.sum()),
                    early=int((~t & (s>=0)).sum()),correct_start=int((t & (s>=0)).sum()),
                    auc=round(roc_auc_score(t,s),4) if t.any() and not t.all() else None)
    pairs=[(next(i for i,r in enumerate(rows) if r["source"]==n and r["last_move"]),
            next(i for i,r in enumerate(rows) if r["source"]==n and r["phase"]=="begin")) for n in sorted({r["source"] for r in rows})]
    return dict(all=metrics([True]*len(y)),near=metrics([r["near"] for r in rows]),
                pairs_ranked=sum(int(score[b]>score[a]) for a,b in pairs),
                pairs_both=sum(int(score[a]<0<=score[b]) for a,b in pairs),
                families={c:metrics([r["family"]==c for r in rows]) for c in ("original","xy","high")},
                folds={str(s):metrics(seeds==s) for s in np.unique(seeds)})


def main():
    measured={(r["source"],r["event"]):r for r in read(R/"error-bands.json")["details"] if r["group"]=="group2"}
    raw=read(R/"group2-oof.json")
    cases=defaultdict(list)
    for r in raw:
        if r["arm"]==1 and r["phase"] in ("move","begin"):
            cases[r["source"]].append(r)
    folders={read(p)["source"]:p.parent for p in R.glob("red-*/verdict.json") if read(p)["passed"]}
    rows=[]
    for name, group in sorted(cases.items()):
        if name not in folders:
            folders[name]=M/read(M/"cache"/(name+".json"))["folder"]
        folder=folders[name]
        begin,=[r["event"] for r in group if r["phase"]=="begin"]
        last=max(r["event"] for r in group if r["phase"]=="move")
        for j in range(last+1,begin):
            rr=public(folder,j)[1]
            assert not (rr["payload"]["kind"]=="move" and rr["returned_accepted"])
        known={}
        if name.startswith("red-"):
            v=read(folder/"verdict.json")
            for tag in ("checkpoint_physics","release_physics"):
                d=v[tag]
                known[d["step"]]=dict(gap_mm=d["gap_mm"],xy_mm=d["xy_mm"],source=tag)
        for r in group:
            i=r["event"]
            obs,decision,_=public(folder,i)
            assert decision["positive_label"]
            if i==begin:
                assert decision["payload"]["requests"][0]["op"]=="begin_release"
            step=obs["sim_step"]
            f,h=public_features(folder,i)
            g=measured[name,i]
            truth=known.get(step)
            # A rejected actual start with no intervening physical step gives a same-state observation.
            for j in range(i-1,-1,-1):
                old=public(folder,j)[1]
                if old["observation_step"]!=step: break
                p=old["payload"]
                if (not old["returned_accepted"] and old["end_step"]==step and p.get("requests")==[
                        dict(arm="arm_1",op="begin_release",object="block_1",support="block_0")]):
                    why=obs["previous_result"].get("reason") if j==i-1 else public(folder,j+1)[0]["previous_result"].get("reason")
                    if why and "gap_m" in why:
                        truth=dict(gap_mm=why["gap_m"]*1000,xy_mm=None,source="same_step_zero_rejection",event=j)
            rows.append(dict(source=name,seed=r["seed"],event=i,step=step,phase=r["phase"],
                             family=r["class"] or "original",last_move=i==last,
                             near=abs(g["gap_mm"])<=1,estimated_gap=g["gap_mm"],estimated_xy=g["xy_mm"],
                             gt=truth,early=r["phase"]=="move" and r["pred"][0]==6,
                             packet=r["pred"],arms=f,history=h))
    assert len(rows)==141 and len(cases)==21 and sum(r["early"] for r in rows)==49
    metrics={s:probe(rows,s) for s in ["motion","receipt","request","motion+receipt","motion+receipt+request"]}
    save("windows.json",rows)
    save("probes.json",metrics)
    for s,table in metrics.items():
        print(s,table["all"],table["near"],table["pairs_ranked"],table["pairs_both"])
    for cat in ["original","xy","high"]:
        early=[r for r in rows if r["early"] and r["family"]==cat]
        print(cat,len(early),Counter("unknown" if not r["gt"] else r["gt"]["source"] for r in early),
              Counter("outside" if not -1<=r["estimated_gap"]<=.3 else "inside" for r in early))

if __name__=="__main__":
    main()
