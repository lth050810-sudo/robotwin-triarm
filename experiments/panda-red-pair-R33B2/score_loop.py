"""Post-run physical scoring and per-request audit against the deployed heads."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"panda-public-R33A-TF"))
from adapter import Deployed
sys.path.insert(0, str(ROOT / "panda-rgbd-R30D"))
from score import compare, log, paired, read, stream
sys.path.insert(0, str(ROOT / "panda-continue-R31"))
from readout import apply


def main():
    model = Deployed()
    continuation = read(ROOT / "panda-continue-R31/readout.json")
    prefix = paired.rows(ROOT / paired.PROTOCOL["prefix"] / "retest")
    results = {}
    for seed in range(2026112201, 2026112205):
        run = HERE / f"combined-{seed}"
        ref = ROOT / "panda-continue-R31" / f"R31-{seed}"
        d = run / "retest"
        terminal = read(d / "result.json")["terminal"]
        summary = paired.score(run)
        records = paired.rows(d)
        heads = log(run / "heads.jsonl")
        residual = {v["event"]:v for v in log(run / "residual.jsonl")}
        scene = read(d / "decisions/session.json")["layout"]
        steps = {row["step"] for row in summary["decisions"]}
        geometry = {}
        for frame in stream(d,min(steps),max(steps)) if steps else []:
            if frame["step"] not in steps:
                continue
            poses = np.array(frame["poses"])
            half = np.array(scene["configuration"]["cube_half_size_m"])
            radius = np.abs(poses[:,2,:3]) @ half
            z = poses[:,2,3]
            gaps = z - radius - np.r_[scene["configuration"]["table_surface_z_m"], (z+radius)[:2]]
            xy = np.linalg.norm(poses[:,:2,3]-np.vstack([scene["stack_xy"],poses[:2,:2,3]]),axis=1)
            geometry[frame["step"]] = dict(gaps_mm=(1000*gaps).tolist(), errors_xy_mm=(1000*xy).tolist())
        for row in summary["decisions"]:
            i = row["event"]
            h = heads[i]
            observed = np.load(run / "grids" / f"{i}.feedback.npy")
            action = apply(np.array(residual[i]["scores"],np.float32), observed,
                           np.asarray(continuation["weights"]),continuation["bias"])
            assert np.array_equal(action,h["selection_logits"])
            prediction = dict(kind=row["kind"])
            checks = h.copy()
            model.update(run,i,prediction,checks)
            assert row["members"] == prediction["members"].tolist() and row["support"] == prediction["support"].tolist()
            assert np.allclose(checks["r33_member"], h["r33_member"], atol=1e-5)
            row.update(**geometry[row["step"]], action_scores=h["selection_logits"],
                       member_scores=h["r33_member"],support_scores=h["r33_support"])
            if i < len(records):
                row["executed_steps"] = records[i]["feedback"]["executed_steps"]
        first = summary.get("first_accepted")
        stable = 0 if first is None else paired.blue(d,records[first]["observation_step"], records[-1]["end_step"],teacher=True)["stable_steps"]
        results[seed] = dict(prefix=compare(ref,run,prefix),blue_stable_steps=stable,
                             terminal=terminal, summary=summary)
    (HERE/"closed-loop.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
