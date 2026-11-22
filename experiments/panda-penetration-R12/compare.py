"""Match blue-block pre-action geometry, then compare relative joint commands."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "dp20-red-6iUIzN"))
from audit import stream

def read(path):
    return json.loads(path.read_text())

def decisions(folder):
    return [read(p) for p in sorted((folder / "decisions").glob("decision-*.json"))
            if not p.name.endswith("-request.json")]

def compare_rows(folder, rows):
    layout = read(folder / "decisions/session.json")["layout"]
    steps = {r[k] for r in rows for k in ("observation_step", "end_step")}
    frames = {}
    for f in stream(folder, min(steps), max(steps)):
        if f["step"] in steps:
            m = np.asarray(f["poses"][0])
            conf = layout["configuration"]
            gap = m[2, 3] - abs(m[2, :3]) @ conf["cube_half_size_m"] - conf["table_surface_z_m"]
            frames[f["step"]] = (1000 * np.r_[m[:2, 3] - layout["stack_xy"], gap],
                                  np.array([a["tracking"]["measured"] for a in f["arm_feedback"]]))
    result = []
    for r in rows:
        xyz, q = frames[r["observation_step"]]
        after, _ = frames[r["end_step"]]
        targets = np.asarray(r["payload"]["action"]).reshape(3, 8)[:, :7]
        delta = targets - q
        result.append(dict(event=r["index"], step=r["observation_step"], pre_mm=xyz.tolist(),
                           post_mm=after.tolist(), target=targets.tolist(), measured=q.tolist(),
                           delta=delta.tolist(), steps=r["end_step"] - r["observation_step"],
                           accepted=r["returned_accepted"]))
    return result

def op(row):
    p = row["payload"]
    return p.get("action_type") or p["requests"][0]["op"]

def main():
    state = torch.load(BASE / "panda-blue-correction-R10/trained.pt", map_location="cpu",
                       weights_only=False)["state"]
    bounds = {side: (state["action_center"] + factor * state["action_scale"])[:7].tolist()
              for side, factor in (("upper", 1), ("lower", -1))}
    result = dict(bounds=bounds)
    counts = dict(positive=0, active_blue_qpos=0, above_J2_upper=0, below_J2_lower=0)
    for episode in read(BASE / "panda-blue-correction-R10/dataset.json")["episodes"]:
        for row in episode["records"]:
            if episode["split"] != "train" or not row["positive_label"]:
                continue
            counts["positive"] += 1
            label = row["label"]
            if label["kind"] == 0 and label["continuous_valid"][1]:
                counts["active_blue_qpos"] += 1
                value = label["continuous"][1]
                counts["above_J2_upper"] += int(value > bounds["upper"][1] + 1e-6)
                counts["below_J2_lower"] += int(value < bounds["lower"][1] - 1e-6)
    result["new_training_labels"] = counts
    for layout, target, teacher in [
        ("0", 36, "panda-teacher-20261116-ekwkkru_-data-v3/teacher-v3-0"),
        ("16", 44, "panda-teacher20-20261117-9qr3up_n/runs/teacher-2026111716-v3"),
    ]:
        trial = BASE / f"panda-handoff-R11/{layout}-R10/retest"
        r = decisions(trial)
        model = compare_rows(trial, [x for x in r if target - 3 <= x["index"] <= target and op(x) == "qpos"])
        t = decisions(BASE / teacher)
        start = next(x["index"] for x in t if op(x) == "hold" and x["returned_accepted"])
        end = next(x["index"] for x in t[start+1:] if op(x) == "begin_release")
        pool = compare_rows(BASE / teacher, [x for x in t[start+1:end] if op(x) == "qpos" and x["returned_accepted"]])
        for x in pool:
            x["distance_mm"] = float(np.linalg.norm(np.subtract(x["pre_mm"], model[-1]["pre_mm"])))
        result[layout] = dict(model=model, teacher=teacher, teacher_interval=[start+1,end],
                              teacher_nearest=sorted(pool, key=lambda x: x["distance_mm"])[:3])
    (HERE / "comparison.json").write_text(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
