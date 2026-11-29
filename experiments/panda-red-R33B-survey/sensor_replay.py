"""Replay fixed archived requests to recover missing public depth at the red probes."""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"panda-depth-pilot-R30"))
from pilot import CAMS, DecisionSession, RecordedPhysics, read, snapshot, stack_blocks_triarm

def main():
    native = ROOT/"panda-public-R33A-TF"/"combined-2026112202"
    folder = native/"retest"
    dest = HERE/"sensor-replay"
    dest.mkdir()
    config = read(folder/"binding.json")["configuration"]
    config["save_path"] = str(dest/"unused")
    metadata = read(folder/"decisions/session.json")
    task = stack_blocks_triarm()
    checks = []
    try:
        task.setup_demo(**config)
        assert task.layout_metadata == metadata["layout"]
        rec = DecisionSession(task,dest/"decisions",instruction=metadata["instruction"],label_source="interface_probe",provenance={"source":"R33A sensor replay"})
        guard = RecordedPhysics(task)
        for i in range(70):
            stem = f"decision-{i:06}"
            old = read(folder/"decisions"/(stem+".json"))
            obs = rec.observe()
            assert obs["sim_step"] == old["observation_step"]
            row = dict(event=i,step=obs["sim_step"])
            if i in (60,61,62,67,68,69):
                with np.load(folder/"decisions"/(stem+".npz")) as saved:
                    row["pixel_and_state_match"] = {k:bool(np.array_equal(saved[k],obs["images"][k] if k in CAMS else obs[k])) for k in saved}
                snapshot(task,obs,dest/f"frame-{i}.npz")
                np.savez_compressed(dest/f"rgb-{i}.npz",**obs["images"])
                row["goal"]=np.asarray(obs["goal_xy_m"]).tolist()
            checks.append(row)
            if i==69:
                break
            guard.step(rec,old["payload"])
            new=rec.rows[-1]
            assert new["end_step"]==old["end_step"] and new["returned_accepted"]==old["returned_accepted"]
            if i%5==0:print(i,flush=True)
    finally:
        (dest/"checks.json").write_text(json.dumps(checks,indent=2))
        task.close_env(clear_cache=True)


if __name__=="__main__":
    main()
