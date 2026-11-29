"""Replay the selected red branch on the actual live grids, states and score vectors."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch
from red import J, RedSelector, read


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def main():
    torch.set_num_threads(2)
    selector=RedSelector()
    proof={}
    for folder in sorted(J.glob("combined-*")):
        red=lines(folder/"red.jsonl")
        residual=lines(folder/"residual.jsonl")
        assert [r["event"] for r in red]==[r["event"] for r in residual]
        checks=0
        for r,s in zip(red,residual):
            event=r["event"]
            side=folder/"grids"
            stem=folder/"retest/decisions"/f"decision-{event:06}"
            if stem.with_name(stem.name+"-request.json").exists():
                obs=read(stem.with_name(stem.name+"-request.json"))["observation"]
                with np.load(stem.with_suffix(".npz")) as f:
                    np.testing.assert_array_equal(np.load(side/f"{event}.joints.npy"),
                        np.r_[obs["sim_time"],obs["sim_step"],f["state"][8:15],f["control_target"][8:15]])
                checks+=1
            window=torch.from_numpy(np.stack([np.load(side/f"{i}.npy") for i in range(event-2,event+1)]))
            s0=np.array(s["base"],np.float32)
            s0[[0,1,6]]+=np.asarray(s["delta"],np.float32)
            live=selector.adjust(side,event,window,s0)
            np.testing.assert_allclose(s0,s["scores"],rtol=1e-6,atol=1e-5)
            assert live["active"]==r["active"]
            if live["active"]:
                np.testing.assert_array_equal(live["features"],r["features"])
                np.testing.assert_allclose([live["xyz"],live["timing"]],[r["xyz"],r["timing"]],atol=1e-5,rtol=1e-6)
        proof[folder.name]=dict(decisions=len(red),active=sum(r["active"] for r in red),joints_compared=checks)
    (J/"online-verification.json").write_text(json.dumps(proof,indent=2)+"\n")
if __name__=="__main__":
    main()
