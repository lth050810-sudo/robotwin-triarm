"""Reload all checkpoints, and drive the native selector on the locked archive probes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from pair import J,B2,b,predict
from red import RedSelector
import evaluate as ev


def main():
    torch.set_num_threads(2)
    layouts=b.read(b.R/"protocol.json")["training_layouts"]
    models=b.read(J/"pair-weights.json")
    rows,grids,_=b.load_inputs(layouts)
    x,active=b.inputs(rows)
    saved={b.key(r):r for r in b.read(J/"pair-oof.json")}
    params=b.read(b.ROOT/"panda-continue-R31/readout.json")
    identical=0
    for seed in layouts:
        model=models[str(seed)]
        assert set(model["training_layouts"])==set(layouts)-{seed} and model["pairs"]==18
        base=b.core_delta(grids,active,seed,model["group2_sha256"])
        ids=[i for i,r in enumerate(rows) if r["seed"]==seed]
        delta=np.where(active[ids],predict(model,x[ids]),0.)
        results=b.infer([rows[i] for i in ids],base[ids]+delta,b.frozen_heads(seed),params)
        for r in results:
            assert all(saved[b.key(r)][k]==v for k,v in r.items())
            identical+=1
    selected=b.read(J/"selection.json")["selected"]
    archive=b.read(J/"archive.json")
    native=RedSelector()
    cases=[]
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        for tag,record in archive.items():
            name,ei=tag.split(":e")
            i=int(ei)
            source=ev.archive.BASE/name
            for j in range(i-2,i+1):
                stem=source/"retest/decisions"/f"decision-{j:06}"
                obs=b.read(stem.with_name(stem.name+"-request.json"))["observation"]
                (dest/f"{j}.public.json").write_text(json.dumps(dict(contact=obs["contact"])))
                with np.load(stem.with_suffix(".npz")) as a:
                    np.save(dest/f"{j}.joints.npy",np.r_[obs["sim_time"],obs["sim_step"],a["state"][8:15],a["control_target"][8:15]])
            seq=torch.from_numpy(np.stack([np.load(source/"grids"/f"{j}.npy") for j in range(i-2,i+1)]))
            residual={r["event"]:r["scores"] for r in ev.archive.lines(source/"residual.jsonl")}
            scores=np.asarray(residual[i],np.float32)
            native.adjust(dest,i,seq,scores)
            cond=np.load(source/"grids"/f"{i}.feedback.npy")
            out=ev.archive.apply(scores,cond,np.array(params["weights"]),params["bias"])
            np.testing.assert_array_equal(out,record[selected]["scores"])
            cases.append(tag)
    b.save(J/"offline-verification.json",dict(oof=identical,native_archive_exact=cases,selected=selected))

if __name__=="__main__":
    main()
