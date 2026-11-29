"""Reload both groups, replay all OOF packets, and check the full-data fits."""
import numpy as np
import torch

from fit_offline import (CACHE, HERE, ROOT, eligible, frozen_heads, infer, load_inputs,
                         load_model, predict_delta, read, save, sha, training_ids)
from fit_model import FUSION


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    layouts = read(HERE / "protocol.json")["training_layouts"]
    rows, grids, checks = load_inputs(layouts)
    params = read(ROOT / "panda-continue-R31/readout.json")
    shared = torch.load(FUSION, map_location="cpu", weights_only=True)
    expected_encoder = {k.removeprefix("encoder."):v for k,v in shared.items() if k.startswith("encoder.")}
    summary = {}
    for group in ("group1", "group2"):
        result = read(HERE / f"{group}-results.json")
        assert result["inputs"] == checks
        stored = {(r["source"], r["event"]):r for r in read(HERE / f"{group}-oof.json")}
        verified = 0
        identical_encoders = 0
        for seed in [*layouts, "all"]:
            path = HERE / "weights" / group / f"{seed}.pt"
            full = seed == "all"
            metadata = read(HERE / f"{group}-refit.json") if full else result["folds"][str(seed)]
            assert sha(path) == metadata["sha256" if full else "weight_sha256"]
            trained = training_ids(rows, seed)
            assert sorted({rows[i]["seed"] for i in trained}) == metadata["fit"]["layouts"]
            assert len(trained) == metadata["fit"]["rows"]
            model = load_model(path)
            same = all(torch.equal(model.encoder.state_dict()[k],v) for k,v in expected_encoder.items())
            assert same == (group == "group1")
            identical_encoders += same
            if full:
                continue
            ids = [i for i, r in enumerate(rows) if r["seed"] == seed]
            observed = [rows[i] for i in ids]
            corrections = np.asarray([predict_delta(model, grids[i:i+1])[0]
                                      if eligible(rows[i]["public"], rows[i]["prev_pending"]) else 0.
                                      for i in ids])
            fresh = infer(observed, corrections, frozen_heads(seed), params)
            for r in fresh:
                old = stored[r["source"], r["event"]]
                assert all(old[k] == v for k, v in r.items())
                verified += 1
        assert verified == len(rows) == len(stored)
        summary[group] = dict(replayed_packets=verified, identical_frozen_encoders=identical_encoders,
                              verified_weight_hashes=len(layouts)+1, gates=result["gates"])
    save(HERE / "fit-verification.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
