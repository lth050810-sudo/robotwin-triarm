"""Quantify fidelity before selecting any reconstructed 2201 frame for intervention."""

import argparse
import json
import torch
import numpy as np
from diagnosis import OUT, PATHS, prior, heads, save, public_key, state_key


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+", choices=("capture", "native", "rendered"))
    args = parser.parse_args()
    src = PATHS["R21"] / "R21-2026112201/retest"
    records = heads.rows(src)
    original = json.loads((src.parent / "heads.jsonl").read_text().splitlines()[38])
    net = prior.load_checkpoint(PATHS["R21"] / "trained.pt", "cuda")[0].eval()
    data = {}
    for method in args.methods:
        root = OUT / method
        if method == "native":
            root = root / "retest"
        folder = OUT / "candidates" / method
        ds = folder / "decisions"
        ds.mkdir(exist_ok=True, parents=True)
        for event in (36, 37, 38):
            for suffix in (".npz", "-request.json"):
                tag = heads.tag(event) + suffix
                source = (root if event == 38 else src) / "decisions" / tag
                target = ds / tag
                if not target.exists():
                    target.symlink_to(source)
                assert target.resolve() == source and target.is_file()
        z, h, _ = heads.encode(folder, records, 38)
        scores = prior.logits(net, z, h)
        errors = {}
        for name, old, new in [
            ("kind", original["selection_logits"], scores["selected"]),
            ("members", original["member_logits"], scores["member_logits"]),
            ("support", original["support_logits"], scores["support_logits"]),
            ("history", original["history"], h),
        ]:
            errors[name] = float(np.max(np.abs(np.asarray(old) - new)))
        original_physics = state_key(src, 8715)
        physical = state_key(root, 8715) if method != "rendered" else None
        if method in ("native", "capture"):
            other = heads.rows(root)
            assert len(other) >= 38
            for j in range(38):
                assert public_key(src, j) == public_key(root, j), (method, j)
                for k in (
                    "payload",
                    "returned_accepted",
                    "observation_step",
                    "end_step",
                ):
                    assert records[j][k] == other[j][k], (method, j, k)
                for k in ("accepted", "executed_steps", "reason", "safety_abort"):
                    assert records[j]["feedback"][k] == other[j]["feedback"][k], (
                        method,
                        j,
                        k,
                    )
        data[method] = dict(
            errors=errors,
            score=scores,
            public_sha=public_key(folder, 38),
            original_physics=original_physics,
            replay_physics=physical,
            original_decision_replica=(
                scores["kind"] == original["selected_kind"]
                and scores["members"] == original["selected_members"]
                and scores["support"] == [True, False, False]
                and scores["ticks"] == original["duration"]
            ),
            source=str(root.relative_to(OUT)),
        )
    save(OUT / "candidates.json", data)


if __name__ == "__main__":
    main()
