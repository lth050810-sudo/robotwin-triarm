"""Compare every training context to the native input and replay the zero-added-loss control."""

import sys
import tempfile
from pathlib import Path

import torch

import train
from common import B, J, read, save, sha
from interval import R21, R23, interval_batch


def main():
    job = J
    training = read(job / "training.json")
    assert sha(job / "trained.pt") == training["weights"]
    load = train.paired.load_checkpoint
    with tempfile.TemporaryDirectory(dir=job) as temp:
        train.J = Path(temp)
        try:
            (train.J / "recipe.json").symlink_to(job / "recipe.json")
            train.main(middle_weight=0.0)
            control = load(train.J / "trained.pt", "cpu")[0].state_dict()
        finally:
            train.J = job
    reference = load(R23 / "trained.pt", "cpu")[0].state_dict()
    assert control.keys() == reference.keys()
    for key in reference:
        assert torch.equal(control[key], reference[key]), key

    sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
    from diagnose import heads

    with torch.inference_mode():
        net = load(train.CONTROL / "trained.pt", "cuda")[0].eval()
        order = [p for p in training["positive_sources"] if p["group"] == 5]
        batch, _, manifest = interval_batch(train.paired, net, order)
        differences = {}
        for i, ident in enumerate(order):
            name = ident["episode"]
            folder = R21 / name / "retest"
            rows = heads.rows(folder)
            diffs = []
            for j, entry in enumerate(manifest[name]["decisions"]):
                z, _, _ = heads.encode(folder, rows, entry["event"])
                actual = net.context(z.reshape(1, -1))[0]
                diffs.append(float((actual - batch[i, j]).abs().max()))
            assert len(diffs) == 4 and max(diffs) <= 0.00015
            differences[name] = diffs
    save(
        job / "verification.json",
        dict(
            zero_added_loss_reproduced_R23=len(reference),
            frozen_R23_sha=sha(R23 / "trained.pt"),
            native_context_max_errors=differences,
        ),
    )


if __name__ == "__main__":
    main()
