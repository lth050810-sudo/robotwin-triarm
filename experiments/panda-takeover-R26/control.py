"""Run the same trainer with the new supervision zeroed and compare every R24 tensor."""

import tempfile
from pathlib import Path

import torch

import train
from common import B, J, read, save, sha


def main():
    with tempfile.TemporaryDirectory(dir=J) as temp:
        work = Path(temp)
        for n in ("recipe.json", "dataset.json"):
            (work / n).symlink_to(J / n)
        train.J = work
        try:
            train.main(takeover_scale=0)
        finally:
            train.J = J
        actual = train.paired.load_checkpoint(work / "trained.pt", "cpu")[
            0
        ].state_dict()
    ref = B / "panda-interval-R24/trained.pt"
    reference = train.paired.load_checkpoint(ref, "cpu")[0].state_dict()
    assert reference.keys() == actual.keys()
    assert all(torch.equal(reference[k], actual[k]) for k in actual)
    save(
        J / "control-check.json",
        dict(
            R24_sha256=sha(ref),
            all_identical=True,
            tensors=len(actual),
            steps=read(J / "recipe.json")["steps"],
        ),
    )


if __name__ == "__main__":
    main()
