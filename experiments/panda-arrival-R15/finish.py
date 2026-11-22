"""Start the single predeclared training run after the physical batch passes admission."""

import concurrent.futures
import subprocess
import sys
import time
from common import B, J, R, read, sha
from admit import verify

infer = B / "panda-dp-20261116-SayUOp/venv/bin/python"
sim = "/root/robotwin-runtime-20261024/venv/bin/python"


def run(exe, script, *args):
    subprocess.run([str(exe), "-B", "-u", str(J / script), *map(str, args)], check=True, cwd=J)


def main():
    checked = set()
    eligible = {}
    assert not (J / "trained.pt").exists() and not (J / "dataset.json").exists()
    while len(eligible) < 4 or len(set(eligible.values())) < 2:
        for path in sorted(J.glob("*/arrival.json")):
            folder = path.parent
            if folder in checked or not (folder / "retest/result.json").is_file():
                continue
            try:
                ep, metric = verify(folder)
            except (ValueError, KeyError, AssertionError) as exc:
                print("excluded", folder.name, repr(exc), flush=True)
            else:
                eligible[ep["id"]] = metric["training_scene"]
                print("admitted", ep["id"], metric["stable_steps"], flush=True)
            checked.add(folder)
        if len(eligible) < 4 or len(set(eligible.values())) < 2:
            time.sleep(20)
    run(infer, "admit.py")
    run(infer, "package.py")
    run(infer, "train.py")
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    seeds = [x["episode_seed"] for x in read(R / "layouts.json")["cases"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(run, sim, "evaluate.py", "run", "R15", seed, slot)
            for slot, seed in enumerate(seeds)
        ]
        for f in futures:
            f.result()
    run(infer, "score.py")
    run(infer, "same_frame.py")
    subprocess.run(["sha256sum", "-c", "frozen-before.sha256"], cwd=J, check=True)


if __name__ == "__main__":
    main()
