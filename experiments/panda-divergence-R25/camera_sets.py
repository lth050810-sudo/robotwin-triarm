"""Swap preselected subsets of camera embeddings while fixing robot state and receipts."""

from itertools import combinations

import torch

from analyze import OUT, PATHS, R21, get_inputs, heads, prior, read, save


@torch.inference_mode()
def main():
    net = prior.load_checkpoint(PATHS["R24"] / "trained.pt", "cuda")[0].eval()
    cameras = list(net.encoder.rgb_keys)
    pairs = read(PATHS["R23"] / "pairs.json")
    out = {}
    for seed, event, offset, times in [
        (2201, 37, -2, slice(0, 2)),
        (2202, 35, -2, slice(0, 2)),
        (2202, 37, 0, 2),
    ]:
        name = f"{seed}-R24-{event}"
        # The proxy frame matches saved R24 physics, history and all decision logits exactly.
        source_version = "R23" if seed == 2201 else "R24"
        folder = PATHS[source_version] / f"{source_version}-202611{seed}/retest"
        z, h, _, _ = get_inputs(folder, heads.rows(folder), event)
        counter = {}
        for r in range(5):
            for subset in combinations(cameras, r):
                counter["+".join(subset) or "original"] = {}
        for teacher, pair in pairs.items():
            d = R21 / teacher / "retest"
            donor, _, _, _ = get_inputs(d, heads.rows(d), pair["release"] + offset)
            for key, by_name in counter.items():
                trial = z.clone()
                for j, cam in enumerate(cameras):
                    if cam in key.split("+"):
                        cols = slice(j * 512, (j + 1) * 512)
                        trial[times, cols] = donor[times, cols]
                s = prior.logits(net, trial, h)
                by_name[teacher] = [
                    s["kind"],
                    sum(1 << i for i, x in enumerate(s["members"]) if x),
                    s["release_minus_move"],
                    s["three_minus_one"],
                ]
        out[name] = dict(
            teacher_offset=offset,
            frames="current" if times == 2 else "previous_two",
            subsets=counter,
        )
    save(OUT / "camera-sets.json", out)


if __name__ == "__main__":
    main()
