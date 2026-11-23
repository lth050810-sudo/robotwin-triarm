"""Repeat 2201 interventions independently for each reconstructed frame and keep disagreements."""

import torch
from diagnosis import PATHS, OUT, prior, heads, read, save, intervention, measure


def decision(s):
    return [s["kind"], s["members"], s["support"], s["ticks"]]


@torch.inference_mode()
def main():
    nets = {
        v: prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in PATHS.items()
    }
    cases = read(OUT / "candidates.json")
    method = read(OUT / "method.json")["method"]
    source = PATHS["R21"] / "R21-2026112201/retest"
    rows = heads.rows(source)
    inputs = {v: heads.encode(OUT / "candidates" / v, rows, 38)[:2] for v in cases}
    ds = {}
    controls = {}
    for n, m in read(PATHS["R21"] / "admission.json")["admitted"].items():
        root = PATHS["R21"] / n / "retest"
        rs = heads.rows(root)
        for p in (-3, -1, 0):
            ds[f"{n}__{p}"] = heads.encode(root, rs, m["event"] + p)[:2]
    archive = read(OUT / "swaps.json")
    diffs = {}
    for candidate, anchor in inputs.items():
        controls[candidate] = {v: measure(net, *anchor) for v, net in nets.items()}
        stats = {}
        for n, donor in ds.items():
            for v, net in nets.items():
                for d, a, b in (
                    ("to_teacher", anchor, donor),
                    ("to_rollout", donor, anchor),
                ):
                    base = archive["2201-R21__" + n][v][d]
                    trial = intervention(net, a, b)
                    for part, s in trial.items():
                        key = "/".join((v, n.split("__")[-1], d, part))
                        r = stats.setdefault(
                            key, dict(n=0, disagreements=[], max_margin_delta=0)
                        )
                        r["n"] += 1
                        if decision(s) != decision(base[part]):
                            r["disagreements"].append(
                                dict(
                                    teacher=n,
                                    primary=decision(base[part]),
                                    other=decision(s),
                                )
                            )
                        r["max_margin_delta"] = max(
                            r["max_margin_delta"],
                            *(
                                abs(s[k] - base[part][k])
                                for k in (
                                    "release_q",
                                    "release_ee",
                                    "three_one",
                                    "ee_q",
                                )
                            ),
                        )
        diffs[candidate] = stats
    save(
        OUT / "sensitivity.json",
        dict(primary=method, control_scores=controls, swaps=diffs),
    )


if __name__ == "__main__":
    main()
