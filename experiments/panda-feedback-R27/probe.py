"""Paired offline interventions on frozen R26. No simulated action is submitted."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
R26 = BASE / "panda-takeover-R26"
sys.path.insert(0, str(BASE / "panda-release-diagnosis-R18"))
import diagnose as prior

heads = prior.heads
read = prior.read
ALL = slice(None)
FEEDBACK = slice(2153, 2157)
# Columns follow encode_observation with matrix6d and time, after four camera embeddings.
GROUPS = {
    "receipts": (ALL, FEEDBACK),
    "middle_receipt": (1, FEEDBACK),
    "accepted_only": (ALL, slice(2153, 2154)),
    "public_gap_only": (ALL, slice(2155, 2156)),
    "executed_steps_only": (ALL, slice(2156, 2157)),
    "images": (ALL, slice(0, 2048)),
    "past_images": (slice(0, 2), slice(0, 2048)),
    "current_images": (2, slice(0, 2048)),
    "joint_state_and_target": (ALL, slice(2048, 2096)),
    "wrist": (ALL, slice(2096, 2123)),
    "time": (ALL, slice(2157, 2158)),
    "all_except_receipts": (ALL, None),
    "full": (ALL, ALL),
}


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def compact(s):
    selected = s["selected"]
    return {
        "kind": s["kind"], "members": s["members"], "support": s["support"],
        "ticks": s["ticks"],
        "release_vs_best_move": selected[6] - max(selected[:2]),
        "three_vs_one": s["three_minus_one"],
    }


def inspect(net, folder, event, online):
    rows = heads.rows(folder)
    z, h, meta = heads.encode(folder, rows, event)
    score = prior.logits(net, z, h)
    previous = meta["window"]
    # Independently check the feedback slice against the public receipt in all three frames.
    for j, frame in enumerate(previous):
        p = frame["feedback"] or {}
        expected = [int(p.get("accepted") is True), int(p.get("safety_abort") is True),
                    (p.get("reason") or {}).get("gap_m", 0), p.get("executed_steps") or 0]
        low = z[j, FEEDBACK] * net.low_scale.flatten()[-5:-1] + net.low_center.flatten()[-5:-1]
        np.testing.assert_allclose(low.cpu().numpy(), expected, atol=5e-5, rtol=1e-6)
    public = {
        "path": str(folder.relative_to(BASE)), "event": event, "frames": previous,
        "requests": [prior.action(row) for row in rows[event-8:event+1]],
        "original": compact(score),
    }
    if online:
        public["online_max_errors"] = prior.verify_online(folder, event, h, score)
    return (z, h), public


def compare(net, target, donor):
    z, h = target
    d, dh = donor
    out = {}
    for name, (times, cols) in GROUPS.items():
        mixed = z.clone()
        if cols is None:
            mixed = d.clone()
            mixed[:, FEEDBACK] = z[:, FEEDBACK]
        else:
            mixed[times, cols] = d[times, cols]
        out[name] = compact(prior.logits(net, mixed, h))
    real = prior.logits(net, z, h)
    with_history = prior.logits(net, z, dh)
    np.testing.assert_array_equal(real["member_logits"], with_history["member_logits"])
    for k in range(8):
        if k != 4:
            assert real["selected"][k] == with_history["selected"][k]
    out["eight_request_history"] = compact(with_history)
    out["full_including_history"] = compact(prior.logits(net, d, dh))
    return out


@torch.inference_mode()
def main():
    assert prior.sha(R26 / "trained.pt") == read(R26 / "training.json")["weights"]
    net = prior.load_checkpoint(R26 / "trained.pt", "cuda")[0].eval()
    # The feature encoder and normalization used by heads.encode must match R26.
    for k, t in heads.model.encoder.state_dict().items():
        assert torch.equal(t, net.encoder.state_dict()[k])
    assert torch.equal(heads.model.low_center, net.low_center)
    assert torch.equal(heads.model.low_scale, net.low_scale)
    cases = read(R26 / "admission.json")["admitted"]
    tensors, windows = {}, {}
    for name, meta in cases.items():
        for stage, event in [("release", meta["release"])] + (
            [("high", meta["cut"])] if meta["family"] == "high" else []
        ):
            key = f"{name}-{stage}"
            tensors[key], windows[key] = inspect(net, R26 / name / "retest", event, False)
            windows[key]["geometry"] = meta["end" if stage == "release" else "start"]
            cached = read(R26 / "audit.json")["teachers"][name][str(event)]["R26"]
            actual = windows[key]["original"]
            assert all(cached[k] == actual[k] for k in ("kind","members","support","ticks"))
            assert cached["three_minus_one"] == actual["three_vs_one"]
    scored = read(R26 / "results.json")
    for seed, events in [(2201, (37,38,39)), (2202, (35,38,39,40,48,49,50,51))]:
        run = f"R26-202611{seed}"
        decisions = scored[str(2026110000+seed)]["R26"]["decisions"]
        for event in events:
            key = f"{seed}-e{event}"
            tensors[key], windows[key] = inspect(net, R26 / run / "retest", event, True)
            row = next(d for d in decisions if d["event"] == event)
            windows[key]["geometry"] = {k: row[k] for k in ("gap_mm","xy_mm","ready","step")}
            assert all(windows[key]["original"][k] == row[k] for k in ("kind","members","support","ticks"))
    pairs = {}
    def bidirectional(x, y):
        for target, donor in ((x, y), (y, x)):
            k = f"{target}__{donor}"
            if k in pairs:
                continue
            pairs[k] = compare(net, tensors[target], tensors[donor])
            assert pairs[k]["full_including_history"] == windows[donor]["original"]

    for name, meta in cases.items():
        for event in (38,39,40):
            bidirectional(f"2202-e{event}", f"{name}-release")
        if meta["family"] == "high":
            bidirectional("2201-e37", f"{name}-high")
        else:
            # Also compare a real refused release followed by one accepted descent in held-out 2202.
            bidirectional("2202-e50", f"{name}-release")
            for clean, other in cases.items():
                if other["family"] == "high":
                    bidirectional(f"{clean}-release", f"{name}-release")
    for a,b in [(38,39),(39,40),(38,40)]:
        bidirectional(f"2202-e{a}", f"2202-e{b}")
    save("windows.json", windows)
    save("interventions.json", pairs)
    print(len(windows), "windows;", len(pairs), "directed pairs;", len(GROUPS)+2, "interventions/pair")


if __name__ == "__main__":
    main()
