"""Verify actual top-1 actions under grouped input swaps and camera pixel differences."""

import numpy as np
import torch
from diagnose import HERE, BASE, R15, R17, heads, logits, read, save, load_checkpoint


def replace(base, donor, frames=slice(None), cols=slice(None)):
    z = base.clone()
    z[frames, cols] = donor[frames, cols]
    return z


def load_window(w):
    f = BASE / w["folder"]
    idx = w["event"]
    z, h, _ = heads.encode(f, heads.rows(f), idx)
    images = {c: [] for c in heads.CAMERAS}
    for j in range(idx - 2, idx + 1):
        with np.load(f / "decisions" / (heads.tag(j) + ".npz")) as data:
            for c in images:
                images[c].append(data[c].copy())
    return z, h, {c: np.stack(a) for c, a in images.items()}


@torch.inference_mode()
def main():
    windows = read(HERE / "windows.json")
    nets = {
        v: load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in [("R15", R15), ("R17", R17)]
    }
    camera_order = list(heads.model.encoder.rgb_keys)
    cache = {n: load_window(w) for n, w in windows.items()}
    result = {}
    for name, w in windows.items():
        if w["split"] not in ["rollout", "validation"]:
            continue
        base, h, images = cache[name]
        result[name] = {}
        for d, dw in windows.items():
            if not dw["split"].startswith("train"):
                continue
            donor, dh, di = cache[d]
            trials = {
                "past": replace(base, donor, slice(0, 2)),
                "current": replace(base, donor, 2),
                "rgb": replace(base, donor, cols=slice(0, 2048)),
                "low": replace(base, donor, cols=slice(2048, None)),
                "current_rgb": replace(base, donor, 2, slice(0, 2048)),
                "head_right": base.clone(),
                "left_third": base.clone(),
            }
            pixel = {}
            for k, cam in enumerate(camera_order):
                dst = trials[
                    "head_right"
                    if cam in ("head_camera", "right_camera")
                    else "left_third"
                ]
                cols = slice(k * 512, (k + 1) * 512)
                dst[:, cols] = donor[:, cols]
                pixel[cam] = (
                    np.abs(images[cam].astype(np.int16) - di[cam])
                    .mean(axis=(1, 2, 3))
                    .tolist()
                )
            obs = dict(rgb_mean_abs_8bit=pixel)
            for version, net in nets.items():
                scores = {k: logits(net, t, h) for k, t in trials.items()}
                scores["history_only"] = logits(net, base, dh)
                obs[version] = {
                    k: dict(
                        kind=r["kind"],
                        members=r["members"],
                        support=r["support"],
                        ticks=r["ticks"],
                        release_move=r["release_minus_move"],
                        three_one=r["three_minus_one"],
                    )
                    for k, r in scores.items()
                }
            result[name][d] = obs
    save(HERE / "view-check.json", dict(camera_order=camera_order, pairs=result))


if __name__ == "__main__":
    main()
