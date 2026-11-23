"""Swap only selected RGB pixels in the right wrist camera; run the original visual encoder."""

from functools import lru_cache
import numpy as np
import torch
from diagnosis import BASE, OUT, PATHS, heads, prior, read, save, measure


@lru_cache(None)
def inputs(name):
    info = read(OUT / "windows.json")[name]
    frames = info["frames"][1:4]
    arrays = {c: [] for c in heads.CAMERAS}
    for f in frames:
        with np.load(BASE / f["observation"]) as data:
            for c in arrays:
                arrays[c].append(data[c].copy())
    folder = BASE / frames[-1]["observation"]
    original = PATHS["R21"] / (
        name + "/retest" if not info["native"] else "R21-202611" + name[:4] + "/retest"
    )
    z, h, _ = heads.encode(folder.parent.parent, heads.rows(original), info["event"])
    return {c: np.stack(a) for c, a in arrays.items()}, z, h


def red(a):
    r, g, b = np.moveaxis(a.astype(np.int16), -1, 0)
    return (r > 90) & (r - g > 45) & (r - b > 45)


@torch.inference_mode()
def main():
    net = prior.load_checkpoint(PATHS["R21"] / "trained.pt", "cuda")[0].eval()
    cam = "right_camera"
    idx = net.encoder.rgb_keys.index(cam) * 512
    summary = {}
    for layout in ("2201-R21", "2202-R21"):
        for teacher in read(PATHS["R21"] / "admission.json")["admitted"]:
            for src, dst in [(layout, teacher), (teacher, layout)]:
                images, z, h = inputs(src)
                donor, dz, _ = inputs(dst)
                a, b = images[cam], donor[cam]
                redmask = red(a) | red(b)
                options = {
                    "none": np.zeros_like(redmask),
                    "all": np.ones_like(redmask),
                    "red_union": redmask,
                    "outside_red": ~redmask,
                    "both_red": red(a) & red(b),
                    "red_xor": red(a) ^ red(b),
                }
                item = {"red_pixel_fraction": float(redmask.mean()), "xor_fraction":float((red(a)^red(b)).mean()), "masks": {}}
                for name, mask in options.items():
                    trial = dict(images)
                    trial[cam] = np.where(mask[:, :, :, None], b, a)
                    inputs_net = {
                        k: torch.from_numpy(
                            np.stack(
                                [
                                    np.moveaxis(f, -1, 0).astype(np.float32) / 255.0
                                    for f in v
                                ]
                            )
                        ).cuda()
                        for k, v in trial.items()
                    }
                    inputs_net["low"] = z[:, 2048:]
                    mixed = net.encoder(inputs_net)
                    assert torch.equal(mixed[:, :idx], z[:, :idx]) and torch.equal(
                        mixed[:, idx + 512 :], z[:, idx + 512 :]
                    )
                    if name in ("none", "all"):
                        assert torch.equal(
                            mixed[:, idx : idx + 512],
                            (dz if name == "all" else z)[:, idx : idx + 512],
                        )
                    item["masks"][name] = measure(net, mixed, h)
                summary[src + "__" + dst] = item
    save(OUT / "right-view.json", summary)


if __name__ == "__main__":
    main()
