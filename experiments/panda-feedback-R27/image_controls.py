"""Check raw camera-to-block mapping, non-arrival controls and duplicate-frame effects."""

import hashlib

import numpy as np
import torch

from probe import BASE, R26, compact, heads, prior, read, save


def raw_inputs(folder, event):
    stem = folder / "decisions" / heads.tag(event)
    obs = read(str_path(stem, "-request.json"))["observation"]
    with np.load(stem.with_suffix(".npz")) as data:
        obs.update(images={k: data[k] for k in heads.CAMERAS}, ee=data["ee"],
                   state=data["state"], control_target=data["control_target"])
    features = heads.encode_observation(obs, True, "matrix6d")
    return obs["images"], features


def str_path(stem, suffix):
    return stem.with_name(stem.name + suffix)


@torch.inference_mode()
def main():
    net = prior.load_checkpoint(R26 / "trained.pt", "cuda")[0].eval()
    windows = read(BASE / "panda-feedback-R27/windows.json")
    cams = list(net.encoder.rgb_keys)
    sources = {}
    for name, window in windows.items():
        path = BASE / window["path"]
        event = window["event"]
        z, h, _ = heads.encode(path, heads.rows(path), event)
        pics, rows = zip(*(raw_inputs(path, j) for j in range(event-2, event+1)))
        sources[name] = z, h, pics, rows
    evidence = {}
    target = "2202-e38"
    z, h, _, rows = sources[target]
    for cam in cams:
        col = cams.index(cam) * 512
        comparisons = {}
        for donor, (d, _, images, feats) in sources.items():
            inputs = {k: torch.from_numpy(np.stack([f[k] for f in rows])).cuda() for k in rows[0]}
            inputs["low"] = (inputs["low"] - net.low_center) / net.low_scale
            inputs[cam][2] = torch.from_numpy(feats[2][cam]).cuda()
            packed = net.encoder(inputs)
            expected = z.clone()
            expected[2, col:col+512] = d[2, col:col+512]
            torch.testing.assert_close(packed, expected, rtol=0, atol=1e-5)
            comparisons[donor] = dict(
                source_sha256=[hashlib.sha256(im[cam].tobytes()).hexdigest() for im in images],
                feature_diff=float((z[2,col:col+512]-d[2,col:col+512]).abs().max()),
                score=compact(prior.logits(net, packed, h)),
            )
        evidence[cam] = comparisons
    repetition = {}
    for name, (z, h, _, _) in sources.items():
        result = {}
        for label, dest, source in [("first_equals_middle",0,1),("middle_equals_first",1,0)]:
            trial = z.clone()
            trial[dest,:2048] = z[source,:2048]
            result[label] = compact(prior.logits(net, trial, h))
        result["past_images_equal"] = torch.equal(z[0,:2048], z[1,:2048])
        repetition[name] = result
    save("image-controls.json", dict(raw_swaps=evidence, repetition=repetition))


if __name__ == "__main__":
    main()
