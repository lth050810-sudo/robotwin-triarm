"""Frozen readout diagnostics on the eight sealed positives and the native event 38."""

from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R17 = BASE / "panda-paired-R17"
R19 = BASE / "panda-teacher-release-R19"
sys.path.insert(0, str(BASE / "panda-release-diagnosis-R18"))
import diagnose as prior
from diagnose import heads, read, save, sha
from policy.robofactory_dp_panda.codec import decode_payload

NATIVE = "2202-e38"
VERSIONS = {"R17": R17, "R19": R19}


def records(folder, event, nets, name):
    rs = heads.rows(folder)
    geo = heads.geometry(folder, rs, range(event - 3, event + 1))
    frames = []
    for j in range(event - 3, event + 1):
        z, h, meta = heads.encode(folder, rs, j)
        scores = {v: prior.logits(net, z, h) for v, net in nets.items()}
        if name == NATIVE:
            for v, path in VERSIONS.items():
                other = path / f"{v}-2026112202/retest"
                assert sha(other / "decisions" / (heads.tag(j) + ".npz")) == sha(
                    folder / "decisions" / (heads.tag(j) + ".npz")
                )
                assert read(other / "decisions" / (heads.tag(j) + "-request.json"))[
                    "observation"
                ] == meta_public(folder, j)
                err = prior.verify_online(other, j, h, scores[v])
                assert max(err.values()) == 0, err
        row = rs[j]
        frames.append(
            dict(
                event=j,
                physical=geo[row["observation_step"]],
                public=meta["window"][-1],
                robot=meta["robot_window"][-1],
                actual=prior.action(row),
                scores=scores,
            )
        )
    return (
        dict(
            event=event,
            path=str(folder.relative_to(BASE)),
            frames=frames,
            history=[prior.action(r) for r in rs[event - 8 : event]],
        ),
        z,
        h,
    )


def meta_public(folder, j):
    return read(folder / "decisions" / (heads.tag(j) + "-request.json"))["observation"]


def native_payload_check():
    ds = {v: path / f"{v}-2026112202/retest" for v, path in VERSIONS.items()}
    predictions = {
        v: read(d / "prediction-000038.json")["prediction"] for v, d in ds.items()
    }
    actual = {v: read(d / "decisions/decision-000038.json") for v, d in ds.items()}
    p = predictions["R19"]
    with np.load(ds["R19"] / "decisions/decision-000038.npz") as f:
        obs = dict(
            meta_public(ds["R19"], 38), ee=f["ee"], control_target=f["control_target"]
        )
    for v, pred in predictions.items():
        assert decode_payload(pred, obs) == actual[v]["payload"]
    swapped = decode_payload(dict(p, members=predictions["R17"]["members"]), obs)
    assert swapped == actual["R17"]["payload"]
    return dict(
        single_field_replaced="members",
        recombined_matches_accepted_R17_payload=True,
        R17=prior.action(actual["R17"]),
        R19=prior.action(actual["R19"]),
        equal_prediction_fields={k: predictions["R17"][k] == p[k] for k in p},
        reconstructed_holding=swapped["holding"],
        public_contact=obs["contact"],
    )


def perturbed(net, src, sh, dst, dh):
    allcols = slice(None)
    whole = slice(None)
    masks = {
        "history": [],
        "all": [(whole, allcols)],
        "past": [(slice(0, 2), allcols)],
        "current": [(2, allcols)],
        "rgb": [(whole, slice(0, 2048))],
        "low": [(whole, slice(2048, None))],
        "past_rgb": [(slice(0, 2), slice(0, 2048))],
        "current_rgb": [(2, slice(0, 2048))],
    }
    for k, c in enumerate(net.encoder.rgb_keys):
        col = slice(k * 512, (k + 1) * 512)
        masks[c] = [(whole, col)]
        for j in range(3):
            masks[f"{c}_t{j - 2:+d}"] = [(j, col)]
    masks["head_right"] = masks["head_camera"] + masks["right_camera"]
    masks["left_third"] = masks["left_camera"] + masks["third_camera"]
    for key, col in heads.groups.items():
        masks.setdefault(key, [(whole, col)])
    result = {}
    for key, slices in masks.items():
        trial = src.clone()
        for t, col in slices:
            trial[t, col] = dst[t, col]
        p = prior.logits(net, trial, dh if key in {"history", "all"} else sh)
        result[key] = dict(
            kind=p["kind"],
            members=p["members"],
            release_move=p["release_minus_move"],
            three_one=p["three_minus_one"],
            support=p["support"],
            ticks=p["ticks"],
        )
    return result


def image_sheet(windows, cam):
    sheet = Image.new("RGB", (3 * 260, len(windows) * 216), "white")
    draw = ImageDraw.Draw(sheet)
    for y, (name, w) in enumerate(windows.items()):
        for t, f in enumerate(w["frames"][-3:]):
            path = BASE / w["path"] / "decisions" / (heads.tag(f["event"]) + ".npz")
            with np.load(path) as z:
                im = Image.fromarray(z[cam]).resize((260, 195))
            sheet.paste(im, (260 * t, 216 * y + 20))
            draw.text(
                (260 * t + 4, 216 * y + 3),
                f"{name}  e{f['event']}  t{t - 2:+d}",
                fill="black",
            )
    sheet.save(HERE / (cam + ".jpg"), quality=88)


@torch.inference_mode()
def main():
    nets = {
        v: prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in VERSIONS.items()
    }
    for v, p in VERSIONS.items():
        assert sha(p / "trained.pt") == read(p / "training.json")["weights"]
        assert all(
            torch.equal(k, nets[v].state_dict()[n])
            for n, k in heads.model.state_dict().items()
            if n.startswith(("encoder.", "context."))
            or n in {"low_center", "low_scale"}
        )
    admission = read(R19 / "admission.json")["admitted"]
    episodes = {e["id"]: e for e in read(R19 / "dataset.json")["episodes"]}
    assert set(admission) == set(episodes) and len(episodes) == 8
    windows = {}
    features = {}
    cases = [(NATIVE, R19 / "R19-2026112202/retest", 38)] + [
        (n, R19 / n / "retest", a["event"]) for n, a in admission.items()
    ]
    for n, folder, j in cases:
        w, z, h = records(folder, j, nets, n)
        if n in episodes:
            ep = episodes[n]
            w["family"] = ep["family"]
            for i, f in enumerate(w["frames"]):
                r = ep["records"][i]
                assert r["source_event"] == f["event"] and r[
                    "observation"
                ] == meta_public(folder, f["event"])
                assert (
                    sha(folder / "decisions" / (heads.tag(f["event"]) + ".npz"))
                    == r["observation_sha256"]
                )
            assert ep["records"][3]["positive_label"] and ep["records"][3]["label"][
                "members"
            ] == [True, False, False]
            assert (
                w["frames"][-1]["actual"]["kind"] == "begin_release"
                and w["frames"][-1]["actual"]["accepted"]
            )
            assert admission[n]["stable_steps"] >= 100
        windows[n] = w
        features[n] = (z, h)
    save(HERE / "windows.json", windows)
    save(HERE / "payload.json", native_payload_check())
    zz, hh = features[NATIVE]
    comparisons = {}
    for n in episodes:
        dz, dh = features[n]
        comparisons[n] = {}
        for v, net in nets.items():
            forward = perturbed(net, zz, hh, dz, dh)
            reverse = perturbed(net, dz, dh, zz, hh)
            for trial, real in [(forward, windows[n]), (reverse, windows[NATIVE])]:
                s = real["frames"][-1]["scores"][v]
                assert (
                    trial["all"]["kind"] == s["kind"]
                    and trial["all"]["members"] == s["members"]
                )
                assert trial["all"]["release_move"] == s["release_minus_move"]
            comparisons[n][v] = dict(native_receives=forward, teacher_receives=reverse)
    save(HERE / "swaps.json", comparisons)
    for cam in heads.CAMERAS:
        image_sheet(windows, cam)


if __name__ == "__main__":
    main()
