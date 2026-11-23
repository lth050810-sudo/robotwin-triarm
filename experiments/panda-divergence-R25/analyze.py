"""Cross-score frozen policies, preserve real windows and isolate input and readout differences."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
B = OUT.parent
sys.path.insert(0, str(B / "panda-boundary-diagnosis-R22"))
from diagnosis import heads, measure, prior, public_key, read, save, sha, state_key

PATHS = {"R23": B / "panda-near-supervision-R23", "R24": B / "panda-interval-R24"}
R21 = B / "panda-direction-R21"
CASES = ("2201-R24-37", "2202-R24-35", "2202-R24-37")


def get_inputs(folder, records, i):
    z, h, meta = heads.encode(folder, records, i)
    frames = []
    for event in range(i - 2, i + 1):
        stem = folder / "decisions" / heads.tag(event)
        with np.load(stem.with_suffix(".npz")) as data:
            frames.append({k: data[k].copy() for k in data.files})
    return z, h, meta, frames


def contrast(net23, net24, z):
    ctx = net23.context(z.reshape(1, -1))
    assert torch.equal(ctx, net24.context(z.reshape(1, -1)))
    shift_w = net24.discrete.weight.double() - net23.discrete.weight.double()
    shift_b = net24.discrete.bias.double() - net23.discrete.bias.double()
    start = 2 * (317 + net24.member_width)
    result = {}
    for name, a, b in [
        ("release_q", 6, 0),
        ("release_ee", 6, 1),
        ("ee_q", 1, 0),
        ("three_one", 15, 9),
    ]:
        change = shift_w[start + a] - shift_w[start + b]
        p = (change * ctx[0].double()).sum().item()
        bias = (shift_b[start + a] - shift_b[start + b]).item()
        result[name] = dict(feature_term=p, bias_term=bias, total=p + bias)
    return result


def record(name, native, folder, source, rs, events, nets):
    geometry_rows = list(rs)
    if max(events) == len(rs):
        i = len(rs)
        geometry_rows.append(
            dict(
                observation_step=read(folder / f"prediction-{i:06}.json")[
                    "observation_step"
                ]
            )
        )
    geo = heads.geometry(folder, geometry_rows, range(min(events) - 3, max(events) + 1))
    snapshots, inputs = {}, {}
    for i in events:
        z, h, meta, frames = get_inputs(source, rs, i)
        scores = {v: prior.logits(net, z, h) for v, net in nets.items()}
        errors = prior.verify_online(folder, i, h, scores[native]) if native else None
        if native:
            prediction = read(folder / f"prediction-{i:06}.json")["prediction"]
            assert all(
                scores[native][k] == prediction[key]
                for k, key in (
                    ("kind", "kind"),
                    ("members", "members"),
                    ("support", "support"),
                    ("ticks", "duration"),
                )
            )
        margins = {v: measure(net, z, h) for v, net in nets.items()}
        weight = contrast(nets["R23"], nets["R24"], z)
        for k in weight:
            assert (
                abs(weight[k]["total"] - (margins["R24"][k] - margins["R23"][k])) < 5e-5
            )
        window = []
        for t in range(i - 3, i + 1):
            with np.load(source / "decisions" / (heads.tag(t) + ".npz")) as arr:
                cameras = {
                    key: hashlib.sha256(arr[key].tobytes()).hexdigest()
                    for key in heads.CAMERAS
                }
                robot = {
                    key: arr[key].tolist() for key in ("ee", "state", "control_target")
                }
            public = read(source / "decisions" / (heads.tag(t) + "-request.json"))[
                "observation"
            ]
            window.append(
                dict(
                    event=t,
                    public=public,
                    geometry=geo[public["sim_step"]],
                    cameras=cameras,
                    robot=robot,
                )
            )
        snapshots[i] = dict(
            event=i,
            folder=str(folder.relative_to(B)),
            frame_source=str(source.relative_to(B)),
            decision=prior.action(rs[i]) if i < len(rs) else None,
            history=[
                dict(**prior.action(row), payload=row["payload"])
                for row in rs[i - 8 : i]
            ],
            history_vector=h.tolist(),
            window=window,
            scores=scores,
            weight_delta=weight,
            online_errors=errors,
        )
        inputs[f"{name}-{i}"] = z, h, meta, frames
    return snapshots, inputs


def comparison(a, b):
    z, h, _, f = a
    dz, dh, _, df = b
    diffs = []
    for i in range(3):
        rgb = {
            k: float(np.abs(f[i][k].astype(float) - df[i][k]).mean())
            for k in heads.CAMERAS
        }
        wrist = np.linalg.norm(f[i]["ee"][:, :3] - df[i]["ee"][:, :3], axis=1) * 1000
        err = {
            k: float((z[i, s] - dz[i, s]).square().mean().sqrt())
            for k, s in heads.groups.items()
        }
        diffs.append(
            dict(rgb_mae_0_255=rgb, wrist_distance_mm=wrist.tolist(), encoded_rmse=err)
        )
    return dict(frames=diffs, history_changed_indices=np.flatnonzero(h != dh).tolist())


def interventions(net, a, b):
    z, h, _, _ = a
    dz, dh, _, _ = b

    def pred(v, hist):
        p = prior.logits(net, v, hist)
        return [
            p["kind"],
            sum(1 << i for i, x in enumerate(p["members"]) if x),
            p["selected"][6] - p["selected"][0],
            p["selected"][6] - p["selected"][1],
            p["three_minus_one"],
        ]

    out = {"original": pred(z, h), "history": pred(z, dh), "entire_donor": pred(dz, dh)}
    assert out["history"][2:] == out["original"][2:]
    groups = {
        "rgb": slice(0, 2048),
        "low": slice(2048, None),
        **{k: v for k, v in heads.groups.items() if k != "cameras"},
    }
    groups.update(
        {k: slice(512 * i, 512 * (i + 1)) for i, k in enumerate(net.encoder.rgb_keys)}
    )
    for key, cols in groups.items():
        for label, rows in (
            ("all", slice(None)),
            ("previous", slice(0, 2)),
            ("current", 2),
        ):
            trial = z.clone()
            trial[rows, cols] = dz[rows, cols]
            out[f"{key}-{label}"] = pred(trial, h)
    return out


@torch.inference_mode()
def main():
    nets = {
        v: prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in PATHS.items()
    }
    for v, net in nets.items():
        assert (
            sha(PATHS[v] / "trained.pt") == read(PATHS[v] / "training.json")["weights"]
        )
        for k, param in heads.model.state_dict().items():
            if k.startswith(("encoder.", "context.")) or k in (
                "low_scale",
                "low_center",
            ):
                assert torch.equal(param, net.state_dict()[k])
    changed = [
        k
        for k, p in nets["R23"].state_dict().items()
        if not torch.equal(p, nets["R24"].state_dict()[k])
    ]
    assert set(changed) == {"discrete.weight", "discrete.bias"}
    snapshots, inputs, proof = {}, {}, {}
    for seed, cut in ((2201, 37), (2202, 35)):
        folders = {v: p / f"{v}-202611{seed}/retest" for v, p in PATHS.items()}
        rows = {v: heads.rows(p) for v, p in folders.items()}
        for j in range(cut):
            assert public_key(folders["R23"], j) == public_key(folders["R24"], j)
            x, y = rows["R23"][j], rows["R24"][j]
            assert all(
                x[k] == y[k]
                for k in (
                    "payload",
                    "observation_step",
                    "end_step",
                    "returned_accepted",
                )
            )
            assert all(
                x["feedback"][k] == y["feedback"][k]
                for k in (
                    "accepted",
                    "executed_steps",
                    "safety_abort",
                    "sim_step",
                    "reason",
                )
            )
        step = read(folders["R24"] / f"prediction-{cut:06}.json")["observation_step"]
        digests = [state_key(folder, step) for folder in folders.values()]
        assert digests[0] and len(set(digests)) == 1
        absent = not (folders["R24"] / "decisions" / (heads.tag(cut) + ".npz")).exists()
        assert absent == (seed == 2201)
        if not absent:
            assert public_key(folders["R23"], cut) == public_key(folders["R24"], cut)
        proof[seed] = dict(
            same_issued_prefix=cut,
            same_public_before=cut,
            step=step,
            physics_sha=digests[0],
            R24_target_observation_archived=not absent,
        )
        for v, folder in folders.items():
            source = folders["R23"] if v == "R24" and absent else folder
            events = (
                list(range(cut - 2, cut + 1))
                if seed == 2201
                else list(range(33, 39 if v == "R23" else 38))
            )
            name = f"{seed}-{v}"
            snaps, feat = record(name, v, folder, source, rows[v], events, nets)
            snapshots[name] = snaps
            inputs.update(feat)
    pairs = read(PATHS["R23"] / "pairs.json")
    teachers = {}
    for name, p in pairs.items():
        folder = R21 / name / "retest"
        t = p["release"]
        teachers[name] = t
        snaps, feat = record(
            name, None, folder, folder, heads.rows(folder), range(t - 3, t + 1), nets
        )
        for i, s in snaps.items():
            assert s["decision"]["accepted"] and s["decision"]["kind"] == (
                "begin_release" if i == t else "move_qpos"
            )
            lab = ("near", "context_only", "last_move", "release")[i - t + 3]
            archived = read(PATHS["R24"] / "audit.json")["teachers"][name][lab]
            for v in nets:
                assert all(
                    s["scores"][v][k] == value for k, value in archived[v].items()
                )
        snapshots[name] = snaps
        inputs.update(feat)
    save(OUT / "windows.json", snapshots)
    save(OUT / "checks.json", dict(prefix=proof, changed=changed, teachers=teachers))
    swaps, dist = {}, {}
    for case in CASES:
        swaps[case], dist[case] = {}, {}
        for name, t in teachers.items():
            for off in range(-3, 1):
                key = f"{name}/{off}"
                src, donor = inputs[case], inputs[f"{name}-{t + off}"]
                dist[case][key] = comparison(src, donor)
                swaps[case][key] = {
                    v: interventions(net, src, donor) for v, net in nets.items()
                }
    trajectory = {}
    for dst in ("2202-R23-37", "2202-R23-38"):
        a, b = inputs["2202-R24-37"], inputs[dst]
        trajectory[dst] = dict(
            differences=comparison(a, b),
            swaps={v: interventions(net, a, b) for v, net in nets.items()},
        )
    save(OUT / "comparisons.json", dist)
    save(OUT / "swaps.json", swaps)
    save(OUT / "trajectory.json", trajectory)


if __name__ == "__main__":
    main()
