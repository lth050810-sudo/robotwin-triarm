"""Two frozen readouts on real action-boundary windows and bidirectional feature interventions."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PATHS = {"R19": BASE / "panda-teacher-release-R19", "R21": BASE / "panda-direction-R21"}
sys.path.insert(0, str(BASE / "panda-release-diagnosis-R18"))
import diagnose as prior
from diagnose import heads, read, save, sha

sys.path.insert(0, str(BASE / "panda-hold-window-20261121-R5"))
from window_eval import state_key, public_key


def measure(net, z, h):
    p = prior.logits(net, z, h)
    return dict(
        kind=heads.KINDS[p["kind"]],
        members=p["members"],
        support=p["support"],
        ticks=p["ticks"],
        release_q=p["release_minus_move"],
        release_ee=p["selected"][6] - p["selected"][1],
        three_one=p["three_minus_one"],
        ee_q=p["selected"][1] - p["selected"][0],
        raw_support=p["support_logits"],
    )


def windows(name, folder, cut, native, nets):
    rows = heads.rows(folder)
    last = min(cut + 3, len(rows) - 1)
    recovered = name == "2201-R21"
    if recovered:
        assert len(rows) == cut
        last = cut
    events = range(cut - 3, last + 1)
    sample_rows = list(rows)
    if recovered:
        sample_rows.append(
            dict(
                observation_step=read(folder / f"prediction-{cut:06}.json")[
                    "observation_step"
                ]
            )
        )
    geo = heads.geometry(folder, sample_rows, events)
    snapshots, cached = [], {}
    for j in events:
        anchor = recovered and j == cut
        if anchor:
            method = read(OUT / "method.json")["method"]
            candidate = read(OUT / "candidates.json")[method]
            src = OUT / "candidates" / method
        else:
            src = folder
        z, h, metadata = heads.encode(src, rows, j)
        public = read(src / "decisions" / (heads.tag(j) + "-request.json"))[
            "observation"
        ]
        scores = {v: prior.logits(net, z, h) for v, net in nets.items()}
        errors = None
        if anchor:
            assert (
                candidate["original_decision_replica"]
                and candidate["score"] == scores[native]
            )
            errors = candidate["errors"]
        elif native:
            errors = prior.verify_online(folder, j, h, scores[native])
        if native:
            if not anchor:
                assert max(errors.values()) < 1.5e-4
            pred = read(folder / f"prediction-{j:06}.json")["prediction"]
            for k in ("kind", "members", "support", "duration"):
                assert pred[k] == scores[native]["ticks" if k == "duration" else k], (
                    name,
                    j,
                    k,
                )
        else:
            pred = None
        actual = prior.action(rows[j]) if j < len(rows) else None
        obs_file = src / "decisions" / (heads.tag(j) + ".npz")
        if recovered and j == cut:
            original = read(folder / "result.json")
            assert (
                original["validation"]["passed"]
                and "Release requires explicit support" in original["error"]
            )
            assert (
                prior.decode_check(scores[native], public)["error"]
                == "Release requires explicit support"
            )
            before = state_key(folder, public["sim_step"])
            after = candidate["replay_physics"]
            assert before and before == candidate["original_physics"]
            save(
                OUT / "recovery-check.json",
                dict(
                    verified_prefix_requests=cut,
                    verified_prefix_observations=cut,
                    issued_at_target=False,
                    method=method,
                    exact_online_scores=max(errors.values()) == 0,
                    sim_step=public["sim_step"],
                    original_physics_sha=before,
                    replay_physics_sha=after,
                    replayed_public_sha=public_key(src, j),
                    replayed_npz_sha=sha(obs_file),
                    original_online_log_max_abs_error=errors,
                ),
            )
        snapshots.append(
            dict(
                event=j,
                step=public["sim_step"],
                geometry=geo[public["sim_step"]],
                public=metadata["window"][-1],
                robot=metadata["robot_window"][-1],
                observation=str(obs_file.relative_to(BASE)),
                file_sha=sha(obs_file),
                public_hash=public_key(src, j),
                previous_eight=[
                    dict(
                        **prior.action(r),
                        payload=r["payload"],
                        start=r["observation_step"],
                        end=r["end_step"],
                    )
                    for r in rows[j - 8 : j]
                ],
                history_vector=h.tolist(),
                actual=actual,
                native_prediction=pred,
                native_online_heads=json.loads(
                    (folder.parent / "heads.jsonl").read_text().splitlines()[j]
                )
                if native
                else None,
                frame_source=method if anchor else "archive",
                scores=scores,
                online_max_error=errors,
            )
        )
        cached[j - cut] = (z, h)
    return dict(name=name, event=cut, native=native, frames=snapshots), cached


def groups(net):
    full = slice(None)
    cams = slice(0, 2048)
    low = slice(2048, None)
    gs = {
        "history": [],
        "all": [(full, full)],
        "rgb": [(full, cams)],
        "low": [(full, low)],
        "current": [(2, full)],
        "past": [(slice(0, 2), full)],
        "current_rgb": [(2, cams)],
        "past_rgb": [(slice(0, 2), cams)],
        "current_low": [(2, low)],
        "past_low": [(slice(0, 2), low)],
    }
    for i, cam in enumerate(net.encoder.rgb_keys):
        s = slice(i * 512, (i + 1) * 512)
        gs[cam] = [(full, s)]
        for t in range(3):
            gs[f"{cam}_t{t - 2}"] = [(t, s)]
    gs["head_right"] = gs["head_camera"] + gs["right_camera"]
    gs["left_third"] = gs["left_camera"] + gs["third_camera"]
    gs.update(
        {
            name: [(full, cols)]
            for name, cols in heads.groups.items()
            if name != "cameras"
        }
    )
    return gs


def intervention(net, a, b):
    source, h = a
    donor, dh = b
    out = {}
    for name, parts in groups(net).items():
        z = source.clone()
        for t, c in parts:
            z[t, c] = donor[t, c]
        out[name] = measure(net, z, dh if name in {"all", "history"} else h)
    assert out["all"] == measure(net, donor, dh)
    old = measure(net, source, h)
    assert all(
        out["history"][k] == old[k]
        for k in ("release_q", "ee_q", "three_one", "raw_support")
    )
    return out


def contribution(net, a, b):
    src, h = a
    dst, _ = b
    spec = groups(net)

    def explain(parts):
        values = {}
        for mask in range(1 << len(parts)):
            z = src.clone()
            for j, slices in enumerate(parts.values()):
                if mask & (1 << j):
                    for t, c in slices:
                        z[t, c] = dst[t, c]
            m = measure(net, z, h)
            values[mask] = np.array(
                [m[k] for k in ("release_q", "release_ee", "three_one", "ee_q")]
            )
        n = len(parts)
        out = {}
        for j, name in enumerate(parts):
            out[name] = sum(
                (values[k | (1 << j)] - v) / (n * math.comb(n - 1, k.bit_count()))
                for k, v in values.items()
                if not k & (1 << j)
            ).tolist()
        np.testing.assert_allclose(
            np.sum(list(out.values()), axis=0), values[2**n - 1] - values[0], atol=1e-5
        )
        return out

    by_sensor = {k: spec[k] for k in net.encoder.rgb_keys}
    by_sensor.update(
        robot=[(slice(None), slice(2048, 2123))],
        other_public=[(slice(None), slice(2123, None))],
    )
    by_time = {
        f"t{t - 2}_{g}": [(t, c)]
        for t in range(3)
        for g, c in (("rgb", slice(0, 2048)), ("low", slice(2048, None)))
    }
    return dict(
        margins=["release_q", "release_ee", "three_one", "ee_q"],
        sensors=explain(by_sensor),
        time=explain(by_time),
    )


def pictures(cases):
    for cam in heads.CAMERAS:
        image = Image.new("RGB", (7 * 224, len(cases) * 188), "white")
        draw = ImageDraw.Draw(image)
        for row, (name, c) in enumerate(cases.items()):
            for col, f in enumerate(c["frames"]):
                with np.load(BASE / f["observation"]) as z:
                    picture = Image.fromarray(z[cam]).resize((224, 168))
                x, y = 224 * col, 188 * row
                image.paste(picture, (x, y + 20))
                draw.text(
                    (x + 2, y + 1),
                    f"{name}   e{f['event']}   t{col - 3:+d}",
                    fill="black",
                )
        image.save(OUT / (cam + ".jpg"), quality=86)


@torch.inference_mode()
def main():
    nets = {
        v: prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in PATHS.items()
    }
    for v, p in PATHS.items():
        assert sha(p / "trained.pt") == read(p / "training.json")["weights"]
        for k, tensor in heads.model.state_dict().items():
            if k.startswith(("encoder.", "context.")) or k in (
                "low_center",
                "low_scale",
            ):
                assert torch.equal(tensor, nets[v].state_dict()[k])
    teachers = read(PATHS["R21"] / "admission.json")["admitted"]
    assert len(teachers) == 8
    cases, features = {}, {}
    for case in ("2201", "2202"):
        for v, p in PATHS.items():
            key = case + "-" + v
            cases[key], features[key] = windows(
                key, p / f"{v}-202611{case}/retest", 38, v, nets
            )
    for name, m in teachers.items():
        cases[name], features[name] = windows(
            name, PATHS["R21"] / name / "retest", m["event"], None, nets
        )
        f = cases[name]["frames"]
        assert (
            f[2]["actual"]["members"] == [True] * 3
            and f[3]["actual"]["kind"] == "begin_release"
        )
        assert f[3]["actual"]["accepted"] and f[3]["actual"]["members"] == [
            True,
            False,
            False,
        ]
    for case in ("2201", "2202"):
        for relative in (-3, -2, -1, 0):
            left, right = [features[case + "-" + v][relative] for v in PATHS]
            eq = torch.equal(left[0], right[0]) and np.array_equal(left[1], right[1])
            assert eq == (case == "2202" or relative < 0)
    save(OUT / "windows.json", cases)
    pictures(cases)
    swaps = {}
    for case in ("2201-R21", "2202-R21"):
        a = features[case][0]
        for n in teachers:
            for offset in (-3, -1, 0):
                b = features[n][offset]
                key = f"{case}__{n}__{offset}"
                swaps[key] = {
                    v: dict(
                        to_teacher=intervention(net, a, b),
                        to_rollout=intervention(net, b, a),
                    )
                    for v, net in nets.items()
                }
    save(OUT / "swaps.json", swaps)
    crosses = {}
    for name, left, right in [
        ("2201_trajectory", ("2201-R19", 0), ("2201-R21", 0)),
        ("layouts", ("2201-R21", 0), ("2202-R21", 0)),
        ("2201_last_step", ("2201-R21", -1), ("2201-R21", 0)),
        ("2202_last_step", ("2202-R21", -1), ("2202-R21", 0)),
    ]:
        a, b = features[left[0]][left[1]], features[right[0]][right[1]]
        crosses[name] = dict(
            source=left,
            target=right,
            versions={
                v: dict(
                    source=measure(net, *a),
                    target=measure(net, *b),
                    swaps=intervention(net, a, b),
                    shapley=contribution(net, a, b),
                )
                for v, net in nets.items()
            },
        )
    save(OUT / "crosses.json", crosses)


if __name__ == "__main__":
    main()
