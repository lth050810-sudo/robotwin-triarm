"""Paired offline replay of the frozen timing and membership readouts."""

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R15 = BASE / "panda-arrival-R15"
R17 = BASE / "panda-paired-R17"
sys.path[:0] = [str(R15), str(BASE / "panda-release-R14")]
from common import read, save, sha
from admit import verify
import heads
from policy.robofactory_dp_panda.codec import decode_payload
from policy.robofactory_dp_panda.train import load_checkpoint


def action(row):
    kind, members = heads.fields(row["payload"])
    entries = row["payload"].get("holding", row["payload"].get("requests", []))
    return dict(
        event=row["index"],
        kind=heads.KINDS[kind],
        members=members,
        supports=[e.get("support") for e in entries],
        accepted=row["returned_accepted"],
        steps=row["feedback"]["executed_steps"],
        reason=row["feedback"].get("reason"),
        detail=row["feedback"].get("detail"),
    )


def sources():
    manifests = [
        BASE / "panda-teacher20-20261117-9qr3up_n/data20/manifest.json",
        BASE / "panda-blue-correction-R10/dataset.json",
        BASE / "panda-onpolicy-R13/dataset.json",
        R15 / "dataset.json",
    ]
    trained = read(R17 / "training.json")["positives"]
    truth = {(v["group"], v["episode"]): v for v in trained}
    for group, manifest in enumerate(manifests):
        for ep in read(manifest)["episodes"]:
            if ep["split"] != "train":
                continue
            name = ep["id"]
            pos = truth[(group, name)]
            row = ep["records"][pos["index"]]
            assert row["positive_label"] and row["label"]["kind"] == 6
            if group == 0:
                root = (
                    BASE / "panda-teacher-20261116-ekwkkru_-data-v3"
                    if name.startswith("teacher-v3-")
                    else manifest.parents[1] / "runs"
                )
                folder = root / name
            else:
                folder = Path(row["observation_file"]).parent.parent
            i = row.get("source_event", row.get("source_decision"))
            assert sha(folder / "decisions" / (heads.tag(i) + ".npz")) == pos["sha"]
            yield name, folder, i, f"train{group}"
    for name, v in read(R15 / "window-transfer.json").items():
        if not v["in_training"]:
            _, metric = verify(R15 / name)
            assert metric["event"] == v["cut"]
            yield name, R15 / name / "retest", v["cut"], "validation"
    for i in [38, 55]:
        yield f"policy-{i}", R17 / "R17-2026112202/retest", i, "rollout"


def logits(net, z, h):
    ctx = net.context(z.reshape(1, -1))
    k, m, s, d, *_ = net.heads(ctx)
    k, m, s = [t[0, 2].cpu().numpy() for t in (k, m, s)]
    selected = k.copy()
    selected[4] += float(np.r_[ctx[0].cpu().numpy(), h] @ heads.w + heads.b)
    kind = int(selected.argmax())
    mask = net.decode_members(torch.tensor(m), kind).numpy()
    return dict(
        kind=kind,
        move=float(selected[0]),
        release=float(selected[6]),
        release_minus_move=float(selected[6] - selected[0]),
        three_minus_one=float(m[7] - m[1]),
        selected=selected.tolist(),
        raw_kind=k.tolist(),
        member_logits=m.tolist(),
        support_logits=s.tolist(),
        members=mask.tolist(),
        support=((s > 0) & mask).tolist(),
        ticks=int(d[0, 2].argmax()) + 1,
    )


def decode_check(score, public):
    prediction = dict(
        kind=score["kind"],
        members=score["members"],
        support=score["support"],
        duration=score["ticks"],
    )
    assert prediction["kind"] == 6
    try:
        return dict(payload=decode_payload(prediction, public))
    except ValueError as error:
        return dict(error=str(error))


def verify_online(folder, i, h, score):
    logged = json.loads((folder.parent / "heads.jsonl").read_text().splitlines()[i])
    errors = {}
    for name, old, new in [
        ("kind", logged["selection_logits"], score["selected"]),
        ("members", logged["member_logits"], score["member_logits"]),
        ("support", logged["support_logits"], score["support_logits"]),
        ("history", logged["history"], h),
    ]:
        errors[name] = float(np.max(np.abs(np.array(old) - new)))
        assert errors[name] < 0.00015, (folder, i, name, errors)
    assert logged["selected_kind"] == score["kind"]
    return errors


def capture(name, folder, i, split, nets):
    rs = heads.rows(folder)
    z, h, meta = heads.encode(folder, rs, i)
    g = heads.geometry(folder, rs, range(i - 2, i + 1))
    if split != "rollout":
        assert rs[i]["returned_accepted"] and rs[i]["payload"] == dict(
            kind="contact",
            duration_steps=100,
            requests=[
                dict(op="begin_release", arm="arm_0", object="block_0", support="table")
            ],
        )
        assert not any(
            r["returned_accepted"]
            and any(
                e["op"] == "begin_release" and e["arm"] == "arm_0"
                for e in r["payload"].get("requests", [])
            )
            for r in rs[:i]
        )
    result = dict(
        split=split,
        event=i,
        folder=str(folder.relative_to(BASE)),
        history=[action(r) for r in rs[i - 8 : i]],
        issued=action(rs[i]),
        frames=[],
    )
    for j in range(i - 2, i + 1):
        p = folder / "decisions" / (heads.tag(j) + ".npz")
        with np.load(p) as data:
            cams = {
                cam: hashlib.sha256(data[cam].tobytes()).hexdigest()
                for cam in heads.CAMERAS
            }
        zj, hj, _ = heads.encode(folder, rs, j) if j < i else (z, h, meta)
        f = dict(
            event=j,
            public=meta["window"][j - i + 2],
            robot=meta["robot_window"][j - i + 2],
            blue_geometry=g[rs[j]["observation_step"]],
            camera_sha256=cams,
            npz_sha256=sha(p),
            scores={v: logits(net, zj, hj) for v, net in nets.items()},
        )
        if split == "rollout":
            f["R17_native_log_error"] = verify_online(folder, j, hj, f["scores"]["R17"])
            if i == 38:
                control = R15 / "R15-2026112202/retest"
                f["R15_native_log_error"] = verify_online(
                    control, j, hj, f["scores"]["R15"]
                )
                assert f["npz_sha256"] == sha(control / "decisions" / p.name)
                assert (
                    read(folder / "decisions" / (heads.tag(j) + "-request.json"))[
                        "observation"
                    ]
                    == read(control / "decisions" / (heads.tag(j) + "-request.json"))[
                        "observation"
                    ]
                )
        result["frames"].append(f)
    if split == "validation":
        public = read(folder / "decisions" / (heads.tag(i) + "-request.json"))[
            "observation"
        ]
        result["decode"] = {}
        for v, score in result["frames"][-1]["scores"].items():
            corrected = dict(score, members=[True, False, False])
            # Isolate the membership choice, keep original support logits, duration and kind.
            corrected["support"] = [
                bool(corrected["members"][k] and score["support_logits"][k] > 0)
                for k in range(3)
            ]
            result["decode"][v] = dict(
                predicted=decode_check(score, public),
                one_arm=decode_check(corrected, public),
            )
            assert result["decode"][v]["one_arm"]["payload"] == rs[i]["payload"]
    return result, z, h


def margins(net, trials):
    # Match the singleton GEMM used by the recorded deployment for every coalition.
    contrasts = []
    for trial in trials:
        ctx = net.context(trial.reshape(1, -1))
        k, m, *_ = net.heads(ctx)
        contrasts.append(
            torch.stack((k[0, 2, 6] - k[0, 2, 0], m[0, 2, 7] - m[0, 2, 1]))
        )
    return torch.stack(contrasts).cpu().numpy()


def contrast(nets, base, donor, h, donor_h):
    # All coalitions of the three time points, each split into RGB and public state.
    names = [f"{t}_{group}" for t in ["t-2", "t-1", "t"] for group in ["rgb", "low"]]
    trials = base.repeat(64, 1, 1)
    for mask in range(64):
        for bit in range(6):
            if mask & (1 << bit):
                cols = slice(0, 2048) if bit % 2 == 0 else slice(2048, None)
                trials[mask, bit // 2, cols] = donor[bit // 2, cols]
    # One-factor swaps on all three frames resolve subgroup sensitivities without assuming additivity.
    groups = dict(heads.groups)
    for j, c in enumerate(heads.model.encoder.rgb_keys):
        groups[c] = slice(512 * j, 512 * (j + 1))
    sub = base.repeat(len(groups), 1, 1)
    for j, cols in enumerate(groups.values()):
        sub[j, :, cols] = donor[:, cols]
    out = {}
    for version, net in nets.items():
        scores = margins(net, trials)
        phis = []
        for j in range(6):
            phi = np.zeros(2)
            for mask in range(64):
                if not mask & (1 << j):
                    n = mask.bit_count()
                    phi += (scores[mask | (1 << j)] - scores[mask]) / (
                        6 * math.comb(5, n)
                    )
            phis.append(phi)
        assert np.allclose(np.sum(phis, axis=0), scores[-1] - scores[0], atol=0.0001)
        real = logits(net, base, h)
        swapped = logits(net, base, donor_h)
        assert (
            real["release_minus_move"] == swapped["release_minus_move"]
            and real["member_logits"] == swapped["member_logits"]
        )
        other = logits(net, donor, donor_h)
        assert np.allclose(
            scores[[0, -1]],
            [[r["release_minus_move"], r["three_minus_one"]] for r in (real, other)],
            atol=0.0002,
        )
        shifts = margins(net, sub) - scores[0]
        out[version] = dict(
            shapley=dict(zip(names, np.array(phis).tolist())),
            subgroup_delta=dict(zip(groups, shifts.tolist())),
            past_only=scores[15].tolist(),
            current_only=scores[48].tolist(),
            rgb_only=scores[21].tolist(),
            low_only=scores[42].tolist(),
            source=scores[0].tolist(),
            teacher=scores[-1].tolist(),
            history_only=dict(
                hold_delta=swapped["selected"][4] - real["selected"][4],
                kind=swapped["kind"],
            ),
        )
    return out


def images(windows):
    selected = ["policy-38", "policy-55"] + [
        n for n, w in windows.items() if w["split"] == "validation"
    ]
    selected.append(next(n for n, w in windows.items() if w["split"] == "train3"))
    for cam in heads.CAMERAS:
        sheet = Image.new("RGB", (3 * 320, len(selected) * 266), "white")
        pen = ImageDraw.Draw(sheet)
        for y, name in enumerate(selected):
            w = windows[name]
            for t, f in enumerate(w["frames"]):
                p = BASE / w["folder"] / "decisions" / (heads.tag(f["event"]) + ".npz")
                with np.load(p) as z:
                    frame = Image.fromarray(z[cam])
                sheet.paste(frame, (320 * t, 266 * y + 23))
                pen.text(
                    (320 * t + 4, 266 * y + 3),
                    f"{name}  e{f['event']}  {['t-2', 't-1', 't'][t]}",
                    fill="black",
                )
        sheet.save(HERE / (cam + ".jpg"), quality=89)


@torch.inference_mode()
def main():
    nets = {
        v: load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in [("R15", R15), ("R17", R17)]
    }
    for net in nets.values():
        for key, param in heads.model.state_dict().items():
            if key.startswith(("encoder.", "context.")) or key in (
                "low_center",
                "low_scale",
            ):
                assert torch.equal(param, net.state_dict()[key])
    windows = {}
    encoded = {}
    for name, folder, i, split in sources():
        windows[name], z, h = capture(name, folder, i, split, nets)
        encoded[name] = (z, h)
    assert len(windows) == 38
    save(HERE / "windows.json", windows)
    images(windows)
    experiments = {}
    for name, w in windows.items():
        if w["split"] not in {"rollout", "validation"}:
            continue
        z, h = encoded[name]
        donors = {}
        for d, dw in windows.items():
            if not dw["split"].startswith("train"):
                continue
            dz, dh = encoded[d]
            donors[d] = contrast(nets, z, dz, h, dh)
        assert len(donors) == 34
        experiments[name] = donors
    save(HERE / "contrasts.json", experiments)


if __name__ == "__main__":
    main()
