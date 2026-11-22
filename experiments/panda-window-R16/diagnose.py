"""Frozen R15 coverage and paired input interventions. No training or actions."""

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R15 = BASE / "panda-arrival-R15"
sys.path[:0] = [str(R15), str(BASE / "panda-release-R14")]
from common import check_layout, read, save, sha
from admit import verify
import heads
from evidence import rows, stream
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.codec import KINDS, decode_payload


def verify_issued(folder, row):
    i = row["index"]
    prediction = read(folder / f"prediction-{i:06}.json")
    assert prediction["observation_step"] == row["observation_step"]
    prefix = folder / f"decisions/decision-{i:06}"
    public = read(prefix.with_name(prefix.name + "-request.json"))["observation"]
    with np.load(prefix.with_suffix(".npz")) as data:
        issued = decode_payload(
            prediction["prediction"], dict(public, ee=data["ee"], control_target=data["control_target"])
        )
    assert issued == row["payload"], (folder, i)


def inventory(folder, start, origins):
    """Measure every physically advanced, held-to-held model move in this branch."""
    result = read(folder / "result.json")
    assert result["validation"]["passed"] and result["source_unchanged"]
    layout = read(folder / "decisions/session.json")["layout"]
    check_layout(layout)
    rs = rows(folder)
    for row in rs[start:]:
        if origins.get(row["index"]) == "model":
            verify_issued(folder, row)
    events = [
        r
        for r in rs[start:]
        if origins.get(r["index"]) == "model"
        and r["payload"]["kind"] == "move"
        and r["returned_accepted"]
        and r["end_step"] > r["observation_step"]
        and r["index"] + 1 < len(rs)
    ]
    if not events:
        return []
    steps = {r[key] for r in events for key in ("observation_step", "end_step")}
    from common import geom

    geometry = {
        f["step"]: geom(np.array(f["poses"][0]), layout)
        for f in stream(folder, min(steps), max(steps))
        if f["step"] in steps and f["states"] == ["HELD"] * 3
    }
    found = []
    for r in events:
        i = r["index"]
        a, b = r["observation_step"], r["end_step"]
        if a not in geometry or b not in geometry:
            continue
        assert rs[i + 1]["observation_step"] == b
        ob = read(folder / f"decisions/decision-{i + 1:06}-request.json")["observation"]
        if ob["contact"]["pending"] is not None:
            continue
        before, after = geometry[a], geometry[b]
        model3 = all(
            origins.get(j) == "model"
            and rs[j]["payload"]["kind"] == "move"
            and rs[j]["returned_accepted"]
            and rs[j]["end_step"] > rs[j]["observation_step"]
            for j in range(i - 2, i + 1)
        )
        found.append(
            dict(
                folder=str(folder.relative_to(BASE)),
                event=i + 1,
                layout=layout["layout_id"],
                before=before,
                after=after,
                horizontal_gain=before["xy_mm"] - after["xy_mm"],
                issued_by_model3=all(origins.get(j) == "model" for j in range(i - 2, i + 1)),
                model3=model3,
                in_zone=after["xy_mm"] < 25,
                ready=after["xy_mm"] < 25 and -1 <= after["gap_mm"] <= 0.3,
                timing_passed=result["timing"]["passed"],
            )
        )
    return found


def scan():
    records = []
    for folder in sorted(R15.glob("*/retest")):
        run = folder.parent
        if not (folder / "result.json").exists() or run.name.startswith("R15-"):
            continue
        if (run / "trials.json").exists():
            origins = {t["i"]: t["origin"] for t in read(run / "trials.json")}
            if origins:
                records.extend(inventory(folder, min(origins), origins))
        elif run.name.startswith("native-"):
            cut = 33 if run.name.startswith("native-0-") else 40
            stop = (
                read(run / "arrival.json")["event"]
                if (run / "arrival.json").exists()
                else len(rows(folder))
            )
            records.extend(inventory(folder, cut, {i: "model" for i in range(cut, stop)}))
    return records


@torch.inference_mode()
def score(net, packed, history):
    ctx = net.context(packed.reshape(1, -1))
    kind, members, support, duration, *_ = net.heads(ctx)
    v = kind[0, 2].cpu().numpy().copy()
    v[4] += float(np.r_[ctx[0].cpu().numpy(), history] @ heads.w + heads.b)
    k = int(v.argmax())
    mask = net.decode_members(members[0, 2], k)
    return dict(
        kind=KINDS[k],
        margin=float(v[6] - v[0]),
        arms=mask.tolist(),
        support=((support[0, 2] > 0) & mask).tolist(),
        ticks=int(duration[0, 2].argmax()) + 1,
    )


def interventions(net, base, donor, history):
    changes = {
        "past": (slice(0, 2), slice(None)),
        "current": (2, slice(None)),
        "past_rgb": (slice(0, 2), slice(0, 2048)),
        "current_rgb": (2, slice(0, 2048)),
        "past_low": (slice(0, 2), slice(2048, None)),
        "current_low": (2, slice(2048, None)),
    }
    for camera_id, camera in enumerate(net.encoder.rgb_keys):
        changes["past_" + camera] = (slice(0, 2), slice(camera_id * 512, (camera_id + 1) * 512))
        changes["current_" + camera] = (2, slice(camera_id * 512, (camera_id + 1) * 512))
    out = {}
    for key, slices in changes.items():
        trial = base.clone()
        trial[slices] = donor[slices]
        out[key] = score(net, trial, history)
    return out


def main():
    records = scan()
    save(HERE / "inventory.json", records)
    assert sha(R15 / "trained.pt") == read(R15 / "training.json")["weights"]
    net, _ = load_checkpoint(R15 / "trained.pt", "cuda")
    # The shared encoder is bitwise identical; only decision-head rows were trained.
    assert all(
        torch.equal(a, b)
        for a, b in zip(net.encoder.state_dict().values(), heads.model.encoder.state_dict().values())
    )
    control = R15 / "R15-2026112202/retest"
    base, h, _ = heads.encode(control, rows(control), 38)
    ref = score(net, base, h)
    logged = read(R15 / "same-frame.json")["38"]["R15"]
    assert ref["kind"] == logged["choice"] and np.isclose(
        ref["margin"], logged["begin_release"] - logged["move"], atol=1e-4
    )
    donors = {}
    for name, validation in read(R15 / "window-transfer.json").items():
        run = R15 / name
        _, metric = verify(run)
        cut = metric["event"]
        folder = run / "retest"
        z, history, _ = heads.encode(folder, rows(folder), cut)
        original = score(net, z, history)
        assert original["kind"] == validation["decisions"]["0"]["R15"]["kind"]
        forward = interventions(net, base, z, h)
        reverse = interventions(net, z, base, history)
        assert np.isclose(forward["current"]["margin"], reverse["past"]["margin"], atol=1e-5)
        assert np.isclose(forward["past"]["margin"], reverse["current"]["margin"], atol=1e-5)
        donors[name] = dict(
            training=validation["in_training"],
            event=cut,
            real=original,
            only_eight_request_history=score(net, base, history),
            heldout_receives=forward,
            teacher_receives=reverse,
        )
    near = []
    geometric = []
    for r in records:
        if r["ready"] or (r["in_zone"] and r["horizontal_gain"] >= 30):
            f = BASE / r["folder"]
            z, hh, _ = heads.encode(f, rows(f), r["event"])
            entry = dict(**r, readout=score(net, z, hh))
            if r["ready"]:
                geometric.append(entry)
            if r["horizontal_gain"] >= 30:
                near.append(entry)
    save(
        HERE / "diagnosis.json",
        dict(control=ref, donors=donors, large_in_zone=near, geometric_ready=geometric),
    )


if __name__ == "__main__":
    main()
