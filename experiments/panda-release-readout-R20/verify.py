"""Verify offline captures against actual training inputs and produce compact tables and checksums."""

import math
import numpy as np
import torch
from replay import HERE, BASE, R17, R19, NATIVE, read, save, sha, heads
import importlib.util


@torch.inference_mode()
def main():
    w = read(HERE / "windows.json")
    s = read(HERE / "swaps.json")
    u = read(HERE / "updates.json")
    assert len(s) == 8 and len(w) == 9 and u["checkpoint_head_bitwise_equal"]
    spec = importlib.util.spec_from_file_location("archived_r17", R17 / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    net, _ = train.load_checkpoint(R19 / "trained.pt", "cuda")
    net.eval()
    native = np.diff(
        [f["physical"]["signed_xy_mm"] for f in w[NATIVE]["frames"][-2:]], axis=0
    )[0]
    overview = {}
    for ep in read(R19 / "dataset.json")["episodes"]:
        n = ep["id"]
        ws = w[n]
        rec = ep["records"]
        input_frames = [
            train.frame(BASE / r["observation_file"], r["observation"])
            for r in rec[1:4]
        ]
        trained = train.context(net, input_frames)
        folder = BASE / ws["path"]
        z, h, _ = heads.encode(folder, heads.rows(folder), ws["event"])
        context = net.context(z.reshape(1, -1))[0].cpu().numpy()
        err = float(np.abs(context - trained).max())
        assert err <= 0.00015, (n, err)
        for pair in ("R17", "R19"):
            for which in ("native_receives", "teacher_receives"):
                old = w[NATIVE if which == "native_receives" else n]["frames"][-1][
                    "scores"
                ][pair]
                same = s[n][pair][which]["history"]
                assert (
                    same["kind"] == old["kind"]
                    and same["members"] == old["members"]
                    and same["release_move"] == old["release_minus_move"]
                )
        f = ws["frames"][-3:]
        assert all(
            list(a["public"]["states"].values()) == ["HELD"] * 3
            and a["public"]["pending"] is None
            for a in f
        )
        assert (
            rec[2]["label"]["kind"] in (0, 1)
            and rec[2]["label"]["members"] == [True] * 3
        )
        assert f[-2]["actual"]["accepted"] and f[-1]["actual"]["members"] == [
            True,
            False,
            False,
        ]
        v = np.diff([a["physical"]["signed_xy_mm"] for a in f[-2:]], axis=0)[0]
        overview[n] = dict(
            training_context_max_abs_error=err,
            last_delta_xy_mm=v.tolist(),
            angle_to_native_deg=float(
                np.degrees(
                    np.arccos(
                        np.clip(
                            native @ v / np.linalg.norm(native) / np.linalg.norm(v),
                            -1,
                            1,
                        )
                    )
                )
            ),
            family=ws["family"],
            xy_mm=[a["physical"]["xy_mm"] for a in f],
            gap_mm=[a["physical"]["gap_mm"] for a in f],
            previous_steps=[a["public"]["feedback"]["executed_steps"] for a in f],
            R17=[
                [
                    a["scores"]["R17"][k]
                    for k in ["kind", "release_minus_move", "three_minus_one"]
                ]
                for a in f
            ],
            R19=[
                [
                    a["scores"]["R19"][k]
                    for k in ["kind", "release_minus_move", "three_minus_one"]
                ]
                for a in f
            ],
        )
    totals = {}
    for version in ("R17", "R19"):
        for side in ["native_receives", "teacher_receives"]:
            counts = {}
            for key in next(iter(s.values()))[version][side]:
                cases = [d[version][side][key] for d in s.values()]
                counts[key] = dict(
                    begin=sum(v["kind"] == 6 for v in cases),
                    single=sum(v["members"] == [True, False, False] for v in cases),
                    complete=sum(
                        v["kind"] == 6
                        and v["members"] == v["support"] == [True, False, False]
                        and v["ticks"] == 100
                        for v in cases
                    ),
                )
            totals[version + "_" + side] = counts
    for k in ("release_move", "three_one"):
        val = sum(q[k] for q in u["contributions"].values())
        assert math.isclose(val, u["observed_delta"][k], abs_tol=0.002)
    save(
        HERE / "summary.json",
        dict(native_delta_xy_mm=native.tolist(), examples=overview, swaps=totals),
    )
    frozen = (HERE / "frozen-before.sha256").read_text().splitlines()
    after = []
    for row in frozen:
        digest, name = row.split("  ", 1)
        assert sha(BASE / name) == digest, name
        after.append(f"{digest}  {name}")
    (HERE / "frozen-after.sha256").write_text("\n".join(after) + "\n")
    assert (HERE / "frozen-after.sha256").read_bytes() == (
        HERE / "frozen-before.sha256"
    ).read_bytes()
    files = sorted(
        [
            *HERE.glob("*.py"),
            *HERE.glob("*.jpg"),
            *HERE.glob("*.json"),
            *HERE.glob("frozen-*.sha256"),
        ]
    )
    (HERE / "delivery.sha256").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in files)
    )


if __name__ == "__main__":
    main()
