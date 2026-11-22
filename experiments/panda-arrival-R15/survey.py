"""Locate candidate native corrections across archived training observations."""

import sys
import numpy as np
import torch
from common import A, B, H, J, PARENT, R, check_layout, geom, read, save, sha

sys.path[:0] = list(map(str, [A / "src", A / "upstream", R, B / "panda-penetration-R12"]))
from geometry import hand_fk
from evidence import rows, stream
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.observation import CAMERAS, encode_observation
from policy.robofactory_dp_panda.lag_feedback import feedback_vector
from policy.robofactory_dp_panda.opening import view_descriptor
from policy.robofactory_dp_panda.request_history import History, fields
from policy.robofactory_dp_panda.codec import decode_payload


def sources():
    folders = sorted(H.glob("*/retest"))
    folders += sorted(R.glob("teach-*-v2"))
    for group in (
        B / "panda-blue-correction-R10/dataset.json",
        B / "panda-teacher20-20261117-9qr3up_n/data20/manifest.json",
    ):
        for e in read(group)["episodes"]:
            if e["split"] != "train":
                continue
            name = e["id"]
            root = (
                (
                    B / "panda-teacher-20261116-ekwkkru_-data-v3"
                    if name.startswith("teacher-v3-")
                    else group.parents[1] / "runs"
                )
                if "data20" in str(group)
                else group.parent
            )
            folders.append(root / name)
    return [f for f in folders if (f / "decisions/session.json").exists()]


@torch.inference_mode()
def main():
    part = int(sys.argv[1])
    torch.set_num_threads(2)
    assert sha(R / "trained.pt") == PARENT
    net, _ = load_checkpoint(R / "trained.pt", "cuda")
    net.eval()
    with np.load(B / "panda-immediate-R8/history.npz") as z:
        w = z["w"]
        bias = float(z["bias"])
    for folder in sources()[part::4]:
        d = folder / "decisions"
        scene = read(d / "session.json")["layout"]
        check_layout(scene)
        rs = rows(folder)
        dest = J / ("survey-" + str(folder.relative_to(B)).replace("/", "_") + ".json")
        if dest.exists():
            continue

        def pub(i):
            tag = f"decision-{i:06}"
            obs = read(d / (tag + "-request.json"))["observation"]
            with np.load(d / (tag + ".npz")) as z:
                return dict(
                    obs,
                    images={k: z[k] for k in CAMERAS},
                    **{k: z[k] for k in ("ee", "state", "control_target")},
                )

        event_end = next(
            (
                r["index"]
                for r in rs
                if r["returned_accepted"]
                and any(v["op"] == "begin_release" for v in r["payload"].get("requests", []))
            ),
            min(110, len(rs) - 1),
        )
        steps = {r["observation_step"] for r in rs[15 : event_end + 1]}
        if not steps:
            continue
        fs = {f["step"]: f for f in stream(folder, min(steps), max(steps)) if f["step"] in steps}
        binding = read(folder / "binding.json")
        fk = hand_fk(binding["configuration"])
        ov = torch.tensor(
            np.r_[view_descriptor(pub(0)["images"]["head_camera"]), False],
            dtype=torch.float32,
            device="cuda",
        )[None]
        audit = []
        for i in range(15, event_end + 1):
            f = fs[rs[i]["observation_step"]]
            if f["states"] != ["HELD"] * 3:
                continue
            m = np.array(f["poses"][0])
            start = geom(m, scene)
            distance = lambda g: np.hypot(g["xy_mm"], max(0, g["gap_mm"]))
            if distance(start) < 15 or distance(start) > 140:
                continue
            data = pub(i)
            if data["contact"]["pending"] is not None:
                continue
            hist = History()
            for row in rs[i - 8 : i]:
                hist.append(*fields(row["payload"]), row["feedback"])

            def selector(c, k):
                out = k.copy()
                out[4] += float(np.r_[c, hist.vector()] @ w + bias)
                return out

            net.decision_selector = selector
            frames = [encode_observation(pub(j), True, "matrix6d") for j in range(i - 2, i + 1)]
            obs = {k: torch.from_numpy(np.stack([v[k] for v in frames])[None]).cuda() for k in frames[0]}
            obs.update(
                opening_view=ov,
                copy_lag_feedback=torch.tensor(
                    feedback_vector(pub(i - 3)), dtype=torch.float32, device="cuda"
                )[None],
            )
            pred = net.predict_request(obs, torch.Generator(device="cuda").manual_seed(42))
            if pred["kind"] != 0:
                continue
            p = decode_payload(pred, data)
            if len(p["holding"]) != 3 or p["holding"][0].get("support") != "table":
                continue
            q = np.asarray(f["arm_feedback"][0]["tracking"]["measured"])
            rel = np.linalg.inv(fk(q)) @ m
            end = geom(fk(np.array(p["action"][:7])) @ rel, scene)
            audit.append(dict(i=i, start=start, end=end, correction=distance(start) - distance(end)))
        save(dest, dict(folder=str(folder), rows=audit))
        near = [v for v in audit if v["correction"] >= 15 and v["end"]["xy_mm"] < 25]
        print(
            folder.name,
            len(audit),
            sorted((round(abs(x["end"]["gap_mm"]), 2), x["i"]) for x in near)[:4],
            flush=True,
        )


if __name__ == "__main__":
    main()
