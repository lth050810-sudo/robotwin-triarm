"""Search frozen R13 diffusion draws on training observations only; never edit a command."""

import sys
import numpy as np
import torch
from common import A, B, H, J, PARENT, R, check_layout, geom, read, save, sha

sys.path[:0] = list(map(str, [A / "src", A / "upstream", R, B / "panda-penetration-R12"]))
from geometry import hand_fk
from evidence import rows, stream
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.observation import CAMERAS, encode_observation
from policy.robofactory_dp_panda.codec import decode_payload
from policy.robofactory_dp_panda.lag_feedback import feedback_vector
from policy.robofactory_dp_panda.opening import view_descriptor
from policy.robofactory_dp_panda.request_history import History, fields

case, idx = sys.argv[1:3]
i = int(idx)
folder = H / case / "retest"
d = folder / "decisions"


def tag(j):
    return f"decision-{j:06}"


def public(j):
    data = read(d / (tag(j) + "-request.json"))["observation"]
    with np.load(d / (tag(j) + ".npz")) as z:
        return dict(
            data, images={k: z[k] for k in CAMERAS}, **{k: z[k] for k in ("state", "ee", "control_target")}
        )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    scene = read(d / "session.json")["layout"]
    check_layout(scene)
    assert sha(R / "trained.pt") == PARENT
    net, _ = load_checkpoint(R / "trained.pt", "cuda")
    net.eval()
    data = public(i)
    records = rows(folder)
    hist = History()
    for row in records[i - 8 : i]:
        hist.append(*fields(row["payload"]), row["feedback"])
    with np.load(B / "panda-immediate-R8/history.npz") as z:
        w = z["w"]
        b = float(z["bias"])

    def select(c, k):
        out = k.copy()
        out[4] += float(np.r_[c, hist.vector()] @ w + b)
        return out

    net.decision_selector = select
    frames = [encode_observation(public(j), True, "matrix6d") for j in range(i - 2, i + 1)]
    obs = {k: torch.from_numpy(np.stack([f[k] for f in frames])[None]).cuda() for k in frames[0]}
    obs["copy_lag_feedback"] = torch.tensor(
        feedback_vector(public(i - 3)), dtype=torch.float32, device="cuda"
    ).reshape(1, 5)
    obs["opening_view"] = torch.tensor(
        np.r_[view_descriptor(public(0)["images"]["head_camera"]), False],
        dtype=torch.float32,
        device="cuda",
    )[None]
    ctx = net.features(obs)
    net.features = lambda _: ctx
    kind = net.heads(ctx)[0]
    cond = net.diffusion_condition(ctx, kind)

    def single(seed):
        pred = net.predict_request(obs, torch.Generator(device="cuda").manual_seed(seed))
        return decode_payload(pred, data)

    s = single(42)
    print("kind", s["kind"], s.get("action_type"), s.get("holding"), flush=True)
    assert (
        s.get("action_type") == "qpos"
        and len(s["holding"]) == 3
        and s["holding"][0].get("support") == "table"
    )
    step = data["sim_step"]
    f = next(stream(folder, step, step))
    fk = hand_fk(read(folder / "binding.json")["configuration"])
    q = np.array(f["arm_feedback"][0]["tracking"]["measured"])
    rel = np.linalg.inv(fk(q)) @ f["poses"][0]
    start = geom(fk(q) @ rel, scene)

    def endpoint(v):
        return geom(fk(v) @ rel, scene)

    print("start", start, flush=True)

    def eligible(g):
        return g["xy_mm"] < min(24.5, start["xy_mm"] - 15.15) and -0.96 < g["gap_mm"] < 0.32

    base = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    candidates = []
    best = 1000.0
    batch = 40
    for off in range(base, base + 8000, batch):
        seeds = list(range(off, off + batch))
        gens = [torch.Generator(device="cuda").manual_seed(a) for a in seeds]
        x = torch.cat([torch.randn((1, 8, 48), device="cuda", generator=g) for g in gens])
        net.scheduler.set_timesteps(100)
        for t in net.scheduler.timesteps:
            y = net.unet(x, t, global_cond=cond.expand(batch, -1))
            x = net.scheduler.step(y, t, x, generator=gens).prev_sample
        targets = (x * net.action_scale + net.action_center)[:, 2, :7].cpu().numpy()
        for seed, v in zip(seeds, targets):
            g = endpoint(v)
            if g["xy_mm"] < min(25, start["xy_mm"] - 15):
                best = min(best, abs(g["gap_mm"]))
            if eligible(g):
                candidates.append((abs(g["gap_mm"] + 0.32), seed))
        if (off - base) % 200 == 0:
            print("screen", off + batch, best, len(candidates), flush=True)
        if candidates:
            for _, seed in sorted(candidates):
                p = single(seed)
                v = np.asarray(p["action"][:7])
                g = endpoint(v)
                if not eligible(g):
                    continue
                if min(endpoint(q + (v - q) * t)["gap_mm"] for t in np.linspace(0, 1, 25)) < -0.97:
                    continue
                path = next(
                    (
                        J / f"draw-{case}-{idx}-{j}.json"
                        for j in "abcdef"
                        if not (J / f"draw-{case}-{idx}-{j}.json").exists()
                    ),
                    None,
                )
                if path is None:
                    return
                save(
                    path,
                    dict(
                        weights=PARENT,
                        obs_sha=sha(d / (tag(i) + ".npz")),
                        case=case,
                        index=i,
                        seed=seed,
                        screen_end_exclusive=off + batch,
                        start=start,
                        projected=g,
                        payload=p,
                    ),
                )
                print("selected", path.name, seed, g, flush=True)
            candidates = []
        if (J / f"draw-{case}-{idx}-f.json").exists():
            break


if __name__ == "__main__":
    main()
