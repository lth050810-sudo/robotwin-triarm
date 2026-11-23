"""Post-seal, score the actual teaching windows and previously identified failures."""

import sys

import numpy as np
import torch

from common import B, J, read, save, sha

sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
import diagnose as prior


@torch.inference_mode()
def main():
    nets = {}
    for v, p in (
        ("R23", B / "panda-near-supervision-R23"),
        ("R24", B / "panda-interval-R24"),
        ("R26", J),
    ):
        assert sha(p / "trained.pt") == read(p / "training.json")["weights"]
        nets[v] = prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()

    def scores(folder, ds, i):
        z, h, _ = prior.heads.encode(folder, ds, i)
        out = {}
        for v, net in nets.items():
            s = prior.logits(net, z, h)
            out[v] = {
                k: s[k]
                for k in (
                    "kind",
                    "members",
                    "support",
                    "ticks",
                    "release_minus_move",
                    "three_minus_one",
                )
            }
        return out

    audit = {}
    provenance = {}
    m = read(J / "admission.json")["admitted"]
    collection_nets = dict(nets)
    if any(a["model"] == "R15" for a in m.values()):
        collection_nets["R15"] = prior.load_checkpoint(
            B / "panda-arrival-R15/trained.pt", "cuda"
        )[0].eval()
    if any(a["model"] == "R6-control" for a in m.values()):
        root = B / "panda-rank-20261121-R6"
        collection_nets["R6-control"] = prior.load_checkpoint(
            root / "r2-control-10/qpos.pt", "cuda"
        )[0].eval()
        with np.load(root / "control.npz") as f:
            w, bias = f["w"].copy(), float(f["bias"])
    for name, a in m.items():
        d = J / name / "retest"
        ds = prior.heads.rows(d)
        checks = []
        archived = a["model"] == "R6-control"
        for i in range(a["first_model"], a["cut"] if archived else a["release"] + 1):
            z, h, _ = prior.heads.encode(d, ds, i)
            net = collection_nets[a["model"]]
            original = prior.logits(net, z, h)
            if archived:
                ctx = net.context(z.reshape(1, -1))[0].cpu().numpy()
                original["selected"][4] = float(
                    np.float32(
                        original["raw_kind"][4] + float(np.r_[ctx, h] @ w + bias)
                    )
                )
                original["kind"] = int(np.argmax(original["selected"]))
            checks.append(prior.verify_online(d, i, h, original))
        provenance[name] = dict(
            events=len(checks), max_abs_error=max(max(item.values()) for item in checks)
        )
        audit[name] = {
            str(i): scores(d, ds, i) for i in range(a["cut"], a["release"] + 1)
        }
    anchors = {}
    for layout, event, origin in (
        (2201, 37, "R23"),
        (2202, 35, "R24"),
        (2202, 37, "R24"),
        (2202, 38, "R23"),
    ):
        root = B / (
            "panda-near-supervision-R23" if origin == "R23" else "panda-interval-R24"
        )
        d = root / f"{origin}-202611{layout}/retest"
        scores_now = scores(d, prior.heads.rows(d), event)
        old = read(B / "panda-divergence-R25/windows.json")[f"{layout}-{origin}"][
            str(event)
        ]["scores"]
        for v in ("R23", "R24"):
            assert all(old[v][k] == val for k, val in scores_now[v].items())
        anchors[f"{layout}-{origin}-e{event}"] = scores_now
    save(
        J / "audit.json",
        dict(teachers=audit, fixed_prior_states=anchors, native_provenance=provenance),
    )


if __name__ == "__main__":
    main()
