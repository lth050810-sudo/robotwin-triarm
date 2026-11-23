"""Post-seal readouts on the same real training frames and frozen evaluation anchors."""

import sys
import torch
from common import B, J, read, save, sha

R21 = B / "panda-direction-R21"
sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
import diagnose as prior


@torch.inference_mode()
def main():
    nets = {}
    for v, path in {
        "R23": B / "panda-near-supervision-R23",
        "R21": R21,
        "R24": J,
    }.items():
        assert sha(path / "trained.pt") == read(path / "training.json")["weights"]
        nets[v] = prior.load_checkpoint(path / "trained.pt", "cuda")[0].eval()

    def scores(folder, rows, event):
        z, h, _ = prior.heads.encode(folder, rows, event)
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

    data = {}
    for name, pair in read(B / "panda-near-supervision-R23/pairs.json").items():
        folder = R21 / name / "retest"
        rs = prior.heads.rows(folder)
        data[name] = {}
        for label, off in [
            ("near", -3),
            ("context_only", -2),
            ("last_move", -1),
            ("release", 0),
        ]:
            i = pair["release"] + off
            r = scores(folder, rs, i)
            frozen = read(B / "panda-near-supervision-R23/audit.json")["teachers"][name][label]
            for v in ("R21", "R23"):
                assert frozen[v] == r[v]
            data[name][label] = r
    anchors = {}
    for n, w in read(B / "panda-release-diagnosis-R18/windows.json").items():
        if w["split"] not in {"validation", "rollout"}:
            continue
        folder = B / w["folder"]
        anchors[n] = scores(folder, prior.heads.rows(folder), w["event"])
    rebuild = B / "panda-boundary-diagnosis-R22"
    f = rebuild / "candidates" / read(rebuild / "method.json")["method"]
    anchors["2201-R21-e38-reconstructed"] = scores(
        f, prior.heads.rows(R21 / "R21-2026112201/retest"), 38
    )
    folder = B / "panda-near-supervision-R23/R23-2026112202/retest"
    fixed = scores(folder, prior.heads.rows(folder), 38)
    archived = read(B / "panda-near-supervision-R23/results.json")["2026112202"]["R23"]
    original = next(d for d in archived["decisions"] if d["event"] == 38)
    assert original["ready"]
    for key in ("kind", "members", "support", "ticks"):
        assert fixed["R23"][key] == original[key]
    assert abs(fixed["R23"]["release_minus_move"] - (
        original["begin_score"] - original["move_score"]
    )) < 0.0001
    anchors["2202-R23-e38-original"] = fixed
    save(J / "audit.json", dict(teachers=data, anchors=anchors))


if __name__ == "__main__":
    main()
