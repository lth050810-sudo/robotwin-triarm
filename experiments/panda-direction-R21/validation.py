"""Post-seal fixed-window replay; the two validation examples never enter R19 training."""

import sys
import numpy as np
import torch
from common import B, J, read, save, sha

sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
import diagnose as prior


@torch.inference_mode()
def main():
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    nets = {
        v: prior.load_checkpoint(p / "trained.pt", "cuda")[0].eval()
        for v, p in [
            ("R19", B / "panda-teacher-release-R19"),
            ("R17", B / "panda-paired-R17"),
            ("R21", J),
        ]
    }
    out = {}
    for n, w in read(B / "panda-release-diagnosis-R18/windows.json").items():
        if w["split"] not in ["rollout", "validation"]:
            continue
        f = B / w["folder"]
        i = w["event"]
        rs = prior.heads.rows(f)
        z, h, _ = prior.heads.encode(f, rs, i)
        public = read(f / "decisions" / f"decision-{i:06}-request.json")["observation"]
        decisions = {}
        for v, net in nets.items():
            s = prior.logits(net, z, h)
            if v == "R17":
                old = w["frames"][-1]["scores"][v]
                assert np.allclose(s["selected"], old["selected"], rtol=0, atol=0.0001)
                assert s["members"] == old["members"] and s["support"] == old["support"]
            if s["kind"] == 6:
                s["decode"] = prior.decode_check(s, public)
            s["matches_teacher_release"] = s.get("decode", {}).get("payload") == dict(
                kind="contact",
                duration_steps=100,
                requests=[
                    dict(
                        op="begin_release",
                        arm="arm_0",
                        object="block_0",
                        support="table",
                    )
                ],
            )
            decisions[v] = s
        out[n] = dict(event=i, split=w["split"], **decisions)
    assert len(out) == 4
    save(J / "validation.json", out)


if __name__ == "__main__":
    main()
