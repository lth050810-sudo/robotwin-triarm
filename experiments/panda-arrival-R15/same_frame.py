"""Post-training diagnostic on the archived 2202 trajectory; no simulator intervention."""

import sys
import numpy as np
import torch
from common import B, J, R, read, save, sha

sys.path.insert(0, str(B / "panda-release-R14"))
import heads
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.codec import KINDS


@torch.inference_mode()
def main():
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    old = heads.model
    new, _ = load_checkpoint(J / "trained.pt", "cuda")
    out = {}
    folder = R / "R13-2026112202/retest"
    rs = heads.rows(folder)
    for i in range(33, 40):
        z, h, _ = heads.encode(folder, rs, i)
        record = {}
        for name, net in (("R13", old), ("R15", new)):
            ctx = net.context(z.reshape(1, -1))
            k, m, s, d, *_ = net.heads(ctx)
            logits = k[0, 2].cpu().numpy().copy()
            logits[4] += float(np.r_[ctx[0].cpu().numpy(), h] @ heads.w + heads.b)
            kind = int(logits.argmax())
            members = net.decode_members(m[0, 2], kind)
            record[name] = dict(
                choice=KINDS[kind],
                members=members.tolist(),
                support=((s[0, 2] > 0) & members).tolist(),
                duration=int(d[0, 2].argmax()) + 1,
                move=float(logits[0]),
                begin_release=float(logits[6]),
            )
        out[i] = record
    assert np.isclose(out[38]["R13"]["move"], 20.3236694, atol=0.0001)
    save(J / "same-frame.json", out)


if __name__ == "__main__":
    main()
