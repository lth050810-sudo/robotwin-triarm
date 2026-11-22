"""Score verified release windows, including completed clips outside the sealed training batch."""

import sys
import numpy as np
import torch
from common import B, J, R, read, save, sha
from admit import verify

sys.path.insert(0, str(B / "panda-release-R14"))
import heads
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.codec import KINDS


@torch.inference_mode()
def main():
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    new, _ = load_checkpoint(J / "trained.pt", "cuda")
    trained = set(read(J / "admission.json"))
    report = {}
    for p in sorted(J.glob("*/arrival.json")):
        if not (p.parent / "retest/result.json").exists():
            continue
        try:
            _, m = verify(p.parent)
        except (KeyError, AssertionError, ValueError):
            continue
        f = p.parent / "retest"
        rr = heads.rows(f)
        cut = m["event"]
        group = {}
        for i in (cut - 1, cut, cut + 1, cut + 2):
            packed, h, _ = heads.encode(f, rr, i)
            s = {}
            for name, net in (("R13", heads.model), ("R15", new)):
                ctx = net.context(packed.reshape(1, -1))
                kind, member, support, duration, *_ = net.heads(ctx)
                values = kind[0, 2].cpu().numpy().copy()
                values[4] += float(np.r_[ctx[0].cpu().numpy(), h] @ heads.w + heads.b)
                k = int(values.argmax())
                mask = net.decode_members(member[0, 2], k)
                s[name] = dict(
                    kind=KINDS[k],
                    members=mask.tolist(),
                    support=((support[0, 2] > 0) & mask).tolist(),
                    ticks=int(duration[0, 2].argmax()) + 1,
                )
            group[i - cut] = s
        report[p.parent.name] = dict(
            in_training=p.parent.name in trained, cut=cut, geometry=m["actual"], decisions=group
        )
    save(J / "window-transfer.json", report)


if __name__ == "__main__":
    main()
