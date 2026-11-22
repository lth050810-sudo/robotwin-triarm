"""Compare both sealed checkpoints on the same public histories after training."""
import json
import sys

import numpy as np
import torch

from common import B, J, read, save, sha
sys.path.insert(0, str(B/"panda-release-R14"))
import heads
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.codec import KINDS


@torch.inference_mode()
def main():
    control=B/"panda-arrival-R15"
    assert sha(control/"trained.pt")==read(J/"recipe.json")["parent_sha"]
    assert sha(J/"trained.pt")==read(J/"training.json")["weights"]
    nets={k:load_checkpoint(d/"trained.pt","cuda")[0] for k,d in [("R15",control),("R17",J)]}
    cases=[("heldout_2202_event38",control/"R15-2026112202/retest",38)]
    for name,r in read(control/"window-transfer.json").items():
        if not r["in_training"]:
            cases.append((name,control/name/"retest",r["cut"]))
    assert len(cases)==3
    output={}
    for name,folder,i in cases:
        rs=heads.rows(folder)
        z,h,_=heads.encode(folder,rs,i)
        result={}
        for variant,net in nets.items():
            ctx=net.context(z.reshape(1,-1))
            k,m,s,d,*_=net.heads(ctx)
            logits=k[0,2].cpu().numpy().copy()
            logits[4]+=float(np.r_[ctx[0].cpu().numpy(),h]@heads.w+heads.b)
            kind=int(logits.argmax())
            members=net.decode_members(m[0,2],kind)
            result[variant]=dict(choice=KINDS[kind],members=members.tolist(),
                                 support=((s[0,2]>0)&members).tolist(),ticks=int(d[0,2].argmax())+1,
                                 release_minus_move=float(logits[6]-logits[0]),scores=logits.tolist())
        if name.startswith("heldout"):
            audit=json.loads((folder.parent/"heads.jsonl").read_text().splitlines()[i])
            assert np.allclose(result["R15"]["scores"],audit["selection_logits"],rtol=0,atol=.0001)
        output[name]=dict(event=i,**result)
    save(J/"same-frame.json",output)


if __name__ == "__main__":
    main()
