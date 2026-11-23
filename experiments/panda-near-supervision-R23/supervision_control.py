"""Replay the R23 trainer with only the new loss coefficient zeroed; compare with frozen R21."""
import tempfile
from pathlib import Path
import torch
from common import B,J,read,save,sha


def main():
    path=J/"train.py"
    code=path.read_text()
    term="0.5 * paired.supervised(head(near_x[batch]), near_y[batch])"
    assert code.count(term)==1
    scope={"__name__":"r21_reproduction","__file__":str(path)}
    exec(compile(code.replace(term,"0.0 * paired.supervised(head(near_x[batch]), near_y[batch])"),str(path),"exec"),scope)
    with tempfile.TemporaryDirectory(dir=J,prefix="zero-loss-") as temp:
        job=Path(temp)
        for name in ("recipe.json","pairs.json"):
            (job/name).symlink_to(J/name)
        scope["J"]=job
        scope["main"]()
        frozen=B/"panda-direction-R21"
        load=scope["paired"].load_checkpoint
        test=load(job/"trained.pt","cpu")[0].state_dict()
        original=load(frozen/"trained.pt","cpu")[0].state_dict()
        assert test.keys()==original.keys()
        mismatch=[k for k in original if not torch.equal(test[k],original[k])]
        assert not mismatch,mismatch
        save(J/"supervision-control.json",dict(reference=sha(frozen/"trained.pt"),tensors=len(original),
            all_tensors_bitwise_equal=True,steps=read(job/"recipe.json")["steps"],replay_sizes=read(job/"training.json")["replay_sizes"]))


if __name__=="__main__":
    main()

