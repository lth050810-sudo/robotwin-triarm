"""Read-only audit of training labels, categorical decoding and held-out exclusion."""
from collections import Counter



import torch

from common import B,J,R,read,save,sha
from train import CONTROL, training_data
from policy.robofactory_dp_panda.train import load_checkpoint


@torch.inference_mode()
def main():
    recipe=read(J/"recipe.json")
    stats=read(J/"training.json")
    assert sha(J/"trained.pt")==stats["weights"]
    assert sha(CONTROL/"trained.pt")==recipe["parent_sha"]
    nets={v:load_checkpoint(p/"trained.pt","cuda")[0].eval() for v,p in [("R15",CONTROL),("R17",J)]}
    x,y,_,pos,ids,neg=training_data(nets["R15"],recipe)
    assert ids==stats["positives"] and neg==stats["negatives"]
    review={}
    for name,net in nets.items():
        k,m,s,d,*_=net.heads(x)
        output=[]
        for i in [*pos,*range(len(y),len(x))]:
            logits=k[i,2]
            kind=int(logits.argmax())
            members=net.decode_members(m[i,2],kind)
            output.append(dict(kind=kind,members=members.tolist(),support=((s[i,2]>0)&members).tolist(),
                               ticks=int(d[i,2].argmax())+1,begin_minus_move=float(logits[6]-logits[0])))
        review[name]=output
    for index in pos:
        assert y[index].tolist()==[6,1,1,0,0,100]
    metadata=read(B/"panda-window-R16/negative-index.json")
    assert [r["id"] for r in metadata]==neg
    assert all(r["layout"] not in read(R/"protocol.json")["held_out"] for r in metadata)
    save(J/"example-audit.json",dict(positive_count_by_source=dict(Counter(p["group"] for p in ids)),
        positives=[dict(**p,**{v:out[i] for v,out in review.items()}) for i,p in enumerate(ids)],
        negatives=[dict(id=r["id"],executor_refused=r["executor_refused"],gap_mm=r["audit"]["after"]["gap_mm"],
                        **{v:out[i+len(pos)] for v,out in review.items()}) for i,r in enumerate(metadata)]))


if __name__=="__main__":
    main()
