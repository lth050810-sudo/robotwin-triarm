"""Match newly supervised training contexts against online encoding on the original timeline."""
import importlib.util
import sys
import torch
from common import B,J,read,save
from prepare import near_tensors,R21

@torch.inference_mode()
def main():
    spec=importlib.util.spec_from_file_location("sealed_paired",B/"panda-paired-R17/train.py")
    paired=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paired)
    sys.path.insert(0,str(B/"panda-release-diagnosis-R18"))
    from diagnose import heads
    net=paired.load_checkpoint(B/"panda-teacher-release-R19/trained.pt","cuda")[0].eval()
    order=[i for i in read(J/"training.json")["positive_sources"] if i["group"]==5]
    batch,labels=near_tensors(paired,net,order)
    pairs=read(J/"pairs.json")
    output={}
    for i,identity in enumerate(order):
        name=identity["episode"]
        d=R21/name/"retest"
        event=pairs[name]["near"]
        z,_,_=heads.encode(d,heads.rows(d),event)
        ctx=net.context(z.reshape(1,-1))[0]
        error=float((ctx-batch[i]).abs().max())
        assert error<=0.00015 and labels[i,:2].tolist()==[0,7]
        output[name]=dict(event=event, max_abs=error, frames=list(range(event-2,event+1)))
    save(J/"context-check.json",output)

if __name__=="__main__":
    main()

