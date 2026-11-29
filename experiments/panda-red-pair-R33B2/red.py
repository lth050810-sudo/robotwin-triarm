"""Frozen red timing and XYZ logits for the existing action selector."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

J=Path(__file__).resolve().parent
ROOT=J.parent
sys.path.insert(0,str(ROOT/"panda-red-timing-R33B2"))
sys.path.insert(0,str(ROOT/"panda-red-R33B"))
from timing import predict
from fit_model import load_model, predict_delta, sha


def read(path):
    return json.loads(path.read_text())


class RedSelector:
    def __init__(self):
        selected=read(J/"selection.json")
        path=J/(selected["selected"]+"-weights.json")
        assert sha(path)==selected["checkpoint"]
        self.timing=read(path)["all"]
        path=ROOT/"panda-red-R33B/weights/group2/all.pt"
        assert sha(path)==self.timing["group2_sha256"]
        self.model=load_model(path).requires_grad_(False)

    def adjust(self,folder,i,seq,scores):
        current=read(folder/f"{i}.public.json")["contact"]
        prev=read(folder/f"{i-1}.public.json")["contact"]
        active=([current["states"][f"arm_{j}"] for j in range(3)]==["FREE","HELD","HELD"]
                and current["pending"] is None and prev["pending"] is None)
        if not active:
            return dict(active=False)
        with_frames=[np.load(folder/f"{j}.joints.npy",allow_pickle=False) for j in range(i-2,i+1)]
        x=np.stack(with_frames)
        times=x[:,0]
        valid=np.diff(times)>0
        assert (np.diff(times)>=0).all() and np.array_equal(valid,np.diff(x[:,1])>0)
        d=np.linalg.norm(np.diff(x[:,2:9],axis=0),axis=1)
        assert (d[~valid]==0).all()
        speed=np.divide(d,np.diff(times),out=np.zeros(2),where=valid)
        raw=np.r_[speed,np.linalg.norm(x[-1,9:]-x[-1,2:9]),valid]
        xyz=float(predict_delta(self.model,seq.numpy()[None])[0])
        t=float(predict(self.timing,raw[None])[0])
        scores[6]=float(scores[6])+xyz+t
        return dict(active=True,xyz=xyz,timing=t,features=raw.tolist())
