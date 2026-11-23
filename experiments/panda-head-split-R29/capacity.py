"""Can the frozen context express the teacher's action kinds on these exact windows?"""
import json
import numpy as np
import torch
from experiment import ARCHIVE, J, B, old


@torch.inference_mode()
def main():
    net = old.prior.load_checkpoint(old.R/"trained.pt","cuda")[0].eval()
    meta = old.read(ARCHIVE/"pairs.json")["admitted"]
    features, scores, labels = [], [], []
    for pair in meta:
        d = B/pair["folder"]
        rs = old.heads.rows(d)
        for e, label in zip(pair["events"], [pair["move_kind"],6]):
            z,h,_ = old.heads.encode(d,rs,e)
            features.append(net.context(z.reshape(1,-1))[0].cpu().numpy())
            scores.append(old.prior.logits(net,z,h)["selected"])
            labels.append(label)
    x = np.array(features,dtype=np.float32)
    base = np.array(scores,dtype=np.float32)
    design = np.column_stack([x,np.ones(len(x),dtype=np.float32)])
    target = base[:,[0,1,6]].copy()
    for i, label in enumerate(labels):
        target[i,[0,1,6].index(label)] = base[i].max()+2
    # Solve in double, then re-evaluate with float32 features and coefficients.
    w,_,rank,s = np.linalg.lstsq(design.astype(float),target-base[:,[0,1,6]],rcond=None)
    pred = base.copy()
    pred[:,[0,1,6]] += design @ w.astype(np.float32)
    correct = pred.argmax(1)==labels
    report = dict(windows=len(labels),rank=int(rank),max_possible_rank=min(design.shape),
                  train_correct=int(correct.sum()),pair_correct=int(correct.reshape(-1,2).all(1).sum()),
                  largest_singular=float(s[0]),smallest_singular=float(s[-1]),
                  max_abs_weight=float(abs(w).max()),deployed=False)
    layouts = np.repeat([p["layout"] for p in meta], 2)
    cv = base.copy()
    cols = [0, 1, 6]
    for layout in sorted(set(layouts)):
        test = layouts == layout
        weights = np.linalg.lstsq(design[~test].astype(float),
                                  target[~test]-base[~test][:,cols], rcond=None)[0]
        cv[np.ix_(test,cols)] += design[test] @ weights.astype(np.float32)
    kinds = cv.argmax(1).reshape(-1,2)
    reference = np.array(labels).reshape(-1,2)
    report.update(layout_out_move_kind=int((kinds[:,0]==reference[:,0]).sum()),
                  layout_out_release_kind=int((kinds[:,1]==6).sum()),
                  layout_out_kind_pairs=int((kinds==reference).all(1).sum()),
                  layout_out_early=int((kinds[:,0]==6).sum()),
                  layout_out_predictions=kinds.tolist())
    (J/"capacity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
