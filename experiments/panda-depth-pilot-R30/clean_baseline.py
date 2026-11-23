"""Sanitize public feedback before current- and lagged-frame encoders, rescore frozen R26."""
import json
import sys
from pathlib import Path
from copy import deepcopy
import torch
import numpy as np
J=Path(__file__).resolve().parent
B=J.parent
sys.path.insert(0,str(B/"panda-release-diagnosis-R18"))
import diagnose as prior
from policy.robofactory_dp_panda.lag_feedback import feedback_vector
from policy.robofactory_dp_panda.observation import encode_observation
heads=prior.heads


def clean(obs):
    feedback=obs.get("previous_result")
    if not feedback:
        return obs
    reason=feedback.get("reason")
    if isinstance(reason,dict):
        return dict(obs, previous_result=dict(feedback,reason={"code":reason.get("code")}))
    return obs if reason is None else dict(obs,previous_result=dict(feedback,reason={"code":"request_rejected"}))


@torch.inference_mode()
def main():
    p=B/"panda-takeover-R26/trained.pt"
    assert prior.sha(p)==prior.read(B/"panda-takeover-R26/training.json")["weights"]
    net=prior.load_checkpoint(p,"cuda")[0].eval()
    pairs=prior.read(B/"panda-adjacent-R28/pairs.json")["admitted"]
    expected=prior.read(B/"panda-adjacent-R28/validation.json")["baseline"]
    results=[]
    added=0
    lag_present=0
    now_present=0
    for pair,old in zip(pairs,expected):
        d=B/pair["folder"]
        rs=heads.rows(d)
        decisions=[]
        for i in pair["events"]:
            frames=[]
            for t in range(i-3,i+1):
                stem=d/"decisions"/heads.tag(t)
                obs=prior.read(stem.with_name(stem.name+"-request.json"))["observation"]
                with np.load(stem.with_suffix(".npz")) as a:
                    obs=dict(obs,images={cam:a[cam] for cam in heads.CAMERAS},state=a["state"],control_target=a["control_target"],ee=a["ee"])
                raw=(obs.get("previous_result") or {}).get("reason")
                supplied=isinstance(raw,dict) and "gap_m" in raw
                clean_obs=clean(obs)
                # Inject two distinct values into a copy; both consumer paths must be invariant.
                fake=dict(obs,previous_result=dict(obs["previous_result"] or {},reason={"code":"release_approach_required","gap_m":0.0024}))
                fake2=deepcopy(fake["previous_result"]); fake2["reason"]["gap_m"]=0.00071
                c1,c2=clean(fake),clean(dict(fake,previous_result=fake2))
                assert c1["previous_result"]==c2["previous_result"]
                assert feedback_vector(c1)[-1]==feedback_vector(c2)[-1]==0
                if t==i-3:
                    assert feedback_vector(clean_obs)[-1]==0
                    lag_present+=supplied
                else:
                    frames.append(encode_observation(clean_obs,True,"matrix6d"))
                    assert frames[-1]["low"][-3]==0
                    assert encode_observation(c1,True,"matrix6d")["low"][-3]==0
                    now_present+=supplied
                added+=1
            inputs={k:torch.from_numpy(np.stack([r[k] for r in frames])).cuda() for k in frames[0]}
            inputs["low"]=(inputs["low"]-net.low_center)/net.low_scale
            z=net.encoder(inputs)
            raw,h,_=heads.encode(d,rs,i)
            s=prior.logits(net,z,h)
            decisions.append(dict(kind=s["kind"],members=sum(1<<j for j,b in enumerate(s["members"]) if b),
                    max_feature_change=float((z-raw).abs().max())))
        k=[s["kind"] for s in decisions]; m=[s["members"] for s in decisions]
        results.append(dict(name=pair["name"],decisions=decisions,early=k[0]==6,
                            move=k[0]==pair["move_kind"] and m[0]==7,release=k[1]==6 and m[1]==1,
                            same_as_archived=k==old["kind"] and m==old["members"]))
    counts={key:sum(r[key] for r in results) for key in ("early","move","release","same_as_archived")}
    counts["pair"]=sum(r["move"] and r["release"] for r in results)
    data=dict(counts=counts,window_occurrences_with_gap=now_present,lag_occurrences_with_gap=lag_present,
              injected_frame_checks=added,results=results)
    (J/"clean-baseline.json").write_text(json.dumps(data,indent=2))
    print(counts,now_present,lag_present,added)

if __name__=="__main__":
    main()
