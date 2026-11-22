"""Compare the frozen kind head on real teacher and policy windows and paired feature swaps."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

J=Path(__file__).resolve().parent
B=J.parent
R=B/"panda-onpolicy-R13"
A=B/"panda-history-20261120-R2/candidate"
sys.path[:0]=list(map(str,[A/"src",A/"upstream",R,B/"dp20-red-6iUIzN"]))
from protocol import read,sha
from evidence import rows,stream
from policy.robofactory_dp_panda.train import load_checkpoint
from policy.robofactory_dp_panda.observation import CAMERAS,encode_observation
from policy.robofactory_dp_panda.request_history import History,fields
from policy.robofactory_dp_panda.codec import KINDS

torch.set_num_threads(2)
model,_=load_checkpoint(R/"trained.pt","cuda")
assert sha(R/"trained.pt")==read(R/"weights-check.json")["new_sha256"]
assert model.encoder.low_dim_keys==["low"]
with np.load(B/"panda-immediate-R8/history.npz") as s:
    w,b=s["w"].copy(),float(s["bias"])

def tag(i):return f"decision-{i:06}"

@torch.inference_mode()
def encode(folder,records,i):
    d=folder/"decisions"
    features=[];metadata=[];raw=[]
    for k in range(i-2,i+1):
        obs=read(d/(tag(k)+"-request.json"))["observation"]
        with np.load(d/(tag(k)+".npz")) as a:
            data=dict(obs,images={c:a[c] for c in CAMERAS},ee=a["ee"],state=a["state"],control_target=a["control_target"])
            features.append(encode_observation(data,True,"matrix6d"))
            raw.append(dict(left_ee_position_m=a["ee"][0,:3].tolist(),state=a["state"].tolist(),
                            control_target=a["control_target"].tolist(),ee=a["ee"].tolist()))
        metadata.append(dict(step=obs["sim_step"],time=obs["sim_time"],states=obs["contact"]["states"],
                             pending=obs["contact"]["pending"],feedback=obs["previous_result"],
                             gripper_targets=obs["contact"]["gripper_targets"],goal=obs["goal_xy_m"]))
    inputs={k:torch.from_numpy(np.stack([f[k] for f in features])).cuda() for k in features[0]}
    inputs["low"]=(inputs["low"]-model.low_center)/model.low_scale
    packed=model.encoder(inputs)
    assert packed.shape==(3,2158) and torch.equal(packed[:,-110:],inputs["low"])
    history=History();recent=[]
    for row in records[i-8:i]:
        kind,members=fields(row["payload"])
        history.append(kind,members,row["feedback"])
        recent.append(dict(op=KINDS[kind],accepted=row["returned_accepted"],steps=row["feedback"]["executed_steps"]))
    return packed,history.vector(),dict(window=metadata,robot_window=raw,history=recent)

@torch.inference_mode()
def score(z,history):
    ctx=model.context(z.reshape(1,-1))
    logits=model.heads(ctx)[0][0,2].cpu().numpy().copy()
    selected=logits.copy()
    selected[4]+=float(np.r_[ctx[0].cpu().numpy(),history]@w+b)
    return dict(raw=logits.tolist(),selected=selected.tolist(),choice=KINDS[selected.argmax()],
                release_minus_move=float(logits[6]-logits[0]))

def geometry(folder,records,events):
    steps={records[i]["observation_step"]:i for i in events}
    result={}
    layout=read(folder/"decisions/session.json")["layout"];cfg=layout["configuration"]
    for frame in stream(folder,min(steps),max(steps)):
        if frame["step"] not in steps:continue
        m=np.asarray(frame["poses"][0])
        gap=1000*(m[2,3]-abs(m[2,:3])@cfg["cube_half_size_m"]-cfg["table_surface_z_m"])
        result[frame["step"]]=dict(gap_mm=float(gap),xy_mm=1000*float(np.linalg.norm(m[:2,3]-layout["stack_xy"])),
                                   signed_xy_mm=(1000*(m[:2,3]-layout["stack_xy"])).tolist(),
                                   blue_velocity=frame["velocities"][0])
    return result

# Each group covers the three pre-action frames. The history selector affects hold only.
groups=dict(cameras=slice(0,2048),joints=slice(2048,2096),ee=slice(2096,2123),
            goal_contact=slice(2123,2153),accepted_abort_gap=slice(2153,2156),
            executed_steps=slice(2156,2157),sim_time=slice(2157,2158))

def exchanges(source,target,h):
    out={}
    for name,cols in dict(groups,low=slice(2048,2158)).items():
        test=source.clone();test[:,cols]=target[:,cols];r=score(test,h)
        out[name]=[r["release_minus_move"],r["choice"]]
    for i,name in enumerate(model.encoder.rgb_keys):
        cols=slice(512*i,512*(i+1))
        test=source.clone();test[:,cols]=target[:,cols];r=score(test,h)
        out[name]=[r["release_minus_move"],r["choice"]]
    for name,times in (("past_images",slice(0,2)),("current_images",slice(2,3))):
        test=source.clone();test[times,:2048]=target[times,:2048];r=score(test,h)
        out[name]=[r["release_minus_move"],r["choice"]]
    test=source.clone();test[:,:2048]=source[2:3,:2048].expand(3,-1)
    r=score(test,h);out["repeat_own_current_images"]=[r["release_minus_move"],r["choice"]]
    return out

def label(row):
    p=row["payload"];k,mem=fields(p)
    return dict(kind=KINDS[k],members=mem,support=[("support" in r) for r in p.get("requests",p.get("holding",[]))],
                requests=p.get("requests"),duration=p.get("duration_steps"),accepted=row["returned_accepted"])

def main():
    control=R/"R13-2026112202";ref=control/"retest";ds=rows(ref)
    z,h,meta=encode(ref,ds,38);s=score(z,h)
    orig=json.loads((control/"heads.jsonl").read_text().splitlines()[38])
    assert np.array_equal(orig["history"],h)
    assert np.allclose(s["selected"],orig["selection_logits"],rtol=0,atol=.0001)
    control_geo=geometry(ref,ds,[36,37,38])
    out=dict(control=dict(**meta,score=s,geometry=control_geo[ds[38]["observation_step"]],
                  geometry_window=[control_geo[ds[i]["observation_step"]] for i in (36,37,38)],label=label(ds[38])),teachers=[])
    training=(B/"panda-teacher20-20261117-9qr3up_n/data20/manifest.json",B/"panda-blue-correction-R10/dataset.json",R/"dataset.json")
    for group_idx,dataset in enumerate(training):
        for ep in read(dataset)["episodes"]:
            if ep["split"]!="train":continue
            name=ep["id"]
            if group_idx==0:
                folder=(B/"panda-teacher-20261116-ekwkkru_-data-v3" if name.startswith("teacher-v3-") else dataset.parents[1]/"runs")/name
            else:folder=dataset.parent/name
            rs=rows(folder)
            attempts=[r["index"] for r in rs if any(x["op"]=="begin_release" and x["arm"]=="arm_0" for x in r["payload"].get("requests",[]))]
            success=next(i for i in attempts if rs[i]["returned_accepted"])
            selected={"first_attempt":attempts[0],"first_accepted":success,"preceding_move":success-1}
            # Supervision metadata uses source_decision in the older training manifest.
            labels={r.get("source_event",r.get("source_decision")):r for r in ep["records"]}
            geo=geometry(folder,rs,{j for i in selected.values() for j in range(i-2,i+1)})
            entry=dict(name=name,group=group_idx,attempts_until_accepted=sum(i<=success for i in attempts),events={})
            for key,i in selected.items():
                t,th,m=encode(folder,rs,i);r=score(t,th);encoded=labels.get(i)
                entry["events"][key]=dict(index=i,**m,geometry=geo[rs[i]["observation_step"]],
                    geometry_window=[geo[rs[j]["observation_step"]] for j in range(i-2,i+1)],
                    label=label(rs[i]),positive_label=bool(encoded and encoded["positive_label"]),
                    score=r,policy_to_teacher=exchanges(z,t,h),teacher_to_policy=exchanges(t,z,th))
            out["teachers"].append(entry)
    (J/"head-comparison.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":main()
