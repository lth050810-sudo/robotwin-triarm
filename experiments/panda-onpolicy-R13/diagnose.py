"""Audit paired R8 histories and separate early trajectory reversals from rejected requests."""
import hashlib
import json
import numpy as np
from protocol import B,J,read
from score import cut, original, public_key, rows, state_key
from evidence import stream
import sys
sys.path.insert(0,str(B/"panda-penetration-R12"))
from geometry import hand_fk


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def describe(row):
    action=row["payload"]
    feedback=row["feedback"]
    execution=feedback.get("execution") or {}
    return dict(event=row["index"],action=action.get("action_type") or action["requests"][0]["op"],
                arms=action.get("requests",action.get("holding",[])),accepted=row["returned_accepted"],
                before=row["observation_step"],after=row["end_step"],steps=feedback["executed_steps"],
                reason=feedback.get("reason"),detail=feedback.get("detail"),stage=feedback.get("stage"),
                contact=feedback["policy_contact"]["states"],pending=feedback["policy_contact"]["pending"],
                preflight={k:execution[k] for k in ("waypoints","samples_checked","samples_required","collision") if k in execution})


def direction(moves, sign):
    for m in moves:
        a,b=m["before"],m["after"]
        if (a["state"]==b["state"]=="HELD" and
            all(sign*(b[k]-a[k])>.5 for k in ("xy_mm","gap_mm"))):
            return m
    return None


def blue_target(d,row):
    """Rigid-grasp endpoint estimate for the issued left-arm qpos target."""
    if row["payload"].get("action_type")!="qpos":return None
    step=row["observation_step"]
    frame=next(stream(d,step,step))
    if frame["states"][0]!="HELD":return None
    layout=read(d/"decisions/session.json")["layout"]
    cfg=layout["configuration"]
    fk=hand_fk(read(d/"binding.json")["configuration"])
    q=frame["arm_feedback"][0]["tracking"]["measured"]
    issued=row["payload"]["action"][:7]
    m=np.asarray(frame["poses"][0])
    goal=fk(issued)@np.linalg.solve(fk(q),m)
    def geom(pose):
        gap=pose[2,3]-np.abs(pose[2,:3])@cfg["cube_half_size_m"]-cfg["table_surface_z_m"]
        return dict(xy_mm=float(np.linalg.norm(pose[:2,3]-layout["stack_xy"])*1000),gap_mm=float(gap*1000))
    return dict(measured_before=geom(m),projected_endpoint=geom(goal),measured_q=q,target_q=issued)


def pair(seed, scored):
    dirs=[J/f"{v}-{seed}" for v in ("R10","R13")]
    ds=[p/"retest" for p in dirs]
    logs=[rows(d) for d in ds]
    n=scored["pair"]["matched_prefix_requests"]
    def prefix(d,records):
        result=[]
        for i,row in enumerate(records[:cut]):
            assert row["payload"]==original[i]["payload"]
            evidence=describe(row)
            result.append(dict(public=public_key(d,i),request=row["payload"],feedback=evidence))
        return result
    prefixes=[prefix(d,records) for d,records in zip(ds,logs)]
    assert prefixes[0]==prefixes[1] and n==len(prefixes[0])
    # The last prefix action may fail without advancing physics.
    prefix_step=logs[0][n-1]["end_step"]
    states=[state_key(d,prefix_step) for d in ds]
    assert states[0] and states[0]==states[1]
    proof=dict(matched_requests=n,public_actions_feedback_sha256=digest(prefixes[0]),
               prefix_end_step=prefix_step,prefix_end_physics_sha256=states[0])
    if scored["pair"].get("tensor_history_rng_equal"):
        gates=[read(p/"gate.json") for p in dirs]
        assert gates[0]==gates[1] and gates[0]["index"]==cut
        proof.update(encoded_inputs=gates[0]["inputs"],history_sha256=digest(gates[0]["history"]),
                     rng_sha256=gates[0]["rng"],handoff_step=scored["pair"]["step"])
        if all(len(rs)>cut for rs in logs):
            public=[public_key(d,cut) for d in ds]
            assert public[0]==public[1]
            proof["handoff_public_sha256"]=public[0]
    out={"proof":proof}
    for variant,d,records in zip(("R10","R13"),ds,logs):
        s=scored[variant]; first=next((describe(r) for r in records if not r["returned_accepted"]),None)
        heads=[json.loads(line) for line in (d.parent/"heads.jsonl").read_text().splitlines()]
        last=describe(records[-1])
        output_only=None
        if len(heads)>len(records):
            h=heads[-1]
            output_only=dict(event=h["index"],kind=h["selected_kind"],members=h["selected_members"],error=s["terminal"])
        measure=s["movements"]
        endpoint=blue_target(d,records[first["event"]]) if first else None
        turn=direction(measure,1)
        scores=heads[turn["index"]]["selection_logits"] if turn else None
        action_counts={kind:sum(h["selected_kind"]==kind for h in heads[cut:])
                       for kind in sorted({h["selected_kind"] for h in heads[cut:]})}
        out[variant]=dict(prefix_ready=s["prefix_ready"],first_joint_improvement=direction(measure,-1),
            first_joint_reversal=turn,reversal_kind_logits=scores,autonomous_kind_counts=action_counts,
            first_refusal=first,final_record=last,
            first_refusal_blue_target=endpoint,
            output_only=output_only,first_release=s["first_release"],stable=s["stable"],complete=s["complete"],
            terminal=s["terminal"],timing=s["timing"],geometry=s["geometry"])
    return out


if __name__=="__main__":
    results=read(J/"results.json")
    report={seed:pair(seed,scored) for seed,scored in results.items()}
    (J/"diagnosis.json").write_text(json.dumps(report,indent=2))
