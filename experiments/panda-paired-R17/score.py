"""Score all autonomous decisions, including predictions rejected by the decoder."""
import json
import sys

from common import B, J, R, read, save, sha

sys.path.insert(0, str(R))
from evidence import blue, rows
sys.path.insert(0, str(B / "panda-hold-window-20261121-R5"))
from window_eval import public_key, state_key

PROTOCOL = read(R / "protocol.json")
CUT = PROTOCOL["first_autonomous_index"]
CONTROL = B / "panda-arrival-R15"
ARMS = ["arm_0", "arm_1", "arm_2"]
BLUE = [True, False, False]


def terminal(result):
    lines = (result["error"] or "").strip().splitlines()
    return lines[-1] if lines else result["terminal"]


def score(run):
    d = run / "retest"
    result = read(d / "result.json")
    assert result["validation"]["passed"] and result["source_unchanged"]
    records = rows(d)
    heads = [json.loads(line) for line in (run / "heads.jsonl").read_text().splitlines()]
    preds = [read(f) for f in sorted(d.glob("prediction-*.json"))]
    assert len(preds) == len(heads) and len(records) <= len(preds) <= len(records)+1
    counts = dict(eligible=0, ready=0, missed=0, early=0, wrong_members=0, wrong_support=0,
                  missing_support_for_named_arm=0, release_chosen=0, release_submitted=0, release_accepted=0, premature_continue=0)
    rejection = next((dict(event=r["index"], reason=r["feedback"].get("detail") or r["feedback"]["reason"])
                      for r in records if not r["returned_accepted"]),None)
    summary = dict(predictions=len(preds), requests=len(records), gate=(run/"gate.json").exists(),
                   first_rejection=rejection, last_event=len(preds)-1, terminal=terminal(result),
                   complete=result["passed"], timing=result["timing"], blue_stable=False,
                   home=result["terminal"]["all_arms_home"], safety_abort=result["terminal"]["safety_abort"])
    if not summary["gate"]:
        assert len(preds) <= CUT
        return dict(**summary, counts=None, decisions=[])
    assert len(preds) > CUT
    boundaries = set(p["observation_step"] for p in preds[CUT:])
    end = max(max(boundaries),records[-1]["end_step"])
    physical = blue(d,min(boundaries),end,decision_steps=boundaries)
    samples = physical.pop("boundaries")
    assert set(samples) == boundaries
    decisions = []
    first = None
    for i in range(CUT,len(preds)):
        pred = preds[i]["prediction"]
        k = pred["kind"]
        assert k == heads[i]["selected_kind"]
        row = records[i] if i < len(records) else None
        tag = d/"decisions"/f"decision-{i:06}-request.json"
        contact = read(tag)["observation"]["contact"] if tag.exists() else records[i-1]["feedback"]["policy_contact"]
        accepted = row["returned_accepted"] if row else None
        states = [contact["states"][a] for a in ARMS]
        eligible = first is None and states == ["HELD"]*3 and contact["pending"] is None
        step = preds[i]["observation_step"]
        geo = samples[step]
        ready = eligible and geo["xy_mm"] < 25 and -1 <= geo["gap_mm"] <= .3
        outcome = dict(event=i, step=step, kind=k, members=pred["members"], support=pred["support"],
                       ticks=pred["duration"], eligible=eligible, ready=ready, **geo, states=states,
                       submitted=row is not None, accepted=accepted, reason=None,
                       begin_score=heads[i]["selection_logits"][6], move_score=heads[i]["selection_logits"][0])
        if row and not accepted:
            outcome["reason"] = row["feedback"].get("detail") or row["feedback"].get("reason")
        if row is None:
            outcome["reason"] = summary["terminal"]
        if eligible:
            counts["eligible"] += 1
            counts["ready"] += int(ready)
            counts["missed"] += int(ready and k != 6)
            counts["premature_continue"] += int(k == 7)
            if k == 6:
                counts["release_chosen"] += 1
                counts["release_submitted"] += int(row is not None)
                counts["early"] += int(not ready)
                counts["wrong_members"] += int(pred["members"] != BLUE)
                counts["wrong_support"] += int(pred["support"] != BLUE)
                counts["missing_support_for_named_arm"] += int(any(
                    m and not s for m,s in zip(pred["members"],pred["support"])))
        if row and accepted and any(q["op"] == "begin_release" and q["arm"]=="arm_0"
                                    for q in row["payload"].get("requests",[])) and first is None:
            first = i
            counts["release_accepted"] += 1
        decisions.append(outcome)
    if first is not None:
        after = blue(d,records[first]["observation_step"],end)
        summary["blue_stable"] = after["first_100_step"] is not None
    return dict(**summary,counts=counts,decisions=decisions,first_accepted=first,geometry=physical,
                distinct_ready_states=len({r["step"] for r in decisions if r["ready"]}))


def pair(seed, layout, prefix):
    runs = [CONTROL/f"R15-{seed}",J/f"R17-{seed}"]
    ds = [p/"retest" for p in runs]
    a,b = [rows(d) for d in ds]
    length = min(CUT,len(a))
    assert min(CUT,len(b)) == length
    assert all(read(d/"decisions/session.json")["layout"] == layout for d in ds)
    for i in range(length):
        assert a[i]["payload"] == b[i]["payload"] == prefix[i]["payload"]
        assert public_key(ds[0],i) == public_key(ds[1],i)
        for f in ("observation_step","end_step","returned_accepted"):
            assert a[i][f] == b[i][f]
        for f in ("accepted","executed_steps","sim_step","reason","safety_abort"):
            assert a[i]["feedback"][f] == b[i]["feedback"][f]
    gates = [p/"gate.json" for p in runs]
    assert gates[0].exists() == gates[1].exists()
    evidence = dict(prefix_length=length,gate=gates[0].exists())
    if gates[0].exists():
        assert read(gates[0]) == read(gates[1])
        step = read(ds[0]/f"prediction-{CUT:06}.json")["observation_step"]
        s0,s1 = [state_key(d,step) for d in ds]
        assert s0 and s0 == s1
        evidence.update(physical_sha256=s0,history_tensors_rng_match=True)
        for i in range(CUT,min(len(a),len(b))):
            if any(a[i][f]!=b[i][f] for f in ("payload","returned_accepted","end_step")):
                evidence["first_issued_divergence"]=i
                break
        if seed==2026112202 and min(len(a),len(b))>38:
            evidence["e38_public_equal"]=public_key(ds[0],38)==public_key(ds[1],38)
            hashes=[state_key(d,r[38]["observation_step"]) for d,r in zip(ds,(a,b))]
            evidence["e38_physical_equal"]=bool(hashes[0] and hashes[0]==hashes[1])
    return dict(pair=evidence,R15=score(runs[0]),R17=score(runs[1]))


def main():
    assert sha(J/"trained.pt") == read(J/"training.json")["weights"]
    for path,expected in PROTOCOL["weights"].items():
        assert sha(B/"panda-handoff-R11"/path)==expected
    prefix=rows(B/PROTOCOL["prefix"]/"retest")
    results={str(c["episode_seed"]):pair(c["episode_seed"],c["layout"],prefix)
             for c in read(R/"layouts.json")["cases"]}
    save(J/"results.json",results)


if __name__ == "__main__":
    main()
