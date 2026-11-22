"""Compare paired execution prefixes, then count physical blue and complete-task outcomes."""

import sys
import json
from common import J, R, read, save, sha

sys.path.insert(0, str(R))
from evidence import rows, blue
import importlib.util

spec = importlib.util.spec_from_file_location("r13_score", R / "score.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
from window_eval import public_key, state_key


def action(p):
    return (
        p["action_type"]
        if p["kind"] == "move"
        else "+".join(x["arm"] + ":" + x["op"] for x in p["requests"])
    )


def variant(run):
    score = old.score(run)
    d = run / "retest"
    rs = rows(d)
    heads = [json.loads(s) for s in (run / "heads.jsonl").read_text().splitlines()]
    attempts = []
    for r in rs[old.cut :]:
        if any(
            x.get("op") == "begin_release" and x["arm"] == "arm_0" for x in r["payload"].get("requests", [])
        ):
            attempts.append(
                dict(
                    i=r["index"],
                    action=action(r["payload"]),
                    accepted=r["returned_accepted"],
                    steps=r["feedback"]["executed_steps"],
                )
            )
    score["attempts"] = attempts
    for i in [38] if len(rs) > 38 and score["prefix_ready"] else []:
        step = rs[i]["observation_step"]
        geometry = blue(d, step, step, decision_steps=[step])["boundaries"][step]
        logits = heads[i]["selection_logits"]
        score["e38"] = dict(
            action=action(rs[i]["payload"]),
            accepted=rs[i]["returned_accepted"],
            gap_mm=geometry["gap_mm"],
            xy_mm=geometry["xy_mm"],
            move_score=logits[0],
            begin_score=logits[6],
        )
    return score


def pair(seed):
    folders = [R / f"R13-{seed}", J / f"R15-{seed}"]
    ds = [p / "retest" for p in folders]
    logs = [rows(d) for d in ds]
    matched = 0
    for j in range(min(old.cut, len(logs[0]), len(logs[1]))):
        assert public_key(ds[0], j) == public_key(ds[1], j)
        for k in ("payload", "returned_accepted", "observation_step", "end_step", "feedback"):
            if k == "feedback":  # the session token changes on reset
                for field in ("accepted", "executed_steps", "reason", "sim_step", "safety_abort"):
                    assert logs[0][j][k][field] == logs[1][j][k][field]
            else:
                assert logs[0][j][k] == logs[1][j][k]
        matched += 1
    assert matched == min(len(logs[0]), old.cut) == min(len(logs[1]), old.cut)
    layout = next(x["layout"] for x in read(R / "layouts.json")["cases"] if x["episode_seed"] == seed)
    assert all(read(d / "decisions/session.json")["layout"] == layout for d in ds)
    gates = [p / "gate.json" for p in folders]
    assert gates[0].exists() == gates[1].exists()
    pair = dict(prefix_matches=matched, gate=False)
    if gates[0].exists():
        assert read(gates[0]) == read(gates[1])
        step = logs[0][old.cut]["observation_step"]
        a, b = (state_key(d, step) for d in ds)
        assert a == b and a
        pair.update(gate=True, tensors_history_rng_equal=True, physical_sha256=a)
    for j in range(old.cut, min(map(len, logs))):
        a, b = logs[0][j], logs[1][j]
        if (
            a["payload"] != b["payload"]
            or a["end_step"] != b["end_step"]
            or a["returned_accepted"] != b["returned_accepted"]
        ):
            pair["first_divergence"] = dict(
                event=j,
                obs_equal=public_key(ds[0], j) == public_key(ds[1], j),
                old=action(a["payload"]),
                new=action(b["payload"]),
            )
            break
    pair["matching_issued_prefix_length"] = pair.get("first_divergence", {}).get(
        "event", min(map(len, logs))
    )
    if seed == 2026112202 and min(map(len, logs)) > 38:
        steps = [log[38]["observation_step"] for log in logs]
        states = [state_key(d, step) for d, step in zip(ds, steps)]
        pair["event38"] = dict(
            public_equal=public_key(ds[0], 38) == public_key(ds[1], 38),
            physical_equal=bool(states[0] and states[0] == states[1]),
            steps=steps,
            physical_hashes=states,
        )
    return dict(R13=variant(folders[0]), R15=variant(folders[1]), pair=pair)


if __name__ == "__main__":
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    save(
        J / "results.json",
        {str(x["episode_seed"]): pair(x["episode_seed"]) for x in read(R / "layouts.json")["cases"]},
    )
