"""Verify real training rollouts and their release supervision against public receipts."""

from diagnose import HERE, inventory, read, rows, save
from evidence import blue


def score(run):
    folder = run / "retest"
    result = read(folder / "result.json")
    decisions = rows(folder)
    ledger = read(run / "ledger.json")
    origins = {r["event"]: r["origin"] for r in ledger}
    assert origins
    candidates = inventory(folder, min(origins), origins)
    matching = [r for r in candidates if r["ready"] and r["horizontal_gain"] >= 30 and r["model3"]]
    captured = (run / "candidate.json").is_file()
    assert bool(matching) == captured
    completed = False
    if captured:
        i = read(run / "candidate.json")["event"]
        assert matching[0]["event"] == i
        tail = decisions[i : i + 3]
        ops = ["begin_release", "continue_release", "continue_release"]
        completed = len(tail) == 3 and all(
            r["payload"]
            == dict(
                kind="contact",
                duration_steps=100,
                requests=[dict(op=op, arm="arm_0", object="block_0", support="table")],
            )
            and r["returned_accepted"]
            and r["feedback"]["executed_steps"] == 100
            for r, op in zip(tail, ops)
        )
        measurement = blue(
            folder, decisions[i]["observation_step"], decisions[-1]["end_step"], teacher=True
        )
        completed = bool(
            completed
            and measurement["stable_steps"] >= 100
            and result["timing"]["passed"]
            and result["error"] is None
            and not result["terminal"]["safety_abort"]
            and result["terminal"]["pending"] is None
        )
    model = [r for r in decisions if origins.get(r["index"]) == "model"]
    predictions = sorted(folder.glob("prediction-*.json"))
    final = read(predictions[-1])["prediction"]
    final_i = int(predictions[-1].stem.split("-")[-1])
    refused = [
        dict(
            event=r["index"],
            reason=r["feedback"].get("detail") or r["feedback"].get("reason"),
            op=r["payload"].get("action_type") or r["payload"]["requests"][0]["op"],
        )
        for r in model
        if not r["returned_accepted"]
    ]
    return dict(
        requests=len(decisions),
        submitted_model=len(model),
        last_prediction=dict(
            event=final_i,
            submitted=final_i < len(decisions),
            kind=final["kind"],
            members=final["members"],
            support=final["support"],
        ),
        accepted_model=sum(r["returned_accepted"] for r in model),
        admitted=completed,
        model_release=[
            r["index"]
            for r in model
            if any(x["op"] == "begin_release" for x in r["payload"].get("requests", []))
        ],
        refused=refused,
        real_windows=candidates,
        terminal=(result["error"] or "").splitlines()[-1:],
        timing=result["timing"],
        validation=result["validation"]["passed"],
    )


if __name__ == "__main__":
    runs = sorted(HERE.glob("train-*/retest"))
    assert len(runs) == 4
    save(HERE / "rollouts.json", {f.parent.name: score(f.parent) for f in runs})
