"""Seven paired layout folds. Archived closed-loop observations are scored only."""
import sys
from pathlib import Path

import torch

from heads import network, pending_history, predict, train_heads

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "panda-public-R33A"
sys.path.insert(0, str(BASE))
from study import B, R, assess, dataset, read, save
from audit import archived

GROUPS = {"baseline": (False, False), "history": (True, False),
          "teacher": (False, True), "combined": (True, True)}


def previous(folder, event):
    obs = read(folder / f"decision-{event-1:06}-request.json")["observation"]
    receipt = read(folder / f"decision-{event-1:06}.json")
    assert receipt["index"] == event - 1 and obs["sim_step"] == receipt["observation_step"]
    return pending_history(obs["contact"]["pending"]), receipt["end_step"]


def load_data():
    rows, features = dataset()
    histories = []
    ids = []
    for case in read(R / "inventory.json"):
        meta = read(R / "cache" / (case["name"] + ".json"))
        folder = R / meta["folder"] / "decisions"
        for r in meta["records"]:
            event = r["event"]
            h, step = previous(folder, event)
            assert step == read(folder / f"decision-{event:06}-request.json")["observation"]["sim_step"]
            histories.append(h)
            ids.append((r["source"], event))
    assert ids == [(r["source"], r["event"]) for r in rows]
    return rows, features, torch.tensor(histories)


def archived_windows():
    cases = {}
    for prefix, events in [("panda-continue-R31/R31-", [(1,37),(2,37),(2,38),(2,39),(2,40),(2,41),(2,64)]),
                           ("panda-R32D-loop/D-", [(1,37),(2,37)])]:
        for seed, event in events:
            folder = B / (prefix + str(2026112200 + seed))
            old, x, step = archived(folder,event)
            h, end = previous(folder / "retest" / "decisions", event)
            assert end == step
            cases[f"{folder.name}:e{event}"] = dict(archived=old, feature=x.tolist(), history=h, step=step)
    return cases


def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows, features, history = load_data()
    cases = archived_windows()
    archive_x = torch.tensor([v["feature"] for v in cases.values()])
    archive_h = torch.tensor([v["history"] for v in cases.values()])
    layouts = sorted({r["seed"] for r in rows})
    assert len(layouts) == 7
    original = {(r["source"],r["event"]):r for r in read(BASE / "oof.json")}
    results = {}
    weights = HERE / "weights"
    weights.mkdir(exist_ok=False)
    for group, (use_history, teacher) in GROUPS.items():
        oof, folds, targets = [], {}, {}
        folder = weights / group
        folder.mkdir()
        for layout in [*layouts, "all"]:
            tr = [i for i,r in enumerate(rows) if r["seed"] != layout]
            models = train_heads(features[tr], [rows[i] for i in tr],
                                 history[tr] if use_history else None, teacher)
            path = folder / f"{layout}.pt"
            torch.save(dict(member=models[0].state_dict(), support=models[1].state_dict()), path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            models = network(27,8).eval(), network(35 + 8 * use_history,3).eval()
            models[0].load_state_dict(saved["member"])
            models[1].load_state_dict(saved["support"])
            targets[str(layout)] = dict(zip(cases,predict(*models,archive_x,archive_h if use_history else None)))
            if layout == "all":
                continue
            te = [i for i,r in enumerate(rows) if r["seed"] == layout]
            assert not set(tr).intersection(te)
            predictions = predict(*models,features[te],history[te] if use_history else None)
            batch = [rows[i] | p for i,p in zip(te,predictions)]
            for r in batch:
                ref = original[r["source"],r["event"]]
                assert r["pred"][0] == ref["pred"][0] and r["estimated_ticks"] == ref["estimated_ticks"]
                if group == "baseline":
                    assert r["pred"] == ref["pred"]
                    torch.testing.assert_close(torch.tensor(r["support_scores"]),torch.tensor(ref["support_scores"]))
            folds[str(layout)] = assess(batch)
            oof.extend(batch)
        total = assess(oof)
        assert total["windows"] == 287
        total["cleared_support_correct"] = sum(r["phase"]=="cleared" and r["pred"][2]==r["support"] for r in oof)
        total["cleared_full_request"] = sum(r["phase"]=="cleared" and r["exact_discrete_request"] for r in oof)
        results[group] = dict(total=total,folds=folds,archive=targets)
        save(HERE / f"{group}-oof.json", oof)
        print(group, total, {k:v["pred"] for k,v in targets["all"].items()}, flush=True)
    expected = [[1,7,1],[0,7,1],[6,1,1],[7,1,1],[7,1,1],[0,6,0],[6,2,2],[1,7,1],[0,7,1]]
    combined = results["combined"]
    t = combined["total"]
    checks = dict(e37_to_e64=all(combined["archive"]["all"][k]["pred"]==p for k,p in zip(cases,expected)),
                  no_omission=t["move_omission"]==0, legal=t["syntax_invalid"]==0,
                  both=t["two_continues"]==28, support_target=t["support_exact"]>=285)
    save(HERE/"results.json",dict(groups=results,cases=cases,gate=checks))
    print(checks,flush=True)


if __name__=="__main__":
    main()
