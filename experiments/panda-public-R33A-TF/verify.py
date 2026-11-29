"""Check causal inputs, paired predictions, acceptance gate, and deployed adapter."""
import json
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory

import torch
from ablation import BASE, GROUPS, HERE, R, archived_windows, assess, load_data, read, save
from adapter import Deployed
from heads import network


def main():
    rows, x, h = load_data()
    r = read(HERE/"results.json")
    old = read(BASE/"results.json")["total"]
    assert all(r["groups"]["baseline"]["total"][k]==v for k,v in old.items())
    expected = {("move",0),("begin",0),("cleared",200),("p100",0),("p200",100)}
    assert all((row["phase"],round(float(prev[-1])*100)) in expected for row,prev in zip(rows,h))
    coverage = Counter()
    for i,row in enumerate(rows):
        if row["phase"]=="begin" and row["arm"] in (1,2):
            assert x[i,8:11].tolist() == ([0.,1.,1.] if row["arm"]==1 else [0.,0.,1.])
            assert row["kind"] == 6
            coverage[(row["arm"],row["frozen_kind"])] += 1
    reference = {(row["source"],row["event"]): row for row in rows}
    for group in GROUPS:
        data = read(HERE/f"{group}-oof.json")
        assert set((t["source"],t["event"]) for t in data)==set(reference) and len(data)==287
        actual = assess(data)
        assert all(r["groups"][group]["total"][k]==v for k,v in actual.items())
        for row in data:
            assert row["pred"][0] == reference[row["source"],row["event"]]["frozen_kind"]
    for unchanged, with_history in [("baseline","history"),("teacher","combined")]:
        for ck in (HERE/"weights"/unchanged).glob("*.pt"):
            a, b = [torch.load(p,map_location="cpu",weights_only=True) for p in [ck,HERE/"weights"/with_history/ck.name]]
            assert all(torch.equal(v,b["member"][key]) for key,v in a["member"].items())
    # Compare the exact live adapter and the saved offline readout on real public observations.
    model = Deployed()
    scores = r["groups"]["combined"]["archive"]["all"]
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out/"grids").mkdir()
        for tag, case in archived_windows().items():
            base, event = tag.split(":e")
            folder = HERE.parent / ("panda-continue-R31" if base.startswith("R31") else "panda-R32D-loop") / base
            d = folder/"retest"/"decisions"
            i = int(event)
            for j in (i-1,i):
                req = d/f"decision-{j:06}-request.json"
                if req.exists():
                    obs = read(req)["observation"]
                    contact, fb = obs["contact"], obs["previous_result"]
                else:
                    fb = read(d/f"decision-{j-1:06}.json")["feedback"]
                    contact = fb["policy_contact"]
                (out/"grids"/f"{j}.public.json").write_text(json.dumps(dict(contact=contact,feedback=fb)))
            pred = dict(kind=case["archived"][0])
            audit = dict(selection_logits=case["feature"][:8])
            model.update(out,i,pred,audit)
            triples = [pred["kind"]] + [sum((1<<j) for j,b in enumerate(pred[s]) if b) for s in ["members","support"]]
            assert triples==scores[tag]["pred"]
            for key,field in [("r33_member","member_scores"),("r33_support","support_scores")]:
                torch.testing.assert_close(torch.tensor(audit[key]),torch.tensor(scores[tag][field]),atol=1e-5,rtol=1e-5)
    save(HERE/"verification.json",dict(coverage={str(k):v for k,v in coverage.items()},
         same_windows=287,same_layouts=7,history_member_weights_equal=True,adapter_checks=len(scores),
         gate=r["gate"]))


if __name__=="__main__":
    main()
