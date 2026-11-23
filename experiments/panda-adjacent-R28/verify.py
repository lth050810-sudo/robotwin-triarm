"""Recount cross-validation outcomes, ensure folds are layout-disjoint and pairs are adjacent."""
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
read = lambda name: json.loads((root / name).read_text())
pairs = read("pairs.json")["admitted"]
v = read("validation.json")
folds = read("fit-check.json")
assert len(pairs) == len(v["baseline"]) == len(v["out_of_fold"])
for index, pair in enumerate(pairs):
    assert pair["events"][1] == pair["events"][0]+1 and pair["stable"] >= 100
    assert v["layouts"][index] == pair["layout"]
    assert pair["arrival"]["xy_mm"] < 25 and -1 <= pair["arrival"]["gap_mm"] <= .3
for version, key in (("baseline","before"),("out_of_fold","after")):
    rows = v[version]
    assert v[key] == {k: sum(row[k] for row in rows) for k in ("move","release","pair")}
for layout, fold in folds.items():
    indices = [i for i, p in enumerate(pairs) if p["layout"] != layout]
    assert fold["indices"] == indices and fold["before"] == [v["baseline"][i] for i in indices]
    print(layout, len(indices), sum(r["pair"] for r in fold["before"]),sum(r["pair"] for r in fold["after"]))
assert not v["pass_gate"] and not (root/"trained.pt").exists()
print("paired transitions",Counter((a["pair"],b["pair"]) for a,b in zip(v["baseline"],v["out_of_fold"])))
