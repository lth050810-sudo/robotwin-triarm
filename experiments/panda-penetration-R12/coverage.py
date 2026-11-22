"""Find the nearest R10 correction label by blue-block pre-action geometry."""
import json
import numpy as np

from compare import BASE, HERE, compare_rows, decisions, read

training = BASE / "panda-blue-correction-R10"
pool = []
for episode in read(training / "dataset.json")["episodes"]:
    if episode["split"] != "train":
        continue
    ids = {r["source_event"] for r in episode["records"] if r["positive_label"]
           and r["label"]["kind"] == 0 and all(r["label"]["continuous_valid"][:7])}
    folder = training / episode["id"]
    rows = [r for r in decisions(folder) if r["index"] in ids]
    for row in compare_rows(folder, rows):
        assert row["accepted"]
        pool.append(dict(episode=episode["id"], **row))
comparison = read(HERE / "comparison.json")
assert len(pool) == comparison["new_training_labels"]["active_blue_qpos"]
coverage = {}
for layout in ("0", "16"):
    start = comparison[layout]["model"][-1]["pre_mm"]
    matches = sorted((dict(distance_mm=float(np.linalg.norm(np.subtract(r["pre_mm"], start))), **r)
                      for r in pool), key=lambda x: x["distance_mm"])
    coverage[layout] = dict(nearest=matches[0], labels=len(matches),
                            within_10mm=sum(r["distance_mm"] <= 10 for r in matches))
(HERE / "coverage.json").write_text(json.dumps(coverage, indent=2))
