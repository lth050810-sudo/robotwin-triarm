"""Verify replay identity, refusal, and sampled geometry against R11."""
import hashlib
import json

from compare import BASE, HERE, decisions, read, stream
from geometry import calculate


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


archive = BASE / "panda-handoff-R11"
weights = {}
for line in (archive / "weights.before").read_text().splitlines():
    expected, rel = line.split()
    assert sha(archive / rel) == expected
    weights[rel] = expected
summary = dict(weights=weights, layouts={})
geometry = {}
for layout, last in (("0", 36), ("16", 44)):
    reference = archive / f"{layout}-R10/retest"
    trial = HERE / f"verified-{layout}/replay"
    result = read(trial / "result.json")
    original_result = read(reference / "result.json")
    assert result["source_unchanged"] and result["validation"]["passed"]
    stop = (result["error"] or "").strip().splitlines()[-1]
    assert stop == original_result["error"].strip().splitlines()[-1] == "ValueError: Safety stop"
    original, replay = decisions(reference), decisions(trial)
    assert len(original) == len(replay) == last + 1
    for old, new in zip(original, replay):
        for key in ("payload", "returned_accepted", "observation_step", "end_step"):
            assert old[key] == new[key], (layout, new["index"], key)
    old, new = original[-1], replay[-1]
    assert old["observation_step"] == new["end_step"] and not new["returned_accepted"]
    keys = ("reason", "detail", "stage", "waypoints", "samples_required", "samples_checked", "input_sha256")
    for key in keys:
        assert old["feedback"]["execution"][key] == new["feedback"]["execution"][key], key
    info = {k: new["feedback"]["execution"][k] for k in keys}
    assert info["stage"] == "preflight" and info["detail"] == "Support penetration"
    sample = read(HERE / f"verified-{layout}/sample.json")
    assert sample["event"] == last and sample["sample_ordinal"] == info["samples_checked"] + 1
    step = new["observation_step"]
    frame = next(stream(reference, step, step))
    live = next(stream(trial, step, step))
    for k in ("poses", "states", "velocities", "arm_feedback"):
        assert frame[k] == live[k], (layout, k)
    geometry[layout] = calculate(layout, read(HERE / "comparison.json")[layout], sample)
    summary["layouts"][layout] = dict(matched_requests=len(replay), step=step, event=last,
                                      preflight=info, sample=sample, timing=result["timing"],
                                      validation_passed=True, source_unchanged=True, stop=stop)
(HERE / "geometry.json").write_text(json.dumps(geometry, indent=2))
(HERE / "verified.json").write_text(json.dumps(summary, indent=2))
