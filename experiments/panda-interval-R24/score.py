"""Compare three versions on the same per-layout issued prefix, including predecoder errors."""

import importlib.util
from common import B, J, R, read, save, sha

versions = {
    "R23": B / "panda-near-supervision-R23",
    "R21": B / "panda-direction-R21",
    "R24": J,
}
spec = importlib.util.spec_from_file_location(
    "paired_score", B / "panda-paired-R17/score.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def compare(seed, layout, prefix):
    runs = {v: path / f"{v}-{seed}" for v, path in versions.items()}
    ds = {v: path / "retest" for v, path in runs.items()}
    logs = {v: old.rows(d) for v, d in ds.items()}
    assert all(
        read(d / "decisions/session.json")["layout"] == layout for d in ds.values()
    )
    cut = old.CUT
    length = min(len(logs["R21"]), cut)
    assert all(min(len(rs), cut) == length for rs in logs.values())
    for i in range(length):
        assert len({old.public_key(d, i) for d in ds.values()}) == 1
        a = logs["R21"][i]
        assert a["payload"] == prefix[i]["payload"]
        for rs in logs.values():
            b = rs[i]
            for k in ("payload", "observation_step", "end_step", "returned_accepted"):
                assert a[k] == b[k]
            for k in (
                "accepted",
                "executed_steps",
                "reason",
                "sim_step",
                "safety_abort",
            ):
                assert a["feedback"][k] == b["feedback"][k]
    gates = [p / "gate.json" for p in runs.values()]
    assert all(g.exists() == gates[0].exists() for g in gates)
    pair = dict(prefix_length=length, gate=gates[0].exists())
    if gates[0].exists():
        assert all(read(g) == read(gates[0]) for g in gates)
        pos = read(ds["R24"] / f"prediction-{cut:06}.json")["observation_step"]
        hashes = [old.state_key(d, pos) for d in ds.values()]
        assert hashes[0] and len(set(hashes)) == 1
        pair.update(
            sim_step=pos, physical_hash=hashes[0], tensors_history_rng_equal=True
        )
        for control in ["R21", "R23"]:
            for i in range(cut, min(len(logs[control]), len(logs["R24"]))):
                if any(
                    logs[control][i][f] != logs["R24"][i][f]
                    for f in ("payload", "end_step", "returned_accepted")
                ):
                    pair[f"first_difference_from_{control}"] = i
                    break
        if seed == 2026112202:
            for i in (38, 55):
                for control in ("R21", "R23"):
                    if i < min(len(logs[control]), len(logs["R24"])):
                        pair[f"{control}_R24_event{i}_same_public"] = (
                            old.public_key(ds[control], i) == old.public_key(ds["R24"], i)
                        )
                        physical = [
                            old.state_key(ds[v], logs[v][i]["observation_step"])
                            for v in (control, "R24")
                        ]
                        pair[f"{control}_R24_event{i}_same_physical"] = bool(
                            physical[0] and physical[0] == physical[1]
                        )
    data = {v: old.score(p) for v, p in runs.items()}
    if pair["gate"]:
        for v in ("R21", "R23"):
            for left, right in zip(data[v]["decisions"], data["R24"]["decisions"]):
                fields = (
                    "kind",
                    "members",
                    "support",
                    "ticks",
                    "submitted",
                    "accepted",
                )
                changed = [field for field in fields if left[field] != right[field]]
                if changed:
                    pair[f"first_discrete_difference_from_{v}"] = dict(
                        event=right["event"],
                        fields=changed,
                        control={key: left[key] for key in fields},
                        candidate={key: right[key] for key in fields},
                    )
                    break
    archived = read(versions["R23"] / "results.json")[str(seed)]
    assert all(data[v] == archived[v] for v in ("R21", "R23"))
    missing = {}
    for version, result in data.items():
        missing[version] = [
            dict(
                event=row["event"],
                kind=row["kind"],
                omitted=[
                    i
                    for i, state in enumerate(row["states"])
                    if state == "HELD" and not row["members"][i]
                ],
            )
            for row in result["decisions"]
            if row["kind"] in (0, 1)
            and any(
                s == "HELD" and not m for s, m in zip(row["states"], row["members"])
            )
        ]
    return dict(pair=pair, missing_held_on_moves=missing, **data)


def main():
    assert sha(J / "trained.pt") == read(J / "training.json")["weights"]
    for path, expected in old.PROTOCOL["weights"].items():
        assert sha(B / "panda-handoff-R11" / path) == expected
    ref = old.rows(B / old.PROTOCOL["prefix"] / "retest")
    save(
        J / "results.json",
        {
            str(c["episode_seed"]): compare(c["episode_seed"], c["layout"], ref)
            for c in read(R / "layouts.json")["cases"]
        },
    )


if __name__ == "__main__":
    main()
