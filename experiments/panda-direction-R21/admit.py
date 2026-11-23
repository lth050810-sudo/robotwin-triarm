"""Admit adjacent movement/release pairs only after checking measured world displacement."""

import importlib.util
import sys
from common import B, J, R, read, save


def archived(name):
    source = B / "panda-teacher-release-R19" / (name + ".py")
    spec = importlib.util.spec_from_file_location("sealed_" + name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parent = archived("admit")
    sys.path.insert(0, str(R))
    from evidence import stream

    episodes, accepted, excluded = [], {}, {}
    for folder in sorted(J.glob("horizontal-*/")):
        try:
            ep, meta = parent.verify(folder)
            a, b = meta["precontext_steps"][-1], meta["step"]
            poses = {
                f["step"]: f["poses"][0]
                for f in stream(folder / "retest", a, b)
                if f["step"] in (a, b)
            }
            dx, dy = [1000 * (poses[b][k][3] - poses[a][k][3]) for k in (0, 1)]
            assert dx > 0 > dy and meta["xy_gain_mm"] >= 30, (dx, dy)
            move, release = ep["records"][2:4]
            assert all(r["positive_label"] for r in (move, release))
            assert move["source_event"] + 1 == release["source_event"] == meta["event"]
            assert move["label"]["kind"] == 0 and move["label"]["members"] == [True] * 3
            assert release["label"]["kind"] == 6 and release["label"]["members"] == [
                True,
                False,
                False,
            ]
            assert release["label"]["support"] == [True, False, False]
            meta.update(dx_mm=dx, dy_mm=dy)
        except (AssertionError, ValueError, KeyError, FileNotFoundError) as exc:
            result = folder / "retest/result.json"
            excluded[folder.name] = {
                "reason": repr(exc),
                "simulation": read(result).get("error") if result.exists() else None,
            }
            continue
        accepted[folder.name] = meta
        episodes.append(ep)
    save(J / "admission.json", dict(admitted=accepted, excluded=excluded))
    assert len(episodes) >= 4 and len({m["scene"] for m in accepted.values()}) == 4, (
        list(accepted)
    )
    assert len({e["records"][3]["observation_sha256"] for e in episodes}) == len(
        episodes
    )
    save(J / "dataset.json", {"episodes": episodes})


if __name__ == "__main__":
    main()
