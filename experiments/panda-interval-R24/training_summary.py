"""Tabulate exact action/member accuracy on the four real decision points."""

from common import J, read, save


def main():
    data = read(J / "audit.json")
    summary = {}
    for v in ("R21", "R23", "R24"):
        result = {}
        for k in ("near", "context_only", "last_move", "release"):
            frames = [ep[k][v] for ep in data["teachers"].values()]
            good = [
                r["kind"] == 6
                and r["members"] == r["support"] == [True, False, False]
                and r["ticks"] == 100
                if k == "release"
                else r["kind"] == 0 and r["members"] == [True] * 3
                for r in frames
            ]
            result[k] = dict(
                correct=sum(good),
                n=len(good),
                begin_release=sum(r["kind"] == 6 for r in frames),
            )
        summary[v] = result
    save(J / "summary-train.json", summary)


if __name__ == "__main__":
    main()
