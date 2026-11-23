"""Encode admitted teacher actions causally; sample episodes then actions within each family."""

from pathlib import Path

import numpy as np
import torch

from common import J, read, sha


def takeover_data(paired, net):
    xs, ys = [], []
    groups = {"high": [], "reject": [], "follow": []}
    meta = read(J / "admission.json")["admitted"]
    index = []
    for episode in read(J / "dataset.json")["episodes"]:
        name = episode["id"]
        m = meta[name]
        records = episode["records"]
        fs = []
        focused = []
        follow = []
        for row in records:
            path = Path(row["observation_file"])
            assert sha(path) == row["observation_sha256"]
            fs.append(paired.frame(path, row["observation"]))
            if not row["positive_label"]:
                continue
            assert (
                len(fs) >= 4
                and row["origin"] == "teacher"
                and row["feedback"]["accepted"]
            )
            lab = row["label"]
            i = row["source_event"]
            member = sum((1 << j) * arm for j, arm in enumerate(lab["members"]))
            target = [lab["kind"], member, *lab["support"], lab["duration"]]
            xs.append(paired.context(net, fs[-3:]))
            ys.append(target)
            idx = len(xs) - 1
            index.append(
                dict(
                    episode=name,
                    event=i,
                    family=m["family"],
                    gap_mm=row["geometry"]["gap_mm"],
                    sha=row["observation_sha256"],
                    target=target,
                )
            )
            if (
                m["family"] == "high"
                and i < m["release"]
                and row["geometry"]["gap_mm"] > 3
            ) or (m["family"] == "reject" and i == m["release"]):
                focused.append(idx)
            else:
                follow.append(idx)
        assert focused and follow
        groups[m["family"]].append(focused)
        groups["follow"].append(follow)
    assert all(groups.values())
    return (
        torch.tensor(np.stack(xs), device="cuda"),
        torch.tensor(ys, device="cuda"),
        groups,
        index,
    )


def balanced(group, step):
    # One action per admitted trajectory per update; cycle through every action of that trajectory.
    return [events[step % len(events)] for events in group]
