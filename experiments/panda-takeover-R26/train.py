"""Fine-tune the R19 discrete readout with verified physical arrivals; freeze all other weights."""

import importlib.util
import random
import numpy as np
import torch
from torch.nn import functional as F
import sys
from takeover import balanced, takeover_data
from common import B, J, read, save, sha

sys.path.append(str(B / "panda-interval-R24"))
from interval import interval_batch, R21

P = B / "panda-paired-R17"
CONTROL = B / "panda-teacher-release-R19"
spec = importlib.util.spec_from_file_location("paired_training", P / "train.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def main(middle_weight=0.5, takeover_scale=1.0):
    recipe = read(J / "recipe.json")
    assert (
        sha(CONTROL / "trained.pt") == recipe["parent_sha"]
        and not (J / "trained.pt").exists()
    )
    seed = recipe["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(3)
    net, _ = paired.load_checkpoint(CONTROL / "trained.pt", "cuda")
    net.eval().requires_grad_(False)
    # Preserve all R19 replay sources and append the new adjacent decision pairs.
    paired.SOURCES = [*paired.SOURCES, CONTROL / "dataset.json", R21 / "dataset.json"]
    x, y, groups, pos, ids, neg_ids = paired.training_data(net, recipe)
    neg = np.arange(len(y), len(x))
    assert len(neg) == len(neg_ids) == 5 and net.member_width == 8
    offset = 2 * (317 + net.member_width)
    rows = slice(offset, offset + 319)
    orig = net.discrete
    head = torch.nn.Linear(256, 319, device="cuda")
    with torch.no_grad():
        head.weight.copy_(orig.weight[rows])
        head.bias.copy_(orig.bias[rows])
        base = head(x).detach()
    families = {
        e["id"]: e["family"] for e in read(CONTROL / "dataset.json")["episodes"]
    }
    group_names = [
        "direction"
        if p["group"] == 5
        else families[p["episode"]]
        if p["group"] == 4
        else "recent"
        if p["group"] == 3
        else "historic"
        for p in ids
    ]
    pools = [
        np.flatnonzero(np.array(group_names) == s)
        for s in ("historic", "recent", "horizontal", "ee", "direction")
    ]
    assert all(len(pool) >= 3 for pool in pools)

    arrival_rows = pos[pools[-1]]
    move_rows = arrival_rows - 1
    assert all(i in groups[-1] for i in move_rows)
    assert all(ids[i]["index"] == 3 for i in pools[-1])
    assert (y[move_rows, :2] == y.new_tensor([0, 7])).all()
    assert (y[arrival_rows, :2] == y.new_tensor([6, 1])).all()

    intervals, labels, evidence = interval_batch(
        paired, net, [ids[i] for i in pools[-1]]
    )
    for frame, original_rows in ((2, move_rows), (3, arrival_rows)):
        assert torch.equal(intervals[:, frame], x[original_rows])
        assert torch.equal(labels[:, frame], y[original_rows])
    save(J / "intervals.json", evidence)
    near_x, near_y = intervals[:, 0], labels[:, 0]
    middle_x, middle_y = intervals[:, 1], labels[:, 1]

    @torch.no_grad()
    def metrics():
        pred = head(x)
        release = pred[pos, :8].argmax(1) == 6
        full = (
            release
            & (pred[pos, 9:16].argmax(1) == 0)
            & (pred[pos, 16:19].gt(0) == y.new_tensor([True, False, False])).all(1)
            & (pred[pos, 19:].argmax(1) == 99)
        )

        def joint(indices):
            actual = pred[indices]
            correct = (actual[:, :8].argmax(1) == y[indices, 0]) & (
                actual[:, 8:16].argmax(1) == y[indices, 1]
            )
            return correct.tolist()

        return dict(
            adjacent_move_correct=joint(move_rows),
            adjacent_release_correct=joint(arrival_rows),
            positive_kind=int(release.sum()),
            positive_complete=int(full.sum()),
            by_pool=[
                dict(n=len(a), kind=int(release[a].sum()), complete=int(full[a].sum()))
                for a in pools
            ],
            negative_kind=pred[neg, :8].argmax(1).tolist(),
        )

    tx, ty, trajectory_groups, teacher_index = takeover_data(paired, net)
    before = metrics()
    optim = torch.optim.Adam(head.parameters(), lr=recipe["lr"])
    coverage = set()
    for step in range(recipe["steps"]):
        pool = pools[step % len(pools)]
        sel = pool[(step // len(pools) + np.arange(len(neg))) % len(pool)]
        coverage.update((int(i), j) for j, i in enumerate(sel))
        replay = np.concatenate(
            [rng.choice(g, n) for g, n in zip(groups, recipe["replay"], strict=True)]
        )
        pp, pn, pr = head(x[pos[sel]]), head(x[neg]), head(x[replay])
        high, low = paired.signed_score(pp), paired.signed_score(pn)
        # Train both ends of each true adjacent transition together, at equal frequency.
        batch = (step + np.arange(recipe["boundary_pairs_per_update"])) % len(
            arrival_rows
        )
        boundary_rows = np.concatenate([move_rows[batch], arrival_rows[batch]])
        loss = (
            0.5 * paired.supervised(head(near_x[batch]), near_y[batch])
            + middle_weight * paired.supervised(head(middle_x[batch]), middle_y[batch])
            + paired.supervised(head(x[boundary_rows]), y[boundary_rows])
            + paired.supervised(pp, y[pos[sel]])
            + F.softplus(low).mean()
            + F.softplus(recipe["margin"] - high + low).mean()
            + paired.supervised(pr, y[replay])
            + recipe["anchor"] * F.mse_loss(pr, base[replay])
        )
        for family, weight in (("high", 0.5), ("reject", 0.5), ("follow", 0.15)):
            picks = balanced(trajectory_groups[family], step)
            loss = loss + takeover_scale * weight * paired.supervised(
                head(tx[picks]), ty[picks]
            )
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3)
        optim.step()
    assert len(coverage) == len(pos) * len(neg)
    after = metrics()
    with torch.no_grad():
        orig.weight[rows].copy_(head.weight)
        orig.bias[rows].copy_(head.bias)
    parent, _ = paired.load_checkpoint(CONTROL / "trained.pt", "cpu")
    altered = net.cpu().state_dict()
    for k, v in parent.state_dict().items():
        if k in ("discrete.weight", "discrete.bias"):
            assert torch.equal(v[:offset], altered[k][:offset]) and torch.equal(
                v[offset + 319 :], altered[k][offset + 319 :]
            )
        else:
            assert torch.equal(v, altered[k]), k
    meta = dict(
        recipe=recipe,
        interval_manifest_sha=sha(J / "intervals.json"),
        middle_loss_weight=middle_weight,
        samples_per_decision_per_episode=recipe["steps"]
        * len(batch)
        // len(arrival_rows),
        near_loss_weight=0.5,
        takeover_sha=sha(J / "dataset.json"),
        teacher_index=teacher_index,
        teacher_losses=dict(high=0.5, reject=0.5, follow=0.15),
        before=before,
        after=after,
        positive_sources=ids,
        negative_ids=neg_ids,
        unique_pairs=len(coverage),
        replay_sizes=list(map(len, groups)),
        data_sha={str(p): sha(p) for p in paired.SOURCES},
    )
    paired.save_checkpoint(J / "trained.pt", net, meta)
    save(J / "training.json", dict(**meta, weights=sha(J / "trained.pt")))


if __name__ == "__main__":
    main()
