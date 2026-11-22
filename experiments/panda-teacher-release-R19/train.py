"""Fine-tune the R17 discrete readout with verified physical arrivals; freeze all other weights."""

import importlib.util
import random
import numpy as np
import torch
from torch.nn import functional as F
from common import B, J, read, save, sha

P = B / "panda-paired-R17"
spec = importlib.util.spec_from_file_location("paired_training", P / "train.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def main():
    recipe = read(J / "recipe.json")
    assert (
        sha(P / "trained.pt") == recipe["parent_sha"]
        and not (J / "trained.pt").exists()
    )
    seed = recipe["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(3)
    net, _ = paired.load_checkpoint(P / "trained.pt", "cuda")
    net.eval().requires_grad_(False)
    # This process reuses the sealed R17 loader; the extra manifest is a fifth replay group.
    paired.SOURCES = [*paired.SOURCES, J / "dataset.json"]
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
    families = {e["id"]: e["family"] for e in read(J / "dataset.json")["episodes"]}
    group_names = [
        families[p["episode"]]
        if p["group"] == 4
        else "recent"
        if p["group"] == 3
        else "historic"
        for p in ids
    ]
    pools = [
        np.flatnonzero(np.array(group_names) == s)
        for s in ("historic", "recent", "horizontal", "ee")
    ]
    assert all(len(pool) >= 3 for pool in pools)

    @torch.no_grad()
    def metrics():
        pred = head(x)
        release = pred[pos, :8].argmax(1) == 6
        full = (
            release
            & (pred[pos, 9:16].argmax(1) == 0)
            & (pred[pos, 16] > 0)
            & (pred[pos, 19:].argmax(1) == 99)
        )
        return dict(
            positive_kind=int(release.sum()),
            positive_complete=int(full.sum()),
            by_pool=[
                dict(n=len(a), kind=int(release[a].sum()), complete=int(full[a].sum()))
                for a in pools
            ],
            negative_kind=pred[neg, :8].argmax(1).tolist(),
        )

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
        loss = (
            paired.supervised(pp, y[pos[sel]])
            + F.softplus(low).mean()
            + F.softplus(recipe["margin"] - high + low).mean()
            + paired.supervised(pr, y[replay])
            + recipe["anchor"] * F.mse_loss(pr, base[replay])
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
    parent, _ = paired.load_checkpoint(P / "trained.pt", "cpu")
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
