"""Account for the two event-38 margin changes along the original Adam trajectory in memory."""

import importlib.util
import random
import numpy as np
import torch
from torch.nn import functional as F
from replay import HERE, R17, R19, heads, read, save


def main():
    spec = importlib.util.spec_from_file_location("archived_train19", R19 / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    paired = train.paired
    cfg = read(R19 / "recipe.json")
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    torch.set_num_threads(3)
    net, _ = paired.load_checkpoint(R17 / "trained.pt", "cuda")
    net.eval().requires_grad_(False)
    paired.SOURCES = [*paired.SOURCES, R19 / "dataset.json"]
    x, y, groups, pos, ids, neg_ids = paired.training_data(net, cfg)
    assert ids == read(R19 / "training.json")["positive_sources"] and len(neg_ids) == 5
    neg = np.arange(len(y), len(x))
    start = 2 * (317 + net.member_width)
    rows = slice(start, start + 319)
    head = torch.nn.Linear(256, 319, device="cuda")
    with torch.no_grad():
        head.weight.copy_(net.discrete.weight[rows])
        head.bias.copy_(net.discrete.bias[rows])
        base = head(x).detach()
    family = {ep["id"]: ep["family"] for ep in read(R19 / "dataset.json")["episodes"]}
    pool_names = ["historic", "recent", "horizontal", "ee"]
    strata = [
        family[r["episode"]]
        if r["group"] == 4
        else "recent"
        if r["group"] == 3
        else "historic"
        for r in ids
    ]
    pools = [np.flatnonzero(np.array(strata) == p) for p in pool_names]
    folder = R19 / "R19-2026112202/retest"
    z, h, _ = heads.encode(folder, heads.rows(folder), 38)
    ctx = net.context(z.reshape(1, -1))[0].detach().double()
    aug = torch.cat((ctx, ctx.new_ones(1)))
    cols = [6, 0, 15, 9]  # release, qpos, categorical member masks 7 and 1

    def matrix(layer):
        return torch.cat(
            (
                layer.weight[cols].detach().double(),
                layer.bias[cols, None].detach().double(),
            ),
            1,
        )

    initial = matrix(head)
    labels = ["pair_" + p for p in pool_names] + [
        "binary_negatives",
        "old_replay",
        "new_move",
        "new_begin",
        "new_continue",
        "moment_roundoff",
    ]
    mom = aug.new_zeros((len(labels), 4, len(aug)))
    impact = aug.new_zeros((len(labels), 4))
    counts = dict.fromkeys(labels, 0)
    optim = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    beta1, beta2 = optim.param_groups[0]["betas"]
    eps = optim.param_groups[0]["eps"]
    trace = []
    for step in range(cfg["steps"]):
        t = step + 1
        pool = pools[step % 4]
        sel = pool[(step // 4 + np.arange(len(neg))) % len(pool)]
        replay = np.concatenate(
            [rng.choice(g, n) for g, n in zip(groups, cfg["replay"], strict=True)]
        )
        xs = [x[pos[sel]], x[neg], x[replay]]
        pp, pn, pr = [head(a) for a in xs]
        for p in (pp, pn, pr):
            p.retain_grad()
        high, low = paired.signed_score(pp), paired.signed_score(pn)
        loss = (
            paired.supervised(pp, y[pos[sel]])
            + F.softplus(low).mean()
            + F.softplus(cfg["margin"] - high + low).mean()
            + paired.supervised(pr, y[replay])
            + cfg["anchor"] * F.mse_loss(pr, base[replay])
        )
        optim.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 3)
        optim.step()
        with torch.no_grad():
            # Differentiate with respect to the actual output logits. This includes
            # supervised, ranking and anchor terms exactly where used in the sealed loss.
            replay_tags = np.full(len(replay), 5)
            last = np.arange(len(replay)) >= sum(cfg["replay"][:-1])
            kinds = y[replay, 0].cpu().numpy()
            replay_tags[last & (kinds < 2)] = 6
            replay_tags[last & (kinds == 6)] = 7
            replay_tags[last & (kinds == 7)] = 8
            assert np.all(replay_tags[last] != 5)
            tags = np.r_[np.full(len(sel), step % 4), np.full(len(neg), 4), replay_tags]
            dg = torch.cat([p.grad[:, cols] for p in (pp, pn, pr)]).double()
            inputs = torch.cat(xs).double()
            inputs = torch.cat([inputs, torch.ones_like(inputs[:, :1])], 1)
            mom.mul_(beta1)
            for tag in np.unique(tags):
                ix = np.flatnonzero(tags == tag)
                grad = dg[ix].T @ inputs[ix]
                mom[tag] += grad * (1 - beta1) * torch.clamp(3 / (norm + 1e-6), max=1)
                counts[labels[tag]] += len(ix)
            # Keep the difference between analytical group gradients and the actual
            # floating-point Adam moment separate from all data sources.
            actual_moment = torch.cat(
                (
                    optim.state[head.weight]["exp_avg"][cols],
                    optim.state[head.bias]["exp_avg"][cols, None],
                ),
                1,
            ).double()
            mom[-1] = actual_moment - mom[:-1].sum(0)
            v = torch.cat(
                (
                    optim.state[head.weight]["exp_avg_sq"][cols],
                    optim.state[head.bias]["exp_avg_sq"][cols, None],
                ),
                1,
            ).double()
            denom = (v / (1 - beta2**t)).sqrt() + eps
            impact += (-cfg["lr"] / (1 - beta1**t) * (mom / denom)) @ aug
            vals = (matrix(head) @ aug).tolist()
            trace.append(
                dict(
                    step=t, release_move=vals[0] - vals[1], three_one=vals[2] - vals[3]
                )
            )
    frozen, _ = paired.load_checkpoint(R19 / "trained.pt", "cpu")
    assert torch.equal(head.weight.cpu(), frozen.discrete.weight[rows]) and torch.equal(
        head.bias.cpu(), frozen.discrete.bias[rows]
    )
    end = matrix(head)
    observed = (end - initial) @ aug
    residual = (observed - impact.sum(0)).abs().max().item()
    assert residual < 0.002, residual

    def report(v):
        a = v.tolist()
        return dict(
            release=a[0],
            qpos=a[1],
            three=a[2],
            one=a[3],
            release_move=a[0] - a[1],
            three_one=a[2] - a[3],
        )

    out = dict(
        checkpoint_head_bitwise_equal=True,
        steps=cfg["steps"],
        max_per_logit_residual=residual,
        initial=report(initial @ aug),
        final=report(end @ aug),
        weight_only=report((end - initial)[:, :-1] @ ctx),
        bias_only=report((end - initial)[:, -1]),
        observed_delta=report(observed),
        contributions={
            s: dict(draws=counts[s], **report(impact[k])) for k, s in enumerate(labels)
        },
        trace=trace,
    )
    save(HERE / "updates.json", out)


if __name__ == "__main__":
    main()
