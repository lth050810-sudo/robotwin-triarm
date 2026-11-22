"""Supervised current-action readout; freeze the visual encoder and continuous policy."""

import random
import sys
import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
from common import A, B, J, PARENT, R, read, save, sha

sys.path[:0] = list(map(str, [A / "src", A / "upstream"]))
from policy.robofactory_dp_panda.train import load_checkpoint, save_checkpoint
from policy.robofactory_dp_panda.observation import CAMERAS, encode_observation


def main():
    recipe = read(J / "recipe.json")
    assert sha(R / "trained.pt") == PARENT
    seed = recipe["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(3)
    net, _ = load_checkpoint(R / "trained.pt", "cuda")
    net.requires_grad_(False)
    sources = [
        B / "panda-teacher20-20261117-9qr3up_n/data20/manifest.json",
        B / "panda-blue-correction-R10/dataset.json",
        R / "dataset.json",
        J / "dataset.json",
    ]
    with np.load(B / "panda-learn-20261120-R1/teacher-cache.npz") as f:
        cached = {k: f[k] for k in ("ctx", "ep", "i")}
    values = []
    labels = []
    groups = [[] for _ in range(5)]
    for s, path in enumerate(sources):
        for ep in read(path)["episodes"]:
            if ep["split"] != "train":
                continue
            rs = ep["records"]
            frames = []
            if s == 0:
                ids = np.flatnonzero(cached["ep"] == ep["id"])
                assert np.array_equal(cached["i"][ids], np.arange(len(rs)))
            else:
                for r in rs:
                    p = path.parent / Path(r["observation_file"])
                    assert sha(p) == r["observation_sha256"]
                    with np.load(p) as z:
                        ob = dict(
                            r["observation"],
                            images={k: z[k] for k in CAMERAS},
                            ee=z["ee"],
                            state=z["state"],
                            control_target=z["control_target"],
                        )
                        frames.append(encode_observation(ob, True, "matrix6d"))
            for i, r in enumerate(rs):
                if not r["positive_label"]:
                    continue
                lab = r["label"]
                group = (3 if lab["kind"] == 6 else 4) if s == 3 else s
                groups[group].append(len(values))
                if s == 0:
                    ctx = cached["ctx"][ids[i]]
                else:
                    win = [max(0, j) for j in range(i - 2, i + 1)]
                    hist = {
                        k: torch.from_numpy(np.stack([frames[j][k] for j in win])[None]).cuda()
                        for k in frames[0]
                    }
                    with torch.no_grad():
                        ctx = net.features(hist)[0].cpu().numpy()
                values.append(ctx)
                labels.append(
                    [lab["kind"], sum((1 << k) * x for k, x in enumerate(lab["members"])), *lab["support"]]
                )
    x = torch.tensor(np.array(values), device="cuda")
    y = torch.tensor(labels, device="cuda")
    original = net.discrete
    offset = 2 * (317 + net.member_width)
    dim = 19
    head = torch.nn.Linear(256, dim, device="cuda")
    with torch.no_grad():
        head.weight.copy_(original.weight[offset : offset + dim])
        head.bias.copy_(original.bias[offset : offset + dim])
        base = head(x).detach()

    def metrics():
        with torch.no_grad():
            p = head(x)
            return [
                dict(
                    n=len(g),
                    kind_ok=int((p[g, :8].argmax(1) == y[g, 0]).sum()),
                    members_ok=int((p[g, 8:16].argmax(1) == y[g, 1]).sum()),
                )
                for g in groups
            ]

    old = metrics()
    optimizer = torch.optim.Adam(head.parameters(), lr=recipe["lr"])
    for _ in range(recipe["steps"]):
        picks = np.concatenate([np.random.choice(g, n) for g, n in zip(groups, recipe["batch"])])
        p = head(x[picks])
        t = y[picks]
        loss = (
            F.cross_entropy(p[:, :8], t[:, 0])
            + F.cross_entropy(p[:, 8:16], t[:, 1])
            + F.binary_cross_entropy_with_logits(p[:, 16:], t[:, 2:].float())
        )
        n = sum(recipe["batch"][:3])
        loss += recipe["anchor"] * F.mse_loss(p[:n], base[picks[:n]])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
        optimizer.step()
    after = metrics()
    with torch.no_grad():
        original.weight[offset : offset + dim].copy_(head.weight)
        original.bias[offset : offset + dim].copy_(head.bias)
    meta = dict(
        parent_sha256=PARENT,
        sources={str(p): sha(p) for p in sources},
        recipe=recipe,
        before=old,
        after=after,
    )
    save_checkpoint(J / "trained.pt", net, meta)
    other, _ = load_checkpoint(R / "trained.pt", "cpu")
    state = net.cpu().state_dict()
    changed = [k for k, v in other.state_dict().items() if not torch.equal(v, state[k])]
    assert set(changed) == {"discrete.weight", "discrete.bias"}
    for k in changed:
        assert torch.equal(other.state_dict()[k][:offset], state[k][:offset]) and torch.equal(
            other.state_dict()[k][offset + dim :], state[k][offset + dim :]
        )
    save(J / "training.json", dict(**meta, weights=sha(J / "trained.pt"), changed=changed))


if __name__ == "__main__":
    main()
