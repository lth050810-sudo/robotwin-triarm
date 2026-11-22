"""Train the current discrete readout on real first-blue releases and binary counterexamples."""
import hashlib
import io
import json
import random
import sys
import tarfile

import numpy as np
import torch
from torch.nn import functional as F

from common import A, B, J, R, read, save, sha

sys.path[:0] = [str(A / "src"), str(A / "upstream")]
from policy.robofactory_dp_panda.observation import CAMERAS, encode_observation
from policy.robofactory_dp_panda.train import load_checkpoint, save_checkpoint

CONTROL = B / "panda-arrival-R15"
ARCHIVE = B / "panda-window-R16/negative-windows.tar.gz"
SOURCES = [B / "panda-teacher20-20261117-9qr3up_n/data20/manifest.json",
           B / "panda-blue-correction-R10/dataset.json", R / "dataset.json", CONTROL / "dataset.json"]


def frame(data, public):
    with np.load(data, allow_pickle=False) as z:
        obs = dict(public, images={k: z[k] for k in CAMERAS}, ee=z["ee"],
                   state=z["state"], control_target=z["control_target"])
        return encode_observation(obs, True, "matrix6d")


@torch.no_grad()
def context(net, frames):
    batch = {k: torch.from_numpy(np.stack([f[k] for f in frames])[None]).cuda() for k in frames[0]}
    return net.features(batch)[0].cpu().numpy()


def training_data(net, recipe):
    features, labels, positives, identities = [], [], [], []
    groups = [[] for _ in SOURCES]
    with np.load(B / "panda-learn-20261120-R1/teacher-cache.npz") as cache:
        cached = {k: cache[k] for k in ("ep", "i", "ctx")}
    for group, path in enumerate(SOURCES):
        for ep in read(path)["episodes"]:
            if ep["split"] != "train":
                continue
            rs = ep["records"]
            frames = []
            if group == 0:
                ids = np.flatnonzero(cached["ep"] == ep["id"])
                assert np.array_equal(cached["i"][ids], np.arange(len(rs)))
            else:
                for row in rs:
                    p = path.parent / row["observation_file"]
                    assert sha(p) == row["observation_sha256"]
                    frames.append(frame(p, row["observation"]))
            first = True
            for i, row in enumerate(rs):
                if not row["positive_label"]:
                    continue
                label = row["label"]
                members = sum((1 << k) * x for k, x in enumerate(label["members"]))
                if first and label["kind"] == 6:
                    assert members == 1 and label["support"] == [True, False, False]
                    assert label["duration"] == 100
                    positives.append(len(features))
                    identities.append(dict(group=group, episode=ep["id"], index=i, sha=row["observation_sha256"]))
                    first = False
                groups[group].append(len(features))
                features.append(cached["ctx"][ids[i]] if group == 0 else
                                context(net, [frames[max(0,j)] for j in range(i-2,i+1)]))
                labels.append([label["kind"], members, *label["support"], label["duration"]])
            assert not first
    negative_ids = []
    protocol = read(R / "protocol.json")
    assert sha(ARCHIVE) == recipe["negative_sha"]
    with tarfile.open(ARCHIVE) as archive:
        for sample in json.load(archive.extractfile("samples.json")):
            assert sample["can_begin_blue_release"] is False
            assert sample["layout"] in protocol["old_layout_ids"] and sample["layout"] not in protocol["held_out"]
            frames = []
            for row in sample["public_window"]:
                buf = archive.extractfile(row["file"]).read()
                assert hashlib.sha256(buf).hexdigest() == row["sha256"]
                frames.append(frame(io.BytesIO(buf), row["public"]))
            assert len(frames) == 4
            features.append(context(net, frames[-3:]))
            negative_ids.append(sample["id"])
    assert len(set(p["sha"] for p in identities)) == len(identities)
    assert len(negative_ids) == len(set(negative_ids)) == 5
    return (torch.tensor(np.stack(features), device="cuda"), torch.tensor(labels, device="cuda"),
            groups, np.array(positives), identities, negative_ids)


def signed_score(logits):
    return logits[:, 6] - torch.logsumexp(torch.cat([logits[:, :6], logits[:, 7:8]], dim=1), dim=1)


def supervised(p, t):
    contact = t[:, 0] >= 2
    duration = F.cross_entropy(p[contact, 19:], t[contact, 5] - 1) if contact.any() else 0
    return (F.cross_entropy(p[:, :8], t[:, 0]) + F.cross_entropy(p[:, 8:16], t[:, 1]) +
            F.binary_cross_entropy_with_logits(p[:, 16:19], t[:, 2:5].float()) + duration)


def main():
    recipe = read(J / "recipe.json")
    assert not (J / "trained.pt").exists()
    assert sha(CONTROL / "trained.pt") == recipe["parent_sha"]
    torch.manual_seed(recipe["seed"])
    random.seed(recipe["seed"])
    rng = np.random.default_rng(recipe["seed"])
    torch.set_num_threads(3)
    net, _ = load_checkpoint(CONTROL / "trained.pt", "cuda")
    net.eval().requires_grad_(False)
    x, y, groups, pos, ids, negatives = training_data(net, recipe)
    n = len(negatives)
    neg = np.arange(len(y), len(x))
    assert len(neg) == n
    offset = 2 * (317 + net.member_width)
    assert net.member_width == 8
    orig = net.discrete
    head = torch.nn.Linear(256, 319, device="cuda")
    with torch.no_grad():
        head.weight.copy_(orig.weight[offset:offset+319])
        head.bias.copy_(orig.bias[offset:offset+319])
        base = head(x).detach()

    @torch.no_grad()
    def metrics():
        p = head(x)
        single = (p[pos, 9:16].argmax(1) == 0)
        fields = single & (p[pos, 16] > 0) & (p[pos, 19:].argmax(1) == 99)
        release = p[pos, :8].argmax(1) == 6
        return dict(positive_kind=int(release.sum()), positive_full=int((fields & release).sum()),
                    negative_kind=(p[neg, :8].argmax(1)).tolist(), negative_scores=signed_score(p[neg]).tolist(),
                    replay_kind=[int((p[g,:8].argmax(1)==y[g,0]).sum()) for g in groups])

    initial = metrics()
    optimizer = torch.optim.Adam(head.parameters(), lr=recipe["lr"])
    strata = [np.flatnonzero(np.array([p["group"] for p in ids]) == 3),
              np.flatnonzero(np.array([p["group"] for p in ids]) != 3)]
    pairs = set()
    for step in range(recipe["steps"]):
        pool = strata[step % 2]
        sel = pool[(step // 2 + np.arange(n)) % len(pool)]
        pairs.update((int(i), j) for j, i in enumerate(sel))
        replay = np.concatenate([rng.choice(g, count) for g, count in zip(groups,recipe["replay"])])
        pp, pn, pr = head(x[pos[sel]]), head(x[neg]), head(x[replay])
        high, low = signed_score(pp), signed_score(pn)
        loss = (supervised(pp, y[pos[sel]]) + F.softplus(low).mean() +
                F.softplus(recipe["margin"] - high + low).mean() + supervised(pr, y[replay]) +
                recipe["anchor"] * F.mse_loss(pr, base[replay]))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3)
        optimizer.step()
    assert len(pairs) == len(ids)*len(negatives)
    final = metrics()
    with torch.no_grad():
        orig.weight[offset:offset+319].copy_(head.weight)
        orig.bias[offset:offset+319].copy_(head.bias)
    frozen, _ = load_checkpoint(CONTROL / "trained.pt", "cpu")
    diff = net.cpu().state_dict()
    for k, value in frozen.state_dict().items():
        if k in {"discrete.weight","discrete.bias"}:
            assert torch.equal(value[:offset],diff[k][:offset]) and torch.equal(value[offset+319:],diff[k][offset+319:])
        else:
            assert torch.equal(value,diff[k]), k
    meta = dict(recipe=recipe, positives=ids, negatives=negatives, unique_pairs=len(pairs),
                replay_sizes=list(map(len, groups)), source_sha={str(s):sha(s) for s in SOURCES},
                initial=initial, final=final)
    save_checkpoint(J / "trained.pt",net,meta)
    save(J / "training.json", dict(**meta, weights=sha(J/"trained.pt")))


if __name__ == "__main__":
    main()
