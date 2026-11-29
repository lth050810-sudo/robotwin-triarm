"""Scalar red begin-release residual. The deployment API takes raw XYZ windows."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FUSION = ROOT / "panda-rgbd-R30D/fusion.pt"
FUSION_SHA = "f251e6bec1fed5eda8f76cdd6a50513c80c6e0dd7474fea6a27ed2121d9f48e7"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


geometry = load_source("r30bc_geometry", ROOT / "panda-rgbd-R30BC/study.py")


def eligible(public, prev_pending):
    return (list(public[8:11]) == [0, 1, 1]
            and public[11] == 1 and prev_pending[0] == 1)


class RedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = geometry.Encoder()
        self.head = nn.Linear(64, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("center", torch.zeros(64))
        self.register_buffer("scale", torch.ones(64))

    def from_encoded(self, features):
        return self.head((features - self.center) / self.scale).flatten()

    def forward(self, grids):
        return self.from_encoded(self.encoder(grids))


def load_model(weight_path):
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    model = RedReadout()
    model.load_state_dict(checkpoint["state"])
    return model.eval()


@torch.inference_mode()
def predict_delta(model, grids):
    x = torch.as_tensor(grids, dtype=torch.float32, device="cpu")
    assert x.ndim == 5 and tuple(x.shape[1:]) == (3, 5, 16, 16)
    return model(x).cpu().numpy()


def balanced_weights(rows):
    keys = [(r["seed"], r["class"] or "original", r["kind"] == 6, r["source"]) for r in rows]
    widths = defaultdict(set)
    for key in keys:
        for level, item in enumerate(key):
            widths[key[:level]].add(item)
    counts = Counter(keys)
    return torch.tensor([1.0 / (np.prod([len(widths[k[:i]]) for i in range(4)]) * counts[k])
                         for k in keys], dtype=torch.float32)


def fit(group, rows, grids, readout):
    assert group in ("group1", "group2")
    assert all(eligible(r["public"], r["prev_pending"]) and r["kind"] in (0, 1, 6)
               and r["arm"] == 1 and r["phase"] in ("move", "begin") for r in rows)
    torch.manual_seed(42)
    assert sha(FUSION) == FUSION_SHA
    model = RedReadout()
    frozen = torch.load(FUSION, map_location="cpu", weights_only=True)
    model.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in frozen.items()
                                   if k.startswith("encoder.")})
    independent = group == "group2"
    model.encoder.requires_grad_(independent)
    x = torch.as_tensor(grids, dtype=torch.float32)
    with torch.no_grad():
        encoded = model.encoder(x)
        model.center.copy_(encoded.mean(0))
        model.scale.copy_(encoded.std(0, unbiased=False).clamp_min(.05))
        assert not model.from_encoded(encoded).count_nonzero()
    parameters = [{"params": model.head.parameters(), "lr": .02}]
    if independent:
        parameters.append({"params": model.encoder.parameters(), "lr": .0005})
    optimizer = torch.optim.AdamW(parameters, weight_decay=.001)
    weights = balanced_weights(rows)
    assert abs(weights.sum().item() - 1) < 1e-5
    base = torch.tensor([r["action_pre"][:8] for r in rows], dtype=torch.float32)
    other = base[:, :6].amax(1)
    continuation = torch.tensor(np.asarray([r["r31"] for r in rows]) @ readout["weights"]
                                + readout["bias"], dtype=torch.float32)
    sign = torch.tensor([1 if r["kind"] == 6 else -1 for r in rows])
    for _ in range(1000):
        delta = model(x) if independent else model.from_encoded(encoded)
        begin = base[:, 6] + delta
        after_r31 = torch.maximum(other, begin) + continuation
        margin = sign * (begin - torch.maximum(other, after_r31))
        loss = (weights * (2 - margin).clamp_min(0).square()).sum()
        objective = loss + .001 * model.head.weight.square().sum()
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert independent or n_params == 65
    return model.eval(), dict(trainable=n_params, rows=len(rows), objective=objective.item(),
                              layouts=sorted({r["seed"] for r in rows}),
                              source_counts=dict(Counter(r["source"] for r in rows)))
