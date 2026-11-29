"""Apply the learned discrete heads after the original R31 action selector."""
import json
from pathlib import Path

import numpy as np
import torch

from public_features import feature
from heads import network, pending_history, predict


class Deployed:
    def __init__(self):
        path = Path(__file__).resolve().parent / "weights/combined/all.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.member = network(27, 8).eval()
        self.support = network(43, 3).eval()
        self.member.load_state_dict(state["member"])
        self.support.load_state_dict(state["support"])

    def update(self, out, index, pred, audit):
        folder = out / "grids"
        current = json.loads((folder / f"{index}.public.json").read_text())
        prev = json.loads((folder / f"{index-1}.public.json").read_text())
        k = int(pred["kind"])
        assert k == int(np.argmax(audit["selection_logits"]))
        x = feature(k, current["contact"], current["feedback"])
        history = pending_history(prev["contact"]["pending"])
        row, = predict(self.member, self.support, torch.from_numpy(x[None]), torch.tensor([history]))
        _, m, s = row["pred"]
        pred.update(members=np.array([bool(m & (1<<j)) for j in range(3)]),
                    support=np.array([bool(s & (1<<j)) for j in range(3)]))
        audit.update(r33_member=row["member_scores"], r33_support=row["support_scores"])
