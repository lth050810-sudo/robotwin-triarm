"""Train member/support ablations and decode with the original protocol mask."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


def pending_history(ticket):
    ticket = ticket or {}
    kind = ticket.get("kind")
    assert kind in (None, "close", "hold", "release")
    arms = ticket.get("arms", [])
    return [*(float(kind == k) for k in (None, "close", "hold", "release")),
            *(float(f"arm_{i}" in arms) for i in range(3)), ticket.get("cursor", 0) / 100.0]


def network(width, classes):
    return nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, classes))


def member_mask(logits, observed):
    scores = logits.clone()
    scores[observed[:, :8].argmax(1) >= 2, 0] = -torch.inf
    return scores.argmax(1)


def support_inputs(observed, members, history):
    pieces = [observed, F.one_hot(members, 8).float()]
    if history is not None:
        pieces.append(history)
    return torch.cat(pieces, dim=1)


def train_heads(observed, rows, history, teacher_forcing):
    conditioned = observed.clone()
    if teacher_forcing:
        labels = torch.tensor([r["kind"] for r in rows])
        conditioned[:, :8] = F.one_hot(labels, 8).float()
    strata = [(r["seed"], r["arm"], r["phase"]) for r in rows]
    counts = Counter(strata)
    weights = torch.tensor([1 / counts[s] for s in strata])

    def fit(features, targets, classes):
        torch.manual_seed(42)
        model = network(features.shape[1], classes)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        for _ in range(260):
            logits = model(features)
            if classes == 8:
                loss = F.cross_entropy(logits, targets, reduction="none")
            else:
                loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(1)
            penalty = .0002 * logits.square().mean(1)
            optimizer.zero_grad()
            ((loss + penalty) * weights).sum().div(weights.sum()).backward()
            optimizer.step()
        return model.eval()

    member = fit(conditioned, torch.tensor([r["member"] for r in rows]), 8)
    with torch.no_grad():
        predicted = member_mask(member(conditioned), conditioned)
    supports = torch.tensor([[(r["support"] >> i) & 1 for i in range(3)] for r in rows]).float()
    support = fit(support_inputs(conditioned, predicted, history), supports, 3)
    return member, support


@torch.inference_mode()
def predict(member, support, observed, history=None):
    logits = member(observed)
    members = member_mask(logits, observed)
    scores = support(support_inputs(observed, members, history))
    masks = ((scores > 0).long() @ torch.tensor([1, 2, 4])) & members
    return [dict(pred=[int(k), int(m), int(s)], member_scores=ml.tolist(), support_scores=sl.tolist())
            for k, m, s, ml, sl in zip(observed[:, :8].argmax(1), members, masks, logits, scores)]
