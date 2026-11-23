"""Independent action-kind and arm-set updates on the verified R28 pairs."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

J = Path(__file__).resolve().parent
B = J.parent
ARCHIVE = B / "panda-adjacent-R28"
sys.path.insert(0, str(ARCHIVE))
import study as old

COLUMNS = {"timing": [0, 1, 6], "members": [9, 15]}


def fit(x, base, truth, layouts, train, part):
    start = 0 if part == "timing" else 8
    cols = [c - start for c in COLUMNS[part]]
    layer = torch.nn.Linear(x.shape[-1], len(cols), device=x.device)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=.0001)
    layout_weight = torch.tensor(
        [1 / sum(layouts[k] == layouts[i] for k in train) for i in train], device=x.device)
    layout_weight /= layout_weight.sum()
    for _ in range(200):
        logits = base[train, :, start:start+8].clone()
        delta = layer(x[train])
        logits[:, :, cols] += delta
        if part == "members":
            # The release-action grammar excludes the empty arm set.
            logits[:, 1, 0] = -torch.inf
        ce = F.cross_entropy(logits.flatten(0, 1), truth[train].flatten(), reduction="none")
        loss = layout_weight @ (ce.reshape(-1, 2).mean(1) + .04 * delta.square().mean((1, 2)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return layer


def scored(logits, meta):
    rows = old.score(logits, meta)
    for r, m in zip(rows, meta):
        r["early"] = r["kind"][0] == 6
        r["move_kind"] = r["kind"][0] == m["move_kind"]
        r["release_kind"] = r["kind"][1] == 6
        r["kind_pair"] = r["move_kind"] and r["release_kind"]
        r["three_on_move"] = r["members"][0] == 7
        r["one_on_release"] = r["members"][1] == 1
    return rows


def counts(rows):
    return {k:sum(row[k] for row in rows) for k in rows[0] if isinstance(rows[0][k], bool)}


def main():
    torch.manual_seed(42)
    old.J = J  # Only redirect the regenerated manifest, never write to the R28 directory.
    net = old.prior.load_checkpoint(old.R/"trained.pt", "cuda")[0].eval().requires_grad_(False)
    x, base, meta = old.pairs(net)
    assert (J/"pairs.json").read_bytes() == (ARCHIVE/"pairs.json").read_bytes()
    layouts = [m["layout"] for m in meta]
    truth = {"timing": torch.tensor([[m["move_kind"],6] for m in meta],device=x.device),
             "members": torch.tensor([[7,1]] * len(meta),device=x.device)}
    folds = {}
    versions = {s:base.clone() for s in (*COLUMNS, "combined")}
    for group in sorted(set(layouts)):
        train = [i for i,g in enumerate(layouts) if g!=group]
        test = [i for i,g in enumerate(layouts) if g==group]
        training_meta = [meta[i] for i in train]
        fold = {"train": train,"test": test,"base": counts(scored(base[train], training_meta))}
        for part,cols in COLUMNS.items():
            layer = fit(x,base,truth[part],layouts,train,part)
            with torch.no_grad():
                delta = layer(x)
                fitted = base.clone()
                fitted[:,:,cols] += delta
                versions[part][test] = fitted[test]
                mixed = versions["combined"][test]
                mixed[:,:,cols] = fitted[test][:,:,cols]
                versions["combined"][test] = mixed
            fold[part] = counts(scored(fitted[train], training_meta))
        folds[group] = fold
    assert torch.equal(versions["timing"][:,:,8:], base[:,:,8:])
    assert torch.equal(versions["members"][:,:,:8], base[:,:,:8])
    rows = {s:scored(t,meta) for s,t in {"R26":base,**versions}.items()}
    archived = old.read(ARCHIVE/"validation.json")["baseline"]
    assert all(all(now[k]==v for k,v in ref.items()) for ref,now in zip(archived, rows["R26"]))
    summary = {s:counts(rs) for s,rs in rows.items()}
    baseline = rows["R26"]
    # Do not substitute newly gained releases for previously correct ones.
    for s,rs in rows.items():
        summary[s]["original_releases_retained"] = sum(a["release"] and b["release"] for a,b in zip(baseline,rs))
    def qualifies(s):
        t = summary[s]
        return t["early"]<12 and t["original_releases_retained"]==23 and t["move"]>=13 and t["pair"]>11
    passed = [s for s in ("timing","combined") if qualifies(s)]
    output=dict(summary=summary,rows=rows,folds=folds,eligible=passed)
    (J/"results.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(summary), passed, flush=True)
    if passed:
        chosen=passed[0]
        offset=2*(317+net.member_width)
        for part in (("timing",) if chosen=="timing" else ("timing","members")):
            layer=fit(x,base,truth[part],layouts,list(range(len(meta))),part)
            with torch.no_grad():
                for i,c in enumerate(COLUMNS[part]):
                    net.discrete.weight[offset+c].add_(layer.weight[i])
                    net.discrete.bias[offset+c].add_(layer.bias[i])
        old.save_checkpoint(J/"trained.pt",net,dict(candidate=chosen,seed=42))
        (J/"training.json").write_text(json.dumps(dict(weights=old.prior.sha(J/"trained.pt"),candidate=chosen)))


if __name__=="__main__":
    main()
