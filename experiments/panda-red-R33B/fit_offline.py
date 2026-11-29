"""Seven paired layout folds and reproducible full-training refit."""
import argparse
import json
import sys

import numpy as np
import torch

from fit_model import HERE, ROOT, eligible, fit, load_model, load_source, predict_delta, sha

OLD = ROOT / "panda-public-R33A-TF"
CACHE = HERE / "cache"
sys.path.insert(0, str(ROOT / "panda-members-R32"))
from ablate import assess

heads = load_source("r33a_heads", OLD / "heads.py")
r31 = load_source("r31_readout", ROOT / "panda-continue-R31/readout.py")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_inputs(layouts):
    verification = read(HERE / "prepare-verification.json")
    names = ["original", *(s for seed in layouts for s in verification["fold_sources"][str(seed)])]
    assert len(names) == len(set(names)) == 15
    rows, grids, digests = [], [], {}
    for name in names:
        meta = CACHE / f"{name}.json"
        xyz = CACHE / f"{name}.npz"
        records = read(meta)["records"]
        with np.load(xyz, allow_pickle=False) as data:
            x = data["xyz"]
        assert x.dtype == np.float32 and x.shape == (len(records), 3, 5, 16, 16)
        assert np.isfinite(x).all()
        if name == "original":
            assert len(records) == 287 and all(not r["class"] for r in records)
        else:
            assert all(r["source"] == name for r in records)
            assert sum(r["designated"] for r in records) == 1
            assert sum(r["phase"] == "begin" for r in records) == 1
            assert all(r["kind"] < 2 for r in records if r["designated"])
        assert all(r["seed"] in layouts for r in records)
        rows.extend(records)
        grids.append(x)
        digests[name] = {p.suffix: sha(p) for p in (meta, xyz)}
        assert digests[name] == verification["paired_files"][name]
    assert len({(r["source"], r["event"]) for r in rows}) == len(rows)
    return rows, np.concatenate(grids), digests


def frozen_heads(seed):
    path = OLD / "weights/combined" / f"{seed}.pt"
    checks = {line.split()[1]:line.split()[0] for line in (OLD / "artifacts.sha256").read_text().splitlines()}
    assert sha(path) == checks[path.relative_to(OLD).as_posix()]
    state = torch.load(path, map_location="cpu", weights_only=True)
    member, support = heads.network(27, 8).eval(), heads.network(43, 3).eval()
    member.load_state_dict(state["member"])
    support.load_state_dict(state["support"])
    return member, support


def infer(rows, delta, model_heads, params):
    values, history, batch = [], [], []
    for r, adjustment in zip(rows, delta, strict=True):
        use = eligible(r["public"], r["prev_pending"])
        pre = np.array(r["action_pre"][:8], np.float32)
        original_pre = pre.copy()
        if use:
            pre[6] += adjustment
        post = r31.apply(pre, np.array(r["r31"]), params["weights"], params["bias"])
        cached = np.array(r["action"][:8])
        frozen = r31.apply(original_pre, np.array(r["r31"]), params["weights"], params["bias"])
        np.testing.assert_allclose(frozen, cached, rtol=2e-5, atol=2e-5)
        assert int(frozen.argmax()) == int(cached.argmax()) == int(np.argmax(r["public"][:8]))
        if not use or adjustment == 0:
            assert np.array_equal(frozen, post)
        assert np.array_equal(pre[:6], original_pre[:6]) and pre[7] == original_pre[7]
        kind = int(post.argmax())
        values.append([*map(float, np.arange(8) == kind), *r["public"][8:]])
        history.append(r["prev_pending"])
        batch.append({k: r[k] for k in ("source", "event", "seed", "arm", "phase", "kind", "member",
                     "support", "ticks", "estimated_ticks", "class", "designated")} |
                     dict(gate=bool(use), delta=float(adjustment) if use else 0.,
                          before=r["action_pre"][:8], action=post.tolist(), frozen_kind=int(frozen.argmax())))
    predictions = heads.predict(*model_heads, torch.tensor(values, dtype=torch.float32),
                                torch.tensor(history, dtype=torch.float32))
    return [r | p for r, p in zip(batch, predictions)]


def motion_summary(rows):
    move = [r for r in rows if r["phase"] == "move"]
    begin = [r for r in rows if r["phase"] == "begin"]
    designated = [r for r in move if r["designated"]]
    early = sum(r["pred"][0] == 6 for r in move)
    starts = sum(r["pred"][0] == 6 for r in begin)
    return dict(moves=len(move), correct_move_kind=sum(r["pred"][0] < 2 for r in move),
                early_begin=early,
                complete_moves=sum(r["exact_discrete_request"] for r in move),
                designated=len(designated), designated_early=sum(r["pred"][0] == 6 for r in designated),
                designated_chose_move=sum(r["pred"][0] < 2 for r in designated),
                starts=len(begin), chose_begin=starts,
                complete_begin=sum(r["exact_discrete_request"] for r in begin),
                release_confusion=dict(tp=starts, fn=len(begin)-starts, fp=early, tn=len(move)-early))


def summarize(predictions):
    originals = [r for r in predictions if not r["class"]]
    additions = [r for r in predictions if r["class"]]
    total = dict(assess(originals))
    new_total = dict(assess(additions))
    red = motion_summary([r for r in originals if r["arm"] == 1])
    color_phase = {color: {phase: [sum(r["exact_discrete_request"] for r in originals
                                  if r["arm"] == arm and r["phase"] == phase),
                                sum(r["arm"] == arm and r["phase"] == phase for r in originals)]
                   for phase in ("move", "begin", "p100", "p200", "cleared")}
                   for arm, color in enumerate(("blue", "red", "green"))}
    families = sorted({r["class"] for r in additions})
    new = {c: motion_summary([r for r in additions if r["class"] == c]) for c in families}
    sources = sorted({r["source"] for r in additions})
    episodes = {s: motion_summary([r for r in additions if r["source"] == s]) for s in sources}
    for family in families:
        source_set = {r["source"] for r in additions if r["class"] == family}
        new[family].update(trajectories=len(source_set),
            trajectories_no_early=sum(episodes[s]["early_begin"] == 0 for s in source_set),
            trajectories_with_complete_start=sum(episodes[s]["complete_begin"] == 1 for s in source_set),
            trajectories_no_early_and_complete_start=sum(
                episodes[s]["early_begin"] == 0 and episodes[s]["complete_begin"] == 1 for s in source_set))
    return dict(original=total, red=red, original_color_phase=color_phase, new_all=new_total,
                new_by_class=new, new_by_source=episodes)


def verify_reference(originals, reference, flags_only=False):
    if not flags_only:
        assert len(originals) == len(reference)
    max_error = 0.
    equal_predictions = 0
    for r in originals:
        old = reference[r["source"], r["event"]]
        if flags_only and r["pred"][0] != old["pred"][0]:
            assert r["gate"]
            continue
        assert r["pred"] == old["pred"]
        for col in ("member_scores", "support_scores"):
            observed, expected = np.array(r[col]), np.array(old[col])
            np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=1e-5)
            max_error = max(max_error, float(np.abs(observed - expected).max()))
        equal_predictions += 1
    return dict(equal_actions_and_heads=equal_predictions, max_head_logit_error=max_error)


def gates(metrics, baseline):
    total, red, new = metrics["original"], metrics["red"], metrics["new_by_class"]
    blue_keys = ("complete_move", "begin_exact", "pair_correct", "p100_exact", "p200_exact",
                 "two_continues", "false_continue_cleared", "early")
    return dict(red_begin=red["complete_begin"] >= 6 and red["starts"] == 7,
                red_move=red["moves"] == 21 and red["early_begin"] == 0 and red["complete_moves"] >= 19,
                new_designated_no_early=len(new) == 2 and all(
                    v["designated"] == 7 and v["designated_early"] == 0 for v in new.values()),
                blue=all(total[k] == baseline["original"][k] for k in blue_keys),
                green=metrics["original_color_phase"]["green"] == baseline["original_color_phase"]["green"],
                support=total["support_exact"] == 287, members=total["member_exact"] >= 273,
                move_omission=total["move_omission"] == 0, legal=total["syntax_invalid"] == 0)


def training_ids(rows, layout):
    return [i for i, r in enumerate(rows) if r["seed"] != layout and r["arm"] == 1
            and r["phase"] in ("move", "begin") and eligible(r["public"], r["prev_pending"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("group1", "group2"))
    parser.add_argument("mode", choices=("oof", "refit"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    layouts = read(HERE / "protocol.json")["training_layouts"]
    readout = read(ROOT / "panda-continue-R31/readout.json")
    rows, xyz, inputs = load_inputs(layouts)
    params = {"weights": np.asarray(readout["weights"]), "bias": readout["bias"]}
    output = HERE / "weights" / args.group
    output.mkdir(parents=True, exist_ok=True)
    oof_path = HERE / f"{args.group}-results.json"
    if args.mode == "refit":
        completed = read(oof_path)
        assert completed["inputs"] == inputs and len(completed["folds"]) == 7
        tr = training_ids(rows, "all")
        path = output / "all.pt"
        assert not path.exists()
        model, audit = fit(args.group, [rows[i] for i in tr], xyz[tr], params)
        torch.save({"state": model.state_dict(), "group": args.group, "fit": audit}, path)
        check = load_model(path)
        np.testing.assert_array_equal(predict_delta(model, xyz), predict_delta(check, xyz))
        save(HERE / f"{args.group}-refit.json", dict(sha256=sha(path), fit=audit))
        print("refit", args.group, sha(path), flush=True)
        return
    assert not oof_path.exists()
    reference = {(r["source"], r["event"]):r for r in read(OLD / "combined-oof.json")}
    fitted, zeros, folds = [], [], {}
    for seed in layouts:
        tr = training_ids(rows, seed)
        test = [i for i, r in enumerate(rows) if r["seed"] == seed]
        assert not set(tr).intersection(test)
        test_rows = [rows[i] for i in test]
        downstream = frozen_heads(seed)
        zero = infer(test_rows, np.zeros(len(test)), downstream, params)
        zeros.extend(zero)
        model, audit = fit(args.group, [rows[i] for i in tr], xyz[tr], params)
        path = output / f"{seed}.pt"
        torch.save({"state": model.state_dict(), "group": args.group, "fit": audit}, path)
        runtime = load_model(path)
        single = np.asarray([predict_delta(runtime, xyz[i:i+1])[0]
                             if eligible(rows[i]["public"], rows[i]["prev_pending"]) else 0. for i in test])
        predicted = infer(test_rows, single, downstream, params)
        for r, z in zip(predicted, zero):
            if not r["gate"]:
                assert r == z
            if r["pred"][0] == z["pred"][0]:
                assert all(r[k] == z[k] for k in ("pred", "member_scores", "support_scores"))
        fitted.extend(predicted)
        folds[str(seed)] = dict(fit=audit, weight_sha256=sha(path), metrics=summarize(predicted))
        print(args.group, seed, folds[str(seed)]["metrics"]["red"], flush=True)
    baseline = summarize(zeros)
    metrics = summarize(fitted)
    check = verify_reference([r for r in zeros if not r["class"]], reference)
    same = verify_reference([r for r in fitted if not r["class"]], reference, flags_only=True)
    gate = gates(metrics, baseline)
    save(HERE / f"{args.group}-oof.json", fitted)
    save(oof_path, dict(group=args.group, metrics=metrics, baseline=baseline, gates=gate,
         passed=all(gate.values()), zero_reference=check, same_action_reference=same,
         non_red_identical=sum(not r["gate"] for r in fitted), folds=folds, inputs=inputs))
    print(args.group, metrics["red"], metrics["new_by_class"], gate, flush=True)


if __name__ == "__main__":
    main()
