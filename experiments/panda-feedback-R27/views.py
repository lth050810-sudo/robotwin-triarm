"""Enumerate camera subsets and temporal slices, with recipient receipts and state fixed."""

from itertools import combinations

import torch

from probe import R26, compact, heads, prior, read, save


@torch.inference_mode()
def main():
    model = prior.load_checkpoint(R26 / "trained.pt", "cuda")[0].eval()
    views = list(model.encoder.rgb_keys)
    assert len(views) == 4
    cases = read(R26 / "admission.json")["admitted"]
    windows = read(R26.parent / "panda-feedback-R27/windows.json")
    selection = {}
    for target, family, stage in [("2201-e37", "high", "high"), ("2202-e38", "reject", "release")]:
        for name, case in cases.items():
            if case["family"] == family:
                donor = f"{name}-{stage}"
                selection[target, donor] = True
                selection[donor, target] = True
    inputs = {}
    for name in {item for pair in selection for item in pair}:
        w = windows[name]
        path = R26.parent / w["path"]
        inputs[name] = heads.encode(path, heads.rows(path), w["event"])[:2]
    results = {}
    for target, donor in selection:
        z, h = inputs[target]
        other, _ = inputs[donor]
        checks = {}
        for label, times in [("all", slice(None)), ("past", slice(0, 2)), ("current", 2)]:
            for size in range(5):
                for subset in combinations(range(4), size):
                    test = z.clone()
                    for i in subset:
                        cols = slice(i * 512, (i + 1) * 512)
                        test[times, cols] = other[times, cols]
                    s = compact(prior.logits(model, test, h))
                    if not subset:
                        assert s == windows[target]["original"]
                    checks[label + "/" + ("+".join(views[i] for i in subset) or "original")] = s
        results[target + "__" + donor] = checks
    save("views.json", results)
    print(views, len(results), "pairs", len(checks), "checks/pair")


if __name__ == "__main__":
    main()
