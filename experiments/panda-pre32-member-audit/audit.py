"""Read frozen checkpoints and public sensor grids. No fitting or simulation."""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

J = Path(__file__).resolve().parent
B = J.parent
C = B / "panda-rgbd-R30BC"
D = B / "panda-rgbd-R30D"
P = B / "panda-r30-pre31-audit"
R31 = B / "panda-continue-R31"
sys.path.insert(0, str(C))
import study


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bits(x):
    return sum((1 << i) for i, present in enumerate(x) if present)


@torch.inference_mode()
def score():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reference = read(P / "xyz.json")
    out = {}
    for t in (37, 39, 40):
        ref = reference["tests"][f"2026112201:{t}"]
        files = [D / "R30-2026112201/grids" / f"{i}.npy" for i in range(t-2, t+1)]
        assert [sha(p) for p in files] == ref["grid_sha256"]
        x = torch.from_numpy(np.stack([np.load(p, allow_pickle=False) for p in files])[None]).cuda()
        folds = []
        r31_folds = []
        r31_files = [R31 / "R31-2026112201/grids" / p.name for p in files]
        r31_x = None
        if all(p.exists() for p in r31_files):
            r31_x = torch.from_numpy(np.stack([np.load(p, allow_pickle=False) for p in r31_files])[None]).cuda()
        for r in ref["folds"]:
            p = P / "reconstructed-folds" / f"omit-{r['omitted_seed']}.pt"
            net = study.Pure().cuda()
            state = torch.load(p, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.eval()
            scores = net(x)
            k, m = study.predictions(scores)[0].tolist()
            kinds, members = scores[0,:8].tolist(), scores[0,8:].tolist()
            assert kinds == r["kind_logits"] and members == r["member_logits"]
            assert (k, m) == (r["kind"], r["members"])
            if r31_x is not None:
                other_scores = net(r31_x)
                other_k, other_m = study.predictions(other_scores)[0].tolist()
                r31_folds.append(dict(held_out=r["omitted_seed"], kind=other_k, native_member=other_m,
                                       fixed_move_member=int(other_scores[0,8:].argmax().item()),
                                       logits=other_scores[0].tolist()))
            folds.append(dict(held_out=r["omitted_seed"], weights_sha256=sha(p),
                              kind=k, native_member=m, fixed_move_member=int(np.argmax(members)),
                              arm0_minus_all=members[1]-members[7],
                              begin_minus_best_move=kinds[6]-max(kinds[:2]),
                              kind_logits=kinds, member_logits=members))
        match = []
        for p in files:
            other = R31 / "R31-2026112201/grids" / p.name
            match.append(sha(other)==sha(p) if other.exists() else None)
        out[t] = dict(folds=folds, hashes=ref["grid_sha256"], r31_grid_match=match,
                      r31_folds=r31_folds, r31_hashes=[sha(p) if p.exists() else None for p in r31_files])
    return out


def count_labels():
    paths = [B / "panda-teacher20-20261117-9qr3up_n/data20/manifest.json"] + [
        B / name / "dataset.json" for name in (
            "panda-blue-correction-R10", "panda-onpolicy-R13", "panda-arrival-R15",
            "panda-teacher-release-R19", "panda-direction-R21", "panda-takeover-R26")]
    stats, sequences = {}, {}
    for group, path in enumerate(paths):
        counts = Counter()
        n = 0
        for ep in read(path)["episodes"]:
            if ep["split"] != "train":
                continue
            sequence = []
            for i, row in enumerate(ep["records"]):
                if not row["positive_label"]:
                    continue
                label = row["label"]
                k, m, s = label["kind"], bits(label["members"]), bits(label["support"])
                counts[f"{k}/{m}/{s}"] += 1
                n += 1
                if k in (6,7):
                    sequence.append([i,k,m,s])
            if group == 0:
                sequences[ep["id"]] = sequence
        stats[str(path.relative_to(B))] = dict(sha256=sha(path), n=n, kind_member_support=counts)
    actual = [v["n"] for v in stats.values()]
    train = read(B / "panda-takeover-R26/training.json")
    assert actual[:6] == train["replay_sizes"]
    assert actual[6] == len(train["teacher_index"])
    return dict(sources=stats, full_teacher_release_sequences=sequences)


def check_e64():
    directory = R31 / "R31-2026112202"
    head = json.loads((directory / "heads.jsonl").read_text().splitlines()[64])
    assert head["index"] == 64
    candidate = B / "panda-history-20261120-R2/candidate/src/envs/task_support/stack_blocks_triarm/policy_protocol.py"
    spec = importlib.util.spec_from_file_location("audited_protocol", candidate)
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    prediction = read(directory / "retest/prediction-000064.json")
    logged = prediction["prediction"]
    base = dict(protocol=protocol.PROTOCOL, embodiment=protocol.EMBODIMENT,
                arm_joint_dims=protocol.JOINT_DIMS, episode_generation=1, sequence=64,
                kind="contact", duration_steps=head["duration"])
    selected = [i for i, flag in enumerate(head["selected_members"]) if flag]
    support = [i for i,v in enumerate(head["support_logits"]) if v > 0]
    assert selected == [1,2] and support == [1] and head["selected_kind"] == 6
    assert logged["kind"] == 6 and bits(logged["members"]) == 6 and bits(logged["support"]) == 2
    results = {}
    for label, arms, supports in [("predicted",selected,support), ("add_green_support",selected,[1,2]),
                                  ("only_red",[1],[1]), ("only_green",[2],[2])]:
        rows = [dict(arm=f"arm_{i}", object=f"block_{i}", op="begin_release") for i in arms]
        for i,row in zip(arms,rows):
            if i in supports:
                row["support"] = f"block_{i-1}"
        try:
            protocol.parse_packet(dict(base,requests=rows),generation=1,sequence=64)
            outcome = "parse_ok"
        except ValueError as exc:
            outcome = str(exc)
        results[label] = dict(requests=rows, outcome=outcome)
    last = json.loads((directory/"retest/progress.jsonl").read_text().splitlines()[-1])
    assert last["index"] == 63 and last["sim_step"] == prediction["observation_step"]
    public = last["feedback"]["policy_contact"]
    return dict(head={k:v for k,v in head.items() if k!="history"}, parse_checks=results,
                pre_action=dict(step=last["sim_step"], states=public["states"], pending=public["pending"]),
                logged_error=read(directory / "retest/result.json")["error"],
                prediction_sha256=sha(directory / "retest/prediction-000064.json"), protocol_sha256=sha(candidate))


if __name__ == "__main__":
    result = dict(xyz=score(), coverage=count_labels(), e64=check_e64())
    (J/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
