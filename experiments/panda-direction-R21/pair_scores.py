"""After sealing the checkpoint, compare the production heads on each real adjacent pair."""
import sys
import torch
from common import B, J, read, save, sha

sys.path.insert(0, str(B / "panda-release-diagnosis-R18"))
import diagnose as prior


@torch.inference_mode()
def main():
    sources = {"R17": B / "panda-paired-R17", "R19": B / "panda-teacher-release-R19", "R21": J}
    nets = {}
    for version, directory in sources.items():
        assert sha(directory / "trained.pt") == read(directory / "training.json")["weights"]
        nets[version] = prior.load_checkpoint(directory / "trained.pt", "cuda")[0].eval()
    data = {}
    for name, admission in read(J / "admission.json")["admitted"].items():
        folder = J / name / "retest"
        rows = prior.heads.rows(folder)
        cut = admission["event"]
        data[name] = {}
        for event in (cut - 1, cut):
            z, h, _ = prior.heads.encode(folder, rows, event)
            record = {}
            for version, net in nets.items():
                s = prior.logits(net, z, h)
                move = s["kind"] == 0 and s["members"] == [True] * 3
                release = (s["kind"] == 6 and s["members"] == s["support"] == [True, False, False] and s["ticks"] == 100)
                record[version] = {"correct": move if event < cut else release,
                                   "kind": s["kind"], "members": s["members"], "support": s["support"],
                                   "ticks": s["ticks"], "release_minus_move": s["release_minus_move"],
                                   "three_minus_one": s["three_minus_one"]}
            data[name]["move" if event < cut else "release"] = record
    save(J / "pair-scores.json", data)


if __name__ == "__main__":
    main()

