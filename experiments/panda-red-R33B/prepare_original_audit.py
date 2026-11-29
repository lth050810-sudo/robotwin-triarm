"""Cross-check supplemental current and previous inputs using frozen R33A's native dataset loader."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"panda-public-R33A-TF"))
from ablation import load_data

def main():
    rows, current, previous = load_data()
    supplement = json.loads((HERE/"cache/original.json").read_text())["records"]
    assert len(rows) == len(supplement) == 287
    for r, s in zip(rows,supplement):
        assert all(r[k] == s[k] for k in r if k != "frozen_kind")
        assert int(np.argmax(s["action"])) == r["frozen_kind"]
    assert torch.equal(current,torch.tensor([s["public"] for s in supplement]))
    assert torch.equal(previous,torch.tensor([s["prev_pending"] for s in supplement]))
    check = dict(n=len(rows),current_width=current.shape[1],previous_width=previous.shape[1],
                 current_bit_exact=True,previous_bit_exact=True,accepted_targets_identical=True)
    (HERE/"prepare-original-input-audit.json").write_text(json.dumps(check,indent=2)+"\n")
    print(check)

if __name__=="__main__":
    main()
