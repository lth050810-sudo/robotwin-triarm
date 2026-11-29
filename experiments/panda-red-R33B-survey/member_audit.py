"""Score the frozen member MLP on public inputs. No optimisation or simulator."""
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TF = ROOT/"panda-public-R33A-TF"
sys.path.insert(0,str(TF))
from ablation import load_data
from heads import network
from public_features import feature


def read(path):
    return json.loads(path.read_text())


def main():
    rows, predicted, _ = load_data()
    trained = predicted.clone()
    trained[:, :8] = torch.nn.functional.one_hot(torch.tensor([r["kind"] for r in rows]),8).float()
    net = network(27,8)
    net.load_state_dict(torch.load(TF/"weights/combined/all.pt",weights_only=True,map_location="cpu")["member"])
    net.eval()
    run = TF/"combined-2026112202"
    log = [json.loads(s) for s in (run/"heads.jsonl").read_text().splitlines()]
    audit = {}
    with torch.inference_mode():
        for i in (51,52,53,54,63,74,75,76,77):
            env=read(run/"grids"/f"{i}.public.json")
            prev=read(run/"retest/decisions"/f"decision-{i-1:06}.json")
            kind=log[i]["selected_kind"]
            x=torch.tensor(feature(kind,env["contact"],env["feedback"]))
            def summarize(x):
                m=net(x[None])[0]
                return dict(winner=int(m.argmax()),all=float(m[7]),red_green=float(m[6]),
                            margin=float(m[7]-m[6]))
            score=summarize(x)
            assert abs(score["margin"]-(log[i]["r33_member"][7]-log[i]["r33_member"][6]))<1e-4
            entry=dict(kind=kind,contact=env["contact"],feedback=env["feedback"],
                       prior_reason=prev["feedback"]["reason"],features=x.tolist(),scores=score)
            if i in (52,53,75,76):
                alt=x.clone();alt[:8]=0;alt[0]=1
                entry["only_change_to_move_qpos"]=summarize(alt)
                for name,tensor in [("training_teacher_action",trained),("evaluation_r31_action",predicted)]:
                    same=(tensor==x).all(1)
                    same_state=(tensor[:,:20]==x[:20]).all(1)
                    entry[name]=dict(exact=int(same.sum()),same_action_held_pending=int(same_state.sum()),
                                     members=dict(Counter(rows[n]["member"] for n in torch.where(same_state)[0].tolist())))
            audit[i]=entry
    (HERE/"member.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
