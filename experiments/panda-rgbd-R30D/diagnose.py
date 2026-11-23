"""Align the first changed action and audit the first accepted release and its continuation."""
from score import J,B,read,paired,cut
import json
import numpy as np

def main():
    scores=read(J/"results.json")
    out={}
    for case,i in [("2026112201",37),("2026112202",38)]:
        a,b=[J/f"{v}-{case}" for v in ("R26","R30")]
        ra,rb=[p/"retest" for p in (a,b)]
        logs=[paired.rows(p) for p in (ra,rb)]
        s=scores[case]
        step=logs[0][i]["observation_step"]
        src=[s[v]["decisions"][i-cut] for v in ("R26","R30")]
        public=paired.public_key(ra,i)==paired.public_key(rb,i)
        h1,h2=[paired.state_key(p,step) for p in (ra,rb)]
        grid=all(np.array_equal(np.load(a/"grids"/f"{t}.npy"),np.load(b/"grids"/f"{t}.npy")) for t in range(i-2,i+1))
        same=public and grid and h1==h2 and step==logs[1][i]["observation_step"]
        assert same and h1 and np.array_equal(src[0]["member_scores"],src[1]["member_scores"])
        assert np.array_equal(src[0]["action_scores"],src[1]["base_scores"])
        out[case]=dict(event=i,same_public_geometry_and_grid=same,physical_hash=h1,clean_base_logits_equal=True,
                       member_logits_equal=True)
        if s["R30"]["first_accepted"] is not None:
            ev=s["R30"]["first_accepted"]
            r=logs[1][ev]
            m=paired.blue(rb,r["observation_step"],logs[1][-1]["end_step"])
            out[case].update(accepted_pending=r["feedback"]["policy_contact"]["pending"],first_release_stability=m)
    (J/"diagnosis.json").write_text(json.dumps(out,indent=2))
if __name__=="__main__":main()
