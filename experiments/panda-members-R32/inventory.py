"""Enumerate accepted supervision and source windows before any replay."""
import json
from pathlib import Path
J=Path(__file__).resolve().parent
B=J.parent
def read(p):
    return json.loads(p.read_text())
def save(p,value):
    p.write_text(json.dumps(value,indent=2)+"\n")
def main():
    pairs=read(B/"panda-adjacent-R28/pairs.json")["admitted"]
    meta=read(B/"panda-rgbd-R30BC/dataset.json")
    catalog=[]
    def add(name,seed,folder,arms):
        d=B/folder/"decisions"
        rows=[read(p) for p in sorted(d.glob("decision-??????.json"))]
        goals={}
        for arm in arms:
            def relevant(i,op):
                a=rows[i]["payload"].get("requests",[])
                return rows[i]["returned_accepted"] and len(a)==1 and a[0]["op"]==op and a[0]["arm"]==f"arm_{arm}"
            starts=[i for i in range(len(rows)) if relevant(i,"begin_release")]
            assert len(starts)==1
            b=starts[0]
            for n,phase in enumerate(["begin","p100","p200","cleared"]):
                i=b+n
                assert i<len(rows) and rows[i]["returned_accepted"]
                if n in (1,2):
                    assert relevant(i,"continue_release")
                if n==3:
                    assert rows[i]["payload"]["kind"]=="move"
                goals[i]=[arm,phase]
            moves=[i for i in range(b) if rows[i]["returned_accepted"] and rows[i]["payload"]["kind"]=="move" and
                   f"arm_{arm}" in [h["arm"] for h in rows[i]["payload"]["holding"]]]
            for i in moves[-(1 if name.startswith("blue") else 3):]:
                goals.setdefault(i,[arm,"move"])
        layout=read(d/"session.json")["layout"]
        assert layout["layout_seed"]==seed
        catalog.append(dict(name=name,seed=seed,layout=layout["layout_id"],folder=folder,goals=goals))
    for i,p in enumerate(pairs):
        add(f"blue-{i:02}",meta[i]["seed"],p["folder"],[0])
    for seed in sorted(set(p["seed"] for p in meta)):
        root="panda-teacher20-20261117-9qr3up_n/runs"
        eps=read(B/"panda-teacher20-20261117-9qr3up_n/data20/manifest.json")["episodes"]
        if seed==0:
            folder="panda-teacher-20261116-ekwkkru_-data-v3/teacher-v3-0"
        else:
            ep,=[e for e in eps if e["id"].startswith(f"teacher-{seed}-")]
            folder=f"{root}/{ep['id']}"
        add(f"full-{seed}",seed,folder,[0,1,2])
    save(J/"inventory.json",catalog)
if __name__=="__main__":
    main()
