"""Derive the runner from the frozen R33A rollout; fail if an insertion point changes."""
from pathlib import Path
J=Path(__file__).resolve().parent
base=J.parent/"panda-public-R33A-TF"
s=(base/"rollout.py").read_text()
def sub(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
sub('panda-r33a-tf-{version}', 'panda-r33b2-final-{version}')
sub('    from adapter import Deployed','    sys.path.insert(0,str(B/"panda-public-R33A-TF"))\n    from adapter import Deployed\n    from red import RedSelector\n    red_selector=RedSelector()')
sub('sha(J/"weights/combined/all.pt")==read(J/"deployment.json")','sha(B/"panda-public-R33A-TF/weights/combined/all.pt")==read(B/"panda-public-R33A-TF/deployment.json")')
sub('                    with (out/"residual.jsonl")','                    red_info=red_selector.adjust(out/"grids",index,seq,scores)\n                    with (out/"red.jsonl").open("a") as f:\n                        f.write(json.dumps(dict(event=index,**red_info))+"\\n")\n                    with (out/"residual.jsonl")')
sub('        capture_grid(cam,obs,path)','        np.save(path.with_suffix(".joints.npy"),np.r_[obs["sim_time"],obs["sim_step"],np.asarray(obs["state"]).reshape(3,8)[1,:7],np.asarray(obs["control_target"]).reshape(3,8)[1,:7]],allow_pickle=False)\n        capture_grid(cam,obs,path)')
(J/"rollout.py").write_text(s)
score=(base/"score_loop.py").read_text().replace("from adapter import", 'sys.path.insert(0,str(ROOT/"panda-public-R33A-TF"))\nfrom adapter import')
(J/"score_loop.py").write_text(score)
