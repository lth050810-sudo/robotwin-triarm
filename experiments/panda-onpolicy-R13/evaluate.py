"""Independent native rollouts with a common issued R8 prefix on new layouts."""
import hashlib
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path
from protocol import A,B,J,read,sha

stage, variant, case, slot = sys.argv[1:5]
assert variant in ("R10","R13")
protocol=read(J/"protocol.json")
assert sha(J/"layouts.json")==protocol["layout_sha256"]
seed=int(case)
assert seed in [x["episode_seed"] for x in read(J/"layouts.json")["cases"]]
cut=protocol["first_autonomous_index"]
archive=B/protocol["prefix"]/"retest"
out=J/f"{variant}-{case}"
sock=Path(f"/tmp/panda-r13-{variant}-{case}.sock")
src=A/"src"
sys.path[:0]=[str(src),str(src/"tests"),str(A/"tools"),str(A/"upstream")]
if stage=="run":
    out.mkdir()
    assert not sock.exists()
    with (out/"sim.log").open("x") as simlog,(out/"server.log").open("x") as serverlog:
        def start(python,part,gpu,log):
            return subprocess.Popen([str(python),"-u","-B",__file__,part,variant,case,slot],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
        server=start(B/"panda-dp-20261116-SayUOp/venv/bin/python","serve",int(slot)+4,serverlog)
        try:
            for _ in range(600):
                if sock.exists():break
                if server.poll() is not None:raise RuntimeError("inference startup failed")
                time.sleep(.25)
            assert sock.exists()
            start("/root/robotwin-runtime-20261024/venv/bin/python","sim",slot,simlog).wait()
            assert (out/"retest/result.json").is_file()
        finally:
            server.terminate();server.wait();sock.unlink(missing_ok=True)
elif stage=="serve":
    import json
    import numpy as np
    from policy.robofactory_dp_panda import serve
    load=serve.load_checkpoint
    def wrapped(path,device):
        model,meta=load(path,device)
        original=model.predict_request
        index=0
        def predict(obs,generator,**kwargs):
            nonlocal index
            if index==cut:
                digest=lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                history=inspect.getclosurevars(model.decision_selector).nonlocals["history"].vector()
                gate=dict(index=index,inputs={k:digest(v) for k,v in obs.items()},
                          history=history.tolist(),rng=digest(generator.get_state()))
                path=B/"panda-blue-correction-R10/trained.pt" if variant=="R10" else J/"trained.pt"
                other,_=load(path,device)
                assert other.config==model.config
                model.load_state_dict(other.state_dict(),strict=True)
                assert digest(generator.get_state())==gate["rng"]
                (out/"gate.json").write_text(json.dumps(gate))
            prediction=original(obs,generator,**kwargs)
            if index<cut:
                # History must describe the R8 request actually sent to physics.
                p=read(archive/f"prediction-{index:06}.json")["prediction"]
                prediction={k:np.asarray(v) if isinstance(v,list) else v for k,v in p.items()}
            index+=1
            return prediction
        model.predict_request=predict
        return model,meta
    serve.load_checkpoint=wrapped
    sys.argv=["serve","--checkpoint",str(A/"qpos.pt"),"--socket",str(sock),"--seed","42",
              "--selector",str(B/"panda-immediate-R8/history.npz"),"--audit-dir",str(out)]
    serve.main()
elif stage=="sim":
    os.chdir(src)
    runner=src/"scripts/run_panda_dp.py"
    source=runner.read_text()
    # The two target-only fixtures use public development-import configuration.
    layout=dict(mode="development_manifest",max_offset_m=.01,manifest=str(J/"layouts.json"),
                manifest_sha256=protocol["layout_sha256"])
    source=source.replace("    config.update(seed=","    config['stack_layout_v1']=layout\n    config.update(seed=")
    anchor="                payload=decode_payload(prediction,obs,observed_holding=args.observed_holding)"
    assert source.count(anchor)==1
    source=source.replace(anchor,"                if index<cut:\n                    payload=read(archive/'decisions'/f'decision-{index:06}.json')['payload']\n                else:\n    "+anchor)
    sys.argv=[str(runner),"--mode","model","--seed",case,"--include-time","--rotation-representation",
              "matrix6d","--copy-lag-feedback","--opening-targets","--socket",str(sock),"--output",str(out/"retest")]
    exec(compile(source,str(runner),"exec"),dict(__file__=str(runner),__name__="__main__",
         layout=layout,cut=cut,read=read,archive=archive))
