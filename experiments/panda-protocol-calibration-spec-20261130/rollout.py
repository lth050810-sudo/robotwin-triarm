"""Native R26/R30 paired rollout. A three-frame sensor sidecar feeds only a learned action-logit residual."""
import hashlib,inspect,json,os,subprocess,sys,time
from pathlib import Path

J=Path(__file__).resolve().parent
B=Path("/mnt/yy2607004_hs/robotwin-triarm")
C=B/"panda-rgbd-R30BC"
A=B/"panda-history-20261120-R2/candidate"
R=B/"panda-onpolicy-R13"
src=J/"runtime-src"
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stage,version,case,slot=sys.argv[1:]
assert version in ("R26","R33A","R33B") and int(case) in range(2026112201,2026112205)
protocol=read(R/"protocol.json")
assert sha(R/"layouts.json")==protocol["layout_sha256"]
assert int(case) in [c["episode_seed"] for c in read(R/"layouts.json")["cases"]]
cut=protocol["first_autonomous_index"]
archive=B/protocol["prefix"]/"retest"
out=B/J.name/"runs"/f"{version}-{case}"
sock=Path(f"/tmp/calibration-spec-5dmb19b1-{version}-{case}.sock")
sys.path[:0]=list(map(str,[src,src/"tests",A/"tools",A/"upstream",C]))

if stage=="run":
    assert not sock.exists()
    out.mkdir()
    (out/"grids").mkdir()
    def start(part,exe,device,log):
        return subprocess.Popen([str(exe),"-Bu",__file__,part,version,case,slot],
                      env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device)),stdout=log,stderr=subprocess.STDOUT)
    with (out/"server.log").open("x") as sl,(out/"sim.log").open("x") as fl:
        server=start("serve",B/"panda-dp-20261116-SayUOp/venv/bin/python",(int(slot)+4)%8,sl)
        try:
            for _ in range(600):
                if sock.exists():break
                if server.poll() is not None:raise RuntimeError("server startup error")
                time.sleep(.25)
            assert sock.exists()
            start("sim","/root/robotwin-runtime-20261024/venv/bin/python",slot,fl).wait()
            assert (out/"retest/result.json").is_file(),"missing terminal evidence"
        finally:
            server.terminate();server.wait();sock.unlink(missing_ok=True)

elif stage=="serve":
    import torch
    import numpy as np
    import study
    sys.path.insert(0,str(B/"panda-public-R33A-TF"))
    from adapter import Deployed
    sys.path.insert(0,str(B/"panda-continue-R31"))
    from readout import apply
    params=read(B/"panda-continue-R31/readout.json")
    assert sha(B/"panda-public-R33A-TF/weights/combined/all.pt")==read(B/"panda-public-R33A-TF/deployment.json")["combined_sha256"]
    deployed=Deployed() if version!="R26" else None
    red_model=None
    if version=="R33B":
        sys.path.insert(0,str(B/"panda-red-R33B"))
        from fit_model import load_model, predict_delta
        red_model=load_model(B/"panda-red-R33B/weights/group2/all.pt").requires_grad_(False)
    from policy.robofactory_dp_panda import serve
    load=serve.load_checkpoint
    def wrapped(path,device):
        model,meta=load(path,device)
        original=model.predict_request
        index=0
        residual=None
        if version!="R26":
            assert sha(B/"panda-rgbd-R30D/fusion.pt")==read(B/"panda-rgbd-R30D/deployment.json")["sha256"]
            residual=study.Residual().eval()
            residual.load_state_dict(torch.load(B/"panda-rgbd-R30D/fusion.pt",map_location="cpu",weights_only=True))
        def predict(obs,generator,**kw):
            nonlocal index
            assert not obs["low"][..., -3].count_nonzero().item() and not obs["copy_lag_feedback"][...,-1].count_nonzero().item()
            if index==cut:
                digest=lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                selector=model.decision_selector
                h=inspect.getclosurevars(selector).nonlocals["history"].vector()
                gate=dict(index=index,inputs={k:digest(v) for k,v in obs.items()},history=h.tolist(),rng=digest(generator.get_state()))
                (out/"gate.json").write_text(json.dumps(gate))
                r26=B/"panda-takeover-R26/trained.pt"
                assert sha(r26)==read(B/"panda-takeover-R26/training.json")["weights"]
                other,_=load(r26,device)
                assert model.config==other.config
                frozen_path=R/"trained.pt"
                assert sha(frozen_path)=="c9dae831393b08c2beb2818da353e5f395f4d99f7a19204b67329560242297fa"
                frozen,_=load(frozen_path,device)
                native=model.diffusion_condition
                model.load_state_dict(other.state_dict(),strict=True)
                model.diffusion_condition=lambda ctx,_kind:native(ctx,frozen.heads(ctx)[0])
                del other
                def choose(ctx,k):
                    base=selector(ctx,k)
                    scores=base.copy()
                    delta=np.zeros(3,np.float32)
                    if residual is not None:
                        seq=torch.from_numpy(np.stack([np.load(out/"grids"/f"{i}.npy",allow_pickle=False) for i in range(index-2,index+1)]))
                        with torch.inference_mode():delta=residual.out(residual.encoder(seq[None]))[0].numpy()
                        scores[study.COL]+=delta
                    if red_model is not None:
                        current=read(out/"grids"/f"{index}.public.json")["contact"]
                        previous=read(out/"grids"/f"{index-1}.public.json")["contact"]
                        # Exactly the frozen R33B archive_score.py applicability,
                        # not a new correction or action-selection rule.
                        active=([current["states"][f"arm_{j}"] for j in range(3)]==["FREE","HELD","HELD"]
                                and current["pending"] is None and previous["pending"] is None)
                        red_delta=float(predict_delta(red_model,seq.numpy()[None])[0]) if active else 0.
                        scores[6]+=red_delta
                        with (out/"red.jsonl").open("a") as f:
                            f.write(json.dumps(dict(event=index,active=active,delta=red_delta))+"\n")
                    with (out/"residual.jsonl").open("a") as f:
                        f.write(json.dumps(dict(event=index,base=base.tolist(),delta=delta.tolist(),scores=scores.tolist()))+"\n")
                    feature=np.load(out/"grids"/f"{index}.feedback.npy")
                    return apply(scores,feature,np.asarray(params["weights"]),params["bias"])
                if version!="R26":model.decision_selector=choose
                assert digest(generator.get_state())==gate["rng"]
            prediction=original(obs,generator,**kw)
            if index>=cut and deployed is not None: deployed.update(out,index,prediction,kw["audit"])
            if index<cut:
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
    import numpy as np
    sys.path.insert(0,str(B/"panda-rgbd-R30D"))
    from sensor import clean,capture as capture_grid
    sys.path.insert(0,str(B/"panda-continue-R31"))
    from readout import features
    def capture(cam,obs,path):
        np.save(path.with_suffix(".feedback.npy"),features(obs),allow_pickle=False)
        public = clean(obs)
        ticket = public["contact"]["pending"]
        contact = dict(states=public["contact"]["states"],pending=ticket)
        fb = public.get("previous_result") or {}
        feedback = {k:fb.get(k) for k in ("accepted","safety_abort","reason","executed_steps")}
        path.with_suffix(".public.json").write_text(json.dumps(dict(contact=contact,feedback=feedback)))
        if version!="R26":capture_grid(cam,obs,path)
    os.chdir(src)
    runner=src/"scripts/run_panda_dp.py"
    source=runner.read_text()
    def replace(a,b):
        global source
        assert source.count(a)==1
        source=source.replace(a,b)
    layout=dict(mode="development_manifest",max_offset_m=.01,manifest=str(R/"layouts.json"),manifest_sha256=protocol["layout_sha256"])
    replace("    config.update(seed=","    config['stack_layout_v1']=layout\n    config.update(seed=")
    replace("                prediction=client.predict(obs)","                if index>=cut-2:\n                    capture(task.cameras,obs,grid_dir/f'{index}.npy')\n                prediction=client.predict(clean(obs))")
    anchor="                payload=decode_payload(prediction,obs,observed_holding=args.observed_holding)"
    replace(anchor,"                if index<cut:\n                    payload=read(archive/'decisions'/f'decision-{index:06}.json')['payload']\n                else:\n    "+anchor)
    sys.argv=[str(runner),"--mode","model","--seed",case,"--include-time","--rotation-representation","matrix6d",
              "--copy-lag-feedback","--opening-targets","--socket",str(sock),"--output",str(out/"retest")]
    exec(compile(source,str(runner),"exec"),dict(__file__=str(runner),__name__="__main__",layout=layout,cut=cut,read=read,
         archive=archive,capture=capture,clean=clean,grid_dir=out/"grids"))
