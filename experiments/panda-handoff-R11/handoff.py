"""Run the archived simulator and inference service with a decision-boundary checkpoint switch."""
from pathlib import Path
import hashlib,json,os,sys,subprocess,time

J=Path(__file__).resolve().parent;B=J.parent
R=B/'panda-immediate-R8';T=B/'panda-blue-correction-R10'
A=(B/'panda-history-20261120-R2/candidate').resolve()
mode,layout,variant=sys.argv[1:4]
cut={'0':33,'16':40}[layout];seed=0 if layout=='0' else 2026111716
ref=R/f'r2-history-{layout}';out=J/f'{layout}-{variant}'
paired=layout=='16' and os.environ.get('R11_PAIRED')=='1'
sock=Path('/tmp')/f'panda-r11-{layout}-{variant}.sock'
read=lambda p:json.loads(p.read_text())
def digest(x):return hashlib.sha256(x).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2))
sys.path[:0]=list(map(str,[A/'src',A/'src/tests',A/'tools',A/'upstream']))
if mode=='serve':
    import numpy as np
    from policy.robofactory_dp_panda import serve
    from policy.robofactory_dp_panda.request_history import History
    orig_load=serve.load_checkpoint
    orig_vector=History.vector
    recorded=[json.loads(z) for z in (ref/'heads.jsonl').read_text().splitlines()]
    index=0
    def checked_vector(self):
        h=orig_vector(self)
        if index<=cut and (not paired or index<=29):assert np.array_equal(h,recorded[index]['history'])
        return h
    History.vector=checked_vector
    def wrapped_load(path,device):
        global index
        model,meta=orig_load(path,device)
        original=model.predict_request
        def predict(obs,generator,**kw):
            global index
            if index==cut:
                # Check the selector's completed-action history before swapping weights.
                from inspect import getclosurevars
                h=getclosurevars(model.decision_selector).nonlocals['history'].vector()
                fp=lambda t:digest(t.detach().cpu().contiguous().numpy().tobytes())
                evidence=dict(event=index,rng=fp(generator.get_state()),inputs={k:fp(t) for k,t in obs.items()},history=h.tolist())
                if paired:
                    marker=out/'ready.json'
                    save(marker.with_suffix('.tmp'),evidence);marker.with_suffix('.tmp').replace(marker)
                    peer=J/('16-R8' if variant=='R10' else '16-R10')/'ready.json'
                    for _ in range(1800):
                        if peer.exists():break
                        time.sleep(.25)
                    assert read(peer)==evidence,'Paired handoff input or RNG differs'
                if variant=='R10':
                    other,_=orig_load(T/'trained.pt',device)
                    assert model.config==other.config
                    model.load_state_dict(other.state_dict(),strict=True)
                    del other
                assert evidence['rng']==fp(generator.get_state())
                save(out/'switch.json',evidence)
            res=original(obs,generator,**kw)
            if paired and index<cut:
                old=read(ref/'retest'/f'prediction-{index:06}.json')['prediction']
                res={k:np.asarray(v) if isinstance(v,list) else v for k,v in old.items()}
            # serve calls History.vector again to write its audit row after predict().
            return res
        model.predict_request=predict
        return model,meta
    # Count only at the start of each prediction; history is requested inside predict and afterwards.
    from policy.robofactory_dp_panda import transport
    reply=serve.send_reply
    def counted(*args):
        global index
        ok=reply(*args);index+=1;return ok
    serve.send_reply=counted;serve.load_checkpoint=wrapped_load
    sys.argv=['serve','--checkpoint',str(A/'qpos.pt'),'--socket',str(sock),'--seed','42','--selector',str(R/'history.npz'),'--audit-dir',str(out)]
    serve.main()
elif mode=='sim':
    os.chdir(A/'src')
    import numpy as np
    from policy.robofactory_dp_panda.transport import PolicyClient
    import run_geometry_audit
    if paired:
        from prefix_plan import install
        install(J,out,ref,cut,variant,lambda:index)
    predict=PolicyClient.predict
    index=0
    def checked(self,obs):
        global index
        if index<=cut:
            tag=f'decision-{index:06}'
            d=ref/'retest/decisions'
            old=read(d/(tag+'-request.json'))['observation']
            for k in old if not paired or index<=29 else ():
                assert json.dumps(obs[k],sort_keys=True,default=lambda x:x.tolist())==json.dumps(old[k],sort_keys=True),(index,k)
            with np.load(d/(tag+'.npz')) as arr:
                for k in arr.files:
                    live=obs[k] if k in obs else obs['images'][k]
                    if not paired or index<=29:assert np.array_equal(arr[k],live),(index,k)
            if index:
                name=f'decision-{index-1:06}.json'
                x,y=[read(folder/name) for folder in (d,out/'retest/decisions')]
                for k in (('payload','returned_accepted') if paired else ('payload','observation_step','end_step','returned_accepted')):
                    assert x[k]==y[k],(index,k)
        if index==cut:save(out/'input-gate.json',dict(event=index,step=obs['sim_step'],checked_observations=index+1,checked_executions=index))
        index+=1
        return predict(self,obs)
    PolicyClient.predict=checked
    sys.argv=['geometry','--source',str(A/'src'),'--audit-output',str(out/'geometry.json'),'--mode','model','--copy-lag-feedback','--opening-targets','--seed',str(seed),'--include-time','--rotation-representation','matrix6d','--socket',str(sock),'--output',str(out/'retest')]
    run_geometry_audit.main()
elif mode=='run':
    slot=int(sys.argv[4]);out.mkdir()
    assert not sock.exists()
    def command(exe,stage,gpu,log):
        return subprocess.Popen([str(exe),'-u','-B',__file__,stage,layout,variant],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
    with (out/'server.log').open('x') as s,(out/'retest.log').open('x') as f:
        server=command(B/'panda-dp-20261116-SayUOp/venv/bin/python','serve',slot+4,s)
        try:
            for _ in range(600):
                if sock.exists():break
                if server.poll() is not None:raise RuntimeError('server failed')
                time.sleep(.25)
            assert sock.exists()
            command('/root/robotwin-runtime-20261024/venv/bin/python','sim',slot,f).wait()
            res=read(out/'retest/result.json')
            assert (out/'switch.json').exists() and (out/'input-gate.json').exists(),res['error']
        finally:
            server.terminate();server.wait();sock.unlink(missing_ok=True)
