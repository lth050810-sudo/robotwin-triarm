"""Isolated native qualification launcher. Never executes model-selected actions."""
import argparse, hashlib, inspect, json, os, random, shutil, subprocess, sys, time
from pathlib import Path

BASE=Path('/mnt/yy2607004_hs/robotwin-triarm')
NATIVE='/root/robotwin-runtime-20261024/venv/bin/python'
INFERENCE=BASE/'panda-dp-20261116-SayUOp/venv/bin/python'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['run','serve'])
    p.add_argument('--experiment',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',type=int,required=True);p.add_argument('--slot',type=int,default=0)
    p.add_argument('--development',action='store_true');p.add_argument('--vision-only',action='store_true')
    p.add_argument('--warmup',action='store_true',help='Exercise genuine model warmup also in a labelled development attempt')
    args=p.parse_args();src=args.experiment/'runtime-src';out=args.output
    sock=Path('/tmp/rgbdprefix-'+hashlib.sha256(str(out).encode()).hexdigest()[:16]+'.sock')
    source=BASE/'panda-history-20261120-R2/candidate'
    sys.path[:0]=list(map(str,[src,src/'tests',source/'tools',source/'upstream']))
    if args.stage=='serve':
        import numpy as np
        import torch
        from policy.robofactory_dp_panda import serve
        from policy.robofactory_dp_panda.codec import encode_payload
        original_load=serve.load_checkpoint
        def load(path,device):
            model,meta=original_load(path,device);original=model.predict_request;index=0
            def predict(obs,generator,**kw):
                nonlocal index
                packet=json.loads((out/'bridge'/f'{index}.json').read_text())
                if packet.get('gate'):
                    kw['audit'].update(preparation_gate_only=True,no_action_issued=True)
                    history=inspect.getclosurevars(model.decision_selector).nonlocals['history']
                    snapshot=dict(inputs={k:v.detach().cpu().clone() for k,v in obs.items()},
                                  history=history.vector(),history_rows=history.rows,
                                  generator_state=generator.get_state().cpu(),torch_rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                                  prefix_requests=index,autonomous_index=0,autonomous_budget=223,
                                  history_includes_last_completed_request=True)
                    torch.save(snapshot,out/'warmup-gate.pt')
                    digest=lambda a:hashlib.sha256(a.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                    (out/'warmup-gate.json').write_text(json.dumps(dict(prefix_requests=index,
                        inputs={k:digest(v) for k,v in obs.items()},history=history.vector().tolist(),
                        rng=digest(generator.get_state()),autonomous_budget=223),indent=2))
                    prediction=encode_payload(dict(kind='contact',duration_steps=1,
                        requests=[dict(arm='arm_0',object='block_0',op='hold')]))
                else:
                    original(obs,generator,**kw)  # Same genuine-observation warmup and RNG consumption for every candidate.
                    kw['audit'].update(actual_action_origin='RGB-D preparation',preparation_phase=packet['phase'])
                    prediction=encode_payload(packet['payload'])
                index+=1
                return prediction
            model.predict_request=predict
            return model,meta
        serve.load_checkpoint=load
        sys.argv=['serve','--checkpoint',str(source/'qpos.pt'),'--socket',str(sock),'--seed','42',
                  '--selector',str(BASE/'panda-immediate-R8/history.npz'),'--audit-dir',str(out.parent)]
        serve.main();return
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() or sock.exists():raise FileExistsError('Never overwrite an existing attempt/socket')
    capture=out.parent/'implementation';capture.mkdir()
    for file in (src/'scripts/rgbd_prefix.py',src/'scripts/rgbd_prefix_kinematics.py',src/'scripts/run_rgbd_prefix.py',Path(__file__)):
        shutil.copyfile(file,capture/file.name)
    protocol=json.loads((BASE/'panda-onpolicy-R13/protocol.json').read_text())
    layout=BASE/'panda-onpolicy-R13/layouts.json'
    assert sha(layout)==protocol['layout_sha256']
    env=dict(os.environ,PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    server=None
    with (out.parent/'server.log').open('x') as sl,(out.parent/'sim.log').open('x') as fl:
        try:
            if not args.development or args.warmup:
                argv=[str(INFERENCE),'-Bu',__file__,'serve','--experiment',str(args.experiment),'--output',str(out),'--case',str(args.case)]
                server=subprocess.Popen(argv,env=dict(env,CUDA_VISIBLE_DEVICES=str(args.slot+4)),stdout=sl,stderr=subprocess.STDOUT)
                for _ in range(600):
                    if sock.exists():break
                    if server.poll() is not None:raise RuntimeError('Warmup server startup failed')
                    time.sleep(.25)
                if not sock.exists():raise RuntimeError('Warmup server startup timeout')
            argv=[NATIVE,'-Bu',str(src/'scripts/run_rgbd_prefix.py'),'--output',str(out),'--seed',str(args.case),
                  '--layout',str(layout),'--layout-sha',protocol['layout_sha256'],'--sensor-tools',str(BASE/'panda-rgbd-R30D')]
            if args.development:argv+=['--development']
            if not args.development or args.warmup:argv+=['--socket',str(sock)]
            if args.vision_only:argv+=['--vision-only']
            result=subprocess.run(argv,env=dict(env,CUDA_VISIBLE_DEVICES=str(args.slot)),stdout=fl,stderr=subprocess.STDOUT)
            if not (out/'result.json').is_file():raise RuntimeError('Missing terminal attempt evidence')
            return result.returncode
        finally:
            if server:
                server.terminate()
                try:server.wait(timeout=30)
                except subprocess.TimeoutExpired:server.kill();server.wait()
                sock.unlink(missing_ok=True)


if __name__=='__main__':raise SystemExit(main())
