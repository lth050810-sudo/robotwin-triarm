"""Repository-local, read-only component timing with original query deadlines."""
from pathlib import Path
import json,os,runpy,sys,time

ROOT=Path(__file__).resolve().parents[1]


def install_instrumentation(stats,slow):
    import envs.robot.triarm_execution as execution
    from envs.task_support.stack_blocks_triarm.factory_contact import FactoryController
    from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController
    from envs.task_support.stack_blocks_triarm import cube_candidate
    originals=[];current=[None]
    defaults=execution.ExecutionGuard.__init__.__kwdefaults__
    old_defaults=defaults.copy()

    def wrap(owner,name,label):
        original=getattr(owner,name);originals.append((owner,name,original))
        def measured(*args,**kwargs):
            parent=current[0]
            if label in ('current','preflight'):current[0]={'kind':label,'components':{}}
            wall=time.monotonic();cpu=time.thread_time()
            try:return original(*args,**kwargs)
            finally:
                w=time.monotonic()-wall;c=time.thread_time()-cpu
                s=stats.setdefault(label,dict(calls=0,wall_s=0.,thread_s=0.,max_wall_s=0.,max_thread_s=0.))
                s['calls']+=1;s['wall_s']+=w;s['thread_s']+=c
                s['max_wall_s']=max(s['max_wall_s'],w);s['max_thread_s']=max(s['max_thread_s'],c)
                if current[0] is not None:
                    component=current[0]['components'].setdefault(label,dict(calls=0,wall_s=0.,thread_s=0.))
                    component['calls']+=1;component['wall_s']+=w;component['thread_s']+=c
                if label in ('current','preflight'):
                    if w>(.06 if label=='current' else 10.):
                        slow.append(dict(current[0],wall_s=w,thread_s=c,
                            step=getattr(args[0],'_sim_step',None),phase=getattr(args[0],'factory_phase',None)))
                    current[0]=parent
        setattr(owner,name,measured)
        return measured

    for name in ('_live_objects','_scene_scope'):wrap(execution,name,name)
    wrap(execution.engineering.FclSampleWorld,'check','fcl_geometry')
    # The task overrides the common controller method completely. Instrument
    # the method actually inherited by its expert, not the unused base method.
    wrap(FactoryController,'classify_current','contact_classification')
    wrap(FactoryController,'classify_shadow','contact_shadow')
    assert FactoryBatchController.classify_current is FactoryController.classify_current
    defaults['current_query']=wrap(execution,'check_current','current')
    defaults['preflight_query']=wrap(execution,'check_controls','preflight')
    originals.append((cube_candidate,'check_controls',cube_candidate.check_controls))
    cube_candidate.check_controls=defaults['preflight_query']

    def restore():
        for owner,name,original in reversed(originals):setattr(owner,name,original)
        defaults.clear();defaults.update(old_defaults)
    return restore


def resource():
    r=dict(loadavg=os.getloadavg(),affinity=sorted(os.sched_getaffinity(0)))
    for name in ('cpu.stat','cpu.max','memory.current'):
        p=Path('/sys/fs/cgroup')/name
        if p.exists():r[name]=p.read_text()
    return r


def main():
    sys.path[:0]=[str(ROOT),str(ROOT/'tests')];os.chdir(ROOT)
    out=Path(sys.argv[sys.argv.index('--out')+1])
    target=out.with_name(out.name+'-components.json')
    if target.exists():raise FileExistsError(target)
    stats={};slow=[];restore=install_instrumentation(stats,slow)
    before=resource();started=time.time()
    try:runpy.run_path(str(ROOT/'tests/run_tri_panda_diagnostics.py'),run_name='__main__')
    finally:
        restore()
        with target.open('x') as f:json.dump(dict(started=started,finished=time.time(),statistics=stats,
            slow=slow,before=before,after=resource(),current_budget_s=.1,preflight_budget_s=15.),f,indent=2)


if __name__=='__main__':main()
