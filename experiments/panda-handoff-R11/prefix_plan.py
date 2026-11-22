"""Bind only prefix motion to a shared realized plan; let the original executor validate and run it."""
import json
import time
import numpy as np

def install(root,out,ref,cut,variant,index):
    from policy.robofactory_dp_panda import codec
    from envs._base_task import Base_Task
    decode=codec.decode_payload
    def issued(prediction,observation,**kwargs):
        i=index()-1
        if i<cut:
            row=json.loads((ref/'retest/decisions'/f'decision-{i:06}.json').read_text())
            return row['payload']
        return decode(prediction,observation,**kwargs)
    codec.decode_payload=issued
    move=Base_Task._take_triarm_action
    shared=root/'plans-16';shared.mkdir(exist_ok=True)
    def aligned(task,action,action_type):
        i=index()-1
        if action_type!='ee' or (i>=cut and variant!='R8'):return move(task,action,action_type)
        funcs={}
        for side in ('left','right','third'):
            name=side+'_plan_path';funcs[name]=getattr(task.robot,name)
            def plan(goal,_side=side,_fn=funcs[name]):
                path=shared/f'{i}-{_side}.npz'
                state=getattr(task.robot,'get_'+_side+'_arm_real_jointState')()
                if variant=='R8':
                    result=_fn(goal);assert result['status']=='Success'
                    tmp=path.with_name(path.stem+'.tmp.npz')
                    np.savez(tmp,goal=goal,state=state,position=result['position'],velocity=result['velocity'])
                    tmp.replace(path)
                    return result
                for _ in range(900):
                    if path.exists():break
                    time.sleep(.25)
                with np.load(path) as a:
                    assert np.array_equal(goal,a['goal']) and np.array_equal(state,a['state']),i
                    return dict(status='Success',position=a['position'].copy(),velocity=a['velocity'].copy())
            setattr(task.robot,name,plan)
        try:return move(task,action,action_type)
        finally:
            for name,fn in funcs.items():setattr(task.robot,name,fn)
    Base_Task._take_triarm_action=aligned
