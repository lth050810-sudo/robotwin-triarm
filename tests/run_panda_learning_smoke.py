"""Native public-interface smoke only; no expert, stages, or reference trajectory."""
from pathlib import Path
import sys,json,hashlib,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    from scripts.robot_config import load_task_config
    from scripts.panda_learning import DecisionSession,validate_decisions
    from scripts.collection_pipeline import _sources
    from envs.stack_blocks_triarm import stack_blocks_triarm
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    args,_=load_task_config('stack_blocks_triarm','stack_blocks_triarm_policy')
    args.update(seed=0,now_ep_num=0,eval_mode=True,policy_contact_v2=True,need_plan=True,
                save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
    frozen=_sources();task=stack_blocks_triarm();result={'passed':False}
    for name in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor'):
        def forbidden(*a,_name=name,**kw):raise AssertionError('Forbidden expert call '+_name)
        setattr(task,name,forbidden)
    try:
        task.setup_demo(**args)
        s=DecisionSession(task,out/'decisions',instruction='Stack blue then red then green at the specified world XY.',
                          label_source='interface_probe',provenance=dict(source=frozen,config=args,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        obs=s.observe()
        accepted=s.step(dict(kind='move',action_type='qpos',action=obs['control_target'],holding=[]))
        if not accepted:raise ValueError('Measured-target hold rejected')
        s.observe()
        rejected=not s.step(dict(kind='contact',duration_steps=1,requests=[dict(arm='arm_0',object='block_0',op='begin_close')]))
        if not rejected or task.last_action_result['executed_steps']!=0:raise ValueError('Expected zero-step closure rejection away from object')
        manifest=s.finish();proof=validate_decisions(s.root)
        result.update(passed=True,hold_accepted=accepted,invalid_close_rejected=rejected,proof=proof,
                      scope='native public-boundary smoke, not full task or learned model success')
    except Exception:result['error']=traceback.format_exc();raise
    finally:
        task.close_env(clear_cache=True)
        result['source_unchanged']=_sources()==frozen
        if not result['source_unchanged']:result['passed']=False
        with (out/'result.json').open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps(result),flush=True)
    return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
