"""Diagnostic fixed client; uses public evaluation bridge, never expert actuation."""
import argparse, contextlib, gzip, json, os, sys, traceback, hashlib, copy
from tri_panda_policy_approach import ApproachBudget,make_settle_packets
from itertools import groupby
import yaml
from pathlib import Path
from types import SimpleNamespace

ROOT=Path('/root/robotwin-triarm/RoboTwin-src')
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts import eval_policy_xpolicylab as bridge
from envs.stack_blocks_triarm import stack_blocks_triarm

ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True)
ap.add_argument('--out',required=True);ap.add_argument('--reference',required=True);ap.add_argument('--stride',type=int,default=100);ap.add_argument('--stage',choices=['grasp','full'],default='full')
ap.add_argument('--fault',choices=['force','slip'])
args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
reference=Path(args.reference)/'physical_trace.json.gz'
with gzip.open(reference,'rt') as f:rows=json.load(f)
reference_result=json.loads(reference.with_name('result.json').read_text())
from tri_panda_policy_script import build_script,validate_reference_identity
script,scales=build_script(rows,reference_result,stride=args.stride,stage=args.stage)

class FixedClient:
    def __init__(self):self.cursor=0;self.obs=None;self.records=[];self.probe_complete=False;self.pending_label=None;self.completed_labels=[];self.approach=ApproachBudget();self.last_template=None
    def call(self,func_name,**kw):
        if func_name=='update_obs':
            self.obs=kw['obs'];info=self.obs['additional_info']
            self.records.append(dict(event='feedback',info=info))
            feedback=info.get('action_feedback')
            if feedback and self.pending_label is not None:
                if self.pending_label.startswith(('approach_feedback_','approach_settle_')):
                    index=int(self.pending_label.split('_')[2]);self.approach.observe(index,feedback)
                    if feedback.get('accepted') and self.pending_label.startswith('approach_feedback_'):
                        # Explicit client commands hold the applied targets;
                        # the executor does not silently extend normal moves.
                        script[self.cursor:self.cursor]=make_settle_packets(info,index,self.approach.used[index]['attempts'])
                if feedback.get('accepted'):self.completed_labels.append(self.pending_label)
                self.pending_label=None
            if feedback:print('FEEDBACK',json.dumps(feedback,default=str)[:2000],flush=True)
            return None
        if func_name=='get_action':
            info=self.obs['additional_info'];feedback=info.get('action_feedback')
            if feedback and feedback.get('accepted') is False:
                template=self.last_template
                if not template or template.get('kind')!='contact' or template['requests'][0]['op']!='begin_release':
                    raise RuntimeError('Stop on unrecoverable rejection: '+str(feedback.get('reason')))
                index=int(template['requests'][0]['arm'][-1])
                correction=self.approach.make(index,feedback,self.obs['state'])
                script[self.cursor:self.cursor]=[correction,copy.deepcopy(template)]
            if self.cursor==len(script):
                self.probe_complete=args.stage=='grasp' and all(v=='HELD' for v in info['policy_contact']['states'].values())
                raise RuntimeError('Intentional end of bounded grasp probe; not a full task pass')
            self.last_template=copy.deepcopy(script[self.cursor])
            packet=dict(self.last_template);label=packet.pop('label');cap=info['policy_contact']
            support_arms=packet.pop('support_arms',[])
            if packet['kind']=='move':
                packet['action']=list(packet['action']);packet['holding']=[]
                for i in range(3):
                    arm=f'arm_{i}'
                    if cap['states'][arm]=='HELD':
                        request=dict(arm=arm,object=f'block_{i}')
                        if i in support_arms:request['support']='table' if i==0 else f'block_{i-1}'
                        packet['holding'].append(request)
                        width=8
                        packet['action'][width*i+width-1]=cap['gripper_targets'][arm]
            if cap.get('protocol')!='policy_contact_v2' or cap.get('embodiment')!='franka_panda_triarm' or cap.get('arm_joint_dims')!=[7,7,7]:
                raise ValueError('Unexpected runtime model/protocol')
            packet.update(protocol=cap['protocol'],embodiment=cap['embodiment'],arm_joint_dims=cap['arm_joint_dims'],episode_generation=cap['episode_generation'],sequence=cap['next_sequence'])
            self.pending_label=label
            self.records.append(dict(event='request',label=label,packet=packet,
                observation_state={k:v.tolist() if hasattr(v,'tolist') else v for k,v in self.obs['state'].items()},
                observation_feedback=copy.deepcopy(feedback)));self.cursor+=1
            print('REQUEST',self.cursor,label,flush=True)
            return packet
        return None

client=FixedClient();task=stack_blocks_triarm();original_close=task.close_env
for method in ('play_once','approach_all','close_all','sync_lift','park_waiting_green','prepare_top_transport','stage_top_for_placement','grasp_actor','place_actor','hold_grasp_positions','prepare_grippers'):
    def forbidden(*a,_method=method,**kw):raise AssertionError('Fixed policy invoked expert method: '+_method)
    setattr(task,method,forbidden)
# Fault injection is confined to a disposable negative-test scene. It is not
# part of the client or a way to complete the stacking task.
original_take_action=task.take_action;injected=False
def inject_then_execute(packet,**kw):
    global injected
    cap=task.get_policy_contact_info()
    if (args.fault and not injected and packet.get('kind')=='move' and cap['pending'] is None
            and all(v=='HELD' for v in cap['states'].values())):
        from sapien.physx import PhysxRigidDynamicComponent
        actor=task.block_0.actor
        if args.fault=='force':
            import numpy as np
            entry=task._triarm_contact._entry(actor,'arm_0')
            rotation=entry['fingers'][0].entity.get_pose().to_transformation_matrix()[:3,:3]
            direction=rotation@np.asarray(task._contact_profile['pads'][0][0]['reaction'],dtype=float)
            force=(20.*direction/np.linalg.norm(direction)).tolist()
            # A normal load exercises the contact-force ceiling. A downward
            # force would primarily exercise slip, already tested separately.
            actor.find_component_by_type(PhysxRigidDynamicComponent).add_force_at_point(force,actor.get_pose().p)
        else:
            pose=actor.get_pose();position=pose.p.copy();position[2]+=.004;pose.p=position;actor.set_pose(pose)
        injected=True
        (out/'injection.json').write_text(json.dumps(dict(kind=args.fault,sim_step=task._sim_step,
            force_world_N=force if args.fault=='force' else None,
            scope='negative-test-only; expected outcome is explicit rejection/stop')))
    return original_take_action(packet,**kw)
if args.fault:task.take_action=inject_then_execute

def close_with_evidence(*a,**kw):
    terminal=dict(actual={side:list(getattr(task.robot,'get_'+side+'_ee_pose')()) for side in ('left','right','third')},
        home={side:list(getattr(task.robot,side+'_original_pose')) for side in ('left','right','third')},
        table_z=.740+task.table_z_bias,goal_xy=list(task.STACK_XY))
    (out/'terminal_evidence.json').write_text(json.dumps(terminal,default=float,indent=2))
    with gzip.open(out/'physical_trace.json.gz','wt') as f:json.dump(task.factory_trace,f,default=str)
    (out/'controller_audit.json').write_text(json.dumps(task._triarm_contact.audit,default=str))
    (out/'contact_stop_evidence.json').write_text(json.dumps(dict(
        last_sample=task._triarm_contact.last_sample,history=task._triarm_contact.history,
        stopped_trace_samples=task.factory_trace[-1]['samples'] if task.factory_trace and task.factory_trace[-1]['step']==task._sim_step else []),default=str))
    (out/'last_feedback.json').write_text(json.dumps(task.last_action_result,default=str,indent=2))
    return original_close(*a,**kw)
task.close_env=close_with_evidence
config,_=bridge.load_task_args(dict(task_name='stack_blocks_triarm',task_config='stack_blocks_triarm_policy',policy_name='fixed_protocol_probe'))
validate_reference_identity(reference_result,config['robot_metadata'])
config.update(policy_contact_v2=True,eval_mode=True,need_plan=True,save_data=False,collect_data=False,save_path=str(out/'unused'),render_freq=0,eval_video_log=False)
source_files=[ROOT/'tests'/n for n in ('run_tri_panda_fixed_policy.py','tri_panda_policy_script.py','tri_panda_policy_approach.py','tri_panda_fault_evidence.py')]
for folder in ('envs','scripts','env_cfg'):
    source_files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.yml','.yaml','.json'))
(out/'manifest.json').write_text(json.dumps(dict(seed=args.seed,reference=str(reference),stride=args.stride,stage=args.stage,
    fault_kind=args.fault,expected_outcome='explicit_stop_with_measured_overlimit' if args.fault else 'physical_stack_and_all_arms_home',
    gripper_scales=scales,script=script,expert_check=False,robot_metadata=config['robot_metadata'],
    reference_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference,reference.with_name('result.json'))},
    source_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}),indent=2))
result={}
try:
    result=bridge.run_one_batch_episode(0,0,args.seed,'stack_blocks_triarm',task,config,client,
        action_type='joint',frequency=30,expert_check=False,video_size=None,instruction_type=None,
        test_num=1,episode_counter=SimpleNamespace(value=0,get_lock=contextlib.nullcontext))
except Exception:
    result['error']=traceback.format_exc();print(result['error'],flush=True)
finally:
    withdraw_labels=[r['label'] for r in script if r['label'].startswith('withdraw_2:')]
    withdrew=bool(withdraw_labels and withdraw_labels[-1] in client.completed_labels)
    result.update(scope='fixed-client interface acceptance, not trained model performance',protocol_probe_passed=client.probe_complete,episode_success=bool(result.get('success')),
        withdrawal_command_completed=withdrew,completed_labels=client.completed_labels,
        full_task_passed=bool(result.get('success')) and withdrew,requests=client.cursor,approach_budget=client.approach.used,approach_history=client.approach.history)
    if args.fault:
        feedback=json.loads((out/'last_feedback.json').read_text()) if (out/'last_feedback.json').exists() else {}
        from tri_panda_fault_evidence import assess_fault
        evidence=json.loads((out/'contact_stop_evidence.json').read_text()) if (out/'contact_stop_evidence.json').exists() else {}
        injection=json.loads((out/'injection.json').read_text()) if (out/'injection.json').exists() else {}
        samples=evidence.get('history',[])+([evidence['last_sample']] if evidence.get('last_sample') else [])
        samples.extend(s for s in evidence.get('stopped_trace_samples',[]) if isinstance(s,dict))
        assessment=assess_fault(args.fault,injection,feedback,samples,success=bool(result.get('success')))
        result.update(fault_injection_passed=bool(injected and assessment['passed']),fault_kind=args.fault,fault_evidence=assessment)
    (out/'client_records.json').write_text(json.dumps(client.records,default=str))
    (out/'result.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)
accepted=result.get('fault_injection_passed') if args.fault else (client.probe_complete or result.get('full_task_passed'))
raise SystemExit(0 if accepted else 1)
