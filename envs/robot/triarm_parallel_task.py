"""Opt-in phase-synchronous woodenblock expert; old expert/cache untouched."""
from copy import deepcopy
from pathlib import Path
import json,pickle,tempfile
import numpy as np
from envs.utils import ArmTag
from .triarm_parallel import MotionAudit,choose_schedule,SIDES
from .triarm_parallel_contact import ParallelContactController,_seal

class ParallelSortMixin:
    def setup_demo(self,**kwargs):
        self.parallel_sort=kwargs.get('parallel_sort',False)
        if type(self.parallel_sort) is not bool:raise ValueError('parallel_sort must be boolean')
        self._motion_audit=None;self._parallel_phase='initialization';self._parallel_schedules=[];self._schedule_cursor=0
        self._parallel_evidence_saved=False;self._parallel_seed=kwargs.get('seed')
        super().setup_demo(**kwargs)
        if self.parallel_sort:
            self._triarm_contact=ParallelContactController(self,self._contact_profile)
            self._motion_audit=MotionAudit()

    def _step_scene(self,*args,**kwargs):
        result=super()._step_scene(*args,**kwargs)
        if getattr(self,'_motion_audit',None) is not None:
            positions={}
            for side in SIDES:
                art=getattr(self.robot,side+'_entity');joints=list(art.get_active_joints());q=art.get_qpos()
                positions[side]=np.array([q[joints.index(j)] for j in getattr(self.robot,side+'_arm_joints')])
            self._motion_audit.sample(int(self._sim_step),float(self.scene.get_timestep()),positions,self._parallel_phase)
        return result

    def _coordinate(self,control):
        from .triarm_execution import check_controls
        c=self._triarm_contact
        if not c._group_open or c._group_consumed or _seal(control)!=c._group_seal:raise ValueError('Unsealed or consumed parallel group')
        kinds={kind for kind,e in c._group_actions}
        if kinds-{'holding','placement'}:return control
        arms={k:v for k,v in control.items() if k.endswith('_arm') and v is not None}
        if len(arms)<2:return control
        starts={s:np.array([j.get_drive_target()[0] for j in getattr(self.robot,s+'_arm_joints')]) for s in SIDES}
        fixed={k:v for k,v in control.items() if k not in arms}
        def probe(paths,remaining):return check_controls(self,dict(fixed,**paths),timeout_s=remaining)[1]
        recorded=None
        if not self.need_plan:
            if self._schedule_cursor>=len(self._parallel_schedules):raise ValueError('Missing replay schedule')
            row=self._parallel_schedules[self._schedule_cursor]
            if row['phase']!=self._parallel_phase:raise ValueError('Replay phase mismatch')
            recorded=row['delays']
        selected,evidence=choose_schedule(arms,starts,probe,recorded=recorded)
        if self.need_plan:self._parallel_schedules.append(dict(phase=self._parallel_phase,delays=evidence['delays']))
        self._schedule_cursor+=1
        c.events.append(dict(step=self._sim_step,event='parallel_schedule',phase=self._parallel_phase,**evidence))
        result=dict(fixed,**selected);c._group_seal=_seal(result)
        return result

    def move(self,*groups,save_freq=-1):
        if not getattr(self,'parallel_sort',False):return super().move(*groups,save_freq=save_freq)
        if self.plan_success is False:return False
        by_arm={}
        for group in groups:
            if group is None:continue
            tag,actions=group;arm=ArmTag(tag).canonical
            if arm not in ('arm_0','arm_1','arm_2') or arm in by_arm:raise ValueError('Duplicate or unknown parallel arm')
            by_arm[arm]=list(actions)
        contact=self._triarm_contact;original_phase=self._parallel_phase
        for index in range(max((len(x) for x in by_arm.values()),default=0)):
            operations=[];control={}
            try:
                next_operations=[a[index].args.get('_controlled_contact') for a in by_arm.values() if index<len(a)]
                if any(contact.operations.get(op,(None,))[0]=='descent' for op in next_operations):
                    if not self._align_third_for_setdown(save_freq):return False
                for i,side in enumerate(SIDES):
                    arm='arm_'+str(i);actions=by_arm.get(arm,[])
                    if index>=len(actions):continue
                    action=actions[index]
                    if action.arm_tag.canonical!=arm:raise ValueError('Mismatched parallel action arm')
                    action=contact.prepare_action(action);plan=contact.plan_action(action)
                    operation=action.args.get('_controlled_contact')
                    if operation is not None:operations.append(operation)
                    if action.action=='move':
                        if plan is None:plan=getattr(self,side+'_move_to_pose')(action.target_pose,constraint_pose=action.args.get('constraint_pose'))
                        if not self.plan_success or plan is None or plan.get('status')!='Success':raise ValueError('Parallel arm planning failed: '+arm)
                        control[side+'_arm']=plan
                    elif action.action=='gripper':
                        control[side+'_gripper']=self.set_gripper(**{side+'_pos':action.target_gripper_pos,'set_tag':'arm_2' if side=='third' else side})
                    else:raise ValueError('Unsupported parallel action kind')
                kinds={contact.operations[op][0] for op in operations}
                self._parallel_phase=next(iter(kinds)) if kinds in ({'closing'},{'descent'},{'release'}) else original_phase
                control=contact.begin_group(operations,control)
                control=self._coordinate(control)
                print('PARALLEL_PHASE',self._parallel_phase,'step',self._sim_step,flush=True)
                executed=self.take_dense_action(control,save_freq=save_freq)
                contact.finish_group(executed is not False)
                if executed is False:return False
            except Exception as error:
                return self._get_execution_guard().abort('parallel_expert',dict(accepted=False,reason='PARALLEL_EXECUTION',detail=str(error)))
        self._parallel_phase=original_phase
        return True

    def _align_third_for_setdown(self,save_freq):
        from .triarm_parallel_alignment import plan_alignment
        contact=self._triarm_contact;e=next(e for e in contact.active_entries() if e['side']=='third')
        recorded=None
        if not self.need_plan:
            if self.third_cnt>=len(self.third_joint_path):raise ValueError('Missing saved wrist alignment')
            recorded=deepcopy(self.third_joint_path[self.third_cnt]);self.third_cnt+=1
        plan=plan_alignment(self,e,recorded=recorded)
        if self.need_plan:self.third_joint_path.append(deepcopy(plan))
        phase=self._parallel_phase;self._parallel_phase='wrist_alignment'
        print('PARALLEL_PHASE wrist_alignment step',self._sim_step,flush=True)
        control=contact.begin_group([],{'third_arm':plan});okay=self.take_dense_action(control,save_freq=save_freq)
        contact.finish_group(okay is not False);self._parallel_phase=phase
        return okay is not False

    def play_parallel_sort(self):
        tags=[ArmTag('arm_'+str(i)) for i in range(3)];actors=[self.block_0,self.block_1,self.block_2]
        self._parallel_phase='grasp'
        if not self.move(*(self.grasp_actor(a,t,contact_point_id=1 if i==2 else 0,pre_grasp_dis=.08) for i,(a,t) in enumerate(zip(actors,tags)))):return
        self._parallel_phase='lift'
        if not self.move(*(self.move_by_displacement(t,z=.10) for t in tags)):return
        self._parallel_phase='transport'
        if not self.move(*(self.place_actor(a,t,target_pose=self.get_sort_target(t),pre_dis=.08,dis=0.,is_open=True,constrain='free',pre_dis_axis=[0.,0.,-1.]) for a,t in zip(actors,tags))):return
        self._parallel_phase='retreat'
        if not self.move(*(self.move_by_displacement(t,z=.10) for t in tags)):return
        self._parallel_phase='home'
        if not self.move(*(self.back_to_origin(t) for t in tags)):return
        self._parallel_phase='settled'
        return self.info

    def parallel_summary(self):
        if not self.parallel_sort:return None
        summary=self._motion_audit.summary()
        for phase in ('lift','transport'):
            if summary.get(phase,{}).get('longest_three_arm_seconds',0)<.2:
                raise ValueError('Insufficient measured three-arm overlap in '+phase)
        if not self.need_plan and self._schedule_cursor!=len(self._parallel_schedules):raise ValueError('Unconsumed parallel schedule')
        return dict(protocol='parallel_sort_v1',motion=summary,schedules=deepcopy(self._parallel_schedules))

    def set_path_lst(self,args):
        super().set_path_lst(args)
        if getattr(self,'parallel_sort',False) and not self.need_plan:
            self._parallel_schedules=deepcopy(args['parallel_sort_v1']['schedules']);self._schedule_cursor=0

    def save_traj_data(self,idx):
        if not getattr(self,'parallel_sort',False):return super().save_traj_data(idx)
        path=Path(self.save_dir)/'_traj_data'/f'episode{idx}.pkl';path.parent.mkdir(parents=True,exist_ok=True)
        payload={s+'_joint_path':deepcopy(getattr(self,s+'_joint_path')) for s in SIDES}
        payload['parallel_sort_v1']={'schedules':deepcopy(self._parallel_schedules)}
        with path.open('xb') as stream:pickle.dump(payload,stream)

    def close_env(self,*args,**kwargs):
        try:
            if getattr(self,'_motion_audit',None) is not None and not getattr(self,'_parallel_evidence_saved',False):
                # Mark the attempt before I/O so cleanup cannot overwrite or
                # repeatedly attempt the same partially written diagnostic.
                self._parallel_evidence_saved=True
                folder=Path(self.save_dir)/'parallel_evidence';folder.mkdir(parents=True,exist_ok=True)
                name='planning' if self.need_plan else 'replay'
                attempt=Path(tempfile.mkdtemp(prefix=f'{name}-episode-{self.ep_num}-',dir=folder))
                with (attempt/'motion.json').open('x') as f:
                    json.dump(dict(episode=self.ep_num,seed=self._parallel_seed,phase=name,summary=self._motion_audit.summary(),rows=self._motion_audit.rows,schedules=self._parallel_schedules),f)
        finally:super().close_env(*args,**kwargs)
