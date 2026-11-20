"""Opt-in fixed-layout Panda collection adapter; ordinary task paths are unchanged."""
from copy import deepcopy
from pathlib import Path
import hashlib,pickle
from .collection_contract import validate_contract,_identity
from .collection_journal import CollectionJournal

ROOT=Path(__file__).resolve().parents[3]


def require_fixed_cli(args,fixed_seeds):
    flag=args.get('panda_stack_collection_v1',False)
    if type(flag) is not bool:raise ValueError('Collection capability must be explicit boolean')
    if args.get('task_name')=='stack_blocks_triarm' or flag:
        if not flag or args.get('task_name')!='stack_blocks_triarm' or fixed_seeds is None:
            raise ValueError('Panda stack collection requires its explicit config and fixed-seed exclusive-output entry')


def runtime_manifest():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ('envs','envs_gen','scripts','env_cfg','description')
            for p in sorted((ROOT/directory).rglob('*'))
            if p.is_file() and p.suffix in ('.py','.yaml','.yml','.json')}


class PandaCollectionMixin:
    def setup_demo(self,**kwargs):
        self._collection_journal=None;self._collection_active=False
        flag=kwargs.get('panda_stack_collection_v1',False)
        if type(flag) is not bool:raise ValueError('Collection capability must be explicit boolean')
        if not flag:return super().setup_demo(**kwargs)
        if (kwargs.get('fixed_seed_collection_v1') is not True or kwargs.get('eval_mode',False)
                or kwargs.get('policy_contact_v2',False) or kwargs.get('parallel_sort',False)
                or kwargs.get('expert_stop_after','full')!='full'):
            raise ValueError('Panda collection requires the fixed-seed full-expert pipeline')
        _identity(kwargs)
        random=kwargs.get('domain_randomization',{})
        for key in ('random_background','cluttered_table','random_head_camera_dis','random_table_height',
                    'random_light','crazy_random_light_rate','random_embodiment'):
            if random.get(key,False):raise ValueError('Only the validated fixed layout is admitted')
        if kwargs.get('save_freq')!=15:raise ValueError('Collection sampling must retain the15-step interval')
        runtime=runtime_manifest();contract=None
        if kwargs.get('need_plan',True) is False:
            contract=validate_contract(kwargs,kwargs,runtime=runtime)
        elif 'panda_stack_v1' in kwargs:raise ValueError('Planning cannot import a replay contract')
        phase='planning' if kwargs.get('need_plan',True) else 'replay'
        directory=Path(kwargs['save_path'])/'panda-evidence'/phase
        directory.mkdir(parents=True,exist_ok=False)
        self._collection_active=True;self._collection_directory=directory
        super().setup_demo(**kwargs)
        self._collection_journal=CollectionJournal(self,kwargs,runtime,contract=contract)
        self.probe_output=directory
        self.video_path=directory/'factory_stack.mp4';self.capture_video_frame()
        self._take_picture()

    def _collection_move_to_pose(self,side,pose,constraint_pose,use_point_cloud,use_attach,save_freq):
        j=getattr(self,'_collection_journal',None)
        base=getattr(super(),side+'_move_to_pose')
        if j is None:
            return base(pose,constraint_pose=constraint_pose,use_point_cloud=use_point_cloud,use_attach=use_attach,save_freq=save_freq)
        if use_point_cloud or use_attach:raise ValueError('Unvalidated collection planner options')
        if hasattr(pose,'p') and hasattr(pose,'q'):pose=list(pose.p)+list(pose.q)
        if not self.plan_success or pose is None:self.plan_success=False;return None
        if j.feedback_scope:
            planner=getattr(self.robot,side+'_plan_path')
            options=dict(constraint_pose=constraint_pose)
            if side=='third':options.update(use_point_cloud=False,use_attach=False)
            result=planner(pose,**options)
            if result is None or result.get('status')!='Success':self.plan_success=False;return None
            j.record_adaptive(side,'centering',pose,result)
            return result
        index=len(getattr(self,side+'_joint_path')) if self.need_plan else getattr(self,side+'_cnt')
        result=base(pose,constraint_pose=constraint_pose,use_point_cloud=False,use_attach=False,save_freq=save_freq)
        if result is not None:j.record_plan(side,index,pose,constraint_pose,result)
        return result

    def left_move_to_pose(self,pose,constraint_pose=None,use_point_cloud=False,use_attach=False,save_freq=-1):
        return self._collection_move_to_pose('left',pose,constraint_pose,use_point_cloud,use_attach,save_freq)

    def right_move_to_pose(self,pose,constraint_pose=None,use_point_cloud=False,use_attach=False,save_freq=-1):
        return self._collection_move_to_pose('right',pose,constraint_pose,use_point_cloud,use_attach,save_freq)

    def third_move_to_pose(self,pose,constraint_pose=None,use_point_cloud=False,use_attach=False,save_freq=-1):
        return self._collection_move_to_pose('third',pose,constraint_pose,use_point_cloud,use_attach,save_freq)

    def choose_grasp_pose(self,actor,arm_tag,pre_dis=.1,target_dis=0.,contact_point_id=None):
        j=getattr(self,'_collection_journal',None)
        if j is None:return super().choose_grasp_pose(actor,arm_tag,pre_dis,target_dis,contact_point_id)
        from envs.utils import ArmTag
        arm=ArmTag(arm_tag).canonical
        if contact_point_id is not None:raise ValueError('Unvalidated cached contact-point selection')
        if j.cursor is None:
            pre,grasp=super().choose_grasp_pose(actor,arm_tag,pre_dis,target_dis,contact_point_id)
            row=j.select_grasp(arm,pre_dis,target_dis,pre=pre,grasp=grasp)
        else:row=j.select_grasp(arm,pre_dis,target_dis)
        return row['pre'],row['grasp']

    def grasp_actor(self,actor,arm_tag,pre_grasp_dis=.1,grasp_dis=0.,gripper_pos=0.,contact_point_id=None):
        j=getattr(self,'_collection_journal',None)
        if j is None or j.cursor is None:
            return super().grasp_actor(actor,arm_tag,pre_grasp_dis,grasp_dis,gripper_pos,contact_point_id)
        # Legacy replay builds zero-pose placeholders and skips pose selection.
        # Supply only cached commands here; the parent still issues NEW contact
        # operations against this scene and the executor revalidates them.
        pre,grasp=self.choose_grasp_pose(actor,arm_tag,pre_grasp_dis,grasp_dis,contact_point_id)
        result=super().grasp_actor(actor,arm_tag,pre_grasp_dis,grasp_dis,gripper_pos,contact_point_id)
        if len(result[1])!=3 or any(a.action!='move' for a in result[1][:2]):
            raise ValueError('Unexpected replay grasp action structure')
        result[1][0].target_pose=deepcopy(pre);result[1][1].target_pose=deepcopy(grasp)
        return result

    def place_actor(self,actor,arm_tag,target_pose,functional_point_id=None,pre_dis=.1,dis=.02,is_open=True,**kwargs):
        j=getattr(self,'_collection_journal',None)
        if j is None or j.cursor is None:
            return super().place_actor(actor,arm_tag,target_pose,functional_point_id,pre_dis,dis,is_open,**kwargs)
        pre=self.get_place_pose(actor,arm_tag,target_pose,functional_point_id=functional_point_id,pre_dis=pre_dis,**kwargs)
        pose=self.get_place_pose(actor,arm_tag,target_pose,functional_point_id=functional_point_id,pre_dis=dis,**kwargs)
        result=super().place_actor(actor,arm_tag,target_pose,functional_point_id,pre_dis,dis,is_open,**kwargs)
        if len(result[1])!=3 or any(a.action!='move' for a in result[1][:2]):
            raise ValueError('Unexpected replay placement action structure')
        result[1][0].target_pose=deepcopy(pre);result[1][1].target_pose=deepcopy(pose)
        return result

    def set_path_lst(self,args):
        j=getattr(self,'_collection_journal',None)
        if j is None:return super().set_path_lst(args)
        if getattr(self,'expert_started',False):raise ValueError('Cannot reset a running replay cursor')
        contract=validate_contract(args,args,runtime=j.runtime)
        if j.cursor is None or contract['sha256']!=j.source_contract_sha256:raise ValueError('Replay contract changed after setup')
        return super().set_path_lst(deepcopy(args))

    def _take_picture(self):
        if not getattr(self,'_collection_active',False):return super()._take_picture()
        j=getattr(self,'_collection_journal',None)
        if j is None or not self.save_data:return
        index=self.FRAME_IDX
        if index==0:
            cache=Path(self.save_dir)/'.cache'/('episode'+str(self.ep_num))
            if cache.exists() or cache.is_symlink():raise FileExistsError(cache)
        result=super()._take_picture()
        if self.FRAME_IDX!=index:j.steps.sample(index)
        return result

    def _step_scene(self):
        j=getattr(self,'_collection_journal',None)
        if j is None:return super()._step_scene()
        before=self._sim_step;failed=True
        try:
            result=super()._step_scene();failed=False
        finally:
            if self._sim_step!=before:j.after_step(rejected=failed)
        if self._sim_step%15==0:self._take_picture()
        return result

    def _take_checked_triarm_controls(self,control_seq,save_freq=-1,policy=False):
        j=getattr(self,'_collection_journal',None)
        if j is None:return super()._take_checked_triarm_controls(control_seq,save_freq=save_freq,policy=policy)
        if policy:raise ValueError('Expert collection cannot accept policy control')
        j.begin_control(control_seq);success=False;error=None
        try:
            success=super()._take_checked_triarm_controls(control_seq,save_freq=save_freq,policy=False)
            return success
        except BaseException as exc:error=str(exc);raise
        finally:j.end_control(success,error)

    def save_traj_data(self,idx):
        j=getattr(self,'_collection_journal',None)
        if j is None or not getattr(j,'phase_finalized',False):raise ValueError('Panda trajectory requires a finalized versioned collection journal')
        payload={s+'_joint_path':deepcopy(getattr(self,s+'_joint_path')) for s in ('left','right','third')}
        payload.update(robot_metadata=deepcopy(self.robot_metadata),panda_stack_v1=j.contract())
        path=Path(self.save_dir)/'_traj_data'/('episode'+str(idx)+'.pkl');path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:pickle.dump(payload,f,protocol=pickle.HIGHEST_PROTOCOL)
