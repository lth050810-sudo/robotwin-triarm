"""Isolated RoboFactory-like blue/red/green stacking expert."""
import copy,json
import numpy as np
from .cube_candidate import CubeProbe
from .gc_policy import CycleCollection
from .three_support import top_route
from .factory_sync import FactoryBatchController, feedback_batch, SIDES
from .factory_criteria import FactorySpec, ReleaseObservation, evaluate_stack
from .lifecycle import TaskReleaseObservation
from envs.robot.triarm_contact import _matrix
from envs.utils import ArmTag
from .cube_geometry import panda_opening_ready
from .stack_support import corners
from .two_layer import slow_transport
from sapien.physx import PhysxRigidDynamicComponent


class FactoryProbe(CubeProbe):
    STACK_XY=(0.,-.08)
    GOALS=(STACK_XY,STACK_XY,(0.,.02))
    factory_task_version = 'factory-stack-v1'

    def third_move_to_pose(self,pose,constraint_pose=None,use_point_cloud=False,use_attach=False,save_freq=-1):
        scoped=(getattr(self,'_top_transfer',False)
                and getattr(self,'factory_phase',None) in ('top_transfer','top_staging')
                and not getattr(self,'_policy_contact_enabled',False)
                and not getattr(self,'eval_mode',False))
        if not scoped:
            return super().third_move_to_pose(pose,constraint_pose=constraint_pose,
                        use_point_cloud=use_point_cloud,use_attach=use_attach,save_freq=save_freq)
        if not self.plan_success:return None
        if pose is None:self.plan_success=False;return None
        from .top_transport import plan_top_transport
        try:
            if constraint_pose is not None or use_point_cloud or use_attach:
                raise ValueError('Unsupported expert Cartesian transport options')
            if hasattr(pose,'p') and hasattr(pose,'q'):pose=[*pose.p,*pose.q]
            entry=self._triarm_contact._entry(self.block_2.actor,'arm_2')
            start_pose=list(self.get_arm_pose(ArmTag('arm_2')))
            recorded=None;index=len(self.third_joint_path)
            if not self.need_plan:
                index=self.third_cnt
                if index>=len(self.third_joint_path):raise ValueError('Cartesian transport cache exhausted')
                recorded=copy.deepcopy(self.third_joint_path[index])
                journal=getattr(self,'_collection_journal',None)
                if journal is not None:
                    rows=journal.cursor.contract['planned_calls'];cursor=journal.cursor.plan_index
                    if cursor>=len(rows):raise ValueError('Cartesian transport command exhausted')
                    row=rows[cursor]
                    if (row['side'],row['phase'],row['index'])!=('third',self.factory_phase,index):
                        raise ValueError('Cartesian transport command order mismatch')
                    pose=copy.deepcopy(row['target'])
            waypoints=getattr(self,'_top_route_waypoints',None)
            options={} if waypoints is None else dict(waypoints=waypoints)
            plan=plan_top_transport(self,entry,pose,recorded_plan=recorded,**options)
            if self.need_plan:self.third_joint_path.append(copy.deepcopy(plan))
            else:self.third_cnt+=1
            self._triarm_contact.events.append(dict(event='top_cartesian_plan',step=self._sim_step,
                phase=self.factory_phase,index=index,start_pose=start_pose,target_pose=list(pose),frames=len(plan['position']),
                continuous_waypoints=0 if waypoints is None else len(waypoints)))
            return plan
        except Exception:
            self.plan_success=False
            raise

    def setup_demo(self, **kwargs):
        self.factory_spec=FactorySpec();self.factory_phase='setup';self.factory_trace=[]
        self.factory_observation=[];self.factory_monitor=None;self.factory_native_lift=False
        self.factory_control_keys=[]
        self.factory_lifecycle=None
        self.gc_scheduler=CycleCollection();self.gc_scheduler.start()
        self.video_writer=None;self.video_path=None;self.video_frames=0
        self._top_transfer=False;self.native_plan_evidence=[]
        self.closing_trace=[];self.contact_maxima={}
        super().setup_demo(**kwargs)
        self._triarm_contact=FactoryBatchController(self,self._contact_profile)
        self.factory_lifecycle=TaskReleaseObservation(goal_xy=self.STACK_XY,
            table_z=.740+self.table_z_bias,spec=self.factory_spec)

    def prepare_grippers(self):
        c=self._triarm_contact
        entries=[c._entry(getattr(self,'block_'+str(i)),'arm_'+str(i)) for i in range(3)]
        if c.active_action is not None or any(c.book.record(e['entity']) is not None for e in entries):
            raise ValueError('Opening requires three empty grippers')
        if not self.move(*(self.open_gripper(ArmTag(e['arm'])) for e in entries)):return False
        stable=0
        for _ in range(250):
            self._step_scene()
            ready=[]
            for e in entries:
                q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
                v=np.asarray(e['art'].get_qvel())[e['jaw_indices']]
                targets=np.array([j.get_drive_target()[0] for j,_,_ in e['joints']])
                ready.append(panda_opening_ready(q,v,targets))
            stable=stable+1 if all(ready) else 0
            if stable>=25:return True
        raise ValueError('Panda openings failed to settle')

    def approach_all(self, stage):
        self.factory_phase='preopening'
        if not self.prepare_grippers():return False
        stage('grippers_opened')
        operations=[]
        for i in range(3):
            self.factory_phase=f'approach_{i}'
            group=self.grasp_actor(getattr(self,'block_'+str(i)),ArmTag('arm_'+str(i)),pre_grasp_dis=.08)
            if len(group[1])!=3 or group[1][-1].action!='gripper':raise ValueError('Unexpected grasp group')
            operations.append(group[1][-1].args['_controlled_contact'])
            if not self.move((group[0],group[1][:-1])):return False
            stage(f'arm_{i}_approached')
        self.factory_phase='open_centering'
        c=self._triarm_contact
        self.factory_prepared=[c.prepare_closing(op) for op in operations]
        # Freeze only after every arm has settled/centered at its grasp. Freezing
        # a still-moving approach would preserve its temporary tracking error.
        # This is an explicit guarded expert command, not a policy retiming.
        if not self.hold_grasp_positions():return False
        stage('all_open_ready');return True

    def hold_grasp_positions(self):
        control={}
        for side in SIDES:
            art=getattr(self.robot,side+'_entity')
            names=[j.get_name() for j in art.get_active_joints()]
            selected=[j.get_name() for j in getattr(self.robot,side+'_arm_joints')]
            q=np.asarray(art.get_qpos(),dtype=float)
            if (q.shape!=(len(names),) or not np.isfinite(q).all()
                    or len(set(names))!=len(names) or len(set(selected))!=7
                    or not set(selected).issubset(names)):
                raise ValueError('Invalid measured Panda grasp hold')
            position=q[[names.index(n) for n in selected]][None,:]
            control[side+'_arm']=dict(status='Success',position=position,velocity=np.zeros_like(position))
        return self.take_dense_action(control)

    def close_all(self):
        self.factory_phase='sync_closing';c=self._triarm_contact
        streams=c.begin_batch_closing(self.factory_prepared);ok=False
        def observe():
            return [(c.book.record(e['entity']).state if c.book.record(e['entity']) is not None else 'FREE',
                     self.robot.get_gripper_target(e['arm'])) for e in c._batch_entries]
        try:
            result=feedback_batch(streams,c.execute_batch_part,observe);ok=result['success']
            c.events.append(dict(step=self._sim_step,event='factory_sync_closure_result',**result))
            return ok
        finally:c.finish_batch(ok)

    def sync_lift(self, mode):
        c=self._triarm_contact;plans={};self.factory_phase='sync_'+mode
        self.factory_native_lift=True
        try:
            for i,side in enumerate(SIDES):
                e=c._entry(getattr(self,'block_'+str(i)),'arm_'+str(i))
                if mode=='secure':
                    names=[j.get_name() for j in e['art'].get_active_joints()]
                    indices=[names.index(j.get_name()) for j in getattr(self.robot,side+'_arm_joints')]
                    q=np.asarray(e['art'].get_qpos())[indices]
                    plans[side+'_arm']=dict(status='Success',position=np.tile(q,(200,1)),velocity=np.zeros((200,len(q))))
                else:
                    target=np.asarray(self.get_arm_pose(ArmTag(e['arm'])),dtype=float).copy()
                    target[2]+=.01 if mode=='prelift' else .09
                    plan=getattr(self,side+'_move_to_pose')(target.tolist())
                    # Stronger Panda tracking follows the commanded acceleration
                    # more closely. Slow all three held lifts equally; retain
                    # synchronized phase and the original grip/slip limits.
                    plans[side+'_arm']=slow_transport(plan,factor=4)
            control=c.begin_batch_motion(plans,mode);ok=False
            try:ok=bool(c.execute_batch_part(control));return ok
            finally:c.finish_batch(ok)
        finally:self.factory_native_lift=False

    def cube_lift(self,arm):
        return self.move_by_displacement(arm,z=.10)

    def get_sort_target(self,arm_tag):
        arm_tag=ArmTag(getattr(arm_tag,'canonical',arm_tag))
        index=arm_tag.canonical;c=self._triarm_contact
        if index=='arm_1':c._foundation();return list(c.foundation['target'])
        if index=='arm_2':c._middle();return list(c.middle['target'])
        return super().get_sort_target(arm_tag)

    def prepare_top_transport(self):
        from .top_transport import coalesce_top_route
        c=self._triarm_contact;c._middle();record=c.book.record(self.block_2.actor)
        if record is None or record.state!='HELD' or self._top_transfer:raise ValueError('Invalid top transfer state')
        targets=top_route(_matrix(self.block_2),c.middle['reference'][:2,3],c.middle['height'])
        nominal_start=_matrix(self.block_2)[:3,3]
        groups=coalesce_top_route(nominal_start,targets)
        self._top_transfer=True;self._top_route_waypoints=None
        try:
            for group in groups:
                c._middle();record=c.book.record(self.block_2.actor)
                if record is None or record.state!='HELD':raise ValueError('Top transfer lost held object')
                center=_matrix(self.block_2)[:3,3];pose=np.asarray(self.get_arm_pose(ArmTag('arm_2')))
                if len(group)>1:
                    if np.linalg.norm(center-nominal_start)>.002:
                        raise ValueError('Post-lift tracking drift exceeds2mm connection bound')
                    if float(corners(_matrix(self.block_2))[:,2].min())<c.middle['height']+.025:
                        raise ValueError('Measured horizontal plane lacks25mm overhead clearance')
                    # Lift tracking can shift the start laterally. Re-anchor the
                    # intermediate fractions to that measured start, retaining
                    # the final goal; do not loosen the collinearity check.
                    goal=group[-1].copy()
                    # Stay at the measured, already-cleared height instead of
                    # adding a second small upward correction during transport.
                    goal[2]=center[2]
                    group=[np.r_[center[:2]+u*(goal[:2]-center[:2]),goal[2]]
                           for u in np.linspace(0.,1.,len(group)+1)[1:]]
                self._top_route_waypoints=([np.r_[pose[:3]+target-center,pose[3:]].tolist() for target in group]
                                           if len(group)>1 else None)
                delta=group[-1]-center
                if not self.move(self.move_by_displacement(ArmTag('arm_2'),x=float(delta[0]),y=float(delta[1]),z=float(delta[2]))):return False
                nominal_start=group[-1].copy()
        finally:self._top_transfer=False;self._top_route_waypoints=None
        bottom=float(corners(_matrix(self.block_2))[:,2].min())
        if bottom<c.middle['height']+.025:raise ValueError('Top transfer lacks measured overhead clearance')
        c.events.append(dict(step=self._sim_step,event='top_transfer_complete',bottom_m=bottom,waypoints=len(targets)))
        return True

    def finish_video(self):
        if self.video_writer is not None:self.video_writer.release();self.video_writer=None

    def close_env(self,*args,**kwargs):
        try:return super().close_env(*args,**kwargs)
        finally:
            scheduler=getattr(self,'gc_scheduler',None)
            if scheduler is not None:scheduler.close()

    def get_place_pose(self,actor,arm_tag,target_pose,functional_point_id=None,constrain='free',pre_dis=0.,pre_dis_axis='grasp',**kwargs):
        arm=ArmTag(arm_tag);c=self._triarm_contact;e=c._entry(actor,arm.canonical)
        record=c.book.record(e['entity']);target=np.asarray(target_pose,dtype=float)
        if record is None or record.state!='HELD' or functional_point_id is not None or constrain!='free' or pre_dis_axis!=[0.,0.,-1.]:
            raise ValueError('Placement requires registered held cube and vertical approach')
        if target.shape!=(7,) or not np.isfinite(target).all() or not np.isfinite(pre_dis) or not 0<=pre_dis<=.08:
            raise ValueError('Invalid bounded placement target')
        expected=np.asarray(self.get_sort_target(arm))
        if not np.allclose(target,expected,atol=1e-8,rtol=0):raise ValueError('Target differs from registered stack destination')
        if e['index']==0:height=.740+self.table_z_bias
        else:height=(c._foundation() if e['index']==1 else c._middle())['top']
        m=_matrix(actor);pose=np.asarray(self.get_arm_pose(arm),dtype=float).copy()
        pose[:2]+=target[:2]-m[:2,3]
        pose[2]+=height+pre_dis-float(corners(m)[:,2].min())
        return pose.tolist()

    def park_waiting_green(self):
        # Panda's hand mesh spans 204.4 mm. The previous 80 mm waiting move
        # leaves its palm in the left hand's blue-cube placement corridor.
        # Keep the grip/height and move 200 mm toward the third robot's base.
        # The ordinary held-object and cross-arm guards authorize this path.
        self.factory_phase='park_waiting_green';self.factory_native_lift=True
        try:return self.move(self.move_by_displacement(ArmTag('arm_2'),y=.20))
        finally:self.factory_native_lift=False

    def stage_top_for_placement(self):
        # Measured translation to 15mm hover; exact .003rad orientation gate
        # is deliberately absent. The collision/contact guards stay active.
        c=self._triarm_contact;data=c._middle();m=_matrix(self.block_2)
        self._top_transfer=True
        try:
            return self.move(self.move_by_displacement(ArmTag('arm_2'),z=float(data['top']+.015-corners(m)[:,2].min())))
        finally:self._top_transfer=False

    def take_dense_action(self, control_seq, save_freq=-1):
        self.factory_control_keys=[k for k,v in control_seq.items() if v is not None]
        try:return super().take_dense_action(control_seq,save_freq=save_freq)
        finally:self.factory_control_keys=[]

    def check_success(self):
        """Measured task predicate; queries never advance the observation clock."""
        monitor=getattr(self,'factory_monitor',None)
        if monitor is None or not monitor.passed or monitor.last_step!=self._sim_step:
            return False
        c=self._triarm_contact
        if c.book.failure is not None or getattr(self,'safety_abort',False):return False
        actors=[getattr(self,n) for n in self.BLOCKS]
        free=[c.book.record(a.actor) is None for a in actors]
        no_arm=not any(self._actor_contacts_arm_gripper(a,'arm_'+str(i)) for a in actors for i in range(3))
        return evaluate_stack([_matrix(a) for a in actors],free=free,no_arm_contact=no_arm,
            goal_xy=self.STACK_XY,table_z=.740+self.table_z_bias,spec=self.factory_spec)['success']

    def _step_scene(self):
        scheduler=getattr(self,'gc_scheduler',None)
        if scheduler is not None:scheduler.before_step(getattr(self,'_sim_step',0))
        try:return super()._step_scene()
        finally:
            c=getattr(self,'_triarm_contact',None)
            if isinstance(c,FactoryBatchController):
                poses=[_matrix(getattr(self,n)) for n in self.BLOCKS]
                states=[];jaws=[];vel=[];samples=[];arm_feedback=[]
                for i in range(3):
                    # Diagnostic read only: _entry is an authority check and
                    # intentionally rejects after fault latching. Reading the
                    # already registered entry preserves the rejected frame.
                    e=next(e for e in c.entries.values() if e['index']==i);r=c.book.record(e['entity'])
                    states.append('FREE' if r is None else r.state)
                    jaws.append(dict(qpos=np.asarray(e['art'].get_qpos())[e['jaw_indices']].tolist(),targets=[float(j.get_drive_target()[0]) for j,_,_ in e['joints']]))
                    arm_feedback.append(dict(qpos=np.asarray(e['art'].get_qpos()).tolist(),qvel=np.asarray(e['art'].get_qvel()).tolist()))
                    from .tracking import read_arm_tracking
                    try:
                        arm_feedback[-1]['tracking']=read_arm_tracking(e['art'],getattr(self.robot,e['side']+'_arm_joints'))
                    except Exception as error:
                        # Preserve the physical failure and frame even if diagnostics fail.
                        arm_feedback[-1]['tracking_error']=str(error)
                    b=e['entity'].find_component_by_type(PhysxRigidDynamicComponent)
                    vel.append(np.r_[b.linear_velocity,b.angular_velocity].tolist())
                    s=next((s for s in reversed(c.history) if s['arm']==e['arm'] and s['step']==self._sim_step),None)
                    s=copy.deepcopy(s)
                    if s is not None:s['support_sample']=copy.deepcopy(e.get('last_support_sample'))
                    samples.append(s)
                self.factory_trace.append(dict(step=self._sim_step,phase=self.factory_phase,control_keys=list(self.factory_control_keys),
                    poses=[m.tolist() for m in poses],velocities=vel,states=states,jaws=jaws,samples=samples,arm_feedback=arm_feedback))
                if hasattr(self,'probe_output') and self._sim_step%25==0:
                    with (self.probe_output/'progress.jsonl').open('a') as f:
                        f.write(json.dumps(dict(step=self._sim_step,phase=self.factory_phase,states=states,centers=[m[:3,3].tolist() for m in poses]))+'\n')
                if getattr(self,'video_path',None) is not None and self._sim_step%25==0:self.capture_video_frame()
                if self.factory_lifecycle is not None:
                    free=[s=='FREE' for s in states]
                    no_arm=not any(self._actor_contacts_arm_gripper(getattr(self,n),'arm_'+str(i)) for n in self.BLOCKS for i in range(3))
                    self.factory_trace[-1]['no_arm_contact']=no_arm
                    evidence=self.factory_lifecycle.observe(self._sim_step,float(self.scene.get_timestep()),poses,
                        free=free,no_arm_contact=no_arm,fault=c.book.failure is not None or getattr(self,'safety_abort',False))
                    self.factory_monitor=self.factory_lifecycle.monitor
                    self.factory_observation.append(dict(step=self._sim_step,evidence=evidence,poses=[m.tolist() for m in poses],free=free,no_arm_contact=no_arm))
