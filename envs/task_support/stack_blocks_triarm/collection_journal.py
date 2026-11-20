"""Task-local command lineage. Contact tokens and leases are never serialized."""
from copy import deepcopy
from .collection_contract import ReplayCursor,build_contract,digest,plain,_control,_plan,_pose
from .collection_recording import StepJournal,read_snapshot


class CollectionJournal:
    def __init__(self,task,args,runtime,*,contract=None,snapshot_reader=read_snapshot):
        self.task=task;self.args=deepcopy(args);self.runtime=deepcopy(runtime)
        if (task.need_plan is False)!=(contract is not None):raise ValueError('Missing or unexpected Panda replay contract')
        self.cursor=None if contract is None else ReplayCursor(contract)
        self.source_contract_sha256=None if contract is None else contract['sha256']
        self.steps=StepJournal(task,reader=snapshot_reader)
        self.planned_calls=[];self.adaptive_calls=[];self.grasps=[];self.controls=[];self.lineage=[]
        self.pending_plans=[];self.pending_adaptive=[];self.active_control=None
        self.failures=[];self.feedback_scope=False;self.completed=False;self.physical_proof=None

    def record_plan(self,side,index,target,constraint,plan):
        _plan(plan);_pose(target)
        row=dict(side=side,index=index,kind='pose',phase=self.task.factory_phase,
                 target=plain(target),constraint=plain(constraint),plan_sha256=digest(plan))
        requested=deepcopy(row)
        if self.cursor is not None:
            row=self.cursor.plan(side,row['phase'],index,'pose',plan)
            if row['constraint']!=plain(constraint):raise ValueError('Cached constraint request changed')
        number=len(self.planned_calls)
        self.planned_calls.append(deepcopy(row));self.pending_plans.append(number)
        self.lineage.append(dict(kind='nominal',index=number,requested_target=requested['target'],
                                 commanded_target=row['target'],plan_sha256=row['plan_sha256']))

    def record_adaptive(self,side,kind,target,plan,*,reference=None,descent=None):
        _plan(plan);_pose(target);cached=None
        if self.cursor is not None and kind=='local_setdown':
            cached=self.cursor.local_setdown(side,self.task.factory_phase)
        number=len(self.adaptive_calls)
        row=dict(sequence=number,side=side,phase=self.task.factory_phase,kind=kind,
                 target=plain(target),reference=plain(reference),descent=descent,
                 plan=plain(plan),plan_sha256=digest(plan))
        self.adaptive_calls.append(deepcopy(row));self.pending_adaptive.append(number)
        self.lineage.append(dict(kind='regenerated_from_measured_state',index=number,
                                 cached_primitive_sha256=None if cached is None else digest(cached),
                                 requested_target=plain(target),actual_plan_sha256=row['plan_sha256']))

    def select_grasp(self,arm,pre_dis,target_dis,*,pre=None,grasp=None):
        if any(r['arm']==arm for r in self.grasps):raise ValueError('Repeated grasp command selection')
        if self.cursor is None:
            _pose(pre);_pose(grasp)
            row=dict(arm=arm,pre_dis=pre_dis,target_dis=target_dis,pre=plain(pre),grasp=plain(grasp))
        else:row=self.cursor.grasp(arm,pre_dis,target_dis)
        self.grasps.append(deepcopy(row));return deepcopy(row)

    def selected_grasp(self,arm):
        rows=[r for r in self.grasps if r['arm']==arm]
        if len(rows)!=1:raise ValueError('Missing selected grasp command')
        return deepcopy(rows[0])

    def begin_control(self,control):
        if self.active_control is not None:raise ValueError('Nested collection control')
        control=plain({k:v for k,v in control.items() if v is not None});_control(control)
        index=len(self.controls)
        # Direct expert packets include opening/closing as well as holds.
        # Their complete commands are recorded; do not call all of them holds.
        origin='feedback_regenerated' if self.pending_adaptive else ('cached_nominal' if self.pending_plans else 'expert_checked')
        self.controls.append(dict(sequence=index,phase=self.task.factory_phase,start_step=self.task._sim_step,
                                 end_step=self.task._sim_step,origin=origin,plan_refs=self.pending_plans,
                                 adaptive_refs=self.pending_adaptive,control=deepcopy(control)))
        self.pending_plans=[];self.pending_adaptive=[];self.active_control=index

    def end_control(self,success,error=None):
        if self.active_control is None:raise ValueError('No collection control to finish')
        row=self.controls[self.active_control];row['end_step']=self.task._sim_step
        if not success:self.failures.append(dict(control=self.active_control,error=error or 'Executor rejected control'))
        self.active_control=None

    def before_step(self):self.steps.before_step(self.active_control)

    def after_step(self,rejected=False):self.steps.after_step(rejected=rejected)

    def assert_finished(self):
        if (self.active_control is not None or self.pending_plans or self.pending_adaptive or self.failures
                or self.steps.pending is not None or self.steps.last_step!=self.task._sim_step
                or any(r['rejected'] for r in self.steps.frames)):
            raise ValueError('Incomplete or failed collection command journal')
        if self.cursor is not None:self.cursor.finish()

    def contract(self):
        self.assert_finished()
        if not self.completed or self.physical_proof is None:raise ValueError('Independent physical evidence is required')
        paths={s+'_joint_path':getattr(self.task,s+'_joint_path') for s in ('left','right','third')}
        journal=dict(planned_calls=self.planned_calls,adaptive_calls=self.adaptive_calls,grasps=self.grasps,
                     controls=self.controls,stages=self.task.task_stages,contact_events=self.task._triarm_contact.events,
                     completed=True)
        return build_contract(self.args,paths,journal,runtime=self.runtime,dt=float(self.task.scene.get_timestep()))
