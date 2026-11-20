"""Task-local multi-arm orchestration; the production executor remains in charge."""
import numpy as np
import copy,hashlib,json
from .factory_contact import FactoryController
from envs.robot.triarm_contact import ContactController
from .staged_cube import validate_preparation, contact_jaws, centering_offset
from .settling import settling_elapsed

SIDES = ('left', 'right', 'third')

def control_digest(control):
    def plain(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [plain(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(plain(control),sort_keys=True,allow_nan=False).encode()).hexdigest()


def synchronize_paths(plans):
    if set(plans) != {s+'_arm' for s in SIDES}:
        raise ValueError('Synchronized lift requires all three arm plans')
    paths = {}
    for key, plan in plans.items():
        q = np.asarray(plan['position'], dtype=float)
        if plan.get('status') != 'Success' or q.ndim != 2 or not 3 <= len(q) <= 2500 or not np.isfinite(q).all():
            raise ValueError('Invalid synchronized path')
        paths[key] = q
    n = max(map(len, paths.values())); result = {}
    for key, q in paths.items():
        # Stretch only: no arm is accelerated to match a shorter plan.
        grid = np.linspace(0, len(q)-1, n)
        position = np.column_stack([np.interp(grid, np.arange(len(q)), q[:,j]) for j in range(q.shape[1])])
        velocity = np.gradient(position, .004, axis=0); velocity[[0,-1]] = 0.
        result[key] = dict(plans[key], position=position, velocity=velocity)
    return result


def feedback_batch(streams, execute, observe):
    keys = [s+'_gripper' for s in SIDES]
    if set(streams) != set(keys):raise ValueError('Batch closure requires exactly three grippers')
    for grip in streams.values():
        a = np.asarray(grip['result'], dtype=float)
        if grip['num_step'] != 300 or a.shape != (300,) or not np.isfinite(a).all():
            raise ValueError('Uncalibrated batch closure')
    held = [None]*3; frozen = [None]*3
    for tick in range(300):
        evidence = observe()
        if len(evidence) != 3:raise ValueError('Missing grasp evidence')
        for i,(state,target) in enumerate(evidence):
            if state not in ('CLOSING','HELD') or not np.isfinite(target):raise ValueError('Synchronized grasp lost authority')
            if held[i] is not None and state != 'HELD':raise ValueError('Synchronized grasp lost held object')
            if state == 'HELD' and held[i] is None:held[i]=tick;frozen[i]=float(target)
        if all(v is not None for v in held):return dict(success=True,steps=tick,held_frames=held)
        part = {key:dict(result=[frozen[i] if frozen[i] is not None else streams[key]['result'][tick]],num_step=1,per_step=0.)
                for i,key in enumerate(keys)}
        if execute(part) is False:return dict(success=False,steps=tick,held_frames=held)
    evidence = observe()
    for i,(state,target) in enumerate(evidence):
        if state == 'HELD' and held[i] is None:held[i]=300
    return dict(success=all(s=='HELD' for s,_ in evidence),steps=300,held_frames=held)


class FactoryBatchController(FactoryController):
    def capture_contact_frames(self):
        super().capture_contact_frames()
        journal=getattr(self.task,'_collection_journal',None)
        if journal is not None:journal.before_step()

    def _move_centering(self,e,target):
        journal=getattr(self.task,'_collection_journal',None)
        if journal is None:return super()._move_centering(e,target)
        if journal.feedback_scope:raise ValueError('Nested collection feedback planning')
        journal.feedback_scope=True
        try:return super()._move_centering(e,target)
        finally:journal.feedback_scope=False

    def _plan_setdown(self,e,target,feedback=False,reference=None,descent=None):
        journal=getattr(self.task,'_collection_journal',None)
        if journal is None:return super()._plan_setdown(e,target,feedback=feedback,reference=reference,descent=descent)
        from envs.robot.triarm_contact_motion import plan_setdown
        # This primitive starts from measured qpos. Never consume an old local
        # path or shift the ordinary cached CuRobo-path cursor for a correction.
        plan=plan_setdown(self.task,e,target,feedback=feedback,reference=reference,descent=descent,recorded_plan=None)
        journal.record_adaptive(e['side'],'feedback_setdown' if feedback else 'local_setdown',
                                target,plan,reference=reference,descent=descent)
        self.events.append(dict(step=self.task._sim_step,event='local_setdown_plan',arm=e['arm'],
                                feedback=feedback,frames=len(plan['position'])))
        return self._retime_setdown(e,target,plan,feedback=feedback)

    def __init__(self,*args):
        super().__init__(*args)
        self._batch_mode=None;self._batch_commands={};self._batch_entries=[]
        self._batch_streams=None;self._batch_cursor=0;self._motion_digest=None
        self._prepared_batch={}

    def prepare_closing(self, operation):
        """Settle/recenter while ALL jaws remain open; do not consume authority."""
        item = self.operations.get(operation)
        if item is None:raise ValueError('Missing prepared grasp token')
        e = item[1]; key = e['side']+'_gripper'
        validate_preparation(self,item,{key:dict(num_step=300)})
        cumulative = np.zeros(3); nominal = None
        for attempt in range(3):
            elapsed=0.;start=self.task._sim_step
            for _ in range(250):
                if self.task._sim_step>=item[3]:raise ValueError('Grasp preparation expired')
                self.task._step_scene()
                elapsed=settling_elapsed(elapsed,e['anchor'].linear_velocity,e['anchor'].angular_velocity,float(self.task.scene.get_timestep()))
                if elapsed>=.1-1e-10:break
            else:raise ValueError('Anchor failed to settle before simultaneous closure')
            contacts,evidence=contact_jaws(self,e)
            self.events.append(dict(step=self.task._sim_step,event='factory_open_settled',arm=e['arm'],steps=self.task._sim_step-start))
            if np.ptp(contacts)<=.001:break
            if attempt==2:raise ValueError('Cube centering did not converge')
            delta=centering_offset(contacts,evidence);cumulative+=delta
            if np.linalg.norm(cumulative)>.0015:raise ValueError('Cumulative centering exceeds original1.5mm')
            if nominal is None:
                journal=getattr(self.task,'_collection_journal',None)
                chosen=(journal.selected_grasp(e['arm']) if journal is not None else
                        next(row for row in reversed(self.task.candidate_evidence) if row['arm']==e['arm'] and row['accepted']))
                nominal=np.asarray(chosen['grasp'],dtype=float)
            target=nominal.copy();target[:3]+=cumulative
            if not self._move_centering(e,target):raise ValueError('Guarded centering rejected')
        scale=getattr(self.task.robot,e['side']+'_gripper_scale')
        start=float(e['joints'][0][0].get_drive_target()[0])
        stream=self._closing_targets(e,start,contacts,scale)
        prepared=dict(operation=operation,entry=e,stream=((stream-scale[0])/(scale[1]-scale[0])).tolist(),geometry=evidence)
        self._prepared_batch[operation]=(e,control_digest(dict(stream=prepared['stream'],geometry=evidence)))
        return prepared

    def begin_batch_closing(self, prepared):
        if self._batch_mode is not None or self.active_action is not None or self.active_entries():
            raise ValueError('Concurrent grasp requires idle empty task')
        if len(prepared)!=3 or {p['entry']['side'] for p in prepared}!=set(SIDES):
            raise ValueError('Concurrent grasp needs each registered arm once')
        if len({p['operation'] for p in prepared})!=3:raise ValueError('Repeated prepared grasp operation')
        for p in prepared:
            sealed=self._prepared_batch.get(p['operation']);item=self.operations.get(p['operation'])
            if (sealed is None or item is None or item[1] is not p['entry'] or sealed[0] is not p['entry']
                    or control_digest(dict(stream=p['stream'],geometry=p['geometry']))!=sealed[1]):
                raise ValueError('Prepared grasp entry or calibrated stream was changed')
        prepared=sorted(prepared,key=lambda p:SIDES.index(p['entry']['side']))
        start=self.task._sim_step;streams={}
        try:
            # No scene step occurs in this loop. All three contact records
            # are armed at precisely the same physical timestamp.
            for p in prepared:
                e=p['entry'];key=e['side']+'_gripper'
                self._prepared_batch.pop(p['operation'])
                result=ContactController.begin_action(self,p['operation'],{key:dict(num_step=300)})
                if self.task._sim_step!=start:raise ValueError('Unexpected physics during batch authorization')
                self.active_action=None
                e['cube_transport_hold']=False
                streams[key]=dict(result[key],result=p['stream'])
            self._batch_mode='closing';self._batch_entries=[p['entry'] for p in prepared]
            self._batch_streams=copy.deepcopy(streams);self._batch_cursor=0
            self.events.append(dict(step=start,event='factory_sync_closing_start',arms=[e['arm'] for e in self._batch_entries],geometry=[p['geometry'] for p in prepared]))
            return streams
        except Exception:
            self.fault('Batch closure initialization failed');raise

    def execute_batch_part(self, part):
        if self._batch_mode not in ('closing','prelift','secure','lift'):raise ValueError('No scoped batch authority')
        if self._batch_mode=='closing':
            if set(part)!={s+'_gripper' for s in SIDES} or self._batch_cursor>=300:
                raise ValueError('Batch closure channel/cursor mismatch')
            for e in self._batch_entries:
                key=e['side']+'_gripper';r=self.book.record(e['entity'])
                if r is None or r.state not in ('CLOSING','HELD'):raise ValueError('Batch grasp state lost')
                target=(self.task.robot.get_gripper_target(e['arm']) if r.state=='HELD'
                        else self._batch_streams[key]['result'][self._batch_cursor])
                command=part[key];values=np.asarray(command.get('result'),dtype=float)
                if (set(command)!={'result','num_step','per_step'} or command['num_step']!=1 or command['per_step']!=0.
                        or values.shape!=(1,) or not np.isfinite(values).all() or abs(values[0]-target)>1e-12):
                    raise ValueError('Batch closure differs from prepared target or verified hold')
        else:
            if set(part)!={s+suffix for s in SIDES for suffix in ('_arm','_gripper')} or control_digest(part)!=self._motion_digest:
                raise ValueError('Synchronized motion differs from sealed six-channel plan')
            # Consume once before execution; failed plans cannot be replayed.
            self._motion_digest=None
        self._batch_commands={k:v for k,v in part.items() if k.endswith('_gripper')}
        try:
            result=self.task.take_dense_action(part)
            if self._batch_mode=='closing' and result is not False:self._batch_cursor+=1
            return result
        finally:self._batch_commands={}

    def finish_batch(self, success):
        mode=self._batch_mode;self._batch_mode=None;self._batch_commands={}
        if not success:self.fault('Synchronized action rejected');return
        if mode=='closing':
            for e in self._batch_entries:
                self.book.finish_close(e['entity']);e['holding_pending']=True
        self.events.append(dict(step=self.task._sim_step,event='factory_sync_finished',mode=mode))

    def validate_controls(self, control, policy):
        if self._batch_mode is None:return super().validate_controls(control,policy)
        if policy:raise ValueError('Policy cannot use expert batch contact authority')
        active=self.active_entries()
        if len(active)!=3 or {id(e) for e in active}!={id(e) for e in self._batch_entries}:raise ValueError('Batch grasp membership changed')
        for e in active:
            if self.book.record(e['entity']).state not in (('CLOSING','HELD') if self._batch_mode=='closing' else ('HELD',)):
                raise ValueError('Batch lost required grasp state')
        if self._batch_mode=='closing' and set(control)!={s+'_gripper' for s in SIDES}:
            raise ValueError('Closing cannot move arms or omit a gripper')
        for key,value in control.items():
            if key.endswith('_gripper') and value is not self._batch_commands.get(key):
                raise ValueError('Unsealed batch gripper command')
        # Original policy/active-record enforcement for all remaining channels.
        ContactController.validate_controls(self,{k:v for k,v in control.items() if not k.endswith('_gripper')},False)

    def begin_batch_motion(self, plans, mode):
        if mode not in ('prelift','secure','lift') or self._batch_mode is not None or self.active_action is not None:
            raise ValueError('Invalid synchronized motion scope')
        plans=synchronize_paths(plans);entries=sorted(self.active_entries(),key=lambda e:e['index'])
        if len(entries)!=3 or any(e['record'].state!='HELD' for e in entries):raise ValueError('All cubes must actually be held')
        result=dict(plans)
        for e in entries:
            q=np.asarray(e['art'].get_qpos())[e['jaw_indices']]
            targets=np.array([j.get_drive_target()[0] for j,_,_ in e['joints']]);scale=getattr(self.task.robot,e['side']+'_gripper_scale')
            if not np.isfinite(np.r_[q,targets]).all() or abs(q[0]-q[1])>.001 or abs(targets[0]-targets[1])>1e-8 or not max(0.,scale[0])<targets[0]<q.min():
                raise ValueError('Invalid measured synchronized hold target')
            values=targets[:1]
            if mode=='secure':
                if e['support'].kind!='pickup' or e.get('cube_transport_hold') or float(self._corners(e)[:,2].min())<=e['support'].height+e['support'].depth_limit:
                    raise ValueError('Secure hold requires actual airborne pickup')
                final=float(q.mean()-.002)
                if not max(0.,scale[0])<final<targets[0]:raise ValueError('Invalid original secure compression')
                frames=int(np.ceil((targets[0]-final)/(.003*.004)))+1
                if frames>len(plans[e['side']+'_arm']['position']):raise ValueError('Secure hold exceeds original frame window')
                values=np.linspace(targets[0],final,frames)
                self._set_holding_force(e);e['cube_transport_hold']=True
            e['holding_pending']=False
            result[e['side']+'_gripper']=dict(result=((values-scale[0])/(scale[1]-scale[0])).tolist(),num_step=len(values),per_step=0.)
            self.events.append(dict(step=self.task._sim_step,event='factory_sync_hold',arm=e['arm'],mode=mode,first_m=float(values[0]),last_m=float(values[-1]),drive_force_N=e['expected_drive_force']))
        self._batch_entries=entries;self._batch_mode=mode
        self._motion_digest=control_digest(result)
        return result

    def fault(self,reason):
        self._batch_mode=None;self._batch_commands={}
        return super().fault(reason)
