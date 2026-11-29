"""RoboFactory-style support policy scoped to this experimental cube task."""
import math
import numpy as np
from sapien.physx import PhysxRigidDynamicComponent
from .three_layer import ThreeLayerController
from .staged_cube import StagedController
from .two_layer import bearing, slow_transport
from .factory_criteria import FactorySpec, pair_geometry
from .stack_support import corners, matrix
from envs.robot.triarm_contact import ContactController, _matrix, _entity, check_pad
from envs.robot.triarm_contact_contract import SupportLease


def release_descent(gap,moved):
    """Motion target, not stack-success precision: retain original approach cap.

    At0.3mm a gravity-only drop reaches0.077m/s, below the unchanged0.1m/s
    contact envelope. Original3mm travel,0.5mm increment and1mm depth remain.
    No minimum load/force proof is required.
    """
    if not np.isfinite([gap,moved]).all() or not 0<=moved<=.003 or not -.001<=gap<=.003:
        raise ValueError('Outside original bounded release approach')
    if gap<=.0003:return None
    step=min(.0005,max(0.,gap-.0002),.003-moved)
    if step<.00001:raise ValueError('Original release descent budget exhausted')
    return step


class FactoryController(ThreeLayerController):
    def __init__(self, task, profile):
        if getattr(task, 'factory_task_version', None) != 'factory-stack-v1':
            raise ValueError('Factory support policy is task-local and requires explicit ownership')
        super().__init__(task, profile)
        self.spec = task.factory_spec
        self._callback_live_proofs = None
        self._batch_closing = None
        self._batch_holding_commands = {}

    def _dynamic_data(self, actor):
        m = matrix(_matrix(actor))
        body = actor.find_component_by_type(PhysxRigidDynamicComponent)
        if body is None:
            raise ValueError('Support is no longer a dynamic cube')
        velocity = np.r_[body.linear_velocity, body.angular_velocity]
        if not np.isfinite(velocity).all():
            raise ValueError('Nonfinite support velocity')
        return dict(matrix=m, top=float(corners(m)[:, 2].max()),
                    linear_velocity=velocity[:3].tolist(), angular_velocity=velocity[3:].tolist())

    def _base_evidence(self):
        actor = self.task.block_0.actor
        if self.book.record(actor) is not None:
            raise ValueError('Foundation is still held')
        data = self._dynamic_data(actor)
        contact = bearing(self._points(actor, _entity(self.task.table), np.eye(4)),
                          float(self.task.scene.get_timestep()))
        return dict(contact, **data)

    def _foundation(self):
        if self.foundation is None or self.foundation['entity'] is not self.task.block_0.actor:
            raise ValueError('Foundation identity unavailable or changed')
        if not any(a is self.foundation['entity'] for a in self.task.scene.get_all_actors()):
            raise ValueError('Foundation removed')
        return self._live_proof('factory_foundation', self._base_evidence)

    def _pair_data(self, lower, upper, require_relation=False):
        a, b = matrix(_matrix(lower)), matrix(_matrix(upper))
        points = self._points(upper, lower, np.eye(4))
        for p in points:
            position = np.asarray(p['local'], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('Invalid native support contact position')
        contact = bearing(points, float(self.task.scene.get_timestep()))
        geometry = pair_geometry(a, b, self.spec)
        if (require_relation or contact['near']) and not geometry['on_lower']:
            raise ValueError('Support pair is outside the dimension-scaled layer relation')
        return dict(contact, **geometry)

    def _face_evidence(self):
        return self._pair_data(self.task.block_0.actor, self.task.block_1.actor)

    def _released_pair(self):
        if not self.stack_registered or not self._upper_is_free():
            raise ValueError('Middle support is not explicitly released')
        return self._live_proof('factory_red_support', lambda: self._pair_data(
            self.task.block_0.actor, self.task.block_1.actor, True))

    def _middle_data(self):
        self._foundation()
        return dict(self._released_pair(), **self._dynamic_data(self.task.block_1.actor))

    def _middle(self):
        if self.middle is None or self.middle['entity'] is not self.task.block_1.actor:
            raise ValueError('Middle support identity unavailable or changed')
        if not any(a is self.middle['entity'] for a in self.task.scene.get_all_actors()):
            raise ValueError('Middle support removed')
        return self._live_proof('factory_middle', self._middle_data)

    def _top_evidence(self):
        return self._pair_data(self.task.block_1.actor, self.task.block_2.actor)

    def _released_top(self):
        if not self.top_registered or not self._top_is_free():
            raise ValueError('Top cube is not explicitly released')
        return self._pair_data(self.task.block_1.actor, self.task.block_2.actor, True)

    def _support(self, e, kind):
        if kind == 'pickup':
            return ContactController._support(self, e, kind)
        if kind != 'placement' or self._entry(e['entity'], e['arm']) is not e:
            raise ValueError('Unregistered placement support')
        index = e['index']
        if index == 0:
            surface = _entity(self.task.table)
            height = .740 + self.task.table_z_bias
            center = self.task.STACK_XY
            half = self.spec.goal_radius_m + self.spec.side_m
        else:
            data = self._foundation() if index == 1 else self._middle()
            surface = getattr(self.task, 'block_'+str(index-1)).actor
            height, center = data['top'], data['matrix'][:2, 3]
            half = self.spec.xy_limit_m + self.spec.side_m / math.sqrt(2) + .001
            if index == 1: self.stack_registered = True
            else: self.top_registered = True
        return SupportLease(surface, kind, height=height, center=center, half=(half, half),
                            depth_limit=self.profile['depth_m'],
                            speed_limit=self.profile['support_speed_m_s'])

    def _check_support(self, e, support, *, actual_contact_required=False):
        if support.kind == 'placement' and e['index'] in (1, 2):
            lower = getattr(self.task, 'block_'+str(e['index']-1)).actor
            if support.surface is not lower:
                raise ValueError('Wrong layer support identity')
            data = self._foundation() if e['index'] == 1 else self._middle()
            support.height = data['top']
            support.center = tuple(data['matrix'][:2, 3])
            self._pair_data(lower, e['entity'])
        return ContactController._check_support(self, e, support, actual_contact_required=actual_contact_required)

    def release_geometry(self, e):
        support = e['support']
        if support.kind != 'placement':
            return False
        m = matrix(_matrix(e['actor']))
        if e['index'] == 0:
            return bool(support.surface is _entity(self.task.table)
                        and abs(m[2, 3]-(.740+self.task.table_z_bias+self.spec.side_m/2))
                        <= self.spec.z_tolerance_m
                        and np.linalg.norm(m[:2, 3]-self.task.STACK_XY) < self.spec.goal_radius_m)
        lower = getattr(self.task, 'block_'+str(e['index']-1)).actor
        return bool(support.surface is lower and self.book.record(lower) is None
                    and pair_geometry(_matrix(lower), m, self.spec)['on_lower'])

    def begin_action(self, operation, control):
        item = self.operations.get(operation)
        if item is None or item[0] != 'release':
            return super().begin_action(operation, control)
        if self.active_action is not None:
            raise ValueError('Nested factory release')
        kind, e, generation, deadline = item
        self._entry(e['entity'], e['arm'])
        record = self.book.record(e['entity'])
        if (record is None or record.state != 'HELD' or record.generation != generation
                or self.task._sim_step > deadline):
            raise ValueError('Stale factory release authority')
        self._validate_release_control(e, control)
        self._settle_for_release(e)
        if self.task._sim_step>deadline:raise ValueError('Release expired during bounded approach')
        self._check_support(e, e['support'])  # Real force/depth checks, no invented load.
        if not self.release_geometry(e):
            raise ValueError('Release is outside the measured layer/target envelope')
        del self.operations[operation]
        self.book.release(e['entity'])
        self.active_action = (kind, e)
        self.events.append(dict(step=self.task._sim_step, event='release', arm=e['arm'],
                                generation=record.generation, policy='factory_geometry'))
        return control

    def _settle_for_release(self,e):
        from envs.utils import ArmTag
        task=self.task;start=task._sim_step;moved=0.
        reference=np.asarray(task.get_arm_pose(ArmTag(e['arm'])),dtype=float)
        for attempt in range(9):
            r=self.book.record(e['entity'])
            if r is None or r.state!='HELD' or e['support'].kind!='placement':
                raise ValueError('Release approach lost held placement authority')
            _,_,force=self._check_support(e,e['support'])
            gap=float(self._corners(e)[:,2].min())-e['support'].height
            step=release_descent(gap,moved)
            self.events.append(dict(step=task._sim_step,event='factory_release_approach',arm=e['arm'],
                gap_m=gap,force_N=force,commanded_descent_m=moved,geometry_ready=step is None))
            if step is None:return
            if attempt==8:raise ValueError('Original release approach iteration budget exhausted')
            # All three Pandas use the same bounded straight micro-motion.
            # Replanning globally for a sub-mm correction can introduce an
            # upward/nullspace excursion despite an accurate final waypoint.
            target=reference.copy();target[2]-=moved+step
            plan=self._plan_setdown(e,target,feedback=True,reference=reference,descent=moved+step)
            if plan is None or plan.get('status')!='Success':raise ValueError('Release approach planning failed')
            frames=len(plan['position'])
            if not 1<=frames<=250 or (task._sim_step-start+frames)*.004>6.:
                raise ValueError('Original release approach time/frame bound exceeded')
            moved+=step
            if task.take_dense_action({e['side']+'_arm':plan}) is False:
                raise ValueError('Guarded release approach rejected')

    def prepare_action(self, action):
        # Empty third-arm preparation must precede, rather than require, a stack.
        approach = action.args.pop('_stack_cube_approach', False)
        local = action.args.pop('_stack_cube_slow_local', False)
        if approach and local:
            raise ValueError('Conflicting empty approach timing')
        result = StagedController.prepare_action(self, action)
        if approach or local:
            if (action.arm_tag.canonical != 'arm_2' or action.action != 'move'
                    or self.active_action is not None or self._slow_approach_pending
                    or self.book.record(self.task.block_2.actor) is not None):
                raise ValueError('Invalid empty third-arm preparation')
            self._slow_approach_pending = 2 if approach else 4
        return result

    def _prepare_holding(self, control):
        if self._slow_approach_pending and self.middle is None:
            factor = self._slow_approach_pending
            self._slow_approach_pending = False
            if (self.active_action is not None or self.book.record(self.task.block_2.actor) is not None
                    or control.get('third_arm') is None
                    or any(v is not None for k, v in control.items() if k != 'third_arm')):
                raise ValueError('Invalid empty third approach control')
            result = StagedController._prepare_holding(self, control)
            return dict(result, third_arm=slow_transport(result['third_arm'], factor=factor))
        return super()._prepare_holding(control)

    def _registered_free_pairs(self):
        pairs = []
        if self.foundation is not None:
            self._foundation()
            blue, table, red = self._pair_keys()
            pairs.append((blue, table, None))
            if self.stack_registered and self._upper_is_free():
                self._released_pair(); pairs.append((red, blue, (blue, red)))
        if self.middle is not None:
            self._middle()
            if self.top_registered and self._top_is_free():
                self._released_top()
                red, green = self._top_keys(); pairs.append((green, red, (red, green)))
        return pairs

    def _contact_rows(self):
        snapshot = getattr(self, '_query_contact_snapshot', None)
        if snapshot is None:
            return super()._contact_rows()
        scene, step, rows = snapshot
        if self.task.scene is not scene or self.task._sim_step != step:
            raise ValueError('Contact query state changed')
        if rows is None:
            rows = tuple(scene.get_contacts())
            self._query_contact_snapshot = (scene, step, rows)
        return rows

    def classify_current(self, answer):
        if self._callback_live_proofs is not None:
            raise ValueError('Nested factory contact query')
        self._callback_live_proofs = {}
        self._query_contact_snapshot = (self.task.scene, self.task._sim_step, None)
        try:
            result = self._classify_grasps(answer)
            allowed = {frozenset((a, b)) for a, b, _ in self._registered_free_pairs()}
            scene, step, _ = self._query_contact_snapshot
            if self.task.scene is not scene or self.task._sim_step != step:
                raise ValueError('Contact query state changed')
            return dict(result, collisions=[p for p in result['collisions'] if frozenset(p) not in allowed])
        finally:
            self._callback_live_proofs = None
            self._query_contact_snapshot = None

    def classify_shadow(self, context, objects, answer):
        if self._callback_live_proofs is not None:
            raise ValueError('Nested factory shadow query')
        self._callback_live_proofs = {}
        try:
            result = ContactController.classify_shadow(self, context, objects, answer)
            allowed = set()
            for a, b, relation in self._registered_free_pairs():
                pair = frozenset((a, b))
                if relation and any(frozenset(p) == pair for p in answer['collisions']):
                    lower, upper = relation
                    geometry = pair_geometry(objects[lower].pose.to_transformation_matrix(),
                                             objects[upper].pose.to_transformation_matrix(), self.spec)
                    if not geometry['on_lower']:
                        raise ValueError('Predicted stack relation is invalid')
                allowed.add(pair)
            return dict(result, collisions=[p for p in result['collisions'] if frozenset(p) not in allowed])
        finally:
            self._callback_live_proofs = None

    # Grasp enforcement retained verbatim; only release stability uses the local geometry policy.
    def _classify_grasps(self,answer):
        from mplib.sapien_utils.conversion import convert_object_name
        task=self.task;dt=float(task.scene.get_timestep());evidence={};summaries=[]
        if not math.isfinite(dt) or abs(dt-.004)>1e-9:raise ValueError('Uncalibrated contact timestep')
        for e in self.active_entries():
            self._verify_drive_properties(e)
            r=e['record'];entity=e['entity'];matrix=_matrix(e['actor']);anchor=_matrix(e['anchor'].entity)
            relative=np.linalg.inv(anchor)@matrix
            jaw_velocity=np.asarray(e['art'].get_qvel())[e['jaw_indices']]
            sample=dict(step=task._sim_step,arm=e['arm'],state=r.state,object_matrix=matrix.tolist(),anchor_matrix=anchor.tolist(),
                        jaw_qpos=np.asarray(e['art'].get_qpos())[e['jaw_indices']].tolist(),jaw_qvel=jaw_velocity.tolist(),
                        jaw_targets=[float(j.get_drive_target()[0]) for j,_,_ in e['joints']],
                        drive_limits=[j.get_force_limit() for j,_,_ in e['joints']])
            self.last_sample=sample
            if not self.history or (self.history[-1]['step'],self.history[-1]['arm'])!=(task._sim_step,e['arm']):
                self.history.append(sample)
                if len(self.history)>200:self.history.pop(0)
            if not np.isfinite(jaw_velocity).all():raise ValueError('Invalid measured jaw velocity')
            if r.state=='CLOSING' and np.max(np.abs(jaw_velocity))>self.MAX_CLOSING_JAW_SPEED_M_S:
                raise ValueError('Actual closing jaw speed exceeds calibrated envelope')
            results=[]
            for index,finger in enumerate(e['fingers']):
                points=self.finger_contact_points(finger.entity,entity)
                try:
                    metric=check_pad(points,self.profile['pads'][e['index']][index],dt=dt,
                                     force_limit=self.profile['force_N'],depth_limit=self.profile['depth_m'])
                except ValueError as error:
                    sample['invalid_finger']=dict(index=index,error=str(error),
                        force_N=sum(float(np.linalg.norm(p['impulse'])/dt) for p in points),
                        points=[{k:np.asarray(v).tolist() for k,v in p.items()} for p in points])
                    raise
                evidence[frozenset((e['key'],e['finger_keys'][index]))]=metric['contact']
                results.append(metric)
            sample['fingers']=results
            bilateral=bool(all(p['loaded'] for p in results));separated=bool(not any(p['contact'] for p in results))
            stable=True
            if e['previous_relative'] is not None:
                change=np.linalg.inv(e['previous_relative'])@relative
                stable=bool(np.linalg.norm(change[:3,3])<=self.profile['step_slip_m'] and
                            math.acos(float(np.clip((np.trace(change[:3,:3])-1)/2,-1,1)))<=self.profile['step_turn_rad'])
            if r.state=='CLOSING':
                if np.linalg.norm(matrix[:3,3]-e['initial'][:3,3])>self.profile['closing_displacement_m']:
                    raise ValueError('Closing displaced the target beyond its bound')
                if any(p['loaded'] for p in results) and not bilateral:
                    if e['unilateral_since'] is None:e['unilateral_since']=task._sim_step
                    if (task._sim_step-e['unilateral_since'])*dt>self.profile['unilateral_seconds']:raise ValueError('One-sided contact timeout')
                elif bilateral:e['unilateral_since']=None
            if r.state=='HELD' and e['relative'] is not None:
                slip=np.linalg.inv(e['relative'])@relative
                angle=math.acos(float(np.clip((np.trace(slip[:3,:3])-1)/2,-1,1)))
                slip_distance=float(np.linalg.norm(slip[:3,3]));sample.update(slip_m=slip_distance,turn_rad=angle)
                if slip_distance>self.profile['slip_m'] or angle>self.profile['turn_rad']:
                    raise ValueError(f'Held object slipped or rotated outside its bound: slip_m={slip_distance:.8f}, turn_rad={angle:.8f}')
                if not bilateral:
                    if e['lost_since'] is None:e['lost_since']=task._sim_step
                    if (task._sim_step-e['lost_since'])*dt>self.profile['lost_contact_seconds']:raise ValueError('Held contact lost')
                else:e['lost_since']=None
            support=e['support'];actual_contact,allowed,force=self._check_support(e,support)
            evidence[frozenset((e['key'],convert_object_name(support.surface)))]=allowed
            previous_state=r.state
            if task._sim_step>e['last_step']:
                state=self.book.observe(entity,step=task._sim_step,dt=dt,bilateral=bilateral,separated=separated,
                                        stable=stable if r.state!='RELEASING' else bool(self.release_geometry(e)))
                e['previous_relative']=relative;e['last_step']=task._sim_step
                if state=='HELD' and previous_state=='CLOSING':
                    e['relative']=relative.copy()
                    self.events.append(dict(step=task._sim_step,event='HELD',arm=e['arm'],holding_drive_force_N=e['expected_drive_force']))
                if state=='FREE':
                    for j,k,d,f,mode in e['saved_drives']:j.set_drive_property(k,d,force_limit=f,mode=mode)
                    self.events.append(dict(step=task._sim_step,event='FREE',arm=e['arm']))
            summaries.append(dict(arm=e['arm'],state=r.state,fingers=results,support_force_N=force))
        collisions=[]
        for pair in answer['collisions']:
            key=frozenset(pair)
            if key not in evidence:collisions.append(pair)
            elif not evidence[key]:raise ValueError('Native collision has no valid controlled-contact evidence: '+str(pair))
        self.last_evidence=summaries
        return dict(answer,collisions=collisions)

