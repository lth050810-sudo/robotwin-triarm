"""Fixed-layout blue/red/green stacking through the formal expert test entry.

Collection/replay require the versioned fixed-seed Panda pipeline. Policy contact
is a separate explicit opt-in capability.
All relaxed placement criteria live in this task's support package.
"""
from .task_support.stack_blocks_triarm.factory_task import FactoryProbe
from .task_support.stack_blocks_triarm.expert import play_stack
from .task_support.stack_blocks_triarm.collection_runtime import PandaCollectionMixin


class stack_blocks_triarm(PandaCollectionMixin,FactoryProbe):
    def setup_demo(self, **kwargs):
        from scripts.panda_layout import resolve, STARTS, STACK
        from copy import deepcopy
        layout=resolve(kwargs)
        if 'layout_metadata' in kwargs and kwargs['layout_metadata']!=layout:
            raise ValueError('Resolved layout differs from cache/configuration')
        self.layout_metadata=deepcopy(layout)
        self.layout_actual=None
        self.STARTS=tuple(tuple(p) for p in (STARTS if layout is None else layout['starts']))
        self.STACK_XY=tuple(STACK if layout is None else layout['stack_xy'])
        self.GOALS=(self.STACK_XY,self.STACK_XY,self.STARTS[2])
        if layout is not None:kwargs=dict(kwargs,layout_metadata=layout)
        self._collection_journal=None;self._collection_active=False
        collection=kwargs.get('panda_stack_collection_v1',False)
        if type(collection) is not bool:raise ValueError('Collection capability must be explicit boolean')
        if kwargs.get('robot_mode') != 'tri_arm':
            raise ValueError('stack_blocks_triarm requires tri_arm')
        if not collection and (kwargs.get('save_data', False) or kwargs.get('collect_data', False)):
            raise ValueError('This entry is validated for expert tests, not data collection')
        if 'policy_contact_v1' in kwargs:
            raise ValueError('Retired policy_contact_v1: use explicit Panda v2 protocol')
        enabled=kwargs.get('policy_contact_v2',False)
        if type(enabled) is not bool or (enabled and not kwargs.get('eval_mode',False)):
            raise ValueError('Policy contact capability requires explicit evaluation mode')
        if getattr(self,'_policy_contact_enabled',False):
            self._triarm_contact.invalidate()
        self._policy_contact_enabled=False
        if not collection and (not kwargs.get('need_plan', True) or (kwargs.get('eval_mode', False) and not enabled)):
            raise ValueError('Replay and policy evaluation are not validated for this task')
        self.policy_feedback_error = None
        self.task_stages = []
        self.expert_started = False
        self.expert_completed = False
        self.expert_stop_after = kwargs.get('expert_stop_after', 'full')
        for name in ('diagnostic_camera', 'video_metadata', 'probe_output', '_sort_grasp_selection',
                     'stage_observer', 'actual_lifts_m'):
            self.__dict__.pop(name, None)
        super().setup_demo(**kwargs)
        if enabled:
            from .task_support.stack_blocks_triarm.policy_contact import PolicyContactController
            self._triarm_contact=PolicyContactController(self,self._contact_profile)
            self._policy_contact_enabled=True

    def load_actors(self):
        super().load_actors()
        if self.layout_metadata is not None:
            import numpy as np
            actual=[getattr(self,'block_'+str(i)).get_pose().p.tolist() for i in range(3)]
            if not np.allclose(np.asarray(actual)[:,:2],self.layout_metadata['starts'],atol=1e-7,rtol=0):
                raise ValueError('Native scene differs from declared layout')
            self.layout_actual=dict(initial_centers_m=actual,stack_xy=list(self.STACK_XY))

    def get_obs(self):
        value=super().get_obs()
        if getattr(self,'layout_metadata',None) is not None:
            import json
            value['recording']['layout_metadata_json']=json.dumps(self.layout_metadata,sort_keys=True).encode('utf-8')
            value['recording']['layout_actual_json']=json.dumps(self.layout_actual,sort_keys=True).encode('utf-8')
        return value

    def play_once(self):
        if getattr(self,'_policy_contact_enabled',False):
            raise ValueError('Policy evaluation cannot call the expert')
        if self.expert_started:
            raise ValueError('Expert may run only once per initialized episode')
        self.expert_started = True
        try:
            play_stack(self, self.expert_stop_after)
            self.expert_completed = self.expert_stop_after == 'full'
            if getattr(self,'_collection_journal',None) is not None:
                from .task_support.stack_blocks_triarm.collection_evidence import finish_expert_segment
                finish_expert_segment(self)
            return self.info
        except BaseException:
            self.plan_success = False
            raise

    def record_stage(self, label):
        c = self._triarm_contact
        states = []
        contacts = []
        for i, name in enumerate(self.BLOCKS):
            actor = getattr(self, name)
            record = c.book.record(actor.actor)
            states.append('FREE' if record is None else record.state)
            contacts.append([self._actor_contacts_arm_gripper(actor, 'arm_'+str(j)) for j in range(3)])
        row = dict(label=label, step=self._sim_step, states=states, contacts=contacts,
                   poses=[getattr(self, n).get_pose().p.tolist() for n in self.BLOCKS],
                   action_result=getattr(self, 'last_action_result', None), safety_abort=self.safety_abort)
        self.task_stages.append(row)
        observer = getattr(self, 'stage_observer', None)
        if observer is not None: observer(row)
        if getattr(self,'_collection_journal',None) is not None:self._take_picture()
        return row

    def capture_video_frame(self):
        from .task_support.stack_blocks_triarm.recording import capture_frame
        return capture_frame(self)

    def close_env(self, *args, **kwargs):
        if getattr(self, "_policy_contact_enabled", False):
            self._triarm_contact.invalidate()
        try:
            self.finish_video()
        finally:
            super().close_env(*args, **kwargs)

    def take_action(self, action, action_type='qpos'):
        if isinstance(action, dict) and 'protocol' in action:
            if not getattr(self, '_policy_contact_enabled', False):
                raise ValueError('Policy contact capability is not enabled')
            return self._triarm_contact.apply_packet(action)
        return super().take_action(action, action_type=action_type)

    def policy_completion_feedback(self):
        import numpy as np
        arms={}
        for side in ('left','right','third'):
            try:
                actual=np.asarray(getattr(self.robot,'get_'+side+'_ee_pose')(),dtype=float)
                home=np.asarray(getattr(self.robot,side+'_original_pose'),dtype=float)
                if (actual.shape!=(7,) or home.shape!=(7,) or not np.isfinite(np.r_[actual,home]).all()
                        or min(np.linalg.norm(actual[3:]),np.linalg.norm(home[3:]))<1e-8):
                    raise ValueError('Invalid measured home feedback')
                position=float(np.linalg.norm(actual[:3]-home[:3]))
                cosine=abs(float(np.dot(actual[3:],home[3:])/(np.linalg.norm(actual[3:])*np.linalg.norm(home[3:]))))
                angle=float(2*np.arccos(np.clip(cosine,0.,1.)))
                arms[side]=dict(valid=True,position_error_m=position,rotation_error_rad=angle,
                                at_home=position<=.005 and angle<=.05)
            except Exception as error:
                arms[side]=dict(valid=False,at_home=False,error=str(error))
        return dict(physical_task_success=bool(self.check_success()),arms=arms,
                    position_tolerance_m=.005,rotation_tolerance_rad=.05,
                    all_arms_home=all(v['at_home'] for v in arms.values()))

    def policy_check_success(self):
        if not getattr(self,'_policy_contact_enabled',False):return self.check_success()
        c=self._triarm_contact
        # A packet keeps its requested timing. Episode completion is evaluated
        # after execution, separately from the unchanged physical stack predicate.
        if c._policy_scope is not None or getattr(c,'pending',None) is not None:return False
        result=self.policy_completion_feedback()
        return result['physical_task_success'] and result['all_arms_home']

    def get_policy_contact_info(self):
        if getattr(self, '_policy_contact_enabled', False):
            return self._triarm_contact.info()
        return None

    def _take_checked_triarm_controls(self, control_seq, save_freq=-1, policy=False):
        if not getattr(self, '_policy_contact_enabled', False):
            return super()._take_checked_triarm_controls(control_seq, save_freq=save_freq, policy=policy)
        c=self._triarm_contact
        if not policy or c._policy_scope is None:
            raise ValueError('Explicit policy packet execution required')
        c._policy_control=control_seq
        self.factory_control_keys=list(control_seq)
        try:
            return super()._take_checked_triarm_controls(control_seq, save_freq=save_freq, policy=True)
        finally:
            c._policy_control=None
            self.factory_control_keys=[]
