"""Explicit phase-batched expert contacts; legacy controller remains unchanged."""
import hashlib,json
import numpy as np
from .triarm_contact import ContactController,SIDES

def _seal(control):
    def encode(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError('Unknown control value')
    return hashlib.sha256(json.dumps(control,sort_keys=True,allow_nan=False,default=encode).encode()).hexdigest()

class ParallelContactController(ContactController):
    def __init__(self,task,profile):
        super().__init__(task,profile)
        self._group_open=False;self._group_actions=[];self._group_seal=None;self._group_holding={}
        self._release_ready=False
        self._group_consumed=False

    def begin_group(self,operations,control):
        if self._group_open or self.active_action is not None:raise ValueError('Nested contact group')
        self.book._context(self.task.scene,self.task.ep_num)
        if len(set(operations))!=len(operations):raise ValueError('Duplicate contact operation')
        allowed={s+'_'+kind for s in SIDES for kind in ('arm','gripper')}
        if not isinstance(control,dict) or set(control)-allowed:raise ValueError('Unknown group controls')
        items=[self.operations.get(op) for op in operations]
        if any(item is None for item in items):raise ValueError('Invalid or replayed contact operation')
        if len({item[1]['side'] for item in items})!=len(items):raise ValueError('Duplicate group arm')
        kinds={item[0] for item in items}
        if len(kinds)>1:raise ValueError('Parallel phases must use the same contact operation kind')
        sides={item[1]['side'] for item in items}
        if items:
            expected={s+('_gripper' if next(iter(kinds)) in ('closing','release') else '_arm') for s in sides}
            if {k for k,v in control.items() if v is not None}!=expected:
                raise ValueError('Contact group contains unrelated or missing motion')
        elif any(v is not None for k,v in control.items() if k.endswith('_gripper')):
            raise ValueError('External gripper update needs a fresh contact operation')
        self._group_actions=[];self._group_holding={};result=dict(control)
        try:
            # Complete all bounded support approaches while every object is
            # still HELD. Only then issue simultaneous RELEASING transitions.
            if kinds=={'release'}:
                for _,e,token,deadline in items:
                    self._entry(e['entity'],e['arm']);r=self.book.record(e['entity'])
                    if r is None or r.state!='HELD' or r.generation!=token or self.task._sim_step>deadline:
                        raise ValueError('Stale parallel release')
                    self._validate_release_control(e,{e['side']+'_gripper':control[e['side']+'_gripper']})
                    if e['support'].kind!='placement':raise ValueError('Release requires registered support')
                for _,e,_,_ in items:super()._approach_support(e)
                self._release_ready=True
            if not items:
                result=self._prepare_holding(result)
                if self.active_action is not None:self._group_actions.append(self.active_action)
                self.active_action=None
            for op,item in zip(operations,items):
                side=item[1]['side'];subset={k:v for k,v in control.items() if k in (side+'_arm',side+'_gripper')}
                self.active_action=None
                prepared=super().begin_action(op,subset)
                result.update(prepared)
                if self.active_action is not None:self._group_actions.append(self.active_action)
                self.active_action=None
            self._release_ready=False;self._group_seal=_seal(result);self._group_open=True;self._group_consumed=False
            return result
        except Exception:
            self.fault('Parallel contact initialization failed');raise

    def _approach_support(self,e):
        if not self._release_ready:return super()._approach_support(e)
        actual,allowed,force=self._check_support(e,e['support'])
        if not actual or not allowed or force<=.05:raise ValueError('Parallel release support changed')

    def _prepare_holding(self,control):
        result=dict(control)
        for e in self.active_entries():
            if not e.get('holding_pending') or result.get(e['side']+'_arm') is None:continue
            self._holding_command=None
            subset={k:v for k,v in result.items() if k in (e['side']+'_arm',e['side']+'_gripper')}
            prepared=super()._prepare_holding(subset)
            result.update(prepared)
            if self._holding_command is not None:
                key,command=self._holding_command;self._group_holding[key]=command
        return result

    def validate_controls(self,control,policy):
        if not self._group_open:return super().validate_controls(control,policy)
        if policy:raise ValueError('Policy contact authority is not enabled')
        if self._group_consumed:raise ValueError('Parallel execution permission already consumed')
        if self.book.failure is not None or _seal(control)!=self._group_seal:
            raise ValueError('Parallel contact stream changed or faulted')
        self.active_entries()  # Fresh scene, identity, generation and state checks.
        self._group_consumed=True

    def finish_group(self,success):
        actions=list(self._group_actions)
        self._group_open=False;self._group_actions=[];self._group_seal=None;self._group_holding={};self._group_consumed=False
        if not success:self.fault('Parallel execution failed');return
        try:
            for action in actions:
                self.active_action=action;super().finish_action(True)
        except Exception:
            self.fault('Parallel contact completion failed');raise

    def fault(self,reason):
        self._group_open=False;self._group_actions=[];self._group_seal=None;self._group_holding={};self._release_ready=False;self._group_consumed=False
        return super().fault(reason)
