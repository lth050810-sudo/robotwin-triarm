"""Teacher-only task knowledge. Never imported by the model/shared adapter."""
from copy import deepcopy
from tri_panda_policy_approach import ApproachBudget,make_settle_packets

class ScriptedTeacher:
    def __init__(self,script,*,geometry=None):
        self.script=deepcopy(script);self.cursor=0;self.last=None;self.label=None
        self.completed=[];self.approach=ApproachBudget(near_gap_cap=.00025);self.history=[]
        self.geometry=geometry;self.geometry_history=[]
    def choose(self,obs):
        feedback=deepcopy(obs.get('previous_result'))
        if self.last is not None:
            if feedback is None:raise ValueError('Missing feedback for previous teacher request')
            if feedback.get('safety_abort'):raise ValueError('Safety stopped teacher execution')
            previous=self.last['label']
            if previous.startswith(('approach_feedback_','approach_settle_')):
                index=int(previous.split('_')[2]);self.approach.observe(index,feedback)
                if feedback.get('accepted') and previous.startswith('approach_feedback_'):
                    v=obs['control_target'];targets={}
                    for i in range(3):targets['arm_'+str(i)]=v[i*8:i*8+7];targets['arm_'+str(i)+'_gripper']=v[i*8+7]
                    self.script[self.cursor:self.cursor]=make_settle_packets(dict(control_target=targets),index,self.approach.used[index]['attempts'])
            if feedback.get('accepted'):self.completed.append(previous)
            else:
                reason=feedback.get('reason') or {}
                if (self.last.get('kind')!='contact' or self.last['requests'][0]['op']!='begin_release'
                        or reason.get('code')!='release_approach_required'):
                    raise ValueError('Unrecoverable public rejection')
                feedback['reason']='Release needs client approach: gap_m='+str(reason['gap_m'])
                feedback['policy_contact']=dict(release_adjustment=obs['contact'].get('release_adjustment'))
                state={side+'_ee_pose':obs['ee'][i] for i,side in enumerate(('left','right','arm_2'))}
                correction=self.approach.make(int(self.last['requests'][0]['arm'][-1]),feedback,state)
                self.script[self.cursor:self.cursor]=[correction,deepcopy(self.last)]
            self.last=None
        if self.cursor==len(self.script):return None
        template=deepcopy(self.script[self.cursor]);self.last=deepcopy(template);self.cursor+=1
        self.label=template.pop('label');support=template.pop('support_arms',[])
        final_index=template.pop('_teacher_final_descent',None);geometry_audit=None
        if final_index is not None:
            if self.geometry is None:raise ValueError('Annotated final descent requires teacher geometry provider')
            from panda_teacher_geometry import final_descent
            original=deepcopy(template);snapshot=self.geometry.read(final_index,obs)
            target,geometry_audit=final_descent(final_index,obs,snapshot)
            for i in range(3):target['action'][8*i+7]=original['action'][8*i+7]
            template.update(action_type=target['action_type'],action=target['action'])
            geometry_audit.update(index=len(self.history),label=self.label,original_candidate=original)
        if template['kind']=='move':
            template['holding']=[];cap=obs['contact']
            for i in range(3):
                arm='arm_'+str(i)
                if cap['states'][arm]=='HELD':
                    item=dict(arm=arm,object='block_'+str(i))
                    if i in support:item['support']='table' if i==0 else 'block_'+str(i-1)
                    template['holding'].append(item);template['action'][i*8+7]=cap['gripper_targets'][arm]
        if geometry_audit is not None:
            geometry_audit['public_payload']=deepcopy(template);self.geometry_history.append(geometry_audit)
        self.history.append(dict(index=len(self.history),label=self.label,payload=deepcopy(template)))
        return template
