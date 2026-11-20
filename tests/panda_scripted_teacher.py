"""Teacher-only task knowledge. Never imported by the model/shared adapter."""
from copy import deepcopy
from tri_panda_policy_approach import ApproachBudget,make_settle_packets

class ScriptedTeacher:
    def __init__(self,script):
        self.script=deepcopy(script);self.cursor=0;self.last=None;self.label=None
        self.completed=[];self.approach=ApproachBudget();self.history=[]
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
        if template['kind']=='move':
            template['holding']=[];cap=obs['contact']
            for i in range(3):
                arm='arm_'+str(i)
                if cap['states'][arm]=='HELD':
                    item=dict(arm=arm,object='block_'+str(i))
                    if i in support:item['support']='table' if i==0 else 'block_'+str(i-1)
                    template['holding'].append(item);template['action'][i*8+7]=cap['gripper_targets'][arm]
        self.history.append(dict(index=len(self.history),label=self.label,payload=deepcopy(template)))
        return template
