"""Public-feedback test client, cumulative target accounting with tracking bounds."""
import math

def make_settle_packets(info,index,attempt):
 if type(index) is not int or not 0<=index<3 or type(attempt) is not int or attempt<1:
  raise ValueError('Invalid release settle identity')
 try:
  targets=info['control_target'];action=[]
  for i in range(3):
   q=list(map(float,targets[f'arm_{i}']));g=float(targets[f'arm_{i}_gripper'])
   if len(q)!=7 or not all(map(math.isfinite,q)) or not math.isfinite(g) or not 0<=g<=1:
    raise ValueError('Invalid applied Panda targets')
   action.extend(q+[g])
 except (KeyError,TypeError) as error:raise ValueError('Missing applied target feedback') from error
 return [dict(kind='move',action_type='qpos',action=list(action),holding=[],support_arms=list(range(index+1)),
              label=f'approach_settle_{index}_{attempt}_{part}') for part in range(2)]

class ApproachBudget:
 def __init__(self,*,near_gap_cap=.0005):
  if not math.isfinite(near_gap_cap) or not 0<near_gap_cap<=.0005:raise ValueError('Invalid conservative near-gap increment cap')
  self.near_gap_cap=near_gap_cap;self.used={};self.history=[]
 def make(self,index,feedback,state):
  prefix='Release needs client approach: gap_m='
  if (feedback.get('accepted') is not False or feedback.get('safety_abort') or feedback.get('executed_steps')!=0
      or not isinstance(feedback.get('reason'),str) or not feedback['reason'].startswith(prefix)):
   raise ValueError('Only recover a zero-step release geometry rejection')
  gap=float(feedback['reason'][len(prefix):]);now=float(feedback['sim_time'])
  if not math.isfinite(gap) or not .0003<gap<=.003 or not math.isfinite(now):raise ValueError('Outside original approach envelope')
  b=self.used.setdefault(index,dict(moved=0.,attempts=0,start=now))
  if b['attempts']>=8 or now-b['start']>=6.:raise ValueError('Original approach budget exhausted')
  cap=feedback.get('policy_contact',{}).get('release_adjustment')
  if cap is not None:
   if cap.get('arm')!='arm_'+str(index):raise ValueError('Release adjustment arm mismatch')
   try:poses=[list(map(float,cap['current_ee_poses'][s])) for s in ('left','right','arm_2')]
   except (KeyError,TypeError,ValueError) as error:raise ValueError('Invalid release precision feedback') from error
   reference=list(map(float,cap['reference_pose']))
   if len(reference)!=7 or not all(map(math.isfinite,reference)):raise ValueError('Invalid release reference')
  else:
   try:poses=[list(map(float,state[s+'_ee_pose'])) for s in ('left','right','arm_2')]
   except (KeyError,TypeError,ValueError) as error:raise ValueError('Invalid measured pose') from error
   reference=list(poses[index])
  if any(len(q)!=7 or not all(map(math.isfinite,q)) for q in poses):raise ValueError('Invalid measured pose')
  reference=b.setdefault('reference',reference);previous=reference[2]-b['moved']
  pending=poses[index][2]-previous
  # Both adjacent command increment and target distance from live feedback are
  # bounded by0.5mm. Existing tracking error also consumes safe geometric gap.
  room=min(.0005-pending,gap-.0001-pending)
  if room < -1e-12:raise ValueError('Existing target exceeds current safe approach envelope')
  step=min(self.near_gap_cap if gap<.001 else .0005,max(0.,room),.003-b['moved'])
  if step<.00001:
   step=0.
   if pending<=.00001:raise ValueError('Original approach budget exhausted')
  moved=b['moved']+step;target=list(reference);target[2]-=moved
  tracking=poses[index][2]-target[2]
  if not -1e-12<=tracking<=min(.0005,gap-.0001)+1e-12:raise ValueError('Unsafe tracking-corrected target')
  record=dict(index=index,reference=list(reference),measured=list(poses[index]),previous_target_z=previous,
              target=list(target),increment_m=step,cumulative_m=moved,tracking_m=tracking,gap_m=gap)
  b['moved']=moved;b['attempts']+=1;b['attempt_frames']=0;self.history.append(record);poses[index]=target
  action=[]
  for pose in poses:action.extend(pose+[1.])
  return dict(kind='move',action_type='ee',action=action,holding=[],support_arms=list(range(index+1)),
              label='approach_feedback_'+str(index)+'_'+str(b['attempts']))
 def observe(self,index,feedback):
  b=self.used[index]
  b['attempt_frames']=b.get('attempt_frames',0)+feedback['executed_steps']
  if b['attempt_frames']>250 or feedback['sim_time']-b['start']>6.:
   raise ValueError('Original approach frame/time bound exceeded')
