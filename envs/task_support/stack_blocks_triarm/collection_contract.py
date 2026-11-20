"""Versioned Panda command cache; saved contacts are evidence, never authority."""
from copy import deepcopy
import hashlib,json,math,struct
from scripts.robot_identity import validate_metadata

SIDES=('left','right','third')
STAGES=('initial','grippers_opened',*(f'arm_{i}_approached' for i in range(3)),
        'all_open_ready','all_grasped','sync_prelift','sync_secure','sync_lift','green_waiting',
        'arm_0_released','arm_0_retreated','arm_0_home','arm_1_released','arm_1_retreated','arm_1_home',
        'top_transfer','top_staging','arm_2_released','arm_2_retreated','arm_2_home','released_observed')
VERSION='panda_stack_command_cache_v1'
FIELDS={'format','seed','robot_metadata','configuration_sha256','runtime','dt','planned_calls',
        'grasps','stages','contact_events','controls','adaptive_calls','completed','sha256'}


def plain(value):
    if hasattr(value,'tolist'):return plain(value.tolist())
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _require(ok,message):
    if not ok:raise ValueError(message)


def configuration(args):
    excluded={'save_path','need_plan','save_data','collect_data','now_ep_num','panda_stack_v1',
              *(s+'_joint_path' for s in SIDES)}
    return {k:v for k,v in args.items() if k not in excluded}


def _identity(args):
    _require(args.get('task_name')=='stack_blocks_triarm' and args.get('robot_mode')=='tri_arm'
             and args.get('embodiment_name')=='franka_panda_triarm'
             and args.get('arm_joint_dims')==[7,7,7]
             and args.get('panda_stack_collection_v1') is True,'Unsupported Panda collection identity')
    _require(type(args.get('seed')) is int and args['seed']>=0,'Invalid episode seed')
    meta=validate_metadata(args.get('robot_metadata'))
    _require(meta['version']==2,'New Panda caches require complete asset identity v2')
    return meta


def _vector(value,n,label):
    value=plain(value)
    _require(isinstance(value,list) and len(value)==n and all(type(v) in (int,float) and math.isfinite(v) for v in value),label)
    return value


def _pose(value):
    p=_vector(value,7,'Invalid command pose')
    _require(sum(v*v for v in p[3:])>1e-12,'Zero command quaternion')


def _plan(plan):
    _require(isinstance(plan,dict) and set(plan)=={'status','position','velocity'} and plan['status']=='Success','Invalid cached plan fields')
    p=plain(plan['position']);v=plain(plan['velocity'])
    _require(isinstance(p,list) and 0<len(p)<=50000 and isinstance(v,list) and len(v)==len(p),'Invalid cached plan length')
    for row in p+v:_vector(row,7,'Invalid Panda path width/value')


def _control(control):
    _require(isinstance(control,dict) and bool(control),'Empty control packet')
    for key,value in control.items():
        _require(key in {s+t for s in SIDES for t in ('_arm','_gripper')},'Unknown control channel')
        if key.endswith('_arm'):
            # A checked packet can contain an update mask; the cached raw plan cannot.
            p={k:v for k,v in value.items() if k!='update_mask'};_plan(p)
            if 'update_mask' in value:
                mask=plain(value['update_mask'])
                _require(isinstance(mask,list) and len(mask)==len(p['position']) and all(type(x) is bool for x in mask),'Invalid command update mask')
        else:
            _require(isinstance(value,dict) and set(value)=={'result','num_step','per_step'},'Invalid gripper command')
            n=value['num_step'];_require(type(n) is int and 0<n<=50000,'Invalid gripper frame count')
            rows=_vector(value['result'],n,'Invalid gripper target sequence')
            _require(all(0<=v<=1 for v in rows),'Invalid normalized gripper target')
            _vector([value['per_step']],1,'Invalid gripper increment')


def build_contract(args,paths,journal,*,runtime,dt):
    meta=_identity(args)
    result=dict(format=VERSION,seed=args['seed'],robot_metadata=deepcopy(meta),
                configuration_sha256=digest(configuration(args)),runtime=deepcopy(runtime),dt=dt,
                **{k:deepcopy(journal[k]) for k in ('planned_calls','grasps','stages','contact_events','controls','adaptive_calls','completed')})
    result=plain(result);result['sha256']=digest(result)
    validate_contract(args,dict(paths,robot_metadata=meta,panda_stack_v1=result),runtime=runtime)
    return result


def validate_contract(args,trajectory,*,runtime):
    meta=_identity(args);c=trajectory.get('panda_stack_v1')
    _require(isinstance(c,dict) and set(c)==FIELDS,'Missing or unknown Panda cache contract fields')
    _require(c['format']==VERSION and c['completed'] is True,'Incomplete or unsupported Panda cache')
    _require(type(c['seed']) is int and c['seed']==args['seed'] and c['robot_metadata']==meta and trajectory.get('robot_metadata')==meta,'Panda cache identity/seed mismatch')
    _require(c['configuration_sha256']==digest(configuration(args)) and c['runtime']==runtime,'Panda cache config/runtime mismatch')
    # SAPIEN returns the exact float32 representation of the configured4ms.
    # Accept only these two representations, not a wider timestep interval.
    _require(type(c['dt']) in (int,float) and c['dt'] in (.004,struct.unpack('f',struct.pack('f',.004))[0]),'Uncalibrated cache timestep')
    _require(c['sha256']==digest({k:v for k,v in c.items() if k!='sha256'}),'Modified Panda cache contract')
    paths={s:trajectory.get(s+'_joint_path') for s in SIDES}
    for rows in paths.values():
        _require(isinstance(rows,list) and bool(rows),'Missing nominal path array')
        for plan in rows:_plan(plan)
    calls=c['planned_calls'];_require(isinstance(calls,list) and bool(calls),'Missing planned calls')
    counts={s:0 for s in SIDES}
    for row in calls:
        _require(isinstance(row,dict) and set(row)=={'side','index','kind','phase','target','constraint','plan_sha256'},'Invalid planned call')
        side=row['side'];_require(side in SIDES and type(row['index']) is int and row['index']==counts[side],'Nominal path order mismatch')
        _require(row['index']<len(paths[side]) and row['plan_sha256']==digest(paths[side][row['index']]),'Nominal path content mismatch')
        _require(row['kind']=='pose' and isinstance(row['phase'],str) and bool(row['phase']),'Invalid plan provenance')
        _pose(row['target'])
        if row['constraint'] is not None:_vector(row['constraint'],6,'Invalid pose constraint')
        counts[side]+=1
    _require(all(counts[s]==len(paths[s]) for s in SIDES),'Unreferenced nominal path')
    grasps=c['grasps'];_require(isinstance(grasps,list) and len(grasps)==3,'Missing grasp choices')
    for i,row in enumerate(grasps):
        _require(isinstance(row,dict) and set(row)=={'arm','pre_dis','target_dis','pre','grasp'} and row['arm']=='arm_'+str(i),'Invalid grasp command')
        _require(row['pre_dis']==.08 and row['target_dis']==0.,'Unsupported grasp offset')
        _pose(row['pre']);_pose(row['grasp'])
    stages=c['stages'];_require(isinstance(stages,list) and [r.get('label') for r in stages]==list(STAGES),'Incomplete or reordered expert stages')
    steps=[r.get('step') for r in stages]
    _require(all(type(s) is int and s>=0 for s in steps) and steps==sorted(steps),'Invalid stage steps')
    events=c['contact_events'];_require(isinstance(events,list),'Missing contact lifecycle evidence')
    for i in range(3):
        rows=[r for r in events if r.get('arm')=='arm_'+str(i) and r.get('event') in ('HELD','FREE')]
        _require([r['event'] for r in rows]==['HELD','FREE'] and all(type(r.get('step')) is int for r in rows)
                 and rows[0]['step']<rows[1]['step'],'Incomplete physical contact lifecycle')
    controls=c['controls'];_require(isinstance(controls,list) and bool(controls),'Missing executed controls')
    adaptive=c['adaptive_calls'];_require(isinstance(adaptive,list),'Missing adaptive command audit')
    local=[]
    for i,row in enumerate(adaptive):
        _require(isinstance(row,dict) and set(row)=={'sequence','side','phase','kind','target','reference','descent','plan','plan_sha256'},'Invalid adaptive command record')
        _require(type(row['sequence']) is int and row['sequence']==i and row['side'] in SIDES
                 and isinstance(row['phase'],str) and bool(row['phase']),'Invalid adaptive command order')
        _require(row['kind'] in ('local_setdown','feedback_setdown','centering'),'Unknown adaptive primitive')
        _pose(row['target']);_plan(row['plan'])
        _require(row['plan_sha256']==digest(row['plan']),'Modified adaptive path evidence')
        if row['kind']=='local_setdown':local.append((row['side'],row['phase']))
        if row['kind']=='feedback_setdown':
            _pose(row['reference']);d=row['descent']
            _require(type(d) in (int,float) and math.isfinite(d) and 0<d<=.003+1e-12,'Invalid feedback displacement')
            target=list(row['reference']);target[2]-=d
            _require(all(abs(a-b)<=1e-12 for a,b in zip(target,row['target'])),'Feedback reference mismatch')
        else:_require(row['reference'] is None and row['descent'] is None,'Unexpected feedback authority fields')
    # The existing expert uses ordinary cached pose paths for the left/right
    # nominal descents. Only the third nominal descent is a local primitive;
    # all three arms may separately issue bounded feedback_setdown corrections.
    _require(local==[('third','place_2')],'Missing/reordered measured local setdown')
    previous=-1;referenced=set();adaptive_referenced=set()
    for i,row in enumerate(controls):
        _require(isinstance(row,dict) and set(row)=={'sequence','phase','start_step','end_step','origin','plan_refs','adaptive_refs','control'},'Invalid control record')
        _require(row['sequence']==i and type(row['sequence']) is int and all(type(row[k]) is int for k in ('start_step','end_step'))
                 and row['start_step']>=previous and row['end_step']>row['start_step'],'Invalid command order/time')
        previous=row['end_step']
        _require(isinstance(row['phase'],str) and bool(row['phase']) and row['origin'] in ('cached_nominal','feedback_regenerated','measured_hold','expert_checked'),'Invalid control provenance')
        refs=row['plan_refs'];_require(isinstance(refs,list) and all(type(r) is int and 0<=r<len(calls) for r in refs),'Invalid command references')
        _require(all(calls[r]['side']+'_arm' in row['control'] and calls[r]['phase']==row['phase'] for r in refs),'Nominal path reference lacks matching executed arm/phase')
        referenced.update(refs);_control(row['control'])
        refs=row['adaptive_refs'];_require(isinstance(refs,list) and all(type(r) is int and 0<=r<len(adaptive) for r in refs),'Invalid adaptive references')
        _require(all(adaptive[r]['side']+'_arm' in row['control'] and adaptive[r]['phase']==row['phase'] for r in refs),'Adaptive path reference lacks matching executed arm/phase')
        adaptive_referenced.update(refs)
        expected_origin='feedback_regenerated' if row['adaptive_refs'] else ('cached_nominal' if row['plan_refs'] else 'expert_checked')
        _require(row['origin']==expected_origin,'Control origin contradicts actual planning references')
    _require(referenced==set(range(len(calls))),'Cached path was not executed')
    _require(adaptive_referenced==set(range(len(adaptive))),'Adaptive path was not executed')
    return deepcopy(c)


class ReplayCursor:
    def __init__(self,contract):
        self.contract=deepcopy(contract);self.plan_index=0;self.grasp_index=0;self.local_index=0

    def plan(self,side,phase,index,kind,plan):
        rows=self.contract['planned_calls']
        _require(self.plan_index<len(rows),'Nominal replay exhausted')
        row=rows[self.plan_index]
        _require((row['side'],row['phase'],row['index'],row['kind'])==(side,phase,index,kind)
                 and row['plan_sha256']==digest(plan),'Replay call order/content mismatch')
        self.plan_index+=1;return deepcopy(row)

    def grasp(self,arm,pre_dis,target_dis):
        rows=self.contract['grasps'];_require(self.grasp_index<len(rows),'Grasp replay exhausted')
        row=rows[self.grasp_index]
        _require((row['arm'],row['pre_dis'],row['target_dis'])==(arm,pre_dis,target_dis),'Replay grasp order mismatch')
        self.grasp_index+=1;return deepcopy(row)

    def finish(self):
        _require(self.plan_index==len(self.contract['planned_calls']) and self.grasp_index==3 and self.local_index==1,'Replay did not consume the complete command contract')

    def local_setdown(self,side,phase):
        rows=[r for r in self.contract['adaptive_calls'] if r['kind']=='local_setdown']
        _require(self.local_index<len(rows),'Local primitive replay exhausted')
        row=rows[self.local_index]
        _require((row['side'],row['phase'])==(side,phase),'Local primitive replay order mismatch')
        self.local_index+=1;return deepcopy(row)
