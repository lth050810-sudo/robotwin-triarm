"""Panda cache admission must bind commands, stages, identity and consumption."""
import copy
import unittest
from envs.task_support.stack_blocks_triarm.collection_contract import (
    STAGES, build_contract, validate_contract, ReplayCursor, digest)


def fixture():
    from scripts.robot_identity import MESH_FILES
    meta=dict(version=2,embodiment='franka_panda_triarm',arm_ids=['arm_0','arm_1','arm_2'],
              arm_joint_dims=[7,7,7],joint_names=[[f'panda_joint{i}' for i in range(1,8)]]*3,
              joint_action_dim=24,joint_action_type='qpos',ee_state_semantics='measured_pose_not_command',
              config_sha256='a'*64,asset_sha256={n:'b'*64 for n in MESH_FILES|{'panda.urdf','panda.srdf','collision_franka.yml','curobo_tmp.yml','config.yml'}})
    args=dict(task_name='stack_blocks_triarm',task_config='stack_blocks_triarm_collect',
              robot_mode='tri_arm',embodiment_name='franka_panda_triarm',
              robot_metadata=meta,panda_stack_collection_v1=True,
              arm_joint_dims=[7,7,7],seed=0,save_freq=15,
              domain_randomization={'random_table_height':0},camera={'head_camera_type':'D435'})
    plan=dict(status='Success',position=[[0.]*7,[.01]*7],velocity=[[0.]*7]*2)
    paths={s+'_joint_path':[copy.deepcopy(plan)] for s in ('left','right','third')}
    calls=[dict(side=s,index=0,kind='pose',phase='approach_'+str(i),
                target=[0,0,1,1,0,0,0],constraint=None,plan_sha256=digest(plan))
           for i,s in enumerate(('left','right','third'))]
    grasps=[dict(arm='arm_'+str(i),pre_dis=.08,target_dis=0.,
                 pre=[0,0,1.08,1,0,0,0],grasp=[0,0,1,1,0,0,0]) for i in range(3)]
    stages=[dict(label=label,step=10+i) for i,label in enumerate(STAGES)]
    events=[dict(event=event,arm='arm_'+str(i),step=15 if event=='HELD' else 25+i)
            for i in range(3) for event in ('HELD','FREE')]
    controls=[dict(sequence=i,phase='approach_'+str(i),start_step=10+2*i,end_step=12+2*i,
                   origin='cached_nominal',plan_refs=[i],adaptive_refs=[],control={s+'_arm':copy.deepcopy(plan)})
              for i,s in enumerate(('left','right','third'))]
    adaptive=[dict(sequence=0,side='third',phase='place_2',kind='local_setdown',
                   target=[0,0,1,1,0,0,0],reference=None,descent=None,
                   plan=copy.deepcopy(plan),plan_sha256=digest(plan))]
    controls += [dict(sequence=3,phase='place_2',start_step=24,end_step=26,
                      origin='feedback_regenerated',plan_refs=[],adaptive_refs=[0],control={'third_arm':copy.deepcopy(plan)})]
    journal=dict(planned_calls=calls,grasps=grasps,stages=stages,contact_events=events,
                 controls=controls,adaptive_calls=adaptive,completed=True)
    contract=build_contract(args,paths,journal,runtime={'source':'frozen'},dt=.004)
    return args,dict(paths,robot_metadata=args['robot_metadata'],panda_stack_v1=contract)


class ContractTests(unittest.TestCase):
    def test_exact_native_float32_four_ms_representation_is_valid(self):
        import struct,math
        args,cache=fixture();native=struct.unpack('f',struct.pack('f',.004))[0]
        cache['panda_stack_v1']['dt']=native;self.rehash(cache)
        self.validate(args,cache)
        for dt in (math.nextafter(native,math.inf),math.nextafter(native,-math.inf),.00400001,.005,True):
            cache['panda_stack_v1']['dt']=dt;self.rehash(cache)
            with self.subTest(dt=dt),self.assertRaises(ValueError):self.validate(args,cache)

    def validate(self,args,cache):
        return validate_contract(args,cache,runtime={'source':'frozen'})

    def rehash(self,cache):
        c=cache['panda_stack_v1'];c['sha256']=digest({k:v for k,v in c.items() if k!='sha256'})

    def test_complete_matching_cache_is_copied_without_aliases(self):
        args,cache=fixture();result=self.validate(args,cache)
        result['grasps'][0]['pre'][0]=100
        self.assertEqual(cache['panda_stack_v1']['grasps'][0]['pre'][0],0)

    def test_missing_version_or_incomplete_expert_is_not_replayable(self):
        args,cache=fixture();cache.pop('panda_stack_v1')
        with self.assertRaises(ValueError):self.validate(args,cache)
        args,cache=fixture();cache['panda_stack_v1']['completed']=False
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_identity_config_seed_runtime_and_asset_changes_reject(self):
        for change in ('seed','save_freq','robot_metadata','task_name','camera'):
            args,cache=fixture()
            args[change]={'changed':True} if change in ('robot_metadata','camera') else 'changed'
            with self.subTest(change=change),self.assertRaises(ValueError):self.validate(args,cache)
        args,cache=fixture()
        with self.assertRaises(ValueError):validate_contract(args,cache,runtime={'source':'changed'})

    def test_output_path_and_recording_switch_are_not_robot_identity(self):
        args,cache=fixture();args.update(save_path='/new/exclusive/output',need_plan=False,save_data=True,now_ep_num=8)
        self.validate(args,cache)

    def test_missing_reordered_stage_or_contact_event_rejects(self):
        for field in ('stages','contact_events','grasps','controls','planned_calls','adaptive_calls'):
            args,cache=fixture();cache['panda_stack_v1'][field].pop()
            self.rehash(cache)
            with self.subTest(field=field),self.assertRaises(ValueError):self.validate(args,cache)
        args,cache=fixture();c=cache['panda_stack_v1'];c['stages'][1],c['stages'][2]=c['stages'][2],c['stages'][1]
        self.rehash(cache)
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_modified_path_or_extra_unused_path_rejects(self):
        args,cache=fixture();cache['left_joint_path'][0]['position'][0][0]=.2
        with self.assertRaises(ValueError):self.validate(args,cache)
        args,cache=fixture();cache['third_joint_path'].append(copy.deepcopy(cache['third_joint_path'][0]))
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_old_dimensions_and_nonfinite_commands_reject(self):
        args,cache=fixture();args['arm_joint_dims']=[6,6,6]
        with self.assertRaises(ValueError):self.validate(args,cache)
        args,cache=fixture();cache['panda_stack_v1']['controls'][0]['control']['left_arm']['position'][0][0]=float('nan')
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_cursor_requires_exact_global_plan_order_and_full_consumption(self):
        args,cache=fixture();cursor=ReplayCursor(self.validate(args,cache))
        with self.assertRaises(ValueError):cursor.plan('right','approach_1',0,'pose',cache['right_joint_path'][0])
        with self.assertRaises(ValueError):cursor.finish()
        for i,side in enumerate(('left','right','third')):
            cursor.grasp('arm_'+str(i),.08,0.)
            row=cursor.plan(side,'approach_'+str(i),0,'pose',cache[side+'_joint_path'][0])
            self.assertEqual(row['side'],side)
        with self.assertRaises(ValueError):cursor.finish()
        cursor.local_setdown('third','place_2')
        cursor.finish()
        with self.assertRaises(ValueError):cursor.plan('third','approach_2',0,'pose',cache['third_joint_path'][0])

    def test_cached_contact_authority_is_never_an_executable_field(self):
        args,cache=fixture();cache['panda_stack_v1']['contact_authority']={'allow_collision':True}
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_local_primitive_is_ordered_and_not_a_cached_pose_permission(self):
        args,cache=fixture();cursor=ReplayCursor(self.validate(args,cache))
        with self.assertRaises(ValueError):cursor.local_setdown('left','place_0')
        row=cursor.local_setdown('third','place_2')
        self.assertEqual(row['kind'],'local_setdown')
        self.assertNotIn('accepted',row)

    def test_adaptive_plan_audit_cannot_be_missing_or_modified(self):
        args,cache=fixture();cache['panda_stack_v1']['adaptive_calls'][0]['plan']['position'][0][0]=.2
        self.rehash(cache)
        with self.assertRaises(ValueError):self.validate(args,cache)

    def test_rehashed_false_execution_claim_is_rejected(self):
        for change in ('wrong_arm','zero_steps','local_as_cached_path','bool_seed','false_origin'):
            args,cache=fixture();c=cache['panda_stack_v1']
            if change=='wrong_arm':c['controls'][0]['control']={'right_arm':c['controls'][0]['control']['left_arm']}
            elif change=='zero_steps':c['controls'][0]['end_step']=c['controls'][0]['start_step']
            elif change=='local_as_cached_path':c['planned_calls'][0]['kind']='local_setdown'
            elif change=='false_origin':c['controls'][0]['origin']='measured_hold'
            else:c['seed']=False
            self.rehash(cache)
            with self.subTest(change=change),self.assertRaises(ValueError):self.validate(args,cache)


if __name__=='__main__':unittest.main()
