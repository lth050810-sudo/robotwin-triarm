import unittest
import numpy as np


class TestSync(unittest.TestCase):
    def test_modified_preparation_cannot_gain_batch_authority(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController,control_digest
        import copy
        c=object.__new__(FactoryBatchController);c._batch_mode=None;c.active_action=None;c.active_entries=lambda:[]
        prepared=[dict(operation=object(),entry=dict(side=s),stream=[.5]*300,geometry=[]) for s in ('left','right','third')]
        c.operations={p['operation']:('closing',p['entry'],object(),100) for p in prepared}
        c._prepared_batch={p['operation']:(p['entry'],control_digest(dict(stream=p['stream'],geometry=p['geometry']))) for p in prepared}
        bad=[dict(p) for p in prepared];bad[0]['stream']=[1.]*300
        with self.assertRaisesRegex(ValueError,'changed'):c.begin_batch_closing(bad)
        bad=[dict(p) for p in prepared];bad[0]['entry']=dict(side='left')
        with self.assertRaisesRegex(ValueError,'changed'):c.begin_batch_closing(bad)

    def test_execution_entry_point_cannot_authorize_arbitrary_open_or_replay(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController,control_digest
        from types import SimpleNamespace as S
        c=object.__new__(FactoryBatchController)
        entries=[dict(side=s,arm='arm_'+str(i),entity=object()) for i,s in enumerate(('left','right','third'))]
        c.book=S(record=lambda actor:S(state='HELD'));c._batch_entries=entries
        c._batch_mode='closing';c._batch_cursor=0;c._batch_commands={}
        c._batch_streams={s+'_gripper':dict(result=[.5]*300) for s in ('left','right','third')}
        calls=[];c.task=S(robot=S(get_gripper_target=lambda arm:.5),take_dense_action=lambda part:calls.append(part) or True)
        valid={s+'_gripper':dict(result=[.5],num_step=1,per_step=0.) for s in ('left','right','third')}
        bad=dict(valid,left_gripper=dict(result=[1.],num_step=1,per_step=0.))
        with self.assertRaises(ValueError):c.execute_batch_part(bad)
        self.assertEqual(calls,[]);c.execute_batch_part(valid);self.assertEqual(len(calls),1)
        c._batch_mode='prelift'
        full=dict(valid,**{s+'_arm':dict(status='Success',position=np.zeros((3,2)),velocity=np.zeros((3,2))) for s in ('left','right','third')})
        c._motion_digest=control_digest(full)
        bad=dict(full);bad.pop('right_arm')
        with self.assertRaises(ValueError):c.execute_batch_part(bad)
        c.execute_batch_part(full)
        with self.assertRaises(ValueError):c.execute_batch_part(full)

    def test_batch_permission_rejects_policy_unsealed_opening_and_lost_grip(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import FactoryBatchController
        from types import SimpleNamespace as S
        c=object.__new__(FactoryBatchController)
        entries=[dict(side=s,entity=object()) for s in ('left','right','third')]
        states={e['entity']:S(state='HELD') for e in entries}
        c.active_entries=lambda:entries;c.book=S(record=lambda actor:states[actor])
        c.active_action=None;c._holding_command=None;c._batch_entries=entries;c._batch_mode='prelift'
        commands={s+'_gripper':dict(result=[.5],num_step=1,per_step=0.) for s in ('left','right','third')}
        c._batch_commands=commands
        c.validate_controls(commands,False)
        with self.assertRaises(ValueError):c.validate_controls(commands,True)
        bad=dict(commands,left_gripper=dict(result=[1.],num_step=1,per_step=0.))
        with self.assertRaises(ValueError):c.validate_controls(bad,False)
        states[entries[1]['entity']].state='RELEASING'
        with self.assertRaises(ValueError):c.validate_controls(commands,False)

    def test_same_tick_three_channels_and_independent_hold(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import feedback_batch
        states=['CLOSING']*3; targets=[.8]*3; ticks=[]
        streams={s+'_gripper':dict(result=np.linspace(.8,.3,300).tolist(),num_step=300,per_step=0.)
                 for s in ('left','right','third')}
        def execute(part):
            self.assertEqual(set(part),set(streams))
            self.assertTrue(all(v['num_step']==1 for v in part.values()))
            ticks.append({k:v['result'][0] for k,v in part.items()})
            for i,s in enumerate(('left','right','third')):
                targets[i]=part[s+'_gripper']['result'][0]
                if len(ticks)>=(30,50,80)[i]:states[i]='HELD'
            return True
        result=feedback_batch(streams,execute,lambda:list(zip(states,targets)))
        self.assertTrue(result['success']);self.assertEqual(len(ticks),80)
        self.assertEqual(ticks[29]['left_gripper'],ticks[79]['left_gripper'])
        self.assertGreater(ticks[29]['third_gripper'],ticks[79]['third_gripper'])
        self.assertEqual(result['held_frames'],[30,50,80])

    def test_stops_entire_batch_on_rejection_or_lost_grasp(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import feedback_batch
        streams={s+'_gripper':dict(result=[.7]*300,num_step=300,per_step=0.) for s in ('left','right','third')}
        n=[]
        def reject(part):n.append(part);return False
        self.assertFalse(feedback_batch(streams,reject,lambda:[('CLOSING',.7)]*3)['success'])
        self.assertEqual(len(n),1)
        with self.assertRaises(ValueError):
            feedback_batch(streams,lambda p:True,lambda:[('HELD',.7),('FREE',.7),('CLOSING',.7)])

    def test_no_acceleration_and_common_motion_duration(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import synchronize_paths
        plans={s+'_arm':dict(status='Success',position=np.linspace(np.zeros(2),np.ones(2),n),velocity=np.zeros((n,2)))
               for s,n in zip(('left','right','third'),(126,200,150))}
        result=synchronize_paths(plans)
        self.assertEqual({len(p['position']) for p in result.values()},{200})
        for key,p in result.items():
            np.testing.assert_allclose(p['position'][0],[0,0]);np.testing.assert_allclose(p['position'][-1],[1,1])
            self.assertLessEqual(np.max(np.abs(np.diff(p['position'],axis=0))),1/(len(plans[key]['position'])-1)+1e-12)

    def test_missing_arm_nonfinite_and_overlong_rejected(self):
        from envs.task_support.stack_blocks_triarm.factory_sync import synchronize_paths,feedback_batch
        with self.assertRaises(ValueError):synchronize_paths({})
        with self.assertRaises(ValueError):feedback_batch({},lambda p:True,lambda:[])
        plans={s+'_arm':dict(status='Success',position=np.zeros((2501,2))) for s in ('left','right','third')}
        with self.assertRaises(ValueError):synchronize_paths(plans)


if __name__=='__main__':unittest.main()
