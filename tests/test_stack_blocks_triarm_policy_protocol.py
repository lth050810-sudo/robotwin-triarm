import importlib
import unittest


class ProtocolTests(unittest.TestCase):
    def parse(self, packet):
        try:
            module = importlib.import_module('envs.task_support.stack_blocks_triarm.policy_protocol')
        except ModuleNotFoundError:
            self.fail('Missing explicitly versioned policy contact protocol')
        return module.parse_packet(packet, generation='episode-A', sequence=0)

    def packet(self):
        return dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',arm_joint_dims=[7,7,7], episode_generation='episode-A', sequence=0,
                    kind='contact', duration_steps=20,
                    requests=[dict(arm='arm_0', object='block_0', op='begin_close')])

    def test_valid_contact_is_copied(self):
        packet=self.packet(); result=self.parse(packet)
        packet['requests'][0]['object']='block_2'
        self.assertEqual(result['requests'][0]['object'], 'block_0')

    def test_mixed_motion_contact_rejected(self):
        packet=self.packet();packet['action']=[0.]*24
        with self.assertRaises(ValueError):self.parse(packet)

    def test_stale_repeated_wrong_protocol_and_bool_sequence_reject(self):
        for key,value in [('episode_generation','old'),('sequence',1),('sequence',True),('protocol','v0')]:
            packet=self.packet();packet[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):self.parse(packet)

    def test_noninteger_or_out_of_range_duration_reject(self):
        for value in [True,0,-1,301,1.5,float('nan')]:
            packet=self.packet();packet['duration_steps']=value
            with self.subTest(value=value),self.assertRaises(ValueError):self.parse(packet)

    def test_wrong_identity_and_duplicate_arms_reject(self):
        for change in ['wrong_object','duplicate','unknown','authority']:
            packet=self.packet()
            if change=='wrong_object':packet['requests'][0]['object']='block_1'
            elif change=='duplicate':packet['requests']*=2
            elif change=='unknown':packet['requests'][0]['op']='grant_collision'
            else:packet['requests'][0]['token']='user-supplied'
            with self.subTest(change=change),self.assertRaises(ValueError):self.parse(packet)

    def test_release_requires_explicit_exact_support_and_single_arm(self):
        packet=self.packet();packet['requests'][0]['op']='begin_release'
        with self.assertRaises(ValueError):self.parse(packet)
        packet['requests'][0]['support']='table';self.parse(packet)
        packet['requests'].append(dict(arm='arm_1',object='block_1',op='begin_release',support='block_0'))
        with self.assertRaises(ValueError):self.parse(packet)

    def test_move_has_no_explicit_duration_or_contact_request(self):
        packet=dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',arm_joint_dims=[7,7,7],episode_generation='episode-A',sequence=0,
                    kind='move',action_type='qpos',action=[0.]*24,holding=[])
        self.parse(packet)
        packet['duration_steps']=20
        with self.assertRaises(ValueError):self.parse(packet)

    def test_move_invalid_numbers_or_unvalidated_fields_reject(self):
        for invalid in ['nonfinite','nested','operation']:
            packet=dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',arm_joint_dims=[7,7,7],episode_generation='episode-A',sequence=0,
                        kind='move',action_type='qpos',action=[0.]*24,holding=[])
            if invalid=='nonfinite':packet['action'][0]=float('inf')
            elif invalid=='nested':packet['action']=[[0.]*24]
            else:packet['holding']=[dict(arm='arm_0',object='block_0',op='begin_close')]
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):self.parse(packet)


if __name__=='__main__':unittest.main()
