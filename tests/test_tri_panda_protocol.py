import unittest
from envs.task_support.stack_blocks_triarm.policy_protocol import parse_packet

class PandaProtocolTests(unittest.TestCase):
    def packet(self,mode='qpos'):
        return dict(protocol='policy_contact_v2',embodiment='franka_panda_triarm',
                    arm_joint_dims=[7,7,7],episode_generation='e',sequence=0,
                    kind='move',action_type=mode,action=[0.]*24,holding=[])
    def parse(self,p):return parse_packet(p,generation='e',sequence=0)
    def test_explicit_model_and_type_disambiguate_equal_length_layouts(self):
        for mode in ('qpos','ee'):
            self.assertEqual(self.parse(self.packet(mode))['action_type'],mode)
    def test_old_model_protocol_or_layout_cannot_execute(self):
        for key,value in [('protocol','policy_contact_v1'),('embodiment','aloha-agilex_piper'),
                          ('arm_joint_dims',[6,6,6]),('action',[0.]*21),('action_type','auto')]:
            p=self.packet();p[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):self.parse(p)
    def test_identity_required_even_for_contact(self):
        p=self.packet();p={k:v for k,v in p.items() if k not in ('action','action_type','holding')}
        p.update(kind='contact',duration_steps=20,requests=[dict(arm='arm_0',object='block_0',op='begin_close')])
        self.parse(p)
        for key in ('embodiment','arm_joint_dims'):
            q=dict(p);q.pop(key)
            with self.assertRaises(ValueError):self.parse(q)

if __name__=='__main__':unittest.main()
