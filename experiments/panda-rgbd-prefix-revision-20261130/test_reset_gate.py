import unittest
import native_probe

class ResetGateTest(unittest.TestCase):
    def test_stale_generation_and_pending_cannot_pass_reset(self):
        good=dict(initial_contacts=0,scene_new_identity=True,physics_new_identity=True,
            controller_new_identity=True,all_contact_bodies_current=True,generation='a',
            states=dict(arm_0='FREE',arm_1='FREE',arm_2='FREE'),pending=None)
        self.assertTrue(hasattr(native_probe,'resets_pass'),'Reset acceptance must validate the complete contract')
        self.assertTrue(native_probe.resets_pass([good,dict(good,generation='b')]))
        self.assertFalse(native_probe.resets_pass([good,dict(good)]))
        self.assertFalse(native_probe.resets_pass([dict(good,pending={'kind':'close'})]))
        self.assertFalse(native_probe.resets_pass([dict(good,states=dict(arm_0='HELD',arm_1='FREE',arm_2='FREE'))]))
        self.assertFalse(native_probe.resets_pass([]))

if __name__=='__main__':unittest.main()
