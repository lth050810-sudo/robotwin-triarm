"""Pure lifecycle tests; no SAPIEN scene or task is needed."""
import importlib.util
import pathlib
import unittest


def load():
    p=pathlib.Path(__file__).with_name('triarm_contact_contract.py')
    if not p.exists():p=pathlib.Path(__file__).resolve().parents[1]/'envs/robot/triarm_contact_contract.py'
    spec=importlib.util.spec_from_file_location('contact_contract_candidate',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.m=load();self.scene=object();self.actor=object();self.other=object()
        self.book=self.m.ContactBook(self.scene,7,'calibration-v1',[(self.actor,'arm_0'),(self.other,'arm_1')])

    def issue(self):return self.book.issue(self.actor,'arm_0',scene=self.scene,episode=7)
    def begin(self,token=None,**kw):
        return self.book.begin(token or self.issue(),actor=kw.get('actor',self.actor),arm=kw.get('arm','arm_0'),scene=kw.get('scene',self.scene),episode=kw.get('episode',7),step=10)

    def sample(self,step,**kw):
        return self.book.observe(self.actor,step=step,dt=.004,bilateral=kw.get('bilateral',True),separated=kw.get('separated',False),stable=kw.get('stable',True))

    def held(self):
        self.begin()
        for s in range(11,32):self.sample(s)
        self.book.finish_close(self.actor)

    def test_module_contract_exists(self):self.assertTrue(callable(self.m.ContactBook))
    def test_unknown_actor_has_no_authority(self):
        with self.assertRaises(ValueError):self.book.issue(object(),'arm_0',scene=self.scene,episode=7)
    def test_wrong_registered_arm(self):
        with self.assertRaises(ValueError):self.book.issue(self.actor,'arm_1',scene=self.scene,episode=7)
    def test_wrong_scene(self):
        with self.assertRaises(ValueError):self.begin(scene=object())
    def test_wrong_episode(self):
        with self.assertRaises(ValueError):self.begin(episode=8)
    def test_wrong_actor_identity(self):
        with self.assertRaises(ValueError):self.begin(actor=self.other)
    def test_wrong_arm_on_consumption(self):
        with self.assertRaises(ValueError):self.begin(arm='arm_1')
    def test_forged_token(self):
        with self.assertRaises(ValueError):self.begin(object())
    def test_cross_book_token(self):
        other=self.m.ContactBook(self.scene,7,'calibration-v1',[(self.actor,'arm_0')])
        with self.assertRaises(ValueError):self.begin(other.issue(self.actor,'arm_0',scene=self.scene,episode=7))
    def test_token_replay(self):
        token=self.issue();self.begin(token)
        with self.assertRaises(ValueError):self.begin(token)
    def test_second_token_cannot_overwrite_active(self):
        token=self.issue();self.begin()
        with self.assertRaises(ValueError):self.begin(token)
    def test_repeated_checks_do_not_count(self):
        self.begin()
        for _ in range(100):self.sample(11)
        self.assertEqual(self.book.record(self.actor).state,'CLOSING')
    def test_actual_contiguous_physics_samples_form_hold(self):
        self.held();self.assertEqual(self.book.record(self.actor).state,'HELD')
    def test_missed_steps_cannot_prove_stability(self):
        self.begin();self.sample(11);self.sample(100)
        self.assertEqual(self.book.record(self.actor).state,'CLOSING')
    def test_unstable_sample_resets_stability(self):
        self.begin()
        for s in range(11,30):self.sample(s)
        self.sample(30,stable=False);self.sample(31)
        self.assertEqual(self.book.record(self.actor).state,'CLOSING')
    def test_no_contact_not_a_grasp(self):
        self.begin()
        for s in range(11,40):self.sample(s,bilateral=False)
        with self.assertRaises(ValueError):self.book.finish_close(self.actor)
        self.assertEqual(self.book.record(self.actor).state,'FAULT')
    def test_hold_survives_action_end(self):
        self.held();r=self.book.record(self.actor);self.book.finish_close(self.actor)
        self.assertIs(self.book.record(self.actor),r)
    def test_release_without_hold_rejected(self):
        self.begin()
        with self.assertRaises(ValueError):self.book.release(self.actor)
    def test_release_keeps_contact_permission_until_separated(self):
        self.held();self.book.release(self.actor);self.sample(32)
        self.assertEqual(self.book.record(self.actor).state,'RELEASING')
    def test_separation_confirmation_clears_record(self):
        self.held();self.book.release(self.actor)
        for s in range(32,42):self.sample(s,separated=True)
        self.assertIsNone(self.book.record(self.actor))
        with self.assertRaises(ValueError):self.sample(42,separated=True)
    def test_fault_preserves_record_and_latches(self):
        self.held();self.book.fault('overload')
        self.assertEqual(self.book.record(self.actor).state,'FAULT')
        with self.assertRaises(ValueError):self.sample(33)
        with self.assertRaises(ValueError):self.book.issue(self.other,'arm_1',scene=self.scene,episode=7)
    def test_reset_invalidates_tokens_and_holds(self):
        token=self.issue();self.held();self.book.reset(object(),8)
        self.assertIsNone(self.book.record(self.actor))
        with self.assertRaises(ValueError):self.begin(token)
    def test_nonfinite_or_negative_time_rejected(self):
        self.begin()
        for dt in (float('nan'),0,-1):
            with self.assertRaises(ValueError):self.book.observe(self.actor,step=11,dt=dt,bilateral=True,separated=False,stable=True)
    def test_backwards_step_rejected(self):
        self.begin();self.sample(11)
        with self.assertRaises(ValueError):self.sample(9)


class SupportLeaseTests(unittest.TestCase):
    def setUp(self):
        self.m=load();self.surface=object()
        self.lease=self.m.SupportLease(self.surface,'pickup',height=.74,center=(0,0),half=(.12,.1),depth_limit=.001,speed_limit=.1)
    def observe(self,**kw):
        values=dict(surface=self.surface,contact=True,bottom=.74,xy_bounds=((-0.02,-.02),(.02,.02)),vertical_speed=0.)
        values.update(kw);return self.lease.observe(**values)
    def test_pickup_departure_above_surface_is_not_an_approach(self):
        self.assertTrue(self.observe(bottom=.7408,vertical_speed=.125))
    def test_fast_upward_motion_while_penetrating_is_still_rejected(self):
        with self.assertRaises(ValueError):self.observe(bottom=.7398,vertical_speed=.125)
    def test_fast_downward_motion_above_surface_is_still_rejected(self):
        with self.assertRaises(ValueError):self.observe(bottom=.7408,vertical_speed=-.125)
    def test_placement_fast_upward_motion_is_not_a_pickup_departure(self):
        self.lease.kind='placement'
        with self.assertRaises(ValueError):self.observe(bottom=.7408,vertical_speed=.125)
    def test_initial_support_valid(self):self.assertTrue(self.observe())
    def test_wrong_surface_identity_rejected(self):
        with self.assertRaises(ValueError):self.observe(surface=object())
    def test_initial_support_expires_after_lift(self):
        self.assertFalse(self.observe(contact=False,bottom=.75,vertical_speed=.05))
        with self.assertRaises(ValueError):self.observe()
    def test_support_lease_does_not_allow_downward_push(self):
        with self.assertRaises(ValueError):self.observe(vertical_speed=-.02)
    def test_support_lease_does_not_allow_penetration(self):
        with self.assertRaises(ValueError):self.observe(bottom=.738)
    def test_support_lease_does_not_allow_outside_pad(self):
        with self.assertRaises(ValueError):self.observe(xy_bounds=((.2,0),(.3,.05)))
    def test_placement_allows_bounded_descent(self):
        self.lease.kind='placement';self.assertTrue(self.observe(vertical_speed=-.05))
    def test_placement_rejects_excess_speed(self):
        self.lease.kind='placement'
        with self.assertRaises(ValueError):self.observe(vertical_speed=-.11)
    def test_nonfinite_evidence_rejected(self):
        with self.assertRaises(ValueError):self.observe(bottom=float('nan'))


if __name__=='__main__':unittest.main(verbosity=2)
