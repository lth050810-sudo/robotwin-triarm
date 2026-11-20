"""The server, rather than client labels, owns release-adjustment limits."""
import importlib
import unittest


class ReleaseBudgetTests(unittest.TestCase):
    def budget(self):
        try:
            cls=importlib.import_module('envs.task_support.stack_blocks_triarm.release_budget').ReleaseBudget
        except ModuleNotFoundError:
            self.fail('Missing execution-side release budget')
        return cls([0.,0.,1.,1.,0.,0.,0.],step=100,dt=.004)

    def target(self,z):return [0.,0.,z,1.,0.,0.,0.]

    def test_valid_correction_and_holds_share_250_step_allowance(self):
        b=self.budget();b.begin(self.target(.9995),self.target(1.),step=100)
        b.before_step(349,.004)
        with self.assertRaises(ValueError):b.before_step(350,.004)

    def test_new_move_cannot_reset_attempt_before_release_rejection(self):
        b=self.budget();b.begin(self.target(.9995),self.target(1.),step=100)
        with self.assertRaises(ValueError):b.begin(self.target(.999),self.target(.9995),step=120)

    def test_next_attempt_preserves_cumulative_displacement(self):
        b=self.budget();z=1.
        for i in range(6):
            if i:b.retry()
            target=z-.0005;b.begin(self.target(target),self.target(z),step=100+i*100);z=target
        b.retry()
        with self.assertRaises(ValueError):b.begin(self.target(z-.0001),self.target(z),step=700)

    def test_step_time_and_duration_cannot_be_reset(self):
        b=self.budget();b.begin(self.target(.9995),self.target(1.),step=100)
        b.retry();b.begin(self.target(.999),self.target(.9995),step=1500)
        b.before_step(1599,.004)
        with self.assertRaises(ValueError):b.before_step(1600,.004)
        with self.assertRaises(ValueError):b.before_step(1501,.002)
        with self.assertRaises(ValueError):b.before_step(1499,.004)

    def test_eighth_attempt_is_last_even_when_displacement_is_small(self):
        b=self.budget();z=1.
        for i in range(8):
            if i:b.retry()
            b.begin(self.target(z-.0001),self.target(z),step=100+i*10);z-=.0001
        b.retry()
        with self.assertRaises(ValueError):b.begin(self.target(z-.0001),self.target(z),step=190)

    def test_sideways_rotated_upward_or_large_targets_are_rejected(self):
        for target in ([.0001,0,.9995,1,0,0,0],[0,0,.9995,0,1,0,0],
                       self.target(1.0001),self.target(.9994)):
            b=self.budget()
            with self.subTest(target=target),self.assertRaises(ValueError):
                b.begin(target,self.target(1.),step=100)

    def test_tracking_error_also_consumes_half_mm_envelope(self):
        b=self.budget()
        with self.assertRaises(ValueError):b.begin(self.target(.9995),self.target(1.0001),step=100)

    def test_failed_validation_does_not_consume_attempt(self):
        b=self.budget()
        with self.assertRaises(ValueError):b.begin(self.target(.99),self.target(1.),step=100)
        b.begin(self.target(.9995),self.target(1.),step=100)
        self.assertEqual(b.attempts,1)

    def test_step_before_first_move_is_not_an_authorized_hold(self):
        b=self.budget()
        with self.assertRaises(ValueError):b.before_step(100,.004)

if __name__=='__main__':unittest.main()
