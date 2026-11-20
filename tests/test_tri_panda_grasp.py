"""Uniform Panda geometry; no inherited Piper pose or planner overrides."""
import ast
from pathlib import Path
import unittest
import numpy as np
from envs.task_support.stack_blocks_triarm.cube_geometry import panda_grasp_rotations,panda_opening_ready

ROOT=Path(__file__).resolve().parents[1]

class PandaGraspTests(unittest.TestCase):
    def test_all_bases_generate_downward_orthonormal_frames(self):
        for yaw in (0.,np.pi,-np.pi/2):
            frames=panda_grasp_rotations(yaw)
            self.assertEqual(len(frames),4)
            for r in frames:
                np.testing.assert_allclose(r[:,0],[0,0,-1],atol=1e-12)
                np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(r),1.)
    def test_nonfinite_yaw_rejected(self):
        for yaw in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):panda_grasp_rotations(yaw)
    def test_opening_requires_real_stationary_panda_feedback(self):
        self.assertTrue(panda_opening_ready([.04,.04],[0,0],[.04,.04]))
        self.assertFalse(panda_opening_ready([.039,.04],[0,0],[.04,.04]))
        self.assertFalse(panda_opening_ready([.04,.04],[.01,0],[.04,.04]))
        with self.assertRaises(ValueError):panda_opening_ready([.032,.032],[0,0],[.032,.032])
    def test_task_uses_geometry_base_without_old_third_planner_patch(self):
        text=(ROOT/'envs/task_support/stack_blocks_triarm/factory_task.py').read_text()
        cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef))
        self.assertEqual(ast.unparse(cls.bases[0]),'CubeProbe')
        self.assertNotIn('_plan_third_cube',text)
        self.assertNotIn('stack_preopening',text)
    def test_closing_all_three_uses_same_surface_derived_schedule(self):
        from envs.task_support.stack_blocks_triarm.three_layer import ThreeLayerController
        c=object.__new__(ThreeLayerController)
        streams=[c._closing_targets({'index':i},.04,[.025,.025],[0,.04]) for i in range(3)]
        for stream in streams[1:]:np.testing.assert_array_equal(stream,streams[0])

if __name__=='__main__':unittest.main()
