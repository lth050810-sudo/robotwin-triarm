"""Reuse construction, never mutable poses or collision decisions."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import sapien
from sapien.physx import PhysxCollisionShapeBox, PhysxRigidDynamicComponent, PhysxMaterial
from mplib.sapien_utils import SapienPlanningWorld
from envs.robot.triarm_shape_conversion import ShapeConverter


class ShapeConversionTests(unittest.TestCase):
    def setUp(self):
        self.body=PhysxRigidDynamicComponent();self.entity=sapien.Entity()
        self.entity.name='cache_test';self.entity.add_component(self.body)
        self.shape=PhysxCollisionShapeBox([.1,.2,.3],PhysxMaterial(.5,.5,0))
        self.body.attach(self.shape);self.cache=ShapeConverter()

    def test_reuses_geometry_but_reads_current_world_pose(self):
        original=SapienPlanningWorld.convert_physx_component
        with patch.object(SapienPlanningWorld,'convert_physx_component',wraps=original) as convert:
            first=self.cache.convert(self.body,lambda:1)
            self.entity.pose=sapien.Pose([1,2,3])
            second=self.cache.convert(self.body,lambda:1)
            self.assertEqual(convert.call_count,1)
        self.assertIsNot(first,second)
        np.testing.assert_allclose(first.pose.p,[0,0,0])
        np.testing.assert_allclose(second.pose.p,[1,2,3])
        np.testing.assert_allclose(second.shapes[0].get_pose().p,[1,2,3])

    def test_local_pose_and_compound_membership_rebuild(self):
        # SAPIEN disallows moving an already-attached shape. A component view
        # lets this contract test replace its shape list without a physics step.
        shape=PhysxCollisionShapeBox([.1,.2,.3],PhysxMaterial(.5,.5,0))
        body=NS(entity=self.entity,collision_shapes=[shape])
        original=SapienPlanningWorld.convert_physx_component
        with patch.object(SapienPlanningWorld,'convert_physx_component',wraps=original) as convert:
            self.cache.convert(body,lambda:1)
            shape.local_pose=sapien.Pose([.01,0,0])
            result=self.cache.convert(body,lambda:1)
            np.testing.assert_allclose(result.shape_poses[0].p,[.01,0,0])
            body.collision_shapes.append(PhysxCollisionShapeBox([.2,.2,.2],PhysxMaterial(.5,.5,0)))
            result=self.cache.convert(body,lambda:1)
            self.assertEqual(len(result.shapes),2)
            self.assertEqual(convert.call_count,3)

    def test_exposed_fcl_geometry_mutation_cannot_poison_cache(self):
        first=self.cache.convert(self.body,lambda:1)
        first.shapes[0].get_collision_geometry().side=np.array([9.,9.,9.])
        fresh=self.cache.convert(self.body,lambda:1)
        np.testing.assert_allclose(fresh.shapes[0].get_collision_geometry().side,[.2,.4,.6])

    def test_deadline_remains_checked_on_warm_reuse(self):
        self.cache.convert(self.body,lambda:1)
        def late():raise TimeoutError('deadline')
        with self.assertRaisesRegex(TimeoutError,'deadline'):self.cache.convert(self.body,late)

    def test_native_fresh_conversion_equivalence(self):
        for i in range(8):
            self.entity.pose=sapien.Pose([i*.01,-.02,.3], [np.cos(i*.02),0,np.sin(i*.02),0])
            fresh=SapienPlanningWorld.convert_physx_component(self.body)
            cached=self.cache.convert(self.body,lambda:1)
            np.testing.assert_array_equal(fresh.shapes[0].get_collision_geometry().side,cached.shapes[0].get_collision_geometry().side)
            np.testing.assert_allclose(fresh.shapes[0].get_pose().to_transformation_matrix(),cached.shapes[0].get_pose().to_transformation_matrix(),atol=1e-14)

if __name__=='__main__':unittest.main()
