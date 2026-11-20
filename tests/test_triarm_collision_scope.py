"""Collision scope follows physical topology, not model-name allowlists."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from envs.robot.triarm_execution import _scene_scope


def fixture():
    robot=NS(); objects={'table':object()}; keys={}
    for side in ('left','right','third'):
        links={n:NS(name=n) for n in ('base','a','b','spacer','tool','finger')}
        edges=[('base','a','revolute'),('a','b','revolute'),('b','spacer','fixed'),
               ('spacer','tool','fixed'),('tool','finger','prismatic')]
        joints=[NS(parent_link=links[a],child_link=links[b],type=t) for a,b,t in edges]
        art=NS(name=side,links=list(links.values()),joints=joints)
        setattr(robot,side+'_entity',art);setattr(robot,side+'_arm_joints',[joints[0]])
        for name in links:
            if name=='spacer':continue  # Fixed intermediate frames may have no geometry.
            key=side+'/'+name;objects[key]=object();keys[key]=side
    return NS(robot=robot),objects,keys


class CollisionScopeTests(unittest.TestCase):
    def pairs(self, task, objects, keys):
        with patch('mplib.sapien_utils.conversion.convert_object_name',side_effect=lambda a:a.name):
            pairs=_scene_scope(task,objects,keys)
        self.assertEqual(len(pairs),len({frozenset(p) for p in pairs}))
        return {frozenset(p) for p in pairs}

    def test_fixed_chain_without_intermediate_geometry_is_one_rigid_body(self):
        t,o,k=fixture();pairs=self.pairs(t,o,k)
        for s in ('left','right','third'):
            self.assertNotIn(frozenset((s+'/b',s+'/tool')),pairs)

    def test_all_three_bodies_have_nonadjacent_self_pairs(self):
        t,o,k=fixture();pairs=self.pairs(t,o,k)
        for s in ('left','right','third'):
            self.assertIn(frozenset((s+'/base',s+'/tool')),pairs)
            self.assertIn(frozenset((s+'/a',s+'/tool')),pairs)
            self.assertIn(frozenset((s+'/b',s+'/finger')),pairs)

    def test_direct_neighbor_rule_stays_local(self):
        t,o,k=fixture();pairs=self.pairs(t,o,k)
        for s in ('left','right','third'):
            self.assertNotIn(frozenset((s+'/a',s+'/b')),pairs)
            self.assertIn(frozenset((s+'/base',s+'/b')),pairs)

    def test_cross_robot_same_names_and_fixed_bases_are_not_filtered(self):
        t,o,k=fixture();pairs=self.pairs(t,o,k)
        for a,b in (('left','right'),('left','third'),('right','third')):
            self.assertIn(frozenset((a+'/tool',b+'/tool')),pairs)
            self.assertIn(frozenset((a+'/base',b+'/tool')),pairs)
            self.assertIn(frozenset((a+'/base',b+'/base')),pairs)

    def test_environment_pairs_are_preserved(self):
        t,o,k=fixture();pairs=self.pairs(t,o,k)
        for s in ('left','right','third'):
            self.assertIn(frozenset((s+'/tool','table')),pairs)

    def test_fixed_base_environment_collision_is_rejected_on_each_robot(self):
        for side in ('left','right','third'):
            pair=(side+'/base','table')
            with self.subTest(side=side):
                answer=self.collision_fixture(pair)
                self.assertIn(frozenset(pair),{frozenset(p) for p in answer['collisions']})

    def test_fixed_base_four_mm_clearance_warns_without_collision(self):
        for side in ('left','right','third'):
            pair=(side+'/base','table')
            with self.subTest(side=side):
                answer=self.collision_fixture(pair,gap=.004)
                self.assertFalse(answer['collisions'])
                self.assertIn(frozenset(pair),{frozenset(p) for p in answer['warnings']})

    def test_unknown_joint_kind_is_not_silently_treated_as_fixed(self):
        t,o,k=fixture();t.robot.left_entity.joints[2].type='unknown'
        with self.assertRaises(ValueError):self.pairs(t,o,k)

    def test_changed_joint_kind_restores_collision_pair(self):
        t,o,k=fixture();t.robot.third_entity.joints[2].type='revolute'
        self.assertIn(frozenset(('third/b','third/tool')),self.pairs(t,o,k))

    def test_duplicate_link_identity_fails_closed(self):
        t,o,k=fixture();t.robot.left_entity.links.append(NS(name='tool'))
        with self.assertRaises(ValueError):self.pairs(t,o,k)

    def collision_fixture(self, overlap=None, gap=None):
        from mplib import Pose
        from mplib.collision_detection.fcl import Box,CollisionObject,FCLObject
        from envs.robot.triarm_engineering import FclSampleWorld
        t,o,k=fixture()
        positions={name:[float(i),0.,0.] for i,name in enumerate(o)}
        # Every body's fixed assembly overlaps internally, as Panda's mount does.
        for s in ('left','right','third'):positions[s+'/tool']=positions[s+'/b'].copy()
        if overlap:
            a,b=overlap;positions[a]=positions[b].copy()
            if gap is not None:positions[a][0]+=.1+gap
        for key in o:
            o[key]=FCLObject(key,Pose(),[CollisionObject(Box(.1,.1,.1))],[Pose(p=positions[key])])
        pairs=[tuple(sorted(p)) for p in self.pairs(t,o,k)]
        return FclSampleWorld(o,pairs,lambda:2.).check(o,lambda:2.)

    def test_native_fcl_accepts_only_internal_fixed_assembly_overlap(self):
        self.assertFalse(self.collision_fixture()['collisions'])

    def test_native_fcl_detects_nonadjacent_self_collision_on_each_arm(self):
        for s in ('left','right','third'):
            with self.subTest(side=s):
                pair=(s+'/base',s+'/tool')
                answer=self.collision_fixture(pair)
                self.assertIn(frozenset(pair),{frozenset(p) for p in answer['collisions']})

    def test_native_fcl_detects_cross_arm_and_environment_collisions(self):
        for pair in (('left/base','right/tool'),('right/base','third/tool'),('third/tool','table')):
            with self.subTest(pair=pair):
                self.assertIn(frozenset(pair),{frozenset(p) for p in self.collision_fixture(pair)['collisions']})

    def test_native_fcl_four_mm_is_still_a_warning(self):
        pair=('left/base','right/tool');answer=self.collision_fixture(pair,gap=.004)
        self.assertFalse(answer['collisions'])
        self.assertIn(frozenset(pair),{frozenset(p) for p in answer['warnings']})

    def test_shared_body_keeps_cross_branch_pairs_without_duplicates(self):
        t,o,k=fixture();art=t.robot.left_entity
        for key in list(k):
            if key.startswith('right/'):del k[key];del o[key]
        names={l.name:l for l in art.links}
        for n in ('second_a','second_b','second_tool'):
            names[n]=NS(name=n);art.links.append(names[n]);o['left/'+n]=object();k['left/'+n]='left'
        branches=[NS(parent_link=names[a],child_link=names[b],type=kind) for a,b,kind in
                  [('base','second_a','revolute'),('second_a','second_b','revolute'),('second_b','second_tool','fixed')]]
        art.joints.extend(branches);t.robot.right_entity=art;t.robot.right_arm_joints=[branches[0]]
        pairs=self.pairs(t,o,k)
        self.assertIn(frozenset(('left/tool','left/second_tool')),pairs)
        self.assertIn(frozenset(('left/base','third/tool')),pairs)
        self.assertIn(frozenset(('left/second_tool','table')),pairs)

    def test_distinct_entities_with_duplicate_key_fail_closed(self):
        t,o,k=fixture();t.robot.right_entity.name='left'
        with self.assertRaisesRegex(ValueError,'identity'):self.pairs(t,o,k)

    def test_cycle_and_multiple_parents_fail_closed(self):
        for mode in ('cycle','multiple_parent'):
            t,o,k=fixture();art=t.robot.third_entity;links={l.name:l for l in art.links}
            child='base' if mode=='cycle' else 'a'
            art.joints.append(NS(parent_link=links['finger'],child_link=links[child],type='fixed'))
            with self.subTest(mode=mode),self.assertRaises(ValueError):self.pairs(t,o,k)


if __name__=='__main__':unittest.main()
