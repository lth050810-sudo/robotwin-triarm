"""Contact reads may be shared only within one synchronous classification."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock
import numpy as np
from envs.task_support.stack_blocks_triarm.factory_contact import FactoryController


class ContactSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.a=object();self.b=object()
        point=NS(position=np.array([1.,2.,3.]),normal=np.array([0.,0.,1.]),
                 impulse=np.array([0.,0.,.01]),separation=-.0001)
        self.contact=NS(bodies=[NS(entity=self.a),NS(entity=self.b)],points=[point])
        self.scene=NS(get_contacts=Mock(return_value=[self.contact]))
        self.c=object.__new__(FactoryController)
        self.c.task=NS(scene=self.scene,_sim_step=1)
        self.c._callback_live_proofs=None
        self.c._registered_free_pairs=lambda:[]

    def query(self):
        first=self.c._points(self.a,self.b,np.eye(4))
        reverse=self.c._points(self.b,self.a,np.eye(4))
        np.testing.assert_array_equal(first[0]['local'],[1,2,3])
        np.testing.assert_array_equal(reverse[0]['normal'],-first[0]['normal'])
        return {'collisions':[]}

    def test_single_native_read_and_fresh_next_query(self):
        self.c._classify_grasps=lambda answer:self.query()
        self.c.classify_current({})
        self.assertEqual(self.scene.get_contacts.call_count,1)
        self.c.classify_current({})
        self.assertEqual(self.scene.get_contacts.call_count,2)

    def test_exception_discards_snapshot(self):
        def bad(answer):
            self.query();raise ValueError('original rejection')
        self.c._classify_grasps=bad
        with self.assertRaisesRegex(ValueError,'original rejection'):self.c.classify_current({})
        self.scene.get_contacts.return_value=[]
        self.assertEqual(self.c._points(self.a,self.b,np.eye(4)),[])
        self.assertIsNone(self.c._callback_live_proofs)

    def test_changed_step_or_scene_never_reuses_contacts(self):
        for change in ('step','scene'):
            with self.subTest(change=change):
                self.c.task.scene=self.scene
                def changed(answer):
                    self.c._points(self.a,self.b,np.eye(4))
                    if change=='step':self.c.task._sim_step+=1
                    else:self.c.task.scene=NS(get_contacts=Mock(return_value=[]))
                    self.c._points(self.a,self.b,np.eye(4))
                    return {'collisions':[]}
                self.c._classify_grasps=changed
                with self.assertRaisesRegex(ValueError,'Contact query state changed'):
                    self.c.classify_current({})

if __name__=='__main__':unittest.main()
