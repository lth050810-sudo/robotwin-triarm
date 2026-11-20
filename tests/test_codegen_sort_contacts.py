"""Exercise the task's actual contact method, not a replacement lambda."""
from types import SimpleNamespace as NS
import unittest
from test_codegen_woodenblock_sort import task_class

def contact(a, b):
    return NS(bodies=[NS(entity=a), NS(entity=b)])

class SortContactTests(unittest.TestCase):
    def fixture(self):
        obj = task_class()()
        self.assertTrue(callable(getattr(obj, '_actor_contacts_arm_gripper', None)),
                        'Actual task class must provide its contact callback')
        fingers = [[NS(name='same_finger'), NS(name='same_finger')] for _ in range(3)]
        obj.robot = NS(**{side + '_gripper': [(NS(child_link=NS(entity=e)), 1., 0.) for e in fingers[i]]
                         for i, side in enumerate(('left', 'right', 'third'))})
        rows = []
        obj.scene = NS(get_contacts=lambda: rows)
        actor = NS(actor=NS(name='block'))
        return obj, actor, fingers, rows

    def test_real_task_callback_exists_and_no_contacts_returns_false(self):
        obj, actor, fingers, rows = self.fixture()
        for i in range(3):
            self.assertFalse(obj._actor_contacts_arm_gripper(actor, 'arm_' + str(i)))

    def test_each_arm_each_finger_both_body_orders(self):
        obj, actor, fingers, rows = self.fixture()
        for arm in range(3):
            for finger in fingers[arm]:
                for a, b in ((actor.actor, finger), (finger, actor.actor)):
                    rows[:] = [contact(a, b)]
                    for queried in range(3):
                        self.assertEqual(obj._actor_contacts_arm_gripper(actor, 'arm_' + str(queried)), queried == arm)

    def test_equal_names_and_equal_fields_do_not_confuse_entity_identity(self):
        obj, actor, fingers, rows = self.fixture()
        rows[:] = [contact(actor.actor, NS(name='same_finger'))]
        self.assertFalse(obj._actor_contacts_arm_gripper(actor, 'arm_0'))
        rows[:] = [contact(NS(name='block'), fingers[0][0])]
        self.assertFalse(obj._actor_contacts_arm_gripper(actor, 'arm_0'))

    def test_other_object_table_and_palm_contacts_do_not_count_as_finger_contact(self):
        obj, actor, fingers, rows = self.fixture()
        rows[:] = [contact(NS(name='other_block'), fingers[0][0]),
                   contact(actor.actor, NS(name='table')), contact(actor.actor, NS(name='palm'))]
        for i in range(3):
            self.assertFalse(obj._actor_contacts_arm_gripper(actor, 'arm_' + str(i)))

    def test_contact_can_be_found_after_unrelated_contacts_and_with_canonical_tag(self):
        obj, actor, fingers, rows = self.fixture()
        rows[:] = [contact(NS(), NS()), contact(fingers[2][1], actor.actor)]
        self.assertTrue(obj._actor_contacts_arm_gripper(actor, NS(canonical='arm_2')))

    def test_invalid_arm_or_broken_contact_data_fail_explicitly(self):
        obj, actor, fingers, rows = self.fixture()
        with self.assertRaises(ValueError):
            obj._actor_contacts_arm_gripper(actor, 'arm_3')
        obj.robot.third_gripper = []
        with self.assertRaises(ValueError):
            obj._actor_contacts_arm_gripper(actor, 'arm_2')
        rows[:] = [NS(bodies=[NS(entity=actor.actor)])]
        with self.assertRaises(ValueError):
            obj._actor_contacts_arm_gripper(actor, 'arm_0')

if __name__ == '__main__':
    unittest.main()
