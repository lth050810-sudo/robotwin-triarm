import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
from envs.utils.action import ArmTag


class PandaTargetTagTests(unittest.TestCase):
    def test_contact_records_and_public_tags_resolve_same_target(self):
        task=object.__new__(FactoryProbe)
        task._triarm_contact=NS(_foundation=lambda:None,_middle=lambda:None,
            foundation={'target':[1,2,3]},middle={'target':[4,5,6]})
        parent=FactoryProbe.__mro__[1]
        with patch.object(parent,'get_sort_target',lambda self,tag:[tag.canonical]):
            for arm,expected in [('arm_0',['arm_0']),('arm_1',[1,2,3]),('arm_2',[4,5,6])]:
                for tag in (arm,ArmTag(arm),NS(canonical=arm)):
                    with self.subTest(arm=arm,tag=tag):
                        self.assertEqual(task.get_sort_target(tag),expected)

    def test_invalid_record_tag_still_rejected(self):
        task=object.__new__(FactoryProbe)
        with self.assertRaises(ValueError):task.get_sort_target(NS(canonical='arm_3'))

if __name__=='__main__':unittest.main()
