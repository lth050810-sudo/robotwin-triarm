"""Read real Actor source, never import it or execute a candidate."""
import copy
import unittest

from code_gen import triarm_generation as api
from code_gen.task_info import TRIARM_TASKS
from test_codegen_triarm import VALID


class ActorReadChecks(unittest.TestCase):
    def task(self):
        return copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])

    def test_wrong_actor_query_arguments_rejected(self):
        for call in ('self.cup.get_pose(123)',
                     'self.cup.get_functional_point(0, "pose", 123)',
                     'self.cup.get_functional_point(0, return_type="pose")',
                     'self.cup.get_contact_point()',
                     'self.cup.get_functional_point(0, idx=0)',
                     'self.cup.get_functional_point(*(0,))',
                     'self.cup.get_pose(**{})'):
            with self.subTest(call=call), self.assertRaises(ValueError):
                api.validate_response(VALID + '    point = ' + call + '\n', self.task())

    def test_invalid_return_modes_rejected(self):
        for value in ('"p"', '"q"', '"unknown"', 'None', '1', '["pose"]'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                api.validate_response(VALID + '    point = self.cup.get_functional_point(0, ' + value + ')\n', self.task())

    def test_query_index_is_required_integer_and_bounded(self):
        for method, index in (('get_functional_point', 'None'), ('get_contact_point', 'None'),
                              ('get_functional_point', 'True'), ('get_functional_point', '0.0'),
                              ('get_contact_point', '-1'), ('get_contact_point', '4'),
                              ('get_target_point', '99999')):
            with self.subTest(method=method, index=index), self.assertRaises(ValueError):
                api.validate_response(VALID + f'    point = self.cup.{method}({index})\n', self.task())

    def test_documented_read_calls_and_pose_components_accepted(self):
        for call in ('self.cup.get_pose()', 'self.cup.get_functional_point(0)',
                     'self.cup.get_functional_point(idx=0, ret="pose")',
                     'self.cup.get_functional_point(0, "list")',
                     'self.cup.get_contact_point(3, "matrix")'):
            with self.subTest(call=call):
                compile(api.validate_response(VALID + '    point = ' + call + '\n', self.task()), '<static>', 'exec')
        source = VALID + '    point = self.cup.get_functional_point(0, "pose")\n    position = point.p\n    orientation = point.q\n'
        compile(api.validate_response(source, self.task()), '<static>', 'exec')

    def test_nonasset_pose_cannot_be_queried_as_actor(self):
        task = self.task()
        task['actor_list']['self.goal'] = {'modelname': None}
        with self.assertRaises(ValueError):
            api.validate_response(VALID + '    point = self.goal.get_pose()\n', task)

    def test_tuple_contact_ids_rejected_like_runtime_contract(self):
        for value in ('(0, 1)', '(0,)', '()', '[(0, 1)]'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                source = VALID.replace('self.grasp_actor(self.cup, b)',
                                       'self.grasp_actor(self.cup, b, contact_point_id=' + value + ')')
                api.validate_response(source, self.task())

    def test_scalar_list_and_automatic_contact_ids_remain_valid(self):
        for value in ('0', '[0, 1]', 'None'):
            with self.subTest(value=value):
                source = VALID.replace('self.grasp_actor(self.cup, b)',
                                       'self.grasp_actor(self.cup, b, contact_point_id=' + value + ')')
                compile(api.validate_response(source, self.task()), '<static>', 'exec')
