"""Source-only tests: no environment, physics or renderer imports."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path('/root/robotwin-triarm/RoboTwin-src')
NAME = 'sort_woodenblocks_triarm'

def task_class():
    tree = ast.parse((ROOT / 'envs' / (NAME + '.py')).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    ns = {'np': np, 'Base_Task': object}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<source-only>', 'exec'), ns)
    return ns[NAME]

def assert_sort_protocol(source):
    """Task-specific straight-line contract; parse only, never execute a candidate.

    Deliberately restrict this example to its approved sequential plan. The
    general generator still supports other task workflows independently.
    """
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'play_once']
    assert len(functions) == 1
    body = functions[0].body
    assert len(body) == 19, 'Require three arm declarations, fifteen guarded moves and final return'
    for index, arm in enumerate(('a', 'b', 'c')):
        assert ast.unparse(body[index]) == arm + " = ArmTag('arm_" + str(index) + "')"
        expected = ('grasp_actor', 'move_by_displacement', 'place_actor', 'move_by_displacement', 'back_to_origin')
        for offset, method in enumerate(expected):
            guard = body[3 + index * 5 + offset]
            assert isinstance(guard, ast.If) and not guard.orelse
            assert len(guard.body) == 1 and isinstance(guard.body[0], ast.Return) and guard.body[0].value is None
            assert isinstance(guard.test, ast.UnaryOp) and isinstance(guard.test.op, ast.Not)
            move = guard.test.operand
            assert isinstance(move, ast.Call) and ast.unparse(move.func) == 'self.move'
            assert len(move.args) == 1 and not move.keywords
            action = move.args[0]
            assert isinstance(action, ast.Call) and ast.unparse(action.func) == 'self.' + method
            kw = {k.arg: k.value for k in action.keywords}
            if method in ('grasp_actor', 'place_actor'):
                assert [ast.unparse(n) for n in action.args] == ['self.block_' + str(index), arm]
            else:
                assert [ast.unparse(n) for n in action.args] == [arm]
            if method == 'move_by_displacement':
                assert set(kw) == {'z'} and ast.literal_eval(kw['z']) == .10
            elif method == 'place_actor':
                assert ast.unparse(kw.pop('target_pose')) == 'self.get_sort_target(' + arm + ')'
                assert {k: ast.literal_eval(v) for k, v in kw.items()} == dict(pre_dis=.08, dis=0., is_open=True, constrain='free', pre_dis_axis=[0., 0., -1.])
                assert all(type(x) is float for x in ast.literal_eval(kw['pre_dis_axis']))
            elif method == 'grasp_actor':
                assert set(kw) == {'contact_point_id', 'pre_grasp_dis'}
                assert ast.literal_eval(kw['contact_point_id']) in (0, 1)
                assert ast.literal_eval(kw['pre_grasp_dis']) == .08
            else:
                assert not kw
    assert ast.unparse(body[-1]) == 'return self.info'

class Pose:
    def __init__(self, xy, z=.7429469973156229):
        self.matrix = np.eye(4)
        self.matrix[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        self.matrix[:3, 3] = [*xy, z]
    def to_transformation_matrix(self):
        return self.matrix.copy()

class SortTaskTests(unittest.TestCase):
    def fixture(self):
        cls = task_class()
        obj = cls()
        obj.table_z_bias = 0
        obj._sim_time = 0.
        obj._sim_step = 0
        obj._sort_ready = True
        obj._sort_last_time = None
        obj._sort_last_step = None
        obj._sort_previous = None
        obj._sort_stable_since = None
        obj._sort_success = False
        obj.robot = SimpleNamespace(**{'is_' + side + '_gripper_open': lambda: True
                                      for side in ('left', 'right', 'third')})
        obj._actor_contacts_arm_gripper = lambda actor, arm: False
        for name, xy in zip(cls.BLOCKS, cls.GOALS):
            pose = Pose(xy)
            setattr(obj, name, SimpleNamespace(get_pose=lambda pose=pose: pose))
        return obj

    def advance(self, obj, n=12):
        for _ in range(n):
            obj._sim_step += 1
            obj._sim_time += .05
            obj._update_sort_success()

    def test_new_environment_source_exists_and_compiles(self):
        path = ROOT / 'envs' / (NAME + '.py')
        compile(path.read_text(), str(path), 'exec')

    def test_correct_released_placements_require_physical_time(self):
        obj = self.fixture()
        self.advance(obj, 4)
        self.assertFalse(obj.check_success())
        self.advance(obj, 8)
        self.assertTrue(obj.check_success())

    def test_repeated_queries_cannot_accumulate_success(self):
        obj = self.fixture()
        self.advance(obj, 2)
        for _ in range(1000):
            obj._update_sort_success()
            self.assertFalse(obj.check_success())

    def test_wrong_zone_outside_edge_floating_tipped_and_nonfinite_fail(self):
        for change in ('wrong', 'edge', 'floating', 'tipped', 'nan'):
            with self.subTest(change=change):
                obj = self.fixture()
                m = obj.block_0.get_pose().matrix
                if change == 'wrong': m[0, 3] = obj.GOALS[1][0]
                if change == 'edge': m[0, 3] += .11
                if change == 'floating': m[2, 3] += .02
                if change == 'tipped': m[:3, :3] = np.eye(3)
                if change == 'nan': m[0, 3] = np.nan
                self.advance(obj)
                self.assertFalse(obj.check_success())

    def test_gripper_closed_or_contact_prevents_success(self):
        for reason in ('closed', 'contact'):
            obj = self.fixture()
            if reason == 'closed': obj.robot.is_third_gripper_open = lambda: False
            else: obj._actor_contacts_arm_gripper = lambda actor, arm: arm == 'arm_2'
            self.advance(obj)
            self.assertFalse(obj.check_success())

    def test_motion_and_leaving_goal_reset_success(self):
        obj = self.fixture()
        for _ in range(12):
            obj.block_0.get_pose().matrix[0, 3] += .001
            self.advance(obj, 1)
        self.assertFalse(obj.check_success())
        self.advance(obj)
        self.assertTrue(obj.check_success())
        obj.block_0.get_pose().matrix[0, 3] += .2
        self.advance(obj, 1)
        self.assertFalse(obj.check_success())

    def test_table_height_bias_and_initial_layout(self):
        obj = self.fixture()
        obj.table_z_bias = -.025
        for name in obj.BLOCKS:
            getattr(obj, name).get_pose().matrix[2, 3] -= .025
        self.advance(obj)
        self.assertTrue(obj.check_success())
        obj = self.fixture()
        for name, xy in zip(obj.BLOCKS, obj.STARTS):
            getattr(obj, name).get_pose().matrix[:2, 3] = xy
        self.advance(obj)
        self.assertFalse(obj.check_success())

    def test_real_input_prompt_and_response_validate(self):
        from code_gen.task_input import load_task_info
        from code_gen.triarm_generation import build_prompt, validate_response
        folder = ROOT / 'code_gen/examples' / NAME
        task = load_task_info(folder / 'task_info.json', root=ROOT)
        context = json.loads(build_prompt(task).split('Task and robot context:\n')[1])
        self.assertEqual(context['arm_order'], ['arm_0', 'arm_1', 'arm_2'])
        for metadata in context['task']['actor_list'].values():
            self.assertEqual(metadata['point_counts']['contact'], 2)
        source = (folder / 'response.py.txt').read_text()
        compile(validate_response(source, task), '<candidate>', 'exec')
        with self.assertRaises(ValueError):
            validate_response(source.replace('self.block_2, c', 'self.block_1, c'), task)
        with self.assertRaises(ValueError):
            validate_response(source.replace('contact_point_id=0', 'contact_point_id=9'), task)

    def test_complete_sequential_sort_protocol(self):
        source = (ROOT / 'code_gen/examples' / NAME / 'response.py.txt').read_text()
        assert_sort_protocol(source)

    def test_protocol_rejects_missing_place_wrong_order_wrong_target_and_fake_participation(self):
        source = (ROOT / 'code_gen/examples' / NAME / 'response.py.txt').read_text()
        tree = ast.parse(source)
        mutations = []
        for slot in (4, 5, 6, 10, 15):
            altered = ast.parse(source)
            del altered.body[0].body[slot]
            mutations.append(ast.unparse(altered))
        altered = ast.parse(source)
        body = altered.body[0].body
        body[4], body[5] = body[5], body[4]
        mutations += [ast.unparse(altered), source.replace('self.get_sort_target(c)', 'self.get_sort_target(a)'),
                      source.replace('is_open=True', 'is_open=False'),
                      source.replace('self.grasp_actor(self.block_2, c, contact_point_id=1, pre_grasp_dis=0.08)', 'self.open_gripper(c)'),
                      source.replace('z=0.10', 'z=0.0'),
                      source.replace('pre_dis_axis=[0.0, 0.0, -1.0]', 'pre_dis_axis=[0.0, 0.0, 1.0]')]
        for altered in mutations:
            self.assertNotEqual(altered, source, "Negative fixture must mutate the valid example")
            with self.subTest(source=altered), self.assertRaises(AssertionError):
                assert_sort_protocol(altered)

if __name__ == '__main__':
    unittest.main()
