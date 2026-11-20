"""Prompt and real placement-math tests. Never import a simulation module."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
import unittest
from unittest.mock import patch
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from code_gen import triarm_generation as api
from code_gen.task_info import TRIARM_TASKS
from test_codegen_woodenblock_sort import task_class

ROOT = Path('/root/robotwin-triarm/RoboTwin-src')
FOLDER = ROOT / 'code_gen/examples/sort_woodenblocks_triarm'

def qmat(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()

def matq(m):
    return Rotation.from_matrix(m).as_quat()[[3, 0, 1, 2]]

class MathPose:
    def __init__(self, p, q):
        self.p, self.q = np.array(p, dtype=float), np.array(q, dtype=float)
    def to_transformation_matrix(self):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = qmat(self.q), self.p
        return m

def pure_runtime():
    ns = dict(np=np, Literal=Literal, Actor=object, ArmTag=object,
              sapien=SimpleNamespace(Pose=MathPose),
              t3d=SimpleNamespace(quaternions=SimpleNamespace(quat2mat=qmat, mat2quat=matq),
                  axangles=SimpleNamespace(axangle2mat=lambda axis, angle: Rotation.from_rotvec(np.asarray(axis) * angle / np.linalg.norm(axis)).as_matrix())),
              _toPose=lambda p: p if isinstance(p, MathPose) else MathPose(p[:3], p[3:]))
    tree = ast.parse((ROOT / 'envs/utils/transforms.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('get_align_matrix', 'get_product_vector', 'get_place_pose')]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<real-placement-math>', 'exec'), ns)
    ns['transforms'] = SimpleNamespace(_toPose=ns['_toPose'])
    tree = ast.parse((ROOT / 'envs/_base_task.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Base_Task')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_place_pose')
    node.name = 'base_place'
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<real-base-placement-math>', 'exec'), ns)
    return ns

class PromptFrameTests(unittest.TestCase):
    def test_helpers_are_documented_from_source_without_import(self):
        task = dict(TRIARM_TASKS['place_three_objects_tray_triarm'])
        task['task_helpers'] = ['documented', 'undocumented']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'envs').mkdir()
            path = root / 'envs' / (task['task_name'] + '.py')
            path.write_text('raise RuntimeError("must never import")\nclass Task:\n'
                            '    def documented(self, arm_tag):\n'
                            '        """World target frame; metres; float direction [0., 0., -1.]."""\n'
                            '        raise RuntimeError("must never call")\n'
                            '    def undocumented(self):\n        pass\n')
            with patch.object(api, 'ROOT', root):
                docs = api._task_helper_descriptions(task)
            self.assertIn('World target frame', docs['documented'])
            self.assertIn('not documented', docs['undocumented'])

    def test_actual_woodenblock_prompt_has_helper_contract_and_no_foreign_actors(self):
        task = json.loads((FOLDER / 'task_info.json').read_text())
        prompt = api.build_prompt(task)
        context = json.loads(prompt.split('Task and robot context:\n')[1])
        for foreign in ('self.bottle', 'self.cup', '__ACTOR_'):
            self.assertNotIn(foreign, prompt)
        doc = context['task_helper_descriptions']['get_sort_target']
        for required in ('world', 'local +Y', 'functional_point_id=None', '[0.0, 0.0, -1.0]'):
            self.assertIn(required, doc)
        self.assertIn('free does not preserve', prompt)

    def test_task_target_keeps_upright_and_preplacement_above_surface(self):
        ns = pure_runtime()
        obj = task_class()()
        for arm in range(3):
            for bias in (0., -.025):
                obj.table_z_bias = bias
                target = obj.get_sort_target(SimpleNamespace(canonical='arm_' + str(arm)))
                pose = MathPose([0., 0., 1.], obj.UPRIGHT)
                actor = SimpleNamespace(get_pose=lambda: pose)
                ee = [0., -.1, 1.1, 1., 0., 0., 0.]
                fake = SimpleNamespace(plan_success=True, get_arm_pose=lambda arm: ee)
                # The same literals used by the generated candidate must survive
                # the public method's numpy normalization and target-local offset.
                fn = ast.parse((FOLDER / 'response.py.txt').read_text()).body[0]
                call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'place_actor')
                kw = {k.arg: k.value for k in call.keywords}
                direction = ast.literal_eval(kw['pre_dis_axis'])
                result = []
                for distance in (.08, 0.):
                    placed_ee = ns['base_place'](fake, actor, None, target, constrain='free', pre_dis=distance, pre_dis_axis=direction)
                    # Recover object pose using the unchanged rigid grasp relation.
                    rotation = qmat(placed_ee[3:]) @ qmat(ee[3:]).T
                    position = np.array(placed_ee[:3]) + rotation @ (pose.p - ee[:3])
                    orientation = rotation @ qmat(pose.q)
                    np.testing.assert_allclose(orientation[:, 1], [0, 0, 1], atol=1e-12)
                    np.testing.assert_allclose(position[:2], obj.GOALS[arm], atol=1e-12)
                    result.append(position)
                self.assertAlmostEqual(result[0][2] - result[1][2], .08)
                self.assertAlmostEqual(result[1][2] + obj.LOCAL_MIN[1], obj.SURFACE_Z + bias, places=7)

    def test_old_actor_quaternion_target_reproduces_tipping(self):
        ns = pure_runtime()
        obj = task_class()()
        pose = MathPose([0, 0, 1], obj.UPRIGHT)
        target = [0, 0, .743, *obj.UPRIGHT]
        result = ns['get_place_pose'](pose, target, constrain='free')
        self.assertLess(qmat(result[3:])[2, 1], .1)

if __name__ == '__main__':
    unittest.main()
