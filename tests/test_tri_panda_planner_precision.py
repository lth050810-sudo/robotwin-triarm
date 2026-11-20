import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
from envs.robot import planner
from scripts.robot_config import resolve_robot_config
from test_tri_panda_config import panda_config


class PandaPlannerPrecisionTests(unittest.TestCase):
    def construct(self,**kwargs):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'planner.yml';p.write_text('planner:\n  frame_bias: [0, 0, 0]\n')
            with patch.object(planner.MotionGenConfig,'load_from_robot_config') as load,patch.object(planner,'MotionGen',return_value=Mock()):
                planner.CuroboPlanner(NS(p=[0,0,0]),[],[],yml_path=str(p),**kwargs)
                return load.call_args_list

    def test_single_and_batch_panda_goals_use_same_explicit_precision(self):
        precision=dict(position_threshold=.0001,rotation_threshold=.001)
        calls=self.construct(goal_precision=precision)
        self.assertEqual(len(calls),2)
        for call in calls:
            for k,v in precision.items():self.assertEqual(call.kwargs[k],v)

    def test_legacy_constructor_keeps_upstream_defaults(self):
        for call in self.construct():
            self.assertNotIn('position_threshold',call.kwargs)
            self.assertNotIn('rotation_threshold',call.kwargs)

    def test_invalid_precision_cannot_silently_broaden_goal_tolerance(self):
        for p in ({},{'position_threshold':float('nan'),'rotation_threshold':.001},
                  {'position_threshold':.01,'rotation_threshold':.001}):
            with self.subTest(value=p),self.assertRaises(ValueError):self.construct(goal_precision=p)

    def test_panda_resolver_binds_precision_into_execution_identity(self):
        args=resolve_robot_config(panda_config())[0]
        for side in ('left','right','third'):
            self.assertEqual(args[side+'_embodiment_config'].get('planner_precision'),
                             dict(position_threshold=.0001,rotation_threshold=.001))

if __name__=='__main__':unittest.main()
