"""Task-only correction of the measured third-grasp horizontal lever arm."""
import ast,os,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')

class GraspCenterTests(unittest.TestCase):
    def make(self,base):
        path=Path(os.getenv('TASK_CANDIDATE',ROOT/'envs/sort_woodenblocks_triarm.py'))
        cls=next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.ClassDef))
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_sort_grasp_candidates')
        ns=dict(np=np,CONFIGS=NS(ROTATE_NUM=3),
                transforms=NS(_toPose=lambda x:NS(p=np.array(x[:3],dtype=float)),rotate_along_axis=lambda origin,*a,**kw:list(origin)),
                t3d=NS(quaternions=NS(quat2mat=lambda q:np.eye(3))))
        module=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]));exec(compile(module,str(path),'exec'),ns)
        task=NS(robot=NS(third_entity_origin_pose=NS(p=np.array(base,dtype=float)),third_rotate_lim=(0.,1.)))
        return lambda arm:ns['_sort_grasp_candidates'](task,[.2,.3,.4,1,0,0,0],[0,0,0,1,0,0,0],NS(canonical=arm)),task
    def test_measured_longitudinal_offset_is_centered_without_lowering(self):
        candidates,_=self.make([0,1,0]);poses=candidates('arm_2')
        for pose in poses:
            self.assertAlmostEqual(pose[0],.18)
            self.assertAlmostEqual(pose[2],.4)
            self.assertEqual(pose[3:],[1,0,0,0])
            correction=pose[1]-.3
            self.assertLess(abs(.004458431952338842+correction),.0001)
    def test_correction_tracks_horizontal_base_bearing(self):
        candidates,_=self.make([1,0,2]);pose=candidates('arm_2')[0]
        self.assertAlmostEqual(pose[0],.1755);self.assertAlmostEqual(pose[1],.3);self.assertAlmostEqual(pose[2],.4)
    def test_dual_arm_candidates_are_delegated_unchanged(self):
        candidates,task=self.make([0,1,0]);sentinel=object()
        task.robot.create_target_pose_list=lambda *args:sentinel
        self.assertIs(candidates('arm_0'),sentinel);self.assertIs(candidates('arm_1'),sentinel)
    def test_undefined_horizontal_direction_is_rejected(self):
        candidates,_=self.make([0,0,1])
        with self.assertRaises(ValueError):candidates('arm_2')

if __name__=='__main__':unittest.main(verbosity=2)
