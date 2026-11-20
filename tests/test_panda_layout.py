import unittest,importlib.util,copy,random
class LayoutTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.panda_layout'),'Missing formal layout resolver')
        from scripts import panda_layout
        return panda_layout
    def test_default_and_bounded_are_deterministic_without_global_rng(self):
        m=self.api();state=random.getstate()
        fixed=m.make_layout(0,mode='fixed');self.assertEqual(fixed['starts'],[[-.24,.10],[.24,.10],[0.,.02]])
        a=m.make_layout(11001);b=m.make_layout(11001);self.assertEqual(a,b);self.assertEqual(random.getstate(),state)
        self.assertNotEqual(a['layout_id'],fixed['layout_id']);self.assertEqual(m.make_layout(55,mode='fixed')['layout_id'],fixed['layout_id'])
        for row,base in zip(a['starts'],[[-.24,.10],[.24,.10],[0.,.02]]):
            self.assertTrue(all(abs(x-y)<=.01 for x,y in zip(row,base)))
    def test_tampered_layout_and_bad_ranges_rejected(self):
        m=self.api();v=m.make_layout(5);v['starts'][0][0]+=.02
        with self.assertRaises(ValueError):m.validate_layout(v)
        for seed in [True,-1,1.5]:
            with self.assertRaises(ValueError):m.make_layout(seed)
    def test_geometry_checks_precede_physics_and_no_retry(self):
        m=self.api()
        with self.assertRaises(ValueError):m.check_geometry([[0,0],[0,0],[.1,.1]],[0,-.08])
    def test_whole_layout_split_prevents_duplicate_leakage_and_dev_reuse(self):
        m=self.api();a=m.make_layout(1,mode='fixed');b=m.make_layout(2,mode='fixed')
        rows=[dict(episode_seed=1,split='train',layout=a),dict(episode_seed=2,split='test',layout=b)]
        with self.assertRaises(ValueError):m.validate_manifest(dict(format='panda_layout_split_v1',cases=rows))
        rows[1]['split']='train';self.assertEqual(len(m.validate_manifest(dict(format='panda_layout_split_v1',cases=rows))['cases']),2)
    def test_resolve_manifest_member_and_config_identity(self):
        m=self.api();args={'seed':11001,'stack_layout_v1':{'mode':'bounded_xy','max_offset_m':.01}}
        a=m.resolve(args);self.assertEqual(a['layout_seed'],11001)
        with self.assertRaises(ValueError):m.resolve(dict(args,stack_layout_v1={'mode':'bounded_xy','max_offset_m':.02}))
if __name__=='__main__':unittest.main()

class LayoutBindingTests(unittest.TestCase):
    def test_task_reset_restores_fixed_layout_and_records_actual_metadata(self):
        from unittest.mock import patch
        from envs.stack_blocks_triarm import stack_blocks_triarm
        from envs.task_support.stack_blocks_triarm.factory_task import FactoryProbe
        from scripts.panda_layout import make_layout
        task=stack_blocks_triarm()
        with patch.object(FactoryProbe,'setup_demo',return_value=None):
            task.setup_demo(robot_mode='tri_arm',seed=11001,stack_layout_v1={'mode':'bounded_xy','max_offset_m':.01})
            self.assertEqual([list(p) for p in task.STARTS],make_layout(11001)['starts'])
            task.setup_demo(robot_mode='tri_arm',seed=0)
            self.assertEqual([list(p) for p in task.STARTS],[[-.24,.10],[.24,.10],[0.,.02]])
            self.assertIsNone(task.layout_metadata)
    def test_hdf_export_preserves_layout_and_rejects_mixed_layouts(self):
        import tempfile,json,h5py
        from pathlib import Path
        from test_recording_hdf5_semantics import fixture
        from envs.utils.pkl2hdf5 import create_xpolicylab_hdf5
        from scripts.panda_layout import make_layout
        data=fixture();layout=make_layout(11001)
        data['recording']['layout_metadata_json']=[json.dumps(layout)]*3
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'new.h5';create_xpolicylab_hdf5(data,p,[],15)
            with h5py.File(p,'r') as f:self.assertEqual(json.loads(f.attrs.get('layout_metadata','{}')),layout)
            data['recording']['layout_metadata_json'][2]=json.dumps(make_layout(11002))
            with self.assertRaises(ValueError):create_xpolicylab_hdf5(data,Path(d)/'mixed.h5',[],15)
