import ast,json,tempfile,unittest
from pathlib import Path
from unittest.mock import Mock
import h5py
from description.utils.generate_episode_instructions import generate_episode_descriptions
from envs.task_support.stack_blocks_triarm import collection_validation as validation

ROOT=Path(__file__).resolve().parents[1]
PARAMS={'{A}':'blue cube','{B}':'red cube','{C}':'green cube'}


class LanguageCollectionTests(unittest.TestCase):
    def test_actual_scene_parameters_generate_descriptive_task_language(self):
        rows=generate_episode_descriptions('stack_blocks_triarm',[PARAMS],4)
        self.assertEqual(len(rows),1)
        for split in ('seen','unseen'):
            self.assertEqual(len(rows[0][split]),4)
            for text in rows[0][split]:
                self.assertTrue(all(color in text.lower() for color in ('blue','red','green')))
                self.assertNotIn('{',text)

    def test_new_panda_collection_does_not_silently_use_generic_fallback(self):
        module=ast.parse((ROOT/'scripts/collect_data.py').read_text())
        function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='build_episode_instructions')
        namespace={'generate_episode_descriptions':Mock(return_value=[]),'json':json,'os':__import__('os')}
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(ROOT/'scripts/collect_data.py'),'exec'),namespace)
        with tempfile.TemporaryDirectory() as t:
            args=dict(task_name='stack_blocks_triarm',panda_stack_collection_v1=True,language_num=4,save_path=t)
            with self.assertRaises(ValueError):namespace['build_episode_instructions'](args,{'info':PARAMS},0)

    def test_language_qc_binds_scene_template_instruction_and_hdf5(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'instruction').mkdir();path=root/'sample.hdf5'
            rows=generate_episode_descriptions('stack_blocks_triarm',[PARAMS],4)
            self.assertTrue(rows)
            content={k:rows[0][k] for k in ('seen','unseen')}
            instruction=root/'instruction/episode_0000000.json';instruction.write_text(json.dumps(content))
            (root/'scene_info.json').write_text(json.dumps({'episode_0':{'info':PARAMS}}))
            with h5py.File(path,'w') as f:f['instructions']=json.dumps(content['seen'])
            args=dict(now_ep_num=0,language_num=4)
            self.assertEqual(validation._validate_panda_language(root,args,path)['seen'],4)
            with h5py.File(path,'a') as f:del f['instructions'];f['instructions']=json.dumps(['wrong'])
            with self.assertRaises(ValueError):validation._validate_panda_language(root,args,path)
            instruction.write_text(json.dumps(dict(seen=['stack blocks triarm'],unseen=['stack blocks triarm'])))
            with self.assertRaises(ValueError):validation._validate_panda_language(root,args,path)

if __name__=='__main__':unittest.main()
