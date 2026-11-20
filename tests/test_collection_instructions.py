import contextlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import collect_data
from scripts.collection_pipeline import _sources
from description.utils.generate_episode_instructions import generate_episode_descriptions
class CollectionInstructionsTest(unittest.TestCase):
 def test_real_task_instructions_include_all_destinations(self):
  result=generate_episode_descriptions('sort_woodenblocks_triarm',[{'{A}':'triarm_woodenblock_annotated/base3'}],4)
  self.assertEqual(len(result),1)
  for split in ('seen','unseen'):
   self.assertEqual(len(result[0][split]),4)
   for value in result[0][split]:
    for color in ('red','blue','green'):self.assertIn(color,value)
    self.assertNotIn('{',value)
 def test_formal_builder_writes_episode_instructions(self):
  with tempfile.TemporaryDirectory() as d:
   value=collect_data.build_episode_instructions(dict(task_name='sort_woodenblocks_triarm',save_path=d,language_num=4),{'info':{'{A}':'triarm_woodenblock_annotated/base3'}},2)
   stored=json.loads((Path(d)/'instruction/episode_0000002.json').read_text())
   self.assertEqual(stored,{k:value[k] for k in ('seen','unseen')})
   self.assertNotEqual(value['seen'],['sort woodenblocks triarm'])
 def test_missing_template_fails_before_physics_or_output_creation(self):
  with patch('description.utils.generate_episode_instructions.load_task_instructions',side_effect=FileNotFoundError('missing template')),patch.object(collect_data,'class_decorator',return_value=object()),patch.object(collect_data,'run_fixed_collection') as runner,contextlib.redirect_stdout(io.StringIO()):
   with self.assertRaises(FileNotFoundError):collect_data.main('sort_woodenblocks_triarm','triarm_clean',fixed_seeds=[0],output_root='/never-created')
   runner.assert_not_called()
 def test_instruction_sources_are_part_of_collection_provenance(self):
  self.assertIn('description/task_instruction/sort_woodenblocks_triarm.json',_sources())
if __name__=='__main__':unittest.main()
