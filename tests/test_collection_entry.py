"""Formal collection task selection; no simulator needed for these tests."""
import importlib,sys,types,unittest
from unittest.mock import patch
from scripts.task_entry import get_task_class
class EntryTest(unittest.TestCase):
 def test_generated_woodenblock_is_explicit(self):
  expected=type('gpt_sort_woodenblocks_triarm',(),{})
  module=types.SimpleNamespace(gpt_sort_woodenblocks_triarm=expected)
  with patch('scripts.task_entry.importlib.import_module',return_value=module) as load:
   self.assertIs(get_task_class('sort_woodenblocks_triarm'),expected)
   load.assert_called_once_with('envs_gen.gpt_sort_woodenblocks_triarm')
 def test_legacy_task_keeps_original_module_and_class(self):
  expected=type('pick_cube',(),{})
  with patch('scripts.task_entry.importlib.import_module',return_value=types.SimpleNamespace(pick_cube=expected)) as load:
   self.assertIs(get_task_class('pick_cube'),expected);load.assert_called_once_with('envs.pick_cube')
 def test_missing_registered_expert_fails_without_environment_fallback(self):
  with patch('scripts.task_entry.importlib.import_module',side_effect=ModuleNotFoundError('missing')) as load:
   with self.assertRaises(ModuleNotFoundError):get_task_class('sort_woodenblocks_triarm')
   self.assertEqual(load.call_count,1)
 def test_invalid_task_names_fail_before_import(self):
  for name in ('../task','a.b','',None,'task-name'):
   with self.subTest(name=name),patch('scripts.task_entry.importlib.import_module') as load:
    with self.assertRaises(ValueError):get_task_class(name)
    load.assert_not_called()
 def test_entry_must_be_a_class(self):
  with patch('scripts.task_entry.importlib.import_module',return_value=types.SimpleNamespace(pick_cube=42)):
   with self.assertRaises(TypeError):get_task_class('pick_cube')
if __name__=='__main__':unittest.main()
