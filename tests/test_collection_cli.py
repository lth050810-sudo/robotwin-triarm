import contextlib,io,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts import collect_data
class CollectionCliTest(unittest.TestCase):
 def test_fixed_seeds_route_to_transaction_with_requested_output(self):
  task=object()
  with patch.object(collect_data,'class_decorator',return_value=task),patch.object(collect_data,'run_fixed_collection',create=True,return_value={'passed':True}) as fixed,patch.object(collect_data,'run') as legacy,contextlib.redirect_stdout(io.StringIO()):
   result=collect_data.main('sort_woodenblocks_triarm','triarm_clean',fixed_seeds=[0,1,2],output_root='/new-data')
  self.assertTrue(result['passed']);self.assertIs(fixed.call_args.args[0],task);self.assertEqual(fixed.call_args.args[2:],([0,1,2],'/new-data'));legacy.assert_not_called()
 def test_legacy_call_keeps_legacy_runner(self):
  with patch.object(collect_data,'class_decorator',return_value=object()),patch.object(collect_data,'run') as old,patch.object(collect_data,'run_fixed_collection',create=True) as fixed,contextlib.redirect_stdout(io.StringIO()):
   collect_data.main('pick_cube','demo_clean')
  old.assert_called_once();fixed.assert_not_called()
 def test_incomplete_fixed_mode_arguments_rejected_before_loading(self):
  for kw in (dict(fixed_seeds=[0]),dict(output_root='/new')):
   with patch.object(collect_data,'class_decorator') as loader:
    with self.assertRaises(ValueError):collect_data.main('x','triarm_clean',**kw)
    loader.assert_not_called()
if __name__=='__main__':unittest.main()
