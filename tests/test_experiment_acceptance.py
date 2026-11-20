import unittest, importlib.util
from copy import deepcopy

class AcceptanceTests(unittest.TestCase):
    def assess(self, run, timing):
        self.assertIsNotNone(importlib.util.find_spec('scripts.experiment_acceptance'),
                             'Missing maintained experiment gate')
        from scripts.experiment_acceptance import assess
        return assess(run,timing)
    def good(self):
        return dict(passed=True,source_unchanged=True,episodes=[dict(passed=True,
            phases={'planning':{'passed':True},'replay':{'passed':True}},
            data_validation={'recording_schema_version':2,'transitions':10},cache_validation={'matched':True,'transitions_compared':10},panda_data_validation={'passed':True})])
    def timing(self):
        return dict(current_budget_s=.1,current_returns=dict(calls=10,rejected=0,outliers=[]))
    def test_success_with_outer_overrun_is_not_all_passed(self):
        t=self.timing();t['current_returns']['outliers']=[dict(accepted=True,wall_s=.101,inner_elapsed_s=.03)]
        a=self.assess(self.good(),t)
        self.assertFalse(a['passed']);self.assertEqual(a['failures'],['outer_query_overrun'])
    def test_old_good_record_stays_passed(self):
        self.assertTrue(self.assess(self.good(),self.timing())['passed'])
    def test_categories_are_independent(self):
        r=self.good();r['passed']=False;r['episodes'][0]['phases']['replay']['passed']=False
        r['episodes'][0]['data_validation']['passed']=False
        t=self.timing();t['current_returns']['rejected']=2
        t['current_returns']['outliers']=[dict(accepted=False,wall_s=.12,inner_elapsed_s=.11,reason='WORLD_UNVERIFIED',detail='deadline'),
                                         dict(accepted=False,wall_s=.01,inner_elapsed_s=.01,reason='COLLISION',detail='contact')]
        a=self.assess(r,t)
        self.assertEqual(set(a['failures']),{'physical_task_failed','data_verification_failed','collision_rejected','internal_query_timeout','outer_query_overrun'})
    def test_missing_or_nonfinite_timing_cannot_pass(self):
        for t in [{},dict(current_budget_s=.1,current_returns=dict(calls=10,rejected=0,outliers=[dict(wall_s=float('nan'))]))]:
            self.assertFalse(self.assess(self.good(),t)['passed'])
    def test_rejected_without_classification_is_preserved(self):
        t=self.timing();t['current_returns']['rejected']=1
        self.assertIn('unclassified_query_rejection',self.assess(self.good(),t)['failures'])


    def test_summary_cannot_hide_unpublished_episode(self):
        r=self.good();r['episodes'][0]['passed']=False
        self.assertFalse(self.assess(r,self.timing())['passed'])

if __name__=='__main__':unittest.main()
