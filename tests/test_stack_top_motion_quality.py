import importlib, unittest


class MotionQualityTests(unittest.TestCase):
    def module(self):
        return importlib.import_module('stack_top_motion_quality')

    def rows(self, heights):
        return [{'step':i,'poses':[[[1,0,0,0],[0,1,0,0],[0,0,1,z],[0,0,0,1]]]*3}
                for i,z in enumerate(heights)]

    def test_measures_actual_excursion_and_running_low_reversal(self):
        result=self.module().segment_metrics(self.rows([.90,.899,.901,.900]),0,3)
        self.assertAlmostEqual(result['z_span_m'],.002)
        self.assertAlmostEqual(result['upward_reversal_m'],.002)

    def test_short_missing_duplicate_or_nonfinite_evidence_is_rejected(self):
        for rows in [self.rows([.9]),self.rows([.9,.9])[::2],self.rows([.9,float('nan')]),
                     self.rows([.9,.9])+self.rows([.9])[0:1]]:
            with self.subTest(rows=rows),self.assertRaises(ValueError):self.module().segment_metrics(rows,0,1)

    def test_large_bounce_is_not_hidden_by_equal_endpoints(self):
        result=self.module().segment_metrics(self.rows([.9,.91,.9]),0,2)
        self.assertGreater(result['z_span_m'],.002)
        self.assertGreater(result['upward_reversal_m'],.002)


if __name__=='__main__':unittest.main()
