import gzip, json, tempfile, unittest
from pathlib import Path
from summarize_qualification import summarize


class FreeStateSummaryTest(unittest.TestCase):
    def test_pregrasp_failure_has_no_contact_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);case=dict(id='visual-failure',layout_seed=1,repeat=1)
            (root/'preregistration.json').write_text(json.dumps(dict(cases=[case],inputs={})))
            out=root/'runs/visual-failure/attempt';out.mkdir(parents=True)
            (out.parent/'launch-result.json').write_text(json.dumps(dict(qualified=False,inputs_unchanged=True)))
            (out/'result.json').write_text(json.dumps(dict(error='visual uncertainty',gate=None)))
            with gzip.open(out/'physical_trace.json.gz','wt') as stream:
                json.dump([dict(samples=[None,None,None])],stream)
            report=summarize(root)
            self.assertEqual(report['cases'][0]['error'],'visual uncertainty')
            self.assertEqual(report['cases'][0]['last_physical_samples'],[])
            self.assertFalse(report['qualified'])


if __name__=='__main__':unittest.main()
