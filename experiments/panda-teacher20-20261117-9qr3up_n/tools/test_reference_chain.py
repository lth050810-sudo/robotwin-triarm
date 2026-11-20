from pathlib import Path
import copy,hashlib,json,tempfile,unittest
from reference_chain import verify_phase_chain,verify_reference_chain

class ReferenceChainTests(unittest.TestCase):
    def test_resealed_changed_trace_rejected_by_original_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);trace=root/'physical_trace.json.gz';trace.write_bytes(b'original')
            expected=dict(completed=True,artifacts={'physical_trace.json.gz':dict(bytes=8,sha256=hashlib.sha256(b'original').hexdigest())})
            (root/'phase-manifest.json').write_text(json.dumps(expected))
            self.assertTrue(verify_phase_chain(root,expected))
            trace.write_bytes(b'altered!')
            with self.assertRaises(ValueError):verify_phase_chain(root,expected)
            altered=copy.deepcopy(expected);altered['artifacts']['physical_trace.json.gz']['sha256']=hashlib.sha256(trace.read_bytes()).hexdigest()
            (root/'phase-manifest.json').write_text(json.dumps(altered))
            with self.assertRaises(ValueError):verify_phase_chain(root,expected)

    def test_planning_only_requires_native_phase_timing_and_immutable_anchor(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);phase=root/'collection/episodes/seed_7/panda-evidence/planning';phase.mkdir(parents=True)
            (phase/'trace').write_bytes(b'original')
            manifest=dict(completed=True,phase='planning',post_expert_steps=250,artifacts={'trace':dict(bytes=8,sha256=hashlib.sha256(b'original').hexdigest())})
            (phase/'phase-manifest.json').write_text(json.dumps(manifest))
            report=dict(format='teacher_reference_planning_v1',seed=7,passed=True,source_unchanged=True,phase=dict(passed=True,panda_collection=manifest))
            report_path=root/'collection/reference-plan.json';report_path.write_text(json.dumps(report))
            (root/'result.json').write_text(json.dumps(dict(reference_mode='planning_only',passed=True,seed=7)))
            (root/'planning-quality.json').write_text(json.dumps(dict(passed=True)))
            timing=dict(current_budget_s=.1,preflight_budget_s=15.,current_returns=dict(calls=1,rejected=0,outliers=[]),statistics=dict(preflight=dict(calls=1,max_wall_s=1.)))
            timing_path=root/'timing.json';timing_path.write_text(json.dumps(timing))
            self.assertTrue(verify_reference_chain(root,7))
            timing['statistics']['preflight']['max_wall_s']=16.;timing_path.write_text(json.dumps(timing))
            with self.assertRaises(ValueError):verify_reference_chain(root,7)
            timing['statistics']['preflight']['max_wall_s']=1.;timing_path.write_text(json.dumps(timing))
            report['phase']['passed']=False;report_path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):verify_reference_chain(root,7)
            report['phase']['passed']=True;report['extra']='altered after sealing';report_path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):verify_reference_chain(root,7)

if __name__=='__main__':unittest.main()
