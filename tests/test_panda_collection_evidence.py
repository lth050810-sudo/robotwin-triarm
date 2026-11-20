import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
from envs.task_support.stack_blocks_triarm import collection_evidence as evidence


class PhaseEvidenceTests(unittest.TestCase):
    def task(self,directory):
        j=NS(completed=False,physical_proof=None,assert_finished=Mock(),runtime={},args={'seed':0})
        return NS(_collection_journal=j,_collection_directory=Path(directory),factory_trace=[],
                  _sim_step=100,finish_video=Mock(),video_path='current.mp4',video_frames=4)

    def test_failed_physical_verification_never_marks_collection_complete(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.task(d)
            with patch.object(evidence,'make_physical_report',return_value={}),patch.object(evidence,'validate_physics',side_effect=ValueError('actual slip')):
                with self.assertRaisesRegex(ValueError,'actual slip'):evidence.finish_expert_segment(task)
            self.assertFalse(task._collection_journal.completed)
            self.assertIsNone(task._collection_journal.physical_proof)
            self.assertFalse((Path(d)/'result.json').exists())

    def test_failed_artifact_finalization_never_marks_collection_complete(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.task(d)
            with patch.object(evidence,'make_physical_report',return_value={}),patch.object(evidence,'validate_physics',return_value={}),patch.object(evidence,'write_physical_bundle',side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError,'disk full'):evidence.finish_expert_segment(task)
            self.assertFalse(task._collection_journal.completed)

    def test_phase_requires_full_original_post_expert_settling_window(self):
        with tempfile.TemporaryDirectory() as d:
            task=self.task(d);j=task._collection_journal;j.completed=True;j.physical_proof={};j.expert_end_step=0
            for step in (249,251):
                task._sim_step=step
                with self.subTest(step=step),self.assertRaisesRegex(ValueError,'250'):evidence.finalize_phase(task)
            self.assertFalse(getattr(j,'phase_finalized',False))

if __name__=='__main__':unittest.main()
