import copy,json,tempfile,unittest
from pathlib import Path
from dataset_audit import ARTIFACTS,artifact_manifest,seal_teacher,expected_label,check_export_record,check_process_exit,action_kind

class DatasetAuditTests(unittest.TestCase):
    def fixture(self):
        source=dict(positive_label=True);metadata=dict(sim_step=10,previous_result=None);label=dict(kind=2,continuous=[.2],duration=100,support=[False])
        record=dict(source_decision=0,positive_label=True,observation=copy.deepcopy(metadata),label=copy.deepcopy(label))
        return record,source,metadata,label
    def test_changed_action_metadata_or_order_rejected(self):
        record,source,metadata,label=self.fixture();check_export_record(record,0,source,metadata,label)
        for field in ('order','metadata','kind','continuous','duration','support'):
            bad=copy.deepcopy(record)
            if field=='order':bad['source_decision']=1
            elif field=='metadata':bad['observation']['sim_step']=11
            else:bad['label'][field]='wrong'
            with self.subTest(field=field),self.assertRaises(ValueError):check_export_record(bad,0,source,metadata,label)
    def test_timeout_zero_exit_and_wrong_command_rejected(self):
        command=['python','teacher.py','--seed','7']
        evidence=dict(returncode=0,timed_out=False,error=None,pid=2,started_at=1.,finished_at=2.,command=command)
        check_process_exit(evidence,command)
        for field,value in [('returncode',1),('timed_out',True),('error','failed'),('command',['different']),('finished_at',None)]:
            bad=dict(evidence);bad[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):check_process_exit(bad,command)
    def test_contact_statistics_use_actual_request_operations(self):
        self.assertEqual(action_kind(dict(kind='contact',requests=[dict(op='begin_close'),dict(op='begin_close')])),'contact:begin_close')
        self.assertEqual(action_kind(dict(kind='move',action_type='ee')),'move:ee')
    def test_rejection_all_label_fields_are_zero_and_verified(self):
        label=expected_label({}, {},False,lambda *args:dict(kind=7))
        record=dict(source_decision=0,positive_label=False,observation={},label=copy.deepcopy(label))
        check_export_record(record,0,dict(positive_label=False),{},label)
        record['label']['copy_grip'][2]=True
        with self.assertRaises(ValueError):check_export_record(record,0,dict(positive_label=False),{},label)
    def test_changed_or_missing_sealed_physical_evidence_rejected(self):
        # Test integrity of an existing attestation, not physical validity of
        # these deliberately synthetic bytes.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'episode';root.mkdir()
            for name in ARTIFACTS:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture')
            seal=Path(d)/'seal.json'
            seal.write_text(json.dumps(dict(format='teacher_evidence_seal_v1',passed=True,source=str(root.resolve()),artifacts=artifact_manifest(root))))
            (root/'physical_trace.json.gz').write_bytes(b'changed')
            with self.assertRaises(ValueError):seal_teacher(root,seal)
            (root/'physical_trace.json.gz').write_bytes(b'fixture');(root/'contact-events.json').unlink()
            with self.assertRaises(ValueError):seal_teacher(root,seal)

if __name__=='__main__':unittest.main()
