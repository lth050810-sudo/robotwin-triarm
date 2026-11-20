import gzip,json,tempfile,unittest
from pathlib import Path
from envs.task_support.stack_blocks_triarm.collection_artifacts import exclusive_json,exclusive_gzip_json,file_manifest,verify_files


class ArtifactTests(unittest.TestCase):
    def test_outputs_are_exclusive_and_existing_bytes_are_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            for name,writer in (('plain.json',exclusive_json),('dense.json.gz',exclusive_gzip_json)):
                p=Path(d)/name;writer(p,{'sample':[1,2,3]});old=p.read_bytes()
                with self.assertRaises(FileExistsError):writer(p,{'replacement':True})
                self.assertEqual(p.read_bytes(),old)
            with gzip.open(Path(d)/'dense.json.gz','rt') as f:self.assertEqual(json.load(f),{'sample':[1,2,3]})

    def test_missing_or_corrupted_artifact_cannot_pass_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'a.json';exclusive_json(p,{'a':1})
            manifest=file_manifest(root,['a.json']);self.assertTrue(verify_files(root,manifest))
            p.write_bytes(b'corrupted')
            with self.assertRaises(ValueError):verify_files(root,manifest)
            p.unlink()
            with self.assertRaises(ValueError):verify_files(root,manifest)

    def test_manifest_cannot_refer_outside_its_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):file_manifest(Path(d),['../escape'])

if __name__=='__main__':unittest.main()
