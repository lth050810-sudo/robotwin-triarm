import copy,json,tempfile,unittest
from pathlib import Path
from source_variants import resolve_teacher_source,sha, frozen_layouts

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

class SourceVariantTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.job=Path(self.temp.name);j=self.job
        self.path=j/'runs/teacher-2026111710-v6';self.path.mkdir(parents=True)
        original={'envs/x.py':'unchanged'};variant=dict(original,**{'tests/teacher.py':'new'})
        write(j/'source-freeze.json',original);write(j/'teacher-v4/source-freeze.json',variant)
        config=j/'runs/config';Path(str(config)+'.yml').write_text('configuration')
        manifest=j/'runs/manifest.json';write(manifest,{'case':'unchanged'})
        self.spec=dict(seed=2026111710,version='v6',teacher_version='scripted-teacher-v4',
            source_root=str(j/'teacher-v4/src'),source_freeze=str(j/'teacher-v4/source-freeze.json'),
            source_freeze_sha256=sha(j/'teacher-v4/source-freeze.json'),config=str(config),config_sha256=sha(str(config)+'.yml'),
            manifest=str(manifest),manifest_sha256=sha(manifest),configuration={'task_config':str(config)},
            script=[{'action':'frozen'}],case={'layout':'frozen'})
        self.binding={k:copy.deepcopy(self.spec[k]) for k in ('seed','teacher_version','configuration','script','case')}
        self.binding['source_sha256']=variant
        self.flush()
    def flush(self):
        write(self.path/'binding.json',self.binding)
        write(self.job/'evidence/source-variants-v1.json',{'format':'teacher20_explicit_variants_v1','attempts':{str(self.path):self.spec}})
    def test_exact_registered_attempt_resolves(self):
        self.assertEqual(resolve_teacher_source(self.job,self.path),self.job/'teacher-v4/src')
    def test_coalesced_source_needs_its_separate_exact_registration(self):
        path=self.job/'runs/teacher-2026111713-v3';spec=copy.deepcopy(self.spec);binding=copy.deepcopy(self.binding)
        spec.update(seed=2026111713,version='v3',teacher_version='scripted-teacher-v3-coalesce-v1',
                    source_root=str(self.job/'teacher-coalesce-v1/src'),source_freeze=str(self.job/'teacher-coalesce-v1/source-freeze.json'))
        write(Path(spec['source_freeze']),binding['source_sha256']);spec['source_freeze_sha256']=sha(spec['source_freeze'])
        binding.update(seed=spec['seed'],teacher_version=spec['teacher_version']);write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
        write(self.job/'evidence/source-coalesce-v1.json',{'format':'teacher20_explicit_variants_v1','attempts':{str(path):spec}})
        self.assertEqual(resolve_teacher_source(self.job,path),self.job/'teacher-coalesce-v1/src')
    def test_seed16_coalesced_source_needs_its_separate_exact_registration(self):
        path=self.job/'runs/teacher-2026111716-v3';spec=copy.deepcopy(self.spec);binding=copy.deepcopy(self.binding)
        spec.update(seed=2026111716,version='v3',teacher_version='scripted-teacher-v3-coalesce-v2',
                    source_root=str(self.job/'teacher-coalesce-v2/src'),source_freeze=str(self.job/'teacher-coalesce-v2/source-freeze.json'))
        write(Path(spec['source_freeze']),binding['source_sha256']);spec['source_freeze_sha256']=sha(spec['source_freeze'])
        binding.update(seed=spec['seed'],teacher_version=spec['teacher_version']);write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
        write(self.job/'evidence/source-coalesce-v2.json',{'format':'teacher20_explicit_variants_v1','attempts':{str(path):spec}})
        self.assertEqual(resolve_teacher_source(self.job,path),self.job/'teacher-coalesce-v2/src')
        binding['script']=[];write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
    def test_local_top_source_needs_its_separate_exact_registration(self):
        path=self.job/'runs/teacher-2026111710-v7';spec=copy.deepcopy(self.spec);binding=copy.deepcopy(self.binding)
        spec.update(version='v7',teacher_version='scripted-teacher-v3-local-top-v1',
                    source_root=str(self.job/'teacher-local-top-v1/src'),source_freeze=str(self.job/'teacher-local-top-v1/source-freeze.json'))
        write(Path(spec['source_freeze']),binding['source_sha256']);spec['source_freeze_sha256']=sha(spec['source_freeze'])
        binding['teacher_version']=spec['teacher_version'];write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
        write(self.job/'evidence/source-local-top-v1.json',{'format':'teacher20_explicit_variants_v1','attempts':{str(path):spec}})
        self.assertEqual(resolve_teacher_source(self.job,path),self.job/'teacher-local-top-v1/src')
    def test_local_base_source_needs_its_separate_exact_registration(self):
        path=self.job/'runs/teacher-2026111714-v3';spec=copy.deepcopy(self.spec);binding=copy.deepcopy(self.binding)
        spec.update(seed=2026111714,version='v3',teacher_version='scripted-teacher-v3-local-base-v1',
                    source_root=str(self.job/'teacher-local-base-v1/src'),source_freeze=str(self.job/'teacher-local-base-v1/source-freeze.json'))
        write(Path(spec['source_freeze']),binding['source_sha256']);spec['source_freeze_sha256']=sha(spec['source_freeze'])
        binding.update(seed=spec['seed'],teacher_version=spec['teacher_version']);write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
        write(self.job/'evidence/source-local-base-v1.json',{'format':'teacher20_explicit_variants_v1','attempts':{str(path):spec}})
        self.assertEqual(resolve_teacher_source(self.job,path),self.job/'teacher-local-base-v1/src')
        self.spec=spec;self.binding=binding
        binding['script']=[];write(path/'binding.json',binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,path)
    def test_original_unchanged_source_resolves_without_variant(self):
        self.binding['source_sha256']=json.loads((self.job/'source-freeze.json').read_text())
        self.binding['teacher_version']='scripted-teacher-v3'
        self.binding['seed']=2026111701
        other=self.job/'runs/teacher-2026111701-v1';write(other/'binding.json',self.binding)
        self.assertEqual(resolve_teacher_source(self.job,other),self.job/'src')
    def test_unregistered_attempt_or_version_fails(self):
        other=self.job/'runs/teacher-2026111710-v7';write(other/'binding.json',self.binding)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,other)
        self.binding['teacher_version']='scripted-teacher-v3';self.flush()
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,self.path)
    def test_runtime_seed_config_case_script_or_source_mismatch_fails(self):
        original=copy.deepcopy(self.binding)
        for field,value in [('seed',2026111711),('configuration',{}),('case',{}),('script',[]),('source_sha256',{})]:
            self.binding=copy.deepcopy(original);self.binding[field]=value;self.flush()
            with self.assertRaises(ValueError):resolve_teacher_source(self.job,self.path)
    def test_changed_config_manifest_or_freeze_fails(self):
        for path in (Path(self.spec['config']+'.yml'),Path(self.spec['manifest']),Path(self.spec['source_freeze'])):
            before=path.read_bytes();path.write_bytes(before+b' ')
            with self.assertRaises(ValueError):resolve_teacher_source(self.job,self.path)
            path.write_bytes(before)
    def test_arbitrary_root_or_outside_run_path_fails(self):
        self.spec['source_root']=str(self.job/'src');self.flush()
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,self.path)
        with self.assertRaises(ValueError):resolve_teacher_source(self.job,self.job/'unknown')

class FrozenLayoutsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.job=Path(self.temp.name)
        self.relative='env_cfg/task_config/stack_blocks_triarm_collect20.yml'
        seeds=list(range(2026111701,2026111717));self.layouts=dict(execution_order=seeds,cases=[{'episode_seed':s} for s in seeds])
        write(self.job/'layouts.json',self.layouts)
        write(self.job/'src'/self.relative,{'stack_layout_v1':{'manifest':str(self.job/'layouts.json'),'manifest_sha256':sha(self.job/'layouts.json')}})
        write(self.job/'source-freeze.json',{self.relative:sha(self.job/'src'/self.relative)})
    def test_frozen_original16_is_accepted(self):self.assertEqual(frozen_layouts(self.job),self.layouts)
    def test_changed_layouts_cannot_redefine_expected_seed_set(self):
        self.layouts['execution_order'][-1]=123;write(self.job/'layouts.json',self.layouts)
        with self.assertRaises(ValueError):frozen_layouts(self.job)
    def test_changed_anchor_is_also_rejected(self):
        write(self.job/'src'/self.relative,{'stack_layout_v1':{}})
        with self.assertRaises(ValueError):frozen_layouts(self.job)

if __name__=='__main__':unittest.main()
