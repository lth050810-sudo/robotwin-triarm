from pathlib import Path
import argparse,json,os,sys
p=argparse.ArgumentParser();p.add_argument('--job',required=True);a=p.parse_args();job=Path(a.job);root=job/'src';os.chdir(root);sys.path[:0]=[str(root),str(root/'tests'),str(job/'tools')]
from dataset_audit import seal_teacher,check_teacher_exit
from source_variants import assert_approved_sources,resolve_teacher_source,frozen_layouts
from geometry_audit import audit_teacher_geometry
assert_approved_sources(job)
frozen_layouts(job)
old=json.loads((job/'evidence/original-four-anchors.json').read_text())
paths=[Path(p) for p in old]
for path in sorted((job/'runs').glob('teacher-*-v*')):
    if not path.is_dir() or not (path/'result.json').exists():continue
    if json.loads((path/'result.json').read_text()).get('passed') is not True:continue
    exit_path=path.with_name(path.name+'-exit.json')
    if not exit_path.exists() or not exit_path.stat().st_size:print('WAIT_PROCESS',path.name,flush=True);continue
    check_teacher_exit(path,resolve_teacher_source(job,path));paths.append(path)
for path in paths:
    audit_teacher_geometry(path)
    seal_teacher(path,job/'evidence/teacher-seals'/(path.name+'.json'))
    print('SEALED',path.name,flush=True)
