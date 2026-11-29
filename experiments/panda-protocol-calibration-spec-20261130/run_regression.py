import unittest,sys,json
from pathlib import Path
ROOT=Path('/root/robotwin-triarm/RoboTwin-src');sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
suite=unittest.TestSuite();included=[];excluded=[]
for p in sorted((ROOT/'tests').glob('test_*.py')):
    if 'knife' in p.name or 'fork' in p.name:
        excluded.append(p.name);continue
    included.append(p.name)
    suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=p.name))
r=unittest.TextTestRunner(verbosity=2).run(suite)
result=dict(run=r.testsRun,passed=r.wasSuccessful(),skipped=len(r.skipped),
    failures=[str(t) for t,_ in r.failures],errors=[str(t) for t,_ in r.errors],included=included,excluded=excluded)
output=Path(__file__).with_name('regression-'+sys.argv[1]+'-result.json')
with output.open('x') as f:json.dump(result,f,indent=2)
raise SystemExit(not r.wasSuccessful())
