import os,sys,unittest,json
from pathlib import Path
ROOT=Path('/root/robotwin-triarm/RoboTwin-src');os.chdir(ROOT);sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_policy_protocol_calibration.py')
r=unittest.TextTestRunner(verbosity=2).run(suite)
with Path(__file__).with_name('targeted-'+sys.argv[1]+'-result.json').open('x') as f:json.dump(dict(run=r.testsRun,passed=r.wasSuccessful(),skipped=len(r.skipped),failures=[str(t) for t,_ in r.failures],errors=[str(t) for t,_ in r.errors]),f,indent=2)
raise SystemExit(not r.wasSuccessful())
