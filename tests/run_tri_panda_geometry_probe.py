"""Setup-only native equivalence/performance probe; comparisons grant no motion."""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')];os.chdir(ROOT)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out)
    if out.exists():raise FileExistsError(out)
    report=out.with_name(out.name+'-equivalence.json')
    if report.exists():raise FileExistsError(report)
    from envs.stack_blocks_triarm import stack_blocks_triarm
    from envs.robot import triarm_execution as ex
    from envs.robot.triarm_shape_conversion import _fcl_key
    from mplib.sapien_utils import SapienPlanningWorld
    from mplib.sapien_utils.conversion import convert_object_name
    from sapien.physx import PhysxRigidBaseComponent
    from scripts.test_task import main as run
    original=stack_blocks_triarm.setup_demo
    def setup(task,**kwargs):
        original(task,**kwargs)
        def fresh():
            values={}
            for art in task.scene.get_all_articulations():
                for link in art.links:
                    obj=SapienPlanningWorld.convert_physx_component(link)
                    if obj is not None:values[convert_object_name(art)+'/'+link.name]=obj
            for actor in task.scene.get_all_actors():
                body=actor.find_component_by_type(PhysxRigidBaseComponent)
                if body is not None and body.collision_shapes:
                    values[convert_object_name(actor)]=SapienPlanningWorld.convert_physx_component(body)
            return values
        cached,_=ex._live_objects(task,lambda:1);baseline=fresh()
        assert set(cached)==set(baseline)
        shape_count=0
        for key in cached:
            a,b=cached[key],baseline[key]
            assert len(a.shapes)==len(b.shapes)
            for x,y in zip(a.shapes,b.shapes):
                assert _fcl_key(x.get_collision_geometry())==_fcl_key(y.get_collision_geometry())
                np.testing.assert_allclose(x.get_pose().to_transformation_matrix(),y.get_pose().to_transformation_matrix(),atol=1e-14,rtol=0)
                shape_count+=1
        timings={'cached':[],'fresh':[]}
        for _ in range(100):
            for name,call in [('cached',lambda:ex._live_objects(task,lambda:1)),('fresh',fresh)]:
                start=time.monotonic();call();timings[name].append(time.monotonic()-start)
        answers=[ex.check_current(task) for _ in range(100)]
        assert all(a['accepted'] for a in answers),answers
        with report.open('x') as f:json.dump(dict(objects=len(cached),shapes=shape_count,equivalent=True,
            construction_seconds=timings,current_queries=answers,
            scope='Setup diagnostic; comparison timings grant no execution authority. Current checks retain100ms.'),f,indent=2)
    stack_blocks_triarm.setup_demo=setup
    return run(['--task','stack_blocks_triarm','--task-config','stack_blocks_triarm_test',
                '--worker-seed','0','--worker-output',str(out),'--stop-after','setup'])

if __name__=='__main__':raise SystemExit(main())
