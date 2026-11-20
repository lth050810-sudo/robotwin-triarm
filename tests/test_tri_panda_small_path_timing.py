import unittest
from types import SimpleNamespace
import numpy as np
from envs.robot.triarm_timing import parameterize_segment


class SmallPathTimingTests(unittest.TestCase):
    def test_recorded_native_topp_failure_is_reparameterized_without_changing_path_or_limits(self):
        import mplib
        q=np.array([.19494874775409698,.38412001729011536,.028872326016426086,-2.6066789627075195,-.07190489023923874,2.9904308319091797,1.0781803131103516])
        g=np.array([.1949489414691925,.384395569562912,.028872577473521233,-2.6065902709960938,-.07190415263175964,2.9904532432556152,1.0781950950622559])
        native=SimpleNamespace(joint_vel_limits=np.ones(7),joint_acc_limits=np.ones(7))
        wrapper=SimpleNamespace(planner=native,TOPP=lambda p,dt,verbose:mplib.Planner.TOPP(native,p,dt,verbose))
        with self.assertRaisesRegex(RuntimeError,'Fail to parameterize path'):wrapper.TOPP(np.stack([q,g]),.004,False)
        times,pos,vel,acc,duration=parameterize_segment(wrapper,np.stack([q,g]),.004)
        np.testing.assert_allclose(pos[0],q,atol=1e-12,rtol=0);np.testing.assert_allclose(pos[-1],g,atol=1e-12,rtol=0)
        phase=(pos[:,1]-q[1])/(g[1]-q[1]);np.testing.assert_allclose(pos,q[None,:]+phase[:,None]*(g-q),atol=1e-12,rtol=0)
        self.assertTrue(np.all(np.diff(phase)>=0));self.assertLessEqual(np.max(np.abs(vel)),1+1e-8);self.assertLessEqual(np.max(np.abs(acc)),1+1e-8)
        self.assertAlmostEqual(duration,2*np.sqrt(np.max(np.abs(g-q))),delta=2e-5)

    def test_successful_original_timing_is_returned_unchanged(self):
        original=object();calls=[]
        def topp(path,dt,verbose):calls.append((path,dt,verbose));return original
        p=np.array([[0.]*7,[.1]*7]);self.assertIs(parameterize_segment(SimpleNamespace(TOPP=topp),p,.004),original)
        self.assertEqual(len(calls),1)

    def test_second_recorded_home_failure_has_no_artificial_displacement_cutoff(self):
        import mplib
        q=np.array([-.03991377353668213,.19755887985229492,.0342310294508934,-2.6175906658172607,-.02924668975174427,2.941439151763916,.8069317936897278])
        g=np.array([-.039914827793836594,.19650526344776154,.034230127930641174,-2.617910146713257,-.029250217601656914,2.941462516784668,.8069264888763428])
        native=SimpleNamespace(joint_vel_limits=np.ones(7),joint_acc_limits=np.ones(7))
        wrapper=SimpleNamespace(planner=native,TOPP=lambda p,dt,verbose:mplib.Planner.TOPP(native,p,dt,verbose))
        with self.assertRaisesRegex(RuntimeError,'Fail to parameterize path'):wrapper.TOPP(np.stack([q,g]),.004,False)
        _,pos,vel,acc,duration=parameterize_segment(wrapper,np.stack([q,g]),.004)
        np.testing.assert_allclose(pos[[0,-1]],np.stack([q,g]),atol=1e-12,rtol=0)
        self.assertAlmostEqual(duration,2*np.sqrt(np.max(np.abs(g-q))),delta=2e-5)
        self.assertLessEqual(np.max(np.abs(vel)),1+1e-8);self.assertLessEqual(np.max(np.abs(acc)),1+1e-8)

    def test_unrelated_failure_or_invalid_segment_do_not_get_fallback(self):
        for message,path in [('Bad planner input',np.array([[0.]*7,[.0003]*7])),
                             ('Fail to parameterize path',np.zeros((3,7))),
                             ('Fail to parameterize path',np.zeros((2,7)))]:
            def fail(*a,**kw):raise RuntimeError(message)
            with self.assertRaisesRegex(RuntimeError,message):parameterize_segment(SimpleNamespace(TOPP=fail),path,.004)


if __name__=='__main__':unittest.main()
