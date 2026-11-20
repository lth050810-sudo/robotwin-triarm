import copy,hashlib,json,unittest
from pathlib import Path
import numpy as np
from envs.robot.triarm_contact import ContactController
from envs.robot.triarm_contact_geometry import check_pad
ROOT=Path(__file__).resolve().parents[1]

class PandaContactTests(unittest.TestCase):
    def profile(self):return json.loads((ROOT/'env_cfg/stack_blocks_triarm_contact.json').read_text())
    def test_profile_is_uniform_panda_and_pinned_to_actual_mesh(self):
        p=self.profile()
        self.assertEqual(p['version'],'panda-contact-v1')
        self.assertEqual(p.get('embodiment'),'franka_panda_triarm')
        self.assertEqual(p['pads'][0],p['pads'][1]);self.assertEqual(p['pads'][0],p['pads'][2])
        self.assertEqual(hashlib.sha256(json.dumps(p['pads'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),ContactController.CALIBRATED_PADS_SHA256)
        mesh=ROOT/'assets/embodiments/franka-panda/franka_description/meshes/collision/finger.stl'
        for pad in p['pads'][0]:self.assertEqual(pad['mesh_sha256'],hashlib.sha256(mesh.read_bytes()).hexdigest())

    def test_old_profile_cannot_be_loaded_for_panda(self):
        method=getattr(ContactController,'validate_model_profile',None)
        self.assertTrue(callable(method),'Explicit model validation is required')
        p=self.profile();method(p)
        for kind in ('version','model','pad'):
            bad=copy.deepcopy(p)
            if kind=='version':bad['version']='woodenblocks-contact-v2'
            elif kind=='model':bad['embodiment']='aloha_agilex_piper_triarm'
            else:bad['pads'][0][0]['tolerance']*=1.01
            with self.subTest(kind=kind),self.assertRaises(ValueError):method(bad)

    def test_inner_tip_only_and_reverse_normal_rejected(self):
        p=self.profile()
        self.assertEqual(p['version'],'panda-contact-v1')
        for pad in p['pads'][0]:
            point=np.asarray(pad['triangles'][0]).mean(0)
            sample=dict(local=point,normal=np.array(pad['reaction']),impulse=np.array(pad['reaction'])*.004,separation=0.)
            self.assertTrue(check_pad([sample],pad,dt=.004,force_limit=10,depth_limit=.001)['loaded'])
            for delta in ([0,0,-.04],[.04,0,0]):
                with self.assertRaises(ValueError):check_pad([dict(sample,local=point+delta)],pad,dt=.004,force_limit=10,depth_limit=.001)
            with self.assertRaises(ValueError):check_pad([dict(sample,normal=-sample['normal'])],pad,dt=.004,force_limit=10,depth_limit=.001)

if __name__=='__main__':unittest.main()
