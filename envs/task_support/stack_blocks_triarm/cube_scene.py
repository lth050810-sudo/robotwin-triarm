"""Existing 50 mm cube scene; physical properties match the verified baseline."""
import json
from pathlib import Path
import numpy as np
import sapien
from sapien.physx import PhysxRigidDynamicComponent
from envs.sort_woodenblocks_triarm import sort_woodenblocks_triarm
from envs._base_task import Base_Task
from envs.robot.triarm_contact import ContactController
from envs.utils import create_box

class CubeProbe(sort_woodenblocks_triarm):
    def setup_demo(self, **kwargs):
        if kwargs.get('robot_mode') != 'tri_arm':
            raise ValueError('stack_blocks_triarm requires tri_arm')
        self._sort_ready = False
        self._sort_success = False
        self._triarm_contact = None
        root = Path(__file__).resolve().parents[3]
        self._contact_profile = json.loads((root / 'env_cfg/stack_blocks_triarm_contact.json').read_text(encoding='utf-8'))
        Base_Task._init_task_env_(self, **kwargs)
        self.info['info'] = {'{A}': 'blue cube', '{B}': 'red cube', '{C}': 'green cube'}
        self._sort_last_time = self._sort_last_step = self._sort_previous = self._sort_stable_since = None
        self._sort_ready = True
        self._triarm_contact = ContactController(self, self._contact_profile)

    LOCAL_MIN=np.array([-.025]*3);LOCAL_MAX=np.array([.025]*3)
    SURFACE_Z=.740;ORIGIN_Z=.765
    GOALS=sort_woodenblocks_triarm.STARTS
    ZONE_HALF=np.array([.10,.10])
    def load_actors(self):
        for i,(xy,color) in enumerate(zip(self.STARTS,[(0,0,1),(1,0,0),(0,1,0)])):
            actor=create_box(scene=self,pose=sapien.Pose([*xy,.765],self.UPRIGHT),half_size=[.025]*3,color=color,name='stack_screen_cube_'+str(i))
            body=actor.actor.find_component_by_type(PhysxRigidDynamicComponent)
            body.mass=.05;body.inertia=np.full(3,.05*.05**2/6)
            body.cmass_local_pose=sapien.Pose()
            setattr(self,'block_'+str(i),actor)
            self.add_prohibit_area(actor,padding=.04)
        self.sort_zones=[self.table]*3
    def _update_sort_success(self):pass
    def check_success(self):return False

def safe(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return str(x)
    return x
