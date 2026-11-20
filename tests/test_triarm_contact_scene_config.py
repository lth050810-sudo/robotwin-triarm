"""Task-scoped scene configuration; ordinary tasks retain their defaults."""
import ast,json,os,unittest
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path('/root/robotwin-triarm/RoboTwin-src')

class SceneConfigTests(unittest.TestCase):
    def classes(self):
        base=Path(os.getenv('BASE_CANDIDATE',ROOT/'envs/_base_task.py'))
        task=Path(os.getenv('TASK_CANDIDATE',ROOT/'envs/sort_woodenblocks_triarm.py'))
        def extract(path,old,new,parent):
            tree=ast.parse(path.read_text(encoding='utf-8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==old)
            methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_make_scene_config']
            self.assertEqual(len(methods),1,'Missing scene configuration hook')
            return ast.ClassDef(name=new,bases=parent,keywords=[],body=methods,decorator_list=[])
        b=extract(base,'Base_Task','Base',[])
        t=extract(task,'sort_woodenblocks_triarm','Task',[ast.Name(id='Base',ctx=ast.Load())])
        module=ast.fix_missing_locations(ast.Module(body=[b,t],type_ignores=[]))
        ns={'sapien':NS(SceneConfig=lambda:NS(enable_pcm=True,enable_tgs=True))}
        exec(compile(module,str(task),'exec'),ns)
        return ns['Base'],ns['Task']
    def make_task(self):
        base,task=self.classes();value=task()
        value._contact_profile=dict(version='panda-contact-v1',scene_physics=dict(enable_pcm=False,enable_tgs=True))
        return base,value
    def test_ordinary_task_keeps_default_contact_generation(self):
        base,task=self.make_task();self.assertTrue(base()._make_scene_config().enable_pcm)
    def test_only_woodenblock_scene_uses_full_contact_manifolds(self):
        base,task=self.make_task();config=task._make_scene_config()
        self.assertFalse(config.enable_pcm);self.assertTrue(config.enable_tgs)
        self.assertTrue(base()._make_scene_config().enable_pcm)
    def test_missing_profile_is_rejected_before_scene_creation(self):
        _,task=self.make_task();task._contact_profile={}
        with self.assertRaises(ValueError):task._make_scene_config()
    def test_wrong_mode_is_rejected_before_scene_creation(self):
        _,task=self.make_task();task._contact_profile['scene_physics']['enable_pcm']=True
        with self.assertRaises(ValueError):task._make_scene_config()
    def test_old_profile_cannot_silently_select_new_physics(self):
        _,task=self.make_task();task._contact_profile['version']='woodenblocks-contact-v1'
        with self.assertRaises(ValueError):task._make_scene_config()

if __name__=='__main__':unittest.main(verbosity=2)
