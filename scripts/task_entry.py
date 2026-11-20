"""Explicit expert routing; unregistered tasks retain their original entry."""
import importlib
import re
EXPERT_ENTRIES={'sort_woodenblocks_triarm':('envs_gen.gpt_sort_woodenblocks_triarm','gpt_sort_woodenblocks_triarm')}
def get_task_class(task_name):
    if not isinstance(task_name,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',task_name):
        raise ValueError('Task name must be a Python identifier')
    module_name,class_name=EXPERT_ENTRIES.get(task_name,('envs.'+task_name,task_name))
    result=getattr(importlib.import_module(module_name),class_name)
    if not isinstance(result,type):raise TypeError('Task entry must be a class')
    return result
