"""Original RoboTwin task_info, loaded as data rather than executed Python."""
from copy import deepcopy
import ast
import json
import keyword
from pathlib import Path
import re
from .environment_bindings import check_environment_bindings

ARMS = ('arm_0', 'arm_1', 'arm_2')
RESERVED_HELPERS = {'setup_demo', 'load_actors', 'check_success', 'play_once',
                    '_init_task_env_', 'setup_scene', 'load_robot', '_step_scene'}


def _name(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*', value)) and not keyword.iskeyword(value)


def validate_task_info(task_info, *, root):
    if not isinstance(task_info, dict):
        raise ValueError('task_info must be a mapping')
    task = deepcopy(task_info)
    name = task.get('task_name')
    if not _name(name) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
        raise ValueError('Invalid task_name')
    env_root = (Path(root) / 'envs').resolve()
    env = env_root / (name + '.py')
    if not env.resolve().is_relative_to(env_root) or not env.is_file():
        raise ValueError('Task environment must already exist within envs')
    actors = task.get('actor_list')
    if not isinstance(actors, dict) or not actors:
        raise ValueError('actor_list must be a nonempty mapping')
    for actor, info in actors.items():
        if not isinstance(actor, str) or not actor.startswith('self.') or not _name(actor[5:]) or not isinstance(info, dict):
            raise ValueError('actor_list requires self.<attribute> names and metadata mappings')
    roles = task.get('arm_roles')
    if not isinstance(roles, dict) or set(roles) != set(ARMS):
        raise ValueError('arm_roles must assign arm_0/arm_1/arm_2')
    for arm, role in roles.items():
        values = [role] if isinstance(role, str) else role
        if not isinstance(values, list) or not values or any(not _name(value) or 'self.' + value not in actors for value in values):
            raise ValueError('arm_roles must reference existing actors')
        if len(values) != len(set(values)):
            raise ValueError('Duplicate actor in arm_roles')
    if not isinstance(task.get('task_description'), str) or not task['task_description'].strip():
        raise ValueError('Missing task_description')
    helpers = task.get('task_helpers', [])
    if not isinstance(helpers, list) or any(not _name(h) or h in RESERVED_HELPERS or h.startswith('__') for h in helpers):
        raise ValueError('Invalid task_helpers; lifecycle and success APIs are forbidden')
    if len(helpers) != len(set(helpers)):
        raise ValueError('Duplicate task_helpers')
    if 'current_code' in task and not isinstance(task['current_code'], str):
        raise ValueError('current_code must be source text')
    check_environment_bindings(task, env)
    return task


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def load_task_info(path, *, root):
    path = Path(path)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('task_info JSON exceeds 1 MiB')
    def invalid_constant(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    task = validate_task_info(json.loads(path.read_text(encoding='utf-8'),
        object_pairs_hook=_unique_object, parse_constant=invalid_constant), root=root)
    return task
