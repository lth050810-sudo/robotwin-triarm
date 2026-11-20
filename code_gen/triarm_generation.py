"""Small, simulation-free three-arm generator and conservative syntax/API checks.

No generated code is imported or executed. This is not a security sandbox or a
reachability/collision/task-success validator. Dynamic arm expressions are outside
the supported basic-check subset.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import textwrap

from scripts.robot_config import load_task_config
from .prompt import AVAILABLE_ENV_FUNCTION, TRIARM_GENERATION_PROMPT, TRIARM_BASIC_INFO, TRIARM_FUNCTION_EXAMPLES
from .task_info import TRIARM_TASKS
from .task_input import validate_task_info, load_task_info
from .actor_metadata import enrich_actors
from .candidate_checks import check_candidate

ROOT = Path(__file__).resolve().parents[1]
ASSETS_ROOT = ROOT / 'assets' / 'objects'
ARMS = ('arm_0', 'arm_1', 'arm_2')
ACTIONS = {'grasp_actor', 'place_actor', 'move_to_pose', 'move_by_displacement',
           'open_gripper', 'close_gripper', 'back_to_origin'}


def _task_metadata(task_info):
    return validate_task_info(task_info, root=ROOT)


def _api_signatures(task, *, source_display=False):
    """Read binding signatures or source-only display strings; never evaluate defaults.

    Binding uses placeholder defaults solely to distinguish optional parameters.
    Prompt display takes a separate AST-only branch and preserves expressions.
    """
    result = {}
    for path, allowed in (
        (ROOT / 'envs/_base_task.py', set(AVAILABLE_ENV_FUNCTION)),
        (ROOT / 'envs' / (task['task_name'] + '.py'), set(task.get('task_helpers', []))),
    ):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
            for node in cls.body:
                if not isinstance(node, ast.FunctionDef) or node.name not in allowed:
                    continue
                args = node.args
                if source_display:
                    display_args = deepcopy(args)
                    display_args.posonlyargs = [arg for arg in display_args.posonlyargs if arg.arg != 'self']
                    display_args.args = [arg for arg in display_args.args if arg.arg != 'self']
                    result[node.name] = '(' + ast.unparse(display_args) + ')'
                    continue
                parameters = []
                positional = args.posonlyargs + args.args
                default_start = len(positional) - len(args.defaults)
                for index, arg in enumerate(positional):
                    if arg.arg == 'self':
                        continue
                    kind = inspect.Parameter.POSITIONAL_ONLY if index < len(args.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
                    default = None if index >= default_start else inspect.Parameter.empty
                    parameters.append(inspect.Parameter(arg.arg, kind, default=default))
                if args.vararg:
                    parameters.append(inspect.Parameter(args.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
                for arg, default in zip(args.kwonlyargs, args.kw_defaults):
                    parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY,
                        default=None if default is not None else inspect.Parameter.empty))
                if args.kwarg:
                    parameters.append(inspect.Parameter(args.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
                result[node.name] = inspect.Signature(parameters)
    missing = (set(AVAILABLE_ENV_FUNCTION) | set(task.get('task_helpers', []))) - result.keys()
    if missing:
        raise ValueError('API missing from environment source: ' + ', '.join(sorted(missing)))
    return result


def _task_helper_descriptions(task):
    """Read helper docstrings as text; never import or execute an environment."""
    allowed = set(task.get('task_helpers', []))
    tree = ast.parse((ROOT / 'envs' / (task['task_name'] + '.py')).read_text(encoding='utf-8'))
    result = {}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for node in cls.body:
            if isinstance(node, ast.FunctionDef) and node.name in allowed:
                result[node.name] = ast.get_docstring(node) or (
                    'Helper semantics are not documented. Do not infer a target frame from its name.')
    return result


def build_prompt(task_info, task_config='triarm_clean'):
    task = _task_metadata(task_info)
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', task_config):
        raise ValueError('Invalid task_config name')
    args, _ = load_task_config(task['task_name'], task_config)
    if args['robot_mode'] != 'tri_arm':
        raise ValueError('Generation requires robot_mode: tri_arm')
    signatures = _api_signatures(task, source_display=True)
    task['actor_list'] = enrich_actors(task['actor_list'], assets_root=ASSETS_ROOT)
    # Asset audit paths are useful for provenance, not for choosing actions.
    for info in task['actor_list'].values():
        for key in ('mesh_files', 'metadata_sources', 'metadata_status'):
            info.pop(key, None)
    examples = deepcopy(TRIARM_FUNCTION_EXAMPLES)
    instructions = TRIARM_GENERATION_PROMPT + TRIARM_BASIC_INFO
    for index, arm in enumerate(ARMS):
        role = task['arm_roles'][arm]
        actor = role if isinstance(role, str) else role[0]
        examples = {name: source.replace('__ACTOR_' + str(index) + '__', actor) for name, source in examples.items()}
        instructions = instructions.replace('__ACTOR_' + str(index) + '__', actor)
    name = task['task_name']
    context = {
        'task': task, 'robot_mode': args['robot_mode'], 'arm_order': args['arm_order'],
        'robots': args['robots'], 'arm_joint_dims': args['arm_joint_dims'],
        'api_signatures': signatures,
        'api_descriptions': AVAILABLE_ENV_FUNCTION,
        'task_helper_descriptions': _task_helper_descriptions(task),
        'current_code': task.get('current_code', f'class gpt_{name}({name}):\n    def play_once(self):\n        pass\n'),
        'function_examples': examples,
    }
    return instructions + '\nTask and robot context:\n' + json.dumps(context, ensure_ascii=False, indent=2)


def _self_call(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self')


def validate_response(response, task_info):
    task = _task_metadata(task_info)
    if not isinstance(response, str) or not response.strip():
        raise ValueError('Empty model response')
    source = response.strip()
    if source.startswith('```'):
        match = re.fullmatch(r'```(?:python)?\s*\n(.*?)\n?```', source, re.DOTALL)
        if not match:
            raise ValueError('Expected one Python code fence only')
        source = textwrap.dedent(match.group(1)).strip()
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError('Generated Python syntax error: ' + str(exc)) from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('Output must contain only def play_once(self)')
    function = tree.body[0]
    if (function.name != 'play_once' or function.decorator_list
            or ast.unparse(function.args) != 'self' or function.returns is not None):
        raise ValueError('Expected undecorated def play_once(self)')
    signatures = _api_signatures(task)
    nodes = list(ast.walk(function))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    tags = {}
    declaration_targets = {}
    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)):
            raise ValueError('Imports, extra definitions and global mutations are unsupported')
        if isinstance(node, ast.FunctionDef) and node is not function:
            raise ValueError('Nested functions are unsupported')
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            raise ValueError('Attribute/subscript mutation is unsupported; do not alter task state')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {'exec', 'eval', '__import__', 'setattr', 'delattr'}:
            raise ValueError('Dynamic execution/state mutation is unsupported')
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id in tags:
                        raise ValueError('Do not reassign arm variables')
            value = node.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'ArmTag':
                if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                    raise ValueError('Assign each ArmTag to one local name')
                tags[node.targets[0].id] = value
                declaration_targets[node.targets[0].id] = node.targets[0]
    # Inspect all binding targets, including tuple/list unpacking, starred
    # targets, augmented/annotated assignments, walrus, loops and comprehensions.
    # The supported subset declares each arm name once and never rebinds it.
    for node in nodes:
        if (isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.id in tags and node is not declaration_targets[node.id]):
            raise ValueError('Do not reassign or delete an arm variable')
    def arm_value(node):
        if isinstance(node, ast.Name):
            node = tags.get(node.id)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ArmTag'
                and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in ARMS):
            raise ValueError('Use literal ArmTag arm_0/arm_1/arm_2, or a bound arm variable')
        return node.args[0].value
    used = set()
    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'ArmTag':
            arm_value(node)
        if not _self_call(node):
            continue
        method = node.func.attr
        if method not in signatures:
            raise ValueError('Unsupported self API: ' + method)
        if any(isinstance(arg, ast.Starred) for arg in node.args) or any(k.arg is None for k in node.keywords):
            raise ValueError('Dynamic API argument expansion is unsupported')
        try:
            bound = signatures[method].bind(*node.args, **{k.arg: k.value for k in node.keywords})
        except TypeError as exc:
            raise ValueError('Invalid arguments to ' + method + ': ' + str(exc)) from exc
        if 'arm_tag' in bound.arguments:
            arm = arm_value(bound.arguments['arm_tag'])
            if method in ACTIONS:
                ancestor = parents.get(node)
                while ancestor is not None and not (_self_call(ancestor) and ancestor.func.attr == 'move'):
                    ancestor = parents.get(ancestor)
                if ancestor is None:
                    raise ValueError('Action constructors must appear inside self.move(...)')
                used.add(arm)
    if used != set(ARMS):
        raise ValueError('Every arm needs an action call inside self.move: missing ' + ', '.join(sorted(set(ARMS) - used)))
    task['actor_list'] = enrich_actors(task['actor_list'], assets_root=ASSETS_ROOT)
    check_candidate(function, task, signatures, ACTIONS, arm_value,
                    actor_source=ROOT / 'envs/utils/actor_utils.py')
    name = task['task_name']
    code = (f'from envs.{name} import {name}\nfrom envs.utils import ArmTag\n'
            'import numpy as np\nimport sapien\n\n'
            f'class gpt_{name}({name}):\n' + textwrap.indent(source, '    ') + '\n')
    try:
        compile(code, '<generated_candidate>', 'exec')
    except SyntaxError as exc:
        raise ValueError('Generated code compilation failed: ' + str(exc)) from exc
    return code


def generate_once(task_info, task_config, output, *, response=None, generator=None):
    output = Path(output).resolve()
    audit = Path(str(output) + '.audit')
    if output.exists() or audit.exists():
        raise FileExistsError('Refusing to overwrite ' + str(output))
    prompt = build_prompt(task_info, task_config)
    audit.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        with (audit / name).open('x', encoding='utf-8') as stream:
            stream.write(value)
    source = 'supplied_response' if response is not None else 'injected_generator' if generator is not None else 'configured_model'
    save('prompt.txt', prompt)
    save('context.json', prompt.split('Task and robot context:\n', 1)[1])
    save('task_info.json', json.dumps(task_info, ensure_ascii=False, indent=2))
    try:
        save('asset_metadata.json', json.dumps(
            enrich_actors(task_info['actor_list'], assets_root=ASSETS_ROOT),
            ensure_ascii=False, indent=2))
        if response is None:
            messages = [{'role': 'system', 'content': 'Generate three-arm RoboTwin code only; never claim execution success.'},
                        {'role': 'user', 'content': prompt}]
            if generator is None:
                # Existing adapter, only imported for an explicit online request.
                from .gpt_agent import generate
                try:
                    response = generate(messages, gpt='deepseek', temperature=0)
                except Exception as exc:
                    raise RuntimeError('Model request failed: ' + type(exc).__name__) from None
            else:
                response = generator(messages)
        if isinstance(response, str):
            save('response.txt', response)
        code = validate_response(response, task_info)
        # Publish only complete, checked code; hard-link creation never overwrites.
        save('candidate.py', code)
        os.link(audit / 'candidate.py', output)
    except Exception as exc:
        save('report.json', json.dumps({'status': 'rejected', 'source': source, 'simulation_run': False,
                                     'error_type': type(exc).__name__}, indent=2))
        raise
    result = {'output': str(output), 'audit_dir': str(audit), 'status': 'passed', 'source': source,
            'validation': 'static_only', 'simulation_run': False,
            'arms_with_action_calls': list(ARMS), 'sha256': hashlib.sha256(code.encode()).hexdigest(),
            'warning': 'Not executed; reachability, collision safety and task success are unverified.'}
    save('report.json', json.dumps(result, indent=2))
    return result


def cli(argv=None):
    parser = argparse.ArgumentParser(description='Three-arm code generation + static checks ONLY. Never runs simulation.')
    parser.add_argument('task_name', nargs='?', choices=sorted(TRIARM_TASKS))
    parser.add_argument('--task-info', type=Path, help='External JSON task_info for an already-existing environment')
    parser.add_argument('--task-config', default='triarm_clean')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--response-file', type=Path, help='Validate a saved model response offline; no API call')
    args = parser.parse_args(argv)
    if (args.task_name is None) == (args.task_info is None):
        parser.error('Choose exactly one registered task_name or --task-info JSON')
    try:
        task = load_task_info(args.task_info, root=ROOT) if args.task_info else TRIARM_TASKS[args.task_name]
        output = args.output or ROOT / 'envs_gen' / ('gpt_' + task['task_name'] + '.py')
        response = args.response_file.read_text(encoding='utf-8') if args.response_file else None
        result = generate_once(task, args.task_config, output, response=response)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, 'Generation stopped: ' + str(exc) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
