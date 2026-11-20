"""Environment declaration checks: source fixtures must never execute."""
import copy
from pathlib import Path
import tempfile
import unittest

from code_gen.task_input import validate_task_info
from code_gen import triarm_generation as api
from code_gen.task_info import TRIARM_TASKS
from test_codegen_triarm import VALID


class EnvironmentBindingTests(unittest.TestCase):
    def test_missing_actor_rejected_by_both_public_generation_paths(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        task['actor_list']['self.nonexistent_actor'] = task['actor_list'].pop('self.cup')
        task['arm_roles']['arm_1'] = 'nonexistent_actor'
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            api.build_prompt(task)
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            api.validate_response(VALID.replace('self.cup', 'self.nonexistent_actor'), task)

    def test_asset_name_or_variant_mismatch_rejected(self):
        for patch in ({'modelname': '021_cup', 'model_id': 0}, {'model_id': 0}, {'modelname': None}):
            with self.subTest(patch=patch):
                task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
                task['actor_list']['self.block'].update(patch)
                with self.assertRaisesRegex(ValueError, 'environment|binding'):
                    api.build_prompt(task)

    def check_fixture(self, body, *, specs='', extra_actor=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'envs').mkdir()
            (root / 'envs/triarm_sort_parts.py').write_text(
                'raise RuntimeError("Never import this source")\nclass triarm_sort_parts:\n'
                + specs + '    def load_actors(self):\n' + body)
            task = {'task_name': 'triarm_sort_parts', 'task_description': 'Sort three parts.',
                    'actor_list': {f'self.{name}': {'modelname': 'demo', 'model_id': i}
                                   for i, name in enumerate(('red', 'blue', 'green'))},
                    'arm_roles': {'arm_0': 'red', 'arm_1': 'blue', 'arm_2': 'green'}}
            if extra_actor:
                task['actor_list'].update(extra_actor)
            result = validate_task_info(task, root=root)
            self.assertEqual(result, task)

    def direct(self):
        return ''.join(f'        self.{name} = create_actor(scene=self, pose=None, modelname="demo", model_id={i})\n'
                       for i, name in enumerate(('red', 'blue', 'green')))

    def test_direct_existing_assets_supported_without_import(self):
        self.check_fixture(self.direct())

    def test_literal_asset_specs_loop_supported_without_import(self):
        specs = '    ASSET_SPECS = ' + repr({name: {'modelname': 'demo', 'model_id': i}
                                            for i, name in enumerate(('red', 'blue', 'green'))}) + '\n'
        self.check_fixture('        for name in ("red", "blue", "green"):\n'
                           '            spec = self.ASSET_SPECS[name]\n'
                           '            actor = create_actor(scene=self, pose=None, modelname=spec["modelname"], model_id=spec["model_id"])\n'
                           '            if actor is None:\n                raise RuntimeError("missing")\n'
                           '            setattr(self, name, actor)\n', specs=specs)

    def test_undeclared_or_dynamic_creation_not_silently_trusted(self):
        for body in ('        self.red = self.blue = self.green = None\n',
                     self.direct().replace('model_id=0', 'model_id=choose_variant()'),
                     self.direct().replace('self.red = create_actor', 'unused = create_actor'),
                     '        if condition:\n' + ''.join('    ' + line + '\n' for line in self.direct().splitlines()),
                     self.direct() + '        self.red = self.blue\n'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(body)

    def test_extra_spec_is_not_proof_actor_was_created(self):
        specs = '    ASSET_SPECS = {"ghost": {"modelname": "demo", "model_id": 0}}\n'
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            self.check_fixture(self.direct(), specs=specs,
                               extra_actor={'self.ghost': {'modelname': 'demo', 'model_id': 0}})

    def test_nonasset_pose_must_exist_in_environment_source(self):
        self.check_fixture(self.direct() + '        self.goal = sapien.Pose([0, 0, 0])\n',
                           extra_actor={'self.goal': {'modelname': None}})
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            self.check_fixture(self.direct(), extra_actor={'self.goal': {'modelname': None}})

    def test_fixed_tuple_and_list_of_known_actors_remain_valid(self):
        for sequence in ('(self.red, self.blue, self.green)', '[self.red, self.blue, self.green]'):
            with self.subTest(sequence=sequence):
                self.check_fixture(self.direct() + f'        for actor in {sequence}:\n'
                                   '            actor.set_mass(0.05)\n')

    def test_container_alias_and_index_preserve_asset_identity(self):
        self.check_fixture(self.direct() +
                           '        actors = [self.red, self.blue, self.green]\n'
                           '        self.red = actors[0]\n'
                           '        for actor in actors:\n            actor.set_mass(0.05)\n')
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            self.check_fixture(self.direct() +
                               '        actors = (self.red, self.blue, self.green)\n'
                               '        self.red = actors[1]\n')

    def test_nested_fixed_containers_of_known_actors_remain_valid(self):
        self.check_fixture(self.direct() +
                           '        for group in ([self.red, self.blue], (self.green,)):\n'
                           '            for actor in group:\n                actor.set_mass(0.05)\n')

    def test_unknown_or_dynamic_container_members_still_rejected(self):
        for sequence in ('(self.red, self.missing)', '[self.red, choose_actor()]',
                         '([self.red], [self.missing])', '(*self.actors,)',
                         '[actor for actor in self.actors]', 'choose_actors()'):
            with self.subTest(sequence=sequence), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() + f'        for actor in {sequence}:\n'
                                   '            actor.set_mass(0.05)\n')

    def test_fixed_container_does_not_remove_loop_length_limit(self):
        sequence = '[' + ', '.join(['self.red'] * 65) + ']'
        with self.assertRaisesRegex(ValueError, 'environment|binding'):
            self.check_fixture(self.direct() + f'        for actor in {sequence}:\n'
                               '            actor.set_mass(0.05)\n')

    def test_existing_registered_environment_and_response_are_statically_accepted(self):
        task = copy.deepcopy(TRIARM_TASKS['place_three_objects_tray_triarm'])
        self.assertIn('Task and robot context:', api.build_prompt(task))
        compile(api.validate_response(VALID, task), '<static-only>', 'exec')

    def test_alias_subscript_mutations_cannot_leave_stale_asset_bindings(self):
        changes = (
            'alias[0] = self.blue',
            'alias[:1] = [self.blue]',
            'alias[0]: object = self.blue',
            'alias[0], unused = self.blue, None',
            'del alias[0]',
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n'
                    '        alias = actors\n'
                    f'        {change}\n'
                    '        self.red = actors[0]\n')

    def test_nested_alias_mutations_cannot_leave_stale_asset_bindings(self):
        for setup, change in (
            ('groups = ([self.red, self.blue],)\n        alias = groups[0]',
             'alias[0] = self.blue'),
            ('groups = ([self.red, self.blue],)\n        alias = groups',
             'alias[0][0] = self.blue'),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() + f'        {setup}\n        {change}\n'
                                   '        self.red = groups[0][0]\n')

    def test_alias_inplace_operators_cannot_leave_stale_asset_bindings(self):
        for binding in ('alias = actors', 'alias, = (actors,)'):
            for change in ('alias *= 0', 'alias += [self.green]'):
                with self.subTest(binding=binding, change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                    self.check_fixture(self.direct() +
                        '        actors = [self.red, self.blue]\n'
                        f'        {binding}\n        {change}\n'
                        '        self.red = actors[0]\n')

    def test_rebinding_alias_does_not_mutate_original_container(self):
        self.check_fixture(self.direct() +
            '        actors = [self.red, self.blue]\n'
            '        alias = actors\n'
            '        alias = [self.blue]\n'
            '        count = 0\n        count += 1\n'
            '        self.red = actors[0]\n')

    def test_container_method_mutations_rejected_in_all_expression_positions(self):
        for change in ('alias.reverse()', 'alias.clear()', 'alias.pop(0)',
                       'alias.remove(self.red)', 'alias.insert(0, self.blue)',
                       'alias.append(self.green)', 'alias.extend([self.green])',
                       'alias.sort()', 'unused = alias.pop(0)',
                       'unused: object = alias.pop(0)',
                       'unused = (0, alias.reverse())',
                       'unused = alias.reverse() if flag else None',
                       'alias.__setitem__(0, self.blue)'):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n        alias = actors\n'
                    f'        {change}\n        self.red = actors[0]\n')

    def test_nested_and_extracted_container_methods_rejected(self):
        for change in ('groups[0].reverse()',
                       'reverse = groups[0].reverse\n        reverse()',
                       'list.reverse(groups[0])',
                       'alias, = groups\n        alias.reverse()'):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        groups = ([self.red, self.blue],)\n'
                    f'        {change}\n        self.red = groups[0][0]\n')

    def test_asset_table_method_mutation_rejected(self):
        specs = '    ASSET_SPECS = {"red": {"modelname": "demo", "model_id": 0}}\n'
        for change in ('spec.update(model_id=1)', 'spec.clear()', 'spec.pop("model_id")'):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        spec = self.ASSET_SPECS["red"]\n'
                    f'        {change}\n'
                    '        self.red = create_actor(scene=self, pose=None, modelname=spec["modelname"], model_id=spec["model_id"])\n',
                    specs=specs)

    def test_identity_neutral_actor_methods_and_fixed_container_reads_remain_valid(self):
        self.check_fixture(self.direct() +
            '        actors = [self.red, self.blue, self.green]\n'
            '        alias = actors\n'
            '        self.red = alias[0]\n'
            '        self.red.set_name("red")\n'
            '        for actor in actors:\n            actor.set_mass(0.05)\n')

    def test_condition_rebinding_and_attribute_writes_rejected_before_guard_shortcut(self):
        conditions = ('(actors := [self.blue, self.red])',
                      'setattr(self, "red", self.blue)',
                      'delattr(self, "red")',
                      'flag and setattr(self, "red", self.blue)',
                      'flag or (actors := [self.blue])')
        for condition in conditions:
            for action in ('pass', 'raise RuntimeError("initialization failed")'):
                with self.subTest(condition=condition, action=action), self.assertRaisesRegex(ValueError, 'environment|binding'):
                    self.check_fixture(self.direct() +
                        '        actors = [self.red, self.blue]\n'
                        f'        if {condition}:\n            {action}\n')

    def test_condition_calls_with_unresolved_effects_rejected(self):
        for condition in ('mutate(actors)', 'self.refresh_actors()',
                          'flag and self.refresh_actors()'):
            with self.subTest(condition=condition), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n'
                    f'        if {condition}:\n            pass\n')

    def test_nested_expression_side_effects_cannot_bypass_condition_checks(self):
        for expression in ('setattr(self, "red", self.blue) if flag else None',
                           '(actors := [self.blue]) if flag else None',
                           'None if setattr(self, "red", self.blue) else None',
                           'flag and setattr(self, "red", self.blue)',
                           'self.refresh_actors() if flag else None',
                           'flag and self.refresh_actors()',
                           '(actors := [self.blue])',
                           '(0, setattr(self, "red", self.blue))'):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n'
                    f'        unused = {expression}\n')

    def test_pure_conditions_and_direct_tracked_setattr_remain_valid(self):
        self.check_fixture(self.direct() +
            '        if self.red is None:\n            raise RuntimeError("missing")\n'
            '        if flag and self.blue is not None:\n'
            '            alias = self.red\n        else:\n            alias = self.red\n'
            '        unused = 1 if flag else 2\n'
            '        setattr(self, "red", alias)\n')

    def test_mutation_rejected_by_both_public_generation_paths(self):
        import shutil
        from unittest.mock import patch
        assets = (('001_bottle', 13), ('021_cup', 0), ('086_woodenblock', 3))
        declarations = ''.join(
            f'        self.{name} = create_actor(scene=self, pose=None, modelname="{model}", model_id={variant})\n'
            for name, (model, variant) in zip(('red', 'blue', 'green'), assets))
        for effect in ('alias = actors\n        alias[0] = self.blue',
                       'actors.reverse()',
                       'assert actors.pop(0)',
                       'assert flag, setattr(self, "red", self.blue)',
                       'assert [None for self.red in (self.blue,)]',
                       'assert [None for actors[0] in (self.blue,)]',
                       'pending = (None for actors[0] in (self.blue,))',
                       'if setattr(self, "red", self.blue):\n            pass'):
            with self.subTest(effect=effect), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / 'envs').mkdir()
                shutil.copy2(api.ROOT / 'envs/_base_task.py', root / 'envs/_base_task.py')
                (root / 'envs/utils').mkdir()
                shutil.copy2(api.ROOT / 'envs/utils/actor_utils.py', root / 'envs/utils/actor_utils.py')
                (root / 'envs/triarm_sort_parts.py').write_text(
                    'raise RuntimeError("Never import this source")\nclass triarm_sort_parts:\n'
                    '    def load_actors(self):\n' + declarations +
                    '        actors = [self.red, self.blue]\n' + f'        {effect}\n')
                task = {'task_name': 'triarm_sort_parts', 'task_description': 'Sort three parts.',
                        'actor_list': {f'self.{name}': {'modelname': model, 'model_id': variant}
                                       for name, (model, variant) in zip(('red', 'blue', 'green'), assets)},
                        'arm_roles': {'arm_0': 'red', 'arm_1': 'blue', 'arm_2': 'green'}}
                with patch.object(api, 'ROOT', root):
                    with self.assertRaisesRegex(ValueError, 'environment|binding'):
                        api.build_prompt(task)
                    with self.assertRaisesRegex(ValueError, 'environment|binding'):
                        api.validate_response(VALID.replace('self.bottle', 'self.red').replace(
                            'self.cup', 'self.blue').replace('self.block', 'self.green'), task)

    def test_assert_test_side_effects_cannot_preserve_stale_bindings(self):
        for expression in ('actors.pop(0)', 'actors.reverse() or True',
                           '(actors := [self.blue, self.red])',
                           'setattr(self, "red", self.blue) is None',
                           'self.refresh_actors()',
                           '(self.blue if actors.pop(0) else self.red)'):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n'
                    f'        assert {expression}\n'
                    '        self.red = actors[0]\n')

    def test_assert_message_side_effects_are_conservatively_rejected(self):
        for message in ('actors.pop(0)', '(actors := [self.blue])',
                        'setattr(self, "red", self.blue)',
                        'flag and actors.reverse()', 'self.refresh_actors()'):
            for condition in ('flag', 'True', 'False'):
                with self.subTest(message=message, condition=condition), self.assertRaisesRegex(ValueError, 'environment|binding'):
                    self.check_fixture(self.direct() +
                        '        actors = [self.red, self.blue]\n'
                        f'        assert {condition}, {message}\n')

    def test_assert_side_effects_inside_supported_branch_and_loop_rejected(self):
        for body in ('        if flag:\n            assert actors.pop(0)\n',
                     '        for actor in (self.red, self.blue):\n            assert actors.pop(0)\n'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n' + body +
                    '        self.red = actors[0]\n')

    def test_pure_assertions_preserve_static_bindings_without_execution(self):
        self.check_fixture(self.direct() +
            '        actors = [self.red, self.blue]\n'
            '        assert self.red is not None\n'
            '        assert flag and self.blue is not None, "missing actor"\n'
            '        assert actors[0] is self.red, ("red", "blue")\n'
            '        assert False, "must not execute this assertion"\n'
            '        self.red = actors[0]\n')

    def test_all_comprehension_kinds_reject_attribute_and_subscript_writes(self):
        for expression in (
            '[None for self.red in (self.blue,)]',
            '{None for self.red in (self.blue,)}',
            '{0: None for self.red in (self.blue,)}',
            '(None for self.red in (self.blue,))',
            '[None for actors[0] in (self.blue,)]',
            '{None for actors[0] in (self.blue,)}',
            '{0: None for actors[0] in (self.blue,)}',
            '(None for actors[0] in (self.blue,))',
        ):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n'
                    f'        assert {expression}\n        self.red = actors[0]\n')

    def test_comprehensions_rejected_across_expression_positions(self):
        for statement in (
            '[None for self.red in (self.blue,)]',
            'unused = [None for self.red in (self.blue,)]',
            'unused: object = [None for self.red in (self.blue,)]',
            'assert flag, [None for self.red in (self.blue,)]',
            'if [None for self.red in (self.blue,)]:\n            pass',
            'unused = (0, [None for self.red in (self.blue,)])',
            'self.accept_metadata([None for self.red in (self.blue,)])',
            'unused = [None for self.red in (self.blue,)] if flag else None',
            'unused = flag and [None for self.red in (self.blue,)]',
            'if flag:\n            raise RuntimeError([None for self.red in (self.blue,)])',
            'for actor in ():\n            unused = [None for self.red in (self.blue,)]',
        ):
            with self.subTest(statement=statement), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() + f'        {statement}\n')

    def test_nested_and_unpacking_comprehension_targets_rejected(self):
        for expression in (
            '[None for (unused, self.red) in ((None, self.blue),)]',
            '[None for (unused, actors[0]) in ((None, self.blue),)]',
            '[None for *unused, self.red in ((self.blue,),)]',
            '[None for nested[0][0] in (self.blue,)]',
            '[[None for self.red in (self.blue,)] for unused in (0,)]',
            '[None for unused in (0,) for self.red in (self.blue,)]',
        ):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() +
                    '        actors = [self.red, self.blue]\n        nested = [actors]\n'
                    f'        assert {expression}\n')

    def test_readonly_comprehensions_are_outside_conservative_subset(self):
        for expression in ('[actor for actor in (self.red, self.blue)]',
                           '{i for i in (0, 1)}', '{i: i for i in (0, 1)}',
                           '(actor for actor in (self.red, self.blue))'):
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, 'environment|binding'):
                self.check_fixture(self.direct() + f'        unused = {expression}\n')
