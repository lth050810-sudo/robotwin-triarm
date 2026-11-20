import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest


class ActorMetadataTests(unittest.TestCase):
    def api(self):
        try:
            return importlib.import_module('code_gen.actor_metadata')
        except ModuleNotFoundError as exc:
            if exc.name != 'code_gen.actor_metadata':
                raise
            self.fail('Missing pure actor enrichment')

    def fixture(self, root):
        model = root / 'demo'
        (model / 'visual').mkdir(parents=True)
        (model / 'collision').mkdir()
        (model / 'visual/base0.glb').write_bytes(b'static file-existence fixture; not a mesh test')
        (model / 'collision/base0.glb').write_bytes(b'static file-existence fixture; not a mesh test')
        matrix = [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
        (model / 'model_data0.json').write_text(json.dumps({'scale': [1,1,1], 'contact_points_pose': [matrix], 'functional_matrix': [matrix]}))
        (model / 'points_info.json').write_text(json.dumps({'contact_points': [{'id': [0], 'description': 'grasp edge'}], 'functional_points': [{'id': 0, 'description': 'base center'}]}))
        return model

    def test_real_three_arm_assets_enriched_and_original_preserved(self):
        from code_gen.task_info import TRIARM_TASKS
        actors = TRIARM_TASKS['place_three_objects_tray_triarm']['actor_list']
        before = copy.deepcopy(actors)
        root = Path(__file__).resolve().parents[1] / 'assets/objects'
        result = self.api().enrich_actors(actors, assets_root=root)
        self.assertEqual(result['self.cup']['contact_points'][0]['id'], [0,1,2,3])
        self.assertEqual(result['self.cup']['point_counts']['contact'], 4)
        self.assertEqual(result['self.block']['point_counts']['contact'], 0)
        self.assertEqual(result['self.tray']['point_counts']['functional'], 2)
        self.assertEqual(result['self.bottle']['model_id'], 13)
        self.assertEqual(actors, before)

    def test_missing_metadata_files_and_invalid_point_ids_rejected(self):
        api = self.api()
        for scenario in ('visual', 'collision', 'points_info', 'out_of_range', 'bad_matrix', 'missing_model_id'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                model = self.fixture(root)
                info = {'modelname': 'demo', 'model_id': 0}
                if scenario in ('visual', 'collision'):
                    (model / scenario / 'base0.glb').unlink()
                elif scenario == 'points_info':
                    (model / 'points_info.json').unlink()
                elif scenario == 'out_of_range':
                    (model / 'points_info.json').write_text('{"contact_points": [{"id": [1]}]}')
                elif scenario == 'bad_matrix':
                    (model / 'model_data0.json').write_text('{"scale": [1,1,1], "contact_points_pose": [[1]], "functional_matrix": []}')
                else:
                    info.pop('model_id')
                with self.assertRaises(ValueError):
                    api.enrich_actors({'self.part': info}, assets_root=root)

    def test_asset_path_escape_and_invalid_model_id_rejected(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as temp:
            for info in ({'modelname': '../secret', 'model_id': 0}, {'modelname': '/tmp', 'model_id': 0},
                         {'modelname': 'demo', 'model_id': True}, {'modelname': 'demo', 'model_id': -1}):
                with self.subTest(info=info), self.assertRaises(ValueError):
                    api.enrich_actors({'self.part': info}, assets_root=Path(temp))

    def test_pose_entries_retained_without_invented_asset_points(self):
        result = self.api().enrich_actors({'self.goal': {'modelname': None, 'description': 'existing goal pose'}}, assets_root=Path('/unused'))
        self.assertIsNone(result['self.goal']['modelname'])
        self.assertEqual(result['self.goal']['metadata_status'], 'non_asset_reference')
        self.assertNotIn('point_counts', result['self.goal'])

    def test_target_point_count_comes_from_selected_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = self.fixture(root)
            path = model / 'model_data0.json'
            data = json.loads(path.read_text())
            data['target_pose'] = data['functional_matrix'] * 2
            path.write_text(json.dumps(data))
            result = self.api().enrich_actors({'self.part': {'modelname': 'demo', 'model_id': 0}}, assets_root=root)
            self.assertEqual(result['self.part']['point_counts'].get('target'), 2)
            data['target_pose'] = [[1]]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                self.api().enrich_actors({'self.part': {'modelname': 'demo', 'model_id': 0}}, assets_root=root)


if __name__ == '__main__':
    unittest.main()
