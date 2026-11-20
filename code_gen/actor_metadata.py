"""Read RoboTwin point semantics and selected mesh metadata without simulation."""
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import re


def _json(path):
    if not path.is_file():
        raise ValueError('Missing asset metadata: ' + str(path))
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Asset metadata must be a mapping: ' + str(path))
    return value


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _point_count(metadata, field):
    matrices = metadata.get(field, [])
    if not isinstance(matrices, list):
        raise ValueError('Invalid point matrix list: ' + field)
    for matrix in matrices:
        if (not isinstance(matrix, list) or len(matrix) != 4
                or any(not isinstance(row, list) or len(row) != 4 or not all(_number(v) for v in row) for row in matrix)):
            raise ValueError('Invalid 4x4 point matrix: ' + field)
    return len(matrices)


def _semantics(points, field, count):
    entries = points.get(field, [])
    if not isinstance(entries, list):
        raise ValueError('Invalid semantic point list: ' + field)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Invalid semantic point entry')
        value = entry.get('id')
        ids = [] if value is None else value if isinstance(value, list) else [value]
        if any(type(index) is not int or index < 0 or index >= count for index in ids):
            raise ValueError('Semantic point ID not present in selected model: ' + field)
    return deepcopy(entries)


def enrich_actors(actor_list, *, assets_root):
    root = Path(assets_root).resolve()
    result = deepcopy(actor_list)
    for actor, info in result.items():
        name = info.get('modelname')
        if name is None or name == 'None':
            info['metadata_status'] = 'non_asset_reference'
            continue
        if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('Invalid modelname for ' + actor)
        if 'model_id' not in info:
            raise ValueError('Explicit model_id required for ' + actor + '; do not guess the asset variant')
        model_id = info['model_id']
        if model_id is not None and (type(model_id) is not int or model_id < 0):
            raise ValueError('model_id must be null or a nonnegative integer')
        folder = (root / name).resolve()
        if not folder.is_relative_to(root):
            raise ValueError('Asset path escapes assets_root')
        suffix = '' if model_id is None else str(model_id)
        metadata_path = folder / ('model_data' + suffix + '.json')
        semantics_path = folder / 'points_info.json'
        for path in (metadata_path, semantics_path):
            if not path.resolve().is_relative_to(root):
                raise ValueError('Asset metadata path escapes assets_root')
        metadata = _json(metadata_path)
        semantics = _json(semantics_path)
        scale = metadata.get('scale')
        if not isinstance(scale, list) or len(scale) != 3 or any(not _number(v) or v <= 0 for v in scale):
            raise ValueError('Expected three positive finite asset scale values')
        meshes = {}
        for kind in ('visual', 'collision'):
            candidates = [base / filename for base in (folder / kind, folder)
                          for filename in ('base' + suffix + '.glb', 'textured' + suffix + '.obj')]
            selected = next((path for path in candidates if path.is_file()), None)
            if selected is None or not selected.resolve().is_relative_to(root):
                raise ValueError('Missing or unsafe ' + kind + ' mesh for ' + actor)
            meshes[kind] = str(selected.relative_to(root))
        contact = _point_count(metadata, 'contact_points_pose')
        functional = _point_count(metadata, 'functional_matrix')
        target = _point_count(metadata, 'target_pose')
        info.update(contact_points=_semantics(semantics, 'contact_points', contact),
                    functional_points=_semantics(semantics, 'functional_points', functional),
                    point_counts={'contact': contact, 'functional': functional, 'target': target},
                    scale=scale, mesh_files=meshes, metadata_status='files_and_point_ids_checked')
        # Keep modelname/model_id for provenance; empty point lists do not prove graspability.
        info['metadata_sources'] = [str(metadata_path.relative_to(root)), str(semantics_path.relative_to(root))]
    return result
