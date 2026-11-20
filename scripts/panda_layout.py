"""Versioned bounded stack layouts and whole-scene dataset partitions (no simulator)."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,math,random

STARTS=[[-.24,.10],[.24,.10],[0.,.02]]
STACK=[0.,-.08]
VERSION='panda_stack_layout_v1'
CONFIG=dict(version=VERSION,max_offset_m=.01,cube_half_size_m=[.025]*3,cube_mass_kg=.05,
            orientation_wxyz=[.5]*4,table_surface_z_m=.740,initial_center_z_m=.765,
            minimum_axis_separation_m=.075,sampling_attempts=1)
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def geometry_id(starts,stack):
    # SAPIEN poses are float32; quantize far below physical precision to avoid
    # false split differences from textual float roundoff.
    return 'layout-'+digest([[round(float(x),9) for x in row] for row in starts+[stack]])[:24]
def check_geometry(starts,stack):
    if (type(starts) is not list or len(starts)!=3 or any(type(p) is not list or len(p)!=2 for p in starts)
            or type(stack) is not list or len(stack)!=2):raise ValueError('Expected3 starts and target XY')
    for x,y in starts+[stack]:
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (x,y)):
            raise ValueError('Nonfinite layout')
        if not (-.35+.025<=x<=.35-.025 and -.2+.025<=y<=.25-.025):
            raise ValueError('Cube outside calibrated table interior')
    for i,p in enumerate(starts):
        for q in starts[i+1:]+[stack]:
            if max(abs(p[j]-q[j]) for j in (0,1))<.075-1e-12:
                raise ValueError('Initial/target footprints lack25mm axis clearance')
def _build(seed,mode,starts,stack):
    check_geometry(starts,stack)
    return dict(format=VERSION,layout_seed=seed,mode=mode,starts=deepcopy(starts),stack_xy=deepcopy(stack),
                configuration=deepcopy(CONFIG),configuration_sha256=digest(CONFIG),layout_id=geometry_id(starts,stack))
def make_layout(seed,mode='bounded_xy'):
    if type(seed) is not int or seed<0 or mode not in ('fixed','bounded_xy'):
        raise ValueError('Invalid layout seed/mode')
    rng=random.Random(seed)
    points=[list(p) for p in STARTS+[STACK]]
    if mode=='bounded_xy':points=[[round(v+rng.uniform(-.01,.01),12) for v in p] for p in points]
    return _build(seed,mode,points[:3],points[3])
def validate_layout(value):
    try:
        if set(value)!=set(_build(0,'fixed',STARTS,STACK)) or value['format']!=VERSION:
            raise ValueError('Invalid layout fields')
        if type(value['layout_seed']) is not int or value['layout_seed']<0:raise ValueError('Invalid seed')
        if value['configuration']!=CONFIG or value['configuration_sha256']!=digest(CONFIG):raise ValueError('Layout config changed')
        mode=value['mode']
        if mode not in ('fixed','bounded_xy','development_import'):raise ValueError('Invalid mode')
        check_geometry(value['starts'],value['stack_xy'])
        for p,q in zip(value['starts']+[value['stack_xy']],STARTS+[STACK]):
            if any(abs(a-b)>.01+1e-12 for a,b in zip(p,q)):raise ValueError('Outside10mm bounds')
        if value['layout_id']!=geometry_id(value['starts'],value['stack_xy']):raise ValueError('Layout identity changed')
        if mode!='development_import' and value!=make_layout(value['layout_seed'],mode):raise ValueError('Seed does not reconstruct layout')
    except (KeyError,TypeError) as error:raise ValueError('Invalid layout metadata') from error
    return deepcopy(value)
def validate_manifest(value):
    if value.get('format')!='panda_layout_split_v1' or not isinstance(value.get('cases'),list) or not value['cases']:
        raise ValueError('Invalid layout manifest')
    owners={};seeds=set()
    for row in value['cases']:
        layout=validate_layout(row['layout']);split=row['split'];seed=row['episode_seed']
        if split not in ('development','train','validation','test') or type(seed) is not int or seed<0 or seed in seeds:
            raise ValueError('Invalid split/duplicate episode seed')
        seeds.add(seed)
        if layout['mode']=='development_import' and split!='development':raise ValueError('Debug layout cannot be held out')
        previous=owners.setdefault(layout['layout_id'],split)
        if previous!=split:raise ValueError('Identical layout spans dataset partitions')
    return deepcopy(value)
def resolve(args):
    cfg=args.get('stack_layout_v1')
    if cfg is None:return None
    if type(cfg) is not dict or set(cfg)-{'mode','max_offset_m','manifest','manifest_sha256'}:
        raise ValueError('Unknown layout configuration')
    if cfg.get('mode') not in ('fixed','bounded_xy','development_manifest') or cfg.get('max_offset_m')!=.01:
        raise ValueError('Only fixed or10mm bounded XY is supported')
    development=cfg['mode']=='development_manifest'
    if development and 'manifest' not in cfg:raise ValueError('Development mode requires frozen manifest')
    value=None if development else make_layout(args['seed'],cfg['mode'])
    if 'manifest' in cfg:
        root=Path(__file__).resolve().parents[1];path=Path(cfg['manifest'])
        if not path.is_absolute():path=root/path
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=cfg.get('manifest_sha256'):raise ValueError('Manifest fingerprint mismatch')
        manifest=validate_manifest(json.loads(data));rows=[r for r in manifest['cases'] if r['episode_seed']==args['seed']]
        if len(rows)!=1:raise ValueError('Scene outside frozen manifest')
        if development:
            if rows[0]['split']!='development':raise ValueError('Teacher may only use development layouts')
            value=validate_layout(rows[0]['layout'])
        elif rows[0]['layout']!=value:raise ValueError('Scene outside frozen manifest')
    elif 'manifest_sha256' in cfg:raise ValueError('Missing manifest')
    return value
