"""Conservative static action checks; not a Python sandbox or physics proof."""
import ast
import inspect

PURE_NAMES = {'ArmTag', 'float', 'int', 'bool', 'len', 'abs', 'min', 'max', 'range', 'list', 'tuple'}
PURE_ARRAY_APIS = {'np.array', 'np.asarray', 'np.linalg.norm', 'np.abs', 'np.clip'}
ACTOR_READS = {'get_pose', 'get_functional_point', 'get_contact_point', 'get_target_point'}


def _self_method(node):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self'


def _point(value, count, label, *, multiple=False, allow_none=False):
    try:
        value = ast.literal_eval(value)
    except (ValueError, TypeError):
        raise ValueError('Point IDs must be literal: ' + label) from None
    if value is None and allow_none:
        return
    # Runtime wraps anything except a list as a single ID; tuples are not ID lists.
    ids = value if multiple and isinstance(value, list) else [value]
    if not ids or any(type(index) is not int or not 0 <= index < count for index in ids):
        raise ValueError('Point ID outside selected model: ' + label)


def _actor_signatures(path):
    """Read the actual Actor API without importing simulation or evaluating code."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Actor'), None)
    if cls is None:
        raise ValueError('Actor class missing from API source')
    result = {}
    for node in cls.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in ACTOR_READS:
            continue
        args = node.args
        if args.vararg or args.kwarg:
            raise ValueError('Unsupported variadic Actor read signature')
        parameters, modes = [], ()
        positional = args.posonlyargs + args.args
        start = len(positional) - len(args.defaults)
        for index, arg in enumerate(positional):
            if arg.arg == 'self':
                continue
            default = ast.literal_eval(args.defaults[index - start]) if index >= start else inspect.Parameter.empty
            kind = inspect.Parameter.POSITIONAL_ONLY if index < len(args.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
            parameters.append(inspect.Parameter(arg.arg, kind, default=default))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY,
                              default=inspect.Parameter.empty if default is None else ast.literal_eval(default)))
        for arg in positional + args.kwonlyargs:
            if arg.arg == 'ret':
                annotation = arg.annotation
                if not isinstance(annotation, ast.Subscript) or ast.unparse(annotation.value) != 'Literal':
                    raise ValueError('Actor return modes must be explicit Literal values')
                modes = ast.literal_eval(annotation.slice)
                modes = modes if isinstance(modes, tuple) else (modes,)
        result[node.name] = (inspect.Signature(parameters), modes)
    if set(result) != ACTOR_READS:
        raise ValueError('Required read-only Actor API missing from source')
    return result


def check_candidate(function, task, signatures, actions, arm_value, *, actor_source):
    actor_signatures = _actor_signatures(actor_source)
    nodes = list(ast.walk(function))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    actors = task['actor_list']
    allowed_attributes = {key[5:] for key in actors} | set(signatures) | {'info', 'plan_success'}
    for node in nodes:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self':
            if node.attr not in allowed_attributes:
                raise ValueError('Unknown self attribute: ' + node.attr)
        if not isinstance(node, ast.Call):
            continue
        if _self_method(node):
            method = node.func.attr
            bound = signatures[method].bind(*node.args, **{k.arg: k.value for k in node.keywords})
            if method == 'move':
                negation = parents.get(node)
                branch = parents.get(negation)
                if (not isinstance(negation, ast.UnaryOp) or not isinstance(negation.op, ast.Not)
                        or not isinstance(branch, ast.If) or branch.test is not negation
                        or len(branch.body) != 1 or not isinstance(branch.body[0], ast.Return) or branch.orelse):
                    raise ValueError('Each move must use if not self.move(...): return')
                groups = []
                for name, value in bound.arguments.items():
                    if name == 'save_freq' or isinstance(value, ast.Constant) and value.value is None:
                        continue
                    if not _self_method(value) or value.func.attr not in actions:
                        raise ValueError('Use action constructors directly as move groups')
                    action = signatures[value.func.attr].bind(*value.args, **{k.arg: k.value for k in value.keywords})
                    groups.append(arm_value(action.arguments['arm_tag']))
                if len(groups) != len(set(groups)):
                    raise ValueError('Duplicate arm groups in one move')
            if method in {'grasp_actor', 'place_actor'}:
                actor = ast.unparse(bound.arguments['actor'])
                if actor not in actors:
                    raise ValueError('Use a declared actor directly in grasp/place')
                arm = arm_value(bound.arguments['arm_tag'])
                role = task['arm_roles'][arm]
                roles = [role] if isinstance(role, str) else role
                if actor[5:] not in roles:
                    raise ValueError('Actor does not match declared arm role: ' + actor)
                fields = (('contact_point_id', 'contact', True), ('functional_point_id', 'functional', False))
                for field, kind, multiple in fields:
                    if field in bound.arguments:
                        _point(bound.arguments[field], actors[actor].get('point_counts', {}).get(kind, 0), field, multiple=multiple, allow_none=True)
            continue
        if isinstance(node.func, ast.Name) and node.func.id in PURE_NAMES:
            continue
        if ast.unparse(node.func) in PURE_ARRAY_APIS:
            continue
        if isinstance(node.func, ast.Attribute):
            owner = ast.unparse(node.func.value)
            if owner in actors and node.func.attr in ACTOR_READS:
                method = node.func.attr
                if actors[owner].get('modelname') in (None, 'None'):
                    raise ValueError('A pose reference is not a queryable Actor: ' + owner)
                if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
                    raise ValueError('Dynamic Actor argument expansion is unsupported')
                signature, modes = actor_signatures[method]
                keywords = {k.arg: k.value for k in node.keywords}
                if len(keywords) != len(node.keywords):
                    raise ValueError('Duplicate Actor keyword arguments')
                try:
                    bound = signature.bind(*node.args, **keywords)
                except TypeError as exc:
                    raise ValueError('Invalid arguments to Actor.' + method + ': ' + str(exc)) from None
                if method != 'get_pose':
                    kind = {'get_functional_point': 'functional', 'get_contact_point': 'contact', 'get_target_point': 'target'}[method]
                    _point(bound.arguments['idx'], actors[owner].get('point_counts', {}).get(kind, 0), method)
                    if 'ret' in bound.arguments:
                        try:
                            ret = ast.literal_eval(bound.arguments['ret'])
                        except (ValueError, TypeError):
                            raise ValueError('Actor return format must be literal') from None
                        if not isinstance(ret, str) or ret not in modes:
                            raise ValueError('Unsupported Actor return format: use ' + ', '.join(modes))
                continue
        raise ValueError('Unsupported call; use listed APIs and read-only actor methods: ' + ast.unparse(node.func))
