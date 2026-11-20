"""Check declared actor identities in a small source-only load_actors subset.

This checks source declarations, not whether initialization succeeds at runtime.
Supports explicit create_actor keywords, aliases, literal bounded loops and
literal class asset tables. Unresolved identities are rejected, never executed.
Comprehensions and generator expressions anywhere in load_actors are unsupported,
including read-only forms; use fixed containers and supported for loops instead.
"""
import ast
from dataclasses import dataclass

UNKNOWN = object()
POSE = object()


@dataclass(frozen=True)
class Asset:
    modelname: str
    model_id: object


def _self(node):
    return isinstance(node, ast.Name) and node.id == 'self'


def _value(node, values):
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > 64:
            return UNKNOWN
        items = [_value(item, values) for item in node.elts]
        if any(item is UNKNOWN for item in items):
            return UNKNOWN
        return tuple(items) if isinstance(node, ast.Tuple) else items
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        pass
    if isinstance(node, ast.Name):
        return values.get(node.id, UNKNOWN)
    if isinstance(node, ast.Attribute) and _self(node.value):
        return values.get('self.' + node.attr, UNKNOWN)
    if isinstance(node, ast.Subscript):
        base, key = _value(node.value, values), _value(node.slice, values)
        if isinstance(base, (dict, list, tuple)) and type(key) in (str, int):
            try:
                return base[key]
            except (KeyError, IndexError, TypeError):
                pass
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name == 'create_actor' and name not in values:
            # Explicit variant required: do not silently assume a factory default.
            keywords = {k.arg: k.value for k in node.keywords}
            if node.args or None in keywords or len(keywords) != len(node.keywords):
                return UNKNOWN
            model = _value(keywords.get('modelname'), values)
            variant = _value(keywords.get('model_id'), values)
            if isinstance(model, str) and (variant is None or type(variant) is int and variant >= 0):
                return Asset(model, variant)
        if name in ('sapien.Pose', 'Pose'):
            return POSE
    return UNKNOWN


def _assign(target, value, values):
    if isinstance(target, ast.Name):
        values[target.id] = value
    elif isinstance(target, ast.Attribute) and _self(target.value):
        values['self.' + target.attr] = value
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            _assign(item, UNKNOWN, values)
    elif isinstance(target, ast.Starred):
        _assign(target.value, UNKNOWN, values)
    elif isinstance(target, ast.Subscript):
        # Invalidating only this spelling leaves aliases and enclosing tables
        # with stale identities. This source-only subset does not model writes.
        raise ValueError('Unsupported environment binding: container item mutation')


def _merge(left, right):
    return {key: left.get(key, UNKNOWN) if left.get(key, UNKNOWN) == right.get(key, UNKNOWN)
            else UNKNOWN for key in left.keys() | right.keys()}


def _check_expression(expression, values, *, condition=False, allow_attribute_write=False):
    """Reject container operations we cannot track, including escaped methods.

    No Python methods are executed here. Fixed indexing/iteration remains
    supported, as do identity-neutral Actor calls such as set_mass/set_name.
    """
    mutators = {'append', 'extend', 'insert', 'remove', 'pop', 'clear',
                'reverse', 'sort', 'update', 'setdefault', 'popitem',
                '__setitem__', '__delitem__', '__iadd__', '__imul__', '__ior__'}
    if expression is None:
        return
    if condition and any(isinstance(part, ast.Call) for part in ast.walk(expression)):
        raise ValueError('Unsupported environment binding: condition call may have side effects')
    for part in ast.walk(expression):
        if isinstance(part, ast.NamedExpr):
            raise ValueError('Unsupported environment binding: assignment expression side effect')
        if isinstance(part, (ast.IfExp, ast.BoolOp)) and any(
                isinstance(child, ast.Call) for child in ast.walk(part)):
            raise ValueError('Unsupported environment binding: conditional expression side effect')
        if (isinstance(part, ast.Call) and isinstance(part.func, ast.Name)
                and part.func.id in ('setattr', 'delattr')
                and not (part is expression and allow_attribute_write)):
            raise ValueError('Unsupported environment binding: nested attribute write')
        if isinstance(part, ast.Attribute) and (
                isinstance(_value(part.value, values), (list, tuple, dict))
                or part.attr in mutators):
            # Reject even an extracted method; a later alias call is opaque.
            raise ValueError('Unsupported environment binding: container method or attribute access')


def _statements(body, values):
    for node in body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
            tracked_write = (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                             and bool(node.value.args) and _self(node.value.args[0]))
            _check_expression(node.value, values, allow_attribute_write=tracked_write)
        elif isinstance(node, ast.For):
            _check_expression(node.iter, values)
        elif isinstance(node, ast.If):
            # This must run before the raise-only initialization guard shortcut.
            _check_expression(node.test, values, condition=True)
        elif isinstance(node, ast.Assert):
            # Inspect both expressions without evaluating the assertion or
            # using it to establish bindings, even if its test is a literal.
            _check_expression(node.test, values, condition=True)
            _check_expression(node.msg, values, condition=True)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = _value(node.value, values)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                _assign(target, value, values)
        elif isinstance(node, (ast.AugAssign, ast.Delete)):
            if isinstance(node, ast.AugAssign) and type(_value(node.target, values)) not in (
                    int, float, complex, str, bytes, bool, tuple):
                raise ValueError('Unsupported environment binding: possible in-place alias mutation')
            for target in node.targets if isinstance(node, ast.Delete) else [node.target]:
                _assign(target, UNKNOWN, values)
        elif isinstance(node, ast.For):
            sequence = _value(node.iter, values)
            if isinstance(node.target, ast.Name) and isinstance(sequence, (tuple, list)) and len(sequence) <= 64 and not node.orelse:
                if any(isinstance(n, (ast.Break, ast.Continue, ast.Return)) for n in ast.walk(node)):
                    raise ValueError('Unresolved environment binding: loop control flow')
                for item in sequence:
                    values[node.target.id] = item
                    _statements(node.body, values)
            else:
                raise ValueError('Unresolved environment binding: dynamic loop')
        elif isinstance(node, ast.If):
            # An initialization failure guard only aborts the task; it cannot
            # establish or change the identities on a successful path.
            if len(node.body) == 1 and isinstance(node.body[0], ast.Raise) and not node.orelse:
                continue
            left, right = dict(values), dict(values)
            _statements(node.body, left)
            _statements(node.orelse, right)
            values.update(_merge(left, right))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id in ('setattr', 'delattr'):
                if not call.args or not _self(call.args[0]):
                    continue
                name = _value(call.args[1], values) if len(call.args) > 1 else UNKNOWN
                if not isinstance(name, str) or call.keywords:
                    raise ValueError('Unresolved environment binding: dynamic attribute name')
                value = _value(call.args[2], values) if call.func.id == 'setattr' and len(call.args) == 3 else UNKNOWN
                values['self.' + name] = value
        elif isinstance(node, (ast.While, ast.Try, ast.With, ast.Return, ast.Match, ast.FunctionDef, ast.AsyncFunctionDef)):
            raise ValueError('Unsupported environment binding control flow: ' + type(node).__name__)


def check_environment_bindings(task, path):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == task['task_name']]
    if len(classes) != 1:
        raise ValueError('Task environment class does not match task_name uniquely')
    cls = classes[0]
    loaders = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'load_actors']
    if len(loaders) != 1:
        raise ValueError('Unresolved environment binding: require local load_actors')
    # Targets can write attributes/items without Call or NamedExpr. Preflight
    # the whole loader, including deferred/unreachable forms, before binding.
    if any(isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp))
           for node in ast.walk(loaders[0])):
        raise ValueError('Unsupported environment binding: comprehension or generator expression')
    values = {}
    for node in cls.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values['self.' + target.id] = _value(node.value, {})
    _statements(loaders[0].body, values)
    for actor, info in task['actor_list'].items():
        actual = values.get(actor, UNKNOWN)
        model = info.get('modelname')
        if model in (None, 'None'):
            matches = actual is POSE
        else:
            matches = (isinstance(actual, Asset) and 'model_id' in info
                       and (info['model_id'] is None or type(info['model_id']) is int)
                       and actual.modelname == model and actual.model_id == info['model_id'])
        if not matches:
            raise ValueError('Unresolved or mismatched environment asset binding: ' + actor)
