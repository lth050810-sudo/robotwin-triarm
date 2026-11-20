"""Task-independent lifecycle decisions for the evaluation driver."""
from pathlib import Path

def resolve_paths(output,reference=None,socket=None):
    return tuple(None if p is None else str(Path(p).expanduser().resolve()) for p in (output,reference,socket))

def terminal_status(success,safety_abort,requests,max_requests):
    if safety_abort:return 'safety'
    if success:return 'success'
    if requests>=max_requests:return 'budget'
    return 'continue'
