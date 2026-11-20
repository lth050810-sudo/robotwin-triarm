"""Formal Panda collection remains one process per container/user."""
from contextlib import contextmanager
from pathlib import Path
import os,tempfile


@contextmanager
def panda_collection_slot(path=None):
    import fcntl
    path=Path(path) if path is not None else Path(tempfile.gettempdir())/('robotwin-panda-collection-'+str(os.getuid())+'.lock')
    fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another Panda collection is already running; supported formal collection is serial') from error
        yield
    finally:
        # Do not unlink: a waiter must never lock a different inode under the
        # same name. Kernel lock release also handles process crashes.
        os.close(fd)
