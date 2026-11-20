"""Exclusive evidence files and integrity checks; existing data is never replaced."""
from pathlib import Path
import gzip,hashlib,io,json
from .collection_contract import plain


def exclusive_json(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(plain(value),f,indent=2,allow_nan=False,ensure_ascii=False)


def exclusive_gzip_json(path,value):
    with Path(path).open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding='utf-8') as text:
                json.dump(plain(value),text,allow_nan=False,separators=(',',':'))


def _file(root,name):
    root=Path(root).resolve();relative=Path(name);path=root/relative
    if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError('Artifact outside evidence bundle')
    if not path.is_file():raise ValueError('Missing artifact: '+str(name))
    return path


def file_manifest(root,names):
    result={}
    for name in names:
        p=_file(root,name);digest=hashlib.sha256();size=0
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):
                digest.update(block);size+=len(block)
        result[str(name)]=dict(sha256=digest.hexdigest(),bytes=size)
    return result


def verify_files(root,manifest):
    if not isinstance(manifest,dict) or not manifest:raise ValueError('Missing artifact manifest')
    if file_manifest(root,manifest)!=manifest:raise ValueError('Artifact integrity mismatch')
    return True
