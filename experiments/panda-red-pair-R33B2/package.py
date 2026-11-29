"""Package compact native receipts. Large synchronized sensors and physics remain on the server."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parent


def main():
    files=[]
    for d in sorted(ROOT.glob("combined-*")):
        assert (d/"retest/result.json").is_file()
        files.extend(p for p in d.glob("*") if p.is_file() and p.suffix in (".jsonl",".json"))
        files.extend(p for p in (d/"retest").glob("*") if p.is_file() and p.suffix in (".jsonl",".json"))
        files.extend(p for p in (d/"retest/decisions").glob("*.json"))
    index={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/"evidence-index.json").write_text(json.dumps(index,indent=2)+"\n")
    with tarfile.open(ROOT/"evidence.tgz","w:gz",compresslevel=5) as archive:
        for p in [ROOT/"evidence-index.json",*files]:
            archive.add(p,arcname=p.relative_to(ROOT),recursive=False)
    with tarfile.open(ROOT/"evidence.tgz","r:gz") as archive:
        for name,digest in index.items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest

if __name__=="__main__":
    main()
