"""Close this experiment's remaining acquisition servers once the training manifest is sealed."""

import os
import signal
from pathlib import Path
from common import J, read, save, sha


def main():
    manifest = J / "dataset.json"
    assert len(read(manifest)["episodes"]) >= 4
    sha256 = sha(manifest)
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().decode().split("\0")
        except (OSError, UnicodeDecodeError):
            continue
        for script in ("roll.py", "warm.py"):
            name = str(J / script)
            if name not in args:
                continue
            params = args[args.index(name) + 1 :]
            if len(params) < 4 or params[0] != "serve":
                continue
            _, case, draw, _slot = params[:4]
            if script == "roll.py":
                folder = J / f"native-{case}-{draw}"
            else:
                candidates = [
                    p
                    for prefix in ("warm", "anchor", "low", "target")
                    if (p := J / f"{prefix}-{case.split('-')[1]}-{draw}").is_dir()
                ]
                assert len(candidates) == 1
                folder = candidates[0]
            if (folder / "arrival.json").exists() or (folder / "retest/result.json").exists():
                continue
            save(
                folder / "stopped-after-seal.json",
                dict(
                    dataset_sha256=sha256,
                    reason="Training batch sealed before this branch reached takeover",
                ),
            )
            # Its unmodified simulator catches the closed inference connection
            # and writes its ordinary manifest, physical trace and timing logs.
            try:
                os.kill(int(proc.name), signal.SIGTERM)
            except ProcessLookupError:
                pass
            print("closed acquisition", folder.name)


if __name__ == "__main__":
    main()
