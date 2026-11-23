import hashlib
import json
from pathlib import Path

J = Path(__file__).resolve().parent
B = J.parent
R = B / "panda-onpolicy-R13"
A = B / "panda-history-20261120-R2/candidate"
H = B / "panda-handoff-R11"
PARENT = "c9dae831393b08c2beb2818da353e5f395f4d99f7a19204b67329560242297fa"


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(x, indent=2))
    temp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check_layout(scene):
    protocol = read(R / "protocol.json")
    assert (
        scene["layout_id"] in protocol["old_layout_ids"]
        and scene["layout_id"] not in protocol["held_out"]
    )


def geom(m, cfg):
    import numpy as np

    conf = cfg["configuration"]
    return dict(
        xy_mm=float(np.linalg.norm(m[:2, 3] - cfg["stack_xy"]) * 1000),
        gap_mm=float(
            (
                m[2, 3]
                - abs(m[2, :3]) @ conf["cube_half_size_m"]
                - conf["table_surface_z_m"]
            )
            * 1000
        ),
    )
