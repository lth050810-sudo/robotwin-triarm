"""Rigid-grasp endpoint estimates on the recorded failure frame, in millimetres."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from compare import BASE, HERE, read, stream


def transform(xyz, rot):
    m = np.eye(4)
    m[:3, :3] = rot.as_matrix()
    m[:3, 3] = xyz
    return m


def hand_fk(config):
    arm = config["left_embodiment_config"]
    robot = ET.parse(Path(config["left_robot_file"]) / arm["urdf_path"])
    parents = {j.find("child").get("link"): j for j in robot.findall("joint")}
    chain = []
    link = "panda_hand"
    while link in parents:
        joint = parents[link]
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        axis = None
        if joint.get("type") != "fixed":
            assert joint.get("type") == "revolute"
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        chain.append((transform(xyz, Rotation.from_euler("xyz", rpy)), axis))
        link = joint.find("parent").get("link")
    pose = np.array(arm["robot_pose"][0])
    assert config["embodiment_dis"] == 0
    base = transform(pose[:3], Rotation.from_quat(pose[[4, 5, 6, 3]]))

    def fk(q):
        m = base.copy()
        angles = iter(q)
        for origin, axis in reversed(chain):
            m = m @ origin
            if axis is not None:
                m = m @ transform([0, 0, 0], Rotation.from_rotvec(next(angles) * axis))
        assert next(angles, None) is None
        return m
    return fk


def calculate(layout, case, sample=None):
    folder = BASE / f"panda-handoff-R11/{layout}-R10/retest"
    f = case["model"][-1]
    fk = hand_fk(read(folder / "binding.json")["configuration"])
    scene = read(folder / "decisions/session.json")["layout"]
    half = scene["configuration"]["cube_half_size_m"]
    plane = scene["configuration"]["table_surface_z_m"]
    frame = next(stream(folder, f["step"], f["step"]))
    measured = np.asarray(f["measured"][0])
    relative = np.linalg.inv(fk(measured)) @ frame["poses"][0]
    delta = np.array(f["delta"][0])
    teacher = np.array(case["teacher_nearest"][0]["delta"][0])
    joints = dict(start=measured, issued=measured + delta, nearest_teacher_delta=measured + teacher)
    for i in range(7):
        adjusted = delta.copy()
        adjusted[i] = 0
        joints[f"issued_without_J{i+1}_increment"] = measured + adjusted
        adjusted[i] = teacher[i]
        joints[f"issued_with_teacher_J{i+1}_increment"] = measured + adjusted
    if sample:
        joints["rejected_sample"] = sample["sampled_q"][:7]
    out = {}
    for name, q in joints.items():
        m = fk(q) @ relative
        out[name] = dict(gap_mm=1000 * (m[2, 3] - abs(m[2, :3]) @ half - plane),
                         xy_error_mm=(1000 * (m[:2, 3] - scene["stack_xy"])).tolist())
    if sample:
        gap = 1000 * (sample["bottom_m"] - sample["plane_m"])
        err = out["rejected_sample"]["gap_mm"] - gap
        assert abs(err) < .05, (layout, err)
        out["sampling_crosscheck_error_mm"] = err
    return out


if __name__ == "__main__":
    import sys
    compare = read(HERE / "comparison.json")
    cases = {}
    for layout in ("0", "16"):
        sample = read(HERE / f"verified-{layout}/sample.json") if "--verified" in sys.argv else None
        cases[layout] = calculate(layout, compare[layout], sample)
    name = "geometry.json" if "--verified" in sys.argv else "geometry-preview.json"
    (HERE / name).write_text(json.dumps(cases, indent=2))
