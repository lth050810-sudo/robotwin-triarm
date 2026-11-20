"""Recording schema 2: measured state and applied targets are separate snapshots.

Legacy joint_action includes requested gripper caches. Do not redefine it.
The gripper coordinate uses the existing drive scale, including preload beyond
physical closure; measured closure therefore need not normalize to zero.
"""
import numpy as np


def capture_joint_snapshot(robot, tri_arm=False):
    measured, applied = {}, {}
    measured_vector, applied_vector = [], []
    sides = ('left', 'right', 'third') if tri_arm else ('left', 'right')
    for index, side in enumerate(sides):
        entity = getattr(robot, side + '_entity')
        active = entity.get_active_joints()
        qpos = np.asarray(entity.get_qpos()).copy()
        joints = getattr(robot, side + '_arm_joints')
        real = np.asarray([qpos[active.index(j)] for j in joints], dtype=float)
        target = np.asarray([j.get_drive_target()[0] for j in joints], dtype=float)
        joint, multiplier, offset = getattr(robot, side + '_gripper')[0]
        low, high = getattr(robot, side + '_gripper_scale')
        real_grip = float(np.clip(((qpos[active.index(joint)] - offset) / multiplier - low) / (high - low), 0, 1))
        target_grip = float(np.clip(((joint.get_drive_target()[0] - offset) / multiplier - low) / (high - low), 0, 1))
        name = side + '_arm' if side != 'third' else 'arm_2'
        grip_name = side + '_gripper' if side != 'third' else 'arm_2_gripper'
        for dest, values, grip in ((measured, real, real_grip), (applied, target, target_grip)):
            dest[name], dest[grip_name] = values, grip
            if tri_arm:
                dest[f'arm_{index}'] = values.copy()
                dest[f'arm_{index}_gripper'] = grip
        measured_vector.extend([*real, real_grip])
        applied_vector.extend([*target, target_grip])
    measured['vector'] = np.asarray(measured_vector)
    applied['vector'] = np.asarray(applied_vector)
    return measured, applied
