"""Read-only, post-physics joint tracking diagnostics; never a control command."""
import math

def read_arm_tracking(art, joints):
    names=[j.get_name() for j in art.get_active_joints()]
    selected=[j.get_name() for j in joints]
    if len(set(names))!=len(names) or len(set(selected))!=len(selected):
        raise ValueError('Ambiguous joint identity')
    indices=[names.index(name) for name in selected]
    measured=[float(art.get_qpos()[i]) for i in indices]
    target=[float(j.get_drive_target()[0]) for j in joints]
    if not all(math.isfinite(v) for v in measured+target):
        raise ValueError('Nonfinite tracking diagnostic')
    return dict(joint_names=selected,joint_indices=indices,measured=measured,target=target,
                target_minus_measured=[t-q for t,q in zip(target,measured)])
