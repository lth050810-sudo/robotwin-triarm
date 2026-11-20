import numpy as np

def staged_targets(start, contact_q, limits, *, slow=.010):
    contacts=np.asarray(contact_q,dtype=float);bounds=np.asarray(limits,dtype=float)
    if (contacts.shape!=(2,) or bounds.shape!=(2,) or
            not np.isfinite(np.r_[start,slow,contacts,bounds]).all()
            or not (bounds[0]<=start<=bounds[1] or start in tuple(float(np.float32(x)) for x in bounds))
            or bounds[0]>=bounds[1]
            or not 0<slow<=.015 or np.any(contacts<=bounds[0])
            or np.any(contacts>=start) or np.ptp(contacts)>.001):
        raise ValueError('Invalid or uncentered cube closing geometry')
    switch=float(contacts.max())+.003 # measured 2.4mm lag plus 0.6mm lead
    fast_seconds=max(0.,(start-switch)/.03)
    t=.004*np.arange(1,301)
    targets=start-.03*np.minimum(t,fast_seconds)-slow*np.maximum(0.,t-fast_seconds)
    if (np.any(targets<max(0.,bounds[0])) or np.any(targets>bounds[1])
            or targets[279]>float(contacts.min())-.0024):
        raise ValueError('No room for contact lag and original 80ms hold in 300 frames')
    return targets

def three_stage_targets(start,contact_q,limits):
    staged_targets(start,contact_q,limits,slow=.015) # common geometry/range validation
    contacts=np.asarray(contact_q,dtype=float)
    first=max(0.,(start-float(contacts.max())-.003)/.03)
    middle_start=start-.03*first
    middle=max(0.,(middle_start-float(contacts.min())-.0001)/.015)
    t=.004*np.arange(1,301)
    q=start-.03*np.minimum(t,first)-.015*np.clip(t-first,0,middle)-.003*np.maximum(t-first-middle,0)
    # Native measured lag: ~0.52mm offset +64ms damping*speed. Reserve0.65mm
    # plus64ms*3mm/s for the final slow segment. Fast-stage3mm lead remains.
    # This is a screening estimate; the unchanged actual80ms HELD gate is final.
    slow_lag=.00065+.064*.003
    if q[279]>float(contacts.min())-slow_lag or q.min()<max(0.,limits[0]) or q.max()>limits[1]:
        raise ValueError('No slow-contact and stable-hold window within300frames')
    return q
