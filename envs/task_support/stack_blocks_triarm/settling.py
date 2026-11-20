import numpy as np
def settling_elapsed(elapsed,linear,angular,dt):
    linear=np.asarray(linear);angular=np.asarray(angular)
    if (linear.shape!=(3,) or angular.shape!=(3,) or not np.isfinite(np.r_[elapsed,dt,linear,angular]).all()
            or elapsed<0 or abs(dt-.004)>1e-9):raise ValueError('Invalid native stability evidence')
    return elapsed+dt if np.linalg.norm(linear)<=.001 and np.linalg.norm(angular)<=.01 else 0.
