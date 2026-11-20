"""Equivalent path-parameter scaling for a failed Panda joint segment."""
import numpy as np


def parameterize_segment(planner,path,dt):
    try:
        return planner.TOPP(path,dt,verbose=False)
    except RuntimeError as error:
        path=np.asarray(path,dtype=float)
        if (str(error)!='Fail to parameterize path' or path.shape!=(2,7)
                or not np.isfinite(path).all()):raise
        span=float(np.max(np.abs(path[1]-path[0])))
        if not np.isfinite(span) or span<=0.:raise
        # The installed MPLib uses s=[0,1] even when every derivative is tiny.
        # Re-scaling s leaves the same straight joint-space path and physical
        # velocity/acceleration constraints, without discarding the requested
        # correction or changing any successful ordinary-plan timing.
        # Feasibility is invariant to a positive affine path parameter. An
        # arbitrary joint-displacement cutoff would only move the numerical
        # failure boundary; physical limits are enforced below and by caller.
        import toppra as ta
        from toppra import constraint,algorithm
        native=planner.planner
        velocity=np.asarray(native.joint_vel_limits,dtype=float)
        acceleration=np.asarray(native.joint_acc_limits,dtype=float)
        if (velocity.shape!=(7,) or acceleration.shape!=(7,)
                or not np.isfinite(np.r_[velocity,acceleration,dt]).all()
                or np.any(velocity<=0) or np.any(acceleration<=0) or dt<=0):
            raise ValueError('Invalid short-path timing limits') from error
        curve=ta.SplineInterpolator(np.array([0.,span]),path)
        solver=algorithm.TOPPRA([constraint.JointVelocityConstraint(velocity),
            constraint.JointAccelerationConstraint(acceleration)],curve,parametrizer='ParametrizeConstAccel')
        trajectory=solver.compute_trajectory()
        if trajectory is None:raise RuntimeError('Fail to parameterize scaled short path') from error
        duration=float(trajectory.duration)
        if not np.isfinite(duration) or int(duration/dt)<2:raise ValueError('Invalid short-path duration') from error
        times=np.linspace(0,duration,int(duration/dt))
        positions=trajectory(times);velocities=trajectory(times,1);accelerations=trajectory(times,2)
        if (not np.isfinite(np.r_[positions.ravel(),velocities.ravel(),accelerations.ravel()]).all()
                or not np.allclose(positions[[0,-1]],path,atol=1e-10,rtol=0)
                or np.any(np.abs(velocities)>velocity+1e-8)
                or np.any(np.abs(accelerations)>acceleration+1e-8)):
            raise ValueError('Invalid scaled short-path result') from error
        return times,positions,velocities,accelerations,duration
