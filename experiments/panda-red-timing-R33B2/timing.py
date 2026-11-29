"""Causal, five-input red timing correction. Velocities use the public simulation clock."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def features(decisions, event):
    times, steps, joints = [], [], []
    for i in range(event-2, event+1):
        stem = Path(decisions) / f"decision-{i:06}"
        public = json.loads(stem.with_name(stem.name+"-request.json").read_text())["observation"]
        times.append(public["sim_time"])
        steps.append(public["sim_step"])
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as frame:
            joints.append(frame["state"].astype(float).reshape(3,8)[1,:7])
            if i==event:
                target = frame["control_target"].astype(float).reshape(3,8)[1,:7]
    dt = np.diff(times)
    displacement = np.linalg.norm(np.diff(joints, axis=0), axis=1)
    valid = dt>0
    assert (dt>=0).all() and np.array_equal(valid,np.diff(steps)>0)
    assert (displacement[~valid]==0).all()
    speed = np.divide(displacement,dt,out=np.zeros(2),where=valid)
    x = np.r_[speed,np.linalg.norm(target-joints[-1]),valid]
    assert np.isfinite(x).all()
    return x


def transform(x, mode):
    x = np.array(x,dtype=float,copy=True)
    assert x.shape[-1]==5 and mode in ("linear","log")
    if mode=="log":
        x[:,:3] = np.log1p(1000*x[:,:3])
    return x


def predict(model, x):
    z = (transform(x,model["mode"])-model["center"])/model["scale"]
    return z @ model["weights"] + model["bias"]


def fit(mode, x, margin, label, weights):
    z = transform(x,mode)
    center = np.r_[z[:,:3].mean(0),0.,0.]
    scale = np.r_[z[:,:3].std(0),1.,1.]
    scale[scale==0] = 1.
    z = np.column_stack([(z-center)/scale,np.ones(len(z))])
    sign = np.where(label==6,1.,-1.)
    def objective(w):
        short = np.maximum(0,2-sign*(margin+z@w))
        cost = weights @ (short**2) + .001*np.sum(w[:-1]**2)
        grad = z.T @ (-2*weights*short*sign) + np.r_[.002*w[:-1],0.]
        return cost, grad
    w0 = np.zeros(z.shape[1])
    result = minimize(objective,w0,method="L-BFGS-B",jac=True,
                      options=dict(ftol=1e-13,gtol=1e-9,maxiter=2000))
    assert result.success and np.isfinite(result.x).all(), result.message
    return dict(mode=mode,center=center.tolist(),scale=scale.tolist(),
                weights=result.x[:-1].tolist(),bias=float(result.x[-1]),
                rows=len(z),iterations=result.nit,loss_from_zero=float(objective(w0)[0]),
                loss_final=float(result.fun))
