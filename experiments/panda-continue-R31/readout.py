"""One-vs-rest logit margin for the continue_release class; only causal public fields."""
import numpy as np

NAMES=("none","close","hold","release","cursor_fraction","budget_steps_100",
       "arm_0","arm_1","arm_2","has_feedback","accepted","safety_abort","executed_steps_log")

def features(obs):
    pending=obs["contact"]["pending"] or {}
    kind=pending.get("kind")
    budget=pending.get("budget",0)
    fb=obs.get("previous_result") or {}
    arms=pending.get("arms",[])
    return np.asarray([*(kind==k for k in (None,"close","hold","release")),
                       pending.get("cursor",0)/max(1,budget),budget/100.,
                       *(f"arm_{i}" in arms for i in range(3)),fb.get("accepted") is not None,fb.get("accepted") is True,
                       fb.get("safety_abort") is True,np.log1p(fb.get("executed_steps") or 0)/6],dtype=np.float64)

def apply(scores,feature,w,b):
    result=scores.copy()
    result[7]=np.max(scores[:7])+float(feature@w+b)
    return result
