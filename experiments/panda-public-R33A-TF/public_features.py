import numpy as np

def feature(kind,contact,fb):
    # Numeric reason payloads and absolute clock fields never enter either head.
    arms=tuple(f"arm_{i}" for i in range(3))
    states=[contact["states"][a] for a in arms]
    assert set(states)<={"HELD","FREE"}
    ticket=contact["pending"] or {}
    budget=ticket.get("budget",0)
    reason=fb.get("reason")
    code=reason.get("code") if isinstance(reason,dict) else ("request_rejected" if reason else None)
    return np.float32([*(kind==j for j in range(8)),*(v=="HELD" for v in states),
                       *(ticket.get("kind")==s for s in (None,"close","hold","release")),
                       *(a in ticket.get("arms",[]) for a in arms),ticket.get("cursor",0)/max(1,budget),budget/100,
                       fb.get("accepted") is not None,fb.get("accepted") is True,fb.get("safety_abort") is True,
                       np.log1p(fb.get("executed_steps") or 0)/6,code is None,code=="release_approach_required",
                       code not in (None,"release_approach_required")])
