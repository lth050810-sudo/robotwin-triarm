"""Explicit seed13 teacher candidate refinement; no actuator or validator changes."""
from copy import deepcopy

def coalesce_seed13(script,seed):
    if seed!=2026111713:raise ValueError('Candidate variant is scoped to original development seed13')
    labels=['top_transfer:10325','top_transfer:10425','top_transfer:10525']
    positions=[[i for i,r in enumerate(script) if r.get('label')==label] for label in labels]
    if any(len(p)!=1 for p in positions):raise ValueError('Missing unique coalescing boundary')
    a,b,c=[p[0] for p in positions]
    if [a,b,c]!=list(range(a,a+3)):raise ValueError('Coalescing boundary must be adjacent')
    packets=[script[i] for i in (a,b,c)]
    for packet in packets:
        if packet.get('kind')!='move' or packet.get('action_type')!='qpos' or len(packet.get('action',[]))!=24:
            raise ValueError('Only adjacent nominal qpos targets can be coalesced')
    def invariant(packet):
        value=deepcopy(packet);value.pop('label');action=value.pop('action')
        return value,action[:16],action[23]
    if invariant(packets[0])!=invariant(packets[1]) or invariant(packets[0])!=invariant(packets[2]):
        raise ValueError('Coalescing would remove a companion, grip or support change')
    result=deepcopy(script);removed=result.pop(b)
    return result,dict(seed=seed,removed_candidate=removed,preceding_label=labels[0],following_label=labels[2],
                       removed_count=1,scope='one internal transport target removed; all other static candidate templates and acceptance unchanged')
