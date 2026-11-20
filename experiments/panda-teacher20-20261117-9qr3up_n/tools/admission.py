"""Dataset membership gate, separate from native per-episode validation."""
def validate_membership(rows,expected_seeds):
    if len(rows)!=20 or len(expected_seeds)!=20:raise ValueError('Exactly20 complete episodes required')
    if {r['seed'] for r in rows}!=set(expected_seeds):raise ValueError('Unexpected or missing seed')
    if len({r['layout_id'] for r in rows})!=20:raise ValueError('Duplicate layout geometry')
    if any(r.get(k) is not True for r in rows for k in ('passed','full','teacher','timing','source')):
        raise ValueError('Failed, incomplete, mixed-origin or unverified episode')
    return True
