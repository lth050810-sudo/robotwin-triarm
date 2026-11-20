"""Select release actions using learned scores within the public contact protocol."""
import numpy as np


def select_release(kind_scores, member_scores, support_scores, duration, contact):
    kind, mask, ticks = _release_action(kind_scores, member_scores, support_scores, duration, contact)
    cycle = contact.get('hold_cycle')
    if kind != 4 or cycle is None:
        return kind, mask, ticks
    ticket = contact['pending']
    if ticket:
        if ticket['kind'] == 'hold':
            arms = sum(1 << int(arm[-1]) for arm in ticket['arms'])
            return 5, arms, min(ticks, ticket['budget'] - ticket['cursor'])
        return kind, mask, ticks
    if mask is None:
        if len(member_scores) == 8:
            members = int(np.argmax(member_scores[1:])) + 1
        else:
            members = sum(1 << i for i,v in enumerate(member_scores) if v > 0)
    else:
        members = mask
    if members & cycle['blocked'] or (members and members == cycle['refused']):
        # Only rank transport moves here. A kind change uses its own continuous slice.
        return int(np.argmax(kind_scores[:2])), None, ticks
    return kind, mask, ticks


def _release_action(kind_scores, member_scores, support_scores, duration, contact):
    kind = int(np.argmax(kind_scores))
    ticket = contact['pending']
    if ticket and (ticket['kind'] == 'release' or kind in (6, 7)):
        continuation = {'close': 3, 'hold': 5, 'release': 7}[ticket['kind']]
        members = sum(1 << int(arm[-1]) for arm in ticket['arms'])
        remaining = ticket['budget'] - ticket['cursor']
        if remaining < 1:
            raise ValueError('Exhausted public contact ticket')
        return continuation, members, min(duration, remaining)
    if kind not in (6, 7):
        return kind, None, duration

    held = [i for i in range(3) if contact['states'][f'arm_{i}'] == 'HELD']
    free = any(value in ('FREE', 'RELEASED') for value in contact['states'].values())
    scores = np.copy(kind_scores)
    scores[[3, 5, 7]] = -np.inf
    if not free:
        scores[2] = -np.inf
    if not held:
        scores[[4, 6]] = -np.inf
    kind = int(np.argmax(scores))
    if kind != 6:
        return kind, None, duration

    # Each valid release names one holder and explicitly declares its support.
    # For binary heads, singleton log-likelihoods differ by the selected logit.
    singleton = np.array([member_scores[1 << i] if len(member_scores) == 8
                          else member_scores[i] for i in held])
    support = np.asarray(support_scores)[held]
    arm = held[int(np.argmax(singleton + support))]
    return kind, 1 << arm, duration

