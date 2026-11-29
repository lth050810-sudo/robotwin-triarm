"""Reload saved heads, reproduce out-of-fold scores, and check archived decisions."""
from collections import Counter
from study import B, J, R, ambiguity, assess, dataset, feature, head, infer, read, save, sha
import json
import numpy as np
import torch


def load_heads(key, width):
    state = torch.load(J / 'weights' / f'{key}.pt', map_location='cpu', weights_only=True)
    member, support = head(width, 8), head(width + 8, 3)
    member.load_state_dict(state['m'])
    support.load_state_dict(state['s'])
    return member.eval(), support.eval()


def archived(folder, event):
    retest = folder / 'retest'
    prediction = read(retest / f'prediction-{event:06}.json')
    before = retest / 'decisions' / f'decision-{event:06}-request.json'
    if before.exists():
        obs = read(before)['observation']
        contact, feedback = obs['contact'], obs['previous_result']
    else:
        previous = read(retest / 'decisions' / f'decision-{event-1:06}.json')
        feedback = previous['feedback']
        contact = feedback['policy_contact']
        assert previous['end_step'] == feedback['sim_step']
    assert prediction['observation_step'] == feedback['sim_step']
    p = prediction['prediction']
    record = json.loads((folder / 'heads.jsonl').read_text().splitlines()[event])
    assert int(np.argmax(record['selection_logits'])) == p['kind']
    def mask(bits):
        return sum(1 << i for i, b in enumerate(bits) if b)
    packet = [p['kind'], mask(p['members']), mask(p['support']) & mask(p['members'])]
    return packet, feature(p['kind'], contact, feedback), feedback['sim_step']


def main():
    rows, x = dataset()
    summary = read(J / 'results.json')
    oof = read(J / 'oof.json')
    reference = read(R / 'heldout.json')['A']
    assert assess(reference) == summary['reference']
    assert assess(oof) == summary['total']
    ref = {(r['source'],r['event']): r for r in reference}
    scores = {(r['source'],r['event']): r for r in oof}
    for seed in sorted({r['seed'] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r['seed'] == seed]
        models = load_heads(seed, x.shape[1])
        for i, pred in zip(ids, infer(*models, x[ids])):
            key = rows[i]['source'], rows[i]['event']
            assert pred['pred'] == scores[key]['pred']
            assert np.allclose(pred['support_scores'], scores[key]['support_scores'], atol=1e-5)
            assert pred['pred'][0] == ref[key]['pred'][0]
            assert scores[key]['estimated_ticks'] == ref[key]['estimated_ticks']
    out = {}
    models = load_heads('all', x.shape[1])
    for prefix, events in [('panda-continue-R31/R31-', [(1,37),(2,37),(2,38),(2,39),(2,40),(2,41),(2,64)]),
                           ('panda-R32D-loop/D-', [(1,37),(2,37)])]:
        for layout,event in events:
            folder = B / (prefix + str(2026112200 + layout))
            old, vec, step = archived(folder,event)
            pred, = infer(*models, torch.tensor(vec[None]))
            matched = (x[:,:11] == torch.tensor(vec[:11])).all(1)
            grouped = Counter((rows[i]['phase'],rows[i]['member'],rows[i]['support']) for i in range(len(rows)) if matched[i])
            out[f'{folder.name}:e{event}'] = dict(step=step, archived=old, current=pred, input=vec.tolist(),
                                                  same_predicted_action_and_held=len(x[matched]),
                                                  coverage={str(k):v for k,v in grouped.items()})
    for layout in [1,2]:
        k = str(2026112200+layout)+':e37'
        assert out['D-'+k]['input'] == out['R31-'+k]['input']
    z=x.clone()
    z[:,23]=0  # Remove just the preceding executed step count for the collision audit.
    bound=ambiguity(rows,z,range(len(rows)))
    clears=Counter((r['arm'],r['support'],r['pred'][2]) for r in oof if r['phase']=='cleared')
    report=dict(archived=out, strict_reload_count=len(scores), frozen_hashes={p.name:sha(p) for p in
                (R/'heldout.json',R/'scores.json',J/'oof.json',J/'results.json')},
                identical_except_steps_ceiling=bound['empirical_ceiling'],
                clear_support={str(k):v for k,v in clears.items()})
    save(J/'audit.json',report)


if __name__=='__main__':
    main()
