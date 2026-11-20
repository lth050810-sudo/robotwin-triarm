"""Read-only coverage/state audit using recorded public observations and requests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    j = a.job
    sys.path.insert(0, str(j / 'src'))
    from policy.robofactory_dp_panda.observation import encode_observation, CAMERAS
    manifest = json.loads((j / 'data-v2/manifest.json').read_text())
    result = dict(scope='Read-only audit. No recovery action labels are inferred from nearest teacher states. State mismatch counts apply only to move holding declarations, not all protocol validity.', training={}, rollouts=[], latest_offline=[])
    recovery = []
    counts = Counter()
    for e in manifest['episodes']:
        if e['split'] != 'train':
            continue
        for i, row in enumerate(e['records']):
            obs = row['observation']
            states = [obs['contact']['states'][f'arm_{k}'] for k in range(3)]
            previous = obs.get('previous_result') or {}
            if previous.get('accepted') is False:
                entry = dict(episode=e['id'], event=i, positive=row['positive_label'], states=states, reason=previous.get('reason'), kind=row['label']['kind'])
                recovery.append(entry)
                counts['after_refusal_observations'] += 1
                counts['after_refusal_positive_labels'] += int(row['positive_label'])
                counts['all_FREE_after_refusal_positive_labels'] += int(row['positive_label'] and all(s == 'FREE' for s in states))
    result['training'] = dict(counts=dict(counts), after_refusal=recovery)
    for run in json.loads((j / 'followup-results-v2.json').read_text())['rollouts']:
        root = j / run['name']
        records = []
        for f in sorted((root / 'decisions').glob('decision-*-request.json')):
            index = int(f.name.split('-')[1])
            metadata = json.loads(f.read_text())['observation']
            prediction = json.loads((root / f'prediction-{index:06d}.json').read_text())['prediction']
            states = [metadata['contact']['states'][f'arm_{k}'] for k in range(3)]
            expected = [s == 'HELD' for s in states]
            with np.load(root / 'decisions' / f'decision-{index:06d}.npz', allow_pickle=False) as npz:
                obs = dict(metadata, images={k: npz[k] for k in CAMERAS}, state=npz['state'], control_target=npz['control_target'], ee=npz['ee'])
                encoded = encode_observation(obs, include_time=True)
            digest = hashlib.sha256()
            for key in sorted(encoded):
                digest.update(key.encode()); digest.update(encoded[key].tobytes())
            records.append(dict(index=index, observation_step=metadata['sim_step'], kind=prediction['kind'], states=states, raw_members=prediction['members'], move_holding_mismatch=prediction['kind'] < 2 and prediction['members'] != expected, previous_accepted=(metadata.get('previous_result') or {}).get('accepted'), encoded_observation_sha256=digest.hexdigest()))
        mismatch = [r['index'] for r in records if r['move_holding_mismatch']]
        identical_histories = []
        for i in range(3, len(records)):
            before = [r['encoded_observation_sha256'] for r in records[i-3:i]]
            current = [r['encoded_observation_sha256'] for r in records[i-2:i+1]]
            if before == current:
                identical_histories.append([records[i-1]['index'], records[i]['index']])
        result['rollouts'].append(dict(name=run['name'], observed_holding=run['observed_holding'], move_holding_mismatch_indices=mismatch, identical_adjacent_three_frame_histories=identical_histories, records=records))
    for seed in (0, 20261114, 20261115, 20261116):
        report = json.loads((j / f'evidence/followup-continuous-only-v2-{seed}-offline.json').read_text())
        rows = report['rows']
        # EE targets have position/quaternion components, not joint radians.
        errors = [r['arm_target_max_abs_error'] for r in rows if r['true_kind'] == 0 and 'arm_target_max_abs_error' in r]
        result['latest_offline'].append(dict(seed=seed, moves=sum(r['true_kind'] < 2 for r in rows), qpos_error_samples=len(errors), pose_copy_error_indices=[r['event'] for r in rows if r.get('copy_pose_correct') is False], median_request_max_joint_error_rad=float(np.median(errors)), maximum_request_joint_error_rad=max(errors)))
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with a.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(dict(training_counts=result['training']['counts'], rollouts=[{k:v for k,v in r.items() if k != 'records'} for r in result['rollouts']], latest_offline=result['latest_offline']), indent=2))


if __name__ == '__main__':
    main()
