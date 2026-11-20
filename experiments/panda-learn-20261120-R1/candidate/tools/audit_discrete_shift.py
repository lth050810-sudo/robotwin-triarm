"""Read-only final rollout diagnostic; counterfactual inputs never execute."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--rollout', type=Path)
    parser.add_argument('--event', type=int, default=13)
    args = parser.parse_args()
    j = args.job
    sys.path[:0] = [str(j / 'src'), str(j / 'upstream')]
    from policy.robofactory_dp_panda.train import load_checkpoint
    from policy.robofactory_dp_panda.observation import encode_observation, CAMERAS
    torch.set_num_threads(4)
    checkpoint = args.checkpoint or j / 'followup-continuous-only-v2/model-10000.pt'
    model, _ = load_checkpoint(checkpoint, 'cuda:0')
    episode = next(e for e in json.loads((args.manifest or j / 'data-v2/manifest.json').read_text())['episodes'] if e['id'] == 'teacher-v3-0')
    rollout = (args.rollout or j / 'model-followup-continuous-only-v2-sample42') / 'decisions'
    if args.event < 2:
        raise ValueError('Diagnostic requires three real history observations')
    sources = []

    def load(kind, index):
        if kind == 'teacher':
            record = episode['records'][index]
            metadata, path = record['observation'], Path(record['observation_file'])
        else:
            path = rollout / f'decision-{index:06d}.npz'
            metadata = json.loads((rollout / f'decision-{index:06d}-request.json').read_text())['observation']
        with np.load(path, allow_pickle=False) as f:
            obs = dict(metadata, images={k: f[k] for k in CAMERAS}, state=f['state'], control_target=f['control_target'], ee=f['ee'])
            encoded = encode_observation(obs, include_time=True, rotation_representation=model.config.get('rotation_representation','quaternion'))
            state = f['state'].copy()
        sources.append(dict(kind=kind, index=index, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return encoded, state

    def history(kind, end):
        rows = [load(kind, i)[0] for i in range(end - 2, end + 1)]
        return {k: torch.tensor(np.stack([r[k] for r in rows]), device='cuda:0').unsqueeze(0) for k in rows[0]}

    current = history('rollout', args.event)
    current_state = load('rollout', args.event)[1].reshape(3, 8)[:, :7]
    distances = []
    for i in range(16):
        state = load('teacher', i)[1].reshape(3, 8)[:, :7]
        distances.append(dict(teacher_event=i, max_joint_error_rad=float(np.abs(state - current_state).max()), per_arm_max_rad=np.abs(state - current_state).max(1).tolist()))
    nearest = min(distances, key=lambda row: row['max_joint_error_rad'])['teacher_event']
    teacher = history('teacher', max(2, nearest))
    time_swap = {k: v.clone() for k, v in current.items()}
    time_swap['low'][..., -1] = teacher['low'][..., -1]
    variants = {
        'rollout_full': current,
        'teacher_nearest_full': teacher,
        'rollout_with_teacher_rgb': dict(teacher, low=current['low']),
        'rollout_with_teacher_low': dict(current, low=teacher['low']),
        'rollout_with_teacher_time_only': time_swap,
        'teacher_preclose_full': history('teacher', 15),
    }
    rows = []
    with torch.no_grad():
        for name, obs in variants.items():
            heads = model.heads(model.features(obs))
            kind = int(heads[0][0, 2].argmax())
            rows.append(dict(variant=name, kind=kind, kind_probabilities=heads[0][0, 2].softmax(-1).cpu().tolist(), members=model.decode_members(heads[1][0, 2], kind).cpu().tolist(), member_subset_probabilities=heads[1][0, 2].softmax(-1).cpu().tolist(), copy_pose_probabilities=heads[4][0, 2].sigmoid().cpu().tolist()))
    result = dict(scope='Read-only training/rollout input sensitivity, not a causal root-cause proof. Mixed histories are diagnostic counterfactuals, not physical states or executable inputs. Nearest training state is not an oracle action label.', checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), rollout_event=args.event, nearest_teacher_event=nearest, distances=distances, sources=sources, variants=rows)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(dict(nearest=distances[nearest], variants=rows), indent=2))


if __name__ == '__main__':
    main()
