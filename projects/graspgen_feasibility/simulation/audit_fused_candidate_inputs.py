"""Verify measured fusion inputs and optionally compare two candidate budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from offline_core.geometry import valid_pose_mask
from .scene_spec import digest, load_scene

PROJECT = Path(__file__).resolve().parents[1]


def audit(directory, reference=None):
    directory = Path(directory).resolve()
    config = json.loads((directory/'config.json').read_text(encoding='utf-8'))
    scene_path = PROJECT/config['scene']
    scene = load_scene(scene_path)
    manifest = json.loads((directory/'candidate_manifest.json').read_text(encoding='utf-8'))
    root = Path(manifest['root'])
    reference_root = None
    if reference:
        reference = Path(reference).resolve()
        reference_root = Path(json.loads((reference/'candidate_manifest.json').read_text())['root'])
    rows = {}
    for name in scene.geometry['objects']:
        folder = root/name
        result = json.loads((folder/'candidates/result.json').read_text())
        expected = load_scene(scene_path, target=name)
        assert result['passed'] and result['scene_fingerprint'] == expected.fingerprint
        assert result['input_sha256'] == digest(folder/'input/target_robot_points.npy')
        assert result['candidate_sha256'] == digest(folder/'candidates/candidates.npz') == manifest['objects'][name]['sha256']
        for weight, checksum in result['weight_sha256'].items():
            assert digest(PROJECT/'checkpoints'/weight) == checksum
        measured = np.load(scene_path.parent/'objects'/name/'filtered_table_points.npy')
        model = np.load(folder/'input/target_robot_points.npy')
        np.testing.assert_allclose(model, measured+scene.offset, rtol=0, atol=1e-8)
        with np.load(folder/'candidates/candidates.npz', allow_pickle=False) as values:
            np.testing.assert_array_equal(values['input_points_m'], model)
            assert values['poses_world_m'].shape == (result['candidate_count'], 4, 4)
            assert result['candidate_count'] == config['candidate_count']
            assert valid_pose_mask(values['poses_world_m']).all() and np.isfinite(values['scores']).all()
            row = {key: result[key] for key in ('point_count', 'candidate_count', 'inference_seconds', 'max_score', 'candidate_sha256')}
            if reference_root:
                previous_folder = reference_root/name
                assert load_scene(previous_folder/'input/scene_snapshot.json').fingerprint == expected.fingerprint
                with np.load(previous_folder/'candidates/candidates.npz', allow_pickle=False) as previous:
                    np.testing.assert_array_equal(previous['input_points_m'], values['input_points_m'])
                    count = len(previous['scores'])
                    row['reference_count'] = count
                    row['reference_poses_are_exact_prefix'] = np.array_equal(previous['poses_world_m'], values['poses_world_m'][:count])
                    row['reference_scores_are_exact_prefix'] = np.array_equal(previous['scores'], values['scores'][:count])
                    if len(values['scores']) >= count:
                        row['reference_prefix_max_matrix_element_difference'] = float(np.max(np.abs(previous['poses_world_m']-values['poses_world_m'][:count])))
                        row['reference_prefix_max_score_difference'] = float(np.max(np.abs(previous['scores']-values['scores'][:count])))
                    matches = [np.flatnonzero(np.all(values['poses_world_m'] == pose, axis=(1, 2))
                                             & (values['scores'] == score)).tolist()
                               for pose, score in zip(previous['poses_world_m'], previous['scores'])]
                    row['reference_exact_pose_and_score_matches'] = sum(bool(ids) for ids in matches)
                    row['reference_to_current_candidate_ids'] = matches
        rows[name] = row
    report = {'passed': True, 'objects': rows, 'total_candidates': sum(r['candidate_count'] for r in rows.values()),
              'model_input_is_measured_fusion_plus_translation': True, 'proxy_crop_applied': False,
              'reference_run': str(reference) if reference else None,
              'scope': 'Source and pose validity audit; candidate scores do not establish physical success.'}
    (directory/'candidate_input_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.reference), indent=2))
