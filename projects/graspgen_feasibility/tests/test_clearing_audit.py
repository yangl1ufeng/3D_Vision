"""Recorded partial success must never be reported as goal completion."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from simulation.audit_automatic_clearing import audit
from simulation.graspgen_bridge import T_G_TCP
from simulation.scene_spec import digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ClearingAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        manifest = {'root': str(self.root/'sources'), 'objects': {}}
        for name in ('clearer', 'goal'):
            path = self.root/'sources'/name/'candidates/candidates.npz'
            path.parent.mkdir(parents=True)
            np.savez(path, poses_world_m=np.eye(4)[None], scores=[.8])
            manifest['objects'][name] = {'sha256': digest(path)}
        write(self.root/'candidate_manifest.json', manifest)
        before = {n: [[.5, 0, .05], [0, 0, 0, 1]] for n in manifest['objects']}
        after = {**before, 'clearer': [[.2, .2, .05], [0, 0, 0, 1]]}
        preview = self.root/'round_01/preview_001/preview_result.json'
        write(preview, {'task_success': True})
        write(self.root/'round_01/decision.json', {
            'selected': {'setting': {'target': 'clearer', 'drop_xy_robot_m': [.2, .2]}, 'candidate_id': 0},
            'attempts': [{'target': 'clearer', 'candidate_id': 0, 'drop_xy_robot_m': [.2, .2],
                          'task_success': True, 'result': str(preview)}]})
        write(self.root/'execution_01_clearer/result.json', {
            'target': 'clearer', 'candidate_id': 0, 'drop_xy_robot_m': [.2, .2],
            'source_candidate_sha256': manifest['objects']['clearer']['sha256'],
            'tcp_pose_robot_m': T_G_TCP.tolist(),
            'physical_poses_before': before, 'physical_poses_after': after,
            'physical_body_ids': {'clearer': 1, 'goal': 2},
            'collision_environment_names': ['goal', 'table', 'pedestal'],
            'object_attachment': False, 'candidate_pose_modified': False,
            'task_success': True, 'grasp_success': True, 'hold_min_lift_m': .14,
            'hold_both_fingers_contact_fraction': 1., 'execution_collision': None,
            'robot_table_collision': False, 'return_home': {'final_max_joint_error_rad': 0},
            'final_target_position_m': [.2, .2, .05]})
        self.summary = {'status': 'needs_review', 'goal_targets': ['goal'],
                        'completed_objects': ['clearer'], 'remaining_goals': ['goal'],
                        'steps': [{'target': 'clearer', 'candidate_id': 0}],
                        'decisions': [str(self.root/'round_01/decision.json')],
                        'final_state': {'poses': after, 'joints': []},
                        'all_original_bodies_retained': True, 'source_candidates_unchanged': True}
        self.save_summary()

    def save_summary(self):
        write(self.root/'summary.json', self.summary)

    def test_partial_run_preserves_failure_status(self):
        report = audit(self.root)
        self.assertTrue(report['passed'])
        self.assertFalse(report['task_complete'])
        self.assertEqual(report['remaining_goals'], ['goal'])

    def test_success_requires_actual_goal_execution(self):
        self.summary.update(status='success', completed_objects=['clearer', 'goal'], remaining_goals=[])
        self.save_summary()
        with self.assertRaises(AssertionError):
            audit(self.root)

    def test_final_state_teleport_is_rejected(self):
        self.summary['final_state']['poses']['clearer'][0][0] += .1
        self.save_summary()
        with self.assertRaises(AssertionError):
            audit(self.root)

    def test_unexecuted_candidate_modification_is_rejected(self):
        path = self.root/'sources/goal/candidates/candidates.npz'
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaises(AssertionError):
            audit(self.root)

    def test_failed_preview_cannot_change_final_state(self):
        preview = self.root/'round_02/preview_001/preview_result.json'
        write(preview, {'task_success': False})
        write(preview.parent/'request.json', {'state': self.summary['final_state']})
        decision = self.root/'round_02/decision.json'
        write(decision, {'attempts': [{'task_success': False, 'result': str(preview)}]})
        self.summary['decisions'].append(str(decision))
        self.save_summary()
        self.assertTrue(audit(self.root)['passed'])
        write(preview.parent/'request.json', {'state': {'poses': {}, 'joints': []}})
        with self.assertRaises(AssertionError):
            audit(self.root)

    def test_complete_run_is_still_supported(self):
        self.summary.update(status='success', goal_targets=['clearer'], remaining_goals=[])
        self.save_summary()
        self.assertTrue(audit(self.root)['task_complete'])


if __name__ == '__main__':
    unittest.main()
