"""Replay recorded lift-start collision queries without executing robot motion."""
import argparse
import json
from pathlib import Path

import numpy as np
import pybullet as p

from .reconstructed_animation import RecordedDemo
from .scene_spec import digest, load_scene


def audit(directory):
    directory = Path(directory).resolve()
    demo = RecordedDemo(directory)
    records = []
    try:
        for path in sorted(directory.glob('round_*/preview_*/preview_result.json')):
            result = json.loads(path.read_text(encoding='utf-8'))
            if result.get('failure_stage') != 'lift':
                continue
            record = next(r for r in result['planning_records'] if r['stage'] == 'lift')
            spec = load_scene(path.parent/'simulation/scene_snapshot.json')
            scene = demo.scene
            scene.use_reconstructed_scene(spec.geometry, result['target'], spec.offset, spec)
            # Restore only the private collision client, not an execution world.
            for index, position in enumerate(record['start_joint_positions']):
                scene.b.resetJointState(scene.robot, index, position)
            for name, body in scene.environment:
                if name in result['physical_poses_before']:
                    scene.b.resetBasePositionAndOrientation(body, *result['physical_poses_before'][name])
            scene.b.resetBasePositionAndOrientation(scene.target, *record['target_pose_at_plan_start'])
            scene.attached = True
            scene.attachment = record['attachment_tcp']
            scene.allow_pads = record['allow_pad_contact']
            scene.allow_support = record['allow_table_support']
            start = np.asarray(record['start_joint_positions'])[scene.arm]
            collision = scene.collision(start)
            actual_pose = scene.b.getBasePositionAndOrientation(scene.target)
            np.testing.assert_allclose(actual_pose[0], record['target_pose_at_plan_start'][0], atol=1e-6, rtol=0)
            full = list(scene.environment)
            independent = {}
            try:
                for name, body in full:
                    scene.environment = [(name, body)]
                    hit = scene.collision(start)
                    if hit:
                        independent[name] = hit
            finally:
                scene.environment = full
            records.append({'result': str(path), 'result_sha256': digest(path),
                            'target': result['target'], 'candidate_id': result['candidate_id'],
                            'lift_start_collision': collision,
                            'independent_environment_checks': independent,
                            'recorded_path_collision': record.get('collision')})
    finally:
        demo.scene.close()
        p.disconnect(demo.client)
    report = {'grasp_executed': False, 'planning_margin_m': .004,
              'records': records, 'failed_lift_count': len(records),
              'invalid_start_count': sum(r['lift_start_collision'] is not None for r in records),
              'scope': 'Recorded closed-gripper states in private collision queries. An invalid start cannot be repaired solely by changing the subsequent lift path under the same clearance. This does not prove other grasps impossible.'}
    (directory/'lift_start_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    result = audit(parser.parse_args().directory)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
