"""Verify continuous sequence replay, including per-step inference sources."""
import argparse
import json
from pathlib import Path
import numpy as np
import pybullet as p

from .scene_spec import load_scene, digest, object_rotation, object_height
from .sequential_recovery import load_step_candidate

PROJECT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit(directory):
    directory=Path(directory).resolve()
    summary=read(directory/'summary.json')
    config=read(directory/'config.json')
    protocol=read(directory/'protocol.json')
    spec=load_scene(PROJECT/config['scene'])
    names=set(spec.geometry['objects'])
    assert summary['status']=='success' and len(summary['steps'])==len(config['steps'])
    assert summary['continuous_physics_client'] and not summary['objects_removed']
    assert summary['baseline_candidates_unchanged']
    for path,expected in protocol['protected_input_sha256'].items():
        assert digest(path)==expected, f'Input changed: {path}'
    previous=None;ids=None;records=[]
    for index,(setting,entry) in enumerate(zip(config['steps'],summary['steps']),1):
        name=setting['target']
        result=read(directory/f'{index:02d}_{name}/result.json')
        candidate=load_step_candidate(spec,setting,config['baseline'])
        assert result['target']==entry['target']==name
        assert result['candidate_id']==entry['candidate_id']==setting['candidate_id']
        assert result['source_candidate_path']==candidate['source_candidate_path']
        assert result['source_candidate_sha256']==candidate['source_candidate_sha256']
        np.testing.assert_array_equal(result['tcp_pose_robot_m'],candidate['tcp_pose_robot_m'])
        assert result['drop_xy_robot_m']==setting['drop_xy_robot_m']
        before,after=result['physical_poses_before'],result['physical_poses_after']
        assert set(before)==set(after)==set(result['physical_body_ids'])==names
        assert set(result['collision_environment_names'])==(names-{name})|{'table','pedestal'}
        if previous is None:
            for other,item in spec.geometry['objects'].items():
                np.testing.assert_allclose(before[other][0],np.asarray(item['center_table_m'])+spec.offset,atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.asarray(p.getMatrixFromQuaternion(before[other][1])).reshape(3,3),object_rotation(item),atol=1e-12,rtol=0)
        else:
            assert before==previous and ids==result['physical_body_ids'], 'Discontinuous execution state'
        for other in names-{name}:
            assert before[other]==after[other], f'Inactive object moved: {other}'
        assert result['same_persistent_simulation'] and result['contact_driven']
        assert not result['object_attachment'] and not result['candidate_pose_modified']
        assert result['task_success'] and entry['task_success'] and result['grasp_success']
        assert result['hold_min_lift_m']>=.10 and result['hold_both_fingers_contact_fraction']>=.95
        assert result['execution_collision'] is None and not result['robot_table_collision']
        assert result['return_home']['final_max_joint_error_rad']<=.01
        xy_error=float(np.linalg.norm(np.asarray(result['final_target_position_m'][:2])-setting['drop_xy_robot_m']))
        assert xy_error<.05
        assert abs(result['final_target_position_m'][2]-spec.table_top-object_height(spec.geometry['objects'][name])/2)<.01
        assert result['final_target_speed_m_s']<.01 and result['final_target_angular_speed_rad_s']<.1
        assert all(r['status']=='executed' and r['execution_started'] for r in result['planning_records'])
        previous=after;ids=result['physical_body_ids']
        records.append({'target':name,'candidate_id':candidate['candidate_id'],
                        'candidate_source':candidate['source_candidate_path'],
                        'hold_min_lift_m':result['hold_min_lift_m'],
                        'dual_contact_fraction':result['hold_both_fingers_contact_fraction'],
                        'placement_xy_error_m':xy_error})
    assert previous==summary['final_physical_poses']
    report={'passed':True,'task_complete':True,'objects':sorted(names),'executions':records,
            'continuous_execution_from_original_layout':True,'all_candidates_preserved':True,
            'recorded_code_matches_current':{n:digest(PROJECT/n)==h for n,h in protocol['source_sha256'].items()},
            'scope':'Fixed sequence replay with verified source candidates and continuous contact-driven simulation. Does not establish a completed automatic 200-candidate search or real-world success.'}
    (directory/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(audit(parser.parse_args().directory),indent=2))
