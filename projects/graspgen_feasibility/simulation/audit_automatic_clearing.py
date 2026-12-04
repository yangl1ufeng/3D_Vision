"""Audit recorded executions against source candidates and preview decisions."""
import argparse
import json
from pathlib import Path
import numpy as np

from .graspgen_bridge import T_G_TCP
from .scene_spec import digest

PROJECT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit_lookahead(decision,goals,completed,root_poses):
    """Verify disposable branch continuity, not just successful action counts."""
    report=read(decision['lookahead'])
    attempts=report['attempts']
    assert attempts==decision['attempts']
    assert len(attempts)<=report['budget_previews']
    branches={}
    for attempt in attempts:
        result_path=Path(attempt['result'])
        result=read(result_path)
        request=read(result_path.parent/'request.json')
        prefix=tuple((r['target'],r['candidate_id'],tuple(r['drop_xy_robot_m'])) for r in attempt['parent'])
        if prefix:
            assert prefix in branches, 'Lookahead branch has no successful parent'
            assert request['state']==branches[prefix], 'Lookahead branch state discontinuity'
        else:
            assert request['state']['poses']==root_poses, 'Preview root differs from execution world'
        assert bool(result['task_success'])==attempt['task_success']
        assert request['setting']=={'target':attempt['target'],'drop_xy_robot_m':attempt['drop_xy_robot_m']}
        assert request['candidate']['candidate_id']==attempt['candidate_id']
        if result['task_success']:
            assert result['disposable_preview_only']
            assert result['physical_poses_after']==result['final_state']['poses']
            key=prefix+((attempt['target'],attempt['candidate_id'],tuple(attempt['drop_xy_robot_m'])),)
            branches[key]=result['final_state']
    selected=report['selected_plan']
    if selected is None:
        assert 'selected' not in decision
        assert not report['complete_plans']
        return
    assert selected in report['complete_plans']
    plan=selected['plan']
    assert plan and set(goals)<=set(completed)|{r['setting']['target'] for r in plan}
    key=tuple((r['setting']['target'],r['candidate']['candidate_id'],tuple(r['setting']['drop_xy_robot_m'])) for r in plan)
    assert key in branches, 'Selected full plan lacks chained successful previews'
    first=plan[0]
    assert decision['selected']['setting']==first['setting']
    assert decision['selected']['candidate_id']==first['candidate']['candidate_id']


def audit(directory):
    directory=Path(directory).resolve()
    summary=read(directory/'summary.json')
    manifest=read(directory/'candidate_manifest.json')
    protocol_path=directory/'protocol.json'
    code_matches={}
    if protocol_path.exists():
        for name,expected in read(protocol_path)['source_sha256'].items():
            # Historical evidence remains auditable after later code changes;
            # explicitly distinguish record integrity from exact code replay.
            code_matches[name]=(PROJECT/name).is_file() and digest(PROJECT/name)==expected
    source=Path(manifest['root'])
    names=set(manifest['objects'])
    for name in names:
        assert digest(source/name/'candidates/candidates.npz')==manifest['objects'][name]['sha256'], f'Candidate source changed: {name}'
    previous=None
    body_ids=None
    records=[]
    for index,entry in enumerate(summary['steps'],1):
        name=entry['target']
        result=read(directory/f'execution_{index:02d}_{name}/result.json')
        decision=read(directory/f'round_{index:02d}/decision.json')
        selected=decision['selected']
        if decision.get('lookahead'):
            audit_lookahead(decision,summary['goal_targets'],[r['target'] for r in records],result['physical_poses_before'])
        assert selected['setting']['target']==name
        assert selected['candidate_id']==result['candidate_id']==entry['candidate_id']
        assert selected['setting']['drop_xy_robot_m']==result['drop_xy_robot_m']
        successful=[r for r in decision['attempts'] if r['task_success'] and r['target']==name
                    and r['candidate_id']==result['candidate_id'] and r['drop_xy_robot_m']==result['drop_xy_robot_m']]
        assert successful, 'No successful preview authorized execution'
        assert read(successful[-1]['result'])['task_success']
        candidate_file=source/name/'candidates/candidates.npz'
        assert digest(candidate_file)==manifest['objects'][name]['sha256']==result['source_candidate_sha256']
        with np.load(candidate_file,allow_pickle=False) as values:
            np.testing.assert_array_equal(result['tcp_pose_robot_m'],values['poses_world_m'][result['candidate_id']].astype(float)@T_G_TCP)
        before,after=result['physical_poses_before'],result['physical_poses_after']
        assert set(before)==set(after)==set(result['physical_body_ids'])==names
        assert set(result['collision_environment_names'])==names-{name}|{'table','pedestal'}
        if body_ids is not None:
            assert body_ids==result['physical_body_ids']
            assert previous==before, 'Execution state discontinuity'
        body_ids=result['physical_body_ids']
        for other in names-{name}:
            assert before[other]==after[other], f'Inactive object moved: {other}'
        assert not result['object_attachment'] and not result['candidate_pose_modified']
        assert result['task_success'] and result['grasp_success']
        assert result['hold_min_lift_m']>=.10 and result['hold_both_fingers_contact_fraction']>=.95
        assert result['execution_collision'] is None and not result['robot_table_collision']
        assert result['return_home']['final_max_joint_error_rad']<=.01
        previous=after
        records.append({'target':name,'candidate_id':result['candidate_id'],
                        'hold_min_lift_m':result['hold_min_lift_m'],
                        'dual_contact_fraction':result['hold_both_fingers_contact_fraction'],
                        'placement_xy_error_m':float(np.linalg.norm(np.asarray(result['final_target_position_m'][:2])-result['drop_xy_robot_m'])),
                        'preview_attempts_in_round':len(decision['attempts'])})
    # A bounded search may stop after valid clearing executions. Audit those
    # records without turning a partially completed task into a success.
    assert summary['status'] in ('success','needs_review'), 'Unsupported or unfinished run status'
    completed={r['target'] for r in records}
    assert completed==set(summary['completed_objects']), 'Completed objects disagree with executions'
    remaining=set(summary['goal_targets'])-completed
    assert remaining==set(summary['remaining_goals']), 'Remaining goals disagree with executions'
    task_complete=not remaining
    assert (summary['status']=='success')==task_complete, 'Task status disagrees with completed goals'
    if previous is not None:
        assert previous==summary['final_state']['poses'], 'Final state differs from last actual execution'
    if not task_complete and len(summary['decisions'])>len(records):
        terminal=read(summary['decisions'][-1])
        if terminal.get('lookahead'):
            audit_lookahead(terminal,summary['goal_targets'],completed,summary['final_state']['poses'])
        else:
            assert 'selected' not in terminal and not any(r['task_success'] for r in terminal['attempts'])
            for attempt in terminal['attempts']:
                result_path=Path(attempt['result'])
                assert not read(result_path)['task_success']
                assert read(result_path.parent/'request.json')['state']==summary['final_state'], 'Failed preview changed execution state'
    assert summary['all_original_bodies_retained'] and summary['source_candidates_unchanged']
    report={'passed':True,'task_complete':task_complete,'run_status':summary['status'],
            'remaining_goals':sorted(remaining),'objects':sorted(names),'executions':records,
            'recorded_code_matches_current':code_matches,
            'all_source_candidates_preserved':True,'continuous_execution_poses_verified':True,
            'all_neighbors_remain_in_collision_queries':True,
            'scope':'Passed means recorded successful executions are consistent; task_complete separately reports goal completion. Does not claim real hardware performance or continuous collision detection.'}
    (directory/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(audit(parser.parse_args().directory),indent=2))
