"""Recheck fixed diagnostic paths while omitting one neighbor at a time."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pybullet as p
from .graspgen_bridge import T_G_TCP, quaternion
from .reconstructed_animation import RecordedDemo, add_measured_bodies
from .scene_spec import load_scene, digest
from .ve_ik_diagnostic import check_path_with_neighbors


def audit(directory):
    directory=Path(directory).resolve()
    protocol=json.loads((directory/'protocol.json').read_text())
    baseline=Path(protocol['source_baseline'])
    candidate_file=baseline/'candidates/candidates.npz'
    assert digest(candidate_file)==protocol['source_candidate_sha256']
    spec=load_scene(baseline/'input/scene_snapshot.json')
    assert spec.fingerprint==protocol['scene_fingerprint']
    control_file=directory/'multi_without_neighbors.json'
    control=json.loads(control_file.read_text())
    candidates=np.load(candidate_file,allow_pickle=False)
    demo=RecordedDemo(directory)
    results=[]
    try:
        add_measured_bodies(demo,spec.geometry,'proxy',spec)
        demo.adapter.reset_fingers(0)
        scene=demo.scene
        full=list(scene.environment)
        neighbors=[name for name,_ in full if name not in ('table','pedestal')]
        for record in control['records']:
            if record['status']!='validated':
                continue
            selected=next(t for t in record['trials'] if t['status']=='validated')
            np.testing.assert_allclose(selected['pregrasp_path_rad'][0],protocol['actual_robot_start_rad'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(selected['pregrasp_path_rad'][-1],selected['approach_path_rad'][0],rtol=0,atol=1e-10)
            scene.configure('pregrasp')
            scene.set_q(selected['approach_path_rad'][-1])
            actual=scene.b.getLinkState(scene.robot,scene.tcp,computeForwardKinematics=True)
            expected=candidates['poses_world_m'][record['candidate_id']].astype(float) @ T_G_TCP
            position_error=float(np.linalg.norm(np.asarray(actual[4])-expected[:3,3]))
            angle_error=float(2*np.arccos(np.clip(abs(np.dot(actual[5],quaternion(expected[:3,:3]))),0,1)))
            assert position_error<=.002 and angle_error<=math.radians(2)
            conditions={}
            for label,removed in [('full',[]),('without_all_neighbors',neighbors)]+[(f'without_{name}',[name]) for name in neighbors]:
                scene.environment=[(name,body) for name,body in full if name not in removed]
                conditions[label]=check_path_with_neighbors(scene,selected)
            assert conditions['without_all_neighbors']['passed']
            results.append({'candidate_id':record['candidate_id'],'seed_index':selected['seed_index'],
                'same_path':True,'original_home_verified':True,'goal_position_error_m':position_error,
                'goal_angle_error_rad':angle_error,'conditions':conditions})
    finally:
        demo.scene.close()
        p.disconnect(demo.client)
    report={'source_paths_sha256':digest(control_file),'candidate_sha256':digest(candidate_file),
            'collision_margin_m':.004,'joint_step_rad':.005,'grasp_executed':False,'records':results,
            'scope':'Fixed-path clearance audit, without re-solving or replanning; retained table, pedestal, target and self collision in all conditions.'}
    (directory/'fixed_path_obstacle_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    by_id={r['candidate_id']:r for r in results}
    ids=list(by_id)
    lines=['','## 固定路径逐物品对照','',
           f'把控制组已通过的 {len(ids)} 条路径原样放回原场景，每次只排除一个周围物品，不重新求解或规划。已验证从原始关节姿态出发，最终位置和角度误差满足原阈值。','',
           '| 保留相同路径的检查条件 | '+ ' | '.join(f'候选 {cid}' for cid in ids)+' |',
           '|---|'+ '|'.join('---' for _ in ids)+'|']
    for key,label in [('full','原场景'),('without_all_neighbors','移除全部周围物品')]+[(f'without_{name}',f'仅移除 {name}') for name in neighbors]:
        values=['通过' if by_id[cid]['conditions'][key]['passed'] else '未通过' for cid in ids]
        lines.append(f'| {label} | '+ ' | '.join(values)+' |')
    lines+=['','这里只评价固定路径的几何间距，不能视为已成功抓起，也不能证明其他路径不存在。每次未通过时的首个冲突物体、部件和距离见 fixed_path_obstacle_audit.json。','']
    report_path=directory/'report.md'
    existing=report_path.read_text(encoding='utf-8').split('\n## 固定路径逐物品对照')[0]
    report_path.write_text(existing+'\n'.join(lines),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    audit(parser.parse_args().directory)
