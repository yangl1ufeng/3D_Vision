"""Paired IK-initialization / neighbor-obstacle screening diagnostic.

Does not regenerate candidates, alter production planning, or execute grasps.
Random configurations initialize the private IK query only. Every accepted path
must still start at the original physical home configuration.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pybullet as p

from .graspgen_bridge import T_G_TCP, quaternion, validate_candidate_source, verify_mapping
from .planning import PlanningError, plan_rrt, validate_path
from .reconstructed_animation import RecordedDemo, add_measured_bodies
from .scene_spec import load_scene, digest

PROJECT = Path(__file__).resolve().parents[1]


def seed_bank(start, limits, count, seed):
    rng = np.random.default_rng(seed)
    low = np.maximum(limits[:, 0], -np.pi)
    high = np.minimum(limits[:, 1], np.pi)
    bank = [np.asarray(start).copy()]
    for index in range(count-1):
        q = (np.clip(start+rng.normal(0, .75, 6), low, high)
             if index < (count-1)//2 else rng.uniform(low, high))
        bank.append(q)
    return bank


def solve_from_seed(scene, position, orientation, numerical_seed, actual_previous):
    q = scene.ik(position, orientation, numerical_seed)
    # Changing the numerical initializer must not relax the original continuity
    # criterion with respect to the actual previous robot configuration.
    if np.max(np.abs(q-actual_previous)) > np.pi:
        raise PlanningError('ik_branch_discontinuity')
    return q


def trial(scene, pose, start, numerical_seed):
    began = time.perf_counter()
    rotation = quaternion(pose[:3, :3])
    goal = pose[:3, 3]
    pre = goal-.12*pose[:3, 2]
    result = {'status':'rejected', 'pregrasp_ik_passed':False,
              'approach_ik_passed':False, 'stage':'pregrasp_ik'}
    try:
        scene.configure('pregrasp')
        q = solve_from_seed(scene, pre.tolist(), rotation, numerical_seed, start)
        result.update(pregrasp_ik_passed=True, pregrasp_q_rad=q.tolist(), stage='pregrasp_collision')
        if scene.collision(q):
            raise PlanningError(f'pregrasp_collision: {scene.last_reason}')
        previous = q
        approach = [q]
        for index, t in enumerate(np.linspace(0,1,25)[1:], 1):
            result.update(stage='approach_ik', approach_step=index)
            q = scene.ik((pre*(1-t)+goal*t).tolist(), rotation, previous)
            result['stage'] = 'approach_collision'
            if not scene.edge(previous, q, .005):
                raise PlanningError(f'approach_collision: {scene.last_reason}')
            approach.append(q)
            previous = q
        result.update(approach_ik_passed=True, stage='home_to_pregrasp_plan')
        path, info = plan_rrt(scene, start, approach[0], seed=7, timeout=3)
        validate_path(scene, path, .005)
        result.update(status='validated', stage='validated', planner=info,
                      pregrasp_path_rad=[q.tolist() for q in path],
                      approach_path_rad=[q.tolist() for q in approach])
    except PlanningError as exc:
        result['reason'] = str(exc)
    result['seconds'] = time.perf_counter()-began
    return result


def check_path_with_neighbors(scene, result):
    scene.configure('pregrasp')
    try:
        for key in ('pregrasp_path_rad', 'approach_path_rad'):
            validate_path(scene, [np.asarray(q) for q in result[key]], .005)
        return {'passed':True}
    except PlanningError as exc:
        return {'passed':False, 'reason':str(exc), 'collision':scene.last_reason}


def run(baseline, output, starts=33, random_seed=20261118):
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    if starts < 2:
        raise ValueError('Use at least two initializations')
    candidates = baseline/'candidates/candidates.npz'
    original = json.loads((baseline/'planning/screening.json').read_text(encoding='utf-8'))
    spec = load_scene(baseline/'input/scene_snapshot.json')
    validate_candidate_source(candidates, spec)
    protected = {str(path):digest(path) for path in baseline.rglob('*') if path.is_file()}
    output.mkdir(parents=True, exist_ok=False)
    data = np.load(candidates, allow_pickle=False)
    prior = {r['candidate_id']:r for r in original['records']}
    failures = [cid for cid,record in prior.items() if record.get('reason','').startswith(('ik_unreachable','ik_branch_discontinuity'))]
    demo = RecordedDemo(output)
    try:
        add_measured_bodies(demo, spec.geometry, 'proxy', spec)
        demo.adapter.reset_fingers(0)
        mapping = verify_mapping(demo.adapter)
        scene = demo.scene
        start = np.array([p.getJointState(demo.robot,j)[0] for j in demo.arm])
        seeds = seed_bank(start, scene.limits, starts, random_seed)
        environment = list(scene.environment)
        isolated = [(name,body) for name,body in environment if name in ('table','pedestal')]
        excluded = [name for name,_ in environment if name not in ('table','pedestal')]
        source_names = ['simulation/ve_ik_diagnostic.py','simulation/planning.py','simulation/graspgen_bridge.py',
                        'simulation/reconstructed_animation.py','simulation/scene_spec.py','simulation/ur5_robotiq.py']
        protocol = {'source_baseline':str(baseline), 'source_candidate_sha256':digest(candidates),
            'source_screening_sha256':digest(baseline/'planning/screening.json'),
            'scene_fingerprint':spec.fingerprint, 'target':spec.target, 'original_ik_rejected_ids':failures,
            'source_sha256':{name:digest(PROJECT/name) for name in source_names},
            'candidate_poses_and_scores_changed':False, 'grasp_execution':False,
            'ik_position_tolerance_m':.002, 'ik_angle_tolerance_deg':2, 'ik_iterations':200,
            'ik_branch_jump_limit_rad':math.pi, 'collision_margin_m':.004,
            'validation_joint_step_rad':.005, 'approach_waypoints':25, 'approach_distance_m':.12,
            'planner_seed':7, 'planner_timeout_seconds_per_branch':3, 'planner_max_iterations':2000,
            'seed_bank_rng_seed':random_seed, 'numerical_initializations_rad':[q.tolist() for q in seeds],
            'actual_robot_start_rad':start.tolist(), 'excluded_neighbors_in_control':excluded,
            'retained_collisions_in_control':['self','table','pedestal',spec.target],
            'method':'Change pregrasp IK initialization only; approach IK still follows each previous solution. Preserve continuity against real home. Every path starts at original home.',
            'budget_note':'Multi-start increases total solve/search budget; all per-solve tolerances and per-path budgets stay unchanged. Stop each candidate at its first validated branch.',
            'obstacle_control':'Remove only non-target object bodies from private collision query list; robot, target, table, pedestal and candidate geometry unchanged.',
            'mapping':mapping}
        (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        conditions = [('single_full',1,environment), ('single_without_neighbors',1,isolated),
                      ('multi_full',starts,environment), ('multi_without_neighbors',starts,isolated)]
        results = {}
        for label,count,environment_subset in conditions:
            scene.environment = environment_subset
            records=[]
            began=time.perf_counter()
            for index in np.argsort(-data['scores']):
                cid=int(index)
                pose=data['poses_world_m'][index].astype(float) @ T_G_TCP
                record={'candidate_id':cid, 'score':float(data['scores'][index]),
                        'original_reason':prior[cid].get('reason'), 'trials':[], 'status':'rejected'}
                for seed_index,numerical_seed in enumerate(seeds[:count]):
                    detail=trial(scene,pose,start,numerical_seed)
                    detail['seed_index']=seed_index
                    record['trials'].append(detail)
                    if detail['status']=='validated':
                        record.update(status='validated', selected_seed_index=seed_index)
                        if label.endswith('without_neighbors'):
                            scene.environment=environment
                            record['same_path_checked_with_neighbors']=check_path_with_neighbors(scene,detail)
                            scene.environment=environment_subset
                        break
                records.append(record)
                print(f'{label}: candidate {cid}: {record["status"]} ({len(record["trials"])} seeds)',flush=True)
            result={'condition':label, 'records':records, 'elapsed_seconds':time.perf_counter()-began,
                    'validated_ids':[r['candidate_id'] for r in records if r['status']=='validated'],
                    'original_49_validated_ids':[r['candidate_id'] for r in records if r['status']=='validated' and r['candidate_id'] in failures],
                    'original_49_pregrasp_ik_recovered_ids':[r['candidate_id'] for r in records if r['candidate_id'] in failures and any(t['pregrasp_ik_passed'] for t in r['trials'])],
                    'trial_failure_counts':dict(Counter(t['reason'].split(':')[0] for r in records for t in r['trials'] if t['status']!='validated'))}
            results[label]=result
            (output/f'{label}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            if label=='single_full':
                mismatches=[r['candidate_id'] for r in records if r['status']!=prior[r['candidate_id']]['status'] or r['trials'][0].get('reason')!=prior[r['candidate_id']].get('reason')]
                if mismatches:
                    raise RuntimeError(f'Original baseline replay mismatch: {mismatches}')
        unchanged=all(Path(path).is_file() and digest(Path(path))==value for path,value in protected.items())
        if not unchanged:
            raise RuntimeError('Baseline source files changed during experiment')
        summary={'baseline_replay_identical':True,'baseline_files_unchanged':True,
                 'original_ik_rejected_count':len(failures),'candidate_count':len(prior),
                 'grasp_executed':False,'conditions':{key:{k:v for k,v in value.items() if k!='records'} for key,value in results.items()}}
        (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        write_report(output,summary,results,protocol)
        print(json.dumps(summary,indent=2),flush=True)
        return summary
    finally:
        demo.scene.close()
        p.disconnect(demo.client)


def write_report(output,summary,results,protocol):
    lines=['# VE 多初值与周围障碍物对照实验','',
           '保留原 64 个 GraspGen 候选、评分、目标几何及碰撞/精度标准；只改变求解初值数量和是否检查非目标物品。原始基线逐候选复现一致，原始结果文件哈希未改变。', '',
           '| 条件 | 通过完整筛选 / 64 | 原 49 个姿态求解拒绝中通过完整筛选 | 原 49 个中至少找到抓取前位置逆解 |',
           '|---|---:|---:|---:|']
    labels={'single_full':'单初值＋原场景','single_without_neighbors':'单初值＋移除周围物品',
            'multi_full':'多初值＋原场景','multi_without_neighbors':'多初值＋移除周围物品'}
    for key,value in summary['conditions'].items():
        lines.append(f"| {labels[key]} | {len(value['validated_ids'])} | {len(value['original_49_validated_ids'])} | {len(value['original_49_pregrasp_ik_recovered_ids'])} |")
    lines += ['', '**通过完整筛选仅表示通过原有抓取前路径及接近路径检查，没有执行夹紧、抬升、搬运或放置。找到某个位置的逆解，不代表整个路径通过。**','',
        f"每候选最多 {len(protocol['numerical_initializations_rad'])} 个预抓取求解初值，第一个就是原始机械臂姿态；其余使用固定随机种子生成。初值只用于隔离的几何查询，不改变机械臂真正的出发位置。所有通过的路径均从原始姿态出发。接近过程仍以上一步解为初值。", '',
        '保持：位置误差 2 毫米、角度误差 2 度、关节跳变上限 π、碰撞间距 4 毫米、路径检查步长 0.005 弧度、12 厘米接近距离、25 个接近节点；每次求解迭代上限和每条规划路径预算不变。多初值增加总计算预算。', '',
        f"障碍物对照仅排除 {', '.join(protocol['excluded_neighbors_in_control'])}，始终保留桌面、底座、VE 和机械臂自身碰撞。控制组已通过的同一条路径还会放回原场景复查，详见各记录的 same_path_checked_with_neighbors 字段。", '',
        '## 通过候选编号','']
    for key,value in summary['conditions'].items():
        lines += [f"- {labels[key]}：全部通过 {value['validated_ids']}；原 49 个中恢复 {value['original_49_validated_ids']}。"]
    lines += ['', '## 判读限制','',
        '失败只说明本次有限初值、既定几何和规划预算下没有通过方案，不能证明绝对不可达。对照组排除物品不等于真实桌面可安全执行；该组结果不能作为真实场景的抓取成功率。', '',
        'protocol.json 保存初值、全部阈值、代码与输入哈希；四个条件 JSON 保存所有尝试、拒绝阶段及通过路径；summary.json 保存汇总。基线运行器和生产规划器未修改。','']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--starts',type=int,default=33)
    args=parser.parse_args()
    output=args.output or PROJECT/'runs/ve_ik_diagnostic'/datetime.now().strftime('%Y%m%d_%H%M%S')
    run(args.baseline,output,args.starts)
