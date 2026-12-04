"""Bounded, evidence-driven rearrangement using unchanged GraspGen candidates.

Candidate generation is completed for every object before any motion. Blocker
edges describe a particular witnessed approach path, not global impossibility.
Only successful full contact-physics previews authorize an execution. Previews
run in separate processes; execution bodies are never restored or teleported.
"""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pybullet as p

from .graspgen_bridge import T_G_TCP, validate_candidate_source, verify_mapping
from .planning import PlanningError, validate_path
from .reconstructed_animation import RecordedDemo, add_measured_bodies, save_gif
from .scene_spec import SceneSpec, load_scene, digest, object_rotation
from .sequential_recovery import enable_multistart, step
from .ve_ik_diagnostic import trial

PROJECT = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def footprint(item):
    """Conservative circle containing the horizontal proxy footprint."""
    if item['shape'] == 'solid_cylinder_proxy':
        return float(item['radius_m'])
    return float(np.linalg.norm(item['dimensions_m'][:2]) / 2)


def parking_options(spec, poses, name, reserved=(), spacing=.15, clearance=.05):
    """Generate table-relative grid; score free separation and short transport.

    No object names, scene coordinates, successful candidates or previous result
    files are used. Full physics still has to approve each proposed position.
    """
    if spacing <= 0 or clearance < .004:
        raise ValueError('Invalid parking spacing/clearance')
    table = spec.data['table']
    center = np.asarray(table['center_robot_m'][:2])
    half = np.asarray(table['half_extents_m'][:2])
    radius = footprint(spec.geometry['objects'][name])
    # Leave room for placement error as well as object extent at table edges.
    inset = max(.10, radius + clearance)
    low, high = center-half+inset, center+half-inset
    points = []
    for x in np.arange(low[0], high[0]+1e-8, spacing):
        for y in np.arange(low[1], high[1]+1e-8, spacing):
            xy = np.array([x,y])
            gaps = [float(np.linalg.norm(xy-np.asarray(pose[0][:2]))) - radius
                    - footprint(spec.geometry['objects'][other])
                    for other,pose in poses.items() if other != name]
            if any(gap < clearance for gap in gaps):
                continue
            if any(np.linalg.norm(xy-np.asarray(point)) < radius+r+clearance for point,r in reserved):
                continue
            distance = float(np.linalg.norm(xy-np.asarray(poses[name][0][:2])))
            if distance < .12:
                continue
            # Prefer reachable middle of the table, separation from the clutter,
            # and the side containing the output zone (shorter later transport).
            score = min(gaps, default=1.) - .25*distance - .4*abs(np.linalg.norm(xy)-.55)
            score -= .15*float(np.linalg.norm(xy-spec.drop_xy))
            points.append({'xy':xy.round(6).tolist(),'score':score,'minimum_gap_m':min(gaps,default=1.)})
    return sorted(points, key=lambda v:(-v['score'],v['xy']))


def relevant_actions(graph, goals, moved):
    """Prefer directly reachable goals, then useful reachable prerequisite leaves.

    Each candidate is an alternative AND-set of blockers. Cycles and already
    parked blockers do not cause recursive moves or an infinite loop.
    """
    goals = set(goals)-set(moved)
    direct = {n for n,rows in graph.items() if any(r['status']=='direct' for r in rows)}
    priority = {n:(0,0,n) for n in goals & direct}
    reasons = {n:[] for n in priority}

    def visit(target, trail, depth):
        if target in trail or target in moved:
            return
        rows = [r for r in graph.get(target,[]) if r['status']=='blocked'
                and not set(r['blockers']) & set(moved)]
        for row in sorted(rows,key=lambda r:(len(r['blockers']),-r.get('selection_score',r['score']))):
            for blocker in row['blockers']:
                if blocker in direct:
                    value=(1,depth+len(row['blockers']),blocker)
                    priority[blocker]=min(priority.get(blocker,value),value)
                    reasons.setdefault(blocker,[]).append({'target':target,'candidate_id':row['candidate_id'],
                                                          'blockers':row['blockers']})
                else:
                    visit(blocker,trail|{target},depth+len(row['blockers']))
    for goal in sorted(goals):
        visit(goal,set(),0)
    return [{'target':n,'reason':'direct_goal' if priority[n][0]==0 else 'clear_blocker',
             'unlocks':reasons[n]} for n in sorted(priority,key=lambda n:(priority[n][:2],-len(reasons[n]),n))]


def preview_blocker(result,object_names):
    """Only named movable collisions justify clearing; IK/table failures do not."""
    collisions=[result.get('execution_collision')]
    collisions.extend(r.get('collision') for r in reversed(result.get('planning_records',[]))
                      if r.get('status') in ('rejected','execution_failed'))
    for collision in collisions:
        if (collision and collision.get('kind') in ('environment_collision','payload_collision')
                and collision.get('object') in object_names):
            return collision['object']
    return None


def prepare_candidates(config, spec, out):
    """Reuse hash-bound original candidates, or generate all before executing."""
    root = PROJECT/config['candidate_root'] if config.get('candidate_root') else out/'generated_candidates'
    result = {}
    for name in spec.geometry['objects']:
        folder=root/name
        if not config.get('candidate_root'):
            folder.mkdir(parents=True,exist_ok=False)
            commands=[
                [sys.executable,PROJECT/'prepare_measured_grasps.py','--scene',PROJECT/config['scene'],
                 '--target',name,'--output',folder/'input'],
                [PROJECT/'.venv-vision/Scripts/python.exe',PROJECT/'smoke_graspgen.py',
                 '--points',folder/'input/target_robot_points.npy','--provenance',folder/'input/input_provenance.json',
                 '--candidates',str(config.get('candidate_count',64)),'--output',folder/'candidates']]
            for command in commands:
                subprocess.run([str(v) for v in command],cwd=PROJECT,check=True)
        source=folder/'candidates/candidates.npz'
        original=load_scene(folder/'input/scene_snapshot.json')
        validate_candidate_source(source,original)
        if original.fingerprint != SceneSpec(spec.data,target=name).fingerprint:
            raise ValueError(f'Candidate scene mismatch for {name}; regenerate candidates')
        with np.load(source,allow_pickle=False) as values:
            poses,scores=values['poses_world_m'],values['scores']
            if poses.shape != (len(scores),4,4) or not len(scores) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
                raise ValueError(f'Malformed candidate array: {name}')
            result[name]=[{'candidate_id':int(cid),'score':float(scores[cid]),
                'tcp_pose_robot_m':(poses[cid].astype(float)@T_G_TCP).tolist(),
                'source_candidate_sha256':digest(source)} for cid in np.argsort(-scores)]
    write(out/'candidate_manifest.json',{'root':str(root),'all_objects_prepared_before_motion':True,
          'objects':{n:{'count':len(v),'sha256':v[0]['source_candidate_sha256']} for n,v in result.items()}})
    if config.get('observation_ranking',{}).get('enabled',False):
        from .observation_ranking import apply_ranking
        result=apply_ranking(result,spec,config['observation_ranking'],out)
    return result,root


def physical_state(demo):
    return {'poses':{name:p.getBasePositionAndOrientation(body) for name,body in demo.object_bodies.items()},
            'velocities':{name:p.getBaseVelocity(body) for name,body in demo.object_bodies.items()},
            'joints':[list(p.getJointState(demo.robot,j)[:2]) for j in range(p.getNumJoints(demo.robot))]}


def install_sync(demo):
    original=demo.scene.sync
    def sync():
        original()
        for name,body in demo.scene.environment:
            if name in demo.object_bodies:
                demo.scene.b.resetBasePositionAndOrientation(body,*p.getBasePositionAndOrientation(demo.object_bodies[name]))
    demo.scene.sync=sync


def configure_query(demo,spec,name):
    demo.cube=demo.object_bodies[name]
    demo.scene.use_reconstructed_scene(spec.geometry,name,spec.offset,SceneSpec(spec.data,target=name))
    # Physical bodies (including the newly selected target) remain still.
    demo.scene.configure('pregrasp')


def unchanged_target(spec,name,pose):
    item=spec.geometry['objects'][name]
    rotation=np.asarray(p.getMatrixFromQuaternion(pose[1])).reshape(3,3)
    return (np.linalg.norm(np.asarray(pose[0])-np.asarray(item['center_table_m'])-spec.offset)<.001
            and np.linalg.norm(rotation-object_rotation(item))<.01)


def path_blockers(scene,detail,environment):
    """Test every neighbor independently, so the first collision hides none."""
    fixed=[pair for pair in environment if pair[0] in ('table','pedestal')]
    evidence={}
    try:
        for name,body in environment:
            if name in ('table','pedestal'):
                continue
            scene.environment=fixed+[(name,body)]
            scene.configure('pregrasp')
            try:
                for key in ('pregrasp_path_rad','approach_path_rad'):
                    validate_path(scene,[np.asarray(q) for q in detail[key]],.005)
            except PlanningError as exc:
                evidence[name]={'reason':str(exc),'collision':copy.deepcopy(scene.last_reason)}
    finally:
        scene.environment=environment
    return evidence


def screen_all(demo,spec,candidates,moved,out):
    graph={}
    start=np.array([p.getJointState(demo.robot,j)[0] for j in demo.arm])
    for name,options in candidates.items():
        if name in moved:
            continue
        if not unchanged_target(spec,name,p.getBasePositionAndOrientation(demo.object_bodies[name])):
            graph[name]=[{'status':'needs_new_observation','reason':'Original candidate target pose changed'}]
            continue
        configure_query(demo,spec,name)
        environment=list(demo.scene.environment)
        fixed=[pair for pair in environment if pair[0] in ('table','pedestal')]
        rows=[]
        for candidate in options:
            pose=np.asarray(candidate['tcp_pose_robot_m'])
            demo.scene.environment=environment
            detail=trial(demo.scene,pose,start,start)
            row={**candidate,'status':'direct' if detail['status']=='validated' else 'rejected',
                 'full_scene_reason':detail.get('reason'),'blockers':[]}
            if row['status']=='direct':
                row['path']=detail
            elif 'collision' in detail.get('reason','') or 'invalid_' in detail.get('reason','') or 'search_budget' in detail.get('reason',''):
                try:
                    demo.scene.environment=fixed
                    isolated=trial(demo.scene,pose,start,start)
                finally:
                    demo.scene.environment=environment
                if isolated['status']=='validated':
                    evidence=path_blockers(demo.scene,isolated,environment)
                    row.update(status='blocked' if evidence else 'search_inconclusive',
                               blockers=sorted(evidence),blocking_evidence=evidence,path=isolated)
                else:
                    row['isolated_reason']=isolated.get('reason')
            rows.append(row)
        demo.scene.environment=environment
        graph[name]=rows
        print('Screened',name, {s:sum(r['status']==s for r in rows) for s in ('direct','blocked','rejected')},flush=True)
        write(out/'blocker_graph.json',graph)
    return graph


def parking_preserves_goal_paths(demo,spec,graph,goals,moved,name,xy):
    """Do not park a new obstacle across every witnessed path to a pending goal.

    The moved object's old collision is replaced in the private query only.
    Other current blockers may remain: they are future clearing prerequisites.
    This is one-step lookahead, not a proof that the whole sequence will work.
    """
    evidence={}
    for goal in sorted(set(goals)-set(moved)-{name}):
        witnesses=[r for r in graph.get(goal,[]) if r['status'] in ('direct','blocked')]
        if not witnesses:
            continue
        configure_query(demo,spec,goal)
        scene=demo.scene
        environment=list(scene.environment)
        body=dict(environment)[name]
        current=p.getBasePositionAndOrientation(demo.object_bodies[name])
        fixed=[pair for pair in environment if pair[0] in ('table','pedestal')]
        passed=[]
        try:
            scene.environment=fixed+[(name,body)]
            for row in witnesses:
                scene.configure('pregrasp')
                scene.b.resetBasePositionAndOrientation(body,[*xy,current[0][2]],current[1])
                try:
                    for key in ('pregrasp_path_rad','approach_path_rad'):
                        validate_path(scene,[np.asarray(q) for q in row['path'][key]],.005)
                    passed.append(row['candidate_id'])
                    break
                except PlanningError:
                    pass
        finally:
            scene.environment=environment
            scene.sync()
        evidence[goal]=passed
        if not passed:
            return False,evidence
    return True,evidence


def preview_worker(request_path):
    request=json.loads(Path(request_path).read_text(encoding='utf-8'))
    spec=load_scene(request['scene'])
    out=Path(request['output'])
    demo=RecordedDemo(out.parent)
    try:
        add_measured_bodies(demo,spec.geometry,'proxy',spec)
        # Initialization of a disposable copy only; never used in execution client.
        for name,pose in request['state']['poses'].items():
            p.resetBasePositionAndOrientation(demo.object_bodies[name],*pose)
            if name in request['state'].get('velocities',{}):
                p.resetBaseVelocity(demo.object_bodies[name],*request['state']['velocities'][name])
        for joint,(position,velocity) in enumerate(request['state']['joints']):
            p.resetJointState(demo.robot,joint,position,velocity)
        install_sync(demo)
        enable_multistart(demo.scene,demo.adapter.home)
        result=step(demo,spec,request['setting'],request['candidate'],out,record_frames=False)
        result['disposable_preview_only']=True
        if result['task_success']:
            result['final_state']=physical_state(demo)
        write(out/'result.json',result)
    finally:
        demo.scene.close();p.disconnect(demo.client)


def preview(demo,spec,setting,candidate,out,timeout,state=None):
    began=time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    spec.save(out/'source_scene.json')
    write(out/'request.json',{'scene':str(out/'source_scene.json'),'state':physical_state(demo) if state is None else state,
          'setting':setting,'candidate':candidate,'output':str(out/'simulation')})
    try:
        with (out/'worker.log').open('w',encoding='utf-8') as log:
            completed=subprocess.run([sys.executable,'-m','simulation.automatic_clearing','--preview-request',str(out/'request.json')],
                cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=False)
        if completed.returncode:
            result={'task_success':False,'failure_stage':'preview_worker','error':f'worker_exit_{completed.returncode}'}
        else:
            result=json.loads((out/'simulation/result.json').read_text(encoding='utf-8'))
    except subprocess.TimeoutExpired:
        result={'task_success':False,'failure_stage':'preview_budget','error':'preview_timeout'}
    result['preview_elapsed_seconds']=time.perf_counter()-began
    result['preview_result_path']=str(out/'preview_result.json')
    write(out/'preview_result.json',result)
    return result


def choose_lookahead(demo,spec,graph,goals,moved,config,round_out,state,budget,decision):
    from .clearing_lookahead import search, settings
    options=settings(config['lookahead'])
    reserved=[(spec.drop_xy.tolist(),max(footprint(spec.geometry['objects'][n]) for n in goals))] if len(goals)==1 else []

    def proposals(current_graph,parked,current_state):
        actions=relevant_actions(current_graph,goals,parked)
        choices=[]
        for action in actions:
            name=action['target']
            slots=([{'xy':spec.drop_xy.tolist()}] if len(goals)==1 and name==goals[0] else
                   parking_options(spec,current_state['poses'],name,reserved,
                       config.get('parking_grid_m',.15),config.get('parking_clearance_m',.05)))
            rows=[r for r in current_graph[name] if r['status']=='direct'][:options['candidate_limit']]
            choices.append((action,slots[:options['parking_limit']],rows))
        # Interleave objects, candidates, then parking alternatives.
        for slot_index in range(options['parking_limit']):
            for candidate_index in range(options['candidate_limit']):
                for action,slots,rows in choices:
                    if slot_index<len(slots) and candidate_index<len(rows):
                        yield ({'target':action['target'],'drop_xy_robot_m':slots[slot_index]['xy']},
                               rows[candidate_index],action)

    def simulate(current_state,setting,candidate,index,seconds):
        print('Lookahead preview',index,setting['target'],candidate['candidate_id'],flush=True)
        return preview(demo,spec,setting,candidate,round_out/f'preview_{index:03d}',
                       min(config.get('preview_timeout_seconds',180),seconds),state=current_state)

    def emit(report):
        write(round_out/'lookahead.json',report)
        decision['attempts']=report['attempts']
        write(round_out/'decision.json',decision)

    report=search(state,graph,goals,moved,config['lookahead'],budget,proposals,simulate,
                  lambda result:preview_blocker(result,spec.geometry['objects']),emit,
                  lambda current,name:unchanged_target(spec,name,current['poses'][name]))
    decision['lookahead']=str(round_out/'lookahead.json')
    if report['selected_plan']:
        first=report['selected_plan']['plan'][0]
        return first['setting'],first['candidate'],first['action']
    return None


def run(config,out):
    if config.get('lookahead',{}).get('enabled',False):
        from .clearing_lookahead import settings
        settings(config['lookahead'])
    if config.get('observation_ranking',{}).get('enabled',False):
        from .observation_ranking import settings
        settings(config['observation_ranking'])
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    began=time.perf_counter()
    spec=load_scene(PROJECT/config['scene'])
    goals=config.get('goal_targets',list(spec.geometry['objects']))
    if not goals or not set(goals)<=set(spec.geometry['objects']):
        raise ValueError('Unknown or empty goal_targets')
    write(out/'config.json',config)
    # Reject interpenetrating proxies before creating the execution world.
    # Candidate-only runs may still inspect measured inputs in an invalid scene,
    # but must never be reported as a valid physical grasp experiment.
    from inspect_reconstructed_scene import inspect
    preflight=inspect(PROJECT/config['scene'],out/'scene_validation')
    if not preflight['initial_modeled_scene_passed'] and not config.get('prepare_only',False):
        summary={'status':'needs_scene_reconstruction','steps':[],'goal_targets':goals,
                 'grasp_executed':False,'reason':'Initial modeled scene failed validation',
                 'scene_validation':str(out/'scene_validation/validation.json')}
        write(out/'summary.json',summary)
        (out/'report.md').write_text('# 场景检查未通过\n\n未执行抓取。请先处理 scene_validation/validation.json 中的初始碰撞或代理穿透。\n',encoding='utf-8')
        return summary
    candidates,root=prepare_candidates(config,spec,out)
    if config.get('prepare_only',False):
        summary={'status':'prepared' if preflight['initial_modeled_scene_passed'] else 'prepared_scene_invalid',
                 'steps':[],'goal_targets':goals,'grasp_executed':False,
                 'candidate_root':str(root),'candidate_counts':{n:len(v) for n,v in candidates.items()},
                 'initial_modeled_scene_passed':preflight['initial_modeled_scene_passed'],
                 'scene_validation':str(out/'scene_validation/validation.json')}
        write(out/'summary.json',summary)
        return summary
    write(out/'protocol.json',{'scene_fingerprint':spec.fingerprint,
        'source_sha256':{name:digest(PROJECT/name) for name in (
            'simulation/automatic_clearing.py','simulation/sequential_recovery.py',
            'simulation/planning.py','simulation/planned_demo.py',
            'simulation/observation_ranking.py','simulation/clearing_lookahead.py')},
        'ik_position_tolerance_m':.002,'ik_orientation_tolerance_deg':2,
        'ik_initializations':33,'planning_clearance_m':.004,'validation_joint_step_rad':.005,
        'execution_penetration_limit_m':.001,'minimum_hold_lift_m':.10,
        'minimum_dual_contact_fraction':.95,'hold_steps':720,'simulation_hz':240,
        'search':'Complete-action bounded beam' if config.get('lookahead',{}).get('enabled',False) else 'Greedy dependencies, finite candidates, grid slots, and full physics preview budget',
        'experimental_methods':{k:config.get(k,{'enabled':False}) for k in ('observation_ranking','lookahead')},
        'candidate_pose_reuse':'Only if original target translation differs by less than 1 mm and rotation matrix norm differs by less than 0.01',
        'blocker_edges':'Path-specific witnesses; not proofs of globally unavoidable obstruction'})
    summary={'status':'running','goal_targets':goals,'steps':[],'decisions':[],
             'candidate_selection':'unchanged GraspGen poses, local observation ranking' if config.get('observation_ranking',{}).get('enabled',False) else 'unchanged GraspGen poses, score descending',
             'experimental_methods':{k:config.get(k,{'enabled':False}) for k in ('observation_ranking','lookahead')},
             'collision_margin_m':.004,'preview_physics_separate_from_execution':True,
             'limitations':'Bounded heuristic search, fixed-pose upright proxies, inactive objects static; no guarantee of globally minimal moves.'}
    demo=RecordedDemo(out)
    moved=set();frames=[]
    try:
        add_measured_bodies(demo,spec.geometry,'measured',spec)
        demo.adapter.reset_fingers(0)
        summary['mapping']=verify_mapping(demo.adapter)
        install_sync(demo)
        enable_multistart(demo.scene,demo.adapter.home)
        original_ids=dict(demo.object_bodies)
        for round_index in range(config.get('max_moves',len(candidates))):
            if set(goals)<=moved:
                summary['status']='success';break
            round_out=out/f'round_{round_index+1:02d}'
            round_out.mkdir()
            screen_began=time.perf_counter()
            graph=screen_all(demo,spec,candidates,moved,round_out)
            actions=relevant_actions(graph,goals,moved)
            decision={'round':round_index+1,'ranked_actions':actions,'attempts':[],
                      'screening_seconds':time.perf_counter()-screen_began}
            selected=None
            budget=config.get('max_previews_per_round',60)
            state=physical_state(demo)
            use_lookahead=config.get('lookahead',{}).get('enabled',False)
            if use_lookahead:
                remaining=config.get('max_moves',len(candidates))-round_index
                search_config=copy.deepcopy(config)
                clear_cap=max(0,remaining-len(set(goals)-moved))
                search_config['lookahead']['max_clear_moves']=min(config['lookahead'].get('max_clear_moves',2),clear_cap)
                selected=choose_lookahead(demo,spec,graph,goals,moved,search_config,round_out,state,budget,decision)
            for action in ([] if use_lookahead else actions):
                name=action['target']
                # A single requested target has a reserved final destination.
                # All-object mode uses separate automatically selected slots.
                final_goal=len(goals)==1 and name==goals[0]
                reserved=[(spec.drop_xy.tolist(),max(footprint(spec.geometry['objects'][n]) for n in goals))] if len(goals)==1 else []
                slots=([{'xy':spec.drop_xy.tolist(),'score':0}] if final_goal else
                       parking_options(spec,state['poses'],name,reserved,
                           config.get('parking_grid_m',.15),config.get('parking_clearance_m',.05)))
                checked=[]
                for slot in slots:
                    safe,evidence=parking_preserves_goal_paths(demo,spec,graph,goals,moved,name,slot['xy'])
                    slot.update(preserves_goal_path=safe,goal_path_evidence=evidence)
                    if safe:
                        checked.append(slot)
                decision.setdefault('parking_candidates',{})[name]=slots
                unusable=set()
                direct_candidates=[r for r in graph[name] if r['status']=='direct']
                # Round-robin over candidates at each ranked slot: an unstable
                # high-score grasp must not consume every parking trial first.
                for slot in checked[:config.get('max_parking_positions',20)]:
                    for candidate in direct_candidates:
                        if candidate['candidate_id'] in unusable:
                            continue
                        if len(decision['attempts'])>=budget:
                            break
                        setting={'target':name,'drop_xy_robot_m':slot['xy']}
                        index=len(decision['attempts'])+1
                        print('Preview',round_index+1,index,name,candidate['candidate_id'],slot['xy'],flush=True)
                        result=preview(demo,spec,setting,candidate,round_out/f'preview_{index:03d}',config.get('preview_timeout_seconds',180))
                        attempt={'target':name,'candidate_id':candidate['candidate_id'],'drop_xy_robot_m':slot['xy'],
                                 'task_success':result['task_success'],'failure_stage':result.get('failure_stage'),
                                 'error':result.get('error'),'result':str(round_out/f'preview_{index:03d}/preview_result.json')}
                        decision['attempts'].append(attempt)
                        blocker=preview_blocker(result,spec.geometry['objects'])
                        if blocker and blocker not in moved and blocker!=name:
                            # Approach may be clear while lift/transport is blocked.
                            # Add that witnessed dependency and consider its reachable
                            # prerequisites in this same decision round.
                            dependency={**candidate,'status':'blocked','blockers':[blocker],
                                        'failure_stage':result.get('failure_stage'),
                                        'full_action_preview':attempt['result']}
                            graph[name].append(dependency)
                            write(round_out/'blocker_graph.json',graph)
                            known={a['target'] for a in actions}
                            actions.extend(a for a in relevant_actions(graph,goals,moved) if a['target'] not in known)
                        write(round_out/'decision.json',decision)
                        print('Preview result:',attempt['task_success'],attempt['failure_stage'],flush=True)
                        if result['task_success']:
                            selected=(setting,candidate,action);break
                        # Failure before transport does not depend on destination.
                        if result.get('failure_stage') in ('pregrasp','approach','close','lift','hold'):
                            unusable.add(candidate['candidate_id'])
                    if selected or len(decision['attempts'])>=budget:
                        break
                if selected or len(decision['attempts'])>=budget:
                    break
            summary['decisions'].append(str(round_out/'decision.json'))
            if selected is None:
                summary.update(status='needs_review',reason=('No complete goal plan found within lookahead budget; no execution attempted in this round' if use_lookahead else 'No complete action passed within configured search budget; no execution attempted in this round'))
                write(round_out/'decision.json',decision);break
            setting,candidate,action=selected
            decision['selected']={'setting':setting,'candidate_id':candidate['candidate_id'],'reason':action}
            write(round_out/'decision.json',decision)
            # Verify previews did not mutate the execution world.
            if physical_state(demo)!=state:
                raise RuntimeError('Execution state changed during preview')
            print('Execute',setting,flush=True)
            result=step(demo,spec,setting,candidate,out/f'execution_{round_index+1:02d}_{setting["target"]}')
            frames.extend(demo.frames)
            summary['steps'].append({k:result.get(k) for k in ('target','candidate_id','drop_xy_robot_m','task_success','grasp_success','failure_stage','error','hold_min_lift_m','animation')})
            if not result['task_success']:
                summary.update(status='execution_failed',reason='Stopped at actual attained state; no rollback or further motion');break
            moved.add(setting['target'])
            write(out/'summary.json',summary)
        if set(goals)<=moved:
            summary['status']='success'
        elif summary['status']=='running':
            summary.update(status='needs_review',reason='Move budget exhausted')
        summary.update(completed_objects=sorted(moved),remaining_goals=sorted(set(goals)-moved),
                       all_original_bodies_retained=original_ids==demo.object_bodies,
                       final_state=physical_state(demo),elapsed_seconds=time.perf_counter()-began,
                       source_candidates_unchanged=all(digest(root/n/'candidates/candidates.npz')==v[0]['source_candidate_sha256'] for n,v in candidates.items()))
        save_gif(frames,out/'sequence.gif')
        summary['animation']=str(out/'sequence.gif') if frames else None
        write(out/'summary.json',summary)
        write_report(out,summary)
        return summary
    except Exception as exc:
        summary.update(status='error',error=f'{type(exc).__name__}: {exc}')
        write(out/'summary.json',summary)
        raise
    finally:
        demo.scene.close();p.disconnect(demo.client)


def write_report(out,summary):
    lines=['# 自动清障运行记录','',f"状态：`{summary['status']}`；请求目标：{', '.join(summary['goal_targets'])}。",
           '', '所有物品先准备 GraspGen 候选；顺序、候选编号和暂存落点由本轮检查选择。原始候选未修改。',
           '', '| 步骤 | 物品 | 候选编号 | 落点 x/y（米） | 完整任务成功 |', '|---|---|---:|---|---|']
    for i,r in enumerate(summary['steps'],1):
        lines.append(f"| {i} | {r['target']} | {r['candidate_id']} | {r['drop_xy_robot_m']} | {r['task_success']} |")
    lines+=['','每轮的 blocker_graph.json 保存阻挡物、碰撞部件和路径证据；decision.json 保存顺序和落点选择、前瞻检查及所有试算失败。',
            '',f"耗时 {summary['elapsed_seconds']:.1f} 秒；保留全部原始物体：{summary['all_original_bodies_retained']}；候选文件未改变：{summary['source_candidates_unchanged']}。",
            '',f"尚未完成的目标：{summary['remaining_goals']}。",'',
            '预演在独立进程进行，失败预演不计为执行成功。真实执行记录位于 execution_*；实际失败立即停止，保留达到的位置，不回滚物体。',
            '', '限制：这是有限预算的启发式搜索，不保证最少搬运次数或所有可行解。阻挡关系针对已找到的路径；暂存区来自配置桌面平面，并不证明该区域已被相机完整观测。',
            '非活动物品仍采用静态障碍物假设；质量、摩擦与简化外形沿用现有仿真。新场景、倾斜堆叠和未分割背景需要另外验证。','']
    methods=summary.get('experimental_methods',{})
    lines+=['',f"观测可信度排序：{methods.get('observation_ranking',{}).get('enabled',False)}；完整动作前瞻：{methods.get('lookahead',{}).get('enabled',False)}。",
            '启用前瞻时，lookahead.json 记录完整目标计划及分支预算；中间动作预演成功不等于目标完成。','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--prepare-only',action='store_true',help='Prepare all candidates and validate scene; never execute grasps')
    parser.add_argument('--observation-ranking',action='store_true',help='Enable local RGB-D evidence ranking (registered fused scenes only)')
    parser.add_argument('--lookahead',action='store_true',help='Require a complete goal plan in bounded disposable physics search')
    targets=parser.add_mutually_exclusive_group()
    targets.add_argument('--targets',nargs='+',help='Requested object names; other objects may be cleared')
    targets.add_argument('--all-targets',action='store_true',help='Process every named object into separate auto-selected slots')
    parser.add_argument('--preview-request',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.preview_request:
        preview_worker(args.preview_request);return 0
    if not args.config:
        parser.error('--config is required')
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    if args.observation_ranking:
        config.setdefault('observation_ranking',{})['enabled']=True
    if args.lookahead:
        config.setdefault('lookahead',{})['enabled']=True
    if args.prepare_only:
        config['prepare_only']=True
    if args.all_targets:
        config.pop('goal_targets',None)
    elif args.targets:
        config['goal_targets']=args.targets
    result=run(config,args.output or PROJECT/'runs/automatic_clearing'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    print(json.dumps({'status':result['status'],'steps':result['steps']},indent=2))
    return 0 if result['status'] in ('success','prepared','prepared_scene_invalid') else 1


if __name__=='__main__':
    raise SystemExit(main())
