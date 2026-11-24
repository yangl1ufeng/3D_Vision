"""Physically park blockers and grasp a final target in one persistent simulation.

Original GraspGen poses are retained. No execution body is reset, removed or
attached after scene initialization. Non-active objects remain static, matching
the project's existing physics assumptions.
"""
import argparse
import copy
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import pybullet as p

from .graspgen_bridge import T_G_TCP, quaternion, validate_candidate_source, verify_mapping
from .measured_visuals import MeasuredVisuals, load_measured_ply
from .planning import PlanningError, plan_rrt, validate_path
from .reconstructed_animation import RecordedDemo, add_measured_bodies, save_gif
from .scene_spec import SceneSpec, load_scene, object_height, object_rotation, digest
from .ve_ik_diagnostic import seed_bank

PROJECT=Path(__file__).resolve().parents[1]


class LiveMeasuredVisuals(MeasuredVisuals):
    def __init__(self,spec,target,bodies):
        super().__init__(spec.data['pointcloud_path'],spec.geometry,spec.offset,target)
        xyz,rgb,labels=load_measured_ply(spec.data['pointcloud_path'],include_labels=True)
        self.bodies=bodies
        self.other_points=[]
        for name,item in spec.geometry['objects'].items():
            if name!=target:
                chosen=labels==item['visual_label']
                local=(xyz[chosen]-item['center_table_m']) @ object_rotation(item)
                self.other_points.append((name,local,rgb[chosen]))

    def draw(self,image,depth_buffer,view,projection,target_body):
        xyz,rgb=[],[]
        for name,local,colors in self.other_points:
            position,orientation=p.getBasePositionAndOrientation(self.bodies[name])
            rotation=np.asarray(p.getMatrixFromQuaternion(orientation)).reshape(3,3)
            xyz.append(local @ rotation.T+position)
            rgb.append(colors)
        self.static_xyz=np.vstack(xyz) if xyz else np.empty((0,3))
        self.static_rgb=np.vstack(rgb) if rgb else np.empty((0,3),np.uint8)
        return super().draw(image,depth_buffer,view,projection,target_body)


def enable_multistart(scene,home):
    original=scene.ik
    bank=seed_bank(np.asarray(home),scene.limits,33,20261118)
    attempts=[]
    def solve(position,orientation,previous):
        last=None
        for index,seed in enumerate([previous,*bank[1:]]):
            try:
                q=original(position,orientation,seed)
                if np.max(np.abs(q-previous))>np.pi:
                    raise PlanningError('ik_branch_discontinuity')
                if index:
                    attempts.append({'position':list(position),'accepted_seed_index':index})
                return q
            except PlanningError as exc:
                last=exc
        raise last
    scene.ik=solve
    return attempts


def execute_home(demo):
    demo.stage='return_home'
    demo.scene.configure(demo.stage)
    start=np.array([p.getJointState(demo.robot,j)[0] for j in demo.arm])
    goal=np.asarray(demo.adapter.home)
    path,info=plan_rrt(demo.scene,start,goal,seed=7)
    validate_path(demo.scene,path)
    for a,b in zip(path,path[1:]):
        count=max(1,math.ceil(float(np.max(np.abs(b-a)))/.006))
        for t in np.linspace(0,1,count+1)[1:]:
            demo.command(a*(1-t)+b*t)
            demo.tick(4)
    demo.tick(120)
    error=float(np.max(np.abs(np.array([p.getJointState(demo.robot,j)[0] for j in demo.arm])-goal)))
    if error>.01:
        raise PlanningError(f'home_tracking_error: {error}')
    return {'planner':info,'joint_path_rad':[q.tolist() for q in path],'final_max_joint_error_rad':error}


def activate_target(bodies,target,mass):
    for name,body in bodies.items():
        p.changeDynamics(body,-1,mass=mass if name==target else 0)
        if name!=target:
            # Bullet retains velocities when changing a body to mass zero.
            # Parked objects follow the baseline's static-obstacle assumption;
            # remove residual velocity without resetting their attained poses.
            p.resetBaseVelocity(body,[0,0,0],[0,0,0])


def step(demo,original_spec,setting,candidate,out,record_frames=True):
    name=setting['target']
    demo.output=out
    out.mkdir(parents=True,exist_ok=False)
    # Change the active object's dynamics, but do not change any physical pose.
    activate_target(demo.object_bodies,name,original_spec.data['target_physics']['mass_kg'])
    demo.cube=demo.object_bodies[name]
    p.changeDynamics(demo.cube,-1,lateralFriction=original_spec.data['target_physics']['lateral_friction'],restitution=0)
    geometry=copy.deepcopy(original_spec.geometry)
    before={key:p.getBasePositionAndOrientation(body) for key,body in demo.object_bodies.items()}
    for key,pose in before.items():
        geometry['objects'][key]['center_table_m']=(np.asarray(pose[0])-original_spec.offset).tolist()
        geometry['objects'][key]['yaw_table_rad']=p.getEulerFromQuaternion(pose[1])[2]
    data=copy.deepcopy(original_spec.data)
    data.update(geometry=geometry,target=name,drop_xy_robot_m=setting['drop_xy_robot_m'])
    spec=SceneSpec(data)
    spec.save(out/'scene_snapshot.json')
    demo.scene.use_reconstructed_scene(geometry,name,spec.offset,spec)
    # Copy actual full 6D poses of every parked object into the private collision
    # scene on every sync. Their real simulation bodies remain untouched.
    demo.measured_visuals=LiveMeasuredVisuals(original_spec,name,demo.object_bodies) if record_frames else None
    demo.initial_z=before[name][0][2]
    demo.hold_min_height=float('inf');demo.hold_contact_steps=0
    demo.stages=[];demo.plan_records=[];demo.frames=[]
    demo.robot_table_collision=False;demo.execution_collision=None
    demo.last_frame_step=demo.step-48;demo.record_frames=record_frames
    demo.open_width=demo.width=demo.adapter.max_width
    pose=np.asarray(candidate['tcp_pose_robot_m'])
    demo.orientation=quaternion(pose[:3,:3])
    result={'target':name,'candidate_id':candidate['candidate_id'],'candidate_score':candidate['score'],
            'tcp_pose_robot_m':pose.tolist(),
            'candidate_pose_modified':False,'grasp_generator_used':True,'contact_driven':True,'object_attachment':False,
            'same_persistent_simulation':True,'physical_poses_before':before,
            'physical_body_ids':dict(demo.object_bodies),
            'collision_environment_names':[key for key,_ in demo.scene.environment],
            'drop_xy_robot_m':spec.drop_xy.tolist(),'grasp_success':False,'task_success':False,
            'retreat_policy':'vertical 0.12 m','source_candidate_sha256':candidate['source_candidate_sha256']}
    if 'source_candidate_path' in candidate:
        result['source_candidate_path']=candidate['source_candidate_path']
    try:
        if record_frames:
            demo.capture_frame()
        grasp=pose[:3,3]
        demo.move('pregrasp',(grasp-.12*pose[:3,2]).tolist())
        demo.move('approach',grasp.tolist())
        demo.stage='close';demo.width=0
        demo.command([p.getJointState(demo.robot,j)[0] for j in demo.arm]);demo.tick(240)
        demo.move('lift',(grasp+[0,0,.14]).tolist())
        demo.stage='hold';demo.tick(720)
        result.update(hold_min_lift_m=demo.hold_min_height,hold_both_fingers_contact_fraction=demo.hold_contact_steps/720)
        result['grasp_success']=bool(demo.hold_min_height>=.10 and demo.hold_contact_steps>=684)
        if not result['grasp_success']:
            raise PlanningError('grasp_hold_verification_failed')
        tcp=np.array(p.getLinkState(demo.robot,demo.tcp,computeForwardKinematics=True)[4])
        obj=np.array(p.getBasePositionAndOrientation(demo.cube)[0])
        transfer=tcp+[spec.drop_xy[0]-obj[0],spec.drop_xy[1]-obj[1],0]
        demo.move('transfer',transfer.tolist())
        demo.move('lower',(transfer-[0,0,.14]).tolist())
        demo.stage='release';demo.width=demo.open_width
        demo.command([p.getJointState(demo.robot,j)[0] for j in demo.arm]);demo.tick(240)
        tcp=np.array(p.getLinkState(demo.robot,demo.tcp,computeForwardKinematics=True)[4])
        demo.move('retreat',(tcp+[0,0,.12]).tolist())
        demo.stage='settle';demo.tick(480)
        position=p.getBasePositionAndOrientation(demo.cube)[0]
        linear,angular=p.getBaseVelocity(demo.cube)
        result.update(final_target_position_m=list(position),final_target_speed_m_s=float(np.linalg.norm(linear)),
                      final_target_angular_speed_rad_s=float(np.linalg.norm(angular)))
        placed=(np.linalg.norm(np.asarray(position[:2])-spec.drop_xy)<.05
                and abs(position[2]-(spec.table_top+object_height(spec.geometry['objects'][name])/2))<.01
                and np.linalg.norm(linear)<.01 and np.linalg.norm(angular)<.1 and not demo.robot_table_collision)
        if not placed:
            demo.stage='placement_verification'
            raise PlanningError('placement_verification_failed')
        result['placement_success']=True
        result['return_home']=execute_home(demo)
        result['task_success']=True
    except Exception as exc:
        result.update(failure_stage=demo.stage,error=f'{type(exc).__name__}: {exc}')
    if record_frames:
        demo.capture_frame()
    save_gif(demo.frames,out/'pick_place.gif')
    result.update(animation=str(out/'pick_place.gif') if record_frames else None,robot_table_collision=demo.robot_table_collision,
                  execution_collision=demo.execution_collision,stages=demo.stages,planning_records=demo.plan_records,
                  physical_poses_after={key:p.getBasePositionAndOrientation(body) for key,body in demo.object_bodies.items()})
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def load_step_candidate(spec,setting,baseline):
    """Allow a later inference batch while retaining per-target scene binding."""
    folder=PROJECT/setting.get('candidate_root',baseline)/setting['target']
    original=load_scene(folder/'input/scene_snapshot.json')
    source=folder/'candidates/candidates.npz'
    validate_candidate_source(source,original)
    if original.fingerprint!=SceneSpec(spec.data,target=setting['target']).fingerprint:
        raise ValueError('Original candidate scene does not match initial recovery scene')
    with np.load(source,allow_pickle=False) as values:
        cid=setting['candidate_id']
        if not isinstance(cid,int) or not 0<=cid<len(values['scores']):
            raise ValueError('Candidate id outside source batch')
        return {'candidate_id':cid,'score':float(values['scores'][cid]),
                'tcp_pose_robot_m':(values['poses_world_m'][cid].astype(float)@T_G_TCP).tolist(),
                'source_candidate_sha256':digest(source),'source_candidate_path':str(source.resolve())}


def run(config,out):
    config=copy.deepcopy(config)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    spec=load_scene(PROJECT/config['scene'])
    protected={str(PROJECT/config['scene']):digest(PROJECT/config['scene'])}
    candidates=[]
    for setting in config['steps']:
        candidate=load_step_candidate(spec,setting,config['baseline'])
        protected[candidate['source_candidate_path']]=candidate['source_candidate_sha256']
        candidates.append(candidate)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (out/'protocol.json').write_text(json.dumps({'source_sha256':{name:digest(PROJECT/name) for name in (
        'simulation/sequential_recovery.py','simulation/planning.py','simulation/planned_demo.py')},
        'protected_input_sha256':protected,'candidate_sources':[c['source_candidate_path'] for c in candidates],
        'selection_scope':'Replay of a specified, evidence-backed sequence; not a fresh automatic sequence search.'},indent=2),encoding='utf-8')
    began=time.perf_counter()
    demo=RecordedDemo(out)
    summary={'status':'running','continuous_physics_client':True,'objects_removed':False,'steps':[],
             'settings':{'collision_margin_m':.004,'position_tolerance_m':.002,'angle_tolerance_deg':2,
                         'ik_initializations':33,'retreat':'vertical 0.12 m'},
             'limitations':'Non-active objects are static, as in baseline. All original objects retained with current poses. Simplified cylinder geometry and assumed friction/mass.'}
    frames=[]
    try:
        initial=SceneSpec(spec.data,target=config['steps'][0]['target'])
        add_measured_bodies(demo,spec.geometry,'measured',initial)
        demo.adapter.reset_fingers(0);summary['mapping']=verify_mapping(demo.adapter)
        original_sync=demo.scene.sync
        def sync_all():
            original_sync()
            for name,body in demo.scene.environment:
                if name in demo.object_bodies:
                    position,orientation=p.getBasePositionAndOrientation(demo.object_bodies[name])
                    demo.scene.b.resetBasePositionAndOrientation(body,position,orientation)
        demo.scene.sync=sync_all
        recoveries=enable_multistart(demo.scene,demo.adapter.home)
        for index,(setting,candidate) in enumerate(zip(config['steps'],candidates),1):
            print('Step',index,setting['target'],flush=True)
            result=step(demo,spec,setting,candidate,out/f'{index:02d}_{setting["target"]}')
            frames.extend(demo.frames)
            summary['steps'].append({key:result.get(key) for key in ('target','candidate_id','task_success','grasp_success','failure_stage','error','animation')})
            (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            print(summary['steps'][-1],flush=True)
            if not result['task_success']:
                break
        summary.update(status='success' if len(summary['steps'])==len(config['steps']) and all(s['task_success'] for s in summary['steps']) else 'failed',
                       baseline_candidates_unchanged=all(digest(path)==value for path,value in protected.items()),
                       elapsed_seconds=time.perf_counter()-began,
                       fallback_ik_events=recoveries,
                       final_physical_poses={key:p.getBasePositionAndOrientation(body) for key,body in demo.object_bodies.items()})
        save_gif(frames,out/'sequence.gif')
        summary['animation']=str(out/'sequence.gif')
        (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        return summary
    finally:
        demo.scene.close();p.disconnect(demo.client)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    result=run(config,args.output or PROJECT/'runs/ve_recovery'/datetime.now().strftime('sequence_%Y%m%d_%H%M%S'))
    print(json.dumps({'status':result['status'],'steps':result['steps'],'animation':result['animation']},indent=2))
    raise SystemExit(0 if result['status']=='success' else 1)
