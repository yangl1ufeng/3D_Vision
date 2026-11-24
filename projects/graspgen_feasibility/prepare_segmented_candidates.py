"""Measured-only GraspGen experiment, including tilted/stacked observations.

Fits the tabletop coordinate frame, not object shapes. It never rotates an
object upright, fills hidden surfaces, or creates an executable SceneSpec.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from object_segmentation import SegmentationSession, digest
from build_new_table_scene import measured_camera_points
from fit_static_scene import points_in_roi, fit_plane
from reconstruct_segmented_scene import POLICY, clean_points, cloud_chunk, write_cloud, make_preview

PROJECT=Path(__file__).resolve().parent


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def export(segmentation,config,output):
    session=SegmentationSession.restore(segmentation)
    if not session.objects or session.conflicts():
        raise ValueError('Need saved non-overlapping named masks')
    intrinsic=json.loads((session.capture/'report.json').read_text())['aligned_depth_intrinsic']
    if (intrinsic['width'],intrinsic['height'])!=(session.rgb.shape[1],session.rgb.shape[0]):
        raise ValueError('Intrinsic/image dimensions differ')
    rois=config['table_rois']
    if len(rois)<3:
        raise ValueError('Need at least three bare table regions')
    union=np.logical_or.reduce([item.mask for item in session.objects])
    parts=[]
    for roi in rois:
        points,valid=points_in_roi(session.depth,intrinsic,roi)
        x0,y0,x1,y1=roi
        if valid<.8 or union[y0:y1,x0:x1].any():
            raise ValueError('Table region has insufficient depth or intersects an object mask')
        parts.append(points)
    normal,offset,inliers,residual=fit_plane(np.concatenate(parts))
    if inliers.mean()<.8 or residual>.005:
        raise ValueError('Table fit failed original quality threshold')
    x=np.array([1.,0,0]);x-=normal*np.dot(x,normal);x/=np.linalg.norm(x)
    rotation=np.column_stack((x,np.cross(normal,x),normal))
    observations={item.name:measured_camera_points(session.depth,intrinsic,item.mask) for item in session.objects}
    origin=np.mean([np.median(points,axis=0) for points,_,_ in observations.values()],axis=0)
    origin-=normal*(np.dot(origin,normal)+offset)
    translation=np.asarray(config.get('table_to_robot_translation_m',[.55,0,0]),float)
    if translation.shape!=(3,) or not np.isfinite(translation).all():
        raise ValueError('Invalid virtual robot translation')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    policy=dict(POLICY)
    policy['keep_largest_component']=bool(config.get('keep_largest_component',True))
    manifest={'schema':'measured_candidates_only_v1','execution_eligible':False,
              'capture':str(session.capture),'source_sha256':session.hashes,
              'segmentation':str(Path(segmentation).resolve()),'segmentation_sha256':digest(Path(segmentation)/'segmentation.json'),
              'camera_intrinsic':intrinsic,'table_rois':rois,'table_fit_p95_error_m':residual,
              'table_fit_inlier_fraction':float(inliers.mean()),'R_table_to_camera':rotation.tolist(),
              'table_origin_camera_m':origin.tolist(),'table_to_robot_translation_m':translation.tolist(),
              'preprocessing':policy,'object_pose_modified':False,'collision_proxies_created':False,
              'unseen_surfaces_completed':False,'source_code_sha256':digest(Path(__file__)),
              'execution_limitations':config.get('execution_limitations',[]),'objects':{}}
    chunks=[]
    for label,item in enumerate(session.objects,1):
        name=item.name
        folder=output/'objects'/name;folder.mkdir(parents=True)
        camera,u,v=observations[name]
        table=(camera-origin)@rotation
        np.save(folder/'raw_table_points.npy',table)
        np.save(folder/'raw_pixels_uv.npy',np.column_stack((u,v)))
        try:
            above,voxel,retained,sizes=clean_points(table,policy)
        except ValueError as exc:
            manifest['objects'][name]={'status':'insufficient_points','raw_points':len(table),'reason':str(exc)}
            continue
        points=table[retained]
        np.save(folder/'filtered_table_points.npy',points)
        np.save(folder/'retained_raw_indices.npy',retained)
        colors=session.rgb[v[retained],u[retained]]
        np.save(folder/'filtered_rgb.npy',colors)
        chunks.append(cloud_chunk(points,colors,label))
        fingerprint_data={k:v for k,v in manifest.items() if k!='objects'}
        fingerprint_data.update(target=name,mask_sha256=item.report['mask_sha256'],
                                measured_points_sha256=digest(folder/'filtered_table_points.npy'))
        fingerprint=hashlib.sha256(json.dumps(fingerprint_data,sort_keys=True).encode()).hexdigest()
        input_folder=output/'targets'/name/'input';input_folder.mkdir(parents=True)
        np.save(input_folder/'target_robot_points.npy',points+translation)
        provenance={'scene_fingerprint':fingerprint,'target':name,'execution_eligible':False,
                    'input_points_sha256':digest(input_folder/'target_robot_points.npy'),
                    'segmentation':'Named SAM2 mask and measured aligned depth; no shape proxy or object pose correction',
                    'frame':'virtual robot base, metres','source_manifest':str(output/'manifest.json'),
                    'source_binding':fingerprint_data,'retained_raw_indices':str(folder/'retained_raw_indices.npy')}
        write(input_folder/'input_provenance.json',provenance)
        # PCA describes observed surface spread, not a solved rigid-object pose.
        _,_,vt=np.linalg.svd(points-points.mean(axis=0),full_matrices=False)
        manifest['objects'][name]={'status':'prepared','raw_points':len(camera),'voxel_points':len(voxel),
                                  'retained_points':len(retained),'component_sizes':sizes,
                                  'visible_height_q02_q98_m':np.quantile(points[:,2],[.02,.98]).tolist(),
                                  'observed_major_axis_angle_to_vertical_deg':float(np.degrees(np.arccos(np.clip(abs(vt[0,2]),0,1)))),
                                  'pca_note':'Visible point distribution only; not an object pose or contact estimate',
                                  'input_points_sha256':provenance['input_points_sha256'],
                                  'scene_fingerprint':fingerprint}
    write(output/'manifest.json',manifest)
    write(output/'config.json',config)
    if chunks:
        write_cloud(output/'objects_measured.ply',chunks)
        make_preview(output,[n for n,r in manifest['objects'].items() if r['status']=='prepared'])
    picture=Image.fromarray(session.rgb);draw=ImageDraw.Draw(picture)
    for roi in rois:
        draw.rectangle(roi,outline='cyan',width=3)
    picture.save(output/'table_regions.png')
    return output,manifest


def infer(output,manifest,count):
    summary={'status':'inference_only','grasp_executed':False,'execution_eligible':False,'objects':{},
             'physical_execution_reason':'No validated six-degree-of-freedom collision geometry or object support dynamics',
             'source_manifest_sha256':digest(output/'manifest.json')}
    for name,item in manifest['objects'].items():
        if item['status']!='prepared':
            summary['objects'][name]=item
            continue
        folder=output/'targets'/name
        command=[sys.executable,PROJECT/'smoke_graspgen.py','--points',folder/'input/target_robot_points.npy',
                 '--provenance',folder/'input/input_provenance.json','--candidates',str(count),'--output',folder/'candidates']
        print('GraspGen:',name,item['retained_points'],'measured points',flush=True)
        with (folder/'inference.log').open('w',encoding='utf-8') as log:
            completed=subprocess.run([str(value) for value in command],cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
        report_path=folder/'candidates/result.json'
        report=json.loads(report_path.read_text()) if report_path.exists() else {'passed':False,'error':'Missing inference result'}
        row={k:report.get(k) for k in ('passed','candidate_count','point_count','min_score','max_score','inference_seconds','candidate_sha256','error')}
        row['process_returncode']=completed.returncode
        summary['objects'][name]=row
        write(output/'summary.json',summary)
        print(name,'passed:',row['passed'],'candidates:',row['candidate_count'],flush=True)
    summary['all_inferences_passed']=all(r.get('passed',False) and r.get('process_returncode')==0 for r in summary['objects'].values())
    summary['total_candidates']=sum(r.get('candidate_count') or 0 for r in summary['objects'].values())
    write(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segmentation',type=Path)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--infer',action='store_true')
    parser.add_argument('--candidates',type=int,default=64)
    args=parser.parse_args()
    if not 1<=args.candidates<=200:
        parser.error('candidates must be 1..200')
    config=json.loads(args.config.read_text(encoding='utf-8-sig'))
    output,manifest=export(args.segmentation,config,args.output or PROJECT/'runs/measured_candidates'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    if args.infer:
        result=infer(output,manifest,args.candidates)
        print(json.dumps({'output':str(output),'total_candidates':result['total_candidates'],'grasp_executed':False}))
        return 0 if result['all_inferences_passed'] else 1
    print(output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
