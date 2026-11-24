"""Fuse two named measured-point exports using one rigid camera correction.

Disjoint incoming object observations are recorded and rejected, never warped
individually. Robust upright cylinders are collision approximations only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from object_segmentation import SegmentationSession, digest
from fit_static_scene import points_in_roi, fit_plane
from reconstruct_segmented_scene import cloud_chunk, write_cloud, make_preview
from simulation.scene_spec import SceneSpec

ROOT = Path(__file__).resolve().parent


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def local_normals(points):
    ids = cKDTree(points).query(points, k=20)[1]
    offsets = points[ids] - points[ids].mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', offsets, offsets))
    return vectors[:, :, 0], values[:, 0]/np.maximum(values.sum(axis=1), 1e-12) < .08


def refine(clouds, table_points=None):
    """Balanced point-to-plane ICP on overlapping, similarly oriented surfaces.

Every third moving sample is withheld from the objective. Validation is only
for matching surface patches, not hidden surfaces or an independent scene.
"""
    normals = {name: tuple(local_normals(p) for p in pair) for name, pair in clouds.items()}
    correction = np.eye(4)
    for iteration in range(30):
        chunks = []
        for name, (reference, moving) in clouds.items():
            moved = transform(moving, correction)
            na, ga = normals[name][0]
            nb, gb = normals[name][1]
            nb = nb @ correction[:3, :3].T
            distances, nearest = cKDTree(reference).query(moved)
            valid = ((distances < .012) & ga[nearest] & gb
                     & (np.abs((na[nearest]*nb).sum(axis=1)) > .9)
                     & (np.arange(len(moving)) % 3 != 0))
            ids = np.flatnonzero(valid)
            if len(ids) < 30:
                raise ValueError(f'{name}: insufficient surface correspondences')
            residual = np.abs(((moved[ids]-reference[nearest[ids]])*na[nearest[ids]]).sum(axis=1))
            ids = ids[residual <= np.quantile(residual, .8)]
            chunks.append((moved[ids], reference[nearest[ids]], na[nearest[ids]], 1/np.sqrt(len(ids))))
        if table_points is not None:
            moved_table = transform(table_points[1::2], correction)
            projected = moved_table.copy();projected[:,2] = 0
            plane_normals = np.tile([0.,0.,1.],(len(projected),1))
            chunks.append((moved_table,projected,plane_normals,1/np.sqrt(len(projected))))

        def objective(x):
            rotation = Rotation.from_rotvec(x[:3]).as_matrix()
            return np.concatenate([((b @ rotation.T+x[3:]-a)*n).sum(axis=1)*w for b,a,n,w in chunks])

        fit = least_squares(objective, np.zeros(6), loss='soft_l1', f_scale=.0001, max_nfev=30)
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
        delta[:3, 3] = fit.x[3:]
        correction = delta @ correction
        if np.linalg.norm(fit.x) < 1e-6:
            break
    angle = float(np.degrees(Rotation.from_matrix(correction[:3, :3]).magnitude()))
    if angle > 10 or np.linalg.norm(correction[:3, 3]) > .02:
        raise ValueError('Refinement exceeds small-correction limits')
    checks = {}
    for name, (reference, moving) in clouds.items():
        moved = transform(moving, correction)
        distances, nearest = cKDTree(reference).query(moved)
        na, ga = normals[name][0]
        nb, gb = normals[name][1]
        nb = nb @ correction[:3, :3].T
        held = ((np.arange(len(moving)) % 3 == 0) & (distances < .012) & ga[nearest] & gb
                & (np.abs((na[nearest]*nb).sum(axis=1)) > .9))
        residual = np.abs(((moved[held]-reference[nearest[held]])*na[nearest[held]]).sum(axis=1))
        if held.sum() < 30:
            raise ValueError(f'{name}: insufficient withheld overlap samples')
        p95 = float(np.quantile(residual, .95))
        checks[name] = {'withheld_overlap_count': int(held.sum()), 'withheld_overlap_plane_p95_m': p95,
                        'second_to_first_surface_p50_p90_m': np.quantile(distances, [.5,.9]).tolist(),
                        'within_12mm_fraction': float((distances < .012).mean())}
        if p95 > .005:
            raise ValueError(f'{name}: overlap surface residual exceeds 5 mm')
    return correction, {'iterations': iteration+1, 'correction_angle_deg': angle, 'objects': checks,
                        'scope': 'Withheld samples on matched patches; not complete-surface accuracy or independent ground truth'}


def fit_cylinder(points, label):
    """Fit the lateral surface rather than enclosing a partial-view bounding box."""
    height = float(np.quantile(points[:, 2], .98))
    normals, planar = local_normals(points)
    side = (planar & (np.abs(normals[:, 2]) < .35)
            & (points[:, 2] > .15*height) & (points[:, 2] < .85*height))
    xy = points[side, :2]
    if len(xy) < 100:
        raise ValueError('Insufficient lateral measurements for cylinder fitting')
    initial = np.r_[np.median(points[:, :2], axis=0), np.ptp(points[:, :2], axis=0).max()/2]
    fitted = least_squares(lambda x: np.linalg.norm(xy-x[:2], axis=1)-x[2], initial,
                           loss='soft_l1', f_scale=.002, max_nfev=500)
    center, radius = fitted.x[:2], float(fitted.x[2])
    error = np.abs(np.linalg.norm(xy-center, axis=1)-radius)
    angles = np.sort(np.mod(np.arctan2(xy[:, 1]-center[1], xy[:, 0]-center[0]), 2*np.pi))
    arc = float(np.degrees(2*np.pi-np.diff(np.r_[angles, angles[0]+2*np.pi]).max()))
    support = float((error < .005).mean())
    if not (.005 < radius < .15 and .015 < height < .5 and arc >= 60 and support >= .8):
        raise ValueError(f'Cylinder not supported by visible surface: radius={radius}, arc={arc}, support={support}')
    return {'shape': 'solid_cylinder_proxy', 'center_table_m': [*center.tolist(), height/2],
            'radius_m': radius, 'height_m': height, 'visual_label': label,
            'grasp_points_proxy_crop': False, 'measured_surface_points': len(points),
            'support_assumption': 'upright and directly resting on tabletop',
            'collision_note': 'Robust lateral cylinder; unseen surface, lid steps and interior are approximated',
            'fit': {'lateral_points': len(xy), 'lateral_support_within_5mm': support,
                    'lateral_arc_deg': arc, 'radial_error_p50_p95_m': np.quantile(error,[.5,.95]).tolist()}}


def build(config, prepared, output):
    if not config.get('objects_upright_on_table') or len(prepared) != 2:
        raise ValueError('Requires two views of upright, independently supported objects')
    manifests = [json.loads((folder/'manifest.json').read_text(encoding='utf-8')) for folder in prepared]
    sessions = [SegmentationSession.restore(m['segmentation']) for m in manifests]
    names = list(manifests[0]['objects'])
    if set(names) != set(manifests[1]['objects']) or set(names) != set(config['objects']):
        raise ValueError('Object identities must agree across views and config')
    if any(item['shape'] != 'solid_cylinder_proxy' for item in config['objects'].values()):
        raise ValueError('This fitting method currently supports upright cylinders only')
    if not 1 <= len(names) <= 255:
        raise ValueError('Invalid object count')
    feature_path = ROOT/config['feature_registration']
    feature = json.loads(feature_path.read_text(encoding='utf-8'))
    if [str(s.capture) for s in sessions] != feature['views']:
        raise ValueError('Registration belongs to another pair')
    camera_table = []
    for m,s in zip(manifests,sessions):
        if s.conflicts() or s.hashes != m['source_sha256'] or digest(Path(m['segmentation'])/'segmentation.json') != m['segmentation_sha256']:
            raise ValueError('Source data changed')
        matrix = np.eye(4);matrix[:3,:3] = m['R_table_to_camera'];matrix[:3,3] = m['table_origin_camera_m']
        camera_table.append(matrix)
    initial = np.linalg.inv(camera_table[0]) @ np.array(feature['T_reference_camera'][1]) @ camera_table[1]
    clouds, colors, selection, train = {}, {}, {}, {}
    for name in names:
        pair, rgb = [], []
        for folder,m in zip(prepared,manifests):
            f = folder/'objects'/name
            provenance = json.loads((folder/'targets'/name/'input/input_provenance.json').read_text(encoding='utf-8'))
            if digest(f/'filtered_table_points.npy') != provenance['source_binding']['measured_points_sha256']:
                raise ValueError('Prepared measured points changed')
            p = np.load(f/'filtered_table_points.npy')
            np.testing.assert_array_equal(p,np.load(f/'raw_table_points.npy')[np.load(f/'retained_raw_indices.npy')])
            pair.append(p);rgb.append(np.load(f/'filtered_rgb.npy'))
        pair[1] = transform(pair[1], initial)
        distances = cKDTree(pair[0]).query(pair[1])[0]
        accepted = bool(np.median(distances) <= .03 and (distances < .03).mean() >= .15)
        selection[name] = {'reference_view_used': True, 'incoming_view_used': accepted,
                           'initial_second_to_first_median_m': float(np.median(distances)),
                           'initial_fraction_within_30mm': float((distances < .03).mean()),
                           'reason': 'overlap supported' if accepted else 'Incoming observation disjoint; retain separately, use reference only'}
        clouds[name],colors[name] = pair,rgb
        if accepted:
            train[name] = pair
    if len(train) < 3:
        raise ValueError('Need at least three overlapping named objects to refine weak feature initialization')
    table_points = np.concatenate([points_in_roi(sessions[1].depth,manifests[1]['camera_intrinsic'],roi)[0]
                                   for roi in manifests[1]['table_rois']])
    _,_,table_inliers,_ = fit_plane(table_points)
    table_inlier_fraction = float(table_inliers.mean())
    if table_inlier_fraction < .8:
        raise ValueError('Insufficient original table-plane support')
    table_points = table_points[table_inliers]
    correction, refinement = refine(train, transform(table_points, initial @ np.linalg.inv(camera_table[1])))
    final = correction @ initial
    table_in_reference = transform(table_points[::2], final @ np.linalg.inv(camera_table[1]))
    table_error = float(np.quantile(np.abs(table_in_reference[:,2]),.95))
    angle = float(np.degrees(np.arccos(np.clip(final[2,2],-1,1))))
    if table_error > .008 or angle > 3:
        raise ValueError(f'Withheld table check failed: {table_error} m, {angle} degrees')
    output = Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    chunks, objects, records = [], {}, {}
    for label,name in enumerate(names,1):
        a,b = clouds[name];b = transform(b,correction)
        folder = output/'objects'/name;folder.mkdir(parents=True)
        np.save(folder/'view1_table_points.npy',a);np.save(folder/'view2_table_points.npy',b)
        use_second = selection[name]['incoming_view_used']
        combined = np.vstack([a,b]) if use_second else a
        rgb = np.vstack(colors[name]) if use_second else colors[name][0]
        source = np.vstack([np.column_stack((np.full(len(a),0),np.arange(len(a)))),
                            np.column_stack((np.full(len(b),1),np.arange(len(b))))]) if use_second else np.column_stack((np.zeros(len(a),int),np.arange(len(a))))
        _, indices = np.unique(np.floor(combined/.002).astype(np.int64),axis=0,return_index=True)
        points = combined[indices]
        np.save(folder/'filtered_table_points.npy',points);np.save(folder/'filtered_rgb.npy',rgb[indices])
        np.save(folder/'retained_view_and_filtered_index.npy',source[indices])
        proxy = fit_cylinder(points,label)
        proxy['mask_paths'] = [str(Path(m['segmentation'])/(name+'_mask.png')) for m in manifests]
        proxy['mask_sha256s'] = [digest(p) for p in proxy['mask_paths']]
        objects[name] = proxy
        records[name] = dict(selection[name],first_points=len(a),second_points=len(b),fused_points=len(points),proxy=proxy)
        chunks.append(cloud_chunk(points,rgb[indices],label))
    write_cloud(output/'objects_measured.ply',chunks)
    report = {'scene_id':config['scene_id'],'feature_registration':str(feature_path),'feature_sha256':digest(feature_path),
              'prepared_views':[str(p.resolve()) for p in prepared], 'prepared_manifest_sha256':[digest(p/'manifest.json') for p in prepared],
              'source_capture_sha256':[s.hashes for s in sessions],'source_code_sha256':digest(Path(__file__)),
              'initial_T_table1_table2':initial.tolist(),'correction_table1':correction.tolist(),
              'final_T_table1_table2':final.tolist(),'refinement':refinement,
              'withheld_table_p95_m':table_error,'table_plane_inlier_fraction':table_inlier_fraction,
              'table_normal_angle_deg':angle,'objects':records,
              'grasp_executed':False,'scope':'Selective measured fusion and approximate upright scene; initial collision check still required'}
    write(output/'fusion_report.json',report);write(output/'config.json',config)
    registration = {'views':[str(s.capture) for s in sessions],
                    'T_view_camera_table':[camera_table[0].tolist(),(camera_table[1]@np.linalg.inv(final)).tolist()],
                    'scope':'One shared rigid transform; no object-specific registration; rejected object-view points retained'}
    write(output/'registration.json',registration)
    geometry = {'objects':objects,'registration':str(output/'registration.json'),
                'segmentation_views':[{'path':str(Path(m['segmentation'])/'segmentation.json'),'sha256':m['segmentation_sha256']} for m in manifests],
                'fusion_report':str(output/'fusion_report.json'),'fusion_report_sha256':digest(output/'fusion_report.json'),
                'frame':'first-view tabletop metres z up','table':{'shape':'plane','z_m':0},
                'limitations':'Rejected incoming object views use first view only; robust cylinders approximate unseen geometry; background not modeled'}
    write(output/'geometry.json',geometry)
    scene = {'version':1,'scene_id':config['scene_id'],'geometry_path':str(output/'geometry.json'),
             'pointcloud_path':str(output/'objects_measured.ply'),'target':config['target'],
             'table_to_robot_translation_m':config['table_to_robot_translation_m'],'drop_xy_robot_m':config['drop_xy_robot_m'],
             'table':{'center_robot_m':[.55,0,-.04],'half_extents_m':[.45,.45,.04]},
             'pedestal':{'center_robot_m':[0,0,-.04],'half_extents_m':[.14,.16,.04]},'target_physics':config['target_physics'],
             'reconstruction_assumptions':['Upright supported objects; assumed mass and friction; virtual robot and rectangular table.',
                                           'No hidden-surface completion for inference; parametric collision geometry only.']}
    SceneSpec(scene).save(output/'scene.json')
    make_preview(output,names)
    return output,report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,nargs=2,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out,report=build(json.loads(args.config.read_text(encoding='utf-8')),args.prepared,args.output)
    print(out)
    print(json.dumps({'table_p95_m':report['withheld_table_p95_m'],'objects':report['objects']},indent=2))
