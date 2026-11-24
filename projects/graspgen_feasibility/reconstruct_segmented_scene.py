"""Build a new, traceable upright tabletop scene from user-named masks.

Never changes the capture or segmentation export. Collision proxies approximate
hidden surfaces; GraspGen inputs contain only selected measured depth samples.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from build_new_table_scene import measured_camera_points, fit_object, PLY_DTYPE
from fit_static_scene import fit_plane, points_in_roi
from object_segmentation import SegmentationSession, digest
from simulation.scene_spec import SceneSpec

PROJECT = Path(__file__).resolve().parent
POLICY = {'voxel_m': .002, 'component_radius_m': .008, 'height_min_m': .003,
          'height_max_m': .5, 'minimum_points': 100, 'keep_largest_component': True}


def clean_points(points, policy):
    """Return original sample indices at every stage; never synthesize a surface."""
    above = np.flatnonzero((points[:, 2] > policy['height_min_m']) & (points[:, 2] < policy['height_max_m']))
    if len(above) < policy['minimum_points']:
        raise ValueError('桌面上方有效点少于 100，需检查深度或桌面区域。')
    _, unique = np.unique(np.floor(points[above]/policy['voxel_m']).astype(np.int64), axis=0, return_index=True)
    voxel = above[unique]
    sizes = [len(voxel)]
    kept = voxel
    if policy['keep_largest_component']:
        pairs = cKDTree(points[voxel]).query_pairs(policy['component_radius_m'], output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
                          shape=(len(voxel), len(voxel)))
        _, labels = connected_components(graph, directed=False)
        counts = np.bincount(labels)
        sizes = sorted(counts.tolist(), reverse=True)
        kept = voxel[labels == counts.argmax()]
    if len(kept) < policy['minimum_points']:
        raise ValueError('处理后不足 100 个三维点，不能建立该目标。请检查遮挡或深度。')
    return above, voxel, kept, sizes


def fit_proxy(points, shape, label):
    if shape == 'box':
        proxy = fit_object(points, shape, label)
    elif shape == 'solid_cylinder_proxy':
        # Use the entire visible footprint, not just a narrow bottle cap.
        lower, upper = np.quantile(points[:, :2], [.01, .99], axis=0)
        center = (lower+upper)/2
        radius = float(np.quantile(np.linalg.norm(points[:, :2]-center, axis=1), .98)+.002)
        height = float(np.quantile(points[:, 2], .98))
        if not .005 < radius < .15 or not .015 < height < .5:
            raise ValueError('圆柱估计尺寸不合理，请检查点云或改用其他模型。')
        proxy = {'shape': shape, 'center_table_m': [*center.tolist(), height/2],
                 'radius_m': radius, 'height_m': height, 'visual_label': label,
                 'collision_note': 'Upright solid-cylinder approximation; hidden back, cap steps and interior not measured.'}
    else:
        raise ValueError(f'不支持的形状：{shape}')
    proxy['grasp_points_proxy_crop'] = False
    proxy['support_assumption'] = 'upright and directly resting on tabletop; bottom z=0 is assumed'
    return proxy


def write_cloud(path, chunks):
    data = np.concatenate(chunks)
    header = ('ply\nformat binary_little_endian 1.0\n'
              'comment Measured RGB-D points; view property stores object labels, not view count\n'
              f'element vertex {len(data)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'property uchar view\nend_header\n')
    with Path(path).open('wb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(data.tobytes())


def cloud_chunk(points, colors, label):
    data = np.empty(len(points), dtype=PLY_DTYPE)
    for i, key in enumerate(('x', 'y', 'z')):
        data[key] = points[:, i]
    for i, key in enumerate(('red', 'green', 'blue')):
        data[key] = colors[:, i]
    data['view'] = label
    return data


def build(segmentation, config, output):
    session = SegmentationSession.restore(segmentation)
    if session.conflicts():
        raise ValueError('物品掩码仍有重叠，请先完成自动去重并保存。')
    if not config.get('objects_upright_on_table', False):
        raise ValueError('当前入口只支持直立、直接接触桌面的物品；倾斜和叠放场景不能套用此模型。')
    names = [item.name for item in session.objects]
    if not 1 <= len(names) <= 255 or {'table', 'pedestal'} & set(names):
        raise ValueError('需要 1–255 件物品，且名称不能为 table 或 pedestal。')
    if set(config.get('objects', {})) != set(names):
        raise ValueError('重建配置中的物品必须与保存的分割结果完全一致。')
    target = config.get('target', names[0])
    if target not in names:
        raise ValueError('目标名称不存在。')
    shapes = {name: config['objects'][name]['shape'] for name in names}
    if any(shape not in ('box', 'solid_cylinder_proxy') for shape in shapes.values()):
        raise ValueError('请选择盒体或直立圆柱。')
    rois = config.get('table_rois', [])
    if len(rois) < 3:
        raise ValueError('请在不同位置选择至少三块裸露桌面。')
    capture_report = json.loads((session.capture/'report.json').read_text())
    intrinsic = capture_report['aligned_depth_intrinsic']
    if (intrinsic['width'], intrinsic['height']) != (session.rgb.shape[1], session.rgb.shape[0]):
        raise ValueError('相机内参与图像尺寸不匹配。')
    object_union = np.logical_or.reduce([item.mask for item in session.objects])
    parts = []
    for roi in rois:
        points, valid_fraction = points_in_roi(session.depth, intrinsic, roi)
        x0, y0, x1, y1 = roi
        if object_union[y0:y1, x0:x1].any():
            raise ValueError('桌面选择框覆盖了已分割物品，请重新框选裸露桌面。')
        if valid_fraction < .8:
            raise ValueError('桌面选择框有效深度不足 80%，请调整位置。')
        parts.append((points, valid_fraction))
    table_points = np.concatenate([p[0] for p in parts])
    normal, plane_offset, inliers, residual = fit_plane(table_points)
    if inliers.mean() < .8 or residual > .005:
        raise ValueError('桌面平面不够稳定：内点不足 80% 或残差 P95 超过 5 mm。')
    x_axis = np.array([1., 0., 0.])
    x_axis -= normal*np.dot(x_axis, normal)
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.column_stack((x_axis, np.cross(normal, x_axis), normal))
    observations = {item.name: measured_camera_points(session.depth, intrinsic, item.mask) for item in session.objects}
    origin = np.mean([np.median(p[0], axis=0) for p in observations.values()], axis=0)
    origin -= normal*(np.dot(origin, normal)+plane_offset)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, origin
    policy = dict(POLICY)
    policy['keep_largest_component'] = bool(config.get('keep_largest_component', True))
    # Finish all geometry checks before creating the new output directory.
    prepared = []
    for label, name in enumerate(names, 1):
        camera, u, v = observations[name]
        table = (camera-origin) @ rotation
        try:
            above, voxel, kept, sizes = clean_points(table, policy)
            proxy = fit_proxy(table[kept], shapes[name], label)
        except ValueError as exc:
            raise ValueError(f'{name}：{exc}') from exc
        prepared.append((name, camera, u, v, table, above, voxel, kept, sizes, proxy))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for filename in ('segmentation.json', 'config.json', 'session.json'):
        shutil.copy2(Path(segmentation)/filename, output/('segmentation_'+filename if filename == 'config.json' else filename))
    geometry = {'registration': str(output/'registration.json'),
                'segmentation_path': str(output/'segmentation.json'),
                'segmentation_sha256': digest(output/'segmentation.json'),
                'frame': 'single-view fitted tabletop, metres, z up', 'table': {'shape': 'plane', 'z_m': 0.},
                'objects': {}, 'limitations': 'Only measured visible points; upright collision proxies approximate unseen surfaces; unselected background is not collision modeled.'}
    filtered_chunks, raw_chunks, records = [], [], {}
    for name, camera, u, v, table, above, voxel, kept, sizes, proxy in prepared:
        item = next(item for item in session.objects if item.name == name)
        folder = output/'objects'/name
        folder.mkdir(parents=True)
        np.save(folder/'raw_table_points.npy', table)
        np.save(folder/'voxel_table_points.npy', table[voxel])
        np.save(folder/'filtered_table_points.npy', table[kept])
        np.save(folder/'retained_raw_indices.npy', kept)
        np.save(folder/'raw_pixels_uv.npy', np.column_stack((u, v)))
        colors = session.rgb[v, u]
        np.save(folder/'filtered_rgb.npy', colors[kept])
        mask_path = output/f'{name}_mask.png'
        shutil.copy2(Path(segmentation)/mask_path.name, mask_path)
        proxy.update(mask_path=str(mask_path), mask_sha256=digest(mask_path), measured_surface_points=int(len(kept)))
        geometry['objects'][name] = proxy
        filtered_chunks.append(cloud_chunk(table[kept], colors[kept], proxy['visual_label']))
        raw_chunks.append(cloud_chunk(table, colors, proxy['visual_label']))
        warnings = []
        if len(kept)/len(voxel) < .95:
            warnings.append('More than 5% of voxel points lie outside the largest spatial component; inspect removed points.')
        if np.quantile(table[kept, 2], .02) > .02:
            warnings.append('Object bottom is not observed near the table; bottom contact is assumed, not measured.')
        records[name] = {'mask_pixels': int(item.mask.sum()), 'raw_valid_points': len(table), 'above_table_points': len(above),
                         'voxel_points': len(voxel), 'filtered_points': len(kept), 'removed_component_points': len(voxel)-len(kept),
                         'component_sizes': sizes, 'component_retained_fraction': len(kept)/len(voxel),
                         'visible_height_q02_q98_m': np.quantile(table[kept, 2], [.02, .98]).tolist(),
                         'proxy': proxy, 'warnings': warnings,
                         'raw_points_sha256': digest(folder/'raw_table_points.npy'),
                         'filtered_points_sha256': digest(folder/'filtered_table_points.npy')}
    write_cloud(output/'objects_measured.ply', filtered_chunks)
    write_cloud(output/'objects_raw.ply', raw_chunks)
    registration = {'passed': True, 'views': [str(session.capture)], 'T_view_camera_table': [transform.tolist()],
                    'T_reference_table_view_table': [np.eye(4).tolist()],
                    'scope': 'single-view tabletop fit, not inter-view registration or robot calibration'}
    scene = {'version': 1, 'scene_id': config.get('scene_id', session.capture.name),
             'geometry_path': str(output/'geometry.json'), 'pointcloud_path': str(output/'objects_measured.ply'),
             'target': target, 'table_to_robot_translation_m': config.get('table_to_robot_translation_m', [.55, 0, 0]),
             'drop_xy_robot_m': config.get('drop_xy_robot_m', [.50, .31]),
             'table': {'center_robot_m': [.55, 0, -.04], 'half_extents_m': [.45, .45, .04]},
             'pedestal': {'center_robot_m': [0, 0, -.04], 'half_extents_m': [.14, .16, .04]},
             'target_physics': config.get('target_physics', {'mass_kg': .09, 'lateral_friction': 1.2}),
             'reconstruction_assumptions': ['All selected objects upright and touching tabletop.',
                                          'Mass and friction are assumed, not measured.',
                                          'Unselected background objects are not included in collisions.'],
             'preprocessing': policy}
    result = {'capture': str(session.capture), 'segmentation_source': str(Path(segmentation).resolve()),
              'source_sha256': session.hashes, 'scene_id': scene['scene_id'],
              'table_rois': rois, 'table_roi_valid_fractions': [part[1] for part in parts],
              'table_fit_p95_error_m': residual, 'table_fit_inlier_fraction': float(inliers.mean()),
              'table_plane_camera': {'normal': normal.tolist(), 'offset_m': float(plane_offset)},
              'T_camera_table': transform.tolist(), 'objects': records, 'preprocessing': policy,
              'scope': 'scene preparation only; no grasp inference or physical grasp evaluated',
              'unseen_surfaces_completed_for_model_input': False,
              'collision_proxy_used_to_crop_model_input': False}
    for filename, data in [('geometry.json', geometry), ('registration.json', registration),
                           ('reconstruction_config.json', config), ('scene_fit.json', result)]:
        (output/filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    spec = SceneSpec(scene)
    spec.save(output/'scene.json')
    # Validate every user-defined target, not only the initially selected one.
    for name in names:
        SceneSpec(scene, target=name)
    picture = Image.fromarray(session.rgb)
    drawing = ImageDraw.Draw(picture)
    for index, roi in enumerate(rois, 1):
        drawing.rectangle(roi, outline=(0, 220, 255), width=3)
        drawing.text((roi[0]+3, roi[1]+3), f'table {index}', fill=(0, 80, 255))
    picture.save(output/'table_regions.png')
    make_preview(output, names)
    return output


def make_preview(output, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    figure = plt.figure(figsize=(13, 9))
    ax = figure.add_subplot(221, projection='3d')
    top, front, side = [figure.add_subplot(value) for value in (222, 223, 224)]
    colors = plt.get_cmap('tab10')
    all_points = []
    for index, name in enumerate(names):
        points = np.load(output/'objects'/name/'filtered_table_points.npy')
        all_points.append(points)
        color = colors(index % 10)
        ax.scatter(*points.T, s=1, color=color, label=name)
        top.scatter(points[:, 0], points[:, 1], s=1, color=color)
        front.scatter(points[:, 0], points[:, 2], s=1, color=color)
        side.scatter(points[:, 1], points[:, 2], s=1, color=color)
    points = np.vstack(all_points)
    span = max(float(np.ptp(points, axis=0).max()), .1)
    center = (points.min(axis=0)+points.max(axis=0))/2
    ax.set(xlim=(center[0]-span/2, center[0]+span/2), ylim=(center[1]-span/2, center[1]+span/2), zlim=(0, span),
           xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title='Measured points after fixed preprocessing')
    ax.set_box_aspect((1, 1, 1))
    ax.legend(markerscale=4)
    for plot, title, xlabel, ylabel in [(top, 'Top view', 'X (m)', 'Y (m)'),
                                       (front, 'Front view', 'X (m)', 'Z (m)'),
                                       (side, 'Side view', 'Y (m)', 'Z (m)')]:
        plot.set(title=title, xlabel=xlabel, ylabel=ylabel, aspect='equal')
        plot.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output/'pointcloud_preview.png', dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('segmentation', type=Path, help='Saved interactive segmentation directory')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    output = args.output or PROJECT/'runs/reconstructed_scenes'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    print(build(args.segmentation, config, output))


if __name__ == '__main__':
    main()
