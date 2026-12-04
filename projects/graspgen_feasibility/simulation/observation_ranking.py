"""Training-free RGB-D evidence ranking; never changes poses or collision rules.

Camera transforms map table coordinates TO camera coordinates. Occlusion is
unknown, not a contradictory observation. Scores are heuristics, not calibrated
probabilities. Only the initial, observed scene is represented here.
"""
import json
from pathlib import Path
import time

import numpy as np

from .graspgen_bridge import T_G_TCP
from .measured_visuals import load_measured_ply
from .scene_spec import digest


DEFAULTS = dict(surface_tolerance_m=.008, contact_weight=.35,
                approach_weight=.15, contact_band_m=.008)


def settings(options):
    unknown = set(options) - set(DEFAULTS) - {'enabled'}
    if unknown:
        raise ValueError(f'Unknown observation ranking options: {sorted(unknown)}')
    result = {**DEFAULTS, **{k: v for k, v in options.items() if k != 'enabled'}}
    for key, value in result.items():
        if not np.isfinite(value) or value < 0 or (key.endswith('_m') and value == 0):
            raise ValueError(f'Invalid observation ranking {key}')
    return result


def project_evidence(points_table, view, tolerance):
    """Classify samples against a measured depth image (nearest pixel)."""
    points = np.asarray(points_table, float)
    matrix = np.asarray(view['T_camera_table'], float)
    camera = points @ matrix[:3, :3].T + matrix[:3, 3]
    depth = view['depth']
    intr = view['intrinsic']
    z = camera[:, 2]
    valid_z = np.isfinite(camera).all(axis=1) & (z > 0)
    u = np.zeros(len(points), dtype=int)
    v = u.copy()
    u[valid_z] = np.rint(camera[valid_z, 0]/z[valid_z]*intr['fx']+intr['cx']).astype(int)
    v[valid_z] = np.rint(camera[valid_z, 1]/z[valid_z]*intr['fy']+intr['cy']).astype(int)
    inside = valid_z & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    measured = np.zeros(len(points))
    availability = np.zeros(len(points))
    measured[inside] = depth[v[inside], u[inside]]
    availability[inside] = view['availability'][v[inside], u[inside]]
    observed = inside & np.isfinite(measured) & (measured > 0) & (availability > 0)
    delta = measured - z
    return dict(surface=observed & (np.abs(delta) <= tolerance),
                free=observed & (delta > tolerance),
                occluded=observed & (delta < -tolerance),
                missing=~observed, availability=availability)


def evidence(points_table, views, tolerance):
    rows = [project_evidence(points_table, view, tolerance) for view in views]
    support = np.stack([r['surface'] for r in rows])
    free = np.stack([r['free'] for r in rows])
    availability = np.stack([r['availability'] for r in rows])
    # An occluded or out-of-frame second view neither helps nor contradicts.
    comparable = support.sum(axis=0) + free.sum(axis=0)
    contradiction = free.sum(axis=0) / np.maximum(comparable, 1)
    confidence = (support * availability).max(axis=0) * (1 - contradiction)
    return dict(confidence=confidence, contradiction=contradiction,
                supported=support.any(axis=0),
                known_free=free.any(axis=0) & ~support.any(axis=0))


def contact_regions(points_robot, tcp, band=.008):
    """Approximate opposing contacts in the verified GraspGen closing frame.

    G.x is closing direction; G.z=0.2 is TCP. Use measured extreme patches
    inside the finger closing volume. Missing either side remains uncertain.
    This is not a force-closure or contact mechanics estimator.
    """
    grasp = np.asarray(tcp) @ np.linalg.inv(T_G_TCP)
    local = (points_robot - grasp[:3, 3]) @ grasp[:3, :3]
    volume = (np.abs(local[:, 1]) < .018) & (np.abs(local[:, 2]-.2) < .025) & (np.abs(local[:, 0]) < .075)
    regions = []
    for side in (-1, 1):
        ids = np.flatnonzero(volume & (side * local[:, 0] > .001))
        if len(ids):
            edge = np.quantile(side * local[ids, 0], .9)
            ids = ids[side * local[ids, 0] >= edge-band]
        regions.append(ids)
    return regions


def approach_samples(tcp):
    """Sparse open-gripper envelope samples; NOT a collision checker."""
    grasp = np.asarray(tcp) @ np.linalg.inv(T_G_TCP)
    pads = [[x, y, z] for x in (-.08, .08) for y in (-.012, .012)
            for z in (.13, .17, .21)]
    palm = [[x, 0, .07] for x in (-.05, 0, .05)]
    local = np.concatenate([np.asarray(pads+palm)-[0, 0, retreat]
                            for retreat in np.linspace(0, .12, 7)])
    return local @ grasp[:3, :3].T + grasp[:3, 3]


def rank_candidates(candidates, points_table, offset, views, options):
    opts = settings(options)
    points_robot = points_table + np.asarray(offset)
    point_quality = evidence(points_table, views, opts['surface_tolerance_m'])
    raw = np.array([r['score'] for r in candidates])
    normalized = (raw-raw.min()) / np.ptp(raw) if np.ptp(raw) > 0 else np.ones(len(raw))
    rows = []
    for candidate, model_score in zip(candidates, normalized):
        regions = contact_regions(points_robot, candidate['tcp_pose_robot_m'], opts['contact_band_m'])
        side_confidence = [float(point_quality['confidence'][ids].mean()) if len(ids) else 0.
                           for ids in regions]
        contact_uncertainty = 1 - min(side_confidence)
        approach = evidence(approach_samples(candidate['tcp_pose_robot_m'])-offset,
                            views, opts['surface_tolerance_m'])
        approach_unknown = float((~approach['known_free']).mean())
        penalty = opts['contact_weight']*contact_uncertainty + opts['approach_weight']*approach_unknown
        rows.append({**candidate, 'selection_score': float(model_score-penalty),
                     'observation': dict(model_score_normalized=float(model_score),
                         contact_uncertainty=contact_uncertainty,
                         contact_points_per_side=[len(ids) for ids in regions],
                         contact_confidence_per_side=side_confidence,
                         contact_supported_fraction_per_side=[float(point_quality['supported'][ids].mean()) if len(ids) else 0. for ids in regions],
                         contact_contradiction_per_side=[float(point_quality['contradiction'][ids].mean()) if len(ids) else 0. for ids in regions],
                         approach_unobserved_fraction=approach_unknown, penalty=penalty)})
    return sorted(rows, key=lambda r: (-r['selection_score'], -r['score'], r['candidate_id']))


def load_views(spec):
    """Load only hash-bound fused captures. Unsupported scenes fail explicitly."""
    geometry = spec.geometry
    if not geometry.get('registration') or not geometry.get('fusion_report'):
        raise ValueError('Observation ranking requires a fused RGB-D scene with registration and capture provenance')
    report_path = Path(geometry['fusion_report'])
    if digest(report_path) != geometry['fusion_report_sha256']:
        raise ValueError('Fusion report changed')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    registration_path = Path(geometry['registration'])
    registration = json.loads(registration_path.read_text(encoding='utf-8'))
    captures, matrices = registration['views'], registration['T_view_camera_table']
    if len(captures) != len(matrices) or len(captures) != len(report['source_capture_sha256']) or not captures:
        raise ValueError('Inconsistent registered views')
    sources = {str(report_path): digest(report_path), str(registration_path): digest(registration_path)}
    views = []
    for capture, matrix, hashes in zip(captures, matrices, report['source_capture_sha256']):
        folder = Path(capture)
        for filename in ('depth_m.npy', 'report.json'):
            path = folder/filename
            if digest(path) != hashes[filename]:
                raise ValueError(f'Capture changed: {path}')
            sources[str(path)] = hashes[filename]
        metadata = json.loads((folder/'report.json').read_text(encoding='utf-8'))
        depth = np.load(folder/'depth_m.npy', allow_pickle=False)
        if metadata.get('depth_unit') != 'm' or depth.ndim != 2:
            raise ValueError('Expected aligned depth in metres')
        intrinsic = metadata['aligned_depth_intrinsic']
        if depth.shape != (intrinsic['height'], intrinsic['width']):
            raise ValueError('Aligned depth and intrinsics differ')
        matrix = np.asarray(matrix, float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1])
                or not np.allclose(matrix[:3, :3].T@matrix[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(matrix[:3, :3]) < .99):
            raise ValueError('Invalid rigid camera transform')
        count_path = folder/'valid_count.npy'
        if count_path.exists():
            count = np.load(count_path, allow_pickle=False)
            frames = metadata['quality']['frames_used']
            if frames <= 0 or count.shape != depth.shape or not np.isfinite(count).all() or np.any((count < 0) | (count > frames)):
                raise ValueError('Invalid temporal valid counts')
            availability = count.astype(float)/frames
            sources[str(count_path)] = digest(count_path)
        else:
            # No temporal stability claim can be made from a single saved image.
            availability = np.ones_like(depth, dtype=float)
        views.append(dict(depth=depth, availability=availability, intrinsic=intrinsic,
                          T_camera_table=matrix, temporal_counts_available=count_path.exists()))
    return views, sources


def apply_ranking(candidates, spec, options, out):
    began = time.perf_counter()
    settings(options)
    views, sources = load_views(spec)
    points, _, labels = load_measured_ply(spec.data['pointcloud_path'], include_labels=True)
    result, diagnostics = {}, {}
    for name, rows in candidates.items():
        target = points[labels == spec.geometry['objects'][name]['visual_label']]
        if not len(target):
            raise ValueError(f'No measured points for {name}')
        result[name] = rank_candidates(rows, target, spec.offset, views, options)
        diagnostics[name] = [{k: r[k] for k in ('candidate_id', 'score', 'selection_score', 'observation')}
                             for r in result[name]]
    report = dict(method='local_rgbd_evidence_v1', settings=settings(options),
                  source_sha256=sources, scene_fingerprint=spec.fingerprint,
                  temporal_counts_available=[v['temporal_counts_available'] for v in views],
                  elapsed_seconds=time.perf_counter()-began, objects=diagnostics,
                  limitations='Initial observations only; contact and envelope approximations; valid count is availability, not depth variance; scores are not success probabilities.')
    (Path(out)/'observation_ranking.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return result
