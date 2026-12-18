"""Passive labels for DISeR scenes, using only an already captured observation.

Auxiliary failures leave the six RGB views, calibration and vehicle target intact.
Lane validity is deliberately conservative. Positives need observed RoadLines.
Negatives need fully observed, buffered Sidewalk/Terrain ground interiors.
Road pixels never certify missing paint. Unsupported cells remain unknown.
"""

import cv2
import numpy as np

from av_rig_design.simulation.labels import (
    build_vehicle_bev,
    dataset_signal_visibility,
    resolve_dataset_signal,
    signal_visibility,
)


BEV = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)
OPTICAL_FROM_CARLA = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                               [1., 0., 0., 0.], [0., 0., 0., 1.]])
RH_TO_CARLA = np.diag([1., -1., 1., 1.])


def _pose(value, name):
    pose = np.asarray(value, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5, rtol=0)):
        raise ValueError(f'{name} must be a finite rigid 4x4 pose')
    return pose


def validate_camera_geometry(intrinsics, extrinsics, camera_ego_poses_carla,
                             width, height, fovs):
    """Check six matched measured cameras, without assigning camera names.

    E maps ego x-forward/y-left/z-up to optical x-right/y-down/z-forward.
    Physical camera identity must additionally match the owner's named rig.
    """
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    poses = np.asarray(camera_ego_poses_carla, dtype=np.float64)
    fovs = np.asarray(fovs, dtype=np.float64)
    if (intrinsics.shape != (6, 3, 3) or extrinsics.shape != (6, 4, 4)
            or poses.shape != (6, 4, 4) or fovs.shape != (6,)
            or width <= 0 or height <= 0 or not np.isfinite(fovs).all()
            or not ((fovs > 0) & (fovs < 180)).all()):
        raise ValueError('Expected six cameras with valid image dimensions and FoVs')
    for K, E, pose, fov in zip(intrinsics, extrinsics, poses, fovs):
        pose = _pose(pose, 'camera-to-ego')
        E = _pose(E, 'optical-from-ego')
        focal = width / (2 * np.tan(np.radians(fov) / 2))
        expected_K = [[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]]
        expected_E = OPTICAL_FROM_CARLA @ np.linalg.inv(pose) @ RH_TO_CARLA
        if not np.allclose(K, expected_K, rtol=0, atol=1e-4):
            raise ValueError('Camera intrinsics disagree with measured dimensions/FoV')
        if not np.allclose(E, expected_E, rtol=0, atol=1e-5):
            raise ValueError('Camera extrinsics disagree with the measured camera pose')


def released_vehicle_bev(boxes):
    """Preserve the actual released rasterizer as an explicitly named reference."""
    from cross_view_transformer.data.carla_dataset import CarlaBEV2
    from cross_view_transformer.data.tools import gen_dx_bx

    dataset = object.__new__(CarlaBEV2)
    dx, bx, nx = gen_dx_bx([-50, 50, .5], [-50, 50, .5], [-10, 10, 20])
    dataset.dx, dataset.bx, dataset.nx = dx.numpy(), bx.numpy(), nx.numpy()
    mask, _ = dataset.get_binimg(np.asarray(boxes), 'unused', pts_occlusion_filter=0)
    return mask.numpy().astype(np.uint8)


def corrected_vehicle_bev(boxes):
    """Filled bottom footprint in the released CVT view: up is physical forward."""
    return build_vehicle_bev(boxes, BEV)[0]


def released_vehicle_reference(boxes):
    """Keep a literal diagnostic raster when possible and record float-pose repairs."""
    try:
        return released_vehicle_bev(boxes), dict(status='literal')
    except ValueError as error:
        if 'orthogonal' not in str(error):
            raise
        diagnostic = dict(original_error=str(error), status='unavailable')
    repaired = np.array(boxes, dtype=np.float64, copy=True)
    # Columns follow CARLA's eight corner identities, starting at (+x,+y,-z).
    signs = np.array([[1,-1,-1,1,1,-1,-1,1], [1,1,-1,-1,1,1,-1,-1],
                      [-1,-1,-1,-1,1,1,1,1]])
    max_delta = max_residual = 0.
    for box in repaired:
        xyz = box[:3]
        edges = np.column_stack([xyz[:,0]-xyz[:,1], xyz[:,1]-xyz[:,2], xyz[:,4]-xyz[:,0]])
        size = np.linalg.norm(edges, axis=0)
        if not np.all(np.isfinite(size) & (size > 0)):
            return np.empty(0, np.uint8), diagnostic
        axes = edges / size
        residual = float(np.abs(axes.T @ axes - np.eye(3)).max())
        max_residual = max(max_residual, residual)
        if residual > 1e-5 or np.linalg.det(axes) <= 0:
            return np.empty(0, np.uint8), dict(diagnostic, axis_residual=residual)
        u, _, vh = np.linalg.svd(axes)
        center = (xyz[:,4] + xyz[:,2]) / 2
        exact = center[:,None] + (u @ vh) @ (size[:,None] * signs / 2)
        max_delta = max(max_delta, float(np.linalg.norm(exact - xyz, axis=0).max()))
        if max_delta > 1e-5:
            return np.empty(0, np.uint8), dict(diagnostic, max_corner_delta_m=max_delta)
        xyz[:] = exact
    return released_vehicle_bev(repaired), dict(diagnostic, status='rounded_pose_reference',
        max_axis_residual=max_residual, max_corner_delta_m=max_delta)


def _ground_cell_observed(row, column, plane, semantic, depth, tag, K, ego_from_teacher):
    """Verify all source pixel centers covering one complete fitted ground cell."""
    a, b, c = plane
    x, y = (100 - row) * .5, (column - 100) * .5
    corners_xy = np.array([[x + dx, y + dy] for dx, dy in
                           ((-.25, -.25), (-.25, .25), (.25, .25), (.25, -.25))])
    corners_z = a * corners_xy[:, 0] + b * corners_xy[:, 1] + c
    if not (np.abs(corners_z) <= .75).all():
        return None
    corners = np.column_stack([corners_xy, corners_z, np.ones(4)])
    camera = OPTICAL_FROM_CARLA @ np.linalg.inv(ego_from_teacher) @ corners.T
    height, width = semantic.shape
    if not (camera[2] > 0).all():
        return None
    pixels = K @ camera[:3]
    pixels = pixels[:2] / pixels[2]
    if not ((pixels[0] >= 0) & (pixels[0] <= width)
            & (pixels[1] >= 0) & (pixels[1] <= height)).all():
        return None
    u0, v0 = np.maximum(np.floor(pixels.min(axis=1)).astype(int), [0, 0])
    u1, v1 = np.minimum(np.ceil(pixels.max(axis=1)).astype(int), [width - 1, height - 1])
    u, v = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    rays = ego_from_teacher[:3, :3] @ OPTICAL_FROM_CARLA[:3, :3].T @ np.linalg.inv(K)
    rays = rays @ np.vstack([u.ravel() + .5, v.ravel() + .5, np.ones(u.size)])
    origin = ego_from_teacher[:3, 3]
    denominator = rays[2] - a * rays[0] - b * rays[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = (c + a * origin[0] + b * origin[1] - origin[2]) / denominator
    points = origin[:, None] + rays * distance
    inside = (np.isfinite(distance) & (distance > 0)
              & (np.abs(points[0] - x) <= .25 + 1e-8) & (np.abs(points[1] - y) <= .25 + 1e-8))
    if int(inside.sum()) < 9:
        return None
    u, v = u.ravel()[inside], v.ravel()[inside]
    measured = depth[v, u]
    residual = np.abs(measured - distance[inside]) * np.linalg.norm(rays[:, inside], axis=0)
    if not ((semantic[v, u] == tag) & np.isfinite(measured) & (measured > 0)
            & (measured < 999) & (residual <= .05)).all():
        return None
    # Sparse or oblique rays cannot establish full-cell support.
    px, py = points[:2, inside]
    if any(not ((np.sign(px - x) == sx) & (np.sign(py - y) == sy)).any()
           for sx in (-1, 1) for sy in (-1, 1)):
        return None
    mid = len(u) // 2
    return dict(row=int(row), column=int(column), source_u=int(u[mid]), source_v=int(v[mid]),
                semantic_id=int(tag), depth_m=float(measured[mid]),
                supported_source_pixels=int(len(u)), max_ray_error_m=float(residual.max()),
                plane_z_equals_ax_by_c=[float(a), float(b), float(c)])


def _ground_negatives(teacher, ego_to_world, lane):
    """Fit low-slope observed ground, verify whole cells, then buffer boundaries.

    Local planes come from raw depth, never from a map road polygon. Every
    pixel-center ray through the cell must carry the same allowed non-road
    ground class and agree with its plane. A further 0.5 m cell buffer removes
    class/paint/occlusion boundaries. No Road class is eligible.
    """
    semantic = np.asarray(teacher['semantic'])
    depth = np.asarray(teacher['depth_m'], dtype=np.float64)
    K = np.asarray(teacher['intrinsics'], dtype=np.float64)
    ego_from_teacher = np.linalg.inv(ego_to_world) @ np.asarray(teacher['sensor_to_world'])
    negative = np.zeros((200, 200), bool)
    protocol = dict(version=2, allowed_classes=['Sidewalk', 'Terrain'], min_source_pixels=9,
                    max_slope_degrees=10., max_abs_height_ego_m=.75, max_fit_error_m=.03,
                    max_ray_error_m=.05, buffer_cells=1, buffer_m=.5,
                    rule='All projected pixel centers and complete corners agree with one low-slope non-road ground plane',
                    review_status='requires_native_rgb_semantic_depth_review',
                    limitation='Observed-surface support cannot certify a completely hidden stacked roadway layer',
                    observed_road_column_rule='Any depth-observed Road or RoadLines in a collapsed cell vetoes negative support and its existing 0.5m buffer')
    counts = {}
    tags = teacher.get('nonpaint_ground_tags', {})
    road_columns = np.zeros((200, 200), np.uint8)
    if tags:
        # Ground support at one height cannot certify a vertically collapsed
        # lane column when another observed layer is Road or RoadLines.
        road_tag = int(teacher['road_tag'])
        road_or_paint = (semantic == road_tag) | (semantic == int(teacher['roadline_tag']))
        v, u = np.nonzero(road_or_paint & np.isfinite(depth) & (depth > 0) & (depth < 999))
        rays = np.linalg.inv(K) @ np.vstack([u + .5, v + .5, np.ones(len(u))])
        points = ego_from_teacher @ OPTICAL_FROM_CARLA.T @ np.vstack([rays * depth[v, u], np.ones(len(u))])
        columns = np.floor(100 + 2 * points[1] + .5)
        rows = np.floor(100 - 2 * points[0] + .5)
        inside = ((rows >= 0) & (rows < 200) & (columns >= 0) & (columns < 200))
        road_columns[rows[inside].astype(int), columns[inside].astype(int)] = 1
    buffered_road_columns = cv2.dilate(road_columns, np.ones((3, 3), np.uint8)).astype(bool)
    for name in ('Sidewalk', 'Terrain'):
        if name not in tags:
            continue
        tag = int(tags[name])
        # A caller may not relabel RoadLines as a supposedly safe ground class.
        if tag == int(teacher['roadline_tag']) or tag == teacher.get('road_tag'):
            raise ValueError('Nonpaint ground class conflicts with Road or RoadLines')
        v, u = np.nonzero((semantic == tag) & np.isfinite(depth) & (depth > 0) & (depth < 999))
        rays = np.linalg.inv(K) @ np.vstack([u + .5, v + .5, np.ones(len(u))])
        points = ego_from_teacher @ OPTICAL_FROM_CARLA.T @ np.vstack([rays * depth[v, u], np.ones(len(u))])
        columns = np.floor(100 + 2 * points[1] + .5)
        rows = np.floor(100 - 2 * points[0] + .5)
        inside = ((rows >= 0) & (rows < 200) & (columns >= 0) & (columns < 200)
                  & (np.abs(points[2]) <= .75))
        row, column = rows[inside].astype(int), columns[inside].astype(int)
        ids = row * 200 + column
        x = points[0, inside] - (100 - row) * .5
        y = points[1, inside] - (column - 100) * .5
        z = points[2, inside]
        n = np.bincount(ids, minlength=40000)
        safe_n = np.maximum(n, 1)
        means = [np.bincount(ids, weights=value, minlength=40000) / safe_n for value in (x, y, z)]
        mx, my, mz = means
        xx, yy, xy, xz, yz = [np.bincount(ids, weights=value, minlength=40000) / safe_n
                              for value in (x*x, y*y, x*y, x*z, y*z)]
        xx, yy, xy, xz, yz = xx-mx*mx, yy-my*my, xy-mx*my, xz-mx*mz, yz-my*mz
        determinant = xx * yy - xy * xy
        candidate = (n >= 9) & (determinant > 1e-6)
        a, b = np.zeros(40000), np.zeros(40000)
        a[candidate] = (xz[candidate] * yy[candidate] - yz[candidate] * xy[candidate]) / determinant[candidate]
        b[candidate] = (yz[candidate] * xx[candidate] - xz[candidate] * xy[candidate]) / determinant[candidate]
        local_c = mz - a * mx - b * my
        max_error = np.zeros(40000)
        np.maximum.at(max_error, ids, np.abs(z - a[ids] * x - b[ids] * y - local_c[ids]))
        candidate &= (a*a + b*b <= np.tan(np.radians(10.))**2) & (max_error <= .03)
        observed = np.zeros((200, 200), np.uint8)
        witnesses = {}
        for identifier in np.flatnonzero(candidate):
            r, c = divmod(int(identifier), 200)
            plane = (a[identifier], b[identifier], local_c[identifier]
                     - a[identifier] * (100-r)*.5 - b[identifier] * (c-100)*.5)
            witness = _ground_cell_observed(r, c, plane, semantic, depth, tag, K, ego_from_teacher)
            if witness is not None:
                observed[r, c] = 1
                witnesses[(r, c)] = witness
        supported = cv2.erode(observed, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT,
                              borderValue=0).astype(bool)
        supported &= ~cv2.dilate(lane[0], np.ones((3, 3), np.uint8)).astype(bool)
        vetoed = int((supported & buffered_road_columns).sum())
        supported &= ~buffered_road_columns
        negative |= supported
        cells = np.argwhere(supported)
        first = witnesses[tuple(cells[0])] if len(cells) else None
        counts[name] = dict(semantic_id=tag, observed_ground_pixels=int(len(u)),
                           plane_candidate_cells=int(candidate.sum()), whole_cell_supported=int(observed.sum()),
                           road_column_vetoed_cells=vetoed,
                           retained_negative_cells=int(supported.sum()), witness=first)
    return negative, dict(protocol=protocol, classes=counts,
                          observed_road_or_paint_columns=int(road_columns.sum()),
                          buffered_road_or_paint_columns=int(buffered_road_columns.sum()),
                          missing_classes=[name for name in ('Sidewalk', 'Terrain') if name not in tags])


def _lane_from_teacher(teacher, ego_to_world, frame):
    """Backproject observed paint depth, retaining slopes without a flat plane.

    CARLA's raw depth is optical-z. No ray is extended through an occluder and
    no road polygon or unsupported semantic background becomes a negative.
    """
    if any(teacher[name] != frame for name in ('frame', 'rgb_frame', 'semantic_frame', 'depth_frame')):
        raise ValueError('Lane teacher modalities do not match the RGB snapshot frame')
    if teacher['depth_convention'] != 'optical_z':
        raise ValueError('Lane teacher requires recorded optical-z depth')
    semantic = np.asarray(teacher['semantic'])
    depth = np.asarray(teacher['depth_m'], dtype=np.float64)
    K = np.asarray(teacher['intrinsics'], dtype=np.float64)
    if (semantic.ndim != 2 or not np.issubdtype(semantic.dtype, np.integer)
            or depth.shape != semantic.shape or K.shape != (3, 3)
            or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0., 0., 1.])):
        raise ValueError('Lane teacher has invalid semantic/depth/calibration arrays')
    teacher_pose = _pose(teacher['sensor_to_world'], 'teacher-to-world')
    ego_pose = _pose(ego_to_world, 'ego-to-world')
    paint = semantic == int(teacher['roadline_tag'])
    v, u = np.nonzero(paint & np.isfinite(depth) & (depth > 0) & (depth < 999))
    rays = np.linalg.inv(K) @ np.vstack([u + .5, v + .5, np.ones(len(u))])
    # Optical axes are converted once, then actual depth points enter CARLA ego.
    points = np.vstack([rays * depth[v, u], np.ones(len(u))])
    ego_points = np.linalg.inv(ego_pose) @ teacher_pose @ OPTICAL_FROM_CARLA.T @ points
    columns = np.floor(100 + 2 * ego_points[1] + .5)
    rows = np.floor(100 - 2 * ego_points[0] + .5)
    inside = np.isfinite(rows + columns) & (rows >= 0) & (rows < 200) & (columns >= 0) & (columns < 200)
    lane = np.zeros((1, 200, 200), dtype=np.uint8)
    lane[0, rows[inside].astype(int), columns[inside].astype(int)] = 1
    try:
        negative, ground_evidence = _ground_negatives(teacher, ego_pose, lane)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        negative = np.zeros((200, 200), bool)
        ground_evidence = dict(status='unavailable', reason='invalid_ground_evidence', error=str(error))
    valid = lane.astype(bool) | negative[None]
    if lane.any():
        reason = 'depth_observed_paint'
    elif negative.any():
        reason = 'nonroad_ground_supported'
    else:
        reason = 'no_roadlines_in_teacher' if not paint.any() else 'paint_depth_unusable_or_outside_bev'
    evidence = dict(status='paint_and_supported_ground' if negative.any() else 'observed_paint_only', reason=reason,
                    source='same_frame_carla_roadlines_and_depth',
                    source_frame=int(frame), source_paint_pixels=int(paint.sum()),
                    valid_depth_paint_pixels=int(len(u)), paint_pixels_in_bev=int(inside.sum()),
                    paint_cells=int(lane.sum()), known_negative_cells=int(negative.sum()),
                    unknown_cells=int((~valid).sum()), negative_review_available=False,
                    ground_negatives=ground_evidence,
                    validity_rule='Observed RoadLines positives and strictly supported buffered non-road ground negatives; all other cells unknown',
                    coordinate_contract='200x200 cells, 0.5m, row=100-2*x_forward, column=100+2*y_right',
                    limitation='Roadway negatives remain unknown; non-road ground support is not complete lane coverage')
    return lane, valid, evidence


def strict_lane_from_teacher(teacher, ego_to_world, frame):
    """Admit native B+C lane supervision for arbitrary-road PPO observations.

    Reuse the historical rasterizer without its optional-task failure masking.
    The nadir teacher is independent of the candidate RGB rig. Its semantic and
    depth arrays are supervision evidence, never policy or PM prediction inputs.
    Empty known support is a valid observation and must not resample the scene.
    """
    # Require complete native evidence before constructing same-frame targets.
    required = ('rgb', 'semantic', 'depth_m', 'intrinsics', 'sensor_to_world',
                'frame', 'rgb_frame', 'semantic_frame', 'depth_frame',
                'depth_convention', 'roadline_tag', 'road_tag', 'nonpaint_ground_tags')
    if not isinstance(teacher, dict) or any(key not in teacher for key in required):
        raise ValueError('Arbitrary-road lane teacher is missing native capture evidence')
    semantic = np.asarray(teacher['semantic'])
    if np.asarray(teacher['rgb']).shape != (*semantic.shape, 3):
        raise ValueError('Lane teacher RGB and semantic image dimensions differ')
    tags = teacher['nonpaint_ground_tags']
    if (not isinstance(tags, dict) or set(tags) != {'Sidewalk', 'Terrain'}
            or any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                   for value in (*tags.values(), teacher['road_tag'], teacher['roadline_tag']))
            or len(set((*tags.values(), teacher['road_tag'], teacher['roadline_tag']))) != 4):
        raise ValueError('Lane teacher requires distinct native Road, RoadLines, Sidewalk and Terrain IDs')
    lane, valid, evidence = _lane_from_teacher(teacher, ego_to_world, frame)
    ground = evidence['ground_negatives']
    if ground.get('status') == 'unavailable' or ground.get('missing_classes'):
        raise ValueError(f"Invalid native lane-negative evidence: {ground}")
    # Keep the B+C target definition and unknown support exactly unchanged.
    if (lane.shape != (1, 200, 200) or valid.shape != lane.shape
            or lane.dtype != np.uint8 or valid.dtype != bool
            or np.any(lane.astype(bool) & ~valid)):
        raise ValueError('Native lane target violates the shared BEV contract')
    return lane, valid, evidence


def _state(value):
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value) if value in (0, 1, 2) else -1
    return {'red': 0, 'yellow': 1, 'green': 2}.get(str(value).split('.')[-1].lower(), -1)


def _visibility(observation, auxiliary, light, frame):
    boxes = light.get('head_boxes_world_carla', [])
    checks = []
    images = np.asarray(observation['image'])
    height, width = images.shape[-2:]
    semantic, depth = auxiliary.get('rig_semantic'), auxiliary.get('rig_depth_m')
    aux_frames = np.asarray(auxiliary.get('rig_annotation_frame_ids', []))
    complete = (semantic is not None and depth is not None and 'traffic_light_tag' in auxiliary
                and np.asarray(semantic).shape == np.asarray(depth).shape == (6, height, width)
                and aux_frames.shape == (6,) and np.all(aux_frames == frame))
    for i, (K, E) in enumerate(zip(observation['intrinsics'], observation['extrinsics'])):
        if not len(boxes):
            checks.append(dict(visible=None, visibility_valid=False, reason='missing_head_bounds'))
        elif complete:
            checks.append(dataset_signal_visibility(boxes, K, E, observation['ego_world_pose_carla'],
                semantic[i], depth[i], int(auxiliary['traffic_light_tag'])))
        else:
            projection = signal_visibility(boxes, K, E, observation['ego_world_pose_carla'], width, height)
            outside = not projection['in_fov']
            checks.append(dict(projection, visible=False if outside else None, visibility_valid=outside,
                reason='all_governing_heads_outside_image' if outside else 'same_frame_semantic_depth_unavailable'))
    return checks


def _pre_fork_signal(path, lights, unresolved, ego_pose):
    """Accept a measured stop on the unique incoming lane before a verified fork."""
    # A missing terminus cannot establish absence or select a successor at the fork.
    distances = np.asarray([point['distance_m'] for point in path], dtype=float)
    if (len(path) < 2 or distances[0] != 0. or not np.allclose(np.diff(distances), .5, rtol=0, atol=1e-6)
            or any(not np.isfinite(point.get('s_m', np.nan)) for point in path)):
        return unresolved
    # Apply the normal lane-ID, 3D tolerance and closest-controller tie checks to this prefix.
    candidate = resolve_dataset_signal(path, lights, path_complete=True, inventory_complete=True)
    if candidate['status'] != 'unique':
        return unresolved
    # Bracket the actual stop in road-s between two measured points on its own lane.
    # This excludes passed stops, stops across the fork and tolerance matches beyond 40 m.
    keys = ('road_id', 'section_id', 'lane_id')
    xyz = ('x', 'y', 'z')
    nearest = {}
    for light in lights:
        for stop in light.get('stop_waypoints', []):
            for left, right in zip(path, path[1:]):
                if not all(left[k] == stop[k] == right[k] for k in keys):
                    continue
                span = right['s_m'] - left['s_m']
                if span == 0 or not np.isfinite(stop.get('s_m', np.nan)):
                    continue
                fraction = (stop['s_m'] - left['s_m']) / span
                if not 0 <= fraction <= 1:
                    continue
                station = left['distance_m'] + fraction * (right['distance_m'] - left['distance_m'])
                if not 0 < station <= 40.:
                    continue
                first = np.asarray([left[k] for k in xyz])
                point = first + fraction * (np.asarray([right[k] for k in xyz]) - first)
                stop_xyz = np.asarray([stop[k] for k in xyz])
                if np.linalg.norm(point - stop_xyz) > 1.5:
                    continue
                if station <= 1.5 and np.dot(stop_xyz - ego_pose[:3, 3], ego_pose[:3, 0]) <= 0:
                    continue
                actor = light['id']
                nearest[actor] = min(nearest.get(actor, np.inf), station)
    actor = candidate['signal_id']
    if (actor not in nearest or distances[-1] - nearest[actor] <= 1.5
            or any(d <= nearest[actor] + 1.5 for other, d in nearest.items() if other != actor)):
        return unresolved
    return dict(candidate, path_complete=False, reason='unique_stop_before_fork', path_end_reason='fork',
                stop_distance_m=float(nearest[actor]), prefix_end_distance_m=float(distances[-1]))


def annotate_observation(observation, *, pre_fork=False):
    """Return auxiliary arrays and evidence without editing the captured record.

    The simulator owner provides immutable snapshot records under ``auxiliary``.
    Missing or invalid optional evidence masks that task, never retries the scene.
    This function has no simulator object, file I/O, random draw or tick access.
    """
    frame = int(observation['frame'])
    auxiliary = observation.get('auxiliary', {})
    lane = np.zeros((1, 200, 200), dtype=np.uint8)
    arrays = dict(lane_bev=lane, lane_valid=np.zeros_like(lane, dtype=bool),
                  signal_state=np.asarray(-1, dtype=np.int64), signal_eligible=np.asarray(False))
    metadata = dict(frame=frame, lane=dict(status='unavailable', reason='no_same_frame_teacher'),
                    signal=dict(status='unresolved', signal_id=None, presence=None, presence_valid=False,
                                visibility=[], reason='no_complete_association_evidence'))
    errors = (KeyError, TypeError, ValueError, np.linalg.LinAlgError)
    if auxiliary.get('teacher') is not None:
        try:
            arrays['lane_bev'], arrays['lane_valid'], metadata['lane'] = _lane_from_teacher(
                auxiliary['teacher'], observation['ego_world_pose_carla'], frame)
        except errors as error:
            metadata['lane'] = dict(status='unavailable', reason='invalid_teacher_evidence', error=str(error))
    try:
        association = resolve_dataset_signal(auxiliary.get('ego_path', []), auxiliary.get('light_records', []),
            path_complete=bool(auxiliary.get('path_complete', False)),
            inventory_complete=bool(auxiliary.get('inventory_complete', False)))
        if (pre_fork and auxiliary.get('path_end_reason') == 'fork'
                and auxiliary.get('path_complete') is False and auxiliary.get('inventory_complete') is True):
            association = _pre_fork_signal(auxiliary.get('ego_path', []), auxiliary.get('light_records', []),
                                           association, _pose(observation['ego_world_pose_carla'], 'ego-to-world'))
        # Spatial waypoint matching has a tolerance. It must not label a stop
        # already behind the moving ego merely because it is still close by.
        if association['status'] == 'unique' and association['stop_distance_m'] <= 1.5:
            selected = next(light for light in auxiliary['light_records'] if light['id'] == association['signal_id'])
            ego = _pose(observation['ego_world_pose_carla'], 'ego-to-world')
            stops = [np.asarray([stop[k] for k in ('x', 'y', 'z')], dtype=float)
                     for stop in selected.get('stop_waypoints', [])]
            nearby = [stop for stop in stops if np.linalg.norm(stop - ego[:3, 3]) <= 1.5]
            if nearby and all(np.dot(stop - ego[:3, 3], ego[:3, 0]) < -1e-6 for stop in nearby):
                association = dict(association, status='unresolved', signal_id=None,
                                   reason='matching_stop_already_behind_snapshot_ego')
        status = association['status']
        signal = dict(association, presence=False if status == 'absent' else (True if status == 'unique' else None),
                      presence_valid=status in ('absent', 'unique'), visibility=[])
        metadata['signal'] = signal
        if status == 'unique':
            light = next(light for light in auxiliary['light_records'] if light['id'] == association['signal_id'])
            state = _state(light.get('state')) if light.get('state_frame') == frame else -1
            arrays['signal_state'] = np.asarray(state, dtype=np.int64)
            arrays['signal_eligible'] = np.asarray(state >= 0)
            signal.update(observed_state=str(light.get('state')), state_frame=light.get('state_frame'),
                          state_valid=state >= 0, state_reason='supported_same_frame_state' if state >= 0 else 'missing_stale_or_unsupported_state')
            try:
                signal['visibility'] = _visibility(observation, auxiliary, light, frame)
            except errors as error:
                signal.update(visibility=[], visibility_error=str(error))
    except errors as error:
        metadata['signal'] = dict(status='unresolved', signal_id=None, presence=None, presence_valid=False,
                                  visibility=[], reason='invalid_association_evidence', error=str(error))
    return arrays, metadata
