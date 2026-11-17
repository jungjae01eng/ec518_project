"""Pure label geometry for the bounded intersection pilot; no simulator/model I/O.

CARLA's left-handed coordinates are x-forward/y-right/z-up. Model calibration
uses right-handed ego x-forward/y-left/z-up and optical x-right/y-down/z-forward.
BEV rows decrease forward and columns increase to ego's right. Semantic teacher
outputs remain candidates for visual review, with unknown cells marked invalid.
"""

import hashlib
import json
from itertools import combinations
from numbers import Integral
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _grid(bev):
    """Keep vehicle and lane targets on the same fixed metric grid."""
    expected = dict(height=200, width=200, h_meters=100.0, w_meters=100.0, offset=0.0)
    _require(all(bev.get(key) == value for key, value in expected.items()),
             'Vehicle and lane labels require the unchanged 200x200, 0.5m grid')
    return expected


def _pose(value, name):
    """Check a rigid 4x4 transform with translation in meters."""
    value = np.asarray(value, dtype=np.float64)
    _require(value.shape == (4, 4) and np.isfinite(value).all(), f'Invalid {name}')
    _require(np.allclose(value[3], [0, 0, 0, 1], atol=1e-8, rtol=0), f'Invalid {name} last row')
    rotation = value[:3, :3]
    _require(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
             and np.isclose(np.linalg.det(rotation), 1, atol=1e-5), f'Invalid {name} rotation')
    return value


def canonical_opendrive_sha256(text):
    """Fingerprint complete OpenDRIVE XML using xml-c14n-strip-text-v1."""
    _require(ET.fromstring(text).tag == 'OpenDRIVE', 'Expected OpenDRIVE XML')
    canonical = ET.canonicalize(xml_data=text, strip_text=True)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def load_plan(path):
    """Validate one small training-pilot YAML against the installed map asset."""
    # Check the fixed pilot scope and camera settings before reading map data.
    plan = yaml.safe_load(Path(path).read_text())
    required = {'schema_version', 'scope', 'map', 'partitions', 'scene', 'camera',
                'signal_states', 'bev', 'paint_teacher', 'out_of_view', 'timeout'}
    _require(isinstance(plan, dict) and required.issubset(plan), 'Incomplete label plan')
    _require(plan['schema_version'] == 1 and plan['scope'] == 'bounded_training_label_pilot', 'Unsupported plan')
    _grid(plan['bev'])
    _require(plan['signal_states'] == ['Red', 'Yellow', 'Green'], 'Pilot requires exactly R/Y/G')
    camera = plan['camera']
    _require((camera['width'], camera['height']) == (400, 224) and camera['roll'] == 0,
             'Preserve 224x400 RGB and zero camera roll')
    _require(np.isfinite([camera[key] for key in ('x', 'y', 'z', 'pitch', 'yaw', 'fov')]).all()
             and 50 <= camera['fov'] <= 120, 'Invalid camera configuration')
    # Pin the complete map so junction IDs identify the intended physical layout.
    map_config, partitions, scene = plan['map'], plan['partitions'], plan['scene']
    _require(map_config['name'] == 'Town01' and map_config['server_version'] == '0.9.15'
             and map_config['fingerprint_algorithm'] == 'xml-c14n-strip-text-v1', 'Unexpected pilot map')
    asset = Path(__file__).resolve().parents[2] / map_config['opendrive_path']
    text = asset.read_text()
    _require(canonical_opendrive_sha256(text) == map_config['canonical_opendrive_sha256'], 'Map fingerprint differs')
    map_xml = ET.fromstring(text)
    map_junctions = {int(junction_node.get('id')): junction_node
                     for junction_node in map_xml.findall('junction')}
    # Entire intersections stay in one partition; this collector accepts train only.
    _require(set(partitions) == {'train', 'design_validation', 'test'}, 'Declare all three partitions')
    partition_ids = [set(partitions[name]) for name in ('train', 'design_validation', 'test')]
    _require(all(group and group.issubset(map_junctions) for group in partition_ids)
             and not any(partition_ids[i] & partition_ids[j]
                         for i in range(3) for j in range(i)), 'Invalid/overlapping junction IDs')
    _require(scene['split'] == 'train' and scene['junction_id'] in partition_ids[0], 'Collect only a training junction')
    # Confirm that the declared lane enters this junction at the specified s.
    approach = scene['approach']
    junction = map_junctions[scene['junction_id']]
    incoming_connections = [connection for connection in junction.findall('connection')
                            if connection.get('incomingRoad') == str(approach['road_id'])]
    _require(any(link.get('from') == str(approach['lane_id'])
                 for connection in incoming_connections for link in connection.findall('laneLink')),
             'Approach road/lane does not enter the declared junction')
    _require(approach['lane_id'] != 0 and np.isfinite(approach['s_m']), 'Invalid approach')
    road = next(road_node for road_node in map_xml.findall('road')
                if road_node.get('id') == str(approach['road_id']))
    lane_sections = road.findall('./lanes/laneSection')
    section_id = approach['section_id']
    _require(isinstance(section_id, int) and 0 <= section_id < len(lane_sections), 'Invalid approach section')
    section_end_s = (float(lane_sections[section_id + 1].get('s'))
                     if section_id + 1 < len(lane_sections) else float(road.get('length')))
    _require(float(lane_sections[section_id].get('s')) <= approach['s_m'] < section_end_s,
             'Approach s is outside its lane section')
    # Keep annotation capture bounded; a config flag cannot approve paint quality.
    _require(plan['timeout'] > 0 and plan['paint_teacher']['width'] > 0
             and plan['paint_teacher']['height'] > 0, 'Invalid capture bounds')
    _require('paint_accepted' not in plan['paint_teacher'], 'Paint acceptance requires rendered review, not a flag')
    _require(plan['paint_teacher']['depth_convention'] in ('optical_z', 'ray_distance'),
             'Declare candidate depth convention')
    _require(plan['out_of_view']['train_eligible'] is False, 'The out-of-view association check is diagnostic')
    return plan


def resolve_governing_signal(approach, light_records):
    """Match the incoming lane and a stop ahead, independently of camera visibility.

    Records contain id/opendrive_id and stop_waypoints/affected_waypoints with
    road_id, section_id, lane_id and s or s_m. Same-group membership alone does
    not establish equivalent controllers; multiple matching actors are rejected.
    """
    approach_lane = tuple(int(approach[key]) for key in ('road_id', 'section_id', 'lane_id'))
    _require(approach_lane[2] != 0, 'The ego approach must be a driving lane')
    # In this map, negative lanes travel toward increasing OpenDRIVE s.
    s_direction = 1 if approach_lane[2] < 0 else -1
    max_distance = float(approach.get('max_signal_distance_m', 40.0))
    _require(np.isfinite([approach['s_m'], max_distance]).all() and max_distance > 0,
             'Invalid signal search bounds')
    # Match lane identity and a stop ahead, never a light's image position.
    matching_lights = {}
    for light in light_records:
        for waypoint in light.get('stop_waypoints', []) + light.get('affected_waypoints', []):
            if tuple(int(waypoint[key]) for key in ('road_id', 'section_id', 'lane_id')) != approach_lane:
                continue
            distance_ahead = s_direction * (float(waypoint.get('s_m', waypoint.get('s'))) - approach['s_m'])
            if 0 <= distance_ahead <= max_distance:
                matching_lights[light['id']] = light
    # Multiple candidates are ambiguous, even when their actor group is the same.
    _require(len(matching_lights) == 1, f'Expected one governing controller, found {len(matching_lights)}')
    return next(iter(matching_lights.values()))


def build_vehicle_bev(boxes_ego_carla, bev):
    """Rasterize inherited bottom corners/rounding without importing the PM.

    boxes has shape N,4,8 in CARLA ego coordinates, with bottom corners 0..3.
    This is the direct coordinate form of CARLAEnv._boxes_to_bev: row=100-2x,
    column=100+2y. Polygon boundaries use the same OpenCV fill convention.
    """
    _grid(bev)
    vehicle_mask = np.zeros((200, 200), dtype=np.uint8)
    boxes = np.asarray(boxes_ego_carla, dtype=np.float64)
    if boxes.size:
        _require(boxes.ndim == 3 and boxes.shape[1:] == (4, 8) and np.isfinite(boxes).all(), 'Invalid vehicle corners')
        _require(np.allclose(boxes[:, 3], 1), 'Vehicle corners must be homogeneous points')
        # Use the inherited bottom face, nearest pixel rounding and filled edges.
        for box in boxes:
            pixels = np.rint(np.column_stack([
                100 + 2 * box[1, :4], 100 - 2 * box[0, :4]
            ])).astype(np.int32)
            cv2.fillPoly(vehicle_mask, [pixels], 1)
    return vehicle_mask[None, None]


def signal_visibility(light_boxes_world_carla, intrinsics, optical_from_ego_rh,
                      ego_to_world, width, height):
    """Test head-box/image overlap geometrically; this does not test occlusion.

    Input boxes are N,8,3 WORLD vertices: pinned CARLA get_light_boxes already
    applies component-to-world transforms, so its get_world_vertices uses identity.
    Clip at positive optical depth, then intersect each projected convex hull with
    the image rectangle. Using every vertex pair includes true edges without
    assuming a particular get_world_vertices corner order.
    """
    boxes = np.asarray(light_boxes_world_carla, dtype=np.float64)
    if boxes.shape == (8, 3):
        boxes = boxes[None]
    _require(boxes.ndim == 3 and boxes.shape[1:] == (8, 3) and np.isfinite(boxes).all(), 'Invalid signal head vertices')
    camera_intrinsics = np.asarray(intrinsics, dtype=np.float64)
    _require(camera_intrinsics.shape == (3, 3) and np.isfinite(camera_intrinsics).all()
             and width > 0 and height > 0, 'Invalid projection/image size')
    # Convert world CARLA points to ego RH before applying the saved calibration.
    world_to_ego_rh = np.diag([1., -1., 1., 1.]) @ np.linalg.inv(_pose(ego_to_world, 'ego pose'))
    world_to_optical = _pose(optical_from_ego_rh, 'signal camera') @ world_to_ego_rh
    image_rectangle = np.array([[0., 0.], [width, 0.], [width, height], [0., height]], dtype=np.float32)
    projected_heads, near_depth_m = [], 1e-3
    for head_vertices in boxes:
        optical_points = (world_to_optical @ np.column_stack([head_vertices, np.ones(8)]).T)[:3].T
        in_front = optical_points[:, 2] >= near_depth_m
        clipped_points = list(optical_points[in_front])
        # Keep intersections with the near plane so crossing boxes project safely.
        for first_vertex in range(8):
            for second_vertex in range(first_vertex):
                if in_front[first_vertex] != in_front[second_vertex]:
                    first_point, second_point = optical_points[first_vertex], optical_points[second_vertex]
                    clipped_points.append(
                        first_point + (near_depth_m - first_point[2])
                        / (second_point[2] - first_point[2]) * (second_point - first_point))
        projected_hull, overlap_area = [], 0.0
        if len(clipped_points) >= 3:
            # Extent overlap can be visible even when the box center is off-screen.
            homogeneous_pixels = camera_intrinsics @ np.asarray(clipped_points).T
            image_pixels = (homogeneous_pixels[:2] / homogeneous_pixels[2]).T.astype(np.float32)
            head_polygon = cv2.convexHull(image_pixels)
            if cv2.contourArea(head_polygon) > 0:
                overlap_area, _ = cv2.intersectConvexConvex(head_polygon, image_rectangle)
            projected_hull = head_polygon[:, 0].tolist()
        projected_heads.append(dict(in_fov=bool(overlap_area > 0), all_vertices_in_front=bool(in_front.all()),
                                    projected_hull_pixels=projected_hull,
                                    image_overlap_area_pixels=float(overlap_area)))
    return dict(in_fov=any(projected_head['in_fov'] for projected_head in projected_heads), heads=projected_heads,
                occlusion_checked=False, coordinate_contract='world CARLA head vertices; geometric frustum overlap only')


def _head_box_coordinates(corners):
    """Recover three orthogonal box edges from unordered world-space vertices."""
    corners = np.asarray(corners, dtype=float)
    _require(corners.shape == (8, 3) and np.isfinite(corners).all(), 'Invalid signal head vertices')
    # Three perpendicular edges leave any box corner; diagonals cannot form
    # such a triple. This avoids depending on CARLA's vertex enumeration order.
    differences = corners[1:] - corners[0]
    for edges in combinations(differences, 3):
        edges = np.asarray(edges)
        lengths = np.linalg.norm(edges, axis=1)
        if (lengths < 1e-5).any():
            continue
        axes = edges / lengths[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-3, rtol=0):
            continue
        coordinates = (corners - corners[0]) @ axes.T
        if np.all((np.abs(coordinates) < 1e-3) | (np.abs(coordinates - lengths) < 1e-3)):
            return corners[0], axes, lengths
    raise ValueError('Signal head vertices do not form a nondegenerate rigid box')


def dataset_signal_visibility(light_boxes_world_carla, intrinsics, optical_from_ego_rh,
                              ego_to_world, semantic_ids, depth_m, traffic_light_tag,
                              *, signal_present=True, depth_tolerance_m=.1):
    """Measure governing-head surface visibility, not bulb-state legibility.

    A positive needs TrafficLight semantic pixels whose raw optical-z depth
    places them inside a governing head box. A negative needs every head out
    of frame, or foreground depth across all sampled in-frame head rays.
    Subpixel heads and unmatched in-frame cases remain unknown. These are
    annotation-only inputs; neither visibility nor eligibility enters the PM.
    """
    result = dict(in_fov=False, projection_valid=True, visible=None, visibility_valid=False,
                  occlusion_checked=False, reason='no_governing_signal', heads=[],
                  definition='governing head surface visible; not guaranteed state legibility',
                  depth_tolerance_m=float(depth_tolerance_m))
    if not signal_present:
        return result
    if not len(light_boxes_world_carla):
        result.update(in_fov=None, projection_valid=False, reason='missing_head_bounds')
        return result
    semantic_ids, depth_m = np.asarray(semantic_ids), np.asarray(depth_m)
    _require(semantic_ids.ndim == 2 and depth_m.shape == semantic_ids.shape,
             'Visibility annotations require matched semantic/depth images')
    _require(np.isfinite(depth_tolerance_m) and depth_tolerance_m > 0, 'Invalid depth tolerance')
    height, width = semantic_ids.shape
    projection = signal_visibility(light_boxes_world_carla, intrinsics, optical_from_ego_rh,
                                   ego_to_world, width, height)
    result.update(projection)
    result['coordinate_contract'] = 'world CARLA head boxes; rig optical-z depth and semantic TrafficLight pixels'
    if not projection['in_fov']:
        result.update(visible=False, visibility_valid=True, reason='all_governing_heads_outside_image')
        return result
    camera_intrinsics = np.asarray(intrinsics, dtype=float)
    pixel_to_ray = np.linalg.inv(camera_intrinsics)
    world_from_optical = (_pose(ego_to_world, 'ego pose') @ np.diag([1., -1., 1., 1.])
                          @ np.linalg.inv(_pose(optical_from_ego_rh, 'optical-from-ego pose')))
    # Semantic IDs refer to all lights. Depth/world-box membership selects the
    # governing controller without confusing a different visible traffic light.
    rows, columns = np.nonzero((semantic_ids == traffic_light_tag) & np.isfinite(depth_m)
                               & (depth_m > 0) & (depth_m < 999))
    rays = pixel_to_ray @ np.vstack([columns + .5, rows + .5, np.ones(len(rows))])
    optical_points = rays * depth_m[rows, columns]
    world_points = (world_from_optical[:3, :3] @ optical_points + world_from_optical[:3, 3, None]).T
    matched_pixels, head_checks = 0, []
    for corners, projected in zip(light_boxes_world_carla, projection['heads']):
        try:
            origin, axes, lengths = _head_box_coordinates(corners)
        except ValueError:
            result.update(visible=None, visibility_valid=False, reason='unverified_head_box_geometry')
            return result
        local_points = (world_points - origin) @ axes.T
        inside = ((local_points >= -depth_tolerance_m)
                  & (local_points <= lengths + depth_tolerance_m)).all(axis=1)
        matched = int(inside.sum())
        matched_pixels += matched
        check = dict(in_fov=projected['in_fov'], matched_semantic_depth_pixels=matched,
                     sampled_head_rays=0, all_sampled_rays_occluded=False,
                     projected_hull_pixels=projected['projected_hull_pixels'])
        if projected['in_fov'] and projected['all_vertices_in_front']:
            # Test actual pixel centers inside the hull, excluding rasterization
            # boundary pixels that do not intersect the physical head box.
            hull = np.asarray(projected['projected_hull_pixels'], np.float32)
            u0, v0 = np.maximum(np.floor(hull.min(axis=0)).astype(int), [0, 0])
            u1, v1 = np.minimum(np.ceil(hull.max(axis=0)).astype(int), [width - 1, height - 1])
            tested, foreground = 0, []
            ray_origin = axes @ (world_from_optical[:3, 3] - origin)
            for v in range(v0, v1 + 1):
                for u in range(u0, u1 + 1):
                    if cv2.pointPolygonTest(hull, (u + .5, v + .5), False) < 0:
                        continue
                    direction = axes @ world_from_optical[:3, :3] @ pixel_to_ray @ [u + .5, v + .5, 1.]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        first, last = -ray_origin / direction, (lengths - ray_origin) / direction
                    near, far = np.minimum(first, last).max(), np.maximum(first, last).min()
                    if not np.isfinite(near) or far < max(near, 0):
                        continue
                    tested += 1
                    depth = depth_m[v, u]
                    foreground.append(bool(np.isfinite(depth) and 0 < depth < near - depth_tolerance_m))
            check.update(sampled_head_rays=tested,
                         all_sampled_rays_occluded=bool(tested >= 4 and all(foreground)))
        head_checks.append(check)
    result.update(heads=head_checks, matched_semantic_depth_pixels=matched_pixels,
                  traffic_light_semantic_pixels=int(len(rows)), occlusion_checked=True)
    if matched_pixels:
        result.update(visible=True, visibility_valid=True, reason='governing_head_semantic_depth_match')
    elif all(not head['in_fov'] or head['all_sampled_rays_occluded'] for head in head_checks):
        result.update(visible=False, visibility_valid=True, reason='all_in_frame_head_rays_occluded')
    else:
        result.update(visible=None, visibility_valid=False, reason='in_frame_head_unresolved_or_subpixel')
    return result


def build_lane_bev(teacher, ego_to_world, bev):
    """Project a static semantic teacher onto a declared horizontal ground plane.

    sensor_to_world is the actual CARLA sensor pose, not optical-to-world. Raw
    semantic IDs have already been decoded from BGRA's red channel by the owner.
    Pixel centers use u+0.5/v+0.5. Depth only tests ground-plane consistency;
    its optical_z/ray_distance interpretation is explicit and remains a candidate
    until rendered review. Unobserved/occluded cells have lane_valid=False.
    """
    # Validate the earlier static teacher and the current ego coordinate frame.
    _grid(bev)
    semantic_ids = np.asarray(teacher['semantic'])
    _require(semantic_ids.ndim == 2 and np.issubdtype(semantic_ids.dtype, np.integer), 'Expected integer semantic IDs')
    teacher_frames = [teacher[name] for name in ('frame', 'rgb_frame', 'semantic_frame', 'depth_frame')]
    _require(all(isinstance(f, Integral) and not isinstance(f, bool) and f >= 0 for f in teacher_frames)
             and len(set(teacher_frames)) == 1, 'Teacher modalities must share a frame')
    teacher_intrinsics = np.asarray(teacher['intrinsics'], dtype=np.float64)
    _require(teacher_intrinsics.shape == (3, 3) and np.isfinite(teacher_intrinsics).all()
             and teacher_intrinsics[0, 0] > 0 and teacher_intrinsics[1, 1] > 0
             and np.allclose(teacher_intrinsics[2], [0, 0, 1]), 'Invalid teacher intrinsics')
    teacher_to_world = _pose(teacher['sensor_to_world'], 'teacher pose')
    ego_to_world = _pose(ego_to_world, 'ego pose')
    world_to_ego = np.linalg.inv(ego_to_world)
    depth_m = teacher.get('depth_m')
    depth_convention = teacher.get('depth_convention')
    if depth_m is not None:
        depth_m = np.asarray(depth_m, dtype=np.float64)
        _require(depth_m.shape == semantic_ids.shape and depth_convention in ('optical_z', 'ray_distance'),
                 'Invalid teacher depth/convention')
    ground_z = float(teacher['ground_z'])
    max_ground_error_m = float(teacher.get('max_ground_error_m', 0.15))
    _require(np.isfinite([ground_z, max_ground_error_m]).all() and max_ground_error_m > 0, 'Invalid ground-plane bounds')
    # Optical rays use right/down/forward; CARLA sensor rays use forward/right/up.
    optical_to_carla = np.array([[0., 0., 1.], [1., 0., 0.], [0., -1., 0.]])
    pixel_to_world_ray = teacher_to_world[:3, :3] @ optical_to_carla @ np.linalg.inv(teacher_intrinsics)
    teacher_origin_world = teacher_to_world[:3, 3, None]
    lane_mask = np.zeros((200, 200), dtype=np.uint8)
    expected_sample_count = np.zeros((200, 200), dtype=np.int32)
    ground_sample_count = np.zeros_like(expected_sample_count)
    observed_paint_pixels, max_paint_height_error_m = 0, 0.0
    teacher_height, teacher_width = semantic_ids.shape

    # Chunk rows so the high-resolution teacher does not allocate a full point cloud.
    for start_row in range(0, teacher_height, 128):
        stop_row = min(teacher_height, start_row + 128)
        u, v = np.meshgrid(np.arange(teacher_width) + 0.5, np.arange(start_row, stop_row) + 0.5)
        pixel_centers = np.vstack([u.ravel(), v.ravel(), np.ones(u.size)])
        world_rays = pixel_to_world_ray @ pixel_centers
        # Intersect rays with the static plane, then reject depth-inconsistent surfaces.
        with np.errstate(divide='ignore', invalid='ignore'):
            plane_distance = (ground_z - teacher_origin_world[2, 0]) / world_rays[2]
        intersects_ground = np.isfinite(plane_distance) & (plane_distance > 0)
        ground_consistent = intersects_ground.copy()
        if depth_m is not None:
            measured_depth_m = depth_m[start_row:stop_row].ravel()
            # Rays retain optical z=1; radial depth must divide by their length.
            depth_scale = (measured_depth_m if depth_convention == 'optical_z'
                           else measured_depth_m / np.linalg.norm(world_rays, axis=0))
            ground_error_m = np.abs(teacher_origin_world[2, 0] + world_rays[2] * depth_scale - ground_z)
            valid_depth = (np.isfinite(ground_error_m) & np.isfinite(measured_depth_m)
                           & (measured_depth_m > 0) & (measured_depth_m < 999))
            is_paint = semantic_ids[start_row:stop_row].ravel() == teacher['roadline_tag']
            if np.any(valid_depth & is_paint):
                max_paint_height_error_m = max(
                    max_paint_height_error_m, float(ground_error_m[valid_depth & is_paint].max()))
            ground_consistent &= valid_depth & (ground_error_m <= max_ground_error_m)
        else:
            # A plane-only projection does not prove an unobstructed observed surface.
            ground_consistent[:] = False
        # Transform to CARLA ego meters; nearest cell centers retain thin paint.
        ego_points = (world_to_ego[:3, :3] @ (teacher_origin_world + world_rays * plane_distance)
                      + world_to_ego[:3, 3, None])
        with np.errstate(invalid='ignore'):
            bev_columns = np.floor(100 + 2 * ego_points[1] + 0.5)
            bev_rows = np.floor(100 - 2 * ego_points[0] + 0.5)
        inside_bev = (intersects_ground & (bev_columns >= 0) & (bev_columns < 200)
                      & (bev_rows >= 0) & (bev_rows < 200))
        np.add.at(expected_sample_count, (bev_rows[inside_bev].astype(int), bev_columns[inside_bev].astype(int)), 1)
        observed_in_bev = inside_bev & ground_consistent
        bev_columns, bev_rows = bev_columns[observed_in_bev].astype(int), bev_rows[observed_in_bev].astype(int)
        np.add.at(ground_sample_count, (bev_rows, bev_columns), 1)
        is_paint = semantic_ids[start_row:stop_row].ravel()[observed_in_bev] == teacher['roadline_tag']
        observed_paint_pixels += int(is_paint.sum())
        lane_mask[bev_rows[is_paint], bev_columns[is_paint]] = 1

    # A negative cell needs every expected sample and its full area inside the FOV.
    cell_rows, cell_columns = np.meshgrid(np.arange(200), np.arange(200), indexing='ij')
    full_cell_in_view = np.ones((200, 200), dtype=bool)
    _require(abs(ego_to_world[2, 2]) > 1e-6, 'BEV grid is parallel to the ground normal')
    world_to_teacher = np.linalg.inv(teacher_to_world)
    for corner_dx, corner_dy in ((-.25, -.25), (-.25, .25), (.25, -.25), (.25, .25)):
        # Offset corners by 0.25 m in ego x/y, then solve their world-plane height.
        x, y = (100 - cell_rows) * .5 + corner_dx, (cell_columns - 100) * .5 + corner_dy
        z = (ground_z - ego_to_world[2, 3] - ego_to_world[2, 0] * x
             - ego_to_world[2, 1] * y) / ego_to_world[2, 2]
        world_corners = ego_to_world @ np.vstack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)])
        optical_corners = optical_to_carla.T @ (world_to_teacher @ world_corners)[:3]
        projected_corners = teacher_intrinsics @ optical_corners
        with np.errstate(divide='ignore', invalid='ignore'):
            u, v = projected_corners[:2] / projected_corners[2]
        full_cell_in_view &= ((optical_corners[2] > 0) & (u >= 0) & (u <= teacher_width)
                             & (v >= 0) & (v <= teacher_height)).reshape(200, 200)
    fully_observed_cells = ((expected_sample_count > 0)
                            & (ground_sample_count == expected_sample_count) & full_cell_in_view)
    # New datasets require separately reviewed negative regions: depth proves a
    # surface was seen, but semantic tags can omit real painted road edges.
    if 'lane_negative_valid' in teacher:
        reviewed_negative = np.asarray(teacher['lane_negative_valid'])
        _require(reviewed_negative.shape == (200, 200) and reviewed_negative.dtype == bool,
                 'Lane negative review mask must be bool [200,200]')
        fully_observed_cells &= reviewed_negative
    # Observed paint proves a positive cell; otherwise unknown is not background.
    lane_valid = fully_observed_cells | lane_mask.astype(bool)
    source_paint_pixels = int((semantic_ids == teacher['roadline_tag']).sum())
    # Numeric checks describe coverage but never approve the rendered paint source.
    evidence = dict(
        source='semantic_roadlines_candidate',
        status='requires_visual_review' if source_paint_pixels else 'paint_not_detected',
        visual_review_required=True,
        source_frame=int(teacher_frames[0]),
        paint_pixels=observed_paint_pixels,
        source_paint_pixels=source_paint_pixels,
        paint_cells=int(lane_mask.sum()),
        valid_cells=int(lane_valid.sum()),
        coverage_fraction=float(lane_valid.mean()),
        validity_rule='Positive: observed paint; negative: every expected plane sample is ground-consistent and all cell corners lie in teacher FOV',
        expected_plane_samples=int(expected_sample_count.sum()),
        ground_consistent_samples=int(ground_sample_count.sum()),
        fully_observed_negative_cells=int((fully_observed_cells & ~lane_mask.astype(bool)).sum()),
        partial_cells=int(((expected_sample_count > 0) & ~lane_valid).sum()),
        depth_used=depth_m is not None,
        depth_convention=depth_convention,
        ground_plane_max_error_m=max_paint_height_error_m)
    return lane_mask[None, None], lane_valid[None, None], evidence


def validate_sample(inputs, targets, metadata):
    """Check candidate arrays and provenance without asserting scientific validity."""
    # Prediction receives RGB and calibration only, not labels or map/actor metadata.
    shapes = dict(image=(1, 1, 3, 224, 400), intrinsics=(1, 1, 3, 3), extrinsics=(1, 1, 4, 4))
    _require(set(inputs) == set(shapes), 'Prediction inputs must contain RGB and calibration only')
    for key, shape in shapes.items():
        value = np.asarray(inputs[key])
        _require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(), f'Invalid {key}')
    _require(inputs['image'].min() >= 0 and inputs['image'].max() <= 1, 'RGB must be in [0,1]')
    _pose(inputs['extrinsics'][0, 0], 'optical-from-ego extrinsics')
    camera_intrinsics = inputs['intrinsics'][0, 0]
    _require(camera_intrinsics[0, 0] > 0 and camera_intrinsics[1, 1] > 0
             and np.allclose(camera_intrinsics[2], [0, 0, 1]), 'Invalid input intrinsics')
    # Masks share the BEV grid; lane_valid distinguishes unknown cells from zero.
    _require(set(targets) == {'vehicle_bev', 'lane_bev', 'lane_valid', 'signal_state', 'signal_eligible'}, 'Unexpected target fields')
    for key in ('vehicle_bev', 'lane_bev'):
        value = np.asarray(targets[key])
        _require(value.shape == (1, 1, 200, 200) and value.dtype == np.uint8 and np.isin(value, [0, 1]).all(), f'Invalid {key}')
    lane_valid = np.asarray(targets['lane_valid'])
    _require(lane_valid.shape == (1, 1, 200, 200) and lane_valid.dtype == bool, 'Invalid lane validity')
    _require(not np.any(targets['lane_bev'][~lane_valid]), 'Unknown lane cells cannot be positive targets')
    # Eligible signals retain R/Y/G even off-screen; -1 means explicitly ineligible.
    signal_state, signal_eligible = np.asarray(targets['signal_state']), np.asarray(targets['signal_eligible'])
    _require(signal_state.shape == signal_eligible.shape == (1,) and signal_state.dtype == np.int64
             and signal_eligible.dtype == bool, 'Invalid signal targets')
    _require(int(signal_state[0]) in (0, 1, 2) if signal_eligible[0] else int(signal_state[0]) == -1,
             'Signal state/eligibility disagree')
    # Dynamic labels match RGB; a static map teacher may have an earlier source frame.
    sample_frames = [metadata.get(name) for name in ('frame', 'image_frame', 'snapshot_frame',
                                                  'label_frame', 'signal_frame', 'lane_source_frame')]
    _require(all(isinstance(f, Integral) and not isinstance(f, bool) and f >= 0 for f in sample_frames)
             and len(set(sample_frames[:5])) == 1 and sample_frames[5] <= sample_frames[0], 'Invalid label/capture frame provenance')
    _require(metadata.get('lane_status') == 'candidate_unverified', 'Rendered paint review is still required')


def load_dataset_plan(path):
    """Validate the separate multi-camera dataset plan without contacting CARLA."""
    plan = yaml.safe_load(Path(path).read_text())
    _require(isinstance(plan, dict) and plan.get('schema_version') == 1
             and plan.get('scope') == 'ec518_multitask_dataset', 'Unsupported dataset plan')
    _grid(plan['bev'])
    splits = plan['splits']
    _require(set(splits) == {'train', 'val', 'test'}, 'Declare train, val and held-out test')
    maps = [splits[split]['map_name'] for split in splits]
    _require(len(set(maps)) == 3, 'Dataset partitions must use separate maps')
    _require(all(isinstance(spec['target_samples'], int) and spec['target_samples'] > 0
                 for spec in splits.values()), 'Invalid dataset targets')
    camera = plan['camera']
    _require((camera['width'], camera['height'], camera['max_cameras']) == (400, 224, 6),
             'Preserve 400x224 images and one-to-six camera rigs')
    _require(camera['count_distribution'] == 'conditioned_binomial_6_half', 'Unsupported rig sampler')
    expected_bounds = dict(x=[-2.090605, 2.090605], y=[-.997059, .997059],
                           z=[1.385296, 1.885296], pitch=[-20., 20.],
                           yaw=[-180., 180.], fov=[50., 120.])
    _require(camera['bounds'] == expected_bounds, 'Preserve the released camera parameter bounds')
    teacher = plan['paint_teacher']
    _require(teacher['width'] > 0 and teacher['height'] > 0 and teacher['height_m'] > 0
             and 0 < teacher['fov'] < 180 and teacher['depth_convention'] == 'optical_z'
             and teacher['max_ground_error_m'] == .15, 'Invalid annotation teacher settings')
    _require(plan['scene']['unique_signal_fraction'] == .9,
             'The declared sampler uses nine controlled scenes and one confirmed absence per block')
    _require(plan['scene_seed_stride'] > max(spec['target_samples'] for spec in splits.values())
             and all(plan[key] >= 0 for key in ('rig_seed', 'scene_seed', 'phase_seed')),
             'Scene seed ranges must be nonnegative and disjoint')
    _require(all(spec['target_samples'] % 10 == 0 for spec in splits.values()),
             'Complete targets must preserve the declared ten-scene signal blocks')
    _require(plan['scene']['static_actors'] is True, 'This dataset samples static actor layouts')
    _require(plan.get('vehicle_label_scope') == 'npc_and_static_vehicle_components_excluding_ego',
             'New EC518 vehicle targets require NPC and static map vehicles, excluding ego')
    _require(set(plan.get('static_vehicle_classes', []))
             == {'Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle'},
             'Declare all six static vehicle semantic classes')
    _require(plan.get('lane_quality') == dict(min_negative_cells=2000, min_valid_cells=4000,
                min_qualifying_tiles=4, min_negatives_per_tile=100),
             'Preserve the reviewed lane coverage engineering floor')
    _require(plan['timeout'] > 0 and plan['warmup_frames'] >= 0, 'Invalid capture timing')
    return plan


def resolve_dataset_signal(approach_path, light_records, max_distance_m=40., tolerance_m=1.5,
                           *, path_complete=False, inventory_complete=False):
    """Associate actual stops to an ordered lane-topology path, never the rig view.

    Each path record contains road/section/lane IDs, x/y/z and distance_m along
    driving-direction Waypoint.next() traversal before the imminent junction.
    Light records contain actual stop_waypoints with the same IDs and x/y/z.
    Completeness is established by the simulator owner, not inferred here.
    """
    _require(max_distance_m > 0 and tolerance_m > 0, 'Invalid signal association bounds')
    evidence = dict(path_complete=bool(path_complete), inventory_complete=bool(inventory_complete))
    if not approach_path or not path_complete or not inventory_complete:
        return dict(status='unresolved', signal_id=None, matched_ids=[], stop_distance_m=None,
                    reason='incomplete_topology_or_light_inventory', **evidence)
    distances = np.asarray([point['distance_m'] for point in approach_path], dtype=float)
    _require(np.isfinite(distances).all() and (distances >= 0).all()
             and (np.diff(distances) >= 0).all(), 'Approach path must follow driving direction')
    path_lanes = {}
    for point in approach_path:
        _require(np.isfinite([point[k] for k in ('x', 'y', 'z')]).all(), 'Invalid approach position')
        lane = tuple(int(point[k]) for k in ('road_id', 'section_id', 'lane_id'))
        path_lanes.setdefault(lane, []).append(point)
    matches = {}
    for light in light_records:
        for stop in light.get('stop_waypoints', []):
            stop_lane = tuple(int(stop[k]) for k in ('road_id', 'section_id', 'lane_id'))
            stop_xyz = np.asarray([stop[k] for k in ('x', 'y', 'z')], dtype=float)
            _require(np.isfinite(stop_xyz).all(), 'Invalid signal stop position')
            for point in path_lanes.get(stop_lane, []):
                difference = stop_xyz - np.asarray([point[k] for k in ('x', 'y', 'z')], dtype=float)
                distance = float(np.linalg.norm(difference))
                if distance <= tolerance_m and point['distance_m'] <= max_distance_m:
                    ahead = float(point['distance_m'])
                    matches[light['id']] = min(matches.get(light['id'], np.inf), ahead)
    if not matches:
        # Affected-lane evidence cannot identify the stop, but it can disprove
        # a confident absence claim when the stop-waypoint mapping is incomplete.
        affected = sorted(light['id'] for light in light_records if any(
            tuple(int(point[k]) for k in ('road_id', 'section_id', 'lane_id')) in path_lanes
            for point in light.get('affected_waypoints', [])))
        if affected:
            return dict(status='unresolved', signal_id=None, matched_ids=affected, stop_distance_m=None,
                        reason='affected_lane_without_verified_stop', **evidence)
        return dict(status='absent', signal_id=None, matched_ids=[], stop_distance_m=None,
                    reason='no_controller_on_complete_approach', **evidence)
    nearest = min(matches.values())
    candidates = sorted(identifier for identifier, distance in matches.items()
                        if distance <= nearest + tolerance_m)
    unique = len(candidates) == 1
    return dict(status='unique' if unique else 'ambiguous',
                signal_id=candidates[0] if unique else None, matched_ids=candidates,
                stop_distance_m=nearest,
                reason='unique_nearest_stop' if unique else 'multiple_controllers_at_stop', **evidence)


def lane_boundary_uncertainty(boundary_polylines_world, ego_to_world, half_width_m=.75):
    """Mask possible omitted edge paint; boundary metadata never creates positives."""
    _require(np.isfinite(half_width_m) and half_width_m > 0, 'Invalid boundary uncertainty width')
    world_to_ego = np.linalg.inv(_pose(ego_to_world, 'ego pose'))
    uncertain = np.zeros((200, 200), np.uint8)
    thickness = 2 * int(np.ceil(half_width_m / .5)) + 1
    for polyline in boundary_polylines_world:
        points = np.asarray(polyline, dtype=float)
        _require(points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all(),
                 'Boundary polylines require finite world XYZ points')
        if not len(points):
            continue
        ego = (world_to_ego @ np.column_stack([points, np.ones(len(points))]).T).T
        pixels = np.rint(np.column_stack([100 + 2 * ego[:, 1], 100 - 2 * ego[:, 0]])).astype(np.int32)
        if len(pixels) == 1:
            cv2.circle(uncertain, tuple(pixels[0]), thickness // 2, 1, -1)
        else:
            cv2.polylines(uncertain, [pixels], False, 1, thickness=thickness)
    return uncertain.astype(bool)


def static_vehicle_boxes_to_ego(world_corners, ego_to_world):
    """Convert CARLA map-component vertices to the inherited bottom-first layout.

    Environment BoundingBox.get_world_vertices(identity) already returns WORLD
    points. Its vertices interleave lower/upper faces; applying the environment
    object's transform again or taking the raw first four points would be wrong.
    Overlapping body/light components remain boxes; the binary BEV union handles
    their overlap without pretending components are separate vehicle instances.
    """
    corners = np.asarray(world_corners, dtype=np.float64)
    _require(corners.ndim == 3 and corners.shape[1:] == (8, 3) and np.isfinite(corners).all(),
             'Static boxes must be finite world vertices [components,8,3]')
    ordered = corners[:, [0, 2, 6, 4, 1, 3, 7, 5]]
    homogeneous = np.concatenate([ordered, np.ones((len(corners), 8, 1))], axis=2)
    return np.linalg.inv(_pose(ego_to_world, 'ego pose')) @ homogeneous.transpose(0, 2, 1)


def lane_coverage(lane_bev, lane_valid):
    """Measure the declared engineering coverage floor, not annotation accuracy."""
    lane, valid = np.asarray(lane_bev).squeeze(), np.asarray(lane_valid).squeeze()
    _require(lane.shape == valid.shape == (200, 200) and valid.dtype == bool
             and np.isin(lane, [0, 1]).all() and not np.any(lane.astype(bool) & ~valid),
             'Invalid lane target/validity for coverage measurement')
    negative = valid & ~lane.astype(bool)
    # Sixteen fixed 25 m x25 m tiles prevent a tiny localized known region from
    # satisfying the cell-count floor. These are practical gates, not paper values.
    tile_counts = negative.reshape(4, 50, 4, 50).sum(axis=(1, 3))
    negative_cells, total_valid = int(negative.sum()), int(valid.sum())
    qualifying = int((tile_counts >= 100).sum())
    return dict(negative_cells=negative_cells, total_valid_cells=total_valid,
                negative_tile_counts=tile_counts.tolist(), qualifying_tiles=qualifying,
                passes=negative_cells >= 2000 and total_valid >= 4000 and qualifying >= 4,
                thresholds=dict(min_negative_cells=2000, min_valid_cells=4000,
                                min_qualifying_tiles=4, min_negatives_per_tile=100))


def candidate_lane_negative_roi(teacher, ego_to_world, bev):
    """Propose observed road-interior negatives for rendered review, never approval.

    Reuse the calibrated plane/depth rasterizer. A coverage-only pass masks
    non-road depth as unknown, requiring every source sample in a cell to be
    observed road. Erode one metre from road/occlusion boundaries and exclude
    half a metre around observed paint. Missing semantic paint still requires
    visual review; numerical coverage cannot certify annotation completeness.
    """
    reference = dict(teacher, lane_negative_valid=np.ones((200, 200), bool))
    lane, geometric_valid, _ = build_lane_bev(reference, ego_to_world, bev)
    semantic, depth = np.asarray(teacher['semantic']), np.asarray(teacher['depth_m'])
    road = (semantic == teacher['road_tag']) | (semantic == teacher['roadline_tag'])
    # No pixel is positive in this pass: tag -1 cannot occur in uint8 semantic
    # images, so validity contains only fully observed road-surface cells.
    road_teacher = dict(reference, depth_m=np.where(road, depth, np.nan), roadline_tag=-1)
    _, road_valid, _ = build_lane_bev(road_teacher, ego_to_world, bev)
    interior = cv2.erode(road_valid[0, 0].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    paint_margin = cv2.dilate(lane[0, 0], np.ones((3, 3), np.uint8)).astype(bool)
    candidate = interior & ~paint_margin
    coverage = lane_coverage(lane, candidate | lane.astype(bool))
    return candidate, dict(status='candidate_requires_rendered_review', visual_review_required=True,
        candidate_negative_cells=int(candidate.sum()), paint_cells=int(lane.sum()),
        unrestricted_geometric_valid_cells=int(geometric_valid.sum()), coverage=coverage,
        rule='Fully observed road interior; 1m road/occlusion margin and0.5m observed-paint margin')


def validate_dataset_sample(arrays):
    """Check raw multi-camera arrays and same-frame labels before saving a sample."""
    image = np.asarray(arrays['image'])
    _require(image.ndim == 4, 'Dataset RGB must have camera/channel/height/width axes')
    count = image.shape[0]
    _require(1 <= count <= 6 and image.shape == (count, 3, 224, 400) and image.dtype == np.uint8,
             'Dataset RGB must be uint8 [1..6,3,224,400]')
    intrinsics, extrinsics = np.asarray(arrays['intrinsics']), np.asarray(arrays['extrinsics'])
    _require(intrinsics.shape == (count, 3, 3) and extrinsics.shape == (count, 4, 4)
             and intrinsics.dtype == extrinsics.dtype == np.float32, 'Invalid dataset calibration shape/dtype')
    _require(np.isfinite(intrinsics).all() and np.allclose(intrinsics[:, 2], [0, 0, 1])
             and (intrinsics[:, (0, 1), (0, 1)] > 0).all(), 'Invalid dataset intrinsics')
    frame = int(arrays['snapshot_frame'])
    _require(frame >= 0 and np.asarray(arrays['rgb_frame_ids']).shape == (count,)
             and (np.asarray(arrays['rgb_frame_ids']) == frame).all(), 'Dataset RGB frames differ from labels')
    ego = _pose(arrays['ego_world_pose_carla'], 'ego world pose')
    camera_world, camera_ego = arrays['camera_world_poses_carla'], arrays['camera_ego_poses_carla']
    _require(np.shape(camera_world) == np.shape(camera_ego) == (count, 4, 4), 'Invalid camera pose count')
    optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                   [1., 0., 0., 0.], [0., 0., 0., 1.]])
    for index in range(count):
        relative = _pose(camera_ego[index], 'camera ego pose')
        measured = _pose(camera_world[index], 'camera world pose')
        _require(np.allclose(ego @ relative, measured, atol=2e-4, rtol=0), 'Camera/world poses disagree')
        expected = optical_from_carla @ np.linalg.inv(relative) @ np.diag([1., -1., 1., 1.])
        _require(np.allclose(_pose(extrinsics[index], 'extrinsics'), expected, atol=1e-5, rtol=0),
                 'Extrinsics disagree with measured camera pose')
    rig = np.asarray(arrays['rig_configuration'])
    _require(rig.shape == (count, 6) and np.isfinite(rig).all(), 'Invalid rig configuration')
    bounds = np.array([[-2.090605, 2.090605], [-.997059, .997059], [1.385296, 1.885296],
                       [-20., 20.], [-180., 180.], [50., 120.]])
    _require(((rig >= bounds[:, 0]) & (rig <= bounds[:, 1])).all(), 'Rig exceeds declared camera bounds')
    expected_focal = 400 / (2 * np.tan(np.radians(rig[:, 5]) / 2))
    _require(np.allclose(intrinsics[:, 0, 0], expected_focal, atol=1e-3, rtol=0)
             and np.allclose(intrinsics[:, 1, 1], expected_focal, atol=1e-3, rtol=0)
             and np.allclose(intrinsics[:, :2, 2], [200, 112], atol=1e-5, rtol=0),
             'Intrinsics disagree with recorded FoV and 400x224 capture')
    for key in ('bev', 'lane_bev'):
        mask = np.asarray(arrays[key])
        _require(mask.shape == (1, 200, 200) and mask.dtype == np.uint8
                 and np.isin(mask, [0, 1]).all(), f'Invalid {key}')
    validity = np.asarray(arrays['lane_valid'])
    _require(validity.shape == (1, 200, 200) and validity.dtype == bool
             and not np.any(arrays['lane_bev'][~validity]), 'Invalid lane validity mask')
    negative_review = np.asarray(arrays['teacher_negative_valid'])
    _require(negative_review.shape == (200, 200) and negative_review.dtype == bool,
             'Missing reviewed negative lane mask')
    _require(not np.any(validity[0] & ~arrays['lane_bev'][0].astype(bool) & ~negative_review),
             'Unreviewed negative lane cells must remain unknown')
    bev = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)
    _require(np.array_equal(arrays['bev'], build_vehicle_bev(arrays['vehicle_boxes_ego_carla'], bev)[0]),
             'Vehicle mask differs from its same-frame boxes')
    metadata = json.loads(str(np.asarray(arrays['metadata_json']).item()))
    if metadata.get('vehicle_label_scope') == 'npc_and_static_vehicle_components_excluding_ego':
        # Verify both sources independently before accepting the combined target.
        npc_boxes = np.asarray(arrays['npc_vehicle_boxes_ego_carla'])
        static_boxes = np.asarray(arrays['static_vehicle_boxes_ego_carla'])
        expected_static = static_vehicle_boxes_to_ego(arrays['static_vehicle_boxes_world_carla'], ego)
        _require(npc_boxes.ndim == 3 and npc_boxes.shape[1:] == (4, 8) and np.isfinite(npc_boxes).all(),
                 'Invalid task-owned NPC boxes')
        _require(static_boxes.shape == expected_static.shape
                 and np.allclose(static_boxes, expected_static, atol=1e-5, rtol=0),
                 'Static vehicle world/ego boxes disagree')
        combined = np.concatenate([npc_boxes, expected_static], axis=0)
        _require(np.shape(arrays['vehicle_boxes_ego_carla']) == combined.shape
                 and np.allclose(arrays['vehicle_boxes_ego_carla'], combined, atol=1e-5, rtol=0),
                 'Vehicle targets must retain both NPC and static boxes')
        components = metadata['static_vehicle_components']
        _require(len(components) == len(expected_static)
                 and all(component['semantic_type'] in ('Car', 'Truck', 'Bus', 'Train', 'Motorcycle', 'Bicycle')
                         for component in components), 'Invalid static vehicle component provenance')
    _require(all(metadata.get(key) == frame for key in ('label_frame', 'signal_frame')),
             'Signal/vehicle label frame differs from RGB')
    _require(int(arrays['teacher_frame']) == frame, 'Teacher and rig must share the admitted frame')
    semantic, depth = np.asarray(arrays['teacher_semantic_ids']), np.asarray(arrays['teacher_depth_m'])
    _require(semantic.ndim == 2 and semantic.dtype == np.uint8 and depth.shape == semantic.shape
             and depth.dtype == np.float32 and np.isfinite(depth).all() and (depth >= 0).all(),
             'Invalid raw teacher arrays')
    _pose(arrays['teacher_sensor_to_world'], 'teacher pose')
    teacher_intrinsics = np.asarray(arrays['teacher_intrinsics'])
    _require(teacher_intrinsics.shape == (3, 3) and np.isfinite(teacher_intrinsics).all()
             and (teacher_intrinsics[(0, 1), (0, 1)] > 0).all()
             and np.allclose(teacher_intrinsics[2], [0, 0, 1]), 'Invalid teacher intrinsics')
    state, eligible = np.asarray(arrays['signal_state']), np.asarray(arrays['signal_eligible'])
    _require(state.shape == eligible.shape == () and state.dtype == np.int64 and eligible.dtype == bool,
             'Signal targets must be scalar int64/bool')
    _require(int(state) in (0, 1, 2) if bool(eligible) else int(state) == -1, 'Signal target/eligibility disagree')
    status = metadata['signal_association']['status']
    presence, presence_valid = metadata['signal_presence'], metadata['signal_presence_valid']
    _require(isinstance(presence_valid, bool) and (presence is None or isinstance(presence, bool)),
             'Invalid signal presence metadata')
    _require((status == 'unique' and presence is True and presence_valid)
             or (status == 'absent' and presence is False and presence_valid)
             or (status in ('ambiguous', 'unresolved') and presence is None and not presence_valid),
             'Signal association/presence disagree')
    _require(not bool(eligible) or status == 'unique', 'Only uniquely governed signals are state-eligible')
    views = metadata['signal_visibility']
    _require(len(views) == count and all(isinstance(view['in_fov'], bool)
             or (view['in_fov'] is None and view.get('projection_valid') is False) for view in views),
             'Signal visibility must correspond to every camera')
    _require(all(view.get('visible') is None or (view.get('visible') is False
                 and view.get('projection_valid') is True and view['in_fov'] is False)
                 for view in views if not view.get('occlusion_checked', False)),
             'Frustum overlap alone cannot establish actual visibility')
    return count
