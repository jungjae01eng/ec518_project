"""Pure label geometry for the bounded intersection pilot; no simulator/model I/O.

CARLA's left-handed coordinates are x-forward/y-right/z-up. Model calibration
uses right-handed ego x-forward/y-left/z-up and optical x-right/y-down/z-forward.
BEV rows decrease forward and columns increase to ego's right. Semantic teacher
outputs remain candidates for visual review, with unknown cells marked invalid.
"""

import hashlib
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
