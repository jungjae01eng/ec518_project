import json
import hashlib
import os
import sys
import queue
import pygame
import numpy as np
import weakref
from time import sleep, time
from glob import glob

#sys.path.append(os.path.join(os.environ['CARLAPATH'], 'dist/carla-0.9.13-py3.7-linux-x86_64.egg'))
sys.path.append(os.path.join(os.environ['CARLAPATH'], 'dist/carla-0.9.11-py3.7-linux-x86_64.egg'))
sys.path.append(os.environ['CARLAPATH'])
import carla
from pygame.locals import K_0, K_9, K_ESCAPE, K_SPACE, K_d, K_a, K_s, K_w

from .tools import (add_npcs, init_env, ClientSideBoundingBoxes,
                    weather_ps, name2weather, save_data, CAMORDER, bbox_to_2d_lim,
                    determine_filter, tr_dist)
from .annotator import auto_annotate


def render(cameras, display, current_ix, headless, filter_occluded):
    img_data = []
    depth_data_1 = []
    #depth_data_2 = []
    for cam in cameras:
        image = cam['queue'].get()
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = array[:, :, :3]
        array = array[:, :, ::-1]
        img_data.append(array.copy())
    if filter_occluded:
        for cam in cameras:
            image = cam['depth_q'].get()
            image.convert(carla.ColorConverter.Depth)
            array = np.array(image.raw_data).reshape((image.height,image.width,4))[:,:,0] * 1000 / 255
            #array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            #array = np.reshape(array, (image.height, image.width, 4))
            #array = array[:, :, :3]
            #array = array[:, :, ::-1]
            depth_data_1.append(array.copy())

    """
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            depth_data_2.append(array.copy())
    if filter_occluded:
        for cam in cameras:
            image = cam['depth_q'].get()
            image.convert(carla.ColorConverter.Depth)
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            depth_data_1.append(array.copy())
    """
    if not headless:
        surface = pygame.surfarray.make_surface(img_data[current_ix].swapaxes(0, 1))
        display.blit(surface, (0, 0))
    return img_data, depth_data_1 #, depth_data_2


def camera_blueprint(world, width, height, VIEW_FOV, motion_blur_strength, depth_camera=False):
    """
    Returns camera blueprint.
    """
    bp_name = 'sensor.camera.depth' if depth_camera else 'sensor.camera.rgb'
    camera_bp = world.get_blueprint_library().find(bp_name)
    camera_bp.set_attribute('image_size_x', str(width))
    camera_bp.set_attribute('image_size_y', str(height))
    camera_bp.set_attribute('fov', str(VIEW_FOV))

    if motion_blur_strength is not None and not depth_camera:
        print('setting blur', motion_blur_strength)
        camera_bp.set_attribute('motion_blur_intensity', str(motion_blur_strength))
        camera_bp.set_attribute('motion_blur_max_distortion', str(motion_blur_strength))

    return camera_bp


def get_default_cameras(calib, world, width, height, car, motion_blur_strength, cam_adjust, filter_occluded):
    cameras = []
    intrins = []
    for camname in CAMORDER:
        info = calib[camname]
        print(info['fov'])
        camera_transform = carla.Transform(carla.Location(x=info['trans'][0], y=info['trans'][1], z=info['trans'][2]),
                                           carla.Rotation(yaw=info['yaw']+cam_adjust[camname]['yaw'], pitch=0.0, roll=0.0))

        camera = world.spawn_actor(camera_blueprint(world, width, height, info['fov']+cam_adjust[camname]['fov'], motion_blur_strength), camera_transform, attach_to=car)
        if filter_occluded:
            depth_camera = world.spawn_actor(camera_blueprint(world, width, height, info['fov']+cam_adjust[camname]['fov'], motion_blur_strength, depth_camera=True), camera_transform, attach_to=car)

        calibration = np.identity(3)
        calibration[0, 2] = width / 2.0
        calibration[1, 2] = height / 2.0
        calibration[0, 0] = calibration[1, 1] = width / (2.0 * np.tan((info['fov']+cam_adjust[camname]['fov']) * np.pi / 360.0))
        camera.calibration = calibration
        intrins.append(calibration)

        if not filter_occluded:
            cameras.append({'cam': camera, 'queue': queue.Queue()})
        else:
            cameras.append({'cam': camera, 'queue': queue.Queue(), 'depth_cam': depth_camera, 'depth_q': queue.Queue()})
    exit()

    for v in cameras:
        v['cam'].listen(v['queue'].put)
        if filter_occluded:
            v['depth_cam'].listen(v['depth_q'].put)

    intrins = np.stack(intrins, 0)

    return cameras, intrins

def get_cameras(cams, calib, fov, world, width, height, car, motion_blur_strength,
                filter_occluded, owned_actors=None):
    cameras = []
    intrins = []
    for i, cam in enumerate(cams):
        cam = [float(c) for c in cam]
        fov = cam[-1]

        """ temporary simplification 
            cam[0] = x
            cam[1] = y
            cam[2] = z
            cam[3] = pitch
            cam[4] = yaw
            cam[5] = fov
        """
        """
        camname = CAMORDER[i]
        info = calib[camname]
        cam[0] = info['trans'][0]
        cam[1] = info['trans'][1]
        cam[2] = info['trans'][2]
        cam[3] = 0.0
        cam[4] = info['yaw']
        """

        camera_transform = carla.Transform(carla.Location(x=cam[0], y=cam[1], z=cam[2]),
                                           carla.Rotation(yaw=cam[4], pitch=cam[3], roll=0.0))

        camera = world.spawn_actor(camera_blueprint(world, width, height, fov, motion_blur_strength), camera_transform, attach_to=car)
        if owned_actors is not None:
            owned_actors.append(camera)
        if filter_occluded:
            depth_camera = world.spawn_actor(camera_blueprint(world, width, height, fov, motion_blur_strength, depth_camera=True), camera_transform, attach_to=car)
            if owned_actors is not None:
                owned_actors.append(depth_camera)

        calibration = np.identity(3)
        calibration[0, 2] = width / 2.0
        calibration[1, 2] = height / 2.0
        calibration[0, 0] = calibration[1, 1] = width / (2.0 * np.tan((fov) * np.pi / 360.0))
        camera.calibration = calibration
        intrins.append(calibration)

        if not filter_occluded:
            cameras.append({'cam': camera, 'queue': queue.Queue()})
        else:
            cameras.append({'cam': camera, 'queue': queue.Queue(), 'depth_cam': depth_camera, 'depth_q': queue.Queue()})

    for v in cameras:
        v['cam'].listen(v['queue'].put)
        if filter_occluded:
            v['depth_cam'].listen(v['depth_q'].put)

    intrins = np.stack(intrins, 0)

    return cameras, intrins


def scrape_single(world, car_bp, ego_start, clock, display, nnpcs,
                  pos_agents, pos_inits, weather_name, pref, width, height,
                  calib, current_ix, start_ix, headless, car_color_range,
                  og_color, nnpc_position_std, nnpc_yaw_std, motion_blur_strength,
                  cam_adjust, filter_occluded, skipframes, cameras, fov, tm_port, num_npcs):
    world.set_weather(weather_name)
    car_bp.set_attribute('color', f'{np.random.randint(256)},{np.random.randint(256)},{np.random.randint(256)}')
    map = world.get_map()
    success = False
    car = None
    while not success:
        try:
            location = np.random.choice(pos_inits)
            wp = map.get_waypoint(location.location)
            location = wp.transform
            location.location.z = location.location.z + 0.05
            car = world.spawn_actor(car_bp, location)
            success = True
        except:
            pass
    car.set_autopilot(enabled=True, tm_port=tm_port)
    npcs = add_npcs(world, num_npcs, pos_agents, location, pos_inits, car_color_range, og_color,
                    nnpc_position_std, nnpc_yaw_std, tm_port)

    # SETUP CAMERAS
    intrins = []
    if cameras is not None:
        cameras, intrins = get_cameras(cameras, calib, fov, world, width, height, car, motion_blur_strength, filter_occluded)
    else:
        cameras, intrins = get_default_cameras(calib, world, width, height, car, motion_blur_strength, cam_adjust, filter_occluded)
    

    def destroy():
        for cam in cameras:
            cam['cam'].destroy()
            if 'depth_cam' in list(cam.keys()):
                cam['depth_cam'].destroy()
        car.destroy()
        for npc in npcs:
            npc.destroy()
    
    try:
        images = []
        boxes_1 = []
        boxes_2 = []
        for prestep in range(pref):
            # event handler
            if not headless:
                for event in pygame.event.get():
                    if event.type == pygame.KEYUP and event.key >= K_0 and event.key <= K_9:
                        current_ix = (event.key - K_0) % len(cameras)
                        print(list(calib.keys())[current_ix])
            world.tick()

            if prestep % skipframes != 0: continue

            img_data, depth_data_1 = render(cameras, display, current_ix, headless, filter_occluded)
            for i, img in enumerate(img_data):
                img_data[i] = np.rollaxis(img, 2, 0).astype(np.float32) / 255.0
            img_data = np.array(img_data)

            # bounding boxes
            bboxes = ClientSideBoundingBoxes.get_global_bbox(npcs)

            # filter occluded boxes
            if filter_occluded:
                #dont_filter = determine_filter(bboxes, cameras, depth_data_1)
                #bboxes_1 = [bboxes[i] for i in range(len(bboxes)) if dont_filter[i]]
                bboxes_1 = bboxes

                dont_filters = []
                for cam_idx in range(len(cameras)):
                    filtered_out, removed_out, dont_filter = auto_annotate(npcs, cameras[cam_idx]['cam'], depth_data_1[cam_idx])
                    dont_filters.append(dont_filter)
                
                master_dont_filter = {}
                for idx in range(len(dont_filters[0])):
                    df = 0
                    for cam_idx in range(len(cameras)):
                        df += int(dont_filters[cam_idx][idx]) 
                        if df > 0: break
                    master_dont_filter[idx] = bool(df)
                bboxes_2 = [bboxes[i] for i in range(len(bboxes)) if master_dont_filter[i]]



            #bounding_boxes_1 = ClientSideBoundingBoxes.get_camera_boxes(bboxes_1, cameras[current_ix]['cam'])
            #bounding_boxes_2 = ClientSideBoundingBoxes.get_camera_boxes(bboxes_2, cameras[current_ix]['cam'])

            if prestep >= start_ix and prestep % skipframes == 0:
                car_bboxes_1 = np.array([
                    np.dot(np.linalg.inv(
                        ClientSideBoundingBoxes.get_matrix(car.get_transform())
                        ), bbox)
                    for bbox in bboxes_1
                ]).tolist()
                car_bboxes_2 = np.array([
                    np.dot(np.linalg.inv(
                        ClientSideBoundingBoxes.get_matrix(car.get_transform())
                        ), bbox)
                    for bbox in bboxes_2
                ]).tolist()
                images.append(img_data)
                boxes_1.append(car_bboxes_1)
                boxes_2.append(car_bboxes_2)
                #data.append({
                #    'imgs': img_data,
                #    'car_bboxes': car_bboxes,
                #})
    finally:
        destroy()
    
    images = np.stack(images, 0)
    return current_ix, images, intrins, boxes_1, boxes_2

class CarlaClient:
    def __init__(self, host='127.0.0.1', port=2000, tm_port=8000, width=400, height=224, timeout=30.0, 
            ntrials=1, pref=100, calibf='./nusccalib.json', outf=None, start_ix=0, 
            ncarcalib='./nuscncars.json', rnd_seed=0, headless=True, skipframes=10, bs=1, num_npcs=15,
           map_name='Town03',  # set the map (01-05)

           fix_nnpcs=None,  # set to an integer to fix the number of npcs per scene (0 or greater int)
           uniform_nnpcs=False,  # set true to uniformly sample from the number of npcs

           p_assets=1.0,  # fraction of assets to use (float between 0 and 1)

           car_color_range=0.5,  # each color will be Unif(0.5-car_color_range, 0.5+car_color_range) (float between 0 and 0.5)
           og_color=False,  # set true to leave the color to the default

           weather_max=None,  # weather parameters will be Unif(0, weather_max*100) if set (float between 0 and 1)

           nnpc_position_std=0.0,  # (meters) npc initial position uniform noise half-width (float non-negative)

           nnpc_yaw_std=0.0,  # (degrees) npc initial heading uniform noise half-width (float non-negative)

           motion_blur_strength=None,  # determines amount of motion blur (float between 0 and 1)

           cam_yaw_adjust=0.0,  # (degrees) uniform half-width
           cam_fov_adjust=0.0,  # (degrees) uniform half-width

           filter_occluded=True,

           fov=64.5614792846793,
           ):

        if bs == 1:
            skipframes=1
            pref=1
        else:
            pref = skipframes * bs

        self.num_npcs = num_npcs
        self.fix_nnpcs= fix_nnpcs
        self.uniform_nnpcs = uniform_nnpcs
        self.weather_max = weather_max
        self.cam_yaw_adjust = cam_yaw_adjust
        self.cam_fov_adjust = cam_fov_adjust
        self.filter_occluded = filter_occluded
        self.pref = pref
        self.width = width
        self.height = height
        self.start_ix = start_ix
        self.car_color_range = car_color_range
        self.og_color = og_color
        self.nnpc_position_std = nnpc_position_std
        self.nnpc_yaw_std = nnpc_yaw_std
        self.motion_blur_strength = motion_blur_strength
        self.skipframes = skipframes
        self.fov = fov
        self.tm_port = tm_port

        #np.random.seed(rnd_seed)
        self.pos_inits, self.pos_agents, self.world, self.calib, self.car_bp, self.pos_weathers, self.scene_names, self.ncarinfo, self.client = \
                init_env(host, port, tm_port, width, height, timeout, calibf, ncarcalib, rnd_seed, map_name, p_assets)
        self.display, self.clock = None, None

        weather_prob = [weather_ps[i] for i in range(len(self.pos_weathers))]
        self.weather_prob = np.array(weather_prob) / sum(weather_prob)
        self.current_ix = 0  # current viewable camera
        self.trial_ixes = list(range(ntrials))

    def rollout(self, cameras=None):
        sessions = []
        success = False
        i = 0
        while not success:
            i += 1
            try:
                sessions = []
                for trial in self.trial_ixes:
                    t0 = time()
                    init_ix = np.random.randint(len(self.pos_inits))

                    # nnpcs
                    if self.fix_nnpcs is not None:
                        nnpc = self.fix_nnpcs
                    else:
                        if self.uniform_nnpcs:
                            #print('nnpcs uniform')
                            nnpc = np.random.choice(self.ncarinfo[:, 0])
                        else:
                            #print('nnpcs nuscenes distribution')
                            nnpc = np.random.choice(self.ncarinfo[:, 0], p=self.ncarinfo[:, 1] / self.ncarinfo[:, 1].sum())

                    if self.weather_max is not None:
                        #print('weather random', self.weather_max)
                        chosen_weather = carla.WeatherParameters(cloudiness=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 precipitation=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 precipitation_deposits=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 wind_intensity=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 wetness=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 fog_density=np.random.uniform(0.0, 100.0*self.weather_max),
                                                                 sun_altitude_angle=np.random.uniform(-90.0, 0.0) if np.random.uniform(0.0, 1.0) < 0.1 else np.random.uniform(0.0, 90.0*(1.0 - self.weather_max))
                                                                 )
                    else:
                        #print('weather categorical')
                        weather_ix = int(np.random.choice(list(range(len(self.pos_weathers))), p=self.weather_prob))
                        chosen_weather = name2weather[self.pos_weathers[weather_ix]]

                    calib_ix = np.random.randint(len(self.calib))
                    cam_adjust = {cam: {'yaw': np.random.uniform(-self.cam_yaw_adjust, self.cam_yaw_adjust),
                                        'fov': np.random.uniform(-self.cam_fov_adjust, self.cam_fov_adjust)} for cam in CAMORDER}
                    #print('cam_adjust:', cam_adjust)

                    self.current_ix, images, intrins, bboxes_1, bboxes_2 = scrape_single(self.world, self.car_bp, self.pos_inits[init_ix], self.clock, self.display, nnpc,
                                                            self.pos_agents, self.pos_inits, chosen_weather, self.pref, self.width, self.height,
                                                            self.calib[calib_ix], self.current_ix, self.start_ix, True, self.car_color_range,
                                                            self.og_color, self.nnpc_position_std, self.nnpc_yaw_std, self.motion_blur_strength,
                                                            cam_adjust, self.filter_occluded, self.skipframes, cameras, self.fov, self.tm_port, self.num_npcs)
                    sessions.append([images, intrins, bboxes_1, bboxes_2])
                    t1 = time()
                    print('finished episode number', trial, 'in time', t1 - t0)
                success = True
            except Exception as e:
                if i > 1000:
                    print("Stuck!")
                    print(e)
                    exit()
                pass
        return sessions


class VehicleDataCollector:
    """Capture one synchronized multi-camera vehicle sample from an owned CARLA world."""

    def __init__(self, host='127.0.0.1', port=2034, tm_port=8034, map_name='Town03',
                 width=400, height=224, timeout=30.0, warmup_frames=5,
                 num_npcs=15, fixed_delta_seconds=0.05, traffic_cache_dir=None):
        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()
        preexisting = [actor for actor in self.world.get_actors()
                       if actor.type_id.startswith(('vehicle.', 'walker.', 'sensor.'))]
        if preexisting:
            actor_ids = [int(actor.id) for actor in preexisting]
            raise RuntimeError(f'Collector requires an empty actor scene; found existing actor IDs {actor_ids}')
        self.map = self.world.get_map()
        actual_map = self.map.name.split('/')[-1]
        if actual_map != map_name:
            raise RuntimeError(f'Expected CARLA map {map_name}, found {actual_map}')
        # DISeR samples ego and NPC starts from one-meter road waypoints.
        self.position_transforms = [waypoint.transform for waypoint in self.map.generate_waypoints(1.0)]
        if not self.position_transforms:
            raise RuntimeError(f'No one-meter road waypoints found in {map_name}')

        self.width, self.height = int(width), int(height)
        self.timeout = float(timeout)
        self.warmup_frames = int(warmup_frames)
        self.num_npcs = int(num_npcs)
        self.map_name = map_name
        self.tm_port = int(tm_port)
        self.fixed_delta_seconds = float(fixed_delta_seconds)
        self.closed = False
        self.traffic_manager_shutdown = False
        self.owned_actors = []
        self.last_cleanup = {'completed': True, 'owned_actor_ids': [], 'remaining_actor_ids': [], 'cleanup_errors': []}
        self.original_settings = self.world.get_settings()
        if self.original_settings.synchronous_mode:
            raise RuntimeError('Collector requires an asynchronous world before taking control')
        self.original_weather = self.world.get_weather()
        self.traffic_manager_cache = []
        if traffic_cache_dir is not None:
            self.traffic_manager_cache = self._prepare_traffic_manager_cache(traffic_cache_dir)
        self.traffic_manager = self.client.get_trafficmanager(self.tm_port)
        if self.traffic_manager.get_port() != self.tm_port:
            raise RuntimeError(f'Connected Traffic Manager port {self.traffic_manager.get_port()} does not match owned port {self.tm_port}')

        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.fixed_delta_seconds
        try:
            self.world.apply_settings(settings)
            self.traffic_manager.set_synchronous_mode(True)
        except Exception:
            self.world.apply_settings(self.original_settings)
            self.world.set_weather(self.original_weather)
            raise

    def _prepare_traffic_manager_cache(self, cache_root):
        """Build this map's TM cache outside CARLA's installed files."""
        cache_root = os.path.abspath(cache_root)
        os.makedirs(cache_root, exist_ok=True)
        self.client.set_files_base_folder(cache_root)
        version = self.client.get_server_version()
        required_files = self.client.get_required_files('TM', False)
        cache_records = []
        for filename in required_files:
            cache_path = os.path.join(cache_root, version, filename)
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if not os.path.isfile(cache_path):
                self.world.get_map().cook_in_memory_map(cache_path)
            with open(cache_path, 'rb') as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            cache_records.append({
                'relative_path': os.path.relpath(cache_path, cache_root),
                'sha256': digest,
            })
        return cache_records

    @staticmethod
    def _await_frame(sensor_queue, frame_id, timeout):
        """Discard old callbacks and return only the requested simulation frame."""
        while True:
            image = sensor_queue.get(timeout=timeout)
            if image.frame == frame_id:
                return image
            if image.frame > frame_id:
                raise RuntimeError(f'Sensor skipped frame {frame_id}; received {image.frame}')

    @staticmethod
    def _carla_transform_matrix(transform):
        return np.asarray(ClientSideBoundingBoxes.get_matrix(transform), dtype=np.float64)

    def _snapshot_boxes(self, npc_actors, snapshot, ego_to_world):
        boxes = []
        for actor in npc_actors:
            actor_snapshot = snapshot.find(actor.id)
            if actor_snapshot is None:
                raise RuntimeError(f'Vehicle {actor.id} is absent from frame {snapshot.frame}')
            local_corners = ClientSideBoundingBoxes._create_bb_points(actor).T
            box_transform = carla.Transform(actor.bounding_box.location, actor.bounding_box.rotation)
            actor_to_world = self._carla_transform_matrix(actor_snapshot.get_transform())
            box_to_actor = self._carla_transform_matrix(box_transform)
            boxes.append(np.linalg.inv(ego_to_world) @ actor_to_world @ box_to_actor @ local_corners)
        return np.asarray(boxes, dtype=np.float32).reshape(-1, 4, 8)

    def _spawn_npcs(self, ego_transform, blueprints):
        """Sample NPCs from cached one-meter waypoints as DISeR does."""
        distances = [tr_dist(ego_transform, transform) for transform in self.position_transforms]
        waypoint_ids = sorted(range(len(distances)), key=lambda i: distances[i] if distances[i] > 2 else 10000)
        agents = []
        for waypoint_id in waypoint_ids:
            if len(agents) >= self.num_npcs:
                break
            if np.random.uniform() > 0.05:
                continue
            waypoint_transform = self.position_transforms[waypoint_id]
            blueprint = np.random.choice(blueprints)
            if blueprint.has_attribute('color'):
                rgb = (np.random.uniform(0.0, 1.0, 3) * 255).astype(int)
                blueprint.set_attribute('color', f'{rgb[0]},{rgb[1]},{rgb[2]}')
            location = waypoint_transform.location
            transform = carla.Transform(
                carla.Location(location.x, location.y, location.z + 0.05),
                carla.Rotation(pitch=waypoint_transform.rotation.pitch,
                              yaw=waypoint_transform.rotation.yaw,
                              roll=waypoint_transform.rotation.roll))
            try:
                vehicle = self.world.spawn_actor(blueprint, transform)
            except Exception:
                # A nearby actor can occupy this waypoint; try another one.
                continue
            self.owned_actors.append(vehicle)
            vehicle.set_autopilot(True, tm_port=self.tm_port)
            agents.append(vehicle)
        return agents

    def capture(self, rig, scene_seed, sample_id=0):
        """Capture one sample; rig rows are [x, y, z, pitch, yaw, FoV] in CARLA units."""
        if self.closed or self.traffic_manager_shutdown:
            raise RuntimeError('Collector is closed')
        if self.owned_actors:
            raise RuntimeError('Previous sample still has owned actors; clean them up before capturing again')
        rig = np.asarray(rig, dtype=np.float64)
        if rig.ndim != 2 or rig.shape[1] != 6 or not 1 <= len(rig) <= 6:
            raise ValueError('Rig must contain between one and six [x, y, z, pitch, yaw, FoV] cameras')
        if not np.isfinite(rig).all():
            raise ValueError('Camera configuration contains non-finite values')

        rng_state = np.random.get_state()
        cameras = []
        sample = None
        try:
            np.random.seed(int(scene_seed))
            self.traffic_manager.set_random_device_seed(int(scene_seed))
            weather_keys = list(weather_ps)
            weather_weights = np.asarray([weather_ps[key] for key in weather_keys], dtype=np.float64)
            weather_weights /= weather_weights.sum()
            weather_key = weather_keys[int(np.random.choice(len(weather_keys), p=weather_weights))]
            weather = name2weather[weather_key]
            self.world.set_weather(weather)

            ego_bp = self.world.get_blueprint_library().find('vehicle.tesla.model3')
            ego = None
            ego_transform = None
            for _ in range(20):
                waypoint_transform = self.position_transforms[int(np.random.randint(len(self.position_transforms)))]
                location = waypoint_transform.location
                ego_transform = carla.Transform(
                    carla.Location(location.x, location.y, location.z + 0.05),
                    carla.Rotation(pitch=waypoint_transform.rotation.pitch,
                                  yaw=waypoint_transform.rotation.yaw,
                                  roll=waypoint_transform.rotation.roll))
                try:
                    ego = self.world.spawn_actor(ego_bp, ego_transform)
                    break
                except Exception:
                    continue
            if ego is None:
                raise RuntimeError('CARLA failed to spawn the ego vehicle at 20 sampled road waypoints')
            self.owned_actors.append(ego)
            ego.set_autopilot(True, tm_port=self.tm_port)

            npc_blueprints = self.world.get_blueprint_library().filter('vehicle.*')
            npcs = self._spawn_npcs(ego_transform, npc_blueprints)
            cameras, intrinsics = get_cameras(
                rig.tolist(), None, rig[0, 5], self.world,
                self.width, self.height, ego, None, False, owned_actors=self.owned_actors)
            extrinsics, camera_world_poses, camera_ego_poses, rgb, frame_ids = [], [], [], [], []

            target_frame = None
            for _ in range(self.warmup_frames + 1):
                target_frame = self.world.tick()
                images = [self._await_frame(camera['queue'], target_frame, self.timeout)
                          for camera in cameras]
            snapshot = self.world.get_snapshot()
            if snapshot.frame != target_frame or any(image.frame != snapshot.frame for image in images):
                raise RuntimeError('Camera images and CARLA snapshot are from different frames')

            ego_snapshot = snapshot.find(ego.id)
            if ego_snapshot is None:
                raise RuntimeError(f'Ego vehicle is absent from frame {snapshot.frame}')
            ego_to_world = self._carla_transform_matrix(ego_snapshot.get_transform())
            world_to_ego = np.linalg.inv(ego_to_world)
            optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                           [1., 0., 0., 0.], [0., 0., 0., 1.]])
            right_to_carla = np.diag([1., -1., 1., 1.])
            for camera, image in zip(cameras, images):
                camera_to_world = self._carla_transform_matrix(image.transform)
                camera_to_ego = world_to_ego @ camera_to_world
                extrinsics.append(optical_from_carla @ np.linalg.inv(camera_to_ego) @ right_to_carla)
                camera_world_poses.append(camera_to_world)
                camera_ego_poses.append(camera_to_ego)
                pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
                    image.height, image.width, 4)[:, :, :3][:, :, ::-1].copy()
                rgb.append(np.moveaxis(pixels, -1, 0))
                frame_ids.append(int(image.frame))

            boxes = self._snapshot_boxes(npcs, snapshot, ego_to_world)
            sample = {
                'image': np.asarray(rgb, dtype=np.uint8),
                'intrinsics': np.asarray(intrinsics, dtype=np.float32),
                'extrinsics': np.asarray(extrinsics, dtype=np.float32),
                'camera_world_poses_carla': np.asarray(camera_world_poses, dtype=np.float64),
                'camera_ego_poses_carla': np.asarray(camera_ego_poses, dtype=np.float64),
                'ego_world_pose_carla': ego_to_world,
                'vehicle_boxes_ego_carla': boxes,
                'rgb_frame_ids': np.asarray(frame_ids, dtype=np.int64),
                'snapshot_frame': int(snapshot.frame),
                'rig_configuration': rig,
                'metadata': {
                    'sample_id': int(sample_id), 'scene_seed': int(scene_seed),
                    'traffic_manager_seed': int(scene_seed),
                    'map_name': self.map_name,
                    'spawn_distribution': 'random CARLA road waypoint transforms at 1.0 m spacing, matching DISeR init_env',
                    'weather_key': int(weather_key),
                    'weather_values': {
                        name: float(getattr(weather, name)) for name in (
                            'cloudiness', 'precipitation', 'precipitation_deposits',
                            'wind_intensity', 'sun_azimuth_angle', 'sun_altitude_angle',
                            'fog_density', 'fog_distance', 'fog_falloff', 'wetness',
                            'scattering_intensity', 'mie_scattering_scale',
                            'rayleigh_scattering_scale', 'dust_storm')
                        if hasattr(weather, name)
                    },
                    'requested_npcs': self.num_npcs,
                    'actual_npcs': len(npcs),
                    'npc_ids': [int(actor.id) for actor in npcs],
                    'npc_world_poses_carla': [
                        self._carla_transform_matrix(snapshot.find(actor.id).get_transform()).tolist()
                        for actor in npcs],
                    'sensor_frame_match': frame_ids == [int(snapshot.frame)] * len(cameras),
                    'width': self.width, 'height': self.height,
                    'camera_count': len(cameras),
                    'camera_order': [f'camera_{index}' for index in range(len(cameras))],
                    'fixed_delta_seconds': self.fixed_delta_seconds,
                    'synchronous_mode': True,
                    'ego_pose_convention': 'camera and ego poses use CARLA x-forward, y-right, z-up',
                    'extrinsics_convention': 'CVT ego-right-handed to optical x-right, y-down, z-forward',
                    'server_version': self.client.get_server_version(),
                    'client_version': self.client.get_client_version(),
                    'platform': sys.platform,
                    'traffic_manager_cache': self.traffic_manager_cache,
                },
            }
        finally:
            self.last_cleanup = self._destroy_owned_actors(cameras)
            np.random.set_state(rng_state)
            if not self.last_cleanup['completed']:
                capture_error = sys.exc_info()[1]
                raise RuntimeError(
                    f'Failed to clean up sample actors: {self.last_cleanup["cleanup_errors"]}; '
                    f'remaining={self.last_cleanup["remaining_actor_ids"]}; '
                    f'capture_error={capture_error}') from capture_error
        sample['cleanup'] = self.last_cleanup
        return sample

    def _destroy_owned_actors(self, cameras=None):
        actors = list(self.owned_actors)
        errors = []
        for actor in actors:
            if actor.type_id.startswith('sensor.camera'):
                try:
                    actor.stop()
                except Exception as error:
                    errors.append(f'stop sensor {actor.id}: {error}')

        # Stop active TM registrations before destroying their vehicle actors.
        autopilot_actors = [actor for actor in actors if actor.type_id.startswith('vehicle.')]
        unsafe_to_destroy = set()
        if not self.traffic_manager_shutdown:
            for actor in autopilot_actors:
                try:
                    # is_alive is cached and can be false until the first world tick.
                    actor.set_autopilot(False, tm_port=self.tm_port)
                except Exception as error:
                    errors.append(f'disable autopilot for vehicle {actor.id}: {error}')
                    unsafe_to_destroy.add(int(actor.id))
        if autopilot_actors and not self.traffic_manager_shutdown:
            try:
                self.world.tick()
            except Exception as error:
                errors.append(f'tick after Traffic Manager unregister: {error}')
                unsafe_to_destroy.update(int(actor.id) for actor in autopilot_actors)

        destroy_attempted = False
        for actor in reversed(actors):
            if int(actor.id) in unsafe_to_destroy:
                continue
            try:
                # Send destroy for tracked IDs even when the client cache says dead.
                actor.destroy()
                destroy_attempted = True
            except Exception as error:
                errors.append(f'destroy actor {actor.id}: {error}')

        if destroy_attempted:
            try:
                self.world.tick()
            except Exception as error:
                errors.append(f'tick after actor destruction: {error}')
        try:
            present_ids = {int(actor.id) for actor in self.world.get_actors()}
            remaining = [int(actor.id) for actor in actors if int(actor.id) in present_ids]
        except Exception as error:
            errors.append(f'verify owned actors against world actor list: {error}')
            remaining = [int(actor.id) for actor in actors]
        self.owned_actors = [actor for actor in actors if int(actor.id) in remaining]
        result = {'completed': not remaining and not errors,
                  'owned_actor_ids': [int(actor.id) for actor in actors],
                  'remaining_actor_ids': remaining, 'cleanup_errors': errors}
        self.last_cleanup = result
        return result

    def close(self):
        """Destroy any remaining task actors and restore world settings/weather."""
        if self.closed:
            return self.last_cleanup
        cleanup = self._destroy_owned_actors()
        shutdown_errors = []
        if not self.traffic_manager_shutdown:
            try:
                # This collector owns a dedicated TM port; shut down only that worker.
                self.traffic_manager.shut_down()
                self.traffic_manager_shutdown = True
            except Exception as error:
                shutdown_errors.append(str(error))

        if not cleanup['completed'] and self.traffic_manager_shutdown:
            previous_errors = cleanup['cleanup_errors']
            cleanup = self._destroy_owned_actors()
            cleanup['first_cleanup_errors'] = previous_errors

        restoration_errors = []
        if cleanup['completed'] or self.traffic_manager_shutdown:
            for restore in (lambda: self.world.apply_settings(self.original_settings),
                            lambda: self.world.set_weather(self.original_weather)):
                try:
                    restore()
                except Exception as error:
                    restoration_errors.append(str(error))
        else:
            restoration_errors.append('World settings/weather left unchanged because the Traffic Manager did not shut down')
        cleanup['traffic_manager_shutdown_errors'] = shutdown_errors
        cleanup['restoration_errors'] = restoration_errors
        cleanup['completed'] = (cleanup['completed'] and self.traffic_manager_shutdown
                                and not shutdown_errors and not restoration_errors)
        self.closed = cleanup['completed']
        self.last_cleanup = cleanup
        return cleanup

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


if __name__ == "__main__":
    c = CarlaClient()
    c.rollout()
    sessions = c.rollout(cameras=[[1.0,1.0,0.0,0.0],
                                  [1.0,1.0,0.0,0.0]])
    print(len(sessions))
    print(len(sessions[0][0]))
    print(sessions[0][0][0].shape)

    sessions = c.rollout(cameras=[[1.0,1.0,0.0,0.0],
                                  [1.0,1.0,0.0,0.0]])
    print(len(sessions))
    print(len(sessions[0][0]))
    print(sessions[0][0][0].shape)

def scrape(host='127.0.0.1', port=2000, width=400, height=225, timeout=30.0, ntrials=250, pref=150,
           calibf='./nusccalib.json', outf=None, start_ix=50, ncarcalib='./nuscncars.json',
           rnd_seed=42, headless=False, skipframes=10,

           map_name='Town03',  # set the map (01-05)

           fix_nnpcs=2,  # set to an integer to fix the number of npcs per scene (0 or greater int)
           uniform_nnpcs=False,  # set true to uniformly sample from the number of npcs

           p_assets=1.0,  # fraction of assets to use (float between 0 and 1)

           car_color_range=0.5,  # each color will be Unif(0.5-car_color_range, 0.5+car_color_range) (float between 0 and 0.5)
           og_color=False,  # set true to leave the color to the default

           weather_max=None,  # weather parameters will be Unif(0, weather_max*100) if set (float between 0 and 1)

           nnpc_position_std=0.0,  # (meters) npc initial position uniform noise half-width (float non-negative)

           nnpc_yaw_std=0.0,  # (degrees) npc initial heading uniform noise half-width (float non-negative)

           motion_blur_strength=None,  # determines amount of motion blur (float between 0 and 1)

           cam_yaw_adjust=0.0,  # (degrees) uniform half-width
           cam_fov_adjust=0.0,  # (degrees) uniform half-width

           filter_occluded=False,
           ):
    np.random.seed(rnd_seed)
    pos_inits, pos_agents, world, calib, car_bp, pos_weathers, scene_names, ncarinfo, client = init_env(host, port, width, height, timeout, calibf,
                                                                                                        ncarcalib, rnd_seed, map_name, p_assets)

    if headless:
        display, clock = None, None
    else:
        pygame.init()
        display = pygame.display.set_mode((width, height), pygame.HWSURFACE | pygame.DOUBLEBUF)
        clock = pygame.time.Clock()

    weather_prob = [weather_ps[i] for i in range(len(pos_weathers))]
    weather_prob = np.array(weather_prob) / sum(weather_prob)
    current_ix = 0  # current viewable camera

    trial_ixes = list(range(ntrials))
    # check folders that have already been made
    if outf is not None:
        trial_fs = glob(os.path.join(outf, '*'))
        trial_ixes = [ix for ix in trial_ixes if os.path.join(outf, str(ix)) not in trial_fs]
        print('SOME FILES MIGHT ALREADY EXIST!!!!!!!!!! ntrials:', ntrials, 'num left:', len(trial_ixes))

    for trial in trial_ixes:
        t0 = time()
        init_ix = np.random.randint(len(pos_inits))

        # nnpcs
        if fix_nnpcs is not None:
            nnpc = fix_nnpcs
        else:
            if uniform_nnpcs:
                print('nnpcs uniform')
                nnpc = np.random.choice(ncarinfo[:, 0])
            else:
                print('nnpcs nuscenes distribution')
                nnpc = np.random.choice(ncarinfo[:, 0], p=ncarinfo[:, 1] / ncarinfo[:, 1].sum())

        if weather_max is not None:
            print('weather random', weather_max)
            chosen_weather = carla.WeatherParameters(cloudiness=np.random.uniform(0.0, 100.0*weather_max),
                                                     precipitation=np.random.uniform(0.0, 100.0*weather_max),
                                                     precipitation_deposits=np.random.uniform(0.0, 100.0*weather_max),
                                                     wind_intensity=np.random.uniform(0.0, 100.0*weather_max),
                                                     wetness=np.random.uniform(0.0, 100.0*weather_max),
                                                     fog_density=np.random.uniform(0.0, 100.0*weather_max),
                                                     sun_altitude_angle=np.random.uniform(-90.0, 0.0) if np.random.uniform(0.0, 1.0) < 0.1 else np.random.uniform(0.0, 90.0*(1.0 - weather_max))
                                                     )
        else:
            print('weather categorical')
            weather_ix = int(np.random.choice(list(range(len(pos_weathers))), p=weather_prob))
            chosen_weather = name2weather[pos_weathers[weather_ix]]

        calib_ix = np.random.randint(len(calib))
        cam_adjust = {cam: {'yaw': np.random.uniform(-cam_yaw_adjust, cam_yaw_adjust),
                            'fov': np.random.uniform(-cam_fov_adjust, cam_fov_adjust)} for cam in CAMORDER}
        print('cam_adjust:', cam_adjust)

        current_ix, data = scrape_single(world, car_bp, pos_inits[init_ix], clock, display, nnpc,
                                        pos_agents, pos_inits, chosen_weather, pref, width, height,
                                        calib[calib_ix], current_ix, start_ix, headless, car_color_range,
                                        og_color, nnpc_position_std, nnpc_yaw_std, motion_blur_strength,
                                        cam_adjust, filter_occluded)

        if outf is not None:
            save_data(data, outf, trial, scene_names[calib_ix], skipframes, cam_adjust)
        t1 = time()
        print('finished episode number', trial, 'in time', t1 - t0)
    if not headless:
        pygame.quit()
