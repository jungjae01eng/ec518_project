"""Original DISeR vehicle-only environment and supported baseline CLI."""

from copy import copy, deepcopy
import cv2
import gym
from gym import spaces
import json
import numpy as np
from nuscenes.utils.data_classes import Box
import os
from pyquaternion import Quaternion
import random
from time import time
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import torch.utils.checkpoint
import traceback
import yaml
from pathlib import Path

# Resolve the vendored CVT and assets when launched from the repository root.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_ROOT / 'cross_view_transformers'))
os.environ.setdefault('TORCH_HOME', str(SOURCE_ROOT.parent / '.cache/torch'))
os.environ.setdefault('MPLCONFIGDIR', str(SOURCE_ROOT.parent / '.cache/matplotlib'))

import carla
from cross_view_transformers import cross_view_transformer
from cross_view_transformers.cross_view_transformer.losses import BinarySegmentationLoss
from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
from av_rig_design.perception.vehicle import BEVModel, dx, bx, nx
from av_rig_design.camera_design.ppo import SaveOnBestTrainingRewardCallback
from av_rig_design.camera_design.space import camera_action_spec
from av_rig_design.simulation.carla import CarlaClient
from stablebaselines3.common.policies import ActorCriticPolicy
from stablebaselines3 import PPO
from stablebaselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
from stablebaselines3.common.monitor import Monitor
from stablebaselines3.common.logger import configure
from av_rig_design.output_paths import default_output

"""
Documentation:
    gt_1/bboxes_1 describe all vehicles on the fixed BEV grid. The original
    step path uses gt_1 for both reward and perception fitting. gt_2/bboxes_2
    retain the upstream visible-vehicle interface.

"""

def set_global_seeds(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

def make_env(rank,
             perception,
             update,
             scale,
             penalty,
             bs,
             num_npcs,
             viz=False,
             optimizer=None,
             scheduler=None,
             episode_len=6,
             seed=0,
             single_cam=False,
             port=2000,
             tm_port=8000,
             mesh=False,
             rescale_reward=False,
             reward_max=0.5,
             host='127.0.0.1',
             carla_options=None):
    """
    Utility function for multiprocessed env.

    :param rank: (int) index of the subprocess
    :param seed: (int) the inital seed for RNG
    """
    def _init():
        env = CARLAEnv(rank,
                       port=port,
                       tm_port=tm_port,
                       perception=perception,
                       update=update,
                       scale=scale,
                       penalty=penalty,
                       bs=bs,
                       num_npcs=num_npcs,
                       viz=viz,
                       optimizer=optimizer,
                       scheduler=scheduler,
                       episode_len=episode_len,
                       single_cam=single_cam,
                       mesh=mesh,
                       rescale_reward=rescale_reward,
                       reward_max=reward_max,
                       host=host,
                       carla_options=carla_options)
        env.seed(seed + rank)
        return env
    set_global_seeds(seed)
    return _init

class CARLAEnv(gym.Env):
    """Custom Environment that follows gym interface"""
    """
    What does this environment do?

    1. For every step, we choose whether or not to place a camera and where to place it
    2. Then we collect images on all cameras we've placed
    3. We run inference on the scene and compute IoU
    4. IoU serves as reward
    5. End episode after self.rollout_length steps

    """
    metadata = {'render.modes': ['human']}

    def __init__(self, rank,
                 port=2000,
                 tm_port=8000,
                 perception=None,
                 update=True,
                 scale=1,
                 penalty=0,
                 bs=1,
                 num_npcs=15,
                 viz=False,
                 optimizer=None,
                 scheduler=None,
                 episode_len=6,
                 single_cam=False,
                 mesh=False,
                 rescale_reward=False,
                 reward_max=0.5,
                 direct_cameras=False,
                 host='127.0.0.1',
                 carla_options=None):
        """
        :rank: the index of the env if running with multiple cpus, otherwise set to 0
        :perception: perception network
        :update: boolean for whether or not to train/finetune perception network with RL
        :scale: scale the reward by this value by multiplication
        :penalty: penalty each time a camera is added, this value is subtracted from reward
        :bs: batch size , e.g. number of images collected from CARLA at each step
        :num_npcs: number of non player characters, i.e. other vehicles, rendered in CARLA
        :viz: boolean for whether to save images for visualizing rig and predictions
        :optimizer: optimizer for training/finetuning perception network
        :episode_len: length of the episode before resetting
        :single_cam: boolean specifying whether it's a single camera env, which changes formulation slightly
        """
        super(CARLAEnv, self).__init__()

        # Initialization
        self.cameras = []
        self.steps = 0
        self._closed = False
        self.last_cleanup = None
        self.obs_fxn = self._get_obs
        self.perception = None
        self.device = torch.device("cuda:0")
        self.update = update
        if perception:
            self.perception = perception
            self.network_params = perception.network.state_dict()
        if update:
            self.optimizer = optimizer
            self.scheduler = scheduler
            self.loss = BinarySegmentationLoss()
            #self.loss = nn.BCEWithLogitsLoss()
            #self.loss = torch.nn.BCEWithLogitsLoss()
            #MultipleLoss({'bce': torch.nn.BCEWithLogitsLoss(), 'bce_weight': 1.0})

        # Parameters
        self.rollout_length = episode_len
        self.max_images = self.rollout_length
        self.cam_thresh = 0.5
        self.scale = scale
        self.penalty = penalty
        self.viz = viz
        self.single_cam = single_cam
        self.mesh = mesh
        self.rescale_reward = rescale_reward
        self.reward_max = reward_max
        self.direct_cameras = direct_cameras
        self.buffer = {"obs":[], "gt":[]}

        """
        action space: camera placement confidence, x, y, pitch, yaw

        we're going to push a padding trick for dynamic input: pad to be as large as possible
        and indicate how many inputs there are with a discrete value

        checked the bounds for x, y: x=2.090605, y=0.997059, z=0.692648

        We will normalize between -1 to 1 and then rescale
        """
        # The shared runtime and legacy vehicle path use identical native bounds.
        native_ranges, _ = camera_action_spec(False)
        (self.cam_thresh_range, self.x_range, self.y_range, self.z_range,
         self.pitch_range, self.yaw_range, self.fov_range) = native_ranges
        self.ranges, fixed = camera_action_spec(self.single_cam)
        if self.single_cam:
            self.cam_thresh_range, self.z_range, self.pitch_range, self.fov_range = self.ranges
            self.def_x, self.def_y, self.def_yaw = fixed['x'], fixed['y'], fixed['yaw']
        self.action_space = spaces.Box(-1., 1., shape=(len(self.ranges),), dtype=np.float32)

        # For mesh, we don't predict z
        if self.mesh:
            self.action_space = spaces.Box(low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]),
                                           high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                                           dtype=np.float32)
            self.ranges = [self.cam_thresh_range,
                           self.x_range,
                           self.y_range,
                           self.pitch_range,
                           self.yaw_range,
                           self.fov_range]

        self.bs = bs
        self.image_shape = (self.bs,self.max_images,3,224,400)
        self.intrin_shape = (self.bs,self.max_images,3,3)
        self.extrin_shape = (self.bs,self.max_images,4,4)
        self.observation_space = spaces.Dict(
            spaces={
                # Capture already supplies RGB fractions; preserve them in vector buffers.
                "image": spaces.Box(0.0, 1.0, self.image_shape, dtype=np.float32),
                "intrinsics": spaces.Box(-np.inf, np.inf, self.intrin_shape, dtype=np.float32),
                "extrinsics": spaces.Box(-np.inf, np.inf, self.extrin_shape, dtype=np.float32),
                "cameras": spaces.Box(0,self.max_images, (1,), dtype=np.uint8),
            }
        )

        self.device = next(self.perception.parameters()).device if self.perception is not None else torch.device('cpu')

        # Create CARLA client w/ server connection
        port = port + rank * 2
        tm_port = tm_port + 100 * rank
        self.carla = CarlaClient(host=host, port=port, tm_port=tm_port, bs=bs, num_npcs=num_npcs, **(carla_options or {}))

    def step(self, u):
        # this first part is just for our evaluation
        if self.direct_cameras:
            self.cameras = u
            obs, gt_1, gt_2 = self.obs_fxn()
            pred_bev, reward, loss, processed_obs = self._run_perception(copy(obs), gt_1, gt_2)
            return reward

        u = self._rescale(u)
        cam_conf = u[0]
        reward = 0
        if self.single_cam:
            u = [cam_conf, self.def_x, self.def_y, u[1], u[2], self.def_yaw, u[3]]
        elif self.mesh:
            from av_rig_design.simulation.mesh import xz_to_xyz
            _, z, _ = xz_to_xyz(u[1], u[2], 1.48832, False)
            u = [u[0], u[1], u[2], float(z), u[3], u[4], u[5]]

        if cam_conf > self.cam_thresh:
            self.cameras.append(u[1:])
            if self.single_cam:
                self.cameras = [u[1:]]

        self.steps += 1
        obs, gt_1, gt_2 = self.obs_fxn()
        pred_bev, reward, loss, processed_obs = self._run_perception(copy(obs), gt_1, gt_2)
        if self.update and self.cameras:
            loss = self._train(copy(obs), gt_1)

        if self.rescale_reward:
            e_min = 0
            e_max = self.reward_max
            reward = (2*(np.minimum(reward, e_max) - e_min) / (e_max - e_min) - 1) # scale it to [-1,1]

        if cam_conf > self.cam_thresh:
            reward -= self.penalty

        if self.viz:
            self.perception.viz(processed_obs, gt_1, pred_bev, self.steps)

        done = True if self.steps % self.rollout_length == 0 else False

        """ logging """
        print("Reward: {}, Loss: {}, Cam placement: {}, Cameras: {}, X: {}, Y: {}, Z: {}, Pitch: {}, Yaw: {}, FoV: {}".format(reward, loss, cam_conf, len(self.cameras), u[1], u[2], u[3], u[4], u[5], u[6]))

        # cleaning up memory
        del processed_obs
        del loss
        return obs, reward, done, {}

    def reset(self):
        """ logging """
        print("*** Resetting ***")
        #self.carla.update_scene()
        self.steps = 0
        self.cameras = []
        obs, _, _ = self._get_obs()
        return obs

    def close(self):
        """Release owned resources; an incomplete close remains retryable."""
        if self._closed:
            return self.last_cleanup
        try:
            self.last_cleanup = self.carla.close()
        except BaseException:
            self.last_cleanup = self.carla.last_cleanup
            raise
        report = self.last_cleanup or {}
        self._closed = not (report.get('pending') or report.get('cleanup_errors') or report.get('remaining_actor_ids'))
        if self._closed:
            self.cameras = []
        return self.last_cleanup

    def render(self, mode='human', close=False):
        pass

    def _get_obs(self):
        """
        returns: B x N x C x H x W
        """

        if len(self.cameras):
            # Assuming one session (thus only indexing 0)
            session = self.carla.rollout(self.cameras)[0]
            extrins = self.carla.last_capture['extrinsics']
            imgs = session[0]
            intrins = session[1]

            #_, intrins, extrins = self._get_info_offline(self.cameras)

            boxes_1 = session[2]
            boxes_2 = session[3]
            bev_1 = self._all_boxes_to_bev(boxes_1)
            bev_2 = self._all_boxes_to_bev(boxes_2)

            # Logic for padding dynamic input
            # We later will remove padding -- this gets us past stablebaselines size checks
            if imgs.shape[1] < self.max_images:
                diff = self.max_images - imgs.shape[1]
                bs = imgs.shape[0]
                #image = np.repeat(np.expand_dims(np.random.rand(diff, *self.image_shape[1:]),0),bs,0)
                #i = np.repeat(np.expand_dims(np.eye(self.intrin_shape[1]),0),diff,0)
                #e = np.repeat(np.expand_dims(np.eye(self.extrin_shape[1]),0),diff,0)

                image = np.repeat(np.expand_dims(np.random.rand(diff, *self.image_shape[2:]),0),self.bs,0)
                i = np.repeat(np.expand_dims(np.eye(self.intrin_shape[2]),0),diff,0)
                e = np.repeat(np.expand_dims(np.eye(self.extrin_shape[2]),0),diff,0)

                #print(imgs.shape, image.shape)
                imgs = np.concatenate((imgs,image),axis=1)
                intrins = np.concatenate((intrins,i),axis=0)
                extrins = np.concatenate((extrins,e),axis=0)

            extrins = np.repeat(np.expand_dims(extrins,0),self.bs,0)
            intrins = np.repeat(np.expand_dims(intrins,0),self.bs,0)

            cameras = len(self.cameras)
        else:
            #imgs = np.expand_dims(np.zeros(self.image_shape),0)
            imgs = np.zeros(self.image_shape)
            #bev_1 = [np.zeros((1,200,200))]
            #bev_2 = [np.zeros((1,200,200))]
            bev_1 = np.repeat(np.expand_dims(np.zeros((1,200,200)),0),self.bs,0)
            bev_2 = np.repeat(np.expand_dims(np.zeros((1,200,200)),0),self.bs,0)
            #intrins = np.expand_dims(np.repeat(np.expand_dims(np.eye(self.intrin_shape[1]),0),self.max_images,0),0)
            #extrins = np.expand_dims(np.repeat(np.expand_dims(np.eye(self.extrin_shape[1]),0),self.max_images,0),0)
            intrins = np.repeat(np.expand_dims(np.repeat(np.expand_dims(np.eye(self.intrin_shape[2]),0),self.max_images,0),0),self.bs,0)
            extrins = np.repeat(np.expand_dims(np.repeat(np.expand_dims(np.eye(self.extrin_shape[2]),0),self.max_images,0),0),self.bs,0)
            cameras = 1

        #print(imgs.shape)
        #print(intrins.shape)
        #print(extrins.shape)
        #print(cameras)

        cameras = np.expand_dims(np.array(cameras),0)
        obs = {
            "image": np.asarray(imgs, dtype=np.float32),
            "intrinsics": np.asarray(intrins, dtype=np.float32),
            "extrinsics": np.asarray(extrins, dtype=np.float32),
            "cameras": np.asarray(cameras, dtype=np.uint8),
        }

        return obs, np.array(bev_1), np.array(bev_2)

    def _get_info_offline(self, cameras):
        width = 400
        height = 224
        cams = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
        with open('nusccalib.json', 'r') as reader:
            calib = json.load(reader)["scene-0129"]
        info = {}
        for k, cal in calib.items():
            if k == 'LIDAR_TOP':
                continue
            trans = [cal['trans'][0], -cal['trans'][1], cal['trans'][2]]
            intrins = np.identity(3)
            intrins[0, 2] = width / 2.0
            intrins[1, 2] = height / 2.0
            intrins[0, 0] = intrins[1, 1] = width / (2.0 * np.tan(cal['fov'] * np.pi / 360.0))
            coordmat = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
            rot = np.matmul(
                Quaternion(axis=[0, 0, 1], angle=np.radians(-(cal['yaw']))).rotation_matrix,
                #Quaternion(axis=[0, 1, 0], angle=np.radians(-(-10))).rotation_matrix,
                np.linalg.inv(coordmat))
            quat = Quaternion(matrix=rot)
            rc = quat.rotation_matrix @ np.array(trans)
            extrins = np.random.rand(4,4)
            extrins[:3,:3] = quat.rotation_matrix
            extrins[:3,3] = -1 * rc
            extrins[3,:] = np.array([0,0,0,1])
            info[k] = {'trans': trans, 'intrins': intrins,
                    'rot': quat, 'extrins': extrins}

        extrins = []
        intrins = []
        for idx in range(len(cameras)):
            cam = cams[idx]
            extrin = info[cam]["extrins"]
            intrin = info[cam]["intrins"]
            extrins.append(extrin)
            intrins.append(intrin)

        return np.expand_dims(np.stack(imgs),0), np.stack(intrins), np.stack(extrins)

    def _get_poses(self, cameras):
        """Return optical-from-egoRH for requested CARLA camera mounts."""
        optical = np.array([[0, 1, 0, 0], [0, 0, -1, 0],
                            [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
        ego_to_carla = np.diag([1., -1., 1., 1.])
        matrices = []
        for x, y, z, pitch, yaw, fov in cameras:
            mount = carla.Transform(carla.Location(x=float(x), y=float(y), z=float(z)),
                                    carla.Rotation(pitch=float(pitch), yaw=float(yaw)))
            matrices.append(optical @ np.linalg.inv(np.asarray(mount.get_matrix())) @ ego_to_carla)
        return np.stack(matrices)

    def _rescale(self, actions):
        """
        actions are normalized between -1 and 1, so we need to rescale
        """
        rescaled_actions = []
        min_value = -1.0
        max_value = 1.0
        for i, act in enumerate(actions):
            a = self.ranges[i][0]
            b = self.ranges[i][1]
            rescaled = (b-a) * (act - min_value) / (max_value - min_value) + a
            rescaled_actions.append(rescaled)
        return np.array(rescaled_actions)

    def _train(self, obs, gt_1):
        """Fit all replay records using the original two-update, six-record FIFO."""
        # Preserve RGB/calibration and targets before wrapper preprocessing.
        self.buffer["obs"].append({name: np.array(value, copy=True) for name, value in obs.items()})
        self.buffer["gt"].append(np.array(gt_1, copy=True))
        if len(self.buffer["obs"]) > 6:
            self.buffer["obs"].pop(0)
            self.buffer["gt"].pop(0)

        self.perception.train()
        total_loss = 0.0
        try:
            for _ in range(2):
                preds, gts = [], []
                for replay_obs, replay_gt in zip(self.buffer["obs"], self.buffer["gt"]):
                    prediction = self.perception(copy(replay_obs))
                    preds.append(prediction["bev"])
                    gts.append(torch.as_tensor(replay_gt, dtype=torch.float32, device=self.device))

                # The upstream code built this batch but optimized only its last sample.
                pred_batch = torch.cat(preds, 0)
                gt_batch = torch.cat(gts, 0)
                self.optimizer.zero_grad()
                loss = self.loss({"bev": pred_batch}, {"bev": gt_batch})
                loss.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                total_loss += loss.item()
            return total_loss / 2
        finally:
            self.perception.eval()

    def _run_perception(self, obs, gt_1, gt_2):
        """
        Function to compute the reward (IoU) and update perception network when self.update is True

        :obs: dictionary containing images, extrinsics, intrinsics, and cam indices
        :gt_1: bev map containing ALL vehicles in the scene --> we use this for the reward
        :gt_2: inherited visible-only target; the active step fits full-grid gt_1

        :return: predicted bev map, reward (self.scale x IoU), loss, and processed obs (i.e. padding removed)
        """
        # A reset placeholder has no physical camera and supplies no PM training data.
        if not self.cameras:
            return torch.zeros_like(torch.as_tensor(gt_1)), 0.0, 0.0, obs
        self.perception.eval()
        with torch.no_grad():
            pred = self.perception(obs)

        #print(pred["bev"].shape)
        #print(gt_1.shape)

        loss = 0
        """
        if self.update and len(self.cameras) > 0:
            gt_2 = torch.tensor(gt_2).to(self.device)
            #print(torch.max(gt_2), torch.min(gt_2))
            #print(torch.max(pred['bev']))
            loss = self.loss(pred, {"bev": gt_2})
            #loss = self.loss(pred['bev'], gt_2)
            loss.backward()
            loss = loss.item()
            gt_2 = gt_2.detach().cpu().numpy()

            # Accumulated Gradient Approach
            if self.steps % 120 == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
            self.network_params = self.perception.network.state_dict()
        """

        reward = self._compute_reward(copy(pred["bev"]), gt_1)
        reward *= self.scale
        return pred["bev"], reward, loss, obs

    def _compute_reward(self, pred, gt):
        """
        compute iou
        """
        thresholds=torch.FloatTensor([0.4])
        label = torch.tensor(gt).to(self.device)
        pred = pred.detach().cpu().sigmoid().reshape(-1)
        label = label.detach().cpu().bool().reshape(-1)
        pred = pred[:, None] >= thresholds[None]
        label = label[:, None]
        tp = (pred & label).sum(0)
        fp = (pred & ~label).sum(0)
        fn = (~pred & label).sum(0)
        ious = tp / (tp + fp + fn + 1e-7)
        return float(ious[0])

    def _all_boxes_to_bev(self, boxes):
        """
        returns a list of bev maps -- one per sample
        """
        bevs = []
        for box in boxes:
            bev, _ = self._boxes_to_bev(np.array(box))
            bevs.append(bev)
        return bevs

    def _boxes_to_bev(self, gt):
        """
        converts 3d cuboids into bev map
        """
        def get_box(box, box_index):
            diffw = box[:3, 1] - box[:3, 2]
            diffl = box[:3, 0] - box[:3, 1]
            diffh = box[:3, 4] - box[:3, 0]

            center = (box[:3, 4] + box[:3, 2]) / 2
            # carla flips y axis
            center[1] = -center[1]

            dims = [np.linalg.norm(diffw), np.linalg.norm(diffl), np.linalg.norm(diffh)]
            if 0 in dims: return None

            # might need to be transposed? nvm
            rot = np.zeros((3, 3))
            rot[:, 1] = diffw / dims[0]
            rot[:, 0] = diffl / dims[1]
            rot[:, 2] = diffh / dims[2]

            try:
                quat = Quaternion(matrix=rot, atol=5e-8)
            except ValueError as error:
                # Keep the original geometry failure, but include the box data needed to diagnose it.
                raw_edges = np.column_stack((diffl, diffw, diffh))
                edge_dot_products = raw_edges.T @ raw_edges
                orthogonality_error = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
                determinant = float(np.linalg.det(rot))
                corners = np.array2string(box, precision=12, separator=', ', threshold=box.size)
                raise ValueError(
                    f'{error}; box_index={box_index}; corners={corners}; '
                    f'edge_lengths={np.asarray(dims).tolist()}; '
                    f'edge_dot_products={edge_dot_products.tolist()}; '
                    f'orthogonality_max_error={orthogonality_error}; determinant={determinant}'
                ) from error
            # again, carla flips y axis
            newquat = Quaternion(quat.w, -quat.x, quat.y, -quat.z)

            nbox = Box(center, dims, newquat)
            return nbox

        boxes = [get_box(box, box_index) for box_index, box in enumerate(gt)]

        img = np.zeros((int(nx[0]), int(nx[1])))
        for nbox in boxes:
            if nbox is None: continue
            # CVT's image rows/columns run opposite ego-RH forward/left.
            pts = -nbox.bottom_corners()[:2].T
            pts = np.round(
                (pts - bx[:2] + dx[:2] / 2.) / dx[:2]
            ).astype(np.int32)
            pts[:, [1, 0]] = pts[:, [0, 1]]
            cv2.fillPoly(img, [pts], 1.0)

        return np.expand_dims(img,0), boxes

def main():
    """Run the original vehicle baseline with its positional config/log argument."""
    # The original optional offline helper reads images set by the legacy CLI.
    global imgs
    TEST_MODE = 2
    log_dir = "./{}".format(sys.argv[1])
    ckpt_path = "model.ckpt"
    UPDATE = True
    SCALE = 1
    PENALTY = 0 #0.005
    VIZ = False
    NUM_CPU = 1
    BATCH_SIZE = 1
    num_npcs = 15
    optimizer = None
    scheduler = None
    CKPT_FREQ = 64
    LOAD_CKPT = None
    NUM_STEPS = 10000
    EPISODE_LEN = 6
    SINGLE_CAM = False
    PORT = 2000
    TM_PORT = 8000
    MESH = False
    RESCALE_REWARD = False
    REWARD_MAX = 0.5
    LR = 4e-5
    DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    FRESH_PM_OPTIMIZER = False
    CARLA_OPTIONS = {}
    HOST = '127.0.0.1'
    if sys.argv[1][-4:] == "yaml":
        with open(sys.argv[1], 'r') as fp:
            args = yaml.safe_load(fp)
        TEST_MODE = args["TEST_MODE"]
        log_dir = args["log_dir"]
        ckpt_path = args["ckpt_path"]
        UPDATE = args["UPDATE"]
        SCALE = args["SCALE"]
        PENALTY = args["PENALTY"]
        VIZ = args["VIZ"]
        NUM_CPU = args["NUM_CPU"]
        BATCH_SIZE = args["BATCH_SIZE"]
        num_npcs = args["NPCS"]
        CKPT_FREQ = args["CKPT_FREQ"]
        LOAD_CKPT = args["LOAD_CKPT"]
        NUM_STEPS = args["NUM_STEPS"]
        EPISODE_LEN = args["EPISODE_LEN"]
        SINGLE_CAM = args["SINGLE_CAM"]
        PORT = args["PORT"]
        TM_PORT = args["TM_PORT"]
        MESH = args["MESH"]
        RESCALE_REWARD = args["RESCALE_REWARD"]
        REWARD_MAX = args["REWARD_MAX"]

        if "LR" in args:
            LR = float(args["LR"])
        DEVICE = args.get('DEVICE', DEVICE)
        FRESH_PM_OPTIMIZER = args.get('FRESH_PM_OPTIMIZER', False)
        CARLA_OPTIONS = dict(args.get('CARLA', {}))
        HOST = args.get('HOST', HOST)
        print(args)

    # Defaults reserve one Eastern Time run; explicit paths keep the caller's choice.
    if log_dir is None:
        category = 'camera_design/experiment_a' if SINGLE_CAM else 'camera_design/experiment_b'
        log_dir = str(default_output(category, 'vehicle-baseline'))

    if TEST_MODE == 3:
        if NUM_CPU != 1:
            raise ValueError('The supported baseline uses one shared-PM DummyVecEnv')
        if LOAD_CKPT:
            raise ValueError('Complete checkpoint continuation is archived; this entry verifies fresh fitting only')
        if Path(log_dir + '.zip').exists():
            raise FileExistsError('Choose a fresh log/checkpoint path')
        Path(log_dir).mkdir(parents=True, exist_ok=False)

        # Use checkout-local assets while preserving the original PPO and PM classes.
        ckpt_path = str((SOURCE_ROOT.parent / ckpt_path).resolve())
        resolved_config = dict(args, log_dir=str(Path(log_dir).resolve()), ckpt_path=ckpt_path)
        with (Path(log_dir) / 'config.yaml').open('x') as stream:
            yaml.safe_dump(resolved_config, stream, sort_keys=False)
        carla_options = dict(CARLA_OPTIONS)
        carla_options.update(calibf=str(SOURCE_ROOT / 'nusccalib.json'),
                             ncarcalib=str(SOURCE_ROOT / 'nuscncars.json'))
        vector = environment = run_logger = None
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            hparams = deepcopy(ckpt['hyper_parameters'])
            for section in ('backbone', 'cross_view'):
                hparams['model']['encoder'][section]['image_width'] = 400
                hparams['model']['encoder'][section]['image_height'] = 224
            perception_net = BEVModel(ckpt_path, torch.device(DEVICE), image_size=(400, 224))
            perception_net.eval()
            if VIZ:
                perception_net.visualization_dir = Path(log_dir) / 'figures'
            if UPDATE:
                parameters = [parameter for parameter in perception_net.parameters() if parameter.requires_grad]
                optimizer = torch.optim.AdamW(parameters, lr=4e-7, weight_decay=1e-10)
                if not FRESH_PM_OPTIMIZER:
                    optimizer.load_state_dict(ckpt['optimizer_states'][0])
                    for group in optimizer.param_groups:
                        group['lr'] = LR
                scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, div_factor=10, pct_start=0.3,
                    final_div_factor=10, cycle_momentum=False, max_lr=LR, total_steps=1000000)
                if not FRESH_PM_OPTIMIZER:
                    scheduler.load_state_dict(ckpt['lr_schedulers'][0])
                    scheduler.total_steps = 100000
            callback = SaveOnBestTrainingRewardCallback(check_freq=CKPT_FREQ, log_dir=log_dir,
                update=UPDATE, hparams=hparams if UPDATE else None, verbose=2)

            # One process keeps CARLA ticking and PM optimizer state under one owner.
            environment = make_env(0, perception_net, UPDATE, SCALE, PENALTY, BATCH_SIZE, num_npcs,
                viz=VIZ, optimizer=optimizer, scheduler=scheduler, episode_len=EPISODE_LEN,
                single_cam=SINGLE_CAM, port=PORT, tm_port=TM_PORT, mesh=MESH,
                rescale_reward=RESCALE_REWARD, reward_max=REWARD_MAX,
                host=HOST, carla_options=carla_options)()
            vector = VecMonitor(DummyVecEnv([lambda: environment]), log_dir)
            policy_kwargs = dict(features_extractor_class=BEVFeatureExtractor,
                                 features_extractor_kwargs=dict(features_dim=2048, ckpt_path=ckpt_path))
            model = PPO('MultiInputPolicy', vector, n_steps=2, batch_size=2,
                        policy_kwargs=policy_kwargs, device=DEVICE, verbose=2)
            # Explicit logging avoids SB3's process-global or temporary default directory.
            run_logger = configure(log_dir, format_strings=['stdout'])
            model.set_logger(run_logger)
            start = time()
            model.learn(total_timesteps=NUM_STEPS, callback=callback)
            model.save(str(Path(log_dir) / 'policy.zip'))
            print('Total time: {}'.format(time() - start))
        finally:
            # Fail on the first error, preserving it while retrying owned cleanup.
            primary_error = sys.exc_info()[1]
            cleanup_error = None
            for owner in (vector, environment, run_logger):
                if owner is not None:
                    try:
                        owner.close()
                    except BaseException as error:
                        cleanup_error = cleanup_error or error
            if environment is not None and not environment._closed and cleanup_error is None:
                cleanup_error = RuntimeError('CARLA cleanup remains incomplete: {}'.format(environment.last_cleanup))
            if cleanup_error is not None:
                if primary_error is None:
                    raise cleanup_error
                print('Cleanup also failed: {}'.format(cleanup_error), file=sys.stderr)
        print('Done')
        sys.exit(0)

    # Legacy evaluation modes may read existing inputs; only mode 3 is fresh-only.
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path)
    hparams = ckpt['hyper_parameters']
    perception_net = BEVModel(ckpt_path, torch.device("cuda:0"))
    if VIZ:
        perception_net.visualization_dir = Path(log_dir) / 'figures'
    callback = None
    if UPDATE:
        for param in perception_net.parameters():
            param.requires_grad = True
        parameters = [x for x in perception_net.parameters() if x.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=4e-7, weight_decay=1e-10)
        optimizer.load_state_dict(ckpt['optimizer_states'][0])
        for g in optimizer.param_groups:
            g['lr'] = LR

        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, div_factor=10, pct_start=0.3, final_div_factor=10, cycle_momentum=False, max_lr=LR, total_steps=1000000)
        scheduler.load_state_dict(ckpt['lr_schedulers'][0])
        scheduler.total_steps = 100000
        print("Loaded state dict!")
        callback = SaveOnBestTrainingRewardCallback(check_freq=CKPT_FREQ, log_dir=log_dir, update=True, hparams=hparams, verbose=2)
    else:
        callback = SaveOnBestTrainingRewardCallback(check_freq=CKPT_FREQ, log_dir=log_dir, update=False, verbose=2)

    if TEST_MODE == 2:
        """ Phase 2 testing """
        env = CARLAEnv(0, perception_net, UPDATE, SCALE, PENALTY, BATCH_SIZE, num_npcs, viz=VIZ, optimizer=optimizer, episode_len=EPISODE_LEN, single_cam=SINGLE_CAM, port=PORT, tm_port=TM_PORT, mesh=MESH)
        policy_kwargs = dict(
            features_extractor_class=BEVFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=2048,ckpt_path=ckpt_path),
        )
        model = PPO("MultiInputPolicy",
                    env,
                    n_steps=18,
                    batch_size=6,
                    policy_kwargs=policy_kwargs,
                    verbose=1)
        run_logger = configure(log_dir, format_strings=['stdout'])
        model.set_logger(run_logger)
        try:
            model.learn(10000)
        finally:
            run_logger.close()

    if TEST_MODE == 1:
        """ Phase 1 Testing """
        ckpt_path="model.ckpt"
        env = CARLAEnv(0, perception_net)
        for i in range(12):
            u = np.random.rand(6,)
            imgs, reward, done, _ = env.step(u)
            if done:
                env.reset()

    if TEST_MODE == 0:
        """ Testing trained model """
        env = CARLAEnv(0, perception=perception_net, update=UPDATE, scale=SCALE, penalty=PENALTY, bs=BATCH_SIZE, num_npcs=num_npcs, viz=VIZ, optimizer=optimizer, episode_len=EPISODE_LEN, single_cam=SINGLE_CAM, port=PORT, tm_port=TM_PORT, mesh=MESH)
        policy_kwargs = dict(
            features_extractor_class=BEVFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=2048,ckpt_path=ckpt_path),
        )
        model = PPO("MultiInputPolicy",
                    env,
                    n_steps=18,
                    batch_size=6,
                    policy_kwargs=policy_kwargs,
                    verbose=2)
        model = model.load("{}/best_model".format(LOAD_CKPT), env=env)
        print("LOADED CKPT FROM {}".format(LOAD_CKPT))
        obs = env.reset()
        for i in range(12):
            action, _states = model.predict(obs)
            obs, reward, done, _ = env.step(action)
            if done:
                env.reset()

    if TEST_MODE == "DEEP_TEST":
        """ Testing trained model """
        env = CARLAEnv(0,
                perception=perception_net,
                update=UPDATE,
                scale=SCALE,
                penalty=PENALTY,
                bs=BATCH_SIZE,
                num_npcs=num_npcs,
                viz=VIZ,
                optimizer=optimizer,
                episode_len=EPISODE_LEN,
                single_cam=SINGLE_CAM,
                port=PORT,
                tm_port=TM_PORT,
                mesh=MESH)
        policy_kwargs = dict(
            features_extractor_class=BEVFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=2048,ckpt_path=ckpt_path),
        )
        model = PPO("MultiInputPolicy",
                    env,
                    n_steps=18,
                    batch_size=6,
                    policy_kwargs=policy_kwargs,
                    verbose=2)
        model = model.load("{}/best_model".format(LOAD_CKPT), env=env)
        print("LOADED CKPT FROM {}".format(LOAD_CKPT))
        obs = env.reset()

        cam_confs = []
        xs = []
        ys = []
        zs = []
        pitchs = []
        yaws = []
        fovs = []
        rewards = []

        cam_conf = []
        x = []
        y = []
        z = []
        pitch = []
        yaw = []
        fov = []
        reward = []

        episode_idx = 0
        for i in range(NUM_STEPS):
            action, _states = model.predict(obs)

            u = env._rescale(action)
            cam_conf.append(u[0])
            x.append(u[1])
            y.append(u[2])
            z.append(u[3])
            pitch.append(u[4])
            yaw.append(u[5])
            fov.append(u[6])

            obs, r, done, _ = env.step(action)
            reward.append(r)
            if done:
                episode_idx += 1
                env.reset()

                cam_confs.append(np.array(sorted(cam_conf)))
                xs.append(np.array(sorted(x)))
                ys.append(np.array(sorted(y)))
                zs.append(np.array(sorted(z)))
                pitchs.append(np.array(sorted(pitch)))
                yaws.append(np.array(sorted(yaw)))
                fovs.append(np.array(sorted(fov)))
                rewards.append(reward)

                cam_conf = []
                x = []
                y = []
                z = []
                pitch = []
                yaw = []
                fov = []
                reward = []

        print("CAM CONFS - Mean: {}, Std: {}".format(np.mean(cam_confs, axis=0), np.std(cam_confs, axis=0)))
        print("X - Mean: {}, Std: {}".format(np.mean(xs, axis=0), np.std(xs, axis=0)))
        print("Y - Mean: {}, Std: {}".format(np.mean(ys, axis=0), np.std(ys, axis=0)))
        print("Z - Mean: {}, Std: {}".format(np.mean(zs, axis=0), np.std(zs, axis=0)))
        print("PITCH - Mean: {}, Std: {}".format(np.mean(pitchs, axis=0), np.std(pitchs, axis=0)))
        print("YAW - Mean: {}, Std: {}".format(np.mean(yaws, axis=0), np.std(yaws, axis=0)))
        print("FOV - Mean: {}, Std: {}".format(np.mean(fovs, axis=0), np.std(fovs, axis=0)))
        print("REWARD - Mean: {}, Std: {}".format(np.mean(rewards, axis=0), np.std(rewards, axis=0)))

    if TEST_MODE == "DEEP_TEST_1CAM":
        """ Testing trained model """
        env = CARLAEnv(0,
                perception=perception_net,
                update=UPDATE,
                scale=SCALE,
                penalty=PENALTY,
                bs=BATCH_SIZE,
                num_npcs=num_npcs,
                viz=VIZ,
                optimizer=optimizer,
                episode_len=EPISODE_LEN,
                single_cam=SINGLE_CAM,
                port=PORT,
                tm_port=TM_PORT)
        policy_kwargs = dict(
            features_extractor_class=BEVFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=2048,ckpt_path=ckpt_path),
        )
        model = PPO("MultiInputPolicy",
                    env,
                    n_steps=18,
                    batch_size=6,
                    policy_kwargs=policy_kwargs,
                    verbose=2)
        model = model.load("{}/best_model".format(LOAD_CKPT), env=env)
        print("LOADED CKPT FROM {}".format(LOAD_CKPT))
        obs = env.reset()

        cam_confs = []
        zs = []
        pitchs = []
        fovs = []
        rewards = []

        cam_conf = []
        z = []
        pitch = []
        fov = []
        reward = []

        episode_idx = 0
        for i in range(NUM_STEPS):
            action, _states = model.predict(obs)

            u = env._rescale(action)
            cam_conf.append(u[0])
            z.append(u[1])
            pitch.append(u[2])
            fov.append(u[3])

            obs, r, done, _ = env.step(action)
            reward.append(r)
            if done:
                episode_idx += 1
                env.reset()

                cam_confs.append(np.array(sorted(cam_conf)))
                zs.append(np.array(sorted(z)))
                pitchs.append(np.array(sorted(pitch)))
                fovs.append(np.array(sorted(fov)))
                rewards.append(reward)

                cam_conf = []
                z = []
                pitch = []
                fov = []
                reward = []

        print("CAM CONFS - Mean: {}, Std: {}".format(np.mean(cam_confs, axis=0), np.std(cam_confs, axis=0)))
        print("Z - Mean: {}, Std: {}".format(np.mean(zs, axis=0), np.std(zs, axis=0)))
        print("PITCH - Mean: {}, Std: {}".format(np.mean(pitchs, axis=0), np.std(pitchs, axis=0)))
        print("FOV - Mean: {}, Std: {}".format(np.mean(fovs, axis=0), np.std(fovs, axis=0)))
        print("REWARD - Mean: {}, Std: {}".format(np.mean(rewards, axis=0), np.std(rewards, axis=0)))

    if TEST_MODE == "BASELINE":
        """ This implements random search as a baseline """
        env = CARLAEnv(0, perception=perception_net, update=UPDATE, scale=SCALE, penalty=PENALTY, bs=BATCH_SIZE, num_npcs=num_npcs, viz=VIZ, optimizer=optimizer, episode_len=EPISODE_LEN, single_cam=SINGLE_CAM, port=PORT, tm_port=TM_PORT,
                mesh=MESH,
                rescale_reward=RESCALE_REWARD,
                reward_max=REWARD_MAX)
        obs = env.reset()

        start_time = time()
        monitor = open(os.path.join(log_dir, "monitor.csv"),"w")
        monitor.write("#{{\"t_start\": {}, \"env_id\": null}}\n".format(start_time))
        monitor.write("r,l,t\n")
        monitor.flush()

        reward_sum = 0
        for i in range(NUM_STEPS):
            # order: yes/no, x, y, z, pitch, yaw, fov
            action = np.random.uniform(low=-1.0, high=1.0, size=7)
            if SINGLE_CAM:
                action = np.random.uniform(low=-1.0, high=1.0, size=4)
            obs, reward, done, _ = env.step(action)
            reward_sum += reward
            if done:
                total_time = time() - start_time
                monitor.write("{},{},{}\n".format(reward_sum,EPISODE_LEN,total_time))
                monitor.flush()
                reward_sum = 0
                env.reset()

        monitor.close()

    if TEST_MODE == "EVAL_ACROSS":
        env = CARLAEnv(0, perception=perception_net, update=UPDATE, scale=SCALE, penalty=PENALTY, bs=BATCH_SIZE, num_npcs=num_npcs, viz=VIZ, optimizer=optimizer, episode_len=EPISODE_LEN, single_cam=SINGLE_CAM, port=PORT, tm_port=TM_PORT,
                mesh=MESH,
                rescale_reward=RESCALE_REWARD,
                reward_max=REWARD_MAX,
                direct_cameras=True)
        obs = env.reset()

        candidates = []
        log = open(sys.argv[2],"r")
        lines = []
        for i, line in enumerate(log):
            lines.append(line.replace("\n",""))
        log.close()
        cameras = []
        sum_of_rewards = 0
        for i, line in enumerate(lines):
            if "Reward" in line: # and "Resetting" in lines[i + 1]:
                split = line.split(",")
                candidate = {}
                for s in split:
                    s = s.replace(" ","").split(":")
                    candidate[s[0].lower()] = float(s[1])

                sum_of_rewards += candidate['reward']
                #print(sum_of_rewards, candidate['reward'])
                u = [candidate["x"], candidate["y"], candidate["z"], candidate["pitch"], candidate["yaw"], candidate["fov"]]
                cameras.append(u)

            if i != len(lines) - 1 and "Resetting" in lines[i+1]:
                cur_min = -1 * np.inf
                if len(candidates) > 0:
                    cur_min = min([c['reward'] for c in candidates])
                #print(sum_of_rewards, cur_min, len(candidates))
                if len(candidates) < 20:
                    candidates.append({"reward": sum_of_rewards, "rig": cameras})
                elif sum_of_rewards > cur_min:
                    candidates = [c for c in candidates if c['reward'] > cur_min]
                    candidates.append({"reward": sum_of_rewards, "rig": cameras})
                    #print([c["reward"] for c in candidates])

                sum_of_rewards = 0
                cameras = []

        """
        print(candidates)
        print(len(candidates))
        for c in candidates:
            print(len(c['rig']))
            print(c["reward"])
        exit()
        """
        print(candidates)

        start_time = time()
        monitor = open(os.path.join(log_dir, "eval.csv"),"w")
        monitor.flush()

        reward_sum = 0
        eval_per_rig = 25
        for i in range(len(candidates)):
            cameras = candidates[i]["rig"]
            for j in range(eval_per_rig):
                reward = env.step(cameras)
                reward_sum += reward
                env.reset()
            total_time = time() - start_time
            monitor.write("{},{}\n".format(reward_sum,cameras))
            monitor.flush()
            reward_sum = 0
            env.reset()

        monitor.close()


if __name__ == '__main__':
    raise SystemExit(main())
