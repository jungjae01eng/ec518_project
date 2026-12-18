import torch
import torchvision
import os
import numpy as np
import json
import hashlib
from PIL import Image
import cv2
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.utils.data_classes import Box
from glob import glob
from pathlib import Path

from .augmentations import StrongAug, GeometricAug
from .tools import get_lidar_data, img_transform, normalize_img, gen_dx_bx, choose_cams, parse_calibration, sample_augmentation
from .transforms import Sample
from .common import get_view_matrix

CARLA_CAMORDER = {
    'CAM_FRONT': 0,
    'CAM_FRONT_RIGHT': 1,
    'CAM_BACK_RIGHT': 2,
    'CAM_BACK': 3,
    'CAM_BACK_LEFT': 4,
    'CAM_FRONT_LEFT': 5,
}
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']

#'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
#         'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],

class NuscData(torch.utils.data.Dataset):
    def __init__(self, nusc, is_train, data_aug_conf, grid_conf):
        self.nusc = nusc
        self.is_train = is_train
        self.data_aug_conf = data_aug_conf
        self.grid_conf = grid_conf

        self.scenes = self.get_scenes()
        self.ixes = self.prepro()

        dx, bx, nx = gen_dx_bx(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])
        self.dx, self.bx, self.nx = dx.numpy(), bx.numpy(), nx.numpy()

        self.fix_nuscenes_formatting()

        print(self)

    def fix_nuscenes_formatting(self):
        """If nuscenes is stored with trainval/1 trainval/2 ... structure, adjust the file paths
        stored in the nuScenes object.
        """
        # check if default file paths work
        rec = self.ixes[0]
        sampimg = self.nusc.get('sample_data', rec['data']['CAM_FRONT'])
        imgname = os.path.join(self.nusc.dataroot, sampimg['filename'])

        def find_name(f):
            d, fi = os.path.split(f)
            d, di = os.path.split(d)
            d, d0 = os.path.split(d)
            d, d1 = os.path.split(d)
            d, d2 = os.path.split(d)
            return di, fi, f'{d2}/{d1}/{d0}/{di}/{fi}'

        # adjust the image paths if needed
        if not os.path.isfile(imgname):
            print('adjusting nuscenes file paths')
            fs = glob(os.path.join(self.nusc.dataroot, 'samples/*/samples/CAM*/*.jpg'))
            fs += glob(os.path.join(self.nusc.dataroot, 'samples/*/samples/LIDAR_TOP/*.pcd.bin'))
            info = {}
            for f in fs:
                di, fi, fname = find_name(f)
                info[f'samples/{di}/{fi}'] = fname
            fs = glob(os.path.join(self.nusc.dataroot, 'sweeps/*/sweeps/LIDAR_TOP/*.pcd.bin'))
            for f in fs:
                di, fi, fname = find_name(f)
                info[f'sweeps/{di}/{fi}'] = fname
            for rec in self.nusc.sample_data:
                if rec['channel'] == 'LIDAR_TOP' or (rec['is_key_frame'] and rec['channel'] in self.data_aug_conf['cams']):
                    rec['filename'] = info[rec['filename']]

    
    def get_scenes(self):
        # filter by scene split
        split = {
            'v1.0-trainval': {True: 'train', False: 'val'},
            'v1.0-mini': {True: 'mini_train', False: 'mini_val'},
        }[self.nusc.version][self.is_train]

        scenes = create_splits_scenes()[split]

        return scenes

    def prepro(self):
        samples = [samp for samp in self.nusc.sample]

        # remove samples that aren't in this split
        samples = [samp for samp in samples if
                   self.nusc.get('scene', samp['scene_token'])['name'] in self.scenes]

        # sort by scene, timestamp (only to make chronological viz easier)
        samples.sort(key=lambda x: (x['scene_token'], x['timestamp']))

        return samples
    
    def sample_augmentation(self):
        H, W = self.data_aug_conf['H'], self.data_aug_conf['W']
        fH, fW = self.data_aug_conf['final_dim']
        if self.is_train:
            resize = np.random.uniform(*self.data_aug_conf['resize_lim'])
            resize_dims = (int(W*resize), int(H*resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_aug_conf['bot_pct_lim']))*newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            if self.data_aug_conf['rand_flip'] and np.random.choice([0, 1]):
                flip = True
            rotate = np.random.uniform(*self.data_aug_conf['rot_lim'])
        else:
            resize = max(fH/H, fW/W)
            resize_dims = (int(W*resize), int(H*resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_aug_conf['bot_pct_lim']))*newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def get_image_data(self, rec, cams):
        imgs = []
        rots = []
        trans = []
        intrins = []
        post_rots = []
        post_trans = []
        for cam in cams:
            samp = self.nusc.get('sample_data', rec['data'][cam])
            imgname = os.path.join(self.nusc.dataroot, samp['filename'])
            img = Image.open(imgname)
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)

            sens = self.nusc.get('calibrated_sensor', samp['calibrated_sensor_token'])
            intrin = torch.Tensor(sens['camera_intrinsic'])
            rot = torch.Tensor(Quaternion(sens['rotation']).rotation_matrix)
            tran = torch.Tensor(sens['translation'])

            # augmentation (resize, crop, horizontal flip, rotate)
            resize, resize_dims, crop, flip, rotate = self.sample_augmentation()
            img, post_rot2, post_tran2 = img_transform(img, post_rot, post_tran,
                                                     resize=resize,
                                                     resize_dims=resize_dims,
                                                     crop=crop,
                                                     flip=flip,
                                                     rotate=rotate,
                                                     )
            
            # for convenience, make augmentation matrices 3x3
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            imgs.append(normalize_img(img))
            intrins.append(intrin)
            rots.append(rot)
            trans.append(tran)
            post_rots.append(post_rot)
            post_trans.append(post_tran)

        return (torch.stack(imgs), torch.stack(rots), torch.stack(trans),
                torch.stack(intrins), torch.stack(post_rots), torch.stack(post_trans))

    def get_lidar_data(self, rec, nsweeps):
        pts = get_lidar_data(self.nusc, rec,
                       nsweeps=nsweeps, min_distance=2.2)
        return torch.Tensor(pts)[:3]  # x,y,z

    def get_binimg(self, rec):
        egopose = self.nusc.get('ego_pose',
                                self.nusc.get('sample_data', rec['data']['LIDAR_TOP'])['ego_pose_token'])
        trans = -np.array(egopose['translation'])
        rot = Quaternion(egopose['rotation']).inverse
        img = np.zeros((self.nx[0], self.nx[1]))
        for tok in rec['anns']:
            inst = self.nusc.get('sample_annotation', tok)
            # add category for lyft
            if not inst['category_name'].split('.')[0] == 'vehicle':
                continue
            box = Box(inst['translation'], inst['size'], Quaternion(inst['rotation']))
            box.translate(trans)
            box.rotate(rot)

            pts = box.bottom_corners()[:2].T
            pts = np.round(
                (pts - self.bx[:2] + self.dx[:2]/2.) / self.dx[:2]
                ).astype(np.int32)
            pts[:, [1, 0]] = pts[:, [0, 1]]
            cv2.fillPoly(img, [pts], 1.0)

        return torch.Tensor(img).unsqueeze(0)

    def choose_cams(self):
        if self.is_train and self.data_aug_conf['Ncams'] < len(self.data_aug_conf['cams']):
            cams = np.random.choice(self.data_aug_conf['cams'], self.data_aug_conf['Ncams'],
                                    replace=False)
        else:
            cams = self.data_aug_conf['cams']
        return cams

    def __str__(self):
        return f"""NuscData: {len(self)} samples. Split: {"train" if self.is_train else "val"}.
                   Augmentation Conf: {self.data_aug_conf}"""

    def __len__(self):
        return len(self.ixes)


class CarlaBEV(object):
    def __init__(self, dataroot, is_train, data_aug_conf, grid_conf, ret_boxes, pitch_adjust=0, limit=None, noadjust=False):
        self.dataroot = dataroot
        self.is_train = is_train
        self.noadjust=noadjust
        self.data_aug_conf = data_aug_conf
        self.ret_boxes = ret_boxes
        self.grid_conf = grid_conf
        self.pitch_adjust = pitch_adjust
        self.ixes = self.get_ixes()
        if limit:
            self.ixes = self.ixes[:limit]

        # hard code this for now
        with open('nusccalib.json', 'r') as reader:
            self.nusccalib = json.load(reader)

        dx, bx, nx = gen_dx_bx(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])
        self.dx, self.bx, self.nx = dx.numpy(), bx.numpy(), nx.numpy()

        print('Carla sim:', len(self), 'is train:', self.is_train)

    def get_ixes(self):
        fs = os.listdir(self.dataroot)
        fs = [f for f in fs if os.path.isdir(os.path.join(self.dataroot, f))]
        timesteps = []
        for f in fs:
            imgix = set(
                [int(fo.split('_')[0]) for fo in os.listdir(os.path.join(self.dataroot, f)) if
                 fo != 'info.json' and fo[-4:] == '.jpg'])
            for img in imgix:
                timesteps.append((f, img))
        timesteps = sorted(timesteps, key=lambda x: (int(x[0].split('_')[0]), x[1]))
        return timesteps
        '''
        splitix = int(len(timesteps) * 7 / 8)
        if self.is_train:
            return timesteps[:splitix]
        else:
            return timesteps[splitix:]
        '''

    def get_image_data(self, f, fo, cams, calib, cam_adjust, use_cam_name=False, augment='none', random_angle=None):
        xform = {
            'none': [],
            'strong': [StrongAug()],
            'geometric': [StrongAug(), GeometricAug()],
        }[augment] + [torchvision.transforms.ToTensor()]

        self.img_transform = torchvision.transforms.Compose(xform)

        imgs = []
        rots = []
        trans = []
        intrins = []
        extrins = []
        cam_rig = []
        cam_channel = []
        cal = parse_calibration(calib, width=self.data_aug_conf['W'], height=self.data_aug_conf['H'],
                                cam_adjust=cam_adjust,pitch_adjust=self.pitch_adjust,noadjust=self.noadjust,random_angle=random_angle)
        path = None
        for cam in cams:
            if use_cam_name:
                path = os.path.join(f, f'{fo:04}_{cam}.jpg')
            else:
                path = os.path.join(self.dataroot, f, f'{fo:04}_{CARLA_CAMORDER[cam]:02}.jpg')
            image = Image.open(path)

            intrin = torch.Tensor(cal[cam]['intrins'])
            rot = torch.Tensor(cal[cam]['rot'].rotation_matrix)
            tran = torch.Tensor(cal[cam]['trans'])
            extrin = torch.Tensor(cal[cam]['extrins'])

            h = self.data_aug_conf['H']
            w = self.data_aug_conf['W']
            min_dim = min(h,w)
            h_resize = self.data_aug_conf['H'] #h# + top_crop
            w_resize = self.data_aug_conf['W'] #w
            #image_new = image.resize((min_dim, min_dim), resample=Image.BILINEAR)
            image_new = image.resize((w_resize, h_resize), resample=Image.BILINEAR)
            #image_new = image_new.crop((0, top_crop, image_new.width, image_new.height))
            I = np.float32(intrin)
            I[0, 0] *= w_resize / image.width
            I[0, 2] *= w_resize / image.width
            I[1, 1] *= h_resize / image.height
            I[1, 2] *= h_resize / image.height
            #I[1, 2] -= top_crop
            img = self.img_transform(image_new)
            #print(img.shape)
            #img_new = torch.zeros(3,h,w)
            #print(img_new.shape)
            #print(img_new[:,:,128:-128].shape)
            #img_new[:,:,128:-128] = img
            #imgs.append(self.img_transform(image_new))
            #print([img.shape, img_new.shape])
            imgs.append(img)
            intrins.append(torch.tensor(I))

            #imgs.append(normalize_img(img))
            #intrins.append(intrin)
            extrins.append(extrin.tolist())
            rots.append(rot)
            trans.append(tran)
            cam_rig.append(CARLA_CAMORDER[cam])
            cam_channel.append(cam)

        return {
            'cam_ids': torch.LongTensor(cam_rig),
            'cam_channels': cam_channel,
            'intrinsics': torch.stack(intrins,0),
            'extrinsics': torch.tensor(np.float32(extrins)),
            'rots': rots,
            'trans': trans,
            'image': torch.stack(imgs,0),
        }

    def get_binimg(self, gt):
        img = np.zeros((self.nx[0], self.nx[1]))
        boxes = []
        for box in gt:
            diffw = box[:3, 1] - box[:3, 2]
            diffl = box[:3, 0] - box[:3, 1]
            diffh = box[:3, 4] - box[:3, 0]

            center = (box[:3, 4] + box[:3, 2]) / 2
            # carla flips y axis
            center[1] = -center[1]

            dims = [np.linalg.norm(diffw), np.linalg.norm(diffl), np.linalg.norm(diffh)]

            # might need to be transposed? nvm
            rot = np.zeros((3, 3))
            rot[:, 1] = diffw / dims[0]
            rot[:, 0] = diffl / dims[1]
            rot[:, 2] = diffh / dims[2]

            quat = Quaternion(matrix=rot)
            # again, carla flips y axis
            newquat = Quaternion(quat.w, -quat.x, quat.y, -quat.z)

            nbox = Box(center, dims, newquat)
            boxes.append(nbox)

            pts = nbox.bottom_corners()[:2].T
            pts = np.round(
                (pts - self.bx[:2] + self.dx[:2] / 2.) / self.dx[:2]
            ).astype(np.int32)
            pts[:, [1, 0]] = pts[:, [0, 1]]
            cv2.fillPoly(img, [pts], 1.0)

        return torch.Tensor(img).unsqueeze(0), boxes

    def __len__(self):
        return len(self.ixes)

    def __getitem__(self, index):
        f, fo = self.ixes[index]

        cams = choose_cams(self.is_train, self.data_aug_conf)

        with open(os.path.join(self.dataroot, f, 'info.json'), 'r') as reader:
            gt = json.load(reader)

        # backwards compatability
        if not 'cam_adjust' in gt:
            gt['cam_adjust'] = {k: {'fov': 0.0, 'yaw': 0.0} for k in CARLA_CAMORDER}

        sample = self.get_image_data(f, fo, cams, self.nusccalib[gt['scene_calib']], gt['cam_adjust'])
        binimg, boxes = self.get_binimg(np.array(gt['boxes'][fo]))
        
        return sample



class CarlaBEV2(CarlaBEV):
    def __init__(self, dataroot, is_train, data_aug_conf, grid_conf, ret_boxes, pts_occlusion_filter, pitch_adjust=0, 
            limit=None, noadjust=False, random_angle=False):
        super(CarlaBEV2, self).__init__(dataroot, is_train, data_aug_conf, grid_conf, ret_boxes, pitch_adjust, limit, noadjust)
        self.pts_occlusion_filter = pts_occlusion_filter
        self.random_angle = random_angle
        print('CARLA BEV 2 size:', len(self), '| is_train:', self.is_train, '| Occlusion filter:', pts_occlusion_filter)
        bev = {'h': 200, 'w': 200, 'h_meters': 100, 'w_meters': 100, 'offset': 0.0}
        self.view = get_view_matrix(**bev)

    def get_ixes(self):
        timesteps = []
        for path in Path(self.dataroot).rglob('info.json'):
            f = str(path.parents[0])
            imgix = set(
                [int(fo.split('_')[0]) for fo in os.listdir(f) if fo != 'info.json' and fo[-4:] == '.jpg'])
            for img in imgix:
                timesteps.append((f, img))

        timesteps = sorted(timesteps, key=lambda x: (x[0], x[1]))
        return timesteps

    def get_binimg(self, gt, lidname, pts_occlusion_filter, random_angle=None):
        def get_box(box):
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

            quat = Quaternion(matrix=rot)
            # again, carla flips y axis
            newquat = Quaternion(quat.w, -quat.x, quat.y, -quat.z)

            nbox = Box(center, dims, newquat)
            return nbox

        boxes = [get_box(box) for box in gt]
        """
        if random_angle is not None and len(random_angle)==2:
            #print("Binimg: {}".format(random_angle))
            if random_angle[0] != 0:
                # pitch
                quat = Quaternion(axis=[0, 1, 0], angle=np.radians(-(random_angle[0])))
                for box in boxes:
                    box.rotate(quat)
            elif random_angle[1] != 0:
                # yaw
                quat = Quaternion(axis=[0, 0, 1], angle=np.radians(-(random_angle[1])))
                for box in boxes:
                    box.rotate(quat)
        """

        # only read in the lidar if we have to
        if pts_occlusion_filter > 0 and len(boxes) > 0:
            rboxes = np.array([box2rbox(box) for box in boxes])
            scan = read_carla_lidar(lidname)
            inside_box = points_in_rbbox(scan.T, rboxes)
            kept = inside_box.sum(axis=0) >= pts_occlusion_filter
            boxes = [box for boxi, box in enumerate(boxes) if kept[boxi]]

        img = np.zeros((int(self.nx[0]), int(self.nx[1])))
        for nbox in boxes:
            if nbox is None: continue
            pts = nbox.bottom_corners()[:2].T
            pts = np.round(
                (pts - self.bx[:2] + self.dx[:2] / 2.) / self.dx[:2]
            ).astype(np.int32)
            pts[:, [1, 0]] = pts[:, [0, 1]]
            cv2.fillPoly(img, [pts], 1.0)

        return torch.Tensor(img).unsqueeze(0), boxes

    def __getitem__(self, index):
        f, fo = self.ixes[index]

        cams = choose_cams(self.is_train, self.data_aug_conf)

        with open(os.path.join(f, 'info.json'), 'r') as reader:
            gt = json.load(reader)
        # backwards compatability
        if not 'cam_adjust' in gt:
            gt['cam_adjust'] = {k: {'fov': 0.0, 'yaw': 0.0} for k in CARLA_CAMORDER}

        random_angle = None
        # [ pitch, yaw ]
        if self.random_angle:
            extr = np.random.randint(0,2)
            degree = np.random.randint(-20,21)
            if extr == 0:
                random_angle = [degree,0]
            else:
                random_angle = [0,degree]

        sample = self.get_image_data(f, fo, cams, self.nusccalib[gt['scene_calib']], gt['cam_adjust'], use_cam_name=False, random_angle=random_angle)
        binimg, boxes = self.get_binimg(np.array(gt['boxes'][fo]),
                                        os.path.join(f, f'{fo:04}__LIDAR_TOP.npy'),
                                        pts_occlusion_filter=self.pts_occlusion_filter,
                                        random_angle=random_angle)

        data = Sample(
                view=self.view,
                bev=binimg,
                **sample    
            )
        return data

class CarlaManifestDataset(torch.utils.data.Dataset):
    """Load one synchronized rig; optional task labels never become image inputs."""

    def __init__(self, dataroot, load_multitask_targets=False, load_lane_targets=False):
        self.root = Path(dataroot)
        manifest_bytes = (self.root / 'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        version = manifest.get('format_version')
        from av_rig_design.data_collection import six_view_format as six
        if (version not in (1, 2, six.FORMAT_VERSION)
                or (version == 2 and manifest.get('task') != 'ec518_multitask')
                or (version == six.FORMAT_VERSION and manifest.get('task') != six.TASK)):
            raise ValueError('Unsupported CARLA manifest format')
        if manifest.get('status') not in ('collecting', 'complete'):
            raise ValueError('CARLA manifest does not contain admitted samples')
        self.status = manifest['status']
        self.format_version = version
        self.task = manifest.get('task')
        self.split = manifest.get('split')
        self.samples = manifest['samples']
        self.pilot = manifest.get('pilot')
        if version == six.FORMAT_VERSION:
            self._check_six_view_manifest(manifest, six.CAMERA_NAMES)
        sample_ids = [sample['sample_id'] for sample in self.samples]
        if not sample_ids or len(set(sample_ids)) != len(sample_ids):
            raise ValueError('CARLA manifest needs nonempty, unique sample IDs')
        self.load_lane_targets = load_lane_targets or load_multitask_targets
        self.load_multitask_targets = load_multitask_targets
        self.view = get_view_matrix(h=200, w=200, h_meters=100, w_meters=100, offset=0.0)

    def _check_six_view_manifest(self, manifest, names):
        target = manifest.get('target_samples')
        offset = manifest.get('sample_index_offset', 0)
        if type(offset) is not int or offset < 0:
            raise ValueError('Invalid fixed six-view sample index offset')
        self.config_sha256 = manifest.get('config_sha256')
        if (manifest.get('camera_names') != list(names) or self.split not in ('train', 'val', 'test')
                or type(self.pilot) is not bool or type(target) is not int or target < len(self.samples)
                or (self.status == 'complete' and target != len(self.samples))
                or not isinstance(self.config_sha256, str) or len(self.config_sha256) != 64
                or any(c not in '0123456789abcdef' for c in self.config_sha256)):
            raise ValueError('Invalid fixed six-view split identity, camera order, or sample count')
        for position, record in enumerate(self.samples):
            index = offset + position
            digest = record.get('sha256')
            path = Path(record['path'])
            if (type(record.get('index')) is not int or record['index'] != index or record.get('split', self.split) != self.split
                    or record.get('sample_id') != f'{self.split}-{index:07d}' or path.is_absolute() or '..' in path.parts
                    or type(record.get('snapshot_frame')) is not int or record['snapshot_frame'] < 0
                    or record.get('camera_count') != len(names) or record.get('camera_names') != list(names)
                    or not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
                raise ValueError(f'Invalid fixed six-view manifest record at {self.split} index {index}')

    def _check_six_view_capture(self, saved, record, intrinsics, extrinsics):
        from av_rig_design.data_collection.diser_annotations import validate_camera_geometry
        from av_rig_design.data_collection.six_view_format import CAMERA_NAMES

        names = saved['camera_names']
        frames = saved['rgb_frame_ids']
        sample_id, index, frame = saved['sample_id'], saved['sample_index'], saved['snapshot_frame']
        if (names.shape != (6,) or names.tolist() != list(CAMERA_NAMES)
                or sample_id.shape != () or sample_id.item() != record['sample_id']
                or index.shape != () or index.dtype != np.int64 or index.item() != record['index']
                or saved['split'].item() != self.split or saved['config_sha256'].item() != self.config_sha256
                or frame.shape != () or frame.dtype != np.int64 or frame.item() != record['snapshot_frame']
                or frames.shape != (6,) or frames.dtype != np.int64 or not (frames == record['snapshot_frame']).all()):
            raise ValueError(f"Six-view payload, camera order or frame differs from manifest: {record['sample_id']}")
        validate_camera_geometry(intrinsics, extrinsics, saved['camera_ego_poses_carla'],
                                 400, 224, saved['camera_fov_degrees'])

    def __len__(self):
        return len(self.samples)

    def metadata(self, index, verify_checksum=True):
        """Return checked three-task evaluation metadata, separate from PM inputs.

        Hash verification is on by default and touches only the requested NPZ.
        Visibility describes head surfaces, never signal-state eligibility. This
        accessor admits an immutable saved case; it cannot render another rig.
        """
        if self.format_version != 2 or self.task != 'ec518_multitask':
            raise ValueError('Three-task metadata requires an EC518 version 2 manifest')
        if type(verify_checksum) is not bool:
            raise ValueError('verify_checksum must be a boolean')
        record = self.samples[index]
        relative = Path(record['path'])
        path = self.root / relative
        if (relative.is_absolute() or path.is_symlink()
                or not path.resolve().is_relative_to(self.root.resolve())):
            raise ValueError('Sample metadata path must stay within its manifest directory')
        expected_sha = record.get('sha256')
        if (not isinstance(expected_sha, str) or len(expected_sha) != 64
                or any(char not in '0123456789abcdef' for char in expected_sha)):
            raise ValueError('Sample metadata requires a lowercase SHA-256 manifest checksum')

        # Hash and decode one unchanged file; never mutate sample or manifest bytes.
        before = path.stat()
        if verify_checksum:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected_sha:
                raise ValueError(f"Sample checksum differs from manifest: {record['sample_id']}")
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved['metadata_json'].item()))
            sample_id, split = str(saved['sample_id'].item()), str(saved['split'].item())
            state_array, eligible_array = saved['signal_state'], saved['signal_eligible']
            count = saved['image'].shape[0]
            rig = saved['rig_configuration']
            rgb_frames, snapshot_frame = saved['rgb_frame_ids'], saved['snapshot_frame']
        after = path.stat()
        if ((before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_ino, after.st_size, after.st_mtime_ns)):
            raise ValueError('Sample changed while reading evaluation metadata')
        if not isinstance(metadata, dict):
            raise ValueError('Expected a JSON metadata object')

        # Cross-check partition/scene identities instead of trusting directory names.
        if (self.split not in ('train', 'val', 'test') or split != self.split
                or record.get('split') != split or metadata.get('split') != split
                or not sample_id or sample_id != record['sample_id']
                or metadata.get('sample_id') != sample_id):
            raise ValueError('Manifest, sample and metadata identities or splits disagree')
        for key in ('map_name', 'map_fingerprint', 'approach_id'):
            if not isinstance(metadata.get(key), str) or not metadata[key].strip():
                raise ValueError(f'Missing evaluation identity: {key}')
        fingerprint = metadata['map_fingerprint']
        if (len(fingerprint) != 64 or any(char not in '0123456789abcdef' for char in fingerprint)
                or type(metadata.get('junction_id')) is not int
                or type(metadata.get('scene_seed')) is not int):
            raise ValueError('Invalid map, junction or scene identity')
        try:
            approach_parts = [int(value) for value in metadata['approach_id'].split(':')]
        except ValueError as error:
            raise ValueError('Invalid approach identity') from error
        if len(approach_parts) != 4 or approach_parts[0] != metadata['junction_id']:
            raise ValueError('Approach identity differs from its junction')
        for key in ('junction_id', 'approach_id', 'scene_seed'):
            if type(record.get(key)) is not type(metadata[key]) or record.get(key) != metadata[key]:
                raise ValueError(f'Manifest and metadata disagree: {key}')
        if type(record.get('camera_count')) is not int or record['camera_count'] != count or not 1 <= count <= 6:
            raise ValueError('Metadata camera count differs from the saved rig')
        if rig.shape != (count, 6) or not np.isfinite(rig).all():
            raise ValueError('Metadata requires finite recorded camera rigs with shape N by 6')
        if (snapshot_frame.shape != () or snapshot_frame.dtype != np.int64
                or rgb_frames.shape != (count,) or rgb_frames.dtype != np.int64):
            raise ValueError('Metadata requires scalar snapshot and per-camera int64 frame IDs')
        frame = int(snapshot_frame.item())
        if (frame < 0 or not (rgb_frames == frame).all()
                or type(record.get('snapshot_frame')) is not int or record['snapshot_frame'] != frame
                or any(type(metadata.get(key)) is not int or metadata[key] != frame
                       for key in ('frame', 'image_frame', 'snapshot_frame', 'label_frame', 'signal_frame'))
                or metadata.get('rgb_frame_ids') != rgb_frames.tolist()):
            raise ValueError('Metadata frame IDs differ from the captured RGB/labels')

        # Presence and supervision depend on lane association, not camera visibility.
        if (state_array.shape != () or state_array.dtype != np.int64
                or eligible_array.shape != () or eligible_array.dtype != bool):
            raise ValueError('Metadata requires scalar int64/bool signal targets')
        state, eligible = int(state_array.item()), bool(eligible_array.item())
        association = metadata.get('signal_association')
        if not isinstance(association, dict):
            raise ValueError('Missing governing-signal association')
        presence, presence_valid = metadata.get('signal_presence'), metadata.get('signal_presence_valid')
        if type(presence) is not bool or presence_valid is not True:
            raise ValueError('Evaluation requires verified signal presence or absence')
        if ((eligible and (state not in (0, 1, 2) or association.get('status') != 'unique' or not presence))
                or (not eligible and (state != -1 or association.get('status') != 'absent' or presence))
                or type(record.get('signal_state')) is not int or record['signal_state'] != state
                or type(record.get('signal_required')) is not bool or record['signal_required'] != eligible):
            raise ValueError('Signal association, presence, targets or manifest disagree')
        expected_state = ('Red', 'Yellow', 'Green')[state] if eligible else None
        if metadata.get('actual_signal_state') != expected_state:
            raise ValueError('Signal state differs from captured state readback')

        # Preserve true/false/unknown visibility and validate its per-view evidence.
        views = metadata.get('signal_visibility')
        if not isinstance(views, list) or len(views) != count:
            raise ValueError('Signal visibility must correspond to every saved camera')
        for view in views:
            if not isinstance(view, dict):
                raise ValueError('Invalid per-camera visibility record')
            visible, valid = view.get('visible'), view.get('visibility_valid')
            in_fov, projection = view.get('in_fov'), view.get('projection_valid')
            checked = view.get('occlusion_checked')
            if (type(valid) is not bool or type(projection) is not bool or type(checked) is not bool
                    or (visible is not None and type(visible) is not bool)
                    or (in_fov is not None and type(in_fov) is not bool)
                    or valid != (visible is not None)
                    or (in_fov is None and projection)
                    or (in_fov is not None and not projection)
                    or (visible is True and (not eligible or in_fov is not True or not projection or not checked))
                    or (visible is False and (not eligible or not projection or (in_fov is not False and not checked)))):
                raise ValueError('Signal visibility value and evidence disagree')
        visible_values = [view['visible'] for view in views]
        aggregate = True if any(value is True for value in visible_values) else (
            None if any(value is None for value in visible_values) else False)
        stored_aggregate = metadata.get('signal_visible')
        if ('signal_visible' not in metadata
                or (stored_aggregate is not None and type(stored_aggregate) is not bool)
                or stored_aggregate is not aggregate):
            raise ValueError('Rig visibility differs from per-camera evidence')

        # These provenance fields belong only to this sidecar, never Sample/model inputs.
        return dict(metadata, camera_count=count, signal_state=state, signal_eligible=eligible,
                    rig_configuration=rig.tolist(), rgb_frame_ids=rgb_frames.tolist(),
                    manifest_sha256=self.manifest_sha256, sample_sha256=expected_sha,
                    sample_checksum_verified=verify_checksum)

    def __getitem__(self, index):
        record = self.samples[index]
        with np.load(self.root / record['path'], allow_pickle=False) as saved:
            image, intrinsics, extrinsics = saved['image'], saved['intrinsics'], saved['extrinsics']
            bev = saved['bev']
            if self.format_version == 3:
                self._check_six_view_capture(saved, record, intrinsics, extrinsics)
            if self.load_lane_targets:
                lane, valid = saved['lane_bev'], saved['lane_valid']
            if self.load_multitask_targets:
                signal_state, eligible = saved['signal_state'], saved['signal_eligible']

        # Reject a malformed view/calibration contract before constructing model tensors.
        count = record['camera_count']
        if not 1 <= count <= 6 or image.shape != (count, 3, 224, 400):
            raise ValueError(f"Invalid camera count/image shape in {record['sample_id']}")
        if intrinsics.shape != (count, 3, 3) or extrinsics.shape != (count, 4, 4):
            raise ValueError(f"Invalid calibration shape in {record['sample_id']}")
        if (image.dtype != np.uint8 or bev.dtype != np.uint8 or bev.shape != (1, 200, 200)
                or not np.isin(bev, [0, 1]).all()):
            raise ValueError('Expected uint8 RGB and a binary 1x200x200 vehicle mask')
        if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
            raise ValueError('Calibration must be finite')
        if (np.any(np.abs(np.linalg.det(intrinsics)) < 1e-8)
                or np.any(np.abs(np.linalg.det(extrinsics)) < 1e-8)):
            raise ValueError('Calibration must be invertible')

        # CVT applies mean/std normalization internally; scale RGB exactly once here.
        sample = Sample(
            image=torch.from_numpy(image.astype(np.float32) / 255.0),
            intrinsics=torch.from_numpy(intrinsics.astype(np.float32)),
            extrinsics=torch.from_numpy(extrinsics.astype(np.float32)),
            bev=torch.from_numpy(bev.astype(np.float32)),
            view=torch.from_numpy(self.view.copy()))
        if self.load_lane_targets:
            if (lane.shape != bev.shape or lane.dtype != np.uint8 or valid.shape != bev.shape or valid.dtype != bool
                    or not np.isin(lane, [0, 1]).all() or np.any(lane[~valid])):
                raise ValueError('Invalid lane mask or unknown-cell mask')
            sample.update(vehicle_bev=sample['bev'], lane_bev=torch.from_numpy(lane.astype(np.float32)),
                          lane_valid=torch.from_numpy(valid))
        if self.load_multitask_targets:
            if (signal_state.size != 1 or eligible.size != 1 or signal_state.dtype != np.int64
                    or eligible.dtype != bool):
                raise ValueError('Signal state/eligibility must each contain one typed value')
            state, is_eligible = int(signal_state.item()), bool(eligible.item())
            if not (state in (0, 1, 2) if is_eligible else state == -1):
                raise ValueError('Signal state and eligibility disagree')
            # Scalar signal tensors collate to [batch], as required by cross entropy.
            sample.update(signal_state=torch.tensor(state, dtype=torch.long),
                          signal_eligible=torch.tensor(is_eligible, dtype=torch.bool))
        return sample


class VizData(NuscData):
    def __init__(self, *args, **kwargs):
        super(VizData, self).__init__(*args, **kwargs)
    
    def __getitem__(self, index):
        rec = self.ixes[index]
        
        cams = self.choose_cams()
        imgs, rots, trans, intrins, post_rots, post_trans = self.get_image_data(rec, cams)
        lidar_data = self.get_lidar_data(rec, nsweeps=3)
        binimg = self.get_binimg(rec)
        
        return imgs, rots, trans, intrins, post_rots, post_trans, lidar_data, binimg


class SegmentationData(NuscData):
    def __init__(self, *args, **kwargs):
        super(SegmentationData, self).__init__(*args, **kwargs)
    
    def __getitem__(self, index):
        rec = self.ixes[index]

        cams = self.choose_cams()
        imgs, rots, trans, intrins, post_rots, post_trans = self.get_image_data(rec, cams)
        binimg = self.get_binimg(rec)
        
        return imgs, rots, trans, intrins, post_rots, post_trans, binimg


def worker_rnd_init(x):
    np.random.seed(13 + x)


def compile_data(dataroot, data_aug_conf, grid_conf, parser_name, pitch_adjust=0, limit=None, noadjust=False, multi=False, random_angle=False,
                 load_multitask_targets=False, load_lane_targets=False):
    if (Path(dataroot) / 'manifest.json').is_file():
        return CarlaManifestDataset(dataroot, load_multitask_targets=load_multitask_targets,
                                    load_lane_targets=load_lane_targets)
    data = None
    if multi:
        datasets = []
        """ multi format: [[dataroot,pitch,limit],...[]] """
        for i, dataset in enumerate(multi):
            dataroot = dataset[0]
            pitch = dataset[1]
            limit = dataset[2]
            print([dataroot,pitch,limit])
            #if i == 0: continue
            traindata = CarlaBEV2(dataroot, True, data_aug_conf, grid_conf, ret_boxes=False, pts_occlusion_filter=0, pitch_adjust=pitch_adjust,
                    limit=limit,noadjust=noadjust,random_angle=random_angle)
            datasets.append(traindata)

        data = torch.utils.data.ConcatDataset(datasets)
    else:
        data = CarlaBEV2(dataroot, True, data_aug_conf, grid_conf, ret_boxes=False, pts_occlusion_filter=0,pitch_adjust=pitch_adjust,
                limit=limit,noadjust=noadjust,random_angle=random_angle)
    #valdata = CarlaBEV2(dataroot, True, data_aug_conf, grid_conf, ret_boxes=False, pts_occlusion_filter=0, limit=5000)
    return data

    """
    trainloader = torch.utils.data.DataLoader(traindata, batch_size=bsz,
                                              shuffle=True,
                                              num_workers=nworkers,
                                              drop_last=True,
                                              worker_init_fn=worker_rnd_init)
    valloader = torch.utils.data.DataLoader(valdata, batch_size=bsz,
                                            shuffle=False,
                                            num_workers=nworkers)
    
    return trainloader, valloader
    """

def compile_test_data(version, dataroot, data_aug_conf, grid_conf, bsz,
                 nworkers, parser_name):
    valdata = CarlaBEV2(dataroot, True, data_aug_conf, grid_conf, ret_boxes=False, pts_occlusion_filter=0)

    valloader = torch.utils.data.DataLoader(valdata, batch_size=bsz,
                                            shuffle=False,
                                            num_workers=nworkers)

    return None, valloader

def compile_viz_data(version, dataroot, data_aug_conf, grid_conf, bsz,
                 nworkers, parser_name):
    valdata = CarlaBEV2(dataroot, True, data_aug_conf, grid_conf, ret_boxes=True, pts_occlusion_filter=0)

    valloader = torch.utils.data.DataLoader(valdata, batch_size=bsz,
                                            shuffle=False,
                                            num_workers=nworkers)

    return None, valloader


if __name__ == "__main__":
    H=225
    W=400
    resize_lim=(0.193, 0.225)
    final_dim=(128, 352)
    bot_pct_lim=(0.0, 0.22)
    rot_lim=(-5.4, 5.4)
    rand_flip=True
    ncams=6
    max_grad_norm=5.0
    pos_weight=2.13
    logdir='./runs'

    xbound=[-50.0, 50.0, 0.5]
    ybound=[-50.0, 50.0, 0.5]
    zbound=[-10.0, 10.0, 20.0]
    dbound=[4.0, 45.0, 1.0]

    bsz=4
    nworkers=10
    lr=1e-3
    weight_decay=1e-7
    grid_conf = {
        'xbound': xbound,
        'ybound': ybound,
        'zbound': zbound,
        'dbound': dbound,
    }
    data_aug_conf = {
                    'resize_lim': resize_lim,
                    'final_dim': final_dim,
                    'rot_lim': rot_lim,
                    'H': H, 'W': W,
                    'rand_flip': rand_flip,
                    'bot_pct_lim': bot_pct_lim,
                    #'cams': ['00','01','02','03','04','05'],
                    'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                             'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
                    #'cams': ['CAM_FRONT'],
                    'Ncams': ncams,
                }
