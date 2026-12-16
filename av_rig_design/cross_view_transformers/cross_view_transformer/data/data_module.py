import torch
import pytorch_lightning as pl
from pathlib import Path

from . import get_dataset_module_by_name
from .carla_dataset import CarlaManifestDataset, compile_data


class DataModule(pl.LightningDataModule):
    def __init__(self, dataset: str, data_config: dict, loader_config: dict):
        super().__init__()

        self.data_config = dict(data_config)
        self.loader_config = loader_config
        self.dataroot = data_config['dataset_dir']


    def get_split(self, split, loader=True, shuffle=False):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown dataset split: {split}')
        xbound=[-50.0, 50.0, 0.5]
        ybound=[-50.0, 50.0, 0.5]
        zbound=[-10.0, 10.0, 20.0]
        dbound=[4.0, 45.0, 1.0]
        grid_conf = {
            'xbound': xbound,
            'ybound': ybound,
            'zbound': zbound,
            'dbound': dbound,
        }
        data_aug_conf = {
                        'H': 224, 'W': 400,
                        #'H': 256, 'W': 256,
                        'cams': ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
                                 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT'],
                        'Ncams': 6,
                    }
        dataroot = self.dataroot #+ "/town3/"
        manifest_data = (Path(dataroot) / 'manifest.json').is_file()
        limit = None
        multi = False
        random_angle = self.data_config.get("random_angle", False)
        if split in ('val', 'test'):
            # Validation and held-out testing must never fall back to training records.
            split_dir = self.data_config.get(split + '_dir')
            if manifest_data:
                if not split_dir or Path(split_dir).resolve() == Path(dataroot).resolve():
                    raise ValueError(f'Manifest data requires a separate data.{split}_dir')
                other_split = 'val' if split == 'test' else 'test'
                other_dir = self.data_config.get(other_split + '_dir')
                if other_dir and Path(split_dir).resolve() == Path(other_dir).resolve():
                    raise ValueError('Validation and test directories must be different')
                if not (Path(split_dir) / 'manifest.json').is_file():
                    raise ValueError(f'{split} directory must contain manifest.json')
                dataroot = split_dir
            elif split_dir:
                dataroot = split_dir
            elif split == 'test':
                raise ValueError('Held-out testing requires an explicit data.test_dir')
            else:
                limit = 5000
        elif self.data_config.get("multi", "none") != "none":
            ds = self.data_config["multi"].split("_")
            multi = []
            for d in ds:
                d = d.split("-")
                path = d[0]
                p = d[1]
                if p == "":
                    p = -1 * int(d[2])
                else:
                    p = int(p)
                d = [path, p, int(d[-1])]
                multi.append(d)

        pitch_adjust = int(self.data_config.get("pitch_adjust", 0))
        noadjust = self.data_config.get("noadjust", False)
        dataset = compile_data(dataroot, data_aug_conf=data_aug_conf,
                               grid_conf=grid_conf, parser_name='segmentationdata',pitch_adjust=pitch_adjust,limit=limit,
                               noadjust=noadjust,multi=multi,random_angle=random_angle,
                               load_multitask_targets=self.data_config.get('load_multitask_targets', False),
                               load_lane_targets=self.data_config.get('load_lane_targets', False))
        expected_task = self.data_config.get('expected_task')
        if expected_task is not None and (not isinstance(dataset, CarlaManifestDataset) or dataset.task != expected_task):
            raise ValueError(f'{split} dataset must declare task {expected_task}')
        if isinstance(dataset, CarlaManifestDataset) and dataset.format_version in (2, 3) and dataset.split != split:
            raise ValueError(f'{split} loader received a manifest for {dataset.split}')
        if (isinstance(dataset, CarlaManifestDataset) and dataset.format_version == 3
                and 'expected_pilot' in self.data_config and dataset.pilot != self.data_config['expected_pilot']):
            raise ValueError(f'{split} pilot/production scope differs from the training configuration')
        # Full-stage configurations cannot silently train on an incomplete capture pilot.
        if self.data_config.get('require_complete', False):
            if not isinstance(dataset, CarlaManifestDataset) or dataset.status != 'complete':
                raise ValueError(f'{split} manifest is incomplete; full training is not ready')
            expected_key = 'expected_' + split + '_samples'
            expected_count = self.data_config.get(expected_key)
            if expected_count is None or len(dataset) != int(expected_count):
                raise ValueError(f'{split} dataset has {len(dataset)} samples; expected {expected_count}')
        print("Final dataset length: {}".format(len(dataset)))

        if not loader:
            return dataset

        loader_config = dict(self.loader_config)
        # Actual camera counts can differ across samples; no padded views enter CVT.
        if (isinstance(dataset, CarlaManifestDataset) and dataset.format_version != 3
                and loader_config['batch_size'] != 1):
            raise ValueError('Variable-camera manifest data currently requires batch_size=1')

        if loader_config['num_workers'] == 0:
            loader_config['prefetch_factor'] = 2

        return torch.utils.data.DataLoader(dataset, shuffle=shuffle, **loader_config)

    def train_dataloader(self, shuffle=True):
        return self.get_split('train', loader=True, shuffle=shuffle)

    def val_dataloader(self, shuffle=True):
        return self.get_split('val', loader=True, shuffle=False)

    def test_dataloader(self):
        return self.get_split('test', loader=True, shuffle=False)
