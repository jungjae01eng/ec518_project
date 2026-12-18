from __future__ import annotations

from collections.abc import Callable
import hashlib
from numbers import Integral
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Tuple, Dict, Optional

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, DictConfig

# Original CVT tools can start with only the AV/CVT directories on PYTHONPATH.
PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from av_rig_design.output_paths import register_hydra_resolvers

register_hydra_resolvers()

def epoch_updates(scenes, batch_size, epochs):
    """One device, one update per physical batch, with the last partial batch retained."""
    if any(type(value) is not int or value <= 0 for value in (scenes, batch_size, epochs)):
        raise ValueError('Scene, batch and epoch counts must be positive integers')
    return ((scenes + batch_size - 1) // batch_size) * epochs


if not OmegaConf.has_resolver('ec518_epoch_updates'):
    OmegaConf.register_new_resolver('ec518_epoch_updates', epoch_updates)

# Inference should not require the training datasets or metric dependencies.
if TYPE_CHECKING:
    from .model.model_module import ModelModule
    from .data.data_module import DataModule


def setup_config(cfg: DictConfig, override: Optional[Callable] = None):
    """Resolve configuration without creating experiment directories."""
    OmegaConf.set_struct(cfg, False)

    if override is not None:
        override(cfg)

    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, True)


def setup_network(cfg: DictConfig):
    return instantiate(cfg.model)


def setup_model_module(cfg: DictConfig) -> ModelModule:
    from torchmetrics import MetricCollection
    from .model.model_module import ModelModule
    from .losses import MultipleLoss

    from av_rig_design.data_collection.six_view_format import TASK as six_view_task

    data = cfg.get('data', {})
    if data.get('expected_task') == six_view_task and data.get('load_multitask_targets'):
        # Keep the two stages on the same reconstruction, even if an old donor was supplied by mistake.
        manifests = {split: hashlib.sha256((Path(data[key]) / 'manifest.json').read_bytes()).hexdigest()
                     for split, key in (('train', 'dataset_dir'), ('val', 'val_dir'))}
        backbone = instantiate(cfg.model, expected_manifests=manifests)
    else:
        backbone = setup_network(cfg)
    initializer = cfg.get('experiment', {}).get('vehicle_initialization_checkpoint')
    if initializer and not cfg.experiment.get('resume_checkpoint'):
        from av_rig_design.perception.cvt import initialize_nuscenes_vehicle
        # The pinned donor contains vehicle CVT weights; the two-task wrapper adds its own lane head.
        vehicle = backbone.cvt if cfg.model.get('_target_') == 'av_rig_design.perception.cvt.build_vehicle_lane_cvt' else backbone
        initialize_nuscenes_vehicle(vehicle, initializer)
    # Research losses can already return (total, named terms); legacy loss dictionaries still compose normally.
    loss_func = instantiate(cfg.loss) if '_target_' in cfg.loss else MultipleLoss(instantiate(cfg.loss))
    metrics = MetricCollection({k: v for k, v in instantiate(cfg.metrics).items()})

    model_module = ModelModule(backbone, loss_func, metrics,
                               cfg.optimizer, cfg.scheduler,
                               cfg=cfg)

    return model_module


# Only this completed November 15 collection has a recorded directory migration.
_MULTITASK_MANIFESTS = {
    'train': 'ebf223c7923c35395b5f1ac59a4ab97cf05ab0173eb0e3abe9234a22b29b96a0',
    'val': 'ce7960a507241fb4d6faf8a87fe90c70b9246b4976d0b7a9640f47a3f1e969f3',
    'test': 'a2d2a9744abb2a32ee2d25e8f4d5615eed1617bd7c28b4af5fbecd2fd06a163f',
}


def relocated_multitask_paths(data):
    """Translate the four historical split paths together, after verifying the original manifests."""
    old = PROJECT / 'datasets/ec518_multitask_20261115'
    new = old.with_name('20261115_multitask_pretrain_25k')
    roles = {'dataset_dir': 'train', 'labels_dir': 'train', 'val_dir': 'val', 'test_dir': 'test'}
    if (data.get('dataset') != 'carla_manifest' or data.get('expected_task') != 'ec518_multitask'
            or not any(data.get(key) == str(old / split) for key, split in roles.items())):
        return {}
    if not new.is_dir() or new.resolve() != new:
        return {}
    if (old.exists() or old.is_symlink()) and old.resolve() != new:
        return {}  # A separate dataset at the original location keeps its own identity.
    if any(data.get(key) != str(old / split) for key, split in roles.items()):
        raise ValueError('Incomplete or mixed split paths for the relocated multitask collection')
    for split, digest in _MULTITASK_MANIFESTS.items():
        manifest = new / split / 'manifest.json'
        if manifest.resolve() != manifest or hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Relocated {split} manifest differs from the recorded multitask collection')
    return {key: str(new / split) for key, split in roles.items()}


def setup_data_module(cfg: DictConfig) -> DataModule:
    from .data.data_module import DataModule

    # Standalone evaluators can pass the original checkpoint's data configuration directly.
    paths = relocated_multitask_paths(cfg.data)
    data = OmegaConf.merge(cfg.data, paths) if paths else cfg.data
    return DataModule(data.dataset, data, cfg.loader)


def setup_viz(cfg: DictConfig) -> Callable:
    return instantiate(cfg.visualization)


def setup_experiment(cfg: DictConfig) -> Tuple[ModelModule, DataModule, Callable]:
    model_module = setup_model_module(cfg)
    data_module = setup_data_module(cfg)
    viz_fn = setup_viz(cfg)

    return model_module, data_module, viz_fn


def load_backbone(checkpoint_path: str, prefix: str = 'backbone', map_location='cpu', image_size=None):
    if image_size is not None:
        try:
            width, height = image_size
        except (TypeError, ValueError) as error:
            raise ValueError('image_size must contain positive integer width and height') from error
        if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
               for value in (width, height)):
            raise ValueError('image_size must contain positive integer width and height')
        image_size = (int(width), int(height))

    # Restore the saved configuration without depending on training utilities.
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    cfg = OmegaConf.to_object(checkpoint['hyper_parameters'])
    cfg = DictConfig(cfg)

    # Rebuild image planes for the requested capture size, retaining all saved
    # weights and the BEV configuration.
    if image_size is not None:
        width, height = image_size
        for name in ('backbone', 'cross_view'):
            cfg.model.encoder[name].image_width = width
            cfg.model.encoder[name].image_height = height

    state_dict = remove_prefix(checkpoint['state_dict'], prefix)

    backbone = setup_network(cfg)
    backbone.load_state_dict(state_dict)

    return backbone


def remove_prefix(state_dict: Dict, prefix: str) -> Dict:
    result = dict()

    for k, v in state_dict.items():
        tokens = k.split('.')

        if tokens[0] == prefix:
            tokens = tokens[1:]

        key = '.'.join(tokens)
        result[key] = v

    return result
