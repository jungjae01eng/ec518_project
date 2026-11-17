from __future__ import annotations

from collections.abc import Callable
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

    backbone = setup_network(cfg)
    # Research losses can already return (total, named terms); legacy loss dictionaries still compose normally.
    loss_func = instantiate(cfg.loss) if '_target_' in cfg.loss else MultipleLoss(instantiate(cfg.loss))
    metrics = MetricCollection({k: v for k, v in instantiate(cfg.metrics).items()})

    model_module = ModelModule(backbone, loss_func, metrics,
                               cfg.optimizer, cfg.scheduler,
                               cfg=cfg)

    return model_module


def setup_data_module(cfg: DictConfig) -> DataModule:
    from .data.data_module import DataModule

    return DataModule(cfg.data.dataset, cfg.data, cfg.loader)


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
