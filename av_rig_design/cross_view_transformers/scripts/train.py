import os
from pathlib import Path
import hashlib
from math import isfinite
from numbers import Integral, Real

import logging
import pytorch_lightning as pl
import hydra
import torch
from omegaconf import OmegaConf, open_dict

from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from cross_view_transformer.common import setup_config, setup_experiment
from cross_view_transformer.callbacks.visualization_callback import VisualizationCallback

os.environ["WANDB_MODE"]="offline"

log = logging.getLogger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'config')
CONFIG_NAME = 'config.yaml'

def force_cudnn_initialization():
    import torch
    s = 32
    dev = torch.device('cuda')
    torch.nn.functional.conv2d(torch.zeros(s, s, s, s, device=dev), torch.zeros(s, s, s, s, device=dev))


def _training_configuration(cfg):
    """Keep scientific/training settings fixed while allowing new output paths."""
    values = OmegaConf.to_container(cfg, resolve=True)
    critical = {key: values[key] for key in ('model', 'loss', 'optimizer', 'scheduler', 'data', 'loader')}
    # Worktree aliases may resolve to the same immutable dataset or Stage 1 asset.
    for key in ('dataset_dir', 'labels_dir', 'val_dir', 'test_dir'):
        if critical['data'].get(key):
            critical['data'][key] = str(Path(critical['data'][key]).expanduser().resolve())
    if critical['model'].get('checkpoint_path'):
        critical['model']['checkpoint_path'] = str(Path(critical['model']['checkpoint_path']).expanduser().resolve())
    critical['trainer'] = {key: values['trainer'][key] for key in
        ('precision', 'gradient_clip_val', 'gradient_clip_algorithm', 'accumulate_grad_batches', 'sync_batchnorm')
        if key in values['trainer']}
    return critical


def _source_identity(configuration):
    """Fingerprint admitted manifests, without rescanning their immutable payloads."""
    data = configuration['data']
    identity = dict(kind='configuration_only', manifests={})
    if data.get('dataset') == 'carla_manifest':
        identity['kind'] = 'carla_manifest_sha256'
        for role, key in (('train', 'dataset_dir'), ('val', 'val_dir'), ('test', 'test_dir')):
            if data.get(key):
                path = Path(data[key]) / 'manifest.json'
                if not path.is_file():
                    raise FileNotFoundError('Training source manifest unavailable: ' + str(path))
                identity['manifests'][role] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Stage 2 deliberately still constructs from the retained original Stage 1 file.
    stage1 = configuration['model'].get('checkpoint_path')
    if stage1:
        path = Path(stage1)
        if not path.is_file():
            raise FileNotFoundError('Retained model initialization checkpoint unavailable: ' + str(path))
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        identity['initialization_checkpoint_sha256'] = digest.hexdigest()
    return identity


def prepare_training_resume(cfg):
    """Select an explicit full-state checkpoint and reject changed training inputs.

    This contract verifies optimizer/scheduler continuation. It does not establish
    exact mid-epoch replay of multiworker DataLoader state or renderer output.
    """
    configuration = _training_configuration(cfg)
    horizon = configuration['scheduler'].get('total_steps')
    stop = cfg.trainer.max_steps
    if (not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1
            or not isinstance(stop, Integral) or isinstance(stop, bool) or not 1 <= stop <= horizon):
        raise ValueError('Training max_steps must fit inside the declared OneCycle total_steps')
    contract = dict(version=1, configuration=configuration, sources=_source_identity(configuration))
    requested = cfg.experiment.get('resume_checkpoint')
    path = None
    if requested is not None:
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError('resume_checkpoint must be an explicit checkpoint file or null for a fresh run')
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError('Resume checkpoint unavailable: ' + str(path))
        saved = torch.load(path, map_location='cpu')
        if (not isinstance(saved, dict) or not isinstance(saved.get('state_dict'), dict)
                or not saved['state_dict'] or not isinstance(saved.get('loops'), dict)
                or not isinstance(saved.get('optimizer_states'), list) or len(saved['optimizer_states']) != 1
                or not isinstance(saved.get('lr_schedulers'), list) or len(saved['lr_schedulers']) != 1):
            raise ValueError('Resume requires a full Lightning training checkpoint, not weights only')
        step = saved.get('global_step')
        if not isinstance(step, Integral) or isinstance(step, bool) or not 0 <= step < stop:
            raise ValueError('Resume checkpoint must precede the requested training stop')
        saved_cfg = OmegaConf.create(saved.get('hyper_parameters', {}))
        prior = saved_cfg.get('experiment', {}).get('native_resume_contract')
        if prior is None:
            raise ValueError('Resume checkpoint lacks the native training/source identity contract')
        if OmegaConf.to_container(prior, resolve=True) != contract:
            raise ValueError('Resume architecture, loss, optimizer, scheduler, data or source identity differs')
        if _training_configuration(saved_cfg) != configuration:
            raise ValueError('Resume checkpoint hyperparameters differ from their saved training contract')
        # Keep the version-1 contract shape compatible with existing checkpoints.
        saved_values = OmegaConf.to_container(saved_cfg, resolve=True)
        requested_values = OmegaConf.to_container(cfg, resolve=True)
        if (saved_values.get('experiment', {}).get('seed') != requested_values.get('experiment', {}).get('seed')
                or saved_values.get('metrics') != requested_values.get('metrics')):
            raise ValueError('Resume seed or metric configuration differs from saved training hyperparameters')
        schedule = saved['lr_schedulers'][0]
        optimizer = saved['optimizer_states'][0]
        if not isinstance(schedule, dict) or schedule.get('total_steps') != horizon:
            raise ValueError('Resume scheduler state has a different OneCycle horizon')
        if (not isinstance(optimizer, dict) or not isinstance(optimizer.get('param_groups'), list)
                or not optimizer['param_groups'] or not isinstance(optimizer.get('state'), dict)):
            raise ValueError('Resume checkpoint has no optimizer parameter groups')
        if step > 0 and not optimizer['state']:
            raise ValueError('Completed native Adam updates require initialized parameter state')
        # The native path has one optimizer and one scheduler step per global update.
        if (type(schedule.get('last_epoch')) is not int or schedule['last_epoch'] != step
                or type(schedule.get('_step_count')) is not int or schedule['_step_count'] != step + 1):
            raise ValueError('Resume scheduler counters disagree with global_step')
        rates = [group.get('lr') for group in optimizer['param_groups'] if isinstance(group, dict)]
        if (len(rates) != len(optimizer['param_groups'])
                or any(isinstance(value, bool) or not isinstance(value, Real)
                       or not isfinite(value) or value < 0 for value in rates)
                or schedule.get('_last_lr') != rates):
            raise ValueError('Resume optimizer learning rates disagree with the scheduler')
        for parameter_state in optimizer['state'].values():
            if not isinstance(parameter_state, dict) or 'step' not in parameter_state:
                raise ValueError('Resume Adam state lacks a parameter step')
            value = torch.as_tensor(parameter_state['step'])
            if (value.numel() != 1 or value.dtype == torch.bool or not torch.isfinite(value).all()
                    or not 0 <= float(value) <= step or float(value) != int(value)):
                raise ValueError('Resume Adam parameter step disagrees with global_step')
        log.info('Resuming full training state from %s.', path)
    # ModelModule saves this resolved contract with its normal Lightning hyperparameters.
    with open_dict(cfg.experiment):
        cfg.experiment.native_resume_contract = contract
    return path


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg):
    setup_config(cfg)
    ckpt_path = prepare_training_resume(cfg)
    if cfg.trainer.get('accelerator') != 'cpu' and cfg.trainer.get('gpus', 0):
        force_cudnn_initialization()

    pl.seed_everything(cfg.experiment.seed, workers=True)

    Path(cfg.experiment.save_dir).mkdir(exist_ok=True, parents=False)

    # Create and load model/data
    model_module, data_module, viz_fn = setup_experiment(cfg)

    # Loggers and callbacks
    if cfg.experiment.get('logger') == 'tensorboard':
        logger = pl.loggers.TensorBoardLogger(cfg.experiment.save_dir,
                                            name=cfg.experiment.project,
                                            version=cfg.experiment.uuid)
    else:
        logger = pl.loggers.WandbLogger(project=cfg.experiment.project,
                                       save_dir=cfg.experiment.save_dir,
                                       id=cfg.experiment.uuid)

    dirpath = cfg.experiment.checkpoint_path
    if not os.path.exists(dirpath):
        os.makedirs(dirpath)

    callbacks = [
        LearningRateMonitor(logging_interval='epoch'),
        ModelCheckpoint(dirpath=dirpath,
                        filename='model',
                        every_n_train_steps=cfg.experiment.checkpoint_interval),
    ]
    if viz_fn is not None:
        callbacks.append(VisualizationCallback(viz_fn, cfg.experiment.log_image_interval))
    # Explicit callbacks can audit a bounded native run without replacing its trainer.
    callbacks.extend(hydra.utils.instantiate(callback) for callback in cfg.experiment.get('callbacks', []))

    # Lightning restores the model, optimizer, scheduler and loop state exactly once.
    trainer = pl.Trainer(logger=logger,
                         callbacks=callbacks,
                         strategy=DDPStrategy(find_unused_parameters=False),
                         **cfg.trainer)
    trainer.fit(model_module, datamodule=data_module, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
