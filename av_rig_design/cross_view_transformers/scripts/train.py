import os
from pathlib import Path
import hashlib
from numbers import Integral
import sys

# Resolve canonical research modules with the original direct-script PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import av_rig_design
from av_rig_design.output_paths import register_hydra_resolvers

register_hydra_resolvers()

import logging
import pytorch_lightning as pl
import hydra
import torch
from omegaconf import OmegaConf, open_dict

from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from cross_view_transformer.common import (
    _MULTITASK_MANIFESTS, relocated_multitask_paths, setup_config, setup_data_module, setup_experiment,
)
from cross_view_transformer.callbacks.visualization_callback import VisualizationCallback
from cross_view_transformer.model.native_checkpoint import (
    read_legacy_optimizer_attestation, validate_native_checkpoint,
)

os.environ["WANDB_MODE"]="offline"

log = logging.getLogger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'config')
CONFIG_NAME = 'config.yaml'
VEHICLE_LANE_PROTOCOL = 'vehicle_lane_stage1_25k_v1'

def force_cudnn_initialization():
    import torch
    s = 32
    dev = torch.device('cuda')
    torch.nn.functional.conv2d(torch.zeros(s, s, s, s, device=dev), torch.zeros(s, s, s, s, device=dev))


def _training_configuration(cfg):
    """Keep scientific/training settings fixed while allowing new output paths."""
    values = OmegaConf.to_container(cfg, resolve=True)
    critical = {key: values[key] for key in ('model', 'loss', 'optimizer', 'scheduler', 'data', 'loader')}
    # These exact aliases keep the existing checkpoint identity; all arguments stay strict.
    if critical['model'].get('_target_') == 'av_rig_design.perception.cvt.build_multitask_from_stage1':
        critical['model']['_target_'] = 'multitask_perception.build_multitask_from_stage1'
    if critical['loss'].get('_target_') == 'av_rig_design.perception.losses.MultiTaskLoss':
        critical['loss']['_target_'] = 'multitask_perception.MultiTaskLoss'
    # Worktree aliases may resolve to the same immutable dataset or Stage 1 asset.
    for key in ('dataset_dir', 'labels_dir', 'val_dir', 'test_dir'):
        if critical['data'].get(key):
            critical['data'][key] = str(Path(critical['data'][key]).expanduser().resolve())
    if critical['model'].get('checkpoint_path'):
        critical['model']['checkpoint_path'] = str(Path(critical['model']['checkpoint_path']).expanduser().resolve())
    if values['experiment'].get('vehicle_initialization_checkpoint'):
        critical['vehicle_initialization_checkpoint'] = str(Path(values['experiment']['vehicle_initialization_checkpoint']).expanduser().resolve())
    critical['trainer'] = {key: values['trainer'][key] for key in
        ('precision', 'gradient_clip_val', 'gradient_clip_algorithm', 'accumulate_grad_batches', 'sync_batchnorm')
        if key in values['trainer']}
    if values['experiment'].get('protocol') == VEHICLE_LANE_PROTOCOL:
        critical['protocol'] = VEHICLE_LANE_PROTOCOL
        critical['trainer']['max_epochs'] = values['trainer']['max_epochs']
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
    stage1 = configuration.get('vehicle_initialization_checkpoint') or configuration['model'].get('checkpoint_path')
    if stage1:
        path = Path(stage1)
        if not path.is_file():
            raise FileNotFoundError('Retained model initialization checkpoint unavailable: ' + str(path))
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        identity['initialization_checkpoint_sha256'] = digest.hexdigest()
    if configuration.get('protocol') == VEHICLE_LANE_PROTOCOL:
        # New two-task runs pin executable training/model code, without changing historical contracts.
        cvt = PROJECT_ROOT / 'av_rig_design/cross_view_transformers'
        files = [cvt / 'scripts/train.py']
        files += [cvt / 'cross_view_transformer' / name for name in (
            'common.py', 'data/carla_dataset.py', 'data/data_module.py', 'data/common.py',
            'losses.py', 'metrics.py', 'model/model_module.py', 'model/native_checkpoint.py',
            'model/cvt.py', 'model/encoder.py', 'model/decoder.py', 'model/backbones/efficientnet.py')]
        files += [PROJECT_ROOT / 'av_rig_design/perception' / name for name in ('cvt.py', 'model.py', 'losses.py')]
        identity['training_source_sha256'] = {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}
    return identity


def _validate_vehicle_lane_schedule(cfg, configuration, sources):
    """Admit only the pinned TRAIN/VAL data and a one-device accumulated-update budget."""
    data = configuration['data']
    if (sources['manifests'] != {key: _MULTITASK_MANIFESTS[key] for key in ('train', 'val')}
            or data.get('expected_task') != 'ec518_multitask'
            or data.get('load_lane_targets') is not True or data.get('load_multitask_targets') is not False
            or not data.get('require_complete') or data.get('expected_train_samples') != 25000
            or data.get('expected_val_samples') != 1500):
        raise ValueError('Vehicle/lane Stage 1 requires the pinned complete 25k TRAIN and 1.5k VAL manifests only')
    accumulation = cfg.trainer.get('accumulate_grad_batches', 1)
    epochs = cfg.trainer.max_epochs
    if any(type(value) is not int or value < 1 for value in (accumulation, epochs)):
        raise ValueError('Vehicle/lane Stage 1 requires positive integer accumulation and epochs')
    loader = setup_data_module(cfg).get_split('train')
    updates = ((len(loader) + accumulation - 1) // accumulation) * epochs
    cpu = cfg.trainer.get('accelerator') == 'cpu' and not cfg.trainer.get('gpus', 0)
    if (not (cpu or cfg.trainer.get('gpus') == 1) or cfg.trainer.get('num_nodes', 1) != 1
            or cfg.trainer.get('devices', 1) != 1 or loader.batch_size != 1 or loader.drop_last
            or cfg.trainer.get('limit_train_batches', 1.0) != 1.0
            or configuration['scheduler']['total_steps'] != updates):
        raise ValueError('Vehicle/lane schedule must cover every TRAIN batch with declared accumulation on one device')


def prepare_training_resume(cfg):
    """Select an explicit full-state checkpoint and reject changed training inputs.

    This contract verifies optimizer/scheduler continuation. It does not establish
    exact mid-epoch replay of multiworker DataLoader state or renderer output.
    """
    runtime_paths = relocated_multitask_paths(cfg.data)
    configuration = _training_configuration(cfg)
    configuration['data'].update(runtime_paths)
    horizon = configuration['scheduler'].get('total_steps')
    stop = cfg.trainer.max_steps
    if configuration['data'].get('expected_task') == 'ec518_diser_six_v1':
        train_loader = setup_data_module(cfg).get_split('train')
        if (cfg.trainer.gpus != 1 or cfg.trainer.get('accumulate_grad_batches', 1) != 1 or train_loader.drop_last
                or cfg.trainer.limit_train_batches != 1.0 or stop != len(train_loader)*cfg.trainer.max_epochs
                or horizon != stop):
            raise ValueError('Six-view schedule must cover every physical TRAIN batch for the configured epochs on one GPU')
    if (not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1
            or not isinstance(stop, Integral) or isinstance(stop, bool) or not 1 <= stop <= horizon):
        raise ValueError('Training max_steps must fit inside the declared OneCycle total_steps')
    contract = dict(version=1, configuration=configuration, sources=_source_identity(configuration))
    if configuration.get('protocol') == VEHICLE_LANE_PROTOCOL:
        _validate_vehicle_lane_schedule(cfg, configuration, contract['sources'])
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
        comparison = OmegaConf.to_container(prior, resolve=True)
        if comparison != contract:
            # Change only the verified paths in a copy; compare every other field as saved.
            recorded_data = OmegaConf.select(prior, 'configuration.data')
            if OmegaConf.is_dict(recorded_data):
                comparison['configuration']['data'].update(relocated_multitask_paths(recorded_data))
        if comparison != contract:
            raise ValueError('Resume architecture, loss, optimizer, scheduler, data or source identity differs')
        saved_configuration = _training_configuration(saved_cfg)
        saved_configuration['data'].update(relocated_multitask_paths(saved_cfg.data))
        if saved_configuration != configuration:
            raise ValueError('Resume checkpoint hyperparameters differ from their saved training contract')
        # Keep the version-1 contract shape compatible with existing checkpoints.
        saved_values = OmegaConf.to_container(saved_cfg, resolve=True)
        requested_values = OmegaConf.to_container(cfg, resolve=True)
        if (saved_values.get('experiment', {}).get('seed') != requested_values.get('experiment', {}).get('seed')
                or saved_values.get('metrics') != requested_values.get('metrics')):
            raise ValueError('Resume seed or metric configuration differs from saved training hyperparameters')
        schedule = saved['lr_schedulers'][0]
        if not isinstance(schedule, dict) or schedule.get('total_steps') != horizon:
            raise ValueError('Resume scheduler state has a different OneCycle horizon')
        # Share payload validation with the pre-load model hook; neither applies state.
        legacy_identity = None
        if 'native_optimizer_identity' not in saved:
            attestation = cfg.experiment.get('legacy_optimizer_attestation')
            if attestation is not None:
                legacy_identity = read_legacy_optimizer_attestation(attestation, path)
        validate_native_checkpoint(saved, verified_legacy_identity=legacy_identity)
        # The model and run-specific cursor compare the accepted checkpoint's exact contract.
        contract = OmegaConf.to_container(prior, resolve=True)
        log.info('Resuming full training state from %s.', path)
    # ModelModule saves this resolved contract with its normal Lightning hyperparameters.
    if runtime_paths:
        cfg.data.update(runtime_paths)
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

    # Create and load model/data
    model_module, data_module, viz_fn = setup_experiment(cfg)

    # Loggers and callbacks share the run reserved before Hydra started writing.
    run_directory = Path(cfg.experiment.save_dir) / cfg.experiment.uuid
    if cfg.experiment.get('logger') == 'tensorboard':
        logger = pl.loggers.TensorBoardLogger(cfg.experiment.save_dir,
                                            name='',
                                            version=cfg.experiment.uuid)
    else:
        logger = pl.loggers.WandbLogger(project=cfg.experiment.project,
                                       save_dir=str(run_directory),
                                       id=cfg.experiment.uuid)

    dirpath = cfg.experiment.checkpoint_path
    Path(dirpath).mkdir(parents=True, exist_ok=False)

    if cfg.experiment.get('checkpoint_every_epoch'):
        checkpoint = ModelCheckpoint(dirpath=dirpath, filename='epoch-{epoch:02d}-step-{step}',
                                     auto_insert_metric_name=False, every_n_epochs=1, save_top_k=-1,
                                     save_on_train_epoch_end=(cfg.trainer.limit_val_batches == 0), save_last=True)
    else:
        checkpoint = ModelCheckpoint(dirpath=dirpath, filename='model',
                                     every_n_train_steps=cfg.experiment.checkpoint_interval)
    callbacks = [LearningRateMonitor(logging_interval='epoch'), checkpoint]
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
