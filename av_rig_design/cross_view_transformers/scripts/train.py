import os
from pathlib import Path

import logging
import pytorch_lightning as pl
import hydra
import torch

from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from cross_view_transformer.common import setup_config, setup_experiment
from cross_view_transformer.callbacks.visualization_callback import VisualizationCallback

os.environ["WANDB_MODE"]="offline"

log = logging.getLogger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[1] / 'config')
CONFIG_NAME = 'config.yaml'

def force_cudnn_initialization():
    s = 32
    dev = torch.device('cuda')
    torch.nn.functional.conv2d(torch.zeros(s, s, s, s, device=dev), torch.zeros(s, s, s, s, device=dev))


def maybe_resume_training(experiment):
    """Resume the furthest training state from this run's checkpoint directory."""
    directory = Path(experiment.checkpoint_path).resolve()
    checkpoints = list(directory.glob('*.ckpt'))
    log.info(f'Searching {directory}.')

    if not checkpoints:
        return None

    def progress(path):
        checkpoint = torch.load(path, map_location='cpu')
        return int(checkpoint['global_step']), path.stat().st_mtime_ns, path.name

    checkpoint = max(checkpoints, key=progress)
    log.info(f'Found {checkpoint}.')
    return checkpoint


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg):
    if cfg.trainer.gpus != 0:
        force_cudnn_initialization()
    setup_config(cfg)

    pl.seed_everything(cfg.experiment.seed, workers=True)

    Path(cfg.experiment.save_dir).mkdir(exist_ok=True, parents=False)

    # Create and load model/data
    model_module, data_module, viz_fn = setup_experiment(cfg)

    # Optionally load model
    ckpt_path = maybe_resume_training(cfg.experiment)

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

    # Train
    trainer = pl.Trainer(logger=logger,
                         callbacks=callbacks,
                         strategy=DDPStrategy(find_unused_parameters=False),
                         **cfg.trainer)
    trainer.fit(model_module, datamodule=data_module, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
