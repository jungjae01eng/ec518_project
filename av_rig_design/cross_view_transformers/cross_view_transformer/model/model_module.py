"""Native Lightning training wrapper for the CVT perception models."""

import torch
import pytorch_lightning as pl
from pytorch_lightning.trainer.states import TrainerFn

# Re-export the original helper names for existing callers and checkpoints.
from .native_checkpoint import (
    NATIVE_OPTIMIZER_IDENTITY,
    _plain,
    _finite_scalar,
    _scheduler_configuration,
    _optimizer_options,
    read_legacy_optimizer_attestation,
    validate_native_checkpoint,
)


class ModelModule(pl.LightningModule):
    def __init__(self, backbone, loss_func, metrics, optimizer_args, scheduler_args=None, cfg=None):
        super().__init__()

        self.save_hyperparameters(
            cfg,
            ignore=['backbone', 'loss_func', 'metrics', 'optimizer_args', 'scheduler_args'])

        self.backbone = backbone
        self.loss_func = loss_func
        self.metrics = metrics

        self.optimizer_args = optimizer_args
        self.scheduler_args = scheduler_args

    def forward(self, batch):
        # Supervision stays in shared_step's batch; prediction sees only RGB and calibration.
        inputs = {key: batch[key] for key in ('image', 'intrinsics', 'extrinsics')}
        return self.backbone(inputs)

    def shared_step(self, batch, prefix='', on_step=False, return_output=True):
        pred = self(batch)
        loss, loss_details = self.loss_func(pred, batch)

        self.metrics.update(pred, batch)

        if self.trainer is not None:
            self.log(f'{prefix}/loss', loss.detach(), on_step=on_step, on_epoch=True)
            self.log_dict({f'{prefix}/loss/{k}': v.detach() for k, v in loss_details.items()},
                          on_step=on_step, on_epoch=True)

        # Used for visualizations
        if return_output:
            return {'loss': loss, 'batch': batch, 'pred': pred}

        return {'loss': loss}

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, 'train', True,
                                batch_idx % self.hparams.experiment.log_image_interval == 0)

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, 'val', False,
                                batch_idx % self.hparams.experiment.log_image_interval == 0)

    def on_validation_start(self) -> None:
        self._log_epoch_metrics('train')
        self._enable_dataloader_shuffle(self.trainer.val_dataloaders)

    def validation_epoch_end(self, outputs):
        self._log_epoch_metrics('val')

    def _log_epoch_metrics(self, prefix: str):
        """
        lightning is a little odd - it goes

        on_train_start
        ... does all the training steps ...
        on_validation_start
        ... does all the validation steps ...
        on_validation_epoch_end
        on_train_epoch_end
        """
        metrics = self.metrics.compute()

        for key, value in metrics.items():
            if isinstance(value, dict):
                for subkey, val in value.items():
                    self.log(f'{prefix}/metrics/{key}{subkey}', val)
            else:
                self.log(f'{prefix}/metrics/{key}', value)

        self.metrics.reset()

    def _enable_dataloader_shuffle(self, dataloaders):
        """
        HACK for https://github.com/PyTorchLightning/pytorch-lightning/issues/11054
        """
        for v in dataloaders:
            # Only distributed samplers support epoch reseeding.
            if hasattr(v.sampler, 'shuffle'):
                v.sampler.shuffle = True
            if hasattr(v.sampler, 'set_epoch'):
                v.sampler.set_epoch(self.current_epoch)

    def _optimizer_named_parameters(self):
        """The one native AdamW group, shared by construction and resume admission."""
        return [('backbone.' + name, value) for name, value in self.backbone.named_parameters() if value.requires_grad]

    def _native_optimizer_identity(self, checkpoint=None, optimizer=None):
        parameters = [dict(name='backbone.' + name, shape=list(value.shape), dtype=str(value.dtype),
                           requires_grad=value.requires_grad) for name, value in self.backbone.named_parameters()]
        tensors = {name: dict(shape=list(value.shape), dtype=str(value.dtype)) for name, value in self.state_dict().items()}
        selected = self._optimizer_named_parameters()
        groups = [dict(ids=list(range(len(selected))), names=[name for name, _ in selected])]
        inventory, options, scheduler_configuration = [], None, None
        if checkpoint is not None:
            saved = checkpoint['optimizer_states'][0]
            names = {id(value): 'backbone.' + name for name, value in self.backbone.named_parameters()}
            groups = []
            if len(saved['param_groups']) != len(optimizer.param_groups):
                raise ValueError('Actual native optimizer group count differs from serialized state')
            for serialized, live in zip(saved['param_groups'], optimizer.param_groups):
                if len(serialized['params']) != len(live['params']):
                    raise ValueError('Actual native optimizer parameter count differs from serialized state')
                try:
                    groups.append(dict(ids=list(serialized['params']), names=[names[id(value)] for value in live['params']]))
                except KeyError as error:
                    raise ValueError('Native optimizer contains a parameter outside its backbone') from error
            inventory = sorted(saved['state'])
            scheduler = checkpoint['lr_schedulers'][0]
            options = _optimizer_options(saved['param_groups'], scheduler.get('cycle_momentum', False))
            scheduler_configuration = _scheduler_configuration(scheduler)
        return dict(version=1, parameters=parameters, state_tensors=tensors,
                    optimizer_class=_plain(torch.optim.AdamW if optimizer is None else type(optimizer)),
                    groups=groups, initialized_state_ids=inventory, optimizer_options=options,
                    scheduler_configuration=scheduler_configuration)

    def on_save_checkpoint(self, checkpoint):
        # Weights-only files stay compatible with inference/Stage 1 transfer.
        if 'optimizer_states' not in checkpoint:
            return
        if type(self).configure_optimizers is not ModelModule.configure_optimizers:
            raise ValueError('Native continuation does not support overridden configure_optimizers; use the shared parameter selector')
        cfg = _plain(checkpoint.get('hyper_parameters', {}))
        if (_plain(self.optimizer_args) != cfg.get('optimizer')
                or _plain(self.scheduler_args) != cfg.get('scheduler')):
            raise ValueError('Current native optimizer/scheduler configuration differs from checkpoint')
        if _scheduler_configuration(checkpoint['lr_schedulers'][0]) != self._native_scheduler_configuration:
            raise ValueError('Native scheduler configuration changed after construction')
        if len(self.trainer.optimizers) != 1:
            raise ValueError('Native continuation supports one AdamW optimizer')
        checkpoint[NATIVE_OPTIMIZER_IDENTITY] = self._native_optimizer_identity(checkpoint, self.trainer.optimizers[0])
        validate_native_checkpoint(checkpoint, expected_identity=self._native_optimizer_identity())

    def on_load_checkpoint(self, checkpoint):
        # Lightning calls this before model copy and before constructing optimizers.
        trainer = getattr(self, 'trainer', None)
        if trainer is None or trainer.state.fn != TrainerFn.FITTING:
            return
        if type(self).configure_optimizers is not ModelModule.configure_optimizers:
            raise ValueError('Native continuation does not support overridden configure_optimizers; use the shared parameter selector')
        cfg = _plain(checkpoint.get('hyper_parameters', {}))
        if (_plain(self.optimizer_args) != cfg.get('optimizer')
                or _plain(self.scheduler_args) != cfg.get('scheduler')):
            raise ValueError('Current native optimizer/scheduler configuration differs from checkpoint')
        current_contract = _plain(self.hparams.get('experiment', {})).get('native_resume_contract')
        if current_contract is not None and current_contract != cfg.get('experiment', {}).get('native_resume_contract'):
            raise ValueError('Current native training/source contract differs from checkpoint')
        verified = None
        if NATIVE_OPTIMIZER_IDENTITY not in checkpoint:
            if 'optimizer_states' not in checkpoint or 'lr_schedulers' not in checkpoint:
                validate_native_checkpoint(checkpoint)
            experiment = _plain(self.hparams.get('experiment', {}))
            # The connector path includes Lightning HPC overrides; a configured path alone is insufficient.
            actual_path = trainer._checkpoint_connector.resume_checkpoint_path
            verified = read_legacy_optimizer_attestation(experiment.get('legacy_optimizer_attestation'), actual_path)
        validate_native_checkpoint(checkpoint, expected_identity=self._native_optimizer_identity(),
                                   verified_legacy_identity=verified)

    def configure_optimizers(self, disable_scheduler=False):
        parameters = [value for _, value in self._optimizer_named_parameters()]
        optimizer = torch.optim.AdamW(parameters, **self.optimizer_args)

        if disable_scheduler or self.scheduler_args is None:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda lr: 1)
        else:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **self.scheduler_args)

        # Cache the native static schedule once; later saves cannot bless runtime changes.
        self._native_scheduler_configuration = _scheduler_configuration(scheduler.state_dict())
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]
