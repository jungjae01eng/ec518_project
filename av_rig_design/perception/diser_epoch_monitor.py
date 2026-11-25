"""Persist full-epoch TRAIN losses without another model pass or validation data."""
import csv
import json
import math
from pathlib import Path
import time
from pytorch_lightning import Callback
from pytorch_lightning.callbacks import ModelCheckpoint


class DiserEpochMonitor(Callback):
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.history = []

    def state_dict(self):
        return {'history': self.history}

    def load_state_dict(self, state_dict):
        self.history = list(state_dict['history'])

    def on_train_start(self, trainer, pl_module):
        self.started = time.monotonic()
        self.prior_elapsed = self.history[-1]['total_elapsed_seconds'] if self.history else 0.0

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_started = time.monotonic()
        self.loss_sum, self.scenes = 0.0, 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = float(outputs['loss'].detach().cpu())
        if not math.isfinite(loss):
            raise ValueError('Nonfinite TRAIN loss')
        count = int(batch['image'].shape[0])
        self.loss_sum += loss * count
        self.scenes += count

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if self.history and self.history[-1]['epoch'] >= epoch:
            return
        if trainer.world_size != 1 or self.scenes == 0:
            raise ValueError('Epoch monitoring requires a nonempty single-GPU TRAIN epoch')
        checkpoint = next(c for c in trainer.callbacks if isinstance(c, ModelCheckpoint) and c.save_top_k == -1)
        elapsed = self.prior_elapsed + time.monotonic() - self.started
        row = dict(epoch=epoch, global_step=trainer.global_step, train_loss=self.loss_sum/self.scenes,
                   train_scenes=self.scenes, learning_rate=float(trainer.optimizers[0].param_groups[0]['lr']),
                   epoch_seconds=time.monotonic()-self.epoch_started, total_elapsed_seconds=elapsed,
                   eta_seconds=elapsed/(len(self.history)+1)*max(0,trainer.max_epochs-epoch),
                   checkpoint_path=checkpoint.format_checkpoint_name(dict(epoch=trainer.current_epoch, step=trainer.global_step)))
        self.history.append(row)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ('json', 'csv'):
            path = self.output_dir/f'epoch_metrics.{suffix}'
            temporary = path.with_suffix(path.suffix+'.tmp')
            with temporary.open('w') as stream:
                if suffix == 'json':
                    json.dump(self.history, stream, indent=2, allow_nan=False)
                    stream.write('\n')
                else:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(self.history)
            temporary.replace(path)
        print(f'Epoch {epoch}/{trainer.max_epochs}: TRAIN loss {row["train_loss"]:.6f}, '
              f'update {trainer.global_step}, LR {row["learning_rate"]:.7g}, '
              f'ETA {row["eta_seconds"]/3600:.2f}h', flush=True)
