"""TRAIN-only epoch reports and checkpoint continuation use no validation cohort."""
import json
from pathlib import Path
import tempfile
import unittest
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader
from av_rig_design.perception.diser_epoch_monitor import DiserEpochMonitor


class TinyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def training_step(self, batch, batch_idx):
        return {'loss': self.weight*0 + batch['image'].mean()}

    def validation_step(self, *args):
        raise AssertionError('TRAIN-only job must not validate')

    def val_dataloader(self):
        raise AssertionError('TRAIN-only job must not load VAL')

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=.004, weight_decay=1e-7)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.004, total_steps=11280,
            pct_start=.3, div_factor=10, final_div_factor=10, cycle_momentum=False)
        return [opt], [dict(scheduler=sched, interval='step')]


class EpochMonitorTest(unittest.TestCase):
    def test_no_val_full_epoch_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            loader=DataLoader([{'image':torch.tensor([v])} for v in (1.,1.,7.)],batch_size=2)
            def fit(path, epochs, resume=None):
                monitor=DiserEpochMonitor(path)
                ckpt=ModelCheckpoint(dirpath=path/'checkpoints',filename='epoch-{epoch:02d}-step-{step}',
                    auto_insert_metric_name=False,every_n_epochs=1,save_top_k=-1,save_last=True,save_on_train_epoch_end=True)
                trainer=pl.Trainer(max_epochs=epochs,max_steps=11280,accelerator='cpu',logger=False,
                    callbacks=[ckpt,monitor],limit_val_batches=0,num_sanity_val_steps=0,
                    enable_progress_bar=False,enable_model_summary=False)
                trainer.fit(TinyModel(),train_dataloaders=loader,ckpt_path=resume)
                return monitor,ckpt
            first,ckpt=fit(root/'first',1)
            row=first.history[0]
            self.assertEqual(row['train_loss'],3.)
            self.assertEqual(row['train_scenes'],3)
            self.assertTrue(Path(row['checkpoint_path']).is_file())
            saved=torch.load(ckpt.last_model_path,map_location='cpu')
            self.assertEqual(saved['global_step'],2)
            self.assertEqual(saved['lr_schedulers'][0]['total_steps'],11280)
            self.assertEqual(saved['lr_schedulers'][0]['last_epoch'],2)
            self.assertTrue(saved['optimizer_states'][0]['state'])
            self.assertEqual(saved['callbacks'][first.state_key]['history'],first.history)
            resumed,_=fit(root/'resumed',2,ckpt.last_model_path)
            direct,_=fit(root/'direct',2)
            self.assertEqual([r['global_step'] for r in resumed.history],[2,4])
            for a,b in zip(resumed.history,direct.history):
                for key in ('epoch','global_step','train_loss','learning_rate'):
                    self.assertEqual(a[key],b[key])
            self.assertEqual(json.loads((root/'resumed/epoch_metrics.json').read_text()),resumed.history)
            self.assertFalse(any('val' in k or 'best' in k for k in row))
            self.assertFalse(list(root.rglob('best.ckpt')))
