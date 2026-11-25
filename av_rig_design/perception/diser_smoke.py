"""Verify a completed fixed-six pilot and optionally execute one supervised optimizer update."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from cross_view_transformer.common import setup_data_module, setup_model_module


CONFIG = Path(__file__).resolve().parents[1] / 'cross_view_transformers/config'


def configuration(root, stage, train_count, val_count, workers, donor=None):
    """Use the production profile with an explicit pilot identity and sample counts."""
    os.environ['EC518_DATA_ROOT'] = str(Path(root).resolve())
    if donor is not None:
        variable = 'EC518_NUSCENES_CHECKPOINT' if stage == 1 else 'EC518_STAGE1_CHECKPOINT'
        os.environ[variable] = str(Path(donor).resolve(strict=True))
    with initialize_config_dir(config_dir=str(CONFIG)):
        cfg = compose(config_name='config', overrides=[f'+experiment=cvt_diser_six_stage{stage}_v1',
                      'data.expected_pilot=true', f'data.expected_train_samples={train_count}',
                      f'data.expected_val_samples={val_count}', f'loader.num_workers={workers}'])
    return cfg


def _sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def review_inputs(cfg):
    """Read each pilot file under both label modes and compare the five common tensors."""
    vehicle = setup_data_module(cfg)
    with_aux = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=True))
    with_aux.load_multitask_targets = True
    aux = type(vehicle)(with_aux.dataset, with_aux, cfg.loader)
    splits = {}
    for split in ('train', 'val'):
        strict = vehicle.get_split(split, loader=False)
        annotated = aux.get_split(split, loader=False)
        if not strict.pilot or strict.samples != annotated.samples:
            raise ValueError('Expected the same explicitly identified pilot samples in both modes')
        valid_pixels = paint_pixels = eligible = 0
        for i, row in enumerate(strict.samples):
            if _sha256(strict.root / row['path']) != row['sha256']:
                raise ValueError(f"Sample checksum differs from the manifest: {row['sample_id']}")
            base, labeled = strict[i], annotated[i]
            for k in ('image', 'intrinsics', 'extrinsics', 'bev', 'view'):
                if not torch.equal(base[k], labeled[k]) or base[k].dtype != labeled[k].dtype:
                    raise ValueError(f"Auxiliary inputs changed {k} in {row['sample_id']}")
            if not torch.equal(base['bev'], labeled['vehicle_bev']):
                raise ValueError('The two stages received different vehicle targets')
            valid_pixels += int(labeled['lane_valid'].sum())
            paint_pixels += int((labeled['lane_valid'] & labeled['lane_bev'].bool()).sum())
            eligible += int(labeled['signal_eligible'])
        splits[split] = dict(scenes=len(strict), sha256=strict.manifest_sha256, lane_valid_cells=valid_pixels,
                             lane_paint_cells=paint_pixels, lane_known_negative_cells=valid_pixels - paint_pixels,
                             eligible_signals=eligible, checksums_and_shared_fields_verified=True)
    return splits


def run(args):
    if args.mode != 'inputs' and args.checkpoint is None:
        raise ValueError('Choose an explicit initialization checkpoint for a supervised smoke test')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA device is visible to this process')
    device = torch.device(args.device)
    cfg = configuration(args.data_root, 2 if args.mode == 'stage2' else 1, args.train_count,
                        args.val_count, args.workers, args.checkpoint)
    seed_everything(cfg.experiment.seed, workers=True)
    dm = setup_data_module(cfg)
    receipt = dict(mode=args.mode, device=str(device), torch_version=torch.__version__, batch_size=cfg.loader.batch_size,
                   workers=cfg.loader.num_workers, epochs=cfg.trainer.max_epochs, horizon=cfg.scheduler.total_steps)
    if args.mode == 'inputs':
        receipt['input_review'] = review_inputs(cfg)
    loader = dm.train_dataloader()
    receipt.update(loader_class=type(loader).__name__, sampler_class=type(loader.sampler).__name__,
                   collate_function=loader.collate_fn.__name__, drop_last=loader.drop_last)
    receipt['train_batches'] = len(loader)
    receipt['val_batches'] = len(dm.val_dataloader())
    if len(loader) * cfg.trainer.max_epochs != cfg.scheduler.total_steps or loader.drop_last:
        raise ValueError('Schedule length differs from the ordinary TRAIN loader')
    batch = next(iter(loader))
    if batch['image'].shape != (16, 6, 3, 224, 400) or batch['bev'].shape != (16, 1, 200, 200):
        raise ValueError('Smoke test needs 16 distinct complete six-camera TRAIN records')
    receipt['batch_shapes'] = {k: list(v.shape) for k, v in batch.items()}
    if args.mode == 'inputs':
        return receipt
    if device.type == 'cuda':
        card = torch.cuda.get_device_properties(0)
        receipt.update(gpu=card.name, gpu_bytes=card.total_memory)
        if args.require_a100 and ('A100' not in card.name or card.total_memory < 75*2**30):
            raise RuntimeError('Expected an SCC A100 with 80 GB of memory')
    elif args.require_a100:
        raise RuntimeError('--require-a100 requires a CUDA job')
    if device.type == 'cpu':
        cfg.metrics = {}  # The original vehicle IoU metric allocates a CUDA tensor.
    m = setup_model_module(cfg).to(device)
    batch = {k: v.to(device) for k, v in batch.items()}
    (opt,), (sched_cfg,) = m.configure_optimizers()
    sched = sched_cfg['scheduler']
    if opt.state or not isinstance(opt, torch.optim.AdamW) or not isinstance(sched, torch.optim.lr_scheduler.OneCycleLR):
        raise ValueError('A new Stage 1/2 run requires fresh AdamW and OneCycle state')
    receipt['checkpoint_sha256'] = _sha256(Path(args.checkpoint))
    receipt['initial_lr'] = opt.param_groups[0]['lr']
    m.train()
    opt.zero_grad(set_to_none=True)
    pred = m(batch)
    loss, parts = m.loss_func(pred, batch)
    if pred['bev'].shape != batch['bev'].shape or not all(torch.isfinite(v).all() for v in (*pred.values(), loss, *parts.values())):
        raise ValueError('Nonfinite prediction, supervised loss, or vehicle output shape mismatch')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.trainer.gradient_clip_val)
    if not torch.isfinite(norm) or norm.item() <= 0:
        raise ValueError('Expected finite, nonzero supervised gradients')
    opt.step()
    sched.step()
    if not all(torch.isfinite(p).all() for p in m.parameters()):
        raise ValueError('Supervised update produced nonfinite parameters')
    receipt.update(output_shapes={k:list(v.shape) for k,v in pred.items()}, loss=loss.item(),
                   loss_components={k:v.item() for k,v in parts.items()}, preclip_grad_norm=norm.item(),
                   updates=sched.last_epoch, next_lr=opt.param_groups[0]['lr'])
    if args.mode == 'stage2':
        receipt.update(valid_lane_cells=int(batch['lane_valid'].sum()), eligible_signals=int(batch['signal_eligible'].sum()))
    if device.type == 'cuda':
        receipt.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['inputs','stage1','stage2'], required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-count', type=int, default=40)
    p.add_argument('--val-count', type=int, default=20)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', choices=['cuda','cpu'], default='cpu')
    p.add_argument('--require-a100', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        p.error('Choose a new receipt path')
    result = run(a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
