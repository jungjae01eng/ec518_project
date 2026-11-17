# Resolve bundled imports and configuration relative to this checkout, not the launch CWD.
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[3]
for directory in (PROJECT, PROJECT / 'av_rig_design/cross_view_transformers'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from tqdm import tqdm

import torch
import pytorch_lightning as pl
import hydra

from cross_view_transformer.common import setup_config, setup_network, setup_data_module


def setup(cfg):
    print('Benchmark mixed precision by adding +mixed_precision=True')
    print('Benchmark cpu performance +device=cpu')

    cfg.loader.batch_size = 1

    if 'mixed_precision' not in cfg:
        cfg.mixed_precision = False

    if 'device' not in cfg:
        cfg.device = 'cuda'


@hydra.main(config_path=str(Path(__file__).resolve().parents[1] / 'config'), config_name='diagnostics')
def main(cfg):
    setup_config(cfg, setup)

    pl.seed_everything(2022, workers=True)

    network = setup_network(cfg)
    data = setup_data_module(cfg)
    loader = data.train_dataloader(shuffle=False)

    device = torch.device(cfg.device)

    network = network.to(device)
    network.eval()

    sample = next(iter(loader))
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()}

    with torch.cuda.amp.autocast(enabled=cfg.mixed_precision):
        with torch.no_grad():
            for _ in tqdm(range(1000+1)):
                network(batch)


if __name__ == '__main__':
    main()
