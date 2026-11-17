# Resolve bundled imports and configuration relative to this checkout, not the launch CWD.
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[3]
for directory in (PROJECT, PROJECT / 'av_rig_design/cross_view_transformers'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import hydra
import numpy as np
import cv2

from tqdm import tqdm

from cross_view_transformer.common import setup_config, setup_data_module, setup_viz


def setup(cfg):
    print('See training set by adding +split=train')
    print('Shuffle samples by adding +shuffle=false')

    cfg.loader.batch_size = 1

    if 'split' not in cfg:
        cfg.split = 'val'

    if 'shuffle' not in cfg:
        cfg.shuffle = False


@hydra.main(config_path=str(Path(__file__).resolve().parents[1] / 'config'), config_name='diagnostics')
def main(cfg):
    setup_config(cfg, setup)

    data = setup_data_module(cfg)
    viz = setup_viz(cfg)
    loader = data.get_split(cfg.split, shuffle=cfg.shuffle)

    print(f'{cfg.split}: {len(loader)} total samples')

    for i, batch in enumerate(loader):
        img = np.vstack(viz(batch))
        cv2.imwrite(str(Path(cfg.experiment.save_dir) / cfg.experiment.uuid / f'viz_{i}.png'), img)
        #cv2.imshow('debug', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        #cv2.waitKey(1)

        


if __name__ == '__main__':
    main()
