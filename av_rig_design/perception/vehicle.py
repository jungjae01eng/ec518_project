"""Legacy vehicle-only CVT adapter and its BEV visualization."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as mpatches
import numpy as np
from torch import nn
import torch as th

from cross_view_transformer.common import load_backbone
from av_rig_design.output_paths import default_output
from cross_view_transformers.cross_view_transformer.data.tools import gen_dx_bx

mpl.use('Agg')

grid_conf = {
    'xbound': [-50.0, 50.0, 0.5],
    'ybound': [-50.0, 50.0, 0.5],
    'zbound': [-10.0, 10.0, 20.0],
    'dbound': [4.0, 45.0, 1.0],
}
dx, bx, nx = gen_dx_bx(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])
dx, bx, nx = dx.numpy(), bx.numpy(), nx.numpy()


def add_ego(bx, dx):
    # Approximate the ego footprint around the rear axle.
    W = 1.85
    pts = np.array([
        [-4.084/2.+0.5, W/2.],
        [4.084/2.+0.5, W/2.],
        [4.084/2.+0.5, -W/2.],
        [-4.084/2.+0.5, -W/2.],
    ])
    pts = (pts - bx) / dx
    pts[:, [0,1]] = pts[:, [1,0]]
    plt.fill(pts[:, 0], pts[:, 1], '#76b900')


class BEVModel(nn.Module):
    def __init__(self, ckpt_path, device, image_size=None):
        super().__init__()
        self.device = device
        self.network = load_backbone(ckpt_path, image_size=image_size)
        self.network = self.network.to(device)

    def forward(self, batch):
        for name, item in batch.items():
            if name == "cameras": continue
            batch[name] = th.tensor(item).to(self.device).float()#.unsqueeze(0)
            if name in ["intrinsics", "extrinsics"]:
                batch[name] = batch[name].unsqueeze(0)
            elif name == "image" and len(batch[name].shape) == 4:
                batch[name] = batch[name].unsqueeze(0)


        batch["intrinsics"] = batch["intrinsics"][0]
        batch["extrinsics"] = batch["extrinsics"][0]


        cams = batch["cameras"][0]
        batch["image"] = batch["image"][:,:cams,:,:,:]
        batch["intrinsics"] = batch["intrinsics"][:,:cams,:,:]
        batch["extrinsics"] = batch["extrinsics"][:,:cams,:,:]


        out = self.network(batch)
        return out

    def viz(self, batch, binimgs, pred, i):
        # Baseline callers set a run-local directory; direct diagnostics get a fresh one.
        directory = getattr(self, 'visualization_dir', None)
        if directory is None:
            run = default_output('diagnostics', 'vehicle-predictions')
            run.mkdir(parents=True, exist_ok=False)
            directory = run / 'figures'
            directory.mkdir()
            self.visualization_dir = directory
        else:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
        sequence = getattr(self, '_visualization_index', 0)
        self._visualization_index = sequence + 1
        imgs = batch['image'].detach().cpu().numpy()

        out = pred.sigmoid().cpu()

        val = 0.01
        final_dim=(128, 352)
        fH, fW = final_dim
        fig = plt.figure(figsize=(3*fW*val, (1.5*fW + 2*fH)*val))
        gs = mpl.gridspec.GridSpec(3, 3, height_ratios=(1.5*fW, fH, fH))
        gs.update(wspace=0.0, hspace=0.0, left=0.0, right=1.0, top=1.0, bottom=0.0)

        bx_1 = bx[:2]
        dx_1 = dx[:2]

        try:
            for si in range(imgs.shape[0]):
                plt.clf()
                for imgi, img in enumerate(imgs[si]):
                    ax = plt.subplot(gs[1 + imgi // 3, imgi % 3])
                    showimg = np.moveaxis(img,0,2) #* 255.0
                    plt.imshow(showimg)
                    plt.axis('off')

                ax = plt.subplot(gs[0, :])
                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])
                plt.setp(ax.spines.values(), color='b', linewidth=2)
                plt.legend(handles=[
                    mpatches.Patch(color=(0.0, 0.0, 1.0, 1.0), label='Output Vehicle Segmentation'),
                    mpatches.Patch(color='#76b900', label='Ego Vehicle'),
                    mpatches.Patch(color=(1.00, 0.50, 0.31, 0.8), label='Ground truth')
                ], loc=(0.01, 0.86))
                if th.is_tensor(out):
                    out = out.detach().cpu().numpy()
                plt.imshow(out[si].squeeze(0), vmin=0, vmax=1, cmap='Blues')
                plt.imshow(binimgs[si].squeeze(0), vmin=0, vmax=1, cmap='Oranges', alpha=0.3)

                plt.xlim((out.shape[3], 0))
                plt.ylim((0, out.shape[3]))
                add_ego(bx_1, dx_1)

                imname = directory / f'eval{sequence:06}_step{i:06}_{si:03}.jpg'
                print('saving', imname)
                with imname.open('xb') as stream:
                    plt.savefig(stream, format='jpg')
        finally:
            plt.close(fig)


BEVModel.__module__ = 'models'
