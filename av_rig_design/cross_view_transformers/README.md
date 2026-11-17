# <div align="center">**Cross View Transformers**</div>

This is the vendored upstream reference. For the EC518 environment, CARLA datasets and Stage 1/2 commands, use the [project README](../../README.md). The [perception guide](../perception/README.md) describes the local model and continuation contracts. The demos and setup below describe the original CVT project. Local training and inspection commands follow the [EC518 output conventions](../../docs/output_conventions.md).


------------------

<div align="center"><img src="docs/assets/teaser.jpg" width="65%"></div>
<br>


This repository contains the source code and data for our paper:

> [**Cross-view Transformers for real-time Map-view Semantic Segmentation**](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Cross-View_Transformers_for_Real-Time_Map-View_Semantic_Segmentation_CVPR_2022_paper.html)<br>
> [Brady Zhou](https://www.bradyzhou.com/), [Philipp Kr&auml;henb&uuml;hl](http://www.philkr.net/)  
> [*CVPR 2022*](https://openaccess.thecvf.com/CVPR2022?day=all)

## <div align="center">**Demos**</div>

<br>

<div align="center"><img src="docs/assets/predictions.gif" width="75%"/></div>
<div align="center">
<b>Map-view Segmentation:</b>
The model uses multi-view images to produce a map-view segmentation at 45 FPS
</div>
<br>

<div align="center"><img src="docs/assets/map.gif" width="40%"/></div>
<div align="center">
<b>Map Making:</b>
With vehicle pose, we can construct a map by fusing model predictions over time
</div>
<br>

<div align="center"><img src="docs/assets/attention.gif" width="75%"/></div>
<div align="center">
<b>Cross-view Attention:</b>
For a given map-view location, we show which image patches are being attended to
</div>
<br>

## <div align="center">**Installation**</div>

```bash
# Clone repo
git clone https://github.com/bradyz/cross_view_transformers.git

cd cross_view_transformers

# Setup conda environment
conda create -y --name cvt python=3.8

conda activate cvt
conda install -y pytorch torchvision cudatoolkit=11.3 -c pytorch

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

## <div align="center">**Data**</div>

<div align="center"><img src="docs/assets/view_data.gif" width="75%"/></div>
<br>

Documentation:
* [Dataset setup](docs/dataset_setup.md)
* [Label generation](docs/label_generation.md) (optional)

<br/>

Download the original datasets and our generated map-view labels

| | Dataset | Labels |
| :-- | :-- | :-- |
| nuScenes | [keyframes + map expansion](https://www.nuscenes.org/nuscenes#download) (60 GB) | [cvt_labels_nuscenes.tar.gz](https://www.cs.utexas.edu/~bzhou/cvt/cvt_labels_nuscenes.tar.gz) (361 MB) |
| Argoverse 1.1 | [3D tracking](https://www.argoverse.org/av1.html#download-link) | coming soon™ |

<br/>

The structure of the extracted data should look like the following

```
/datasets/
├─ nuscenes/
│  ├─ v1.0-trainval/
│  ├─ v1.0-mini/
│  ├─ samples/
│  ├─ sweeps/
│  └─ maps/
│     ├─ basemap/
│     └─ expansion/
└─ cvt_labels_nuscenes/
   ├─ scene-0001/
   ├─ scene-0001.json
   ├─ ...
   ├─ scene-1000/
   └─ scene-1000.json
```

When everything is setup correctly, check out the dataset with

```bash
python3 scripts/view_data.py \
  data=nuscenes \
  data.dataset_dir=/media/datasets/nuscenes \
  data.labels_dir=/media/datasets/cvt_labels_nuscenes \
  data.version=v1.0-mini \
  visualization=nuscenes_viz \
  +split=val
```

# <div align="center">**Training**</div>

Upstream training uses [PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning/tree/1.6.2), [Weights & Biases](https://wandb.ai/site) and [Hydra](https://hydra.cc).

<br>

An average job of 50k training iterations takes ~8 hours.  
Our models were trained using 4 GPU jobs, but also can be trained on single GPU.

To train a model,

```bash
python3 scripts/train.py \
  +experiment=cvt_nuscenes_vehicle \
  data.dataset_dir=/media/datasets/nuscenes \
  data.labels_dir=/media/datasets/cvt_labels_nuscenes
```

For more information, see

* `config/config.yaml` - base config
* `config/model/cvt.yaml` - model architecture
* `config/experiment/cvt_nuscenes_vehicle.yaml` - additional overrides

## <div align="center">**Additional Information**</div>

### **Awesome Related Repos**

* https://github.com/wayveai/fiery
* https://github.com/nv-tlabs/lift-splat-shoot
* https://github.com/tom-roddick/mono-semantic-maps

### **License**

This project is released under the [MIT license](LICENSE)

### **Citation**

If you find this project useful for your research, please use the following BibTeX entry.

```bibtex
@inproceedings{zhou2022cross,
    title={Cross-view Transformers for real-time Map-view Semantic Segmentation},
    author={Zhou, Brady and Kr{\"a}henb{\"u}hl, Philipp},
    booktitle={CVPR},
    year={2022}
}
```
