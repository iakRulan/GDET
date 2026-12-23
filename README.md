# GDET: Geometry-Aware RGB-D Detection of Industrial Parts

This repository provides the inference code and the trained single-model weights of GDET with **pixelwise depth
trust (PDT)** for the three
[BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/detection-bop22/bop-industrial/) datasets
XYZ-IBD, IPD and ITODD-MV. Depth sensors also return wrong values that are marked as valid. PDT estimates for every
pixel how far the depth can be trusted.

> **Only the inference code is available at this stage. The complete code will be released after the paper is accepted.**

## Models

All weights are single models. They need one forward pass per image and use no test-time augmentation and no model
ensembling.

### GDET with PDT

These are the current models and the default of `infer.py`.

| Dataset | Configuration | Weights | Time per image |
|---|---|---|---:|
| XYZ-IBD | `configs/xyzibd.yaml` | [gdet_pdt_xyzibd.safetensors](https://drive.google.com/file/d/1-OeI_nOBkkChYX5m6RyEfo8DujTOpXnb/view) | 0.098 s |
| IPD † | `configs/ipd.yaml` | [gdet_pdt_ipd.safetensors](https://drive.google.com/file/d/1Kg0nlD_5OqA_9SvSKbxv4tB-b9TpIQeP/view) | 0.393 s |
| ITODD-MV † | `configs/itoddmv.yaml` | [gdet_pdt_itoddmv.safetensors](https://drive.google.com/file/d/1UD1-nuJcPGX9AP1SkkDIfjraSI1qrcNK/view) | 0.865 s |
| IPD, official PBR images only | `configs/ipd_official.yaml` | [gdet_pdt_ipd_official.safetensors](https://drive.google.com/file/d/1-YNdsNielu-4YblI8dRYLv5_AiTJ7ajC/view) | 0.416 s |

Their scores on the BOP test sets will be added when the submissions are public. Times were measured with this code
on an NVIDIA RTX 4080 SUPER with `--workers 12` and include image loading, PDT and score refinement. The ITODD-MV
model runs in FP32.

† **Additional training data.** The detectors for IPD and ITODD-MV were trained on the official PBR images and on
20,000 and 30,000 synthetic images that we rendered from the official CAD models. The random layouts of these
images are modelled on the public validation images. Their geometry branch was trained on rendered depth with
simulated sensor errors. PDT was trained on synthetic depth with simulated errors for all datasets. No real image
and no test image was used for training. The rendering code will be released with the complete code.

### Earlier models without PDT

Amodal 2D detection of seen objects on the BOP test sets, scored by the official
[BOP evaluation server](https://bop.felk.cvut.cz/):

| Dataset | AP | AP50 | AP75 | BOP submission | Configuration | Weights |
|---|---:|---:|---:|---:|---|---|
| XYZ-IBD | **84.8** | 97.5 | 93.0 | [56064](https://bop.felk.cvut.cz/sub_info/56064/) | `configs/without_pdt/xyzibd.yaml` | [gdet_xyzibd.safetensors](https://drive.google.com/file/d/1bPM-K5lMOOjMhBbhQ_rwUox7HxsZ2nar/view) |
| IPD, official PBR images only | **67.0** | 80.6 | 74.2 | [56548](https://bop.felk.cvut.cz/sub_info/56548/) | `configs/without_pdt/ipd_official.yaml` | [gdet_ipd.safetensors](https://drive.google.com/file/d/1kqucRGyb7As0EzjhBDxBOpvTjpO4nnO6/view) |
| ITODD-MV † | **74.3** | 87.3 | 82.2 | [56774](https://bop.felk.cvut.cz/sub_info/56774/) | `configs/without_pdt/itoddmv.yaml` | [gdet_itoddmv.safetensors](https://drive.google.com/file/d/17g6t7EftdlN1LK9hQBfNZx93E3O5bxvJ/view) |

These submissions are public under the BOP method entry [GDET](https://bop.felk.cvut.cz/method_info/1922/) and
listed on the [leaderboard](https://bop.felk.cvut.cz/leaderboards/detection-bop22/bop-industrial/) for seen objects.
The ITODD-MV model detects from the image alone and reads the depth map only for the CAD score refinement. The same
holds for [gdet_ipd_render.safetensors](https://drive.google.com/file/d/1kOPnWaNUpFFX9jV2hZeNs-_1HXgxBYso/view) with
`configs/without_pdt/ipd.yaml`, the detector of the current IPD model without geometry branch and PDT.

With the same initial weights and training schedule but only the official PBR images, the ITODD-MV detector reaches
60.6 AP, so its gain comes from the rendered images. Both versions paste unlabelled part crops from the official IPD
PBR images as distractors. The version with official images only (submission
[56532](https://bop.felk.cvut.cz/sub_info/56532/)) is available with its code at commit
[`f5721c0`](https://github.com/iakRulan/GDET/tree/f5721c0).

## Method

A frozen DEIMv2-X visual detector supplies P3, P4 and P5 features. GDET adds four components around it:

- **Pixelwise depth trust (PDT).** Depth sensors return values that are marked as valid but are wrong, more often near
  the outlines of parts. A network with 1.3 million parameters reads the image, the depth map and the features of the
  visual detector. It predicts corrected depth and surface normals and a trust for every pixel. The geometry branch
  then reads the corrected geometry, and the trust replaces the validity mask as its weight.
- **Geometry encoding.** Depth and camera intrinsics are converted to metric depth, surface normals, depth
  steps and validity masks. A small encoder maps them to a residual for each feature level.
- **Reliability-gated subband fusion.** The geometry features are split into low and high Haar subbands. Each
  subband is weighted by depth coverage, hole boundaries, surface roughness and image saturation. Without
  valid depth the residual is zero and the output equals that of the visual detector.
- **CAD score refinement.** A support plane is fitted to the depth map, and the size of each box is compared
  with the projected CAD models in their stable resting poses. Only scores change. This step has no trained
  parameters.

The current configurations differ between datasets:

| Dataset | Input stream | Network input | Geometry branch | PDT | Score refinement |
|---|---|---|---|:-:|---|
| XYZ-IBD | `gray_xyz`, `depth_xyz` | 640 × 640 | Encoding and gated subband fusion | yes | Soft-NMS |
| IPD | `rgb_photoneo`, `depth_photoneo` | 1024 × 768, central 70 % crop | Encoding and gated subband fusion | yes | CAD |
| ITODD-MV | `gray_3dlong`, `depth_3dlong` | 1024 × 768 | Encoding and gated subband fusion | yes | CAD and class consistency |

PDT of the IPD model reads the features of the detector that it was trained with. The weight file therefore also
holds the backbone of that detector, and it is larger than the other files.

## Installation

Python 3.11 and a CUDA GPU are recommended. CPU and Apple MPS also work, but more slowly. XYZ-IBD and IPD use
mixed precision on CUDA and FP32 elsewhere, and ITODD-MV always uses FP32. Results from a different device can
therefore differ slightly from the reported ones.

```bash
git clone --recursive https://github.com/iakRulan/GDET.git
cd GDET
pip install -r requirements.txt
python tools/download_weights.py
```

With the pinned PyTorch version, this code reproduces the submitted result files. On an RTX 4080 SUPER, all boxes,
labels and scores of the four models with PDT are identical to the submitted ones. The submission of the ITODD-MV
model without PDT was computed on Apple MPS, and scores on a CUDA GPU can differ slightly from it.

The script downloads the three current models, one per dataset. `python tools/download_weights.py all` gets
every model, and single files can be named, for example `python tools/download_weights.py gdet_pdt_ipd_official`.
It checks the SHA-256 of every file against [`weights/manifest.json`](weights/manifest.json).
The weights can also be downloaded from the links above and placed in `weights/`.

## Datasets

Download the datasets from the official BOP pages:

| Dataset | Download | Files needed for testing |
|---|---|---|
| XYZ-IBD | [bop-benchmark/xyzibd](https://huggingface.co/datasets/bop-benchmark/xyzibd) | `xyzibd_base.zip`, `xyzibd_test_all.zip` |
| IPD | [bop-benchmark/ipd](https://huggingface.co/datasets/bop-benchmark/ipd) | `ipd_base.zip`, `ipd_test_all.zip`, `ipd_test_all.z01` |
| ITODD-MV | [bop-benchmark/itoddmv](https://huggingface.co/datasets/bop-benchmark/itoddmv) | `itoddmv_base.zip`, `itoddmv_test_all.zip` |

All datasets are listed at <https://bop.felk.cvut.cz/datasets/>, and the folder layout is described in the
[BOP format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md). The code expects:

```text
<bop-root>/
├── xyzibd/
│   ├── test_targets_bop19.json
│   └── test/000001/{gray_xyz, depth_xyz, scene_camera_xyz.json}
├── ipd/
│   ├── test_targets_bop19.json
│   └── test/000000/{rgb_photoneo, depth_photoneo, scene_camera_photoneo.json}
└── itoddmv/
    ├── test_targets_bop19.json
    └── test/000001/{gray_3dlong, depth_3dlong, scene_camera_3dlong.json}
```

## Inference

```bash
python infer.py --dataset xyzibd  --bop-root /path/to/bop
python infer.py --dataset ipd     --bop-root /path/to/bop
python infer.py --dataset itoddmv --bop-root /path/to/bop
```

Results are written to `results/gdet_<dataset>-test.json.gz` in the BOP format for 2D detection, with 100
boxes per image. `--split val` runs the public validation images, and `--limit 8` gives a quick check.

The other models are selected with `--config`, for example:

```bash
python tools/download_weights.py gdet_xyzibd
python infer.py --dataset xyzibd --config configs/without_pdt/xyzibd.yaml --bop-root /path/to/bop
```

To submit, sign in at <https://bop.felk.cvut.cz/> and upload the file for the task *Model-based 2D detection
of seen objects*. Test annotations are not public, so test AP is only available from the BOP server.

### Trust map

PDT can also be used without the detector output. It returns the corrected depth, the normals and two trust maps
in the network input frame:

```python
from pathlib import Path
import torch, yaml
from gdet.data import BOPFrames, collate
from gdet.detector import GDET

config = yaml.safe_load(Path('configs/xyzibd.yaml').read_text())
model = GDET.from_pretrained(config, Path('weights') / config['weights'], torch.device('cuda'))
inputs, _ = collate([BOPFrames(Path('/path/to/bop/xyzibd'), config, 'test')[0]])
maps = model.depth_trust({key: value.cuda() for key, value in inputs.items()})
```

`maps['trust']` is the trust in the corrected depth `maps['depth']`, which the geometry branch uses as its weight.
`maps['reading_trust']` is the trust in the depth that the sensor measured, for example to choose a place where a
gripper touches a part.

## Code overview

| Path | Content |
|---|---|
| `infer.py` | Command-line entry point |
| `gdet/detector.py` | Visual detector, PDT and geometry branch |
| `gdet/pdt.py` | Pixelwise depth trust: corrected depth, normals and trust |
| `gdet/geometry.py` | Geometry encoding, reliability gate and subband fusion |
| `gdet/data.py` | BOP frame reading, resizing and intrinsics |
| `gdet/cad.py` | CAD score refinement |
| `gdet/postprocess.py` | Box mapping, Soft-NMS and rounding |
| `configs/` | Settings with PDT for each dataset, earlier models in `configs/without_pdt/` |
| `assets/` | Resting poses of the IPD and ITODD-MV objects, built with `tools/build_resting_poses.py` |

## Terms of use

The code and weights are provided for non-commercial research. GDET builds on DEIMv2 and DINOv3, and the
datasets have their own licences. See [NOTICE.md](NOTICE.md).

## Acknowledgements

We thank the authors of [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2),
[DINOv3](https://github.com/facebookresearch/dinov3) and the
[BOP benchmark](https://bop.felk.cvut.cz/), and the creators of XYZ-IBD, IPD and ITODD-MV.
