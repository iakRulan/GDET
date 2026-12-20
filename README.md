# GDET: Geometry-Aware RGB-D Detection of Industrial Parts

This repository provides the inference code and the trained single-model weights of GDET for the three
[BOP-Industrial](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop25/bop-industrial/) datasets
XYZ-IBD, IPD and ITODD-MV.

> **Only the inference code is available at this stage. The complete code will be released after the paper is accepted.**

## Results

Amodal 2D detection of seen objects on the BOP test sets, scored by the official
[BOP evaluation server](https://bop.felk.cvut.cz/). Each result comes from one model with a single forward
pass per image, without test-time augmentation or model ensembling.

| Dataset | AP | AP50 | AP75 | Time per image | BOP submission | Weights |
|---|---:|---:|---:|---:|---:|---|
| XYZ-IBD | **84.8** | 97.5 | 93.0 | 0.052 s | [56064](https://bop.felk.cvut.cz/sub_info/56064/) | [gdet_xyzibd.safetensors](https://drive.google.com/file/d/1bPM-K5lMOOjMhBbhQ_rwUox7HxsZ2nar/view) |
| IPD | **67.0** | 80.6 | 74.2 | 0.231 s | [56548](https://bop.felk.cvut.cz/sub_info/56548/) | [gdet_ipd.safetensors](https://drive.google.com/file/d/1kqucRGyb7As0EzjhBDxBOpvTjpO4nnO6/view) |
| ITODD-MV † | **74.3** | 87.3 | 82.2 | 0.933 s | [56774](https://bop.felk.cvut.cz/sub_info/56774/) | [gdet_itoddmv.safetensors](https://drive.google.com/file/d/17g6t7EftdlN1LK9hQBfNZx93E3O5bxvJ/view) |

† **Additional training data.** The ITODD-MV model was trained on the official PBR images and on 30,000
synthetic images that we rendered from the official CAD models. The rendered scenes show a few parts on an open
table, and their layout was designed after viewing the public validation images. No real image and no test image
was used for training. With the same initial weights and training schedule but only the official PBR images, the
detector reaches 60.6 AP, so the gain comes from the rendered images. Both versions paste unlabelled part crops
from the official IPD PBR images as distractors. The rendering code will be released with the complete code.

Times are those reported with the submissions. XYZ-IBD and IPD were measured on an NVIDIA RTX 4080 SUPER
(32 GB), ITODD-MV on an Apple M5 in FP32, so the times are not comparable between datasets. The ITODD-MV detector
pass alone takes about 0.02 s per image on an RTX 4090. For IPD and ITODD-MV the reported times include image
loading and CAD score refinement, for XYZ-IBD they do not include image loading.
The submissions are public under the BOP method entry [GDET](https://bop.felk.cvut.cz/method_info/1922/) and
listed on the [leaderboard](https://bop.felk.cvut.cz/leaderboards/detection-bop22/bop-industrial/) for seen objects.

The previous ITODD-MV model (60.6 AP, submission [56532](https://bop.felk.cvut.cz/sub_info/56532/), official PBR
images only) is available with its code at commit [`f5721c0`](https://github.com/iakRulan/GDET/tree/f5721c0).

An additional single-model IPD appearance checkpoint trained on official IPD PBR images plus 20,000 synthetic
images rendered from the official CAD models is also released:
[gdet_ipd_render.safetensors](https://drive.google.com/file/d/1kOPnWaNUpFFX9jV2hZeNs-_1HXgxBYso/view)
(download via `python tools/download_weights.py ipd_render` and run with
`python infer.py --dataset ipd --config configs/ipd_render.yaml --weights weights/gdet_ipd_render.safetensors --bop-root /path/to/bop`).

## Method

A frozen DEIMv2-X visual detector supplies P3, P4 and P5 features. GDET adds three components around it:

- **Geometry encoding.** Depth and camera intrinsics are converted to metric depth, surface normals, depth
  steps and validity masks. A small encoder maps them to a residual for each feature level.
- **Reliability-gated subband fusion.** The geometry features are split into low and high Haar subbands. Each
  subband is weighted by depth coverage, hole boundaries, surface roughness and image saturation. Without
  valid depth the residual is zero and the output equals that of the visual detector.
- **CAD score refinement.** A support plane is fitted to the depth map, and the size of each box is compared
  with the projected CAD models in their stable resting poses. Only scores change. This step has no trained
  parameters.

The submitted configuration differs between datasets:

| Dataset | Input stream | Network input | Geometry branch | Score refinement |
|---|---|---|---|---|
| XYZ-IBD | `gray_xyz`, `depth_xyz` | 640 × 640 | Encoding and gated subband fusion | Soft-NMS |
| IPD | `rgb_photoneo`, `depth_photoneo` | 1024 × 768, central 70 % crop | Encoding | CAD |
| ITODD-MV | `gray_3dlong`, `depth_3dlong` | 1024 × 768 | None, depth is used by the CAD step only | CAD and class consistency |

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

With the pinned PyTorch version, this code reproduces the submitted result files. For XYZ-IBD and IPD on an
RTX 4080 SUPER, all boxes and labels are identical and scores agree to within 1e-12. The ITODD-MV submission was
computed on Apple MPS in FP32, and the code reproduces it exactly on the same machine.

The download script checks the SHA-256 of every file against [`weights/manifest.json`](weights/manifest.json).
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

To submit, sign in at <https://bop.felk.cvut.cz/> and upload the file for the task *Model-based 2D detection
of seen objects*. Test annotations are not public, so test AP is only available from the BOP server.

## Code overview

| Path | Content |
|---|---|
| `infer.py` | Command-line entry point |
| `gdet/detector.py` | Visual detector and geometry branch |
| `gdet/geometry.py` | Geometry encoding, reliability gate and subband fusion |
| `gdet/data.py` | BOP frame reading, resizing and intrinsics |
| `gdet/cad.py` | CAD score refinement |
| `gdet/postprocess.py` | Box mapping, Soft-NMS and rounding |
| `configs/` | Submitted settings for each dataset |
| `assets/` | Resting poses of the IPD and ITODD-MV objects, built with `tools/build_resting_poses.py` |

## Terms of use

The code and weights are provided for non-commercial research. GDET builds on DEIMv2 and DINOv3, and the
datasets have their own licences. See [NOTICE.md](NOTICE.md).

## Acknowledgements

We thank the authors of [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2),
[DINOv3](https://github.com/facebookresearch/dinov3) and the
[BOP benchmark](https://bop.felk.cvut.cz/), and the creators of XYZ-IBD, IPD and ITODD-MV.
