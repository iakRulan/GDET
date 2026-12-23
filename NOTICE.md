# Third-party material and terms of use

The released weights and the DEIMv2-based detector are for **non-commercial research use only**.

| Material | Used for | Terms |
|---|---|---|
| [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) | Detector code, included as an unmodified git submodule pinned to commit `f005f50`. The released weights were fine-tuned from its COCO-pretrained DEIMv2-X model. | [DEIMv2 License](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/LICENSE.md), non-commercial. Copyright (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Backbone of DEIMv2-X (ViT-S/16+) | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) |
| [XYZ-IBD](https://huggingface.co/datasets/bop-benchmark/xyzibd) | Training, validation and test images | CC BY-NC-SA 4.0 |
| [IPD](https://huggingface.co/datasets/bop-benchmark/ipd) | Training, validation and test images, CAD models | CC BY 4.0 |
| [ITODD-MV](https://huggingface.co/datasets/bop-benchmark/itoddmv) | Training, validation and test images, CAD models | CC BY-NC-SA 4.0 |

Changes to the DEIMv2 material: the weights were fine-tuned on the datasets above, and a separate geometry branch
and a network for pixelwise depth trust (PDT) were added.

`gdet_itoddmv` and `gdet_pdt_itoddmv` were also trained on 30,000 synthetic images that we rendered from the ITODD-MV
CAD models. These images are adapted material under CC BY-NC-SA 4.0 and are not included here. `gdet_ipd_render` and
`gdet_pdt_ipd` were also trained on 20,000 synthetic images that we rendered from the IPD CAD models. These images are
adapted material under CC BY 4.0 and are not included here.

`assets/resting_poses_ipd.npz` and `assets/resting_poses_itoddmv.npz` are adapted from the CAD models of IPD and
ITODD-MV. They hold up to 90 convex-hull vertices per object, sampled resting rotations and their weights, and
are shared under CC BY 4.0 and CC BY-NC-SA 4.0 respectively. This repository contains no other dataset files.
Please download the datasets from the official pages.
