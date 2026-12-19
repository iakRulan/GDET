# Third-party material and terms of use

The released weights and the DEIMv2-based detector are for **non-commercial research use only**.

| Material | Used for | Terms |
|---|---|---|
| [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) | Detector code, included as an unmodified git submodule pinned to commit `f005f50`. The released weights were fine-tuned from its COCO-pretrained DEIMv2-X model. | [DEIMv2 License](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/f005f50ce565e63f6c298feccb51901a98c3d035/LICENSE.md), non-commercial. Copyright (c) 2026 INTELLINDUST INFORMATION TECHNOLOGY (SHENZHEN) CO., LTD. |
| [DINOv3](https://github.com/facebookresearch/dinov3) | Backbone of DEIMv2-X (ViT-S/16+) | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) |
| [XYZ-IBD](https://huggingface.co/datasets/bop-benchmark/xyzibd) | Training, validation and test images | CC BY-NC-SA 4.0 |
| [IPD](https://huggingface.co/datasets/bop-benchmark/ipd) | Training, validation and test images, CAD models | CC BY 4.0 |
| [ITODD-MV](https://huggingface.co/datasets/bop-benchmark/itoddmv) | Training, validation and test images, CAD models | CC BY-NC-SA 4.0 |

Changes to the DEIMv2 material: the weights were fine-tuned on the datasets above, and a separate geometry
branch was added for XYZ-IBD and IPD. This repository contains no dataset files. Please download them from
the official pages.
