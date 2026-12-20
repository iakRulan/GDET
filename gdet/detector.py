"""Frozen DEIMv2-X visual detector plus the optional geometry branch."""
from contextlib import nullcontext
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
from torch import nn

from .geometry import GeometryBranch

ROOT = Path(__file__).resolve().parents[1]


def _deimv2(num_classes, height, width):
    repo = ROOT / 'third_party/DEIMv2'
    if not (repo / 'engine').is_dir():
        raise FileNotFoundError('third_party/DEIMv2 is empty. Run: git submodule update --init')
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(ROOT / 'configs/deimv2_x.yaml'), num_classes=num_classes, eval_spatial_size=[height, width])
    return cfg.model, cfg.postprocessor


class GDET(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config['input']
        self.detector, self.postprocessor = _deimv2(len(config['object_ids']), size['height'], size['width'])
        self.geometry = GeometryBranch(**config['geometry']) if config['geometry'] else None
        self.precision = config['precision']

    @classmethod
    def from_pretrained(cls, config, path, device='cuda'):
        model = cls(config)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.to(device).eval().requires_grad_(False)

    def forward(self, inputs):
        features = self.detector.backbone(inputs['appearance'])
        if self.geometry is not None:
            features = self.geometry(features, inputs)
        return self.detector.decoder(self.detector.encoder(features))

    @torch.inference_mode()
    def predict(self, inputs, output_sizes):
        """Return the 100 best boxes (xyxy), scores and labels per image.

        Mixed precision is used on CUDA only, and only if the configuration asks for it.
        Other devices run in FP32.
        """
        device = inputs['appearance'].device
        dtype = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=None)[self.precision]
        with torch.autocast('cuda', dtype=dtype) if dtype and device.type == 'cuda' else nullcontext():
            raw = self(inputs)
        raw = {key: raw[key] for key in ('pred_logits', 'pred_boxes')}
        if self.precision == 'bf16':
            raw = {key: value.float() for key, value in raw.items()}
        return self.postprocessor(raw, torch.tensor(output_sizes, device=device))
