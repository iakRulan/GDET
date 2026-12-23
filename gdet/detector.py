"""Frozen DEIMv2-X visual detector, geometry branch and pixelwise depth trust (PDT)."""
from contextlib import nullcontext
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
from torch import nn

from .geometry import GeometryBranch
from .pdt import PDT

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
    """``geometry`` and ``pdt`` of the configuration switch the two parts on. Without them, only the image is used.

    ``pdt_backbone`` gives PDT a visual backbone of its own. It is needed if PDT was trained in front of
    another detector than the one that is used here.
    """

    def __init__(self, config):
        super().__init__()
        size = len(config['object_ids']), config['input']['height'], config['input']['width']
        self.detector, self.postprocessor = _deimv2(*size)
        self.geometry = GeometryBranch(**config['geometry']) if config['geometry'] else None
        self.pdt = PDT(**config['pdt']) if config.get('pdt') is not None else None
        self.pdt_backbone = _deimv2(*size)[0].backbone if config.get('pdt_backbone') else None
        self.precision = config['precision']

    @classmethod
    def from_pretrained(cls, config, path, device='cuda'):
        model = cls(config)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.to(device).eval().requires_grad_(False)

    def forward(self, inputs):
        features = self.detector.backbone(inputs['appearance'])
        if self.pdt is not None:
            inputs = self._trusted(features, inputs)
        if self.geometry is not None:
            features = self.geometry(features, inputs)
        return self.detector.decoder(self.detector.encoder(features))

    def _trusted(self, features, inputs):
        if self.pdt_backbone is not None:
            features = self.pdt_backbone(inputs['appearance'])
        return self.pdt(features, inputs)

    def _autocast(self, device):
        """Mixed precision on CUDA only, and only if the configuration asks for it. Other devices run in FP32."""
        dtype = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=None)[self.precision]
        return torch.autocast('cuda', dtype=dtype) if dtype and device.type == 'cuda' else nullcontext()

    @torch.inference_mode()
    def depth_trust(self, inputs):
        """Run PDT without the detector output. Returns the inputs with corrected depth, normals and trust maps."""
        with self._autocast(inputs['appearance'].device):
            return self._trusted(self.detector.backbone(inputs['appearance']), inputs)

    @torch.inference_mode()
    def predict(self, inputs, output_sizes):
        """Return the 100 best boxes (xyxy), scores and labels per image."""
        device = inputs['appearance'].device
        with self._autocast(device):
            raw = self(inputs)
        raw = {key: raw[key] for key in ('pred_logits', 'pred_boxes')}
        if self.precision == 'bf16':
            raw = {key: value.float() for key, value in raw.items()}
        return self.postprocessor(raw, torch.tensor(output_sizes, device=device))
