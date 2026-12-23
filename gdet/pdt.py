"""Pixelwise depth trust (PDT), inference only.

A depth camera marks where it has a reading, but not whether the reading is right. PDT runs between
the camera and the geometry branch. From the image, the measured depth and the features of the frozen
visual detector, a small encoder-decoder predicts for every pixel with readings in its surroundings

* a corrected depth, at most 3 cm away from the measured or interpolated one,
* a corrected surface normal,
* the trust in this corrected geometry and the trust in the reading of the camera.

The geometry branch encodes the corrected geometry, and the trust decides how much every pixel counts.
Missing and wrong depth are thus handled in the same way. An image without any reading gives exactly the
output of the visual detector. PDT is trained after the detector and changes none of its weights.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import depth_quality, metric_geometry

MAX_CORRECTION = .03    # metres
STEP = .002             # metres, smallest depth change that counts as a step between two surfaces


# Network inputs -----------------------------------------------------------------------------------

def _window_mean(x, weight, size):
    """Weighted mean over a square window around every pixel."""
    def pool(t):
        t = F.avg_pool2d(t, (size, 1), 1, (size // 2, 0))
        return F.avg_pool2d(t, (1, size), 1, (0, size // 2))
    return pool(x * weight) / pool(weight).clamp_min(1e-6)


def fill_holes(depth, valid):
    """Interpolate missing depth from the finest level of an averaging pyramid that holds a reading."""
    levels, z, v = [], depth * valid, valid
    for _ in range(9):
        levels.append((z, v))
        z, v = F.avg_pool2d(z, 2, 2, ceil_mode=True), F.avg_pool2d(v, 2, 2, ceil_mode=True)
        z, v = z / v.clamp_min(1e-6) * (v > 0), (v > 0).float()
    full = levels[-1][0]
    for z, v in reversed(levels[:-1]):
        full = torch.where(v > 0, z, F.interpolate(full, size=z.shape[-2:], mode='bilinear', align_corners=False))
    return full


def readings_nearby(valid):
    """True where the 5 x 5 surrounding blocks of the image hold at least one reading."""
    share = F.adaptive_avg_pool2d(valid, 20)
    share = (4. * F.avg_pool2d(share, 5, 1, 2, count_include_pad=False)).clamp(0, 1)
    return F.interpolate(share, size=valid.shape[-2:], mode='bilinear', align_corners=False) > 0


def camera_image_area(appearance):
    """Part of the network input that belongs to the camera image. Black padding is no missing depth."""
    std, mean = (appearance.new_tensor(x).view(1, 3, 1, 1) for x in ((.229, .224, .225), (.485, .456, .406)))
    bright = (appearance * std + mean).mean(1, keepdim=True) > 1e-3

    def span(mask, dim):
        return (mask.long().cumsum(dim) > 0) & (mask.flip(dim).long().cumsum(dim).flip(dim) > 0)
    return span(bright.any(2, keepdim=True), 3) & span(bright.any(3, keepdim=True), 2)


def network_input(appearance, depth, full, features, masks, quality):
    """17 channels: normals, depth relative to its surroundings, steps, masks, risk cues and image contrast."""
    v = masks['valid'].float()
    std, mean = (appearance.new_tensor(x).view(1, 3, 1, 1) for x in ((.229, .224, .225), (.485, .456, .406)))
    gray = (appearance * std + mean).clamp(0, 1).mean(1, keepdim=True)
    one = torch.ones_like(gray)
    local = _window_mean(gray, one, 31)
    contrast = (_window_mean(gray * gray, one, 31) - local * local).clamp_min(0).sqrt()
    around = F.avg_pool2d(full, 31, 1, 15, count_include_pad=False)
    return torch.cat((
        features[:, 1:4],
        torch.tanh((depth - _window_mean(depth, v, 31)) * 100.) * v,
        torch.tanh((depth - _window_mean(depth, v, 7)) * 1000.) * v,
        torch.tanh(masks['step_x'] * 1000. / 3.), torch.tanh(masks['step_y'] * 1000. / 3.),
        features[:, 6:10], quality[:, :3],
        ((gray - local) / (contrast + .02)).clamp(-3, 3) / 3, quality[:, 3:4],
        torch.tanh((full - around) * 100.)), dim=1)


# Network ------------------------------------------------------------------------------------------

class _Norm(nn.GroupNorm):
    """Group normalisation that stays in half precision under autocast, which halves its memory."""

    def forward(self, x):
        if x.dtype != torch.bfloat16:
            return super().forward(x)
        with torch.autocast(x.device.type, enabled=False):
            return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


def _block(cin, cout, kernel=3, stride=1):
    conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=kernel // 2, bias=False)
    return nn.Sequential(conv, _Norm(8, cout), nn.SiLU())


def _resize(x, size):
    with torch.autocast(x.device.type, enabled=False):
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def _unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)


def normals_at_steps(depth, normal, valid, K):
    """At a step between two surfaces, use the normal of the depth map itself, as in exact depth maps."""
    features, masks = metric_geometry(depth, valid, K)
    dx, dy = masks['step_x'].abs(), masks['step_y'].abs()
    dx = torch.maximum(dx, F.pad(dx, (1, 0))[..., :-1])
    dy = torch.maximum(dy, F.pad(dy, (0, 0, 1, 0))[..., :-1, :])

    def along_plane(axis):
        """Depth change from one pixel to the next on the predicted plane."""
        return normal[:, axis:axis + 1].abs() / normal[:, 2:].abs().clamp_min(.2) * depth / K[:, axis, axis].view(-1, 1, 1, 1)
    step = (dx > STEP + 2. * along_plane(0)) | (dy > STEP + 2. * along_plane(1))
    return torch.where(step & masks['normal_valid'], features[:, 1:4], normal)


class PDT(nn.Module):
    """Corrected depth and normals with a trust for every pixel.

    ``padded_input`` excludes black padding around the camera image, as on IPD.
    """

    def __init__(self, padded_input=False, channels=256):
        super().__init__()
        self.padded_input = padded_input
        down, up, fine = (32, 48, 64, 96, 128), (128, 96, 80, 64), 40
        self.stem = nn.ModuleList(_block(a, b, stride=2) for a, b in zip((17,) + down[:-1], down))
        self.visual = nn.ModuleList(nn.Sequential(_Norm(32, channels), nn.Conv2d(channels, 64, 1)) for _ in range(3))
        self.mix = nn.ModuleList(_block(c + 64, c, 1) for c in down[2:])
        pairs = zip((down[4] + down[3], up[0] + down[2], up[1] + down[1], up[2] + down[0]), up)
        self.up = nn.ModuleList(nn.Sequential(_block(a, b), _block(b, b)) for a, b in pairs)
        # depth correction and normal
        self.out = nn.Sequential(_block(up[3] + 17, fine), _block(fine, fine), nn.Conv2d(fine, 4, 3, padding=1))
        # trust in the measured depth, the measured normal, the corrected depth and the corrected normal
        self.trust = nn.Sequential(_block(up[3] + 17, 32), nn.Conv2d(32, 4, 3, padding=1))

    def _network(self, x0, visual):
        skips, x = [], x0
        for level, conv in enumerate(self.stem):
            x = conv(x)
            if level >= 2:
                seen = self.visual[level - 2](visual[level - 2].float())
                x = self.mix[level - 2](torch.cat((x, seen.to(x.dtype)), 1))
            skips.append(x)
        for conv, skip in zip(self.up, reversed(skips[:-1])):
            x = conv(torch.cat((_resize(x, skip.shape[-2:]), skip), 1))
        x = torch.cat((_resize(x, x0.shape[-2:]), x0.to(x.dtype)), 1)
        return self.out(x).float(), self.trust(x).float().clamp(-8., 8.)

    def forward(self, visual, inputs):
        """Return the inputs of the geometry branch with corrected depth, normals and trust.

        ``valid`` then marks where corrected geometry exists. ``reading_trust`` is the trust in the
        depth that the camera measured. It is not used for detection, but a robot can use it to choose
        a place of contact.
        """
        device = inputs['appearance'].device.type
        with torch.autocast(device, enabled=False):
            appearance, depth, K = inputs['appearance'].float(), inputs['depth'].float(), inputs['K'].float()
            valid = inputs['valid'].bool() & torch.isfinite(depth) & (depth > 0)
            depth = torch.where(valid, depth, 0.)
            features, masks = metric_geometry(depth, valid, K)
            quality = depth_quality(K, appearance, features, masks)
            near = readings_nearby(valid.float())
            full = torch.where(near, fill_holes(depth, valid.float()), 0.)
            near = near & (full > 0)
            x0 = network_input(appearance, depth, full, features, masks, quality)

        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            geometry, trust = self._network(x0, visual)

        with torch.autocast(device, enabled=False):
            if self.padded_input:
                near = near & camera_image_area(appearance)
            corrected = torch.where(near, full + MAX_CORRECTION * torch.tanh(geometry[:, :1]), 0.)
            normal = _unit(_unit(geometry[:, 1:]))      # twice, so that the results equal the submitted ones bit by bit
            normal = normals_at_steps(corrected, normal, near, K) * near
            trust = torch.sigmoid(trust)
            # each trust t stands for the squared error 1 / t - 1, so the errors of depth and normal can be added
            reading = valid / (1. / trust[:, :1] + 1. / trust[:, 1:2] - 1.)
        return dict(inputs, depth=corrected, valid=near & (corrected > 0), normal=normal,
                    trust=trust[:, 2:3] * near, reading_trust=reading)
