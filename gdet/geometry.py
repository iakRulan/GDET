"""Metric geometry encoding and the residual geometry branch (inference only).

Depth and camera intrinsics are turned into a ten-channel metric map, encoded by a
small stem, optionally re-weighted per Haar subband by a reliability gate, and added
to the P3/P4/P5 features of a frozen visual detector. The residual is weighted by the
share of valid pixels, or by their trust if ``gdet/pdt.py`` runs in front. Where a frame
has no valid depth the residual is exactly zero, so the output equals the visual detector's.
"""
import torch
from torch import nn
from torch.nn import functional as F


def backproject(depth, K):
    """Back-project metric depth (optical-axis Z) to camera coordinates."""
    b, _, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                          torch.arange(w, device=depth.device, dtype=torch.float32), indexing='ij')
    pixels = torch.stack((x, y, torch.ones_like(x))).reshape(1, 3, -1).expand(b, -1, -1)
    rays = torch.linalg.solve(K.float(), pixels)
    rays = rays / rays[:, 2:3]
    return rays.reshape(b, 3, h, w) * depth


def metric_geometry(depth, valid, K, reference_fx=None):
    """Encode depth as Z, unit normal (3), right/down depth steps and four masks.

    ``reference_fx`` rescales the Z channel to a common focal length. Missing
    neighbours contribute a zero step, and the masks mark where that happened.
    """
    depth = depth.float()
    valid = valid.bool() & torch.isfinite(depth) & (depth > 0)
    z = torch.where(valid, depth, 0.)
    xyz = backproject(z, K)

    pair_x = valid[..., :, :-1] & valid[..., :, 1:]
    pair_y = valid[..., :-1, :] & valid[..., 1:, :]
    dx = F.pad(torch.where(pair_x, z[..., :, 1:] - z[..., :, :-1], 0.), (0, 1, 0, 0))
    dy = F.pad(torch.where(pair_y, z[..., 1:, :] - z[..., :-1, :], 0.), (0, 0, 0, 1))
    pair_x, pair_y = F.pad(pair_x, (0, 1, 0, 0)), F.pad(pair_y, (0, 0, 0, 1))

    inner = xyz[..., 1:-1, 1:-1]
    cross = torch.linalg.cross(xyz[..., 1:-1, 2:] - xyz[..., 1:-1, :-2],
                               xyz[..., 2:, 1:-1] - xyz[..., :-2, 1:-1], dim=1)
    norm = torch.linalg.vector_norm(cross, dim=1, keepdim=True)
    normal_valid = (valid[..., 1:-1, 1:-1] & valid[..., 1:-1, :-2] & valid[..., 1:-1, 2:]
                    & valid[..., :-2, 1:-1] & valid[..., 2:, 1:-1]
                    & (norm > 1e-12) & torch.isfinite(norm))
    normal = cross / norm.clamp_min(1e-12)
    normal = torch.where((normal * inner).sum(1, keepdim=True) > 0, -normal, normal)
    normal = F.pad(torch.where(normal_valid, normal, 0.), (1, 1, 1, 1))
    normal_valid = F.pad(normal_valid, (1, 1, 1, 1))

    if reference_fx is None:
        z_channel = z / 3.
    else:
        z_channel = z * reference_fx / K[:, 0, 0].float().reshape(-1, 1, 1, 1) / 3.
    features = torch.cat((z_channel, normal, (dx / .05).clamp(-1., 1.), (dy / .05).clamp(-1., 1.),
                          valid.float(), normal_valid.float(), pair_x.float(), pair_y.float()), dim=1)
    return features, dict(valid=valid, normal_valid=normal_valid, xyz=xyz, step_x=dx, step_y=dy)


def smooth_valid_depth(depth, valid, max_step):
    """Average each valid pixel with the 4-neighbours lying within ``max_step`` metres."""
    valid = valid.bool() & torch.isfinite(depth) & (depth > 0)
    h, w = depth.shape[-2:]
    padded, padded_valid = F.pad(depth, (1, 1, 1, 1)), F.pad(valid, (1, 1, 1, 1))
    total, count = depth.clone(), torch.ones_like(depth)
    for dy, dx in ((0, 1), (1, 0), (1, 2), (2, 1)):
        other = padded[..., dy:dy + h, dx:dx + w]
        close = valid & padded_valid[..., dy:dy + h, dx:dx + w] & ((other - depth).abs() <= max_step)
        total += torch.where(close, other, 0.)
        count += close
    return torch.where(valid, total / count, depth)


def _local_mean(x, kernel=5):
    return F.avg_pool2d(x, kernel, stride=1, padding=kernel // 2, count_include_pad=False)


def depth_quality(K, appearance, features, masks):
    """Observable reliability cues: coverage, hole boundaries, roughness, saturation."""
    v = masks['valid']
    edge_x, edge_y = v[..., :, 1:] != v[..., :, :-1], v[..., 1:, :] != v[..., :-1, :]
    boundary = (F.pad(edge_x, (0, 1, 0, 0)) | F.pad(edge_x, (1, 0, 0, 0))
                | F.pad(edge_y, (0, 0, 0, 1)) | F.pad(edge_y, (0, 0, 1, 0)))

    # Point-to-local-plane deviation, in units of the metric pixel footprint.
    xyz, normal = masks['xyz'], features[:, 1:4]
    center, n = xyz[..., 1:-1, 1:-1], normal[..., 1:-1, 1:-1]
    deviation = [((other - center) * n).sum(1, keepdim=True).abs()
                 for other in (xyz[..., 1:-1, :-2], xyz[..., 1:-1, 2:], xyz[..., :-2, 1:-1], xyz[..., 2:, 1:-1])]
    deviation = F.pad(sum(deviation) / 4., (1, 1, 1, 1))
    inverse_focal = (K[:, 0, 0].abs().reciprocal() + K[:, 1, 1].abs().reciprocal()) * .5
    footprint = xyz[:, 2:3].abs() * inverse_focal[:, None, None, None]
    nv = masks['normal_valid'].float()
    roughness = -torch.expm1(-((deviation / footprint.clamp_min(1e-6)) * nv).clamp(max=30.))
    roughness = _local_mean(roughness) / _local_mean(nv).clamp_min(1e-6)

    rgb = appearance.float() * appearance.new_tensor([.229, .224, .225]).float()[None, :, None, None]
    rgb = rgb + appearance.new_tensor([.485, .456, .406]).float()[None, :, None, None]
    saturation = ((rgb.clamp(0., 1.).mean(1, keepdim=True) - .95) / .05).clamp(0., 1.)
    return torch.cat((_local_mean(v.float()), _local_mean(boundary.float()),
                      roughness.clamp(0., 1.), _local_mean(saturation)), dim=1)


class ReliabilityGate(nn.Module):
    """exp(-w . [1 - coverage, holes, roughness, saturation]) with positive weights w."""

    def __init__(self, bands=2):
        super().__init__()
        self.raw_weights = nn.Parameter(torch.zeros(bands, 4))

    def forward(self, quality, size):
        q = F.adaptive_avg_pool2d(quality.float(), size)
        risk = torch.cat((1. - q[:, :1], q[:, 1:]), dim=1).clamp(0., 1.)
        return torch.exp(-torch.einsum('kc,bchw->bkhw', F.softplus(self.raw_weights.float()), risk))


def haar_split(x):
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
    a, b, c, d = x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a+b+c+d)*.5, (a-b+c-d)*.5, (a+b-c-d)*.5, (a-b-c+d)*.5


def haar_merge(ll, lh, hl, hh, size):
    a, b = (ll+lh+hl+hh)*.5, (ll-lh+hl-hh)*.5
    c, d = (ll+lh-hl-hh)*.5, (ll-lh-hl+hh)*.5
    top, bottom = torch.stack((a, b), -1).flatten(-2), torch.stack((c, d), -1).flatten(-2)
    return torch.stack((top, bottom), -2).flatten(-3, -2)[..., :size[0], :size[1]]


class LowRank(nn.Module):
    def __init__(self, channels, rank):
        super().__init__()
        self.A = nn.Conv2d(channels, rank, 1, bias=False)
        self.B = nn.Conv2d(rank, channels, 1, bias=False)

    def forward(self, x):
        return self.B(self.A(x))


class SubbandFusion(nn.Module):
    """Low-rank modulation and reliability gating of the low and high Haar subbands."""

    def __init__(self, channels, rank=16):
        super().__init__()
        self.ll, self.hf = LowRank(channels, rank), LowRank(3 * channels, rank)

    def forward(self, x, gates):
        with torch.autocast(x.device.type, enabled=False):
            ll, lh, hl, hh = haar_split(x.float())
            high = torch.cat((lh, hl, hh), dim=1)
            ll = (ll + self.ll(ll)) * gates[:, :1]
            high = (high + self.hf(high)) * gates[:, 1:2]
            return haar_merge(ll, *high.chunk(3, dim=1), x.shape[-2:])


def _conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class GeometryBranch(nn.Module):
    """Geometry stem with one residual projection per pyramid level.

    ``subbands`` enables reliability-gated Haar fusion. ``frame_support`` raises the
    residual by up to 25 % when less than 80 % of a frame has valid depth.

    With PDT in front, ``inputs`` also holds the corrected normals and the trust. The normals
    replace those of the depth map, and the trust replaces the validity mask in the coverage.
    """

    def __init__(self, subbands=False, rank=16, reference_fx=None, frame_support=False,
                 smoothing_mm=None, full_precision=False, channels=256):
        super().__init__()
        self.use_subbands, self.reference_fx = subbands, reference_fx
        self.frame_support, self.smoothing_mm = frame_support, smoothing_mm
        self.full_precision = full_precision
        widths = (24, 32, 48, 64, 96)
        self.stem = nn.ModuleList(_conv_block(a, b) for a, b in zip((10,) + widths[:-1], widths))
        self.outlets = nn.ModuleList(nn.Conv2d(c, channels, 1, bias=False) for c in widths[2:])
        if subbands:
            self.subbands = nn.ModuleList(SubbandFusion(c, rank) for c in widths[2:])
            self.quality_gates = nn.ModuleList(ReliabilityGate() for _ in widths[2:])

    def forward(self, visual, inputs):
        names = 'appearance', 'depth', 'valid', 'K', 'normal', 'trust'
        inputs = {name: inputs[name] for name in names if name in inputs}
        if self.full_precision:
            with torch.autocast(inputs['appearance'].device.type, enabled=False):
                return self._forward(visual, **inputs)
        return self._forward(visual, **inputs)

    def _forward(self, visual, appearance, depth, valid, K, normal=None, trust=None):
        with torch.autocast(depth.device.type, enabled=False):
            if self.smoothing_mm:
                depth = smooth_valid_depth(depth, valid, .001 * self.smoothing_mm)
            x, masks = metric_geometry(depth, valid, K, self.reference_fx)
            quality = depth_quality(K, appearance, x, masks) if self.use_subbands else None
            observed = masks['valid'].float()
            if trust is not None:
                x = torch.cat((x[:, :1], normal * masks['normal_valid'], x[:, 4:]), dim=1)
                observed = trust * observed
            frame = observed.mean(dim=(-2, -1), keepdim=True)
            support = torch.where(frame > 0, 1 + .25 * ((.80 - frame) / .30).clamp(0, 1), 1.)

        pyramid = []
        for level, block in enumerate(self.stem):
            x = block(x)
            if level >= 2:
                pyramid.append(x)

        fused = []
        for level, (feature, geometry) in enumerate(zip(visual, pyramid)):
            size = feature.shape[-2:]
            if geometry.shape[-2:] != size:
                geometry = F.interpolate(geometry, size, mode='bilinear', align_corners=False)
            if self.use_subbands:
                with torch.autocast(depth.device.type, enabled=False):
                    gates = self.quality_gates[level](quality, tuple((s + 1) // 2 for s in size))
                geometry = self.subbands[level](geometry, gates)
            residual = self.outlets[level](geometry)
            if self.frame_support:
                residual = residual * support.to(residual.dtype)
            coverage = F.adaptive_avg_pool2d(observed, size)
            if trust is None:
                coverage = coverage.to(feature.dtype)
            fused.append(feature + (residual * coverage).to(feature.dtype))
        return fused
