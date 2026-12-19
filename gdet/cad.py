"""Training-free score refinement from CAD size evidence.

A support plane is fitted to the depth map. Each object model is placed on that plane
in its stable resting poses, and the projected box size is compared with the detected
one. Boxes whose size does not fit their predicted class lose score. Boxes and labels
never change, and a frame without a usable plane keeps its original scores.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

LIKELIHOOD_WEIGHT, ABSOLUTE_WEIGHT, ABSOLUTE_FLOOR, LOG_CLIP = .15, .05, -6., 8.
SIZE_SIGMA, TUMBLED_SHARE, HEIGHT_SIGMA_MM, HEIGHT_OUTLIERS = .06, .25, 8., .35
PLANE_ITERATIONS, PLANE_THRESHOLD_MM, PLANE_STRIDE = 400, 4., 12


# Object shapes ------------------------------------------------------------------------------------

def _sphere_directions(n):
    i = np.arange(n) + .5
    phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _rest_on_plane(points):
    """Centre the footprint at the origin and put the lowest point at height zero."""
    return points - np.r_[(points[:, :2].max(0) + points[:, :2].min(0)) / 2, points[:, 2].min()]


def build_shapes(models, rng_offset=0):
    """Sample resting poses of every ``obj_*.ply`` from the official BOP models."""
    import trimesh
    bits = np.random.PCG64(0)
    bits.advance(rng_offset)
    rng, shapes = np.random.Generator(bits), {}
    for path in sorted(Path(models).glob('obj_*.ply')):
        mesh = trimesh.load(path, force='mesh', process=False)
        hull = mesh.convex_hull
        center = mesh.center_mass if mesh.is_watertight else hull.center_mass
        vertices = np.asarray(hull.vertices)
        vertices = vertices[np.unique((vertices @ _sphere_directions(90).T).argmax(0))]
        with np.errstate(invalid='ignore'):
            poses, p = hull.compute_stable_poses(center_mass=center, sigma=0., n_samples=1, threshold=0.)
        keep = np.isfinite(p) & (p > 0)
        poses, p = poses[keep], p[keep] / p[keep].sum()
        best = np.argsort(-p)[:10]
        selected = [(p[i], poses[i][:3, :3]) for i in best]
        if p[best].sum() < .9:  # Round parts rest on many small facets. Sample them.
            selected = [(1 / 24, poses[i][:3, :3]) for i in rng.choice(len(p), 24, p=p)]
        points, weights, turns = [], [], 16 if len(selected) <= 10 else 4
        for share, rotation in selected:
            for k in range(turns):
                a = 2 * np.pi * (k + rng.random() * .5) / turns
                spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                points.append(_rest_on_plane(vertices @ (spin @ rotation).T))
                weights.append(share / turns)
        tumbled = [_rest_on_plane(vertices @ _random_rotation(rng).T) for _ in range(48)]
        weights = np.array(weights) / sum(weights) * (1 - TUMBLED_SHARE)
        points = np.stack(points + tumbled)
        shapes[int(path.stem[4:])] = dict(points=points, height=points[..., 2].max(1),
                                          weight=np.r_[weights, np.full(48, TUMBLED_SHARE / 48)])
    if not shapes:
        raise FileNotFoundError(f'No obj_*.ply files in {models}')
    return shapes


@lru_cache(maxsize=None)
def _cached_shapes(models, rng_offset):
    return build_shapes(models, rng_offset)


# Scene evidence -----------------------------------------------------------------------------------

def fit_plane(depth, K, roi=None):
    """RANSAC support plane n.x + d = 0 in millimetres, with the normal facing the camera."""
    h, w = depth.shape
    y, x = np.mgrid[0:h:PLANE_STRIDE, 0:w:PLANE_STRIDE]
    z = depth[::PLANE_STRIDE, ::PLANE_STRIDE]
    keep = z > 0
    if roi:
        left, top, right, bottom = roi
        keep &= (x > left * w) & (x < right * w) & (y > top * h) & (y < bottom * h)
    if keep.sum() < 3:
        raise ValueError('too few valid depth pixels')
    points = np.c_[(x[keep] - K[0, 2]) * z[keep] / K[0, 0], (y[keep] - K[1, 2]) * z[keep] / K[1, 1], z[keep]]
    rng, best, plane = np.random.default_rng(0), 0, None
    for _ in range(PLANE_ITERATIONS):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-6:
            continue
        n /= length
        d = -n @ a
        inliers = (np.abs(points @ n + d) < PLANE_THRESHOLD_MM).sum()
        if inliers > best:
            best, plane = inliers, (n, d)
    if best < 3:
        raise ValueError('no support plane')
    inliers = points[np.abs(points @ plane[0] + plane[1]) < PLANE_THRESHOLD_MM]
    center = inliers.mean(0)
    n = np.linalg.svd(inliers - center, full_matrices=False)[2][2]
    if n[2] > 0:
        n = -n
    d = -n @ center
    if not np.isfinite(n).all() or not np.isfinite(d) or abs(n[2]) < 1e-10 or d <= 0:
        raise ValueError('invalid support plane')
    return n, d


def _surface_depth(depth, box):
    """Lower-quantile depth of the central 60 % of a box, or 0 when too few pixels are valid."""
    h, w = depth.shape
    x, y, bw, bh = box
    patch = depth[int(max(0, y + .2 * bh)):int(min(h, np.ceil(y + .8 * bh))),
                  int(max(0, x + .2 * bw)):int(min(w, np.ceil(x + .8 * bw)))]
    valid = patch[patch > 0]
    return float(np.quantile(valid, .35)) if len(valid) >= 12 and len(valid) / max(1, patch.size) >= .2 else 0.


def size_evidence(depth, K, plane, boxes, shapes):
    """log p(box size, surface height | class) for every box and class."""
    h, w = depth.shape
    n, d = plane
    x_axis = np.cross([0, 1, 0], n)
    x_axis /= np.linalg.norm(x_axis)
    to_camera = np.stack([x_axis, np.cross(n, x_axis), n], 1).T

    x, y, bw, bh = np.asarray(boxes, dtype=float).T
    rays = np.c_[(x + bw / 2 - K[0, 2]) / K[0, 0], (y + bh / 2 - K[1, 2]) / K[1, 1], np.ones(len(x))]
    plane_z = -d / (rays @ n)
    if not np.isfinite(plane_z).all() or plane_z.min() <= 0:
        raise ValueError('box ray misses the plane')
    anchors = (rays * plane_z[:, None])[:, None, None]
    plane_z = plane_z[:, None]
    surface = np.array([_surface_depth(depth, box) for box in boxes])[:, None]
    seen = surface[:, 0] > 0
    cut_x, cut_y = ((x <= 2) | (x + bw >= w - 2))[:, None], ((y <= 2) | (y + bh >= h - 2))[:, None]

    evidence = np.empty((len(boxes), len(shapes)))
    for column, shape in enumerate(shapes.values()):
        points = (shape['points'] @ to_camera)[None] + anchors
        if points[..., 2].min() <= 0:
            raise ValueError('object behind the camera')
        width = np.ptp(points[..., 0] / points[..., 2] * K[0, 0], axis=-1)
        height = np.ptp(points[..., 1] / points[..., 2] * K[1, 1], axis=-1)
        log_p = np.broadcast_to(np.log(shape['weight']), width.shape).copy()
        top = plane_z[seen] - shape['height'] * abs(n[2])
        # Elevated objects appear larger. Rescale by the measured surface depth.
        scale = np.clip(top / surface[seen], .5, 2.)
        width[seen] *= scale
        height[seen] *= scale
        offset = (surface[seen] - top) / HEIGHT_SIGMA_MM
        log_p[seen] += np.log((1 - HEIGHT_OUTLIERS) * np.exp(-.5 * offset ** 2) / (HEIGHT_SIGMA_MM * 2.507)
                              + HEIGHT_OUTLIERS / 300.)
        # An axis truncated by the image border carries no size information.
        error_x = np.where(cut_x, 0, ((np.log(bw[:, None]) - np.log(width)) / SIZE_SIGMA) ** 2)
        error_y = np.where(cut_y, 0, ((np.log(bh[:, None]) - np.log(height)) / SIZE_SIGMA) ** 2)
        log_p -= .5 * (error_x + error_y)
        peak = log_p.max(1)
        evidence[:, column] = peak + np.log(np.exp(log_p - peak[:, None]).sum(1))
    if not np.isfinite(evidence).all():
        raise ValueError('non-finite evidence')
    return evidence


def class_consistency(boxes, scores, labels, num_classes, beta):
    """Down-weight classes with little support among non-overlapping detections of a frame."""
    boxes = np.asarray(boxes, float)
    start, end, area = boxes[:, :2], boxes[:, :2] + boxes[:, 2:], boxes[:, 2:].prod(1)
    inter = np.clip(np.minimum(end[:, None], end) - np.maximum(start[:, None], start), 0, None).prod(-1)
    iou = inter / (area[:, None] + area - inter + 1e-9)
    support, used = np.zeros(num_classes), np.zeros(len(boxes), bool)
    for i in np.argsort(-scores):
        if not used[i]:
            used |= iou[i] >= .5
            support[labels[i]] += scores[i] ** 2
    support = support ** .5
    return scores * np.clip(support / support.max(), 1e-3, 1)[labels] ** beta


def refine(rows, depth, K, models, roi=None, rng_offset=0, consistency=0.):
    """Re-score the detections of one frame and sort them by the new score."""
    shapes = _cached_shapes(str(models), rng_offset)
    classes = list(shapes)
    labels = np.array([classes.index(row['category_id']) for row in rows])
    scores = np.array([row['score'] for row in rows], dtype=float)
    boxes = [row['bbox'] for row in rows]
    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            evidence = size_evidence(depth, K, fit_plane(depth, K, roi), boxes, shapes)
            own = evidence[np.arange(len(rows)), labels]
            relative = np.clip(own - evidence.max(1), -LOG_CLIP, 0)
            absolute = np.clip(own - ABSOLUTE_FLOOR, -LOG_CLIP, 0)
            refined = scores * np.exp(LIKELIHOOD_WEIGHT * relative + ABSOLUTE_WEIGHT * absolute)
            if consistency and refined.max() > 0:
                refined = class_consistency(boxes, refined, labels, len(classes), consistency)
        scores = refined
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass  # No usable plane: keep the detector scores.
    return sorted((dict(row, score=float(s)) for row, s in zip(rows, scores)), key=lambda r: -r['score'])
