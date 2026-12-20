"""Convert network outputs to full-image detections in the BOP result format."""
from collections import defaultdict

import numpy as np


def to_detections(prediction, mapping, object_ids):
    """Undo the input mapping. Boxes become [x, y, width, height] in source pixels."""
    order = prediction['scores'].float().cpu().argsort(descending=True, stable=True)
    boxes = prediction['boxes'].float().cpu().numpy().astype(np.float64)[order.numpy()]
    boxes = (boxes - np.tile(mapping['shift'], 2)) / mapping['scale']
    boxes[:, 2:] -= boxes[:, :2]
    boxes[:, :2] += mapping['origin']
    scores = prediction['scores'].float().cpu()[order].tolist()
    labels = prediction['labels'].cpu()[order].tolist()
    return [dict(category_id=object_ids[c], score=s, bbox=b) for c, s, b in zip(labels, scores, boxes.tolist())]


def clip_boxes(rows, size):
    """Clip boxes to the source image. ``size`` is (width, height)."""
    for row in rows:
        x, y, w, h = row['bbox']
        left, top, right, bottom = max(0., x), max(0., y), min(float(size[0]), x + w), min(float(size[1]), y + h)
        row['bbox'] = [left, top, max(1e-3, right - left), max(1e-3, bottom - top)]
    return rows


def soft_nms(rows, min_iou=.85, sigma=.5):
    """Gaussian Soft-NMS within each class, applied only to near-duplicate boxes."""
    rows, groups = [dict(row) for row in rows], defaultdict(list)
    for row in rows:
        groups[row['category_id']].append(row)
    for group in groups.values():
        boxes = np.array([row['bbox'] for row in group])
        start, end, area = boxes[:, :2], boxes[:, :2] + boxes[:, 2:], boxes[:, 2:].prod(1)
        inter = np.maximum(np.minimum(end[:, None], end[None]) - np.maximum(start[:, None], start[None]), 0.).prod(-1)
        union = area[:, None] + area[None] - inter
        iou = np.divide(inter, union, out=np.zeros_like(union), where=union > 0)
        decay = np.where(iou >= min_iou, np.exp(-iou ** 2 / sigma), 1.)
        scores, remaining = np.array([row['score'] for row in group]), np.arange(len(group))
        while len(remaining):
            best = int(np.argmax(scores[remaining]))
            chosen = remaining[best]
            group[chosen]['score'] = float(scores[chosen])
            remaining = np.delete(remaining, best)
            scores[remaining] *= decay[chosen, remaining]
    return rows


def round_boxes(rows):
    """Round box corners to whole pixels."""
    for row in rows:
        x, y, w, h = row['bbox']
        left, top, right, bottom = map(round, (x, y, x + w, y + h))
        row['bbox'] = [left, top, max(1, right - left), max(1, bottom - top)]
    return rows
