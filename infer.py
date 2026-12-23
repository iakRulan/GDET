"""Run GDET on one BOP-Industrial dataset and write a BOP 2D-detection result file."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

from gdet import cad
from gdet.data import BOPFrames, collate
from gdet.detector import GDET
from gdet.postprocess import clip_boxes, round_boxes, soft_nms, to_detections

ROOT = Path(__file__).resolve().parent


def refine_frame(job):
    """CAD refinement of one frame. Runs in a worker process."""
    rows, depth_path, camera, options = job
    start = perf_counter()
    with Image.open(depth_path) as image:
        depth = np.asarray(image).astype(np.float64) * float(camera['depth_scale'])
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
    rows = cad.refine(rows, depth, np.array(camera['cam_K'], dtype=float).reshape(3, 3), **options)
    return rows, perf_counter() - start


def detect(model, frames, config, device, workers):
    """Detector pass. Returns the detections and the time spent on every frame."""
    loader = DataLoader(frames, batch_size=config['batch_size'], num_workers=workers, collate_fn=collate)
    results, times = [], []
    start = perf_counter()
    for inputs, mappings in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        for prediction, mapping in zip(model.predict(inputs, [m['size'] for m in mappings]), mappings):
            rows = to_detections(prediction, mapping, config['object_ids'])
            if config.get('soft_nms'):
                rows = soft_nms(rows, **config['soft_nms'])
            if config.get('clip_boxes'):
                rows = clip_boxes(rows, mapping['size'])
            results.append(round_boxes(rows))
        times += [(perf_counter() - start) / len(mappings)] * len(mappings)
        start = perf_counter()
        print(f'\r{len(results)}/{len(frames)} frames', end='', flush=True)
    print()
    return results, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('xyzibd', 'ipd', 'itoddmv'), required=True)
    parser.add_argument('--bop-root', type=Path, required=True, help='folder that contains xyzibd/, ipd/ and itoddmv/')
    parser.add_argument('--split', default='test', choices=('test', 'val'))
    parser.add_argument('--config', type=Path, help='default: configs/<dataset>.yaml')
    parser.add_argument('--weights', type=Path, help='default: the file in weights/ that the configuration names')
    parser.add_argument('--output', type=Path, help='default: results/gdet_<dataset>-<split>.json.gz')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='process only the first N frames')
    args = parser.parse_args()

    config = yaml.safe_load((args.config or ROOT / f'configs/{args.dataset}.yaml').read_text())
    root = args.bop_root / args.dataset
    weights = args.weights or ROOT / 'weights' / config['weights']
    output = args.output or ROOT / f'results/gdet_{args.dataset}-{args.split}.json.gz'

    torch.set_float32_matmul_precision(config['matmul_precision'])
    torch.backends.cudnn.allow_tf32 = config['cudnn_tf32']
    device = torch.device(args.device)
    model = GDET.from_pretrained(config, weights, device)
    frames = BOPFrames(root, config, args.split, args.limit)
    results, times = detect(model, frames, config, device, args.workers)

    if config.get('cad'):
        options = dict(config['cad'], poses=str(ROOT / f'assets/resting_poses_{args.dataset}.npz'))
        jobs = [(rows, frames.depth_path(*key), frames.camera(*key), options)
                for rows, key in zip(results, frames.frames)]
        with ProcessPoolExecutor(max(1, args.workers)) as pool:
            refined = list(pool.map(refine_frame, jobs))
        results, times = [rows for rows, _ in refined], [t + extra for t, (_, extra) in zip(times, refined)]

    detections = [dict(scene_id=scene, image_id=index, category_id=row['category_id'], bbox=row['bbox'],
                       score=row['score'], time=seconds)
                  for (scene, index), rows, seconds in zip(frames.frames, results, times) for row in rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if output.suffix == '.gz' else open
    with opener(output, 'wt') as stream:
        json.dump(detections, stream)
    print(f'{len(detections)} detections, {np.mean(times):.3f} s per image -> {output}')


if __name__ == '__main__':
    main()
